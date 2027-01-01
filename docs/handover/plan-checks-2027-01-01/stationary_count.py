"""
Plan check for handover prompt 29a (2027-01-01), on LambdaCDM, QCD_Cosmology and QCD_Consistent at production's 50 k:

1. T's turning point: the deepest N with omega_eff^2 < 0, and omega_eff^2 over its leading term at N = 1.5.
2. Does T's exact phase solve with its top at 1, and G's at 0, at each cosmology's own junction?
3. How many production triangles (k, q <= r) hold a stationary point of a phase group within the source integral's range,
   with T on its phase below today's hand-over (3.29) or D10's (1.5), and G on its phase wherever the source is inside the
   horizon? Sources outside it are not covered: G's phase is solved up to N = 0 here.
   Each group is counted where exactly its own factors are on their phases (r, the larger, goes on before q). "Gained" is
   in the second and not the first. Rates are the exact phase's at the source grid's nodes, so two points inside one grid
   interval are not seen. The resonance k = c_s (q + r) is labelled G+q+r, as g-hand-over-place/issues.md I4 has it.
   This sizes the measurement; it is not the measurement.

No Ray, no store, nothing stood in for but the exit times and TOP_EFOLDS. About a minute, on seven processes. From the root:
    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python -B docs/handover/plan-checks-2027-01-01/stationary_count.py
"""

import contextlib
import io
import sys
from math import log
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from ComputeTargets import exact_phase as xp
from ComputeTargets.BackgroundModel import compute_background
from ComputeTargets.tests import wkb_reference as W
from ComputeTargets.tests.test_background_tau import _offline_model
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq, Tk_omegaEff_sq_leading
from CosmologyConcepts import wavenumber
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units import Mpc_units

UNITS = Mpc_units()
NAMES = ("LambdaCDM", "QCD_Cosmology", "QCD_Consistent")
KS = W.PRODUCTION_K_GRID_INV_MPC
TOPS = {"Tk": 1, "Gk": 0}
#: (T's depth, G's depth). Both start G at 0, the top of its solve: a row is on the phase at almost every source once its
#: response is deep enough, today too (G-HAND-OVER-PLACE.md Q1)
PLACES = {"today": (3.29, 0.0), "new": (1.5, 0.0)}
#: label -> the signs of G's, q's and r's rates; 0 where that factor is still numerical
GROUPS = {
    "G+q+r": (1, -1, -1),
    "G+q-r": (1, -1, 1),
    "G-q+r": (1, 1, -1),
    "G-q-r": (1, 1, 1),
    "G+r": (1, 0, -1),
    "G-r": (1, 0, 1),
    "q+r": (0, 1, 1),
    "q-r": (0, 1, -1),
}
MODEL = {}


def model_of(name):
    if name not in MODEL:
        with contextlib.redirect_stdout(io.StringIO()):
            MODEL[name] = build(name)
    return MODEL[name]


def build(name):
    if name == "LambdaCDM":
        c = LambdaCDM(store_id=0, units=UNITS, params=Planck2018())
    else:
        cls = {"QCD_Cosmology": QCD_Cosmology, "QCD_Consistent": QCD_Consistent_Cosmology}[name]  # fmt: skip
        c = cls(store_id=0, units=UNITS, params=Planck2018(), max_z=1e20)
    top = W.horizon_exit_z(
        c, W.PRODUCTION_LARGEST_K_INV_MPC, -W.PRODUCTION_SUPERHORIZON_EFOLDS
    )
    grid = W.source_grid_redshifts(W.SOURCE_GRID_V2, z_init=top, cosmology=c)
    return c, grid, _offline_model(c, grid, compute_background._function(c, grid))


def one_k(job):
    """For one (model, k): the turning point, and each sector's phase rate dtheta/dlog(1+z) at the grid's nodes."""
    name, i = job
    c, grid, model = model_of(name)
    z = np.array(sorted(grid.as_float_list()))
    k = wavenumber(store_id=1, k_inv_Mpc=float(KS[i]), units=UNITS)
    N = np.array([log(k.k * (1 + x) / c.Hubble(x)) for x in z])
    fine = [W.horizon_exit_z(c, float(KS[i]), n) for n in np.arange(0.5, 2.0, 0.01)]
    neg = [n for n, x in zip(np.arange(0.5, 2.0, 0.01), fine) if Tk_omegaEff_sq(model, k.k, x) < 0]  # fmt: skip
    at = W.horizon_exit_z(c, float(KS[i]), 1.5)
    ratio = Tk_omegaEff_sq(model, k.k, at) / Tk_omegaEff_sq_leading(model, k.k, at)
    exits = SimpleNamespace(
        k=k, **{f"z_exit_subh_e{n}": W.horizon_exit_z(c, float(KS[i]), n) for n in range(7)}  # fmt: skip
    )
    rates, failed = {}, []
    for sector, top in TOPS.items():
        xp.TOP_EFOLDS = top
        out = np.full(len(z), np.nan)
        try:
            phase = xp.build_exact_phase(model, exits, sector, grid)
            for j, x in enumerate(z):
                if phase.domain_z[0] <= x <= phase.domain_z[1]:
                    out[j] = phase.read(x).alpha
        except Exception as e:  # a refusal is what item 2 asks about
            failed.append((sector, type(e).__name__, str(e)[:200]))
        rates[sector] = out
    return name, i, max(neg, default=float("nan")), ratio, N, rates, failed, z


def count(job):
    name, grid, N, T, G = job
    lines = []
    source_max = grid[-11]  # main.py starts the source integral ten nodes below the top
    k_inv = np.array(KS)
    i, q, r = np.meshgrid(range(50), range(50), range(50), indexing="ij")
    keep = (q <= r) & (k_inv[i] <= k_inv[q] + k_inv[r]) & (k_inv[i] >= k_inv[r] - k_inv[q])  # fmt: skip
    i, q, r = i[keep], q[keep], r[keep]
    lines.append(f"{name}: {len(i)} triangles, {len(grid)} nodes")
    for group, (sg, sq, sr) in GROUPS.items():
        found = {p: [] for p in PLACES}
        for a in range(0, len(i), 1000):
            I, Q, R = i[a : a + 1000], q[a : a + 1000], r[a : a + 1000]
            rate = sum(s * x for s, x in ((sg, G[I]), (sq, T[Q]), (sr, T[R])) if s)
            turn = (rate[:, 1:] * rate[:, :-1] < 0) & (grid[1:] <= source_max)
            for p, (N_T, N_G) in PLACES.items():
                # the upper node of the interval is the shallower one
                on = (N[R] >= N_T) & ((N[Q] >= N_T) == bool(sq))
                on &= (N[I] >= N_G) == bool(sg)
                row, col = np.nonzero(turn & on[:, 1:])
                found[p] += [(int(x) + a, int(y)) for x, y in zip(row, col)]
        gained = sorted(set(found["new"]) - set(found["today"]))
        for what, points in (*found.items(), ("gained", gained)):
            if not points:
                lines.append(f"  {group} {what:6s}: none")
                continue
            z = np.array([grid[c] for _, c in points])
            depth = np.array([N[(q if sq else r)[t], c] for t, c in points])
            s = np.array([k_inv[i[t]] / (k_inv[q[t]] + k_inv[r[t]]) for t, _ in points])
            early = z > 1e5
            text = f"  {group} {what:6s}: {len(points)} points in {len({t for t, _ in points})} triangles"
            text += f"; above z = 1e5: {early.sum()} in {len({t for (t, _), e in zip(points, early) if e})}"
            if early.any():
                text += (
                    f", shallower leg at N = {depth[early].min():.2f} to {depth[early].max():.2f}"
                    f", k/(q+r) = {s[early].min():.4f} to {s[early].max():.4f}"
                )
            lines.append(text)
    return lines


if __name__ == "__main__":
    jobs = [(name, i) for name in NAMES for i in range(50)]
    with get_context("spawn").Pool(7) as pool:
        done = pool.map(one_k, jobs, chunksize=10)
        jobs = []
        for name in NAMES:
            mine = sorted((d for d in done if d[0] == name), key=lambda d: d[1])
            neg, ratio = [d[2] for d in mine], [d[3] for d in mine]
            print(
                f"{name}: deepest N with omega_eff^2 < 0 (step 0.01): median {np.median(neg):.2f}, largest "
                f"{np.max(neg):.2f}; omega_eff^2/leading at N = 1.5: median {np.median(ratio):.3f}, least {np.min(ratio):.3f}"
            )
            failed = [(KS[d[1]], f) for d in mine for f in d[6]]
            print(f"{name}: exact phase refused {len(failed)} of 100 {failed or ''}")
            N, T, G = (np.array(x) for x in ([d[4] for d in mine], [d[5]["Tk"] for d in mine], [d[5]["Gk"] for d in mine]))  # fmt: skip
            jobs.append((name, mine[0][7], N, T, G))
        for lines in pool.map(count, jobs, chunksize=1):
            print("\n".join(lines))
