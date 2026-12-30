"""
Prompt 05's plan check: how the late source integral differs between the two QCD cosmologies below the lowest
production k, and what a store of three such k should hold. The direct solver of source_integral.py, through
measure_source.py, at twice its steps. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/low_k.py scan FOLDER
    ... low_k.py modes FOLDER KMIN KMAX COUNT     every triangle of a build with those --k-min, --k-max, --k-count
    ... low_k.py accept FOLDER KMIN KMAX COUNT    whether production's exact phase accepts the k of that build
    ... low_k.py outside FOLDER                   T far outside the horizon through annihilation

A and phi are read after QCD_Cosmology's step in H at 10 keV.
"""

import contextlib
import importlib
import io
import subprocess
import sys
import time
from math import log, pi, remainder
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_source as B

S = B.S
Q, C = B.Q, B.C
TABLE, WEIGHTS, LAST = B.STEPS[4:7]
SCAN = np.logspace(2, np.log10(4e5), 44)
STOP = 1e5  # and 1e6 for k above 3e4: the solver's tables end at 9e4
W = "lowest decade"
if sys.argv[1:2] == [
    "modes"
]:  # follow the wave to later times than the plan check of 04
    assert B.BACKGROUND.count("9e4") == 2
    B.BACKGROUND = B.BACKGROUND.replace("9e4", "9e2")
if sys.argv[1:2] == ["scan"]:
    # production's limit refuses one of chain.py's middle variants over this range, for the differencing noise
    # in its curvature. Only T's first node is taken from that grid here. The registered cosmologies pass
    # under the limit as it stands: see `modes`, which leaves it alone.
    importlib.import_module("CosmologyConcepts.wavenumber")
    sys.modules["CosmologyConcepts.wavenumber"].SOURCE_GRID_MAX_REFINEMENT = 1000


def stop(k):
    return STOP if k <= 3e4 else 10 * STOP


def change(R, a, b, m):
    x, y = R[a, m][0][W], R[b, m][0][W]
    return log(x[0] / y[0]), remainder(x[1] - y[1], 2 * pi), max(x[2], y[2])


def scan(folder):
    names = [Q, TABLE, WEIGHTS, LAST, C]

    def jobs(made):
        for i in reversed(range(len(SCAN))):
            for n in names:
                segments, starts, facts = made[n]
                yield (n, i), [SCAN[i]] * 3, (0, 0, 0), segments, [starts[i]] * 3 + starts[-1:], facts, 2 * S.STEPS, stop(SCAN[i]), folder  # fmt: skip

    R, facts = B.run("scan", folder, names, SCAN, jobs=jobs)
    print(
        "q = r = k, C less Q. k(1+z)/H = 1 at z_exit; the last columns are parts of ln A"
    )
    print("  k [1/Mpc]     z_exit   A on Q [Mpc^2]      ln A       phi | residual | steps 1a-3    step 4    step 5")  # fmt: skip
    for i, k in enumerate(SCAN):
        d = change(R, C, Q, i)
        parts = [change(R, a, b, i)[0] for a, b in ((TABLE, Q), (WEIGHTS, TABLE), (LAST, WEIGHTS))]  # fmt: skip
        print(f"{k:11.4g} {facts[C]['z_exit'][i]:10.3e} {R[Q, i][0][W][0]:16.4e} {d[0]:+9.4f} {d[1]:+9.4f} | {d[2]:8.0e} | " + " ".join(f"{x:+10.4f}" for x in parts))  # fmt: skip


def triangles(ks):
    """main.py's rule, q <= r and |q - r| <= k <= q + r."""
    n = range(len(ks))
    return [(i, j, l) for i in n for j in n for l in range(j, len(ks)) if ks[l] - ks[j] <= ks[i] * (1 + 1e-9) and ks[i] <= ks[j] + ks[l]]  # fmt: skip


def late(k):
    """The lowest z followed: k tau stays near 3e6 rad."""
    return 1e3 if k <= 1.01e4 else 5e3 if k < 5e4 else 2e4


def modes(folder, lo, hi, count):
    ks = np.logspace(np.log10(lo), np.log10(hi), int(count))
    which = triangles(ks)

    def jobs(made):
        for m in sorted(which, key=lambda m: -max(m)):
            for n in (Q, C):
                yield (n, m), ks, m, *made[n], 2 * S.STEPS, late(ks[max(m)]), folder

    R, facts = B.run("modes", folder, (Q, C), ks, jobs=jobs)
    for n in (Q, C):
        f = facts[n]
        print(f"{n}: source nodes {f['nodes']}, response redshifts {len(f['response'])}, triangles {len(which)}, source integrals {f['rows'] // len(B.MODES) * len(which)}, z_exit {', '.join(f'{z:.4g}' for z in f['z_exit'])}")  # fmt: skip
    print("A and phi in the last decade before z = 1e3, 5e3 or 2e4, by the largest of k, q, r")  # fmt: skip
    print("       k         q         r [1/Mpc]  A Q, A C [Mpc^2]            ln C/Q      dphi | residual")  # fmt: skip
    for m in which:
        d = change(R, C, Q, m)
        print(" ".join(f"{ks[n]:9.4g}" for n in m) + f"  {R[Q, m][0][W][0]:.5e} {R[C, m][0][W][0]:.5e} {d[0]:+9.4f} {d[1]:+9.4f} | {d[2]:.0e}")  # fmt: skip


def accepted(job):
    """The exact phase on a registered cosmology, on the grid a build over ks has."""
    name, sector, ks, tried = job
    import chain as P
    import p2_backgrounds as p2

    import ComputeTargets.exact_phase as X
    import ComputeTargets.tests.wkb_reference as G
    from ComputeTargets.BackgroundModel import BackgroundModel, compute_background
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    with contextlib.redirect_stdout(io.StringIO()):
        units = Mpc_units()
        c = {Q: QCD_Cosmology, C: QCD_Consistent_Cosmology}[name](0, units, Planck2018(), max_z=1e20)  # fmt: skip
        top = p2.exit_times(c, units, ks[-1])[2]["z_exit_suph_e5"]
        grid = G.source_grid_redshifts(G.SOURCE_GRID_V2, z_init=top, z_end=250.0, cosmology=c, k_inv_Mpc=ks)  # fmt: skip
        payload = compute_background._function(c, grid)
        keys = {"tau": "tau_order", "cs_tau": "cs_tau_order", "friction_F": "friction_F_order"}  # fmt: skip
        load = {f"{a}_gauss_order": payload[b] for a, b in keys.items()}
        load |= {"store_id": None, "data": payload["data"], "solver": None}
        load["values"] = BackgroundModel.values_from_payload(grid, payload)
        model = BackgroundModel(payload=load, solver_labels={}, cosmology=c, z_sample=grid)  # fmt: skip
        out = []
        for k in tried:
            try:
                r = X.build_exact_phase(model, p2.exit_times(c, units, k)[1], sector, grid, refuse=False)  # fmt: skip
                why = "" if r.passed else "depth" if r.kc.failed else "strict" if not r.kc.strict.holds else str(r.K.status)  # fmt: skip
                out.append((k, why, max(i.depth for i in r.kc.intervals), float(r.kc.strict.max_cond_accepted)))  # fmt: skip
            except Exception as e:
                out.append((k, f"{type(e).__name__}: {e}"[:160], 0, 0.0))
    return name, sector, out


def accept(folder, lo, hi, count):
    ks = np.logspace(np.log10(lo), np.log10(hi), int(count))
    tried = np.unique(np.concatenate([ks, np.logspace(np.log10(lo), np.log10(hi), 21)]))
    jobs = [(n, s, ks, list(tried[i::2])) for n in (Q, C) for s in ("Tk", "Gk") for i in range(2)]  # fmt: skip
    with get_context("spawn").Pool(8) as pool:
        found = pool.map(accepted, jobs, chunksize=1)
    print(f"The exact phase at {len(tried)} k from {lo:g} to {hi:g}: refused; deepest bisection (limit 6); largest condition number (limit 1e4)")  # fmt: skip
    for n in (Q, C):
        for s in ("Tk", "Gk"):
            v = [r for name, sector, out in found if (name, sector) == (n, s) for r in out]  # fmt: skip
            bad = [(f"{r[0]:.4g}", r[1]) for r in sorted(v) if r[1]]
            print(f"  {n:15s} {s}: {len(bad)} of {len(v)} {bad or ''}; {max(r[2] for r in v)}; {max(r[3] for r in v):.1e}")  # fmt: skip


def outside(folder):
    """T at k -> 0 through annihilation: D^2 T + (4 - e + 3 c_s^2) D T + (3 (1 + c_s^2) - 2 e) T = 0."""
    from scipy.integrate import solve_ivp

    print("T far outside the horizon, from T = 1 at z = 1e11; adiabatic: T in proportion to (1 + w) / (5 + 3 w), w from H")  # fmt: skip
    for name, end in ((Q, B.FIRST), (C, B.LAST)):
        with contextlib.redirect_stdout(io.StringIO()):
            c = B.P.cosmology(end)[0]
        u = np.linspace(log(5e6), log(1e11), 60001)
        e = np.gradient([log(c.Hubble(np.expm1(x))) for x in u], u)
        a = np.array([c.wPerturbations(np.expm1(x)) for x in u])

        def rhs(N, y):
            E, s = np.interp(-N, u, e), np.interp(-N, u, a)
            return y[1], -(4 - E + 3 * s) * y[1] - (3 * (1 + s) - 2 * E) * y[0]

        got = solve_ivp(rhs, (-u[-1], -u[0]), [1.0, 0.0], rtol=1e-9, atol=1e-12, max_step=0.01, dense_output=True)  # fmt: skip
        flat = lambda x: (1 + (w := 2 * np.interp(x, u, e) / 3 - 1)) / (5 + 3 * w)  # fmt: skip
        for z in (1e10, 2e9, 1e9, 5e8, 2e8, 1e8, 1e7):
            print(f"  {name:15s} z {z:.0e}  T {got.sol(-log(z))[0]:.5f}  adiabatic {flat(log(z)) / flat(u[-1]):.5f}")  # fmt: skip


if __name__ == "__main__":
    part, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "direct.c").write_text(S.C_CODE)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(folder / "direct.so"), str(folder / "direct.c"), "-lm"], check=True)  # fmt: skip
    began = time.time()
    {"scan": scan, "modes": modes, "accept": accept, "outside": outside}[part](str(folder), *map(float, sys.argv[3:6]))  # fmt: skip
    print(f"{time.time() - began:.0f} s")
