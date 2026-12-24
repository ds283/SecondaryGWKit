"""
How much does T depend on where its numerical solve starts, on production's two backgrounds?

T starts as T = 1, T' = 0 at n e-folds outside the horizon; production uses n = 5. For each of
production's 50 wavenumbers this solves T from n = 5, 6, 7, 8, 9 with production's right-hand side,
tolerances and break points, and compares T at horizon crossing with the solve from n = 11:

    c_n = T_n(z_exit) / T_11(z_exit) - 1.

Two effects enter. Gradients: y^2/6 at constant w, falling as e^(-2n). And w: outside the horizon
the conserved quantity is the curvature perturbation, so T follows g(w) = (3 + 3w)/(5 + 3w), and a
start at another w normalises T differently. That part is spec 03's c_*(w*), which is applied
outside T, so `normalised` divides it out: with everything consistent, only gradients are left in

    T_n g(w_n) / (T_11 g(w_11)) - 1.

`consistent` repeats that with w = 2 eps/3 - 1 and the adiabatic c_s^2 = w - w_N/(3(1 + w)), N the
e-folds, both from the background's own H(z), in place of production's wPerturbations = p/rho.

The models are prompt 17's `p2_backgrounds.build_model`, with the source grid's top raised by e^7 so
that n = 11 is on the background's tables for every k. No Ray, no datastore.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/accuracy_t_start.py [--json FILE]
"""

import argparse
import json
import sys
from math import exp, expm1, log1p
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.integrate import solve_ivp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "docs/handover/collocation-domain/scripts"))

STARTS = (5, 6, 7, 8, 9)
DEEP = 11
CHUNKS = 4


def g(w):
    return (3 + 3 * w) / (5 + 3 * w)


def solve_consistent(f, k, z0, z1, breaks):
    """T at z1 from T = 1, T' = 0 at z0, in e-folds N = -log(1+z), with w and c_s^2 from H."""

    def rhs(N, y):
        z, h = expm1(-N), 1e-4
        eps = f.epsilon(z)
        deps = (f.epsilon(expm1(-N - h)) - f.epsilon(expm1(-N + h))) / (2 * h)
        w = 2 * eps / 3 - 1
        cs2 = w - (2 * deps / 3) / (3 * (1 + w))
        gradient = cs2 * (k * (1 + z) / f.Hubble(z)) ** 2
        return [
            y[1],
            -(4 - eps + 3 * cs2) * y[1] - (3 * (1 + cs2) - 2 * eps + gradient) * y[0],
        ]

    lo, hi = -log1p(z0), -log1p(z1)
    edges = [lo] + sorted(x for x in (-log1p(z) for z in breaks) if lo < x < hi) + [hi]
    y = [1.0, 0.0]
    for a, b in zip(edges[:-1], edges[1:]):
        y = solve_ivp(
            rhs, (a, b), y, method="DOP853", rtol=1e-9, atol=1e-12, max_step=0.05
        ).y[:, -1]
    return float(y[0])


def work(job):
    name, chunk = job
    import ComputeTargets.tests.wkb_reference as W
    import p2_backgrounds as p2
    from ComputeTargets.BackgroundModel import _cosmology_break_points
    from ComputeTargets.TkNumericIntegration import RHS, TkNumericIntegration
    from config.defaults import (
        DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_TK_NUMERIC_REL_TOLERANCE,
    )
    from CosmologyConcepts import wavenumber
    from CosmologyConcepts.wavenumber import _solve_horizon_exit
    from Quadrature.integrators.numeric_with_phase_cut import _solve_segmented
    from Quadrature.supervisors.numeric import NumericIntegrationSupervisor

    built = W.source_grid_redshifts

    def raised(generation, z_init=W.PRODUCTION_Z_INIT, **kw):
        return built(generation, z_init=z_init * exp(7), **kw)

    with mock.patch.object(W, "source_grid_redshifts", raised):
        model, cosmo, units, grid = p2.build_model(name)

    rows = []
    for i in range(chunk, len(p2.K_INV_MPC), CHUNKS):
        k_inv = p2.K_INV_MPC[i]
        kw = wavenumber(store_id=1, k_inv_Mpc=k_inv, units=units)
        z_exit = _solve_horizon_exit(cosmo, kw, 0.0)
        z_end = _solve_horizon_exit(cosmo, kw, 1.0)
        T, w, Tc, wH = {}, {}, {}, {}
        for n in STARTS + (DEEP,):
            z0 = _solve_horizon_exit(cosmo, kw, -n)
            w[n] = float(model.functions.wBackground(z0))
            breaks = _cosmology_break_points(
                cosmo, z_end, z0, TkNumericIntegration.BREAK_POINT_KIND
            )
            with NumericIntegrationSupervisor(kw, z0, z_end, "T start") as supervisor:
                sol = _solve_segmented(
                    RHS,
                    z0,
                    z_end,
                    [z_exit],
                    [1.0, 0.0],
                    breaks,
                    [],
                    False,
                    DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
                    DEFAULT_TK_NUMERIC_REL_TOLERANCE,
                    (model, kw.k, supervisor),
                    "T start",
                    k_inv,
                )
            T[n] = float(sol.y[0][0])
            wH[n] = 2 * float(model.functions.epsilon(z0)) / 3 - 1
            if name == "QCD":
                inside = [z for z in breaks if z > z_exit]
                Tc[n] = solve_consistent(model.functions, kw.k, z0, z_exit, inside)
        rows.append(
            dict(
                model=name,
                k_inv_Mpc=k_inv,
                z_exit=z_exit,
                T_exit=T[DEEP],
                w={n: w[n] for n in w},
                c={n: T[n] / T[DEEP] - 1 for n in STARTS},
                normalised={
                    n: T[n] * g(w[n]) / (T[DEEP] * g(w[DEEP])) - 1 for n in STARTS
                },
                consistent={
                    n: Tc[n] * g(wH[n]) / (Tc[DEEP] * g(wH[DEEP])) - 1
                    for n in STARTS
                    if Tc
                },
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    jobs = [(m, c) for m in ("LambdaCDM", "QCD") for c in range(CHUNKS)]
    with get_context("spawn").Pool(len(jobs)) as pool:
        rows = sum(pool.map(work, jobs, chunksize=1), [])
    rows.sort(key=lambda r: (r["model"], r["k_inv_Mpc"]))
    print(
        "T at horizon crossing against a start at 11 e-folds; median / largest, 50 k\n"
    )
    print("| model | start | c_n | normalised | normalised, consistent |")
    print("|---|---|---|---|---|")
    for m in ("LambdaCDM", "QCD"):
        for n in STARTS:
            cells = []
            for column in ("c", "normalised", "consistent"):
                v = [abs(r[column][n]) for r in rows if r["model"] == m and r[column]]
                cells.append(f"{np.median(v):.1e} / {max(v):.1e}" if v else "-")
            print(f"| {m} | {n} | " + " | ".join(cells) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
