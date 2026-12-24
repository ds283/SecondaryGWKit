"""
Which spline should T's consumer read the phase's rate from? (Plan check, 2026-12-24.)

Today it is sqrt(A) plus the derivative of the spline of phi. The exact rate omega is also stored at the
same nodes. This compares three readings with the exact phase read directly, over the source grid's nodes
and log-midpoints from a hand-over at N down to N = 5, piece by piece between declared points:
  today     sqrt(A) + (d/du of a cubic spline of R)/(1+z)
  ln-ratio  sqrt(A) exp(spline of ln(omega/sqrt(A)))
  diff      sqrt(A) + (spline of (1+z)(omega - sqrt(A)))/(1+z)
25 of the 50 production k on each model. No Ray, no store. About a minute on 8 processes. Run from the root:
    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python -B docs/handover/plan-checks-2026-12-24/phase_rate.py
"""

import sys
from math import expm1, sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "docs/handover/t-hand-over-place/scripts"),
    str(ROOT / "docs/handover/collocation-domain/scripts"),
]
DEPTHS = (0.0, 1.0, 1.5, 2.0)
BOTTOM = 5.0
MODELS = ("LambdaCDM", "QCD")


def work(job):
    import d28a_common as C
    import d28a_prod as D
    import p2_backgrounds as p2
    from ComputeTargets.BackgroundModel import _cosmology_break_points
    from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_leading
    from scipy.interpolate import make_interp_spline

    name, indices = job
    M = p2.model_bundle(name)
    model = M["model"]
    grid = sorted(float(z.z) for z in M["grid"])
    out = []
    for i in indices:
        kw, kx, _ = p2.exit_times(M["cosmo"], M["units"], p2.K_INV_MPC[i])
        kxs = C.ExitTimes(kx, M["cosmo"])
        k = kw.k
        with C.top_efolds(0):
            phase, _ = D.xp.cached_exact_phase(model, kxs, "Tk", model.z_sample)

        def lead(z):
            return sqrt(Tk_omegaEff_sq_leading(model, k, z))

        for N in DEPTHS:
            top, bottom = kxs.depth(N) * (1 - 1e-9), kxs.depth(BOTTOM)
            cuts = sorted(_cosmology_break_points(M["cosmo"], bottom, top))
            edges = [bottom, *cuts, top]
            worst = np.zeros(3)
            for a, b in zip(edges[:-1], edges[1:]):
                zs = np.array([z for z in grid if a * (1 + 1e-6) < z < b * (1 - 1e-6)])
                if len(zs) < 6:
                    continue
                u = np.log1p(zs)
                read = [phase.read(z) for z in zs]
                om = np.array([r.omega for r in read])
                A = np.array([lead(z) for z in zs])
                dR = make_interp_spline(u, [r.R for r in read]).derivative()
                ratio = make_interp_spline(u, np.log(om / A))
                diff = make_interp_spline(u, (om - A) * (1 + zs))
                mids = 0.5 * (u[1:] + u[:-1])
                for t in np.concatenate([u, mids]):
                    z = expm1(t)
                    exact, lz = phase.read(z).omega, lead(z)
                    d = dR(t) / (1 + z)
                    got = (
                        # R's sign convention: whichever sign of the correction is the rate's
                        min(abs(lz + d - exact), abs(lz - d - exact)),
                        abs(lz * np.exp(ratio(t)) - exact),
                        abs(lz + diff(t) / (1 + z) - exact),
                    )
                    worst = np.maximum(worst, np.array(got) / exact)
            out.append((name, N, *worst))
    return out


if __name__ == "__main__":
    jobs = [(m, list(range(c, 50, 8))) for m in MODELS for c in (1, 3, 5, 7)]
    with get_context("spawn").Pool(len(jobs)) as pool:
        rows = sum(pool.map(work, jobs, chunksize=1), [])
    print("RESULT worst relative error of omega, median / largest over 25 k")
    print("RESULT model      N     today              ln-ratio           diff")
    for m in MODELS:
        for N in DEPTHS:
            v = np.array([r[2:] for r in rows if r[:2] == (m, N)])
            assert len(v) == 25
            cells = "  ".join(f"{np.median(c):.1e} / {c.max():.1e}" for c in v.T)
            print(f"RESULT {m:10s} {N:3.1f}   {cells}")
