"""
Prompt 02's plan check: at which degree of the fit, and which depth of its junction, the exact phase accepts
the third cosmology. The 50 production k, and the 49 half-way between them. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/exact_phase_scan.py TABLE
"""

import contextlib
import io
import os
import sys
import tempfile
from collections import Counter
from math import log1p
from multiprocessing import get_context

import numpy as np
from third_cosmology import VARIANTS, model_of, refit, use

DEGREES = (6, 7, 8, 9, 10)
KS = np.logspace(5, np.log10(3e8), 50)
SETS = {"production": KS, "half-way": np.sqrt(KS[1:] * KS[:-1])}


def solve(name, junction, sector, k):
    import p2_backgrounds as p2

    import ComputeTargets.exact_phase as X

    use(name, junction)
    with contextlib.redirect_stdout(io.StringIO()):
        if name == "LambdaCDM":
            model, c, units, grid = p2.build_model("LambdaCDM")
        else:
            model, c, units, grid = model_of(name)
        kx = p2.exit_times(c, units, k)[1]
        return grid, X.build_exact_phase(model, kx, sector, grid, refuse=False)


def case(job):
    # an exception is returned as text: a KummerSolveError does not survive the trip back
    try:
        _, r = solve(*job[1:])
    except Exception as e:
        return job, type(e).__name__, 0, 0.0
    why = "depth" if r.kc.failed else "strict" if not r.kc.strict.holds else r.K.status
    return (
        job,
        "" if r.passed else why,
        max(iv.depth for iv in r.kc.intervals),
        float(r.kc.strict.max_cond_accepted),
    )


def moved(job):
    """How far alpha and the phase move when the junction goes from 5 e-folds to 6, on every node below 6"""
    name, sector, k = job
    (grid, a), (_, b) = (solve(name, j, sector, k) for j in (5, 6))
    z = [q for q in grid.as_float_list() if log1p(q) < b.junction.t_j]
    A, B = ([p.read(q) for q in z] for p in (a, b))
    d = np.array([v.R - u.R for u, v in zip(A, B)])
    o = np.array([v.omega / u.omega - 1 for u, v in zip(A, B)])
    return name, sector, float(np.ptp(d)), float(np.abs(o).max())


def main():
    scratch = tempfile.TemporaryDirectory()
    os.environ[VARIANTS] = scratch.name
    refit(sys.argv[1], DEGREES, scratch.name)
    runs = [("QCD_Cosmology", 5, "production")]
    runs += [(f"degree {d}", j, "production") for j in (5, 6) for d in DEGREES]
    runs += [(f"degree {d}", 6, "half-way") for d in (7, 8, 9)]
    jobs = [(s, n, j, sec, k) for n, j, s in runs for sec in ("Tk", "Gk") for k in SETS[s]]  # fmt: skip
    pairs = [(n, sec, k) for n in ("LambdaCDM", "QCD_Cosmology") for sec in ("Tk", "Gk") for k in KS[::3]]  # fmt: skip
    with get_context("spawn").Pool(7) as pool:
        m = pool.map_async(moved, pairs, chunksize=4)
        found = pool.map(case, jobs, chunksize=10)
        m = m.get()
    print("cosmology, junction, k: refused of the number tried (why); deepest bisection (limit 6); largest condition number (limit 1e4)")  # fmt: skip
    for n, j, s in runs:
        for sec in ("Tk", "Gk"):
            v = [r for r in found if r[0][:4] == (s, n, j, sec)]
            bad = Counter(r[1] for r in v if r[1])
            print(f"{n:14s} e{j} {s:10s} {sec}: {sum(bad.values()):2d} of {len(v)} {dict(bad) or ''}; {max(r[2] for r in v)}; {max(r[3] for r in v):.1e}")  # fmt: skip
    print("\nThe junction moved from 5 to 6 e-folds, 17 k, nodes below it: largest spread of the change in R [rad], in ln omega")  # fmt: skip
    for n in ("LambdaCDM", "QCD_Cosmology"):
        for sec in ("Tk", "Gk"):
            v = [r for r in m if r[:2] == (n, sec)]
            print(f"{n:14s} {sec}: {max(r[2] for r in v):.1e} {max(r[3] for r in v):.1e}")  # fmt: skip


if __name__ == "__main__":
    main()
