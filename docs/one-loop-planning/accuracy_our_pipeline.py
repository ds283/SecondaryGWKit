"""How accurate is this repository's source integral, end to end, on the same kernels as
`accuracy_fpt_pipeline.py` (exact radiation, x_c = k tau = 400)?

Production's `evaluate_QuadSource_integral` runs on the realistic fixture of
`ComputeTargets/tests/test_quadsource_integral.py`: production's exact-phase T and G rows, its
consumers' splines, its partition and Levin quadrature at the default rtol 1e-7. Unlike the
handover campaign's cells, the numerical T here is production's own solve (`RHS` of
TkNumericIntegration, DOP853, atol 1e-13, rtol 3e-11) from its initial condition T = 1, T' = 0 five
e-folds outside the horizon, and the total is scored against Kohri-Terada's integral from xb = 0,
so nothing is subtracted for where the integral starts.

  exact     exact T, G and f through the same quadrature: the quadrature's own error
  today     T handed over at x_T = 15.5, where production's stop is now, and G 3.5 e-folds inside
  planned   T and G handed over N = 1.5 e-folds inside the horizon (handover D10; not built yet)
  --start   how far out T has to start, and what limits the error after that (START, below)
  series    `planned`, with the solve started from T = 1 - y^2/10 (y = k c_s tau) instead of T = 1
            ([00-tk-superhorizon-ic-series]; not built)

E_kernel is |J - J_ref|/|J_ref|, as in `accuracy_fpt_pipeline.py`. The pipeline returns the kernel at
one response time, so J is recovered from two, x_c = 400 and 400 + pi/2; J is not quite constant
between them, so each is scored against its own reference and the two errors are combined.
"E less head" scores against the integral from the pipeline's own upper redshift instead.

Not production's: the uniform 100-per-decade grid, the constant-w background, the exact seeds of G.

    PYTHONPATH=. ./venv/bin/python docs/one-loop-planning/accuracy_our_pipeline.py --json OUT.json
"""

import argparse
import importlib
import json
import sys
import time
import warnings
from math import exp, log, pi, sqrt
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs/handover/t-hand-over-place/scripts"))

X_C = 400.0
CS = 1 / sqrt(3.0)
VARIANTS = ("exact", "today", "planned", "series")
DEPTH = {"exact": 1.5, "today": log(15.5 / CS), "planned": 1.5, "series": 1.5}
# x_G = k tau at which G hands over: 3.5 e-folds inside today, 1.5 when joined to T's (D7, D10)
G_CROSS = {v: exp(3.5 if v == "today" else 1.5) for v in VARIANTS}
# --start: what is left once T's starting condition is dealt with. Each entry is the e-folds outside
# the horizon where T starts, whether it starts from the series, the depth of both hand-overs, and
# the grid's density in units of production's.
START = {f"from {n}": (n, False, 1.5, 1) for n in (5, 6, 7, 8, 9)}
START |= {"from 8, 2x grid": (8, False, 1.5, 2), "series, 1x grid": (5, True, 1.5, 1)}
START |= {f"series, {d}x grid": (5, True, 1.5, d) for d in (2, 4)}
START["series, N=1.25, 2x"] = (5, True, 1.25, 2)
START_KERNELS = [(1.0, 0.5), (1.5, 0.0), (0.1, 0.5)]
KERNELS = [(t, 0.5) for t in (0.1, 0.3, 0.7, 1.0, 1.5, 3.0, 10.0, 30.0)]
KERNELS += [(0.7, 0.0), (1.5, 0.0)]


# analytic_integral is a diagnostic beside the total, which it does not enter; it costs 10 s a cell
SKIPPED = dict(value=0.0, abserr=0.0, converged=True, elapsed=0.0, metadata={})


class Quiet:
    notify_available = False

    def notify_new_RHS_time(self, t):
        pass


def solve_T(model, k, z_top, z_bottom, series):
    from scipy.integrate import solve_ivp

    from ComputeTargets.TkNumericIntegration import RHS

    T0, dT0 = 1.0, 0.0
    if series:
        y = k * CS * model.tau(z_top)
        T0, dT0 = 1 - y * y / 10, y / 5 * k * CS / model.Hubble(z_top)
    return solve_ivp(
        RHS,
        (z_top, z_bottom),
        [T0, dT0],
        method="DOP853",
        dense_output=True,
        atol=1e-13,
        rtol=3e-11,
        args=(model, k, Quiet()),
    ).sol


def reference(u, v, x, x_min):
    """x I(u, v, x) from xb = 0, the part below x_min, and |J| there."""
    import accuracy_fpt_pipeline as F

    J = np.zeros(2)
    parts = []
    for lo, hi in ((0.0, x_min), (x_min, x)):
        eta, w = F.gauss_grid(lo, hi, max(1.0, CS * max(u, v)))
        P1, D1 = F.phi(u * eta)
        P2, D2 = F.phi(v * eta)
        g = w * F.source_times_a(eta, P1, u * D1, P2, v * D2)
        parts.append(np.array([np.dot(g, np.sin(eta)), np.dot(g, np.cos(eta))]))
    J = parts[0] + parts[1]
    at_x = lambda P: P[1] * np.sin(x) - P[0] * np.cos(x)
    return at_x(J), at_x(parts[0]), float(np.hypot(*J))


def cell(job):
    t, s, x, variant, rtol = job
    warnings.simplefilter("ignore")
    import d28a_cells as A
    import d28a_common as C
    from ComputeTargets.QuadSource import source_function

    Case = A.D.Case
    # the package exports the class under the name of its module
    QSI = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    from ComputeTargets.tests.test_quadsource_integral import Shape
    from ComputeTargets.tests.test_tk_source_functions import (
        Fixture,
        PRODUCTION_SAMPLES_PER_LOG10Z,
    )

    t0 = time.time()
    k = 1.0e4
    if variant in START:
        start, series, N, density = START[variant]
    else:
        start, series, N, density = 5, variant == "series", DEPTH[variant], 1
    samples = density * PRODUCTION_SAMPLES_PER_LOG10Z
    u, v = (t + s + 1) / 2, (t - s + 1) / 2
    v, u = u, v  # r is the larger leg, as in the fixture's shapes
    shape = Shape(
        "acc",
        k=k,
        q=u * k,
        r=v * k,
        G_cross_x=exp(N) if variant in START else G_CROSS[variant],
    )
    x_resp = v * CS * x
    w = 1.0 / 3.0
    Case._fixtures, Case._production_fixtures = {}, {}
    for kk in {shape.q, shape.r}:
        Case._fixtures[(w, kk)] = Fixture(
            w,
            k=kk,
            x_max=max(1e3, 1.05 * x_resp * kk / shape.r),
            efolds_subh=N,
            efolds_suph=float(start),
            numeric_samples=samples,
            WKB_samples=samples,
        )
    solved = {}

    def f_solved(self, z):
        vals = []
        for kk in (self.shape.q, self.shape.r):
            sol, top = solved[kk]
            vals.append((1.0, 0.0) if z > top else sol(z))
        (Tq, dq), (Tr, dr) = vals
        return source_function(Tq, Tr, dq, dr, z, self.w)["source"]

    patches = [
        C.top_efolds(0),
        mock.patch.object(QSI, "analytic_integral", lambda *a, **kw: SKIPPED),
    ]
    if variant != "exact":
        z_init_of = {}
        for kk in {shape.q, shape.r}:
            P = Case.production_fixture(Case._fixtures[(w, kk)])
            z_init_of[float(kk)] = P.crossover_z
            top = P.z_numeric[0]
            low = exp(log(1 + P.z_numeric_below[-1]) - 0.5) - 1
            sol = solve_T(P.model, kk, top, low, series)
            solved[kk] = (sol, top)
            for value in P.Tk_numeric.values:
                value.T, value.Tprime = (float(q) for q in sol(value.z.z))
        gk_log = []
        patches += [
            A.Swap28a(z_init_of),
            mock.patch.object(A.gs, "Exit", A.gk_exit_factory(A.gs.Exit, gk_log)),
            mock.patch.object(Case, "f_exact", f_solved),
        ]
    for p in patches:
        p.__enter__()
    try:
        case = Case(b=0.0, shape=shape, x_resp=x_resp, exact=variant == "exact")
        out = case.run(atol=1e-45, rtol=rtol)
    finally:
        for p in reversed(patches):
            p.__exit__(None, None, None)
    x_true = k * case.model.tau(case.z_resp)
    x_min = k * case.model.tau(case.z_source_max)
    xI, head, J = reference(u, v, x_true, x_min)
    # The oracle's normalisation: total = -(9/8) I/k^2 (KOHRI-TERADA-ORACLE.md)
    code_xI = float(out["total"]) * k * k * x_true
    return dict(
        t=t,
        s=s,
        u=u,
        v=v,
        x=x_true,
        variant=variant,
        rtol=rtol,
        code_xI=code_xI,
        xI=xI,
        head=head,
        J=J,
        G_phase=type(case.gk).__name__,
        abserr=float(out["total_abserr"]) * k * k * x_true,
        wall=time.time() - t0,
    )


def guarded(job):
    try:
        return cell(job)
    except Exception as exc:  # recorded, not hidden: the table prints the failure
        import traceback

        return dict(
            zip(("t", "s", "x", "variant", "rtol"), job),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )


def summarise(rows):
    """E_kernel and |J|^2's error per kernel, from the two response times."""
    good = {}
    for q in rows:
        if "error" in q:
            print("FAILED", q["t"], q["s"], q["x"], q["variant"], q["error"])
            continue
        good.setdefault((q["t"], q["s"], q["variant"], q["rtol"]), []).append(q)
    table = []
    for (t, s, variant, rtol), pair in good.items():
        if len(pair) != 2:
            continue
        err = np.array([q["code_xI"] / (-9 / 8) - q["xI"] for q in pair])
        head = np.array([q["head"] for q in pair])
        J = np.array([q["J"] for q in pair])
        table.append(
            dict(
                t=t,
                s=s,
                variant=variant,
                rtol=rtol,
                E_kernel=float(np.hypot(*(err / J))),
                E_less_head=float(np.hypot(*((err + head) / J))),
                wall=sum(q["wall"] for q in pair),
            )
        )
    variants = (
        VARIANTS if any(q["variant"] in VARIANTS for q in table) else tuple(START)
    )
    if variants != VARIANTS:
        print(
            "| variant | "
            + " | ".join(f"t={t:g}, s={s:g}" for t, s in START_KERNELS)
            + " |"
        )
        print("|---" * (len(START_KERNELS) + 1) + "|")
        got = {(q["variant"], q["t"], q["s"]): q for q in table}
        for v in variants:
            row = [got[(v, t, s)] for t, s in START_KERNELS if (v, t, s) in got]
            cells = [f"{q['E_less_head']:.1e} ({q['E_kernel']:.0e})" for q in row]
            print(f"| {v} | " + " | ".join(cells) + " |")
        print(
            "error over the code's own range (and with the missing start of the integral)"
        )
        return table
    for column in ("E_kernel", "E_less_head"):
        print(f"\n{column} at rtol 1e-7")
        print(f"{'t':>6} {'s':>4}" + "".join(f"{v:>10}" for v in VARIANTS))
        got = {
            (q["t"], q["s"], q["variant"]): q[column] for q in table if q["rtol"] > 1e-8
        }
        for t, s in sorted({key[:2] for key in got}, key=lambda q: (q[1], q[0])):
            line = [got.get((t, s, v)) for v in VARIANTS]
            print(
                f"{t:6g} {s:4g}"
                + "".join(f"{'-':>10}" if e is None else f"{e:10.1e}" for e in line)
            )
        for name, pick in (("median", np.median), ("largest", np.max)):
            line = [[got[key] for key in got if key[2] == v] for v in VARIANTS]
            print(
                f"{name:>11}"
                + "".join(f"{pick(e):10.1e}" if e else f"{'-':>10}" for e in line)
            )
    tight = [q for q in table if q["rtol"] < 1e-8]
    for q in tight:
        print(
            f"rtol {q['rtol']:g} t={q['t']:g} {q['variant']}: {q['E_less_head']:.1e} less head"
        )
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument(
        "--known-cell",
        action="store_true",
        help="only 28a's worst cell (`together`, x_resp 980, N = 3.5: -3.1e-3 of the total)",
    )
    ap.add_argument("--start", action="store_true", help="the START table")
    ap.add_argument("--quick", action="store_true", help="one kernel only")
    a = ap.parse_args()
    if a.known_cell:
        DEPTH["today"] = 3.5
        q = cell((1.0, 2 / 11, 980 / (12 / 11) / CS, "today", 1e-7))
        relative = (q["code_xI"] / (-9 / 8) - q["xI"] + q["head"]) / q["xI"]
        print(
            f"28a's cell: {relative:.2e} of the total, {relative * q['xI'] / q['J']:.1e} of |J|"
        )
        return
    kernels = [(1.0, 0.5)] if a.quick else KERNELS
    jobs = [
        (t, s, x, var, 1e-7)
        for t, s in kernels
        for x in (X_C, X_C + pi / 2)
        for var in VARIANTS
    ]
    if not a.quick:
        jobs += [
            (t, 0.5, x, "series", 1e-10)
            for t in (0.3, 3.0)
            for x in (X_C, X_C + pi / 2)
        ]
    if a.start:
        times = (X_C, X_C + pi / 2)
        jobs = [
            (t, s, x, v, 1e-7) for v in START for t, s in START_KERNELS for x in times
        ]
    with get_context("spawn").Pool(a.processes, maxtasksperchild=8) as pool:
        rows = pool.map(guarded, jobs, chunksize=1)
    print(f"{len(rows)} cells, {sum('error' in r for r in rows)} failed")
    result = dict(cells=rows, table=summarise(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
