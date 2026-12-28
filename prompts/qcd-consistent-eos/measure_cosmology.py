"""
Prompt 02's Q1 to Q6: what the registered QCD_Consistent_Cosmology gives the pipeline, beside QCD_Cosmology,
and whether either old cosmology moved. Production's own functions, at each cosmology's own anchor, on
production's 50 k. No Ray, no datastore.

Q1 is `dump`, run once in a tree without the change and once in a tree with it, then `compare`:

    cd TREE; PYTHONPATH=. OMP_NUM_THREADS=1 PYTHON THIS_FILE dump FILE.json      (a minute)
    PYTHON THIS_FILE compare BEFORE.json AFTER.json

Q2 to Q6, and why Q3's difference at k = 3e8/Mpc is larger than at the others (a minute):

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_cosmology.py measure

`dump` and `measure` import from the directory they are run in. Q3 to Q6 are plan-checks/third_cosmology.py's
functions, pointed at the registered class.
"""

import contextlib
import copy
import inspect
import io
import json
import sys
import time
from math import exp, expm1, log, log1p
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np

TREE = Path.cwd()
for path in (
    "docs/handover/collocation-domain/scripts",
    "prompts/perturbation-sound-speed",
    "prompts/qcd-consistent-eos/plan-checks",
):
    sys.path.insert(0, str(TREE / path))

NAMES = ("QCD_Cosmology", "QCD_Consistent")
KS = np.logspace(5, np.log10(3e8), 50)
HALF = np.sqrt(KS[1:] * KS[:-1])
K_PHASE = (1e5, 1e6, 2e6, 2.449e7, 3e8)
WORKERS = 7


# --------------------------------------------------------------------------------------------- Q1


def plain(x, name=""):
    """
    Every field of x in a form that keeps every bit: floats as hex, objects as their fields. Wall
    times, and references to other stored objects, are left out.
    """
    if isinstance(x, (bool, int, str, type(None))):
        return x
    if isinstance(x, (float, np.floating)):
        return float(x).hex()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items() if "time" not in str(k)}
    # before the plain tuple, so that a named tuple's times are known by name
    if hasattr(x, "_asdict"):
        return plain(x._asdict())
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if type(x).__name__ == "redshift":
        return x.z.hex()
    skip = ("_solver_labels", "_model_proxy", "_k_exit", "_z_sample", "_z_source")
    return {k: plain(v) for k, v in vars(x).items() if k not in skip and "time" not in k}  # fmt: skip


def quiet(f, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


def functions_of_z(obj):
    """The public methods of obj that take one redshift."""
    found = {}
    for name in dir(type(obj)):
        f = getattr(type(obj), name)
        if not name.startswith("_") and inspect.isfunction(f):
            if list(inspect.signature(f).parameters) == ["self", "z"]:
                found[name] = getattr(obj, name)
    return found


def stored(job):
    """One T and one G, through the shipped constructor, payload function and store()."""
    import p2_backgrounds as p2

    from ComputeTargets.tests import gk_exact_phase_standin as gs
    from ComputeTargets.tests import tk_exact_phase_standin as ts
    from CosmologyConcepts import redshift

    name, k = job
    model, c, units, grid = quiet(p2.build_model, name)
    kx = p2.exit_times(c, units, k)[1]
    proxy = p2._Proxy(model)
    run = p2.numeric_T_stop(model, grid, kx)
    z0, T0, Tp0 = run["z"], run["T"], run["Tprime"]
    below = grid.truncate(min(kx.z_exit_subh_e3, z0), keep="lower")
    T = ts.TkWKBIntegration(
        payload=None, solver_labels=ts.Labels(), model=proxy, k=kx, numeric_serial=1,
        z_init=z0, T_init=T0, Tprime_init=Tp0, z_sample=below,
    )  # fmt: skip
    T._compute_ref = lambda: ts.TK_MODULE.Tk_WKB_payload(proxy, kx, z0, T0, Tp0, below)
    top = grid.truncate(kx.z_exit_subh_e3, keep="lower")
    source = redshift(store_id=900001, z=top.max.z, is_source=True)
    G = gs.GkWKBIntegration(
        payload=None, solver_labels=ts.Labels(), model=proxy, k=kx, z_source=source, numeric_serial=None,
        z_init=None, G_init=0.0, Gprime_init=1.0, z_sample=top,
    )  # fmt: skip
    G._compute_ref = lambda: gs.GK_MODULE.Gk_WKB_payload(proxy, kx, top.max.z, 0.0, 1.0, top)  # fmt: skip
    out = {}
    for sector, module, obj in (("T", ts.TK_MODULE, T), ("G", gs.GK_MODULE, G)):
        with mock.patch.object(module, "ray", ts.FakeRay):
            assert obj.store() is True
        out[f"{name}/{sector} at k = {k:.4g}"] = plain(obj)
    return out


def dump_background(name):
    import p2_backgrounds as p2

    model, c, units, grid = quiet(p2.build_model, name)
    z = np.concatenate([[0.0], np.geomspace(1e-3, 0.99e20, 1999)])
    out = {f"{name}/function {n}": plain([f(float(q)) for q in z]) for n, f in functions_of_z(c).items()}  # fmt: skip
    numbers = {
        n: getattr(c, n)
        for n, v in inspect.getmembers(type(c))
        if isinstance(v, property) and isinstance(getattr(c, n), (float, int, str))
    }
    out[f"{name}/numbers"] = plain(numbers)
    if hasattr(c, "integration_break_points"):
        out[f"{name}/break points"] = plain(
            [c.integration_break_points(0.1, 1e19, kind=q) for q in ("all", "discontinuity")]  # fmt: skip
        )
        eos = c._eos if hasattr(c, "_eos") else None
        if eos is not None:
            T = np.geomspace(1e-13, 1e7, 2000) * units.GeV
            for n in ("G", "Gs", "w", "cs2", "dlnGs_dlnT"):
                out[f"{name}/equation of state {n}"] = plain([getattr(eos, n)(t) for t in T])  # fmt: skip
    out[f"{name}/source grid"] = plain(grid.as_float_list())
    out[f"{name}/background values"] = plain(model.values)
    inside = np.geomspace(0.11, 0.99 * grid.max.z, 2000)
    for n, f in model.functions._asdict().items():
        out[f"{name}/background function {n}"] = plain([f(float(q)) for q in inside])
    return out


def dump(path):
    jobs = [(n, k) for n in ("QCD", "LambdaCDM") for k in reversed(K_PHASE)]
    with get_context("spawn").Pool(WORKERS) as pool:
        a = pool.map_async(stored, jobs, chunksize=1)
        b = pool.map_async(dump_background, ("QCD", "LambdaCDM"), chunksize=1)
        out = {}
        for part in a.get() + b.get():
            out |= part
    Path(path).write_text(json.dumps(out))
    print(f"{len(out)} parts in {path}")


def leaves(x, at=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{at}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{at}[{i}]")
    else:
        yield at, x


def compare(before, after):
    a, b = (json.loads(Path(p).read_text()) for p in (before, after))
    print(f"parts in only one of the two: {sorted(set(a) ^ set(b)) or 'none'}")
    total = moved = 0
    for name in sorted(set(a) & set(b)):
        x, y = dict(leaves(a[name])), dict(leaves(b[name]))
        bad = [k for k in x.keys() | y.keys() if x.get(k, "absent") != y.get(k, "absent")]  # fmt: skip
        total, moved = total + len(x), moved + len(bad)
        print(f"{name:44s} {len(x):7d} values, {len(bad)} differ {sorted(bad)[:3] or ''}")  # fmt: skip
    print(f"Q1: {moved} of {total} values differ")


# --------------------------------------------------------------------------------------- Q2 to Q6


def use(name, junction=None):
    """third_cosmology.use, for the registered class. The junction is the class's own."""
    import third_cosmology as P

    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )

    P.QCD_module.QCD_Cosmology = P.REAL if name == "QCD_Cosmology" else QCD_Consistent_Cosmology  # fmt: skip
    P.use = use


def of_plan_check(job):
    """One of third_cosmology's measurements. An exception is returned as text."""
    import third_cosmology as P

    what, *args = job
    use(args[0])
    try:
        return P.start(tuple(args)) if what == "start" else getattr(P, what)(*args)
    except Exception as e:
        return f"{args}: REFUSED, {type(e).__name__}: {str(e)[:110]}"


def accept(job):
    """Q2: one solve, as production makes it, except that a refusal is reported."""
    import p2_backgrounds as p2
    import third_cosmology as P

    import ComputeTargets.exact_phase as X

    name, sector, k = job
    use(name)
    try:
        model, c, units, grid = quiet(P.model_of, name)
        kx = p2.exit_times(c, units, k)[1]
        r = X.build_exact_phase(model, kx, sector, grid, refuse=False)
    except Exception as e:
        return job, type(e).__name__, 0, 0.0, 0
    why = "depth" if r.kc.failed else "strict" if not r.kc.strict.holds else r.K.status
    return (
        job,
        "" if r.passed else why,
        max(iv.depth for iv in r.kc.intervals),
        float(r.kc.strict.max_cond_accepted),
        r.settings["junction_efolds"],
    )


def exact_derivatives(model, c, which=("epsilon", "cs2"), h=2e-3):
    """
    model, with epsilon and its derivative, or that of c_s^2, or both, taken from the cosmology's own H and
    c_s^2 by five-point differences in u = ln(1 + z), in place of splines through samples. Only for a
    cosmology without break points.
    """

    def d(f, u):
        return (f(u - 2 * h) - 8 * f(u - h) + 8 * f(u + h) - f(u + 2 * h)) / (12 * h)

    def eps(u):
        return d(lambda v: log(c.Hubble(expm1(v))), u)

    def cs2(u):
        return c.wPerturbations(expm1(u))

    new = {}
    if "epsilon" in which:
        new["epsilon"] = lambda z: eps(log1p(z))
        new["d_epsilon_dz"] = lambda z: d(eps, log1p(z)) / (1 + z)
    if "cs2" in which:
        new["d_wPerturbations_dz"] = lambda z: d(cs2, log1p(z)) / (1 + z)
    other = copy.copy(model)
    other._functions = model.functions._replace(**new)
    return other


def why(job):
    """
    Q3's difference taken apart, on QCD_Consistent. T on the exact phase and T from its own equation, each
    with production's splined derivatives or with differenced ones, and the equation at two tolerances.
    """
    import p2_backgrounds as p2
    import third_cosmology as P
    from scipy.integrate import solve_ivp

    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    k = job
    use("QCD_Consistent")
    model, c, units, grid = quiet(P.model_of, "QCD_Consistent")
    kx = p2.exit_times(c, units, k)[1]
    run = p2.numeric_T_stop(model, grid, kx)
    z0, lnk = run["z"], log(kx.k.k)
    sample = grid.truncate(min(kx.z_exit_subh_e3, z0), keep="lower")
    top = grid.truncate(kx.z_exit_subh_e3, keep="lower")
    z = np.array(sample.as_float_list())
    keep = z > kx.z_exit_subh_e6
    u = np.log1p(z)[keep]
    exact = exact_derivatives(model, c)

    def phase_T(m):
        q = Tk_WKB_payload(p2._Proxy(m), kx, z0, run["T"], run["Tprime"], sample)["values"]  # fmt: skip
        return np.array([[v["T_WKB"], abs(v["M"])] for v in q]).T

    def phase_G(m):
        q = Gk_WKB_payload(p2._Proxy(m), kx, top.max.z, 0.0, 1.0, top)["values"]
        return np.array([[v["G_WKB"], abs(v["amplitude"])] for v in q]).T

    def equation(m, rtol, atol):
        F = m.functions

        def rhs(N, y):
            q = expm1(-N)
            a, e = F.wPerturbations(q), F.epsilon(q)
            mass = 3 * (1 + a) - 2 * e + a * exp(2 * (lnk - N - log(F.Hubble(q))))
            return [y[1], -(4 - e + 3 * a) * y[1] - mass * y[0]]

        s = [run["T"], -(1 + z0) * run["Tprime"]]
        r = solve_ivp(rhs, (-log1p(z0), -u[-1]), s, method="DOP853", rtol=rtol, atol=atol, t_eval=np.minimum(-u, -u[-1]))  # fmt: skip
        return r.y[0]

    T, M = phase_T(model)
    T_exact = phase_T(exact)[0]
    of_eps, of_cs2 = (phase_T(exact_derivatives(model, c, (n,)))[0] for n in ("epsilon", "cs2"))  # fmt: skip
    G, A = phase_G(model)
    tight = equation(model, 1e-13, 1e-18)
    gap = lambda a, b: f"{(np.abs(a - b) / M[keep]).max():.1e}"
    every = lambda a, b, m: f"{(np.abs(a - b) / m).max():.1e}"
    i = int((np.abs(T[keep] - tight) / M[keep]).argmax())
    T_at = lambda v: c.T_photon(expm1(v)) / units.GeV
    return (
        f"k = {k:.4g}/Mpc, T from {T_at(u[0]):.3g} to {T_at(u[-1]):.3g} GeV, fractions of the envelope\n"
        f"  the check's own integration: phase against equation {gap(T[keep], equation(model, 1e-11, 1e-14))} at rtol 1e-11, {gap(T[keep], tight)} at 1e-13; largest at {T_at(u[i]):.3g} GeV\n"
        f"  both with exact derivatives, the same hand-over: {gap(T_exact[keep], equation(exact, 1e-13, 1e-18))}\n"
        f"  the phase alone, splined against exact, to z = 0.1: T {every(T, T_exact, M)} (epsilon's splines alone {every(of_cs2, T_exact, M)}, c_s^2's alone {every(of_eps, T_exact, M)}); G {every(G, phase_G(exact)[0], A)}"
    )


def splines(name):
    """
    How far the background's splined derivatives are from five-point differences of the cosmology's own
    functions, for T from 0.05 to 1 GeV and away from break points: at the grid's nodes, and anywhere.
    """
    import third_cosmology as P

    use(name)
    model, c, units, grid = quiet(P.model_of, name)
    exact = exact_derivatives(model, c).functions
    cuts = [float(q) for q in c.integration_break_points(1e5, 1e19, kind="all")]
    inside = lambda q: 0.05 < c.T_photon(q) / units.GeV < 1 and all(abs(log1p(q) - x) > 0.05 for x in cuts)  # fmt: skip
    nodes = [q for q in grid.as_float_list() if inside(q)]
    between = [q for q in np.expm1(np.linspace(log1p(nodes[-1]), log1p(nodes[0]), 8001)) if inside(q)]  # fmt: skip
    out = []
    for label, n in (("(1+z) epsilon'", "d_epsilon_dz"), ("(1+z) (c_s^2)'", "d_wPerturbations_dz")):  # fmt: skip
        f, e = getattr(model.functions, n), getattr(exact, n)
        a, b = (max(abs((1 + q) * (f(q) - e(q))) for q in points) for points in (nodes, between))  # fmt: skip
        size = max(abs((1 + q) * e(q)) for q in nodes)
        out.append(f"{label} {a:.1e} at the nodes, {b:.1e} anywhere, of {size:.2f}")
    step = np.median(-np.diff(np.log1p(nodes)))
    return f"{name:15s} node spacing {step:.4f}: " + "; ".join(out)


def safely(job):
    f, *args = job
    clock = time.perf_counter()
    try:
        return quiet(globals()[f], *args)
    except Exception as e:
        return f"{args}: {type(e).__name__}: {str(e)[:200]} after {time.perf_counter() - clock:.0f} s"


def measure():
    with get_context("spawn").Pool(WORKERS) as pool:
        run = lambda jobs, n=1: pool.map_async(safely, jobs, chunksize=n)
        p = run([("of_plan_check", ("_phases", n, k)) for k in reversed(K_PHASE) for n in NAMES])  # fmt: skip
        w = run([("why", 3e8), ("why", 2.449e7)] + [("splines", n) for n in NAMES])
        g = run([("of_plan_check", ("grid_and_tables", n)) for n in NAMES])
        a = run([("accept", (n, s, k)) for n in NAMES for s in ("Tk", "Gk") for k in np.append(KS, HALF)], 6)  # fmt: skip
        s = run([("of_plan_check", ("start", n, k)) for n in NAMES for k in KS], 5)
        p, w, g, a, s = (r.get() for r in (p, w, g, a, s))
    print("## Q2. The exact phase at the 50 production k and the 49 between: refused (why); deepest bisection (limit 6); largest condition number (limit 1e4)")  # fmt: skip
    for n in NAMES:
        for sector in ("Tk", "Gk"):
            v = [r for r in a if r[0][:2] == (n, sector)]
            bad = [(f"{r[0][2]:.4g}", r[1]) for r in v if r[1]]
            print(f"{n:15s} {sector} junction {sorted({r[4] for r in v})}: {len(bad)} of {len(v)} {bad or ''}; {max(r[2] for r in v)}; {max(r[3] for r in v):.1e}")  # fmt: skip
    print("\n## Q3. T on the exact phase against its own equation, integrated separately")  # fmt: skip
    print("\n".join(sorted(p, key=lambda t: (t.split()[0] != "QCD_Cosmology", float(t.split("k =")[1].split(":")[0]) if "k =" in t else 0))))  # fmt: skip
    print("\n## Q3. Where the difference comes from")
    print("\n".join(w))
    print("\n## Q4 and Q5. The source grid and the background tables")
    print("\n".join(f"{n}\n  {r}" for n, r in zip(NAMES, g)))
    print("\n## Q6. T at horizon crossing from 5 and 8 e-folds outside, against 11: median / largest over 50 k")  # fmt: skip
    for n in NAMES:
        v = np.abs([r[1] for r in s if r[0] == n])
        for i, label in enumerate(("5, w = wBackground", "5, w from H", "8, w = wBackground", "8, w from H")):  # fmt: skip
            print(f"{n:15s} {label:20s} {np.median(v[:, i]):.1e} / {v[:, i].max():.1e}")


if __name__ == "__main__":
    {"dump": dump, "compare": compare, "measure": measure}[sys.argv[1]](*sys.argv[2:])
