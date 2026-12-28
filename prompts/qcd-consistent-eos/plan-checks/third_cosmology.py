"""
Prompt 02's plan check: what the third cosmology gives the pipeline, before it is registered.
The class of prompt 01 inside LambdaCDM_GenericEOS, beside QCD_Cosmology, each at its own anchor, with
production's functions and production's 50 k. "degree 6" is construction 1, as committed; "degree 8" is the
same fit at degree 8, with the exact phase's junction 6 e-folds inside. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/third_cosmology.py TABLE

TABLE is Saikawa & Shirai's table (see tools/build_qcd_consistent_eos.py). exact_phase_scan.py imports this.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
from math import exp, expm1, fsum, log, log1p, sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for path in (
    "docs/handover/collocation-domain/scripts",
    "prompts/perturbation-sound-speed",
):
    sys.path.insert(0, str(REPO / path))

import CosmologyModels.GenericEOS.QCD_Cosmology as QCD_module
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS

NAMES = ("QCD_Cosmology", "degree 6", "degree 8")
JUNCTION = {"degree 8": 6}
VARIANTS = "QCD_CONSISTENT_VARIANTS"  # the directory of refitted coefficient files
K_PHASE = (1e5, 1e6, 2e6, 2.449e7, 3e8)
REAL = QCD_module.QCD_Cosmology
_models = {}


def refit(table, degrees, folder):
    """Write construction 1's fit at each degree, every other setting unchanged."""
    import tools.build_qcd_consistent_eos as tool

    rows = tool.read_table(Path(table))
    committed = json.loads(tool.DATA_FILE.read_text())
    knots = tool.standard_knots(rows, committed["settings"]["delta"])
    for degree in degrees:
        new = tool.fit(rows, *knots, degree=degree)
        document = dict(committed, settings=dict(committed["settings"], degree=degree))
        for n, s in (("pressure", new.pressure), ("entropy", new.entropy)):
            document[n] = {"knots": s.t.tolist(), "coefficients": s.c.tolist()}
        (Path(folder) / f"degree {degree}.json").write_text(json.dumps(document))


def consistent(name):
    """The wrapper prompt 02 will write, on the fit named."""
    path = Path(os.environ[VARIANTS]) / f"{name}.json"

    class Consistent(LambdaCDM_GenericEOS):
        def __init__(self, store_id, units, params, max_z=1e20):
            eos = QCD_Consistent_EOS(units, data_file=path)
            LambdaCDM_GenericEOS.__init__(self, store_id, eos, units, params, max_z=max_z)  # fmt: skip

    return Consistent


def use(name, junction=None):
    """Make every later import of QCD_Cosmology in this process give the cosmology named."""
    import ComputeTargets.exact_phase as X

    QCD_module.QCD_Cosmology = REAL if name == "QCD_Cosmology" else consistent(name)
    X.JUNCTION_EFOLDS = junction or JUNCTION.get(name, 5)


def model_of(name):
    """BackgroundModel at production's own anchor and grid, as p2_backgrounds.build_model does."""
    if name not in _models:
        import ComputeTargets.tests.wkb_reference as W
        import p2_backgrounds as p2
        from CosmologyModels.LambdaCDM import Planck2018
        from Units import Mpc_units

        use(name)
        c = QCD_module.QCD_Cosmology(0, units=Mpc_units(), params=Planck2018(), max_z=1e20)  # fmt: skip
        W.PRODUCTION_Z_INIT_QCD = p2.exit_times(c, Mpc_units(), 3e8)[2]["z_exit_suph_e5"]  # fmt: skip
        _models[name] = p2.build_model("QCD")
    return _models[name]


def grid_and_tables(name):
    import ComputeTargets.tests.wkb_reference as W
    from CosmologyConcepts import redshift_grid_digest

    model, c, units, grid = model_of(name)
    z = np.array(grid.as_float_list())
    out = [
        f"T today {c.T_photon(0.0) / units.Kelvin:.6f} K; equality at z = {c.z_matter_radiation_equality:.4f}"
    ]
    kinds = [len(c.integration_break_points(0.1, z[0], kind=q)) for q in ("all", "discontinuity")]  # fmt: skip
    report = {}
    base = W.build_z_sample(z[0], 0.1, 100).z_values
    W.main_py_grid_helpers()["source_grid_spacing_profile"](
        c, base, [float(k) / units.Mpc for k in W.PRODUCTION_K_GRID_INV_MPC], report=report  # fmt: skip
    )
    out.append(
        f"anchor z_e5(3e8/Mpc) = {float(z[0])!r}; break points {kinds}; source grid {len(z)} nodes, digest "
        f"{redshift_grid_digest(z)}, response grid {len(grid.winnow(sparseness=12))}, descending "
        f"{bool(np.all(np.diff(z) < 0))}, least separation {(-np.diff(z) / z[:-1]).min():.1e}; guarded nodes {report['guarded']}"
    )

    # each table against 20-point Gauss on each interval, split at declared points
    x, w = np.polynomial.legendre.leggauss(20)
    cuts = [float(q) for q in c.integration_break_points(0.1, z[0], kind="all")]
    f = {
        "tau": lambda q: 1.0 / c.Hubble(q),
        "cs_tau": lambda q: sqrt(c.wPerturbations(q)) / c.Hubble(q),
        "friction_F": lambda q: 1.5 * (1 + c.wPerturbations(q)) / (1 + q),
    }
    ref = {q: [] for q in f}
    for hi, lo in zip(z[:-1], z[1:]):
        width, u0 = log1p((hi - lo) / (1 + lo)), log1p(lo)
        edges = [0.0] + [q - u0 for q in cuts if 0 < q - u0 < width] + [width]
        s = {q: 0.0 for q in f}
        for a, b in zip(edges[:-1], edges[1:]):
            for xi, wi in zip(x, w):
                t = (a + b) / 2 + (b - a) / 2 * xi
                q = lo + (1 + lo) * expm1(t)
                for n in f:
                    s[n] += wi * (b - a) / 2 * f[n](q) * (1 + q)
        for n in f:
            ref[n].append(s[n])
    for n in f:
        table = getattr(model.functions, n)
        got = np.array([abs(table.delta(z[0], q)) for q in z[1:]])
        total = np.array([fsum(ref[n][: i + 1]) for i in range(0, len(ref[n]), 50)])
        step = np.array([abs(table.delta(a, b)) for a, b in zip(z[:-1], z[1:])])
        off = np.abs(np.cumsum(step - np.array(ref[n])))[z[1:] > 1e7].max()
        scale = "" if n == "friction_F" else " rad at k = 3e8/Mpc"
        out.append(
            f"{n}: from the top {np.abs(got[::50] / total - 1).max():.1e} relative, per interval "
            f"{np.abs(step / np.array(ref[n]) - 1).max():.1e}, accumulated above z = 1e7 "
            f"{off * (3e8 if scale else 1):.1e}{scale}"
        )

    # 3/2 (1 + wBackground) is epsilon exactly, on a cosmology that is consistent
    e = np.array([model.functions.epsilon(q) for q in z])
    d = np.abs(e / np.array([1.5 * (1 + c.wBackground(q)) for q in z]) - 1)
    i = int(d.argmax())
    out.append(
        f"stored epsilon against 3(1 + wBackground)/2: {d.max():.1e} at T = {c.T_photon(z[i]) / units.GeV:.3g} GeV, median {np.median(d):.1e}"
    )
    return "\n  ".join(out)


def start(job):
    import check_start_test as S

    name, k = job
    use(name)
    return name, S.work(k)[1]


def phases(job):
    # returned, not raised: a KummerSolveError does not survive the trip back from a worker, and
    # the pool then waits for ever
    try:
        return _phases(*job)
    except Exception as e:
        return f"{job[0]:15s} k = {job[1]:9.4g}: REFUSED, {type(e).__name__}: {str(e)[:110]}"


def _phases(name, k):
    """T's stop, T and G on the exact phase; T against its own equation, integrated separately."""
    import p2_backgrounds as p2
    from scipy.integrate import solve_ivp

    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    use(name)
    with contextlib.redirect_stdout(io.StringIO()):
        model, c, units, grid = model_of(name)
        kw, kx, _ = p2.exit_times(c, units, k)
        clock = time.perf_counter()
        run = p2.numeric_T_stop(model, grid, kx)
        z0 = run["z"]
        sample = grid.truncate(min(kx.z_exit_subh_e3, z0), keep="lower")
        proxy = p2._Proxy(model)
        T = Tk_WKB_payload(proxy, kx, z0, run["T"], run["Tprime"], sample)["values"]  # fmt: skip
        top = grid.truncate(kx.z_exit_subh_e3, keep="lower")
        G = Gk_WKB_payload(proxy, kx, top.max.z, 0.0, 1.0, top)["values"]
        clock = time.perf_counter() - clock
        F = model.functions
        lnk = log(kw.k)
        depth = lambda u: lnk + u - log(F.Hubble(expm1(u)))

        def rhs(N, y):
            q = expm1(-N)
            a, e = F.wPerturbations(q), F.epsilon(q)
            mass = 3 * (1 + a) - 2 * e + a * exp(2 * depth(-N))
            return [y[1], -(4 - e + 3 * a) * y[1] - mass * y[0]]

        z = np.array(sample.as_float_list())
        u = np.log1p(z)
        keep = z > kx.z_exit_subh_e6
        s = run["T"], -(1 + z0) * run["Tprime"]
        cuts = [-float(q) for q in c.integration_break_points(z[keep][-1], z0, kind="all")]  # fmt: skip
        edges = [-log1p(z0)] + sorted(cuts) + [-u[keep][-1]]
        direct = {}
        for a, b in zip(edges[:-1], edges[1:]):
            t = [-v for v in u[keep] if a < -v <= b] + [b]
            r = solve_ivp(rhs, (a, b), s, method="DOP853", rtol=1e-11, atol=1e-14, t_eval=sorted(set(t)))  # fmt: skip
            direct.update(zip(r.t, r.y[0]))
            s = r.y[:, -1]
        d = max(abs(direct[-v] - q["T_WKB"]) / abs(q["M"]) for v, q, m in zip(u, T, keep) if m)  # fmt: skip
    stop = depth(log1p(z0))
    return (
        f"{name:15s} k = {k:9.4g}: T hands over at z = {z0:.4g}, {stop:.2f} e-folds inside; T {len(T)} rows in "
        f"{T[-1]['piece_index'] + 1} pieces, G {len(G)} in {G[-1]['piece_index'] + 1}; T against its equation, "
        f"{int(keep.sum())} nodes: {d:.1e} of the envelope; {clock:.1f} s"
    )


def main():
    ks = np.logspace(5, np.log10(3e8), 50)
    scratch = tempfile.TemporaryDirectory()
    os.environ[VARIANTS] = scratch.name
    refit(sys.argv[1], (6, 8), scratch.name)
    with get_context("spawn").Pool(6) as pool:
        a = [pool.apply_async(grid_and_tables, (n,)) for n in NAMES]
        b = pool.map_async(phases, [(n, k) for n in NAMES for k in K_PHASE], chunksize=1)  # fmt: skip
        s = pool.map_async(start, [(n, k) for n in NAMES for k in ks], chunksize=2)
        for n, r in zip(NAMES, a):
            print(f"## {n}\n  {r.get()}")
        print("\n## T and G on the exact phase")
        print("\n".join(b.get()))
        print("\n## T at horizon crossing from 5 and 8 e-folds outside, against 11: median / largest over 50 k")  # fmt: skip
        s = s.get()
    for n in NAMES:
        v = np.abs([r for m, r in s if m == n])
        for i, label in enumerate(("5, w = wBackground", "5, w from H", "8, w = wBackground", "8, w from H")):  # fmt: skip
            print(f"{n:15s} {label:20s} {np.median(v[:, i]):.1e} / {v[:, i].max():.1e}")


if __name__ == "__main__":
    main()
