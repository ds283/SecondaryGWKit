"""
handover prompt 29a, Part C: one row (k, q, r, z_r) of the source time integral, made as production makes it, without Ray or a store.

T of q and of r: prompt 28a's route (d28_prod.production_call, numeric_object, wkb_object). `today`: the stop production's search returns,
the phase's top at 2. `N`: the fixed depth N, (T, T') there from the production level's dense solution, the top at 1. f: production's
compute_quad_source and QuadSource. G at z_r: prompt 29's harness (g29_prod.Cell, unedited; a copy, hash-checked), its arrangement
`today` stored to z_e6, or `joined(0)` stored to z_e0; then production's assembly, classifier and GkSourcePolicyData. The integral:
build_partition, numeric_quad_integral and phase_group_Levin_integral in evaluate_QuadSource_integral's own loop, at production's
tolerances, without its analytic comparison, which enters no total.

As a program it makes one row and writes what the integrator returned:
    python -B c29a_row.py --model M --k K --q Q --r R --zr Z_R --place today|new --out PATH.json [--grid STORED.json.gz]
"""

import argparse
import contextlib
import gzip
import importlib
import io
import json
import time
import warnings
from math import expm1, log, log1p
from unittest import mock

import h29a_common as H
import numpy as np

COPIES = {"g29_common.py": "G", "g29_prod.py": "P"}
MANIFEST = {l.split()[1]: l.split()[0] for l in (H.REPO / "docs/handover/g-hand-over-place/MANIFEST.sha256").read_text().splitlines() if l.strip()}
for _n in COPIES:
    assert H.sha(H.HERE / _n) == MANIFEST[f"scripts/{_n}"], _n

PLACES = {"today": ("today", "today", "6"), "new": (1.5, "joined(0)", "N")}  # T's depth, G's arrangement, G's storage
_bundle = {}


def bundle(model, stored=None):
    """g29_common.bundle, or (stored) the same on a kept store's own source and response redshifts."""
    if model in _bundle:
        return _bundle[model]
    name = H.seam(model)
    import g29_common as G
    import p2_backgrounds as p2

    if stored is None:
        M = G.bundle(name)
    else:
        from ComputeTargets.BackgroundModel import BackgroundModel, compute_background
        from ComputeTargets.tests.wkb_reference import to_redshift_array
        from CosmologyConcepts import redshift_array
        from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
        from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
        from Units import Mpc_units

        units = Mpc_units()
        cosmo = LambdaCDM(store_id=0, units=units, params=Planck2018()) if name == "LambdaCDM" else QCD_Cosmology(store_id=0, units=units, params=Planck2018(), max_z=1e20)
        grid = to_redshift_array(np.array(stored["source"]))
        pl = compute_background._function(cosmo, grid)
        m = BackgroundModel(
            payload=dict(store_id=None, data=pl["data"], solver=None, values=BackgroundModel.values_from_payload(grid, pl), tau_gauss_order=pl["tau_order"],
                         cs_tau_gauss_order=pl["cs_tau_order"], friction_F_gauss_order=pl["friction_F_order"]),
            solver_labels={}, cosmology=cosmo, z_sample=grid)  # fmt: skip
        real = p2.build_model
        p2.build_model = lambda n: (m, cosmo, units, grid)
        try:
            M = p2.model_bundle(name)
        finally:
            p2.build_model = real
        have = {z.z: z for z in grid}
        M["src"] = sorted(grid, key=lambda z: -z.z)
        M["resp"] = [have[z] for z in stored["response"]]
        assert isinstance(grid, redshift_array)
    H.check_junction(model, M["cosmo"])
    M["name"] = name
    _bundle[model] = M
    return M


def T_side(M, k_inv, depth):
    import d28a_common as C
    import d28a_prod as A
    import p2_backgrounds as p2

    P = A.P
    proxy = p2._Proxy(M["model"])
    kw, kx, _ = p2.exit_times(M["cosmo"], M["units"], k_inv)
    kxs = C.ExitTimes(kx, M["cosmo"])
    zs = P.numeric_grid(M, kx)
    out, _ = P.production_call(M, proxy, kx, zs, "prod", kx.z_exit_subh_e3)
    top = 2
    if depth != "today":
        z = kx.z_exit - (kx.z_exit - kxs.depth(depth))
        rep = P.Replica(M, kx, zs, "prod")
        assert P.same_samples(out, rep)
        out = A.with_stop(out, kx.z_exit, z, *rep.at(z))
        top = 1
    num = P.numeric_object(proxy, kx, zs, out)
    z = P.stop_of(kx, out)
    with C.top_efolds(top):
        wkb, _, _ = P.wkb_object(M, proxy, kxs, z, float(out["stop_value"]), float(out["stop_deriv"]))
    return dict(kx=kx, kxs=kxs, num=num, wkb=wkb, z_init=z, top=top)


def source_of(M, Tq, Tr):
    import d28a_prod as A

    P = A.P
    import p2_backgrounds as p2

    proxy = p2._Proxy(M["model"])
    payload = P.compute_quad_source._function(proxy, M["grid"], Tq["num"], Tr["num"])
    qs = P.QuadSource(payload=None, model=proxy, z_sample=M["grid"], q=Tq["kx"], r=Tr["kx"], Tq_serial=1, Tr_serial=1)
    qs._compute_ref = payload
    with mock.patch.object(P.qs_module, "ray", P.FakeRay):
        assert qs.store() is True
    return qs


def G_side(M, k_inv, z_r, arrangement, storage):
    """The row's GkSourcePolicyData."""
    import g29_common as G
    import g29_prod as GP
    from CosmologyConcepts import redshift_array

    with mock.patch.object(G, "bundle", lambda n: M):
        c = GP.Cell(M["name"], k_inv)
    c.row_obj = {z.z: z for z in M["resp"]}
    c.rows, c.mi, c.mids, c.mid_obj, c.mid_run = [z_r], [], [], {}, {}
    c.builds_made = 0
    whole = c.settings()[arrangement]
    c.settings = lambda: {arrangement: whole}
    c.node_run = {i: c.num.production(z, redshift_array(M["resp"])) for i, z in enumerate(c.srcz) if z.z > whole[0] - GP.PREC}
    c.represent()
    assert not c.start_check["unequal"] and not c.uncovered, (c.start_check, c.uncovered)
    idx = [i for i, z in enumerate(c.src) if z >= z_r - GP.PREC]
    num, ph = {}, {}
    for i in idx:
        x, y = c.coverage(arrangement, whole[4][storage], z_r, i, c.src[i])
        s = c.srcz[i].store_id
        if x is not None:
            num[s] = x
        if y is not None:
            ph[s] = y
    held = []
    real = GP.GkSourcePolicyData
    with mock.patch.object(GP, "GkSourcePolicyData", lambda **kw: held.append(real(**kw)) or held[-1]):
        got, _ = c.build(z_r, [c.srcz[i] for i in idx], num, ph)
    return held[0], got, c


@contextlib.contextmanager
def watching(calls):
    """What each group's call was given and returned; nothing is changed."""
    Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    real = Q.adaptive_levin_sincos

    def wrap(x_span, f, theta=None, **kw):
        d = real(x_span, f, theta=theta, **kw)
        calls.append(dict(call=dict(x_span=x_span, f=f, theta=theta, kw=dict(kw)), result=d, label=kw["notify_label"].rsplit("group ", 1)[-1]))
        return d

    Q.adaptive_levin_sincos = wrap
    try:
        yield
    finally:
        Q.adaptive_levin_sincos = real


def integral(M, Tk, Tq, Tr, source, policy, z_r, atol=None, rtol=None):
    """evaluate_QuadSource_integral's loop (QuadSourceIntegral.py:787), without the analytic comparison."""
    from math import fsum

    Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    from config.defaults import DEFAULT_QUADRATURE_ATOL, DEFAULT_QUADRATURE_RTOL

    atol, rtol = atol or DEFAULT_QUADRATURE_ATOL, rtol or DEFAULT_QUADRATURE_RTOL
    model = M["model"]
    k, q, r = Tk.k, Tq["kx"].k, Tr["kx"].k
    fq = Q.TkSourceFunctions(model, q, Tq["num"], Tq["wkb"])
    fr = Q.TkSourceFunctions(model, r, Tr["num"], Tr["wkb"])
    z_max = M["src"][10]
    zr = next(z for z in M["resp"] if z.z == z_r)
    part = Q.build_partition(policy, fq, fr, source, zr.z, z_max.z)
    width = sum(x["log_width"] for x in part["subintervals"])
    quad = quad_e = lev = lev_e = 0.0
    shares, subs, calls = [], [], []
    ok = limited = True
    t0 = time.perf_counter()
    for n, x in enumerate(part["subintervals"]):
        a = atol * x["log_width"] / width
        s = dict(z_max=x["z_max"], z_min=x["z_min"], regime=list(x["regime"]), method=x["method"])
        if x["method"] == "quad":
            p = Q.numeric_quad_integral(model, k, q, r, source, policy, zr, max_z=x["z_max"], min_z=x["z_min"], atol=a, rtol=rtol, source_f=source.functions.source)
            shares.append(a)
            quad += p["value"]
            quad_e += p["abserr"]
        else:
            here = []
            with watching(here):
                p = Q.phase_group_Levin_integral(model, k, q, r, x["regime"], policy.functions, x["Tq"], x["Tr"], zr, max_z=x["z_max"], min_z=x["z_min"], atol=a, rtol=rtol)
            shares.extend(p["atol_shares"])
            lev += p["value"]
            lev_e += p["abserr"]
            ok = ok and p["converged"]
            for c, g in zip(here, p["groups"]):
                assert c["label"] == g["label"]
                c.update(sub=n, regime=tuple(x["regime"]), group=g)
            calls += here
            s["groups"] = p["groups"]
        s.update(value=p["value"], abserr=p["abserr"])
        subs.append(s)
    del limited
    return dict(total=quad + lev, total_abserr=quad_e + lev_e, numeric_quad=quad, WKB_Levin=lev, converged=ok, A_row=(1 + z_r) * fsum(shares),
                atol=atol, rtol=rtol, seconds=time.perf_counter() - t0, subintervals=subs, partition=part["metadata"]), calls, (fq, fr)  # fmt: skip


def row(model, k, q, r, z_r, place, stored=None):
    warnings.simplefilter("ignore")
    t = {}
    clock = time.perf_counter
    t0 = clock()
    with contextlib.redirect_stdout(io.StringIO()):
        M = bundle(model, stored)
        t["bundle"] = clock() - t0
        d, arr, st = PLACES[place]
        t0 = clock()
        Tq = T_side(M, q, d)
        Tr = Tq if r == q else T_side(M, r, d)
        src = source_of(M, Tq, Tr)
        t["T"] = clock() - t0
        t0 = clock()
        policy, cls, cell = G_side(M, k, z_r, arr, st)
        t["G"] = clock() - t0
        import p2_backgrounds as p2

        kx = p2.exit_times(M["cosmo"], M["units"], k)[1]
        res, calls, fns = integral(M, kx, Tq, Tr, src, policy, z_r)
    t["integral"] = res["seconds"]
    res.update(model=model, k=k, q=q, r=r, z_r=z_r, place=place, G_type=cls["type"], G_quality=cls["quality"], G_crossover=cls.get("crossover_z"), timings=t)
    for c in calls:
        res["subintervals"][c["sub"]].setdefault("points", {})[c["label"]] = dict(
            located=c["result"]["stationary_points"], unlocated=c["result"]["unlocated_minima"], depth=c["result"].get("max_depth"))
    return res, calls, dict(M=M, Tq=Tq, Tr=Tr, cell=cell, policy=policy, fns=fns, source=src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=H.MODELS, required=True)
    for n in ("k", "q", "r", "zr"):
        ap.add_argument(f"--{n}", type=float, required=True)
    ap.add_argument("--place", choices=sorted(PLACES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", help="the route's check: a file of c29a_stored.py")
    a = ap.parse_args()
    stored = json.load(gzip.open(a.grid, "rt")) if a.grid else None
    if stored:  # a stored run's tolerances have been through the store, which keeps log10(tol): up to a few ulp from the nominal
        H.seam(a.model)
        import d28a_prod as A
        import g29_prod as GP

        from MetadataConcepts import tolerance

        trip = lambda t: tolerance(1, log10_tol=tolerance(1, tol=t).log10_tol).tol
        for levels in (A.P.LEVELS, GP.LEVELS):
            levels["prod"] = tuple(map(trip, levels["prod"]))
        D = importlib.import_module("config.defaults")
        D.DEFAULT_QUADRATURE_ATOL, D.DEFAULT_QUADRATURE_RTOL = trip(D.DEFAULT_QUADRATURE_ATOL), trip(D.DEFAULT_QUADRATURE_RTOL)
    res, _, _ = row(a.model, a.k, a.q, a.r, a.zr, a.place, stored)
    if stored:
        hit = [x for x in stored["rows"] if (x["k"]["k_inv_Mpc"], x["q"]["k_inv_Mpc"], x["r"]["k_inv_Mpc"], x["z_r"]) == (a.k, a.q, a.r, a.zr)]
        assert len(hit) == 1
        h = hit[0]
        groups = [(g["label"], g["value"], g["abserr"]) for s in res["subintervals"] for g in s.get("groups", [])]
        theirs = [(g["label"], g["value"], g["abserr"]) for s in h["metadata"]["WKB_Levin"]["subintervals"] for g in s["groups"]]
        res["stored"] = dict(reading=stored["reading"], sha256=stored["sha256"], total=h["total"], total_abserr=h["total_abserr"], numeric_quad=h["numeric_quad"], WKB_Levin=h["WKB_Levin"],
                             elapsed=h["WKB_Levin_elapsed"], equal=dict(total=h["total"] == res["total"], total_abserr=h["total_abserr"] == res["total_abserr"], groups=groups == theirs, n=len(groups)),
                             difference=res["total"] - h["total"])  # fmt: skip
    res["provenance"] = H.provenance(__file__)
    H.write_json(a.out, res)
    print(json.dumps({x: res[x] for x in ("total", "total_abserr", "converged", "G_type", "timings")} | dict(stored=res.get("stored"))), flush=True)
