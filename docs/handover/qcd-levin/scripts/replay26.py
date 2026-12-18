"""handover prompt 26 section 3.1: the Ray-free replay of stored Q-a QuadSourceIntegral rows at the dispatch SHA.
A successor of levin-phase-floor 09's worker (docs/levin-phase-floor/09/measurement/scripts/h/worker.py) and 08's
capture_worker_08.py, not an edit: the same route (a real read-only ShardedPool on stand-in actors, harness26.py;
the row's compute() run in-process on Ray-style copies; each phase-group adaptive_levin_sincos call seen through a
pass-through that returns production's result unchanged), with the row's inputs found as today's readers find them.

Per row (key (k, q, r, z_response) as hex, read from the store's own tables):
  1. its six parents are looked up as today's extract_*.py readers and main.py look them up (read-only pool, every
     file mode=ro): TkNumericIntegration (q, r) by labels and the run tag; TkWKBIntegration keyed on that numeric
     row (numeric_serial, as main.py); QuadSource keyed on the two numeric rows (Tq_serial, Tr_serial, as main.py);
     GkSource by the reader mode (labels_only, which refuses more than one stored match); GkSourcePolicyData from
     it under the "1.5" policy;
  2. the stored row is found by main.py's existence query, keyed on all six parents' serials: so the six are the
     ones the row is keyed on, or the row is not found;
  3. the work object main.py's object_get returns for an item it must compute is built (payload=None, the stored
     row's keys and tags) and its compute() called with main.py's own build_QuadSourceIntegral_payload (extracted
     with load_main_py_functions); compute() runs its own checks of the six rows, then the stand-in remote runs the
     production compute_QuadSource_integral body in-process on cloudpickle copies of its arguments;
  4. the result is compared with the stored row bit for bit (state/rules.md section 7): total, total_abserr,
     total_converged, total_within_request, and every Levin group's value and abserr; also numeric_quad,
     WKB_Levin, analytic_rad, A_row and every sub-interval's bounds, reported. The stored row is also compared with
     Q-a's reading (rd26 cache).
Every phase-group call: its notify_label, x_span (hex), atol and rtol as passed, len(knots), theta at both ends
(theta["theta"] as passed), and the result's value, abserr, converged, num_regions, evaluations. Calls named in the
spec are pickled in tools/filon_reference's captured-call format ({x_span, f, theta, kw} plus provenance) with
harness26's lru_cache-aware pickler. Bessel phase objects are built as main.py builds them (zend from the run's argv,
250). Spec JSON: {"name", "rows": [{"key": [hex x4], "capture": "none" | "failing" | "touching+failing" | "all"}]}.
Usage: PYTHONPATH=<main checkout> python -B replay26.py SPEC_JSON"""

import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = ROOT.parent.parent
sys.path.insert(0, str(HERE))

import ray  # noqa: E402

from harness26 import QSI_MOD, close_pool, dump_record, open_readonly_pool, standin_ray  # noqa: E402

PRIMARY = MAIN / "var" / "datastores" / "handover-24-qcd-after.sqlite"
ZEND = 250.0  # the Q-a run's argv: --zend 250


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hx(x):
    return None if x is None else float(x).hex()


def group_label(notify_label):
    return notify_label.rsplit(" group ", 1)[1] if " group " in notify_label else None


def build_context(pool, log):
    from ComputeTargets import GkSourceProxy, ModelProxy  # noqa: F401
    from ComputeTargets.BackgroundModel import BackgroundModel
    from ComputeTargets.QuadSourceIntegral import BesselPhaseProxy
    from CosmologyConcepts import redshift_array, wavenumber_exit_time_array
    from LiouvilleGreen.bessel_phase import bessel_phase
    from Units import Mpc_units
    from config.defaults import (
        DEFAULT_HEXIT_ABS_TOLERANCE,
        DEFAULT_HEXIT_REL_TOLERANCE,
        DEFAULT_QUADRATURE_ATOL,
        DEFAULT_QUADRATURE_RTOL,
        DEFAULT_QUADSOURCE_POLICY_1PT5,
        DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_TK_NUMERIC_REL_TOLERANCE,
    )
    from config.model_list import build_model_list
    from extract_common import resolve_run_selection, select_models

    units = Mpc_units()
    run_selection = resolve_run_selection(pool, None)
    log(f"run selection: {run_selection.description}")
    models = select_models(build_model_list(pool, units), ["QCD_Cosmology"])
    assert len(models) == 1, models
    cosmology = models[0]["cosmology"]
    hexit_atol, hexit_rtol, Tk_atol, Tk_rtol, quad_atol, quad_rtol = ray.get(
        [
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_ATOL),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_RTOL),
        ]
    )
    model = ray.get(
        pool.object_get(BackgroundModel, solver_labels=[], cosmology=cosmology, z_sample=None, tags=run_selection.tags)
    )
    assert model.available, "no background model"
    model_proxy = ModelProxy(model)

    def exits(ks):
        return wavenumber_exit_time_array(
            [ray.get(pool.object_get("wavenumber_exit_time", k=k, cosmology=cosmology, atol=hexit_atol,
                                     rtol=hexit_rtol)) for k in ks]
        )

    source_k = exits(ray.get(pool.read_table("wavenumber", units=units, is_source=True)))
    response_k = exits(ray.get(pool.read_table("wavenumber", units=units, is_response=True)))
    z_source_sample = redshift_array(z_array=ray.get(pool.read_table("redshift", is_source=True,
                                                                     model_proxy=model_proxy)))
    z_response_sample = redshift_array(z_array=ray.get(pool.read_table("redshift", is_response=True,
                                                                       model_proxy=model_proxy)))
    z_source_max = z_source_sample[10]
    # the grid's last node is 249.99999999999994; main.py takes largest_tau at the argv's zend, 250
    assert abs(z_source_sample.min.z / ZEND - 1.0) < 1e-12, (z_source_sample.min.z, ZEND)
    (Gk_policy,) = ray.get([pool.object_get("GkSourcePolicy", label='policy="maximize-WKB"-Levin-threshold="1.5"',
                                            Levin_threshold=1.5, numeric_policy="maximize-WKB")])
    params = DEFAULT_QUADSOURCE_POLICY_1PT5
    found = ray.get(pool.read_table("QuadSourcePolicy", Levin_threshold=params["Levin_threshold"],
                                    numeric_policy=params["numeric_policy"]))
    assert len(found) == 1, found
    quad_policy = found[0]

    # main.py:1252-1294, at zend = 250
    largest_source_k = source_k.max.k
    largest_tau = model.functions.tau(ZEND)
    largest_x_with_clearance = 1.075 * (largest_source_k.k * largest_tau)
    t0 = time.perf_counter()
    B05 = BesselPhaseProxy(bessel_phase(0.5, largest_x_with_clearance, phase_atol=1e-12, amplitude_rtol=1e-12))
    B25 = BesselPhaseProxy(bessel_phase(2.5, largest_x_with_clearance, phase_atol=1e-12, amplitude_rtol=1e-12))
    log(f"Bessel phases built in {time.perf_counter() - t0:.1f} s; largest x with clearance "
        f"{largest_x_with_clearance!r}")
    return dict(run_selection=run_selection, model=model, model_proxy=model_proxy, source_k=source_k,
                response_k=response_k, z_source_sample=z_source_sample, z_response_sample=z_response_sample,
                z_source_max=z_source_max, Gk_policy=Gk_policy, quad_policy=quad_policy, Tk_atol=Tk_atol,
                Tk_rtol=Tk_rtol, quad_atol=quad_atol, quad_rtol=quad_rtol, B05=B05, B25=B25, b=0.0)


def _load_main_payload_builder():
    import ast as _ast

    from ComputeTargets.tests.test_main_plumbing import MAIN_PY, load_main_py_functions

    tree = _ast.parse(MAIN_PY.read_text(), filename=str(MAIN_PY))
    imports = [n for n in tree.body if isinstance(n, (_ast.Import, _ast.ImportFrom))]
    ns = {}
    exec(compile(_ast.Module(body=imports, type_ignores=[]), str(MAIN_PY), "exec"), ns)
    return load_main_py_functions(["build_QuadSourceIntegral_payload"], extra_globals=ns)[
        "build_QuadSourceIntegral_payload"]


def one(arr, pred, what):
    found = [x for x in arr if pred(x)]
    if len(found) != 1:
        raise RuntimeError(f"{what}: {len(found)} matches")
    return found[0]


def rebuild(ctx, pool, key):
    from ComputeTargets import GkSourceProxy, QuadSourceIntegral

    kf, qf, rf, zf = key
    k = one(ctx["response_k"], lambda x: x.k.k_inv_Mpc == kf, "k")
    q = one(ctx["source_k"], lambda x: x.k.k_inv_Mpc == qf, "q")
    r = one(ctx["source_k"], lambda x: x.k.k_inv_Mpc == rf, "r")
    z_response = one(ctx["z_response_sample"], lambda x: x.z == zf, "z_response")
    tags = ctx["run_selection"].tags
    mp = ctx["model_proxy"]
    Tk_num, Tk_wkb = {}, {}
    for mode in {q.store_id: q, r.store_id: r}.values():
        n = ray.get(pool.object_get("TkNumericIntegration", solver_labels=[], model=mp, k=mode, z_sample=None,
                                    atol=ctx["Tk_atol"], rtol=ctx["Tk_rtol"], tags=tags))
        assert n.available, f"TkNumericIntegration for {mode.k.k_inv_Mpc}"
        w = ray.get(pool.object_get("TkWKBIntegration", solver_labels=[], model=mp, k=mode, z_sample=None,
                                    numeric_serial=n.store_id, tags=tags))
        assert w.available, f"TkWKBIntegration for {mode.k.k_inv_Mpc}"
        Tk_num[mode.store_id], Tk_wkb[mode.store_id] = n, w
    source = ray.get(pool.object_get("QuadSource", model=mp, z_sample=None, q=q, r=r,
                                     Tq_serial=Tk_num[q.store_id].store_id, Tr_serial=Tk_num[r.store_id].store_id,
                                     tags=tags))
    assert source.available, "QuadSource"
    Gk = ray.get(pool.object_get("GkSource", model=mp, k=k, z_response=z_response, z_sample=None, labels_only=True,
                                 tags=tags))
    assert Gk.available, "GkSource"
    GkPolicy = ray.get(pool.object_get("GkSourcePolicyData", source=GkSourceProxy(Gk), policy=ctx["Gk_policy"], k=k))
    assert GkPolicy.available, "GkSourcePolicyData"
    parents = dict(source_serial=source.store_id, data_serial=GkPolicy.store_id,
                   Tq_numeric_serial=Tk_num[q.store_id].store_id, Tq_WKB_serial=Tk_wkb[q.store_id].store_id,
                   Tr_numeric_serial=Tk_num[r.store_id].store_id, Tr_WKB_serial=Tk_wkb[r.store_id].store_id)
    stored = ray.get(pool.object_get("QuadSourceIntegral", model=mp, policy=ctx["Gk_policy"],
                                     quad_policy=ctx["quad_policy"], k=k, q=q, r=r, z_response=z_response,
                                     z_source_max=ctx["z_source_max"], atol=ctx["quad_atol"], rtol=ctx["quad_rtol"],
                                     tags=tags, **parents))
    assert stored.available, "the existence query did not find the stored row"
    work = QuadSourceIntegral(payload=None, model=mp, policy=ctx["Gk_policy"], quad_policy=ctx["quad_policy"],
                              z_response=z_response, z_source_max=ctx["z_source_max"], k=k, q=q, r=r,
                              atol=ctx["quad_atol"], rtol=ctx["quad_rtol"], label=None, tags=stored.tags, **parents)
    payload = BUILD_PAYLOAD(z_response, k, q, r, {(k.store_id, z_response.store_id): GkPolicy},
                            {(q.store_id, r.store_id): source}, Tk_num, Tk_wkb, ctx["b"], ctx["B05"], ctx["B25"])
    return dict(k=k, q=q, r=r, z_response=z_response, stored=stored, work=work, payload=payload, parents=parents,
                GkPolicy_type=GkPolicy.type, GkPolicy_crossover_z=hx(GkPolicy.crossover_z))


def compare(stored, res):
    out = {"mismatches": []}

    def eq(name, a, b):
        same = (a == b) if isinstance(a, bool) or a is None or b is None else (float(a).hex() == float(b).hex())
        if not same:
            out["mismatches"].append([name, hx(a) if isinstance(a, float) else a, hx(b) if isinstance(b, float) else b])

    eq("total", stored.total, res["total"])
    eq("total_abserr", stored.total_abserr, res["total_abserr"])
    eq("total_converged", bool(stored.total_converged), bool(res["total_converged"]))
    eq("total_within_request", bool(stored.total_within_request), bool(res["total_within_request"]))
    sm, rm = stored.metadata, res["metadata"]
    ss, rs = sm["WKB_Levin"]["subintervals"], rm["WKB_Levin"]["subintervals"]
    if len(ss) != len(rs):
        out["mismatches"].append(["n_subintervals", len(ss), len(rs)])
    n_groups = 0
    for i, (a, b) in enumerate(zip(ss, rs)):
        eq(f"sub{i}.z_max", a["z_max"], b["z_max"])
        eq(f"sub{i}.z_min", a["z_min"], b["z_min"])
        if [g["label"] for g in a["groups"]] != [g["label"] for g in b["groups"]]:
            out["mismatches"].append([f"sub{i}.labels", [g["label"] for g in a["groups"]],
                                      [g["label"] for g in b["groups"]]])
        for ga, gb in zip(a["groups"], b["groups"]):
            n_groups += 1
            eq(f"sub{i}.{ga['label']}.value", ga["value"], gb["value"])
            eq(f"sub{i}.{ga['label']}.abserr", ga["abserr"], gb["abserr"])
            eq(f"sub{i}.{ga['label']}.converged", bool(ga["converged"]), bool(gb["converged"]))
    out["n_groups_compared"] = n_groups
    # reported, not part of rules.md section 7's set
    extra = {}
    for name, a, b in (("numeric_quad", stored.numeric_quad, res["numeric_quad"]),
                       ("WKB_Levin", stored.WKB_Levin, res["WKB_Levin"]),
                       ("analytic_rad", stored.analytic_rad, res["analytic_rad"]),
                       ("A_row", sm.get("A_row"), rm.get("A_row"))):
        extra[name] = [hx(a), hx(b), None if a is None or b is None else float(a).hex() == float(b).hex()]
    out["reported"] = extra
    out["reproduces"] = len(out["mismatches"]) == 0
    return out


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    name = spec["name"]
    outd = ROOT / "out" / "replay"
    capd = ROOT / "state" / "captures" / name
    outd.mkdir(parents=True, exist_ok=True)
    capd.mkdir(parents=True, exist_ok=True)
    out_p = outd / f"{name}.jsonl"
    logf = open(outd / f"{name}.log", "a", buffering=1)

    def log(s):
        logf.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}\n")

    head = os.popen(f"git -C {MAIN} rev-parse HEAD").read().strip()
    status = os.popen(f"git -C {MAIN} status --short").read()
    scripts = {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    log(f"start {name}: HEAD {head}, status {'clean' if not status.strip() else 'DIRTY'}, pid {os.getpid()}, "
        f"scripts {scripts}")
    if status.strip():
        raise SystemExit("the checkout is not clean")

    import rd26

    QA, hA = rd26.load("Q-a")
    global BUILD_PAYLOAD
    BUILD_PAYLOAD = _load_main_payload_builder()
    real = QSI_MOD.adaptive_levin_sincos
    state = {"calls": [], "capture": None, "row": None}

    def passthrough(x_span, f, theta, **kw):
        label = kw.get("notify_label", "")
        t0 = time.perf_counter()
        data = real(x_span, f, theta=theta, **kw)
        dt = time.perf_counter() - t0
        g = group_label(label)
        if g is None:  # an analytic (three-Bessel) call: counted, not recorded
            state["calls"].append({"kind": "analytic"})
            return data
        a, b = (float(v) for v in x_span)
        th = theta["theta"]
        rec = dict(kind="group", label=label, group=g, x_span=[hx(a), hx(b)], atol=hx(kw.get("atol")),
                   rtol=hx(kw.get("rtol")), n_knots=len(kw.get("knots") or []),
                   knots_supplied=data.get("knots_supplied"), theta_a=hx(float(th(a))), theta_b=hx(float(th(b))),
                   cycles=abs(float(th(b)) - float(th(a))) / (2 * math.pi), value=hx(data["value"]),
                   abserr=hx(data["abserr"]), converged=bool(data["converged"]), regions=data["num_regions"],
                   evaluations=data["evaluations"], max_depth=data.get("max_depth"),
                   phase_limited=bool(data["phase_limited"]), wall=dt)
        want = state["capture"]
        if want is not None and want(rec, data):
            p = capd / f"{state['row']}_c{len(state['calls']):03d}.pkl"
            dump_record(dict(x_span=x_span, f=f, theta=theta, kw=kw, notify_label=label, row=state["rowkey"],
                             index=len(state["calls"]), value=hx(data["value"]), abserr=hx(data["abserr"]),
                             converged=bool(data["converged"]), tree=head), p)
            rec["capture"] = str(p.relative_to(ROOT))
            rec["capture_sha256"] = sha256_file(p)
        state["calls"].append(rec)
        return data

    t_ctx = time.perf_counter()
    with standin_ray() as cluster:
        pool, printed = open_readonly_pool(PRIMARY, cluster)
        log(f"pool open: {printed.strip()[:400]}")
        ctx = build_context(pool, log)
        log(f"context built in {time.perf_counter() - t_ctx:.1f} s")
        with mock.patch.object(QSI_MOD, "adaptive_levin_sincos", passthrough):
            for item in spec["rows"]:
                key = tuple(float.fromhex(x) for x in item["key"])
                rowid = "_".join(x.replace("0x1.", "").replace("p+", "p")[:10] for x in item["key"])
                rec = dict(key=item["key"], name=name)
                t0 = time.perf_counter()
                try:
                    rb = rebuild(ctx, pool, key)
                    rec["t_rebuild"] = time.perf_counter() - t0
                    meta_r = QA[key]["meta"]
                    lsubs = rd26.levin_subs(meta_r)
                    pts = rd26.points_of(meta_r)
                    touch = {(s_["z_max"], s_["z_min"]) for s_ in lsubs if rd26.places(s_, pts)}
                    failing = {(s_["z_max"], s_["z_min"], g["label"]) for s_ in lsubs for g in s_["groups"]
                               if g["converged"] is False}
                    mode = item.get("capture", "none")

                    def zspan(r_):
                        a_, b_ = float.fromhex(r_["x_span"][0]), float.fromhex(r_["x_span"][1])
                        return a_, b_

                    def want(r_, data, mode=mode, lsubs=lsubs, touch=touch, failing=failing):
                        if mode == "none":
                            return False
                        if mode == "all":
                            return True
                        a_, b_ = zspan(r_)
                        sub = [s_ for s_ in lsubs if math.log(1.0 + s_["z_min"]) == a_ and math.log(1.0 + s_["z_max"]) == b_]
                        if len(sub) != 1:
                            r_["capture_match"] = f"{len(sub)} sub-intervals match the span"
                            return True
                        s_ = sub[0]
                        is_fail = (s_["z_max"], s_["z_min"], r_["group"]) in failing
                        if mode == "failing":
                            return is_fail
                        return is_fail or (s_["z_max"], s_["z_min"]) in touch

                    state.update(calls=[], capture=want, row=rowid, rowkey=item["key"])
                    t1 = time.perf_counter()
                    rb["work"].compute(rb["payload"])
                    res = ray.get(rb["work"]._compute_ref)
                    rec["t_compute"] = time.perf_counter() - t1
                    cmp_ = compare(rb["stored"], res)
                    rec["compare"] = cmp_
                    # the stored row against Q-a's reading
                    rd = QA[key]
                    rec["stored_vs_reading"] = dict(
                        total=float(rb["stored"].total).hex() == float(rd["cols"]["total"]).hex(),
                        total_abserr=float(rb["stored"].total_abserr).hex() == float(rd["cols"]["total_abserr"]).hex(),
                        metadata_groups=[[g["value"], g["abserr"]] for s_ in rd26.levin_subs(rd["meta"])
                                         for g in s_["groups"]]
                        == [[g["value"], g["abserr"]] for s_ in rb["stored"].metadata["WKB_Levin"]["subintervals"]
                            for g in s_["groups"]],
                    )
                    rec["parents"] = rb["parents"]
                    rec["GkPolicy"] = [rb["GkPolicy_type"], rb["GkPolicy_crossover_z"]]
                    rec["calls"] = state["calls"]
                    rec["n_group_calls"] = sum(1 for c in state["calls"] if c["kind"] == "group")
                    rec["n_analytic_calls"] = sum(1 for c in state["calls"] if c["kind"] == "analytic")
                    rec["result"] = dict(total=hx(res["total"]), total_abserr=hx(res["total_abserr"]),
                                         total_converged=bool(res["total_converged"]),
                                         total_within_request=bool(res["total_within_request"]),
                                         A_row=hx(res["metadata"]["A_row"]))
                    log(f"row {item['key']}: reproduces {cmp_['reproduces']} "
                        f"({cmp_['n_groups_compared']} groups), rebuild {rec['t_rebuild']:.1f} s, compute "
                        f"{rec['t_compute']:.1f} s, {rec['n_group_calls']} group calls")
                except Exception as e:
                    rec["error"] = "".join(traceback.format_exception(e))
                    log(f"row {item['key']}: ERROR {e!r}")
                with open(out_p, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        close_pool(pool, cluster)
    log("end")


if __name__ == "__main__":
    main()
