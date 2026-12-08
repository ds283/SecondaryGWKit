"""levin-phase-floor 08 Part C, the f[1] leaves: capture the selected census calls' arguments at 08's code, without
solving. Part A's capture_worker_08.py (scripts/from_partA/, a byte-for-byte copy) copied, changed only where marked
"sine":
- the harness is 08's census harness (scripts/harness/, a byte-for-byte copy of var/levin-phase-floor-08/census/scripts
  but for prov.py's depth assertion, marked "sine"), whose one tree h is this worktree (2fe8c438, code 51ed6f69): so the
  rows are rebuilt and computed exactly as 08's census worker rebuilt them, from A3 v2's certified scratch copy (read
  only) through the stand-in pool; Ray is never initialised (harness.standin_ray);
- the census's call list of each unit (every call's span, label, atol by hex, and the count) is read from
  state/units_sine.json (plan_units_sine.py, from 08's census checkpoint) in place of Part A's census index;
- the census fields beside each capture are those of state/units_sine.json (08's census).
The rest of Part A's text: per unit, the row's ``compute`` with ``ComputeTargets.QuadSourceIntegral.adaptive_levin_sincos``
replaced, for the unit only, by a capture stub that solves nothing; every call's span (hex), notify_label and atol (hex),
and the number of calls, must equal the census's record of the unit, or the unit's captures are marked unmatched. Each
selected call is pickled (``harness._GroupPickler``, protocol 5; keys unit, tree, index, notify_label, x_span, f, theta,
kw) into OUT_DIR/captures_<name>.pkl, appended, with the manifest OUT_DIR/captures_<name>.json. A capture proves nothing
by itself: check_sine.py replays it against the census before any leaf of it is read.
Usage: PYTHONPATH=<tree> python -B capture_sine.py SPEC_JSON OUT_DIR [UNITS_JSON]
"""

import hashlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))  # sine: 08's census harness (copy)
sys.path.insert(0, str(HERE))

from prov_sine import ROOT, header_dict  # noqa: E402  # sine
from prov import STORE_DIR_BY_TREE, TREES  # noqa: E402  (the harness copy's prov)

PLACEHOLDER = {
    "value": 1.0, "abserr": 0.0, "converged": True, "phase_limited": False, "num_regions": 1, "num_simple_regions": 1,
    "evaluations": 0, "elapsed": 0.0, "max_depth": 0, "chebyshev_min_order": 24, "num_order_changes": 0,
    "num_SVD_errors": 0, "stationary_points": [], "num_window_pieces": 0, "num_guarded_regions": 0,
    "num_guard_at_depth_max": 0, "regions": [],
}  # knots_worker_08.py's, unchanged


def main():
    spec_p, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    spec = json.loads(spec_p.read_text())
    name = spec["name"]
    pk_p, man_p = out_dir / f"captures_{name}.pkl", out_dir / f"captures_{name}.json"
    for p in (pk_p, man_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    import worker as W08  # sine: 08's census worker, for its tree evidence only

    ev = W08.tree_evidence("h")
    if not (ev["all_in_tree"] and ev["head"] == TREES["h"][1] and ev["status_short"].strip() == ""
            and sys.dont_write_bytecode):
        raise SystemExit(f"tree evidence does not hold: {ev}")
    import ray

    from harness import QSI_MOD, _GroupPickler, close_pool, open_readonly_pool, standin_ray
    import rebuild as RB
    from rebuild import CensusCache, build_context, rebuild_row

    PRIMARY = RB.use_store_dir(STORE_DIR_BY_TREE["h"])
    idx_p = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "state" / "units_sine.json"  # sine (a third argument: the smoke test's)
    index = json.loads(idx_p.read_text())["units"]  # sine
    orig = QSI_MOD.adaptive_levin_sincos
    holder = {"calls": None}

    def stub(*a, **kw):
        x_span = a[0] if len(a) > 0 else kw["x_span"]
        f = a[1] if len(a) > 1 else kw["f"]
        theta = a[2] if len(a) > 2 else kw.get("theta")
        holder["calls"].append({"x_span": tuple(x_span), "f": f, "theta": theta,
                                "notify_label": kw.get("notify_label"),
                                "kw": {k: v for k, v in kw.items() if k not in ("x_span", "f", "theta")}})
        return dict(PLACEHOLDER, stationary_points=[], regions=[])

    manifest, per_unit = [], []
    fh = open(pk_p, "ab")
    with standin_ray() as cluster:
        if ray.is_initialized():  # sine
            raise SystemExit("Ray is initialised")
        pool, printed = open_readonly_pool(PRIMARY, cluster)
        print(printed.strip(), flush=True)
        try:
            ctx = build_context(pool, log=lambda s: None)
            rtol8 = ray.get(pool.object_get("tolerance", tol=1e-8))
            if not (rtol8.available and rtol8.tol == 1e-8):
                raise RuntimeError(f"tolerance 1e-8 not available: {rtol8}")
            rtol_obj = {"1e-7": None, "1e-8": rtol8}
            cache = CensusCache(STORE_DIR_BY_TREE["h"], warn_counter_factory=W08._WarnCounter)
            for u in spec["units"]:
                uid = u["uid"]
                t0 = time.perf_counter()
                urec = {"uid": uid, "status": "done", "error": None}
                holder["calls"] = []
                try:
                    rb = rebuild_row(ctx, pool, u["shard"], u["serial"], log=lambda s: None, rtol=rtol_obj[u["rtol"]],
                                     cache=cache)
                    QSI_MOD.adaptive_levin_sincos = stub
                    try:
                        ray.get(rb["work"].compute(payload=rb["compute_payload"]))
                    finally:
                        QSI_MOD.adaptive_levin_sincos = orig
                except Exception:
                    urec.update(status="error", error=traceback.format_exc()[-3000:])
                assert QSI_MOD.adaptive_levin_sincos is orig
                got = holder["calls"]
                holder["calls"] = None
                ck = {c["index"]: c for c in index[uid]["calls"]}  # sine: 08's census, every call of the unit
                matched_all = len(got) == len(ck) and all(
                    i < len(got) and [float(x).hex() for x in got[i]["x_span"]] == c["x_span"]
                    and got[i]["notify_label"] == c["notify_label"] and float(got[i]["kw"]["atol"]).hex()
                    == c["atol"] for i, c in ck.items())  # sine: the census's atol is already hex
                urec["matched_all"] = bool(matched_all)
                for i in u["capture"]:
                    c = ck[i]
                    g = got[i] if i < len(got) else None
                    ent = {"unit": uid, "index": i, "notify_label": c["notify_label"], "matched": bool(matched_all),
                           "census": index[uid]["capture"][str(i)]}  # sine
                    if g is None:
                        ent["error"] = "call not captured"
                        manifest.append(ent)
                        continue
                    buf = io.BytesIO()
                    _GroupPickler(buf, protocol=5).dump({"unit": uid, "tree": "h", "index": i,
                                                         "notify_label": g["notify_label"], "x_span": g["x_span"],
                                                         "f": g["f"], "theta": g["theta"], "kw": g["kw"],
                                                         "captured_by": "capture_sine (stub, no solve)"})  # sine
                    blob = buf.getvalue()
                    off = fh.tell()
                    fh.write(blob)
                    fh.flush()
                    ent.update(path=str(pk_p), offset=off, length=len(blob), sha256=hashlib.sha256(blob).hexdigest())
                    manifest.append(ent)
                urec["wall_s"] = time.perf_counter() - t0
                per_unit.append(urec)
                print(f"{uid}: {urec['status']} matched {matched_all} captured {len(u['capture'])} "
                      f"{urec['wall_s']:.2f} s", flush=True)
        finally:
            close_pool(pool, cluster)
            fh.close()
    doc = {"header": header_dict(__file__, inputs=[spec_p, idx_p]), "tree_evidence": ev, "name": name,
           "units": per_unit, "captures": manifest, "wall_s": time.perf_counter() - t_all}
    man_p.write_text(json.dumps(doc))
    n_bad = sum(1 for m in manifest if not m["matched"] or "error" in m)
    print(f"{name}: {len(per_unit)} units, {len(manifest)} captures, {n_bad} unmatched or missing, "
          f"{sum(1 for u in per_unit if u['status'] != 'done')} unit errors, {doc['wall_s']:.0f} s")
    if n_bad or any(u["status"] != "done" for u in per_unit):  # sine: a capture that does not match is a stop
        sys.exit(3)


if __name__ == "__main__":
    main()
