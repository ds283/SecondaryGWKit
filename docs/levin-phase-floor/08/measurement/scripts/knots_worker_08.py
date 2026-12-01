"""levin-phase-floor prompt 08 Part A (section 2.2): the table knots inside every returned Levin leaf of 07d's census,
read from each call's integrand. New in 08 Part A.

One process per 07d census worker (its unit list and order from the census's ``spec_<worker>.json``, read only). Per
unit, as 07d's census worker does it (this directory holds its harness byte for byte, ``prov.py`` changed only in its
tree, marked "prompt 08"): the certified scratch copy of A3 v2 opened read-only through the stand-in pool
(``harness.open_readonly_pool``), ``rebuild.build_context`` once, the producer cache ``rebuild.CensusCache``, and
``rebuild.rebuild_row(..., rtol=<the unit's rtol object>)``; then the row's ``compute`` with
``ComputeTargets.QuadSourceIntegral.adaptive_levin_sincos`` replaced, for the unit only, by a **capture stub**:

- the stub receives the call's arguments exactly as production passes them (span, integrand ``f``, phase dict
  ``theta``, keywords), reads the knots, and returns a placeholder result (``PLACEHOLDER``) **without solving**. No
  Levin solve is made, so no value is computed and nothing is compared by value; the integrand objects are those the
  census's calls received;
- **the capture counts only if** every call's span (hex), ``notify_label`` and ``atol`` (hex) and the number of calls
  equal 07d's census checkpoint record of the unit (``state/census_index.json.gz``). A unit that differs is reported;
  its leaves are counted as unread;
- **the knots:** Part A''s reader ``leafref_v4.call_knots`` (``tools.filon_reference.production_edges`` for a group
  call; Part A''s analytic reader where production_edges raises), copied unchanged into ``from_07d_a2/``; and for a group
  call ``leaf_a2.typed_knots`` (production_edges' walk, kept apart by kind: phase, G, node, mid, break). Where neither
  reader reads the call (the three-Bessel sine component, ``[07d-knot-readers-miss-the-three-bessel-sine-component]``)
  the call is **unread** and its leaves are counted as unread (-1), not as knot-free;
- per returned Levin leaf of the unit's calls (``state/leaves/<worker>.npz``, in its order): the count of the reader's
  edges strictly inside (start, end) ("all", as Part A''s ``interior``), and for group calls the count of each kind
  strictly inside.

Writes OUT_PREFIX.npz (per leaf, aligned to the leaves file: all, phase, G, node, mid, break; -1 where unread) and
OUT_PREFIX.json (header, per call: uid, index, kind, reader, n_edges, matched, error; per unit: status).
Usage: PYTHONPATH=<tree> python -B knots_worker_08.py WORKER OUT_PREFIX [--limit-units N]
"""

import argparse
import gzip
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from prov08 import ROOT, header_dict  # noqa: E402
from prov import RUN07D, STORE_DIR_BY_TREE, TREES  # noqa: E402

KINDS = ("phase", "G", "node", "mid", "break")
PLACEHOLDER = {
    "value": 1.0, "abserr": 0.0, "converged": True, "phase_limited": False, "num_regions": 1, "num_simple_regions": 1,
    "evaluations": 0, "elapsed": 0.0, "max_depth": 0, "chebyshev_min_order": 24, "num_order_changes": 0,
    "num_SVD_errors": 0, "stationary_points": [], "num_window_pieces": 0, "num_guarded_regions": 0,
    "num_guard_at_depth_max": 0, "regions": [],
}


def count_inside(arr, starts, ends):
    arr = np.asarray(sorted(arr), dtype=float)
    return (np.searchsorted(arr, ends, side="left") - np.searchsorted(arr, starts, side="right")).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("worker")
    ap.add_argument("out_prefix")
    ap.add_argument("--limit-units", type=int, default=None)
    ap.add_argument("--uids", default=None, help="smoke only: a comma-separated subset of the worker's units")
    args = ap.parse_args()
    out_npz, out_json = Path(args.out_prefix + ".npz"), Path(args.out_prefix + ".json")
    for p in (out_npz, out_json):
        if p.exists():
            raise SystemExit(f"{p} exists")
    t_all = time.perf_counter()
    import worker as W07D  # 07d's census worker, for its tree evidence only (main() is not run)

    ev = W07D.tree_evidence("h")
    if not (ev["all_in_tree"] and ev["head"] == TREES["h"][1] and ev["status_short"].strip() == ""
            and sys.dont_write_bytecode):
        raise SystemExit(f"tree evidence does not hold: {ev}")
    import ray

    from harness import QSI_MOD, close_pool, open_readonly_pool, standin_ray
    import rebuild as RB
    from rebuild import CensusCache, build_context, rebuild_row
    import a2_loader_08 as A2L

    R4, LA2 = A2L.load("leafref_v4", "leaf_a2")

    PRIMARY = RB.use_store_dir(STORE_DIR_BY_TREE["h"])
    spec_p = RUN07D / f"spec_{args.worker}.json"
    spec = json.loads(spec_p.read_text())
    units = spec["units"][: args.limit_units] if args.limit_units else spec["units"]
    if args.uids:
        keep = set(args.uids.split(","))
        units = [u for u in units if u["uid"] in keep]
    idx_p = ROOT / "state" / "census_index.json.gz"
    index = {u["unit"]: u for u in json.load(gzip.open(idx_p, "rt"))["units"]}
    lv_p = ROOT / "state" / "leaves" / f"{args.worker}.npz"
    lv = np.load(lv_p)
    lv_calls = json.loads((ROOT / "state" / "leaves" / f"{args.worker}.json").read_text())["calls"]
    n_leaf = len(lv["call"])
    counts = {k: np.full(n_leaf, -2, dtype=np.int32) for k in ("all",) + KINDS}  # -2: not reached
    leaves_of = {}
    for ci, c in enumerate(lv_calls):
        leaves_of.setdefault((c["uid"], c["index"]), []).append(ci)
    call_rows = {ci: np.nonzero(lv["call"] == ci)[0] for ci in range(len(lv_calls))}

    orig = QSI_MOD.adaptive_levin_sincos
    holder = {"calls": None}

    def stub(*a, **kw):
        x_span = a[0] if len(a) > 0 else kw["x_span"]
        f = a[1] if len(a) > 1 else kw["f"]
        theta = a[2] if len(a) > 2 else kw.get("theta")
        rec = {"x_span": tuple(x_span), "f": f, "theta": theta}
        ent = {"index": len(holder["calls"]), "notify_label": kw.get("notify_label"),
               "x_span": [float(x).hex() for x in x_span], "atol": float(kw["atol"]).hex(),
               "rtol": kw.get("rtol")}
        try:
            lo, hi = min(float(x_span[0]), float(x_span[1])), max(float(x_span[0]), float(x_span[1]))
            edges_all, n_tables, note = R4.call_knots(rec, lo, hi)
            ent.update(reader=("production_edges" if note is None else ("analytic" if edges_all is not None else None)),
                       n_tables=n_tables, note=note)
            ent["edges"] = None if edges_all is None else np.asarray(edges_all, dtype=float)
            try:
                ent["typed"] = LA2.typed_knots(rec)
            except Exception as e:  # noqa: BLE001
                ent["typed"], ent["typed_error"] = None, repr(e)[:200]
        except Exception as e:  # noqa: BLE001
            ent.update(reader=None, edges=None, typed=None, error=repr(e)[:300])
        holder["calls"].append(ent)
        return dict(PLACEHOLDER, stationary_points=[], regions=[])

    per_call, per_unit = [], []
    with standin_ray() as cluster:
        pool, printed = open_readonly_pool(PRIMARY, cluster)
        print(printed.strip(), flush=True)
        try:
            ctx = build_context(pool, log=lambda s: None)
            rtol8 = ray.get(pool.object_get("tolerance", tol=1e-8))
            if not (rtol8.available and rtol8.tol == 1e-8):
                raise RuntimeError(f"tolerance 1e-8 not available: {rtol8}")
            rtol_obj = {"1e-7": None, "1e-8": rtol8}
            cache = CensusCache(STORE_DIR_BY_TREE["h"], warn_counter_factory=W07D._WarnCounter)
            for u in units:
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
                ck = sorted(index[uid]["calls"], key=lambda c: c["index"])
                urec["n_calls_captured"] = len(got)
                urec["n_calls_census"] = len(ck)
                matched_all = len(got) == len(ck)
                for c in ck:
                    g = got[c["index"]] if c["index"] < len(got) else None
                    m = (g is not None and g["x_span"] == c["x_span"] and g["notify_label"] == c["notify_label"]
                         and g["atol"] == float(c["atol"]).hex())
                    matched_all = matched_all and m
                    row = {"uid": uid, "index": c["index"], "kind": c["kind"], "matched": bool(m),
                           "reader": None if g is None else g.get("reader"),
                           "n_edges": None if (g is None or g.get("edges") is None) else int(len(g["edges"])),
                           "typed": None if (g is None or g.get("typed") is None) else
                           {k: len(v) for k, v in g["typed"].items()},
                           "error": None if g is None else (g.get("error") or g.get("typed_error")),
                           "note": None if g is None else g.get("note")}
                    per_call.append(row)
                    for ci in leaves_of.get((uid, c["index"]), []):
                        rows = call_rows[ci]
                        if not len(rows):
                            continue
                        if not m or g.get("edges") is None:
                            for k in counts:
                                counts[k][rows] = -1
                            continue
                        st, en = lv["start"][rows], lv["end"][rows]
                        counts["all"][rows] = count_inside(g["edges"], st, en)
                        if g.get("typed") is not None:
                            for k in KINDS:
                                counts[k][rows] = count_inside(g["typed"][k], st, en)
                        else:
                            for k in KINDS:
                                counts[k][rows] = -1
                urec["matched_all"] = bool(matched_all)
                urec["wall_s"] = time.perf_counter() - t0
                per_unit.append(urec)
                print(f"{uid}: {urec['status']} calls {len(got)}/{len(ck)} matched {matched_all} "
                      f"{urec['wall_s']:.2f} s", flush=True)
        finally:
            close_pool(pool, cluster)
    np.savez(out_npz, **counts)
    n_unreached = int((counts["all"] == -2).sum())
    doc = {"header": header_dict(__file__, inputs=[spec_p, lv_p, Path(R4.__file__), Path(LA2.__file__)],
                                 named=[idx_p]),
           "worker": args.worker, "tree_evidence": ev, "n_units": len(units), "n_leaves": n_leaf,
           "n_leaves_unreached": n_unreached, "n_units_error": sum(1 for u in per_unit if u["status"] != "done"),
           "n_units_unmatched": sum(1 for u in per_unit if not u.get("matched_all")),
           "wall_s": time.perf_counter() - t_all, "units": per_unit, "calls": per_call}
    out_json.write_text(json.dumps(doc))
    print(f"{args.worker}: {len(units)} units, {doc['n_units_error']} errors, {doc['n_units_unmatched']} unmatched, "
          f"{n_leaf} leaves ({n_unreached} not reached), {doc['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
