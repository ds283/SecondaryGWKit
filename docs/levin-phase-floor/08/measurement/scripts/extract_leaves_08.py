"""levin-phase-floor prompt 08 Part A (section 2.2): every returned Levin leaf of 07d's census, from its region
pickles. New in 08 Part A.

Reads one of 07d's census ``regions_<worker>.pkl`` (read only, one record per unit, streamed) and writes an ``.npz``
with one entry per returned leaf of type Levin (``type == 0``) of every call, group (``regions``) and analytic
(``other_regions``), and a JSON call table.

Per leaf, from the record's region arrays (07d's census worker's ``_region_arrays_06g`` and ``_region_arrays_07``):
start, end, depth, trusted (1, 0, -1), delta1, delta2, convergence_ratio (r), abserr, budget_err (e'), total_err,
declared_resolution, phase_err, value, value_own (V_P), value_kind, phase_limited, window_07, guarded_07,
guard_at_depth_max_07; and **V**, the leaf's own solve's phase variation, from the call's ``route_07a`` record: the
solve with the leaf's span (a, b equal by value) whose flags carry ``returned`` (07d's census worker's
``_r07a_classify``). A leaf with no such solve gets V = NaN, counted.

Per call: uid, rtol, index, kind (g, a), group, notify_label (from the checkpoint index, matched by unit and index),
x_span (hex), n_leaves (all types) and n_levin.

Usage: python -B extract_leaves_08.py PICKLE INDEX_JSON_GZ OUT_PREFIX
"""

import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import header_dict  # noqa: E402

FLOAT_KEYS = ("start", "end", "delta1", "delta2", "convergence_ratio", "abserr", "budget_err", "total_err",
              "declared_resolution", "phase_err", "value", "value_own")
INT_KEYS = ("depth", "trusted", "value_kind", "window_07", "guarded_07", "guard_at_depth_max_07")


def main():
    pk, idx_p, prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out_npz, out_json = prefix.with_suffix(".npz"), prefix.with_suffix(".json")
    for p in (out_npz, out_json):
        if p.exists():
            raise SystemExit(f"{p} exists")
    t0 = time.perf_counter()
    index = json.load(gzip.open(idx_p, "rt"))
    by_unit = {u["unit"]: u for u in index["units"]}
    cols = {k: [] for k in FLOAT_KEYS + INT_KEYS + ("V", "phase_limited", "call")}
    calls = []
    n_rec = 0
    n_v_missing = 0
    with open(pk, "rb") as fh:
        while True:
            try:
                rec = pickle.load(fh)
            except EOFError:
                break
            n_rec += 1
            uid = rec["unit"]
            u = by_unit[uid]
            cidx = {c["index"]: c for c in u["calls"]}
            r7 = {e["index"]: e for e in rec["route_07a"]}
            for kind, key in (("g", "regions"), ("a", "other_regions")):
                for reg in rec[key]:
                    i = reg["index"]
                    c = cidx[i]
                    if c["kind"] != kind:
                        raise SystemExit(f"{uid} #{i}: kind {kind} in the pickle, {c['kind']} in the checkpoint")
                    if [float(x).hex() for x in reg["x_span"]] != c["x_span"]:
                        raise SystemExit(f"{uid} #{i}: x_span differs between pickle and checkpoint")
                    typ = reg["type"]
                    lev = np.nonzero(typ == 0)[0]
                    ci = len(calls)
                    calls.append({"uid": uid, "rtol": u["rtol"], "index": i, "kind": kind, "group": c.get("group"),
                                  "notify_label": c["notify_label"], "x_span": c["x_span"], "n_leaves": int(len(typ)),
                                  "n_levin": int(len(lev)), "value": c["value"], "abserr": c["abserr"],
                                  "converged": c["converged"]})
                    if not len(lev):
                        continue
                    vmap = {}
                    e = r7.get(i)
                    R = None if e is None else e.get("record")
                    if R:
                        bit = 1 << R["flag_bits"].index("returned")
                        for a, b, v, fl in zip(R["a"], R["b"], R["V"], R["flags"]):
                            if fl & bit:
                                vmap[(float(a), float(b))] = float(v)
                    for k in FLOAT_KEYS:
                        cols[k].append(np.asarray(reg[k], dtype=float)[lev])
                    for k in INT_KEYS:
                        cols[k].append(np.asarray(reg[k]).astype(np.int16)[lev])
                    cols["phase_limited"].append(np.asarray(reg["phase_limited"], dtype=bool)[lev])
                    vs = np.array([vmap.get((float(reg["start"][j]), float(reg["end"][j])), np.nan) for j in lev])
                    n_v_missing += int(np.isnan(vs).sum())
                    cols["V"].append(vs)
                    cols["call"].append(np.full(len(lev), ci, dtype=np.int32))
    arrs = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    np.savez(out_npz, **arrs)
    doc = {"header": header_dict(__file__, inputs=[idx_p], named=[pk]), "pickle": pk.name, "n_records": n_rec,
           "n_calls": len(calls), "n_levin_leaves": int(len(arrs["call"])), "n_v_missing": n_v_missing,
           "wall_s": time.perf_counter() - t0, "calls": calls}
    out_json.write_text(json.dumps(doc))
    print(f"{pk.name}: {n_rec} units, {len(calls)} calls, {len(arrs['call'])} Levin leaves, V missing {n_v_missing}, "
          f"{doc['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
