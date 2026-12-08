"""levin-phase-floor prompt 08 Part D (section 10): one read-only pass over Part C's census checkpoint, the "before".
New in Part D.

Checks the checkpoint's SHA-256 (8817b441...) first. Writes, under OUT_DIR:
- calls.jsonl: one line per call (group calls from a unit's "calls", analytic from "other_calls"), the fields Part D's
  tables read, values and errors as the census's hex;
- rows.jsonl: one line per unit (tree h, rtol, row): the row's result (total, total_abserr, total_converged,
  total_phase_limited, numeric_quad, WKB_Levin, analytic_rad by hex), status, wall_s, the pickle pointer;
- leaves.json: for every call with a returned leaf at depth_max, or unconverged, or with a non-finite abserr, its
  returned leaves from the unit's pickle record (``regions`` / ``other_regions``), all fields as lists, and its
  chase_07c record; read from the run directory's pickles at the checkpoint's pointers, each record's SHA-256 checked
  against ``pickle_record_sha256``.
Usage: python -B index_d.py OUT_DIR
"""

import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import RUN08, CHECKPOINT08_SHA256, header_d, sha256  # noqa: E402


def H(x):
    if isinstance(x, dict):
        return x.get("hex")
    return None if x is None else float(x).hex()


def call_rec(d, kind, c):
    b = c.get("budget") or {}
    g = (c.get("guard_07") or {}).get("returned") or {}
    return {
        "unit": d["unit"], "rtol_s": d["rtol"], "row": d["row"], "kind": kind, "index": c.get("index"),
        "regime": c.get("regime"), "group": c.get("group"), "notify_label": c.get("notify_label"),
        "x_span": [H(x) for x in (c.get("x_span") or [])], "atol": H(c.get("atol")), "rtol": H(c.get("rtol")),
        "value": H(c.get("value")), "abserr": H(c.get("abserr")), "converged": c.get("converged"),
        "phase_limited": c.get("phase_limited"), "num_regions": c.get("num_regions"), "max_depth": c.get("max_depth"),
        "depth_max": c.get("depth_max"), "n_at_depth_max": c.get("n_at_depth_max"),
        "abserr_finite": c.get("abserr_finite"), "num_untrusted_regions": c.get("num_untrusted_regions"),
        "leaves": c.get("leaves"), "relerr": H(c.get("relerr")),
        "abserr_resolution": H(c.get("abserr_resolution")), "abserr_roundoff": H(c.get("abserr_roundoff")),
        "abserr_fallback": H(c.get("abserr_fallback")), "abserr_truncation": H(c.get("abserr_truncation")),
        "abserr_node_signed": H(c.get("abserr_node_signed")), "abserr_eprime_sum": H(c.get("abserr_eprime_sum")),
        "E_largest_share": c.get("E_largest_share"),
        "budget": {k: (H(v) if isinstance(v, dict) else v) for k, v in b.items()},
        "node_limited": c.get("node_limited"),
        "num_chase_stops": c.get("num_chase_stops"), "num_chase_stopped_leaves": c.get("num_chase_stopped_leaves"),
        "num_chase_noise_bisections": c.get("num_chase_noise_bisections"),
        "guard_returned": g, "n_windows": (c.get("guard_07") or {}).get("n_windows"),
        "n_windows_stopped": (c.get("guard_07") or {}).get("n_windows_stopped"),
        "elapsed": c.get("elapsed"), "num_subregion_solves": c.get("num_subregion_solves"),
        "num_cc_solves": c.get("num_cc_solves"), "evaluations": c.get("evaluations"),
        "num_knot_checks": c.get("num_knot_checks"), "num_knot_values": c.get("num_knot_values"),
        "num_knot_solves": c.get("num_knot_solves"), "knots_supplied": c.get("knots_supplied"),
        "knots_n_passed": ((c.get("knots_08") or {}).get("x10") or {}).get("n_passed"),
        "knots_sha256_passed": ((c.get("knots_08") or {}).get("x10") or {}).get("sha256_passed"),
        "num_edge_rule_refusals": c.get("num_edge_rule_refusals"),
        "num_range_rule_refusals": c.get("num_range_rule_refusals"),
    }


def tolist(v):
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "f":
            return [x.hex() if math.isfinite(x) else repr(float(x)) for x in v.tolist()]
        return v.tolist()
    if isinstance(v, tuple):
        return [tolist(x) for x in v]
    if isinstance(v, float):
        return v.hex() if math.isfinite(v) else repr(v)
    return v


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    ck = RUN08 / "checkpoint.jsonl"
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: index of Part C's census", [ck])
    if sha256(ck) != CHECKPOINT08_SHA256:
        raise SystemExit("Part C's checkpoint SHA-256 differs")
    fc = open(out / "calls.jsonl", "w")
    fr = open(out / "rows.jsonl", "w")
    leaves = {}
    n_units = n_calls = n_pk = 0
    pk_files = {}
    with open(ck, "rb") as f:
        for line in f:
            r = json.loads(line)
            d = r["data"]
            n_units += 1
            res = d.get("result") or {}
            fr.write(json.dumps({
                "unit": d["unit"], "rtol_s": d["rtol"], "row": d["row"], "status": d.get("status"),
                "wall_s": d.get("wall_s"), "rebuild_s": d.get("rebuild_s"), "k_key": d.get("k_key"),
                "worker": d.get("worker"),
                "n_group": len(d.get("calls") or []), "n_analytic": len(d.get("other_calls") or []),
                "result": {k: (H(v) if isinstance(v, dict) and "hex" in v else v) for k, v in res.items()
                           if k != "WKB_Levin_data"},
                "WKB_Levin_data": res.get("WKB_Levin_data"),
                "pickle": [d.get("pickle"), d.get("pickle_offset"), d.get("pickle_length"),
                           d.get("pickle_record_sha256")],
            }) + "\n")
            want = []
            for kind, key in (("group", "calls"), ("analytic", "other_calls")):
                for c in d.get(key) or []:
                    cr = call_rec(d, kind, c)
                    fc.write(json.dumps(cr) + "\n")
                    n_calls += 1
                    if (c.get("n_at_depth_max") or 0) > 0 or not c.get("converged") or not c.get("abserr_finite"):
                        want.append((kind, c.get("index")))
            if want:
                name, off, ln, rsha = d["pickle"], d["pickle_offset"], d["pickle_length"], d["pickle_record_sha256"]
                if name not in pk_files:
                    pk_files[name] = open(RUN08 / name, "rb")
                pf = pk_files[name]
                pf.seek(off)
                blob = pf.read(ln)
                if hashlib.sha256(blob).hexdigest() != rsha:
                    raise SystemExit(f"{d['unit']}: pickle record SHA-256 differs")
                rec = pickle.loads(blob)
                n_pk += 1
                by = {("group", x["index"]): x for x in rec.get("regions") or [] if x is not None}
                by.update({("analytic", x["index"]): x for x in rec.get("other_regions") or [] if x is not None})
                ch = {x["index"]: x for x in rec.get("chase_07c") or [] if x}
                for kind, idx in want:
                    x = by.get((kind, idx))
                    leaves[f"{d['unit']}|{kind}|{idx}"] = {
                        "regions": None if x is None else {k: tolist(v) for k, v in x.items()},
                        "chase_07c": tolist(ch.get(idx)) if kind == "group" else None,
                    }
    fc.close()
    fr.close()
    (out / "leaves.json").write_text(json.dumps({"header": hdr, "leaves": leaves}, default=str))
    (out / "header.json").write_text(json.dumps({"header": hdr, "n_units": n_units, "n_calls": n_calls,
                                                 "n_pickle_records_read": n_pk, "n_leaf_entries": len(leaves)}))
    print(f"units {n_units}; calls {n_calls}; pickle records read {n_pk}; leaf entries {len(leaves)}")
    for p in sorted(out.iterdir()):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
