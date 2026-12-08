"""Final review (levin-phase-floor 08 Part C, §C.2; copied from 07d's review, "prompt 08": the 08 census added and read
through my index08.json, 07d's through 07d's review's index07d.json; the four knot counts, X10's record, X9's per-call
summary, the request and the unit's wall kept): my own compact extract of one census checkpoint. Read only but for
OUT_JSONL.

usage: python -I -B extract.py 08 OUT_JSONL

Reads every unit through my index (final/index<census>.json; the checkpoint's SHA-256 asserted against the index, each
line's SHA-256 checked) in sorted key order and writes one line per unit: key, unit, status, rtol, row, the result's
total, total_abserr (hex) and total_converged, and per Levin call (kind "group" = data.calls, "analytic" =
data.other_calls): index, notify_label, x_span, value and abserr (hex), converged, num_regions, max_depth, depth_max,
n_at_depth_max, the two refusal counts (07b and later), the three chase counts (07c), and guard_07's locates and guards
(07 and later). The first line is a header with the script's and the index's SHA-256s.
"""
import hashlib, json, sys
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
FIN = M / "var/levin-phase-floor-08/review/final"  # prompt 08
IXP = {"08": FIN / "index08.json", "07d": M / "var/levin-phase-floor-07d/review/final/index07d.json"}  # prompt 08
RUNS = {"08": ("levin-phase-floor-08-census-20261202T184219",
               "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"),  # prompt 08
        "07d": ("levin-phase-floor-07d-census-20261125T131837",
                "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215")}  # prompt 08
CALL_KEYS = ("num_regions", "max_depth", "depth_max", "n_at_depth_max", "num_range_rule_refusals", "num_edge_rule_refusals",
             "num_chase_stops", "num_chase_stopped_leaves", "num_chase_noise_bisections",
             "num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled",
             "num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")  # prompt 08
K08_KEYS = ("n_checks", "n_solves", "n_values", "n_unrecorded", "counts_equal_result", "n_returned", "n_not_returned",
            "n_returned_twice", "n_decl_equal", "n_value_equal", "returned_by_kind", "n_reversed", "n_m_mismatch",
            "n_spans_not_tiling", "n_returned_trusted_levin_over_knots", "n_returned_trusted_levin_over_knots_unresolved",
            "n_inside_differs_from_m", "max_inside")  # prompt 08


def hx(v):
    return None if v is None else (v["hex"] if isinstance(v, dict) else float(v).hex())


def main():
    which, out = sys.argv[1], Path(sys.argv[2])
    run, want = RUNS[which]
    ixp = IXP[which]  # prompt 08
    ix = json.load(open(ixp))
    assert ix["sha256"] == want and ix["checkpoint"].endswith(run + "/checkpoint.jsonl")
    n = 0
    with open(M / "var/runs" / run / "checkpoint.jsonl", "rb") as f, open(out, "w") as o:
        o.write(json.dumps({"header": True, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            "index": str(ixp), "index_sha256": hashlib.sha256(ixp.read_bytes()).hexdigest(),
                            "checkpoint_sha256": want, "census": which}) + "\n")
        for key in sorted(ix["units"]):
            e = ix["units"][key]
            f.seek(e[0]); raw = f.read(e[1])
            assert hashlib.sha256(raw).hexdigest() == e[2], key
            d = json.loads(raw)["data"]
            r = d.get("result") or {}
            rec = {"key": key, "unit": d["unit"], "status": d["status"], "rtol": d["rtol"], "row": d["row"],
                   "total": hx(r.get("total")), "total_abserr": hx(r.get("total_abserr")),
                   "total_converged": r.get("total_converged"), "wall_s": d.get("wall_s"),  # prompt 08
                   "calls": []}
            for kind, lst in (("group", d.get("calls") or []), ("analytic", d.get("other_calls") or [])):
                for c in lst:
                    g = c.get("guard_07") or {}
                    x = {"kind": kind, "index": c["index"], "label": c["notify_label"], "x_span": c.get("x_span"),
                         "value": hx(c["value"]), "abserr": hx(c["abserr"]), "converged": c["converged"],
                         "locates": g.get("locates"), "guards": g.get("guards")}
                    for k in CALL_KEYS:
                        x[k] = c.get(k)
                    x["has_count_keys"] = all(k in c for k in ("num_knot_checks", "num_knot_values", "num_knot_solves",
                                                                "knots_supplied"))  # prompt 08
                    x["request"] = hx((c.get("declared_06h") or {}).get("request"))  # prompt 08
                    k8 = c.get("knots_08")  # prompt 08
                    if k8 is not None:
                        x["x10"] = k8.get("x10")
                        x["k08"] = {k: k8.get(k) for k in K08_KEYS}
                    rec["calls"].append(x)
            o.write(json.dumps(rec) + "\n")
            n += 1
    print(which, "units", n)


if __name__ == "__main__":
    main()
