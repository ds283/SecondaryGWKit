"""levin-phase-floor prompt 08 section 6, Gate X0 (descriptive, not a verdict): what K0 at h shows. New in 08 (after 07d's
log tables from compare_07d.py's ``calls`` output). Read only. From state/k0/h (unit records and region pickles) and
out/k0/compare_k0_h_calls.calls.jsonl:
- X10 on every K0 call: knots supplied, the list equal to the readers' (hex), reader errors, reversed spans, empty lists;
- the four counts by rtol and kind; calls acted (num_knot_checks > 0); X1's five outputs on untouched calls (from the
  compare);
- every knot check (the pickle's ``knots_08``), returned or not, and every returned re-solved leaf, by the knots it spans
  (bands 1-4, 5-19, 20-59, 60+), with value kind; the instrument's consistency counts (counts equal to the result's,
  D + |K - Q| equal to the declaration, value equal to K or Q, unresolved trusted Levin leaves over knots, m against
  the knots inside);
- calls by the largest knot band of their re-solved leaves;
- ``converged`` against 07d's census, each direction listed.
Writes OUT_JSON and prints the tables. Usage: python -B k0_descriptive_08.py K0_H_DIR CALLS_JSONL OUT_JSON
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_k0 as CK  # noqa: E402
from prov import header, sha256  # noqa: E402

BANDS = ((1, 4, "1-4"), (5, 19, "5-19"), (20, 59, "20-59"), (60, 10 ** 9, "60+"))


def band(m):
    for lo, hi, name in BANDS:
        if lo <= m <= hi:
            return name
    return "0"


def main():
    k0, calls_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: K0 at h, descriptive (X10, the counts, the knot bands)",
                 [k0 / "units.jsonl", calls_p])
    x10 = {"calls": 0, "supplied": 0, "not_supplied": [], "equal": 0, "differs": [], "reader_error": [], "reversed": [],
           "empty_list": 0}
    counts = {}
    checks_band = {}
    ret_band = {}
    calls_band = {}
    cons = {"counts_equal_result_false": [], "n_unrecorded": 0, "decl_not_equal": 0, "value_not_equal": 0,
            "returned_twice": 0, "m_mismatch": 0, "spans_not_tiling": 0, "unresolved": 0, "inside_differs": 0,
            "n_returned": 0, "n_checks": 0}
    walls = {"wall_s": 0.0, "knots_08_s": 0.0, "reader_s": 0.0}
    for line in open(k0 / "units.jsonl"):
        r = json.loads(line)
        d = r["data"]
        walls["wall_s"] += d.get("wall_s") or 0.0
        walls["knots_08_s"] += d.get("knots_08_s") or 0.0
        prec = CK.load_pickle(k0 / r["worker"] / d["pickle"], d["pickle_offset"], d["pickle_length"], d["pickle_record_sha256"])
        regs = {e["index"]: e for e in (prec.get("regions") or []) + (prec.get("other_regions") or [])}
        chk = {e["index"]: e["checks"] for e in prec.get("knots_08") or []}
        for kind, key in (("group", "calls"), ("analytic", "other_calls")):
            for c in d.get(key) or []:
                tag = f"{d['rtol']}|{kind}"
                k = c.get("knots_08") or {}
                x = k.get("x10") or {}
                x10["calls"] += 1
                walls["reader_s"] += x.get("reader_s") or 0.0
                cid = f"{d['unit']}#{c['index']}"
                if x.get("supplied"):
                    x10["supplied"] += 1
                else:
                    x10["not_supplied"].append(cid)
                if x.get("equal"):
                    x10["equal"] += 1
                elif x.get("supplied"):
                    x10["differs"].append([cid, x.get("n_passed"), x.get("n_reader")])
                if x.get("reader_error"):
                    x10["reader_error"].append(cid)
                if x.get("x_span_reversed"):
                    x10["reversed"].append(cid)
                if x.get("n_passed") == 0:
                    x10["empty_list"] += 1
                ct = counts.setdefault(tag, {"calls": 0, "acted": 0, "checks": 0, "values": 0, "solves": 0,
                                             "with_list": 0, "list_len_sum": 0})
                ct["calls"] += 1
                ct["acted"] += (c.get("num_knot_checks") or 0) > 0
                ct["checks"] += c.get("num_knot_checks") or 0
                ct["values"] += c.get("num_knot_values") or 0
                ct["solves"] += c.get("num_knot_solves") or 0
                ct["with_list"] += (x.get("n_passed") or 0) > 0
                ct["list_len_sum"] += x.get("n_passed") or 0
                if k.get("counts_equal_result") is not True:
                    cons["counts_equal_result_false"].append(cid)
                cons["n_unrecorded"] += k.get("n_unrecorded") or 0
                cons["n_checks"] += k.get("n_checks") or 0
                cons["n_returned"] += k.get("n_returned") or 0
                cons["decl_not_equal"] += (k.get("n_returned") or 0) - (k.get("n_decl_equal") or 0)
                cons["value_not_equal"] += (k.get("n_returned") or 0) - (k.get("n_value_equal") or 0)
                for a, b in (("returned_twice", "n_returned_twice"), ("m_mismatch", "n_m_mismatch"),
                             ("spans_not_tiling", "n_spans_not_tiling"),
                             ("unresolved", "n_returned_trusted_levin_over_knots_unresolved"),
                             ("inside_differs", "n_inside_differs_from_m")):
                    cons[a] += k.get(b) or 0
                ch = chk.get(c["index"])
                top = 0
                if ch is not None:
                    for m, ret in zip(ch["m"].tolist(), ch["returned"].tolist()):
                        bb = f"{tag}|{band(m)}"
                        checks_band[bb] = checks_band.get(bb, 0) + 1
                        top = max(top, m)
                rg = regs.get(c["index"])
                if rg is not None and "knot_m_08" in rg:
                    vk = rg["value_kind"].tolist()
                    for m, v in zip(rg["knot_m_08"].tolist(), vk):
                        if m >= 1:
                            bb = f"{tag}|{band(m)}|{ {0: 'own', 1: 'quarters', 2: 'knots'}.get(v, v) }"
                            ret_band[bb] = ret_band.get(bb, 0) + 1
                cb = f"{tag}|{band(top) if top else 'none'}"
                calls_band[cb] = calls_band.get(cb, 0) + 1
    # converged against 07d's, and X1 on untouched calls
    conv = {"newly_unconverged": [], "newly_converged": []}
    x1 = {"untouched": 0, "untouched_u1_equal": 0, "acted": 0, "acted_u1_equal": 0}
    for line in open(calls_p):
        c = json.loads(line)
        h_, b_ = c["converged"]
        if b_ and not h_:
            conv["newly_unconverged"].append([c["unit"], c["kind"], c["index"], c["abserr"], c["num_knot_checks"]])
        if h_ and not b_:
            conv["newly_converged"].append([c["unit"], c["kind"], c["index"], c["num_knot_checks"]])
        if c["class"] == "untouched":
            x1["untouched"] += 1
            x1["untouched_u1_equal"] += c["u1_equal"]
        elif c["class"] == "acted":
            x1["acted"] += 1
            x1["acted_u1_equal"] += c["u1_equal"]
    doc = {"header": hdr, "x10": x10, "counts": counts, "checks_by_band": dict(sorted(checks_band.items())),
           "returned_resolved_by_band_kind": dict(sorted(ret_band.items())), "calls_by_top_band": dict(sorted(calls_band.items())),
           "instrument_consistency": cons, "converged_vs_07d": conv, "x1": x1, "walls": walls}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    for l in hdr:
        print(l)
    print("X10:", {k: (v if not isinstance(v, list) else (len(v), v[:5])) for k, v in x10.items()})
    print("counts by rtol|kind:")
    for k, v in sorted(counts.items()):
        print(" ", k, v)
    print("checks by rtol|kind|band:", json.dumps(doc["checks_by_band"]))
    print("returned re-solved leaves by rtol|kind|band|kind:", json.dumps(doc["returned_resolved_by_band_kind"]))
    print("calls by the largest band re-solved:", json.dumps(doc["calls_by_top_band"]))
    print("instrument consistency:", {k: (v if not isinstance(v, list) else (len(v), v[:5])) for k, v in cons.items()})
    print("X1 on K0 (five outputs):", x1)
    print("converged against 07d:", {k: (len(v), v[:10]) for k, v in conv.items()})
    print("walls (sum over units):", walls)
    print(f"wrote {out_p} sha256 {sha256(out_p)}")


if __name__ == "__main__":
    main()
