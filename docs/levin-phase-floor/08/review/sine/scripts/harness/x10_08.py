"""levin-phase-floor prompt 08 section 9.4, X10 (stop 3, first): the knots supplied are the readers', on every census call.
New in 08. Read only. One pass over the census checkpoint (its SHA-256 checked first). Per call (group and analytic): X10's
record as the worker wrote it (``knots_08.x10``: the list passed and the readers' list, each by length and SHA-256, and
``equal``, by hex), and the call's ``knots_supplied``. **Holds** iff every call given knots has its two lists equal and no
reader raised. Listed: calls given no list (``knots_supplied`` not True), calls with a reader error, calls whose span is
reversed, calls with no X10 record. Also writes a compact per-call table (CALLS_JSONL) for the steps after it: unit,
rtol, kind, index, label, x_span, atol, value, abserr, converged, num_regions, max_depth, the four counts and X10's
lengths and digests, X9's summary.
Usage: python -B x10_08.py RUN_DIR OUT_JSON CALLS_JSONL
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import header, sha256  # noqa: E402

CKPT_SHA = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"


def hx(v):
    return v.get("hex") if isinstance(v, dict) else v


def main():
    run, out_p, calls_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ck = run / "checkpoint.jsonl"
    if sha256(ck) != CKPT_SHA:
        raise SystemExit("the census checkpoint has another SHA-256")
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: X10 on every census call", [ck])
    n = {"units": 0, "units_done": 0, "calls": 0, "supplied": 0, "equal": 0, "empty_list": 0}
    bad = {"differs": [], "reader_error": [], "not_supplied": [], "reversed": [], "no_record": []}
    by = {}
    with open(ck) as f, open(calls_p, "w") as fo:
        for line in f:
            r = json.loads(line)
            d = r["data"]
            n["units"] += 1
            n["units_done"] += d["status"] == "done"
            for kind, key in (("group", "calls"), ("analytic", "other_calls")):
                for c in d.get(key) or []:
                    n["calls"] += 1
                    cid = f"{d['unit']}|{kind}|{c['index']}"
                    k = c.get("knots_08")
                    x = (k or {}).get("x10") if isinstance(k, dict) else None
                    tag = f"{d['rtol']}|{kind}"
                    b = by.setdefault(tag, {"calls": 0, "equal": 0, "empty": 0})
                    b["calls"] += 1
                    if not isinstance(x, dict):
                        bad["no_record"].append(cid)
                    else:
                        if c.get("knots_supplied") is not True or not x.get("supplied"):
                            bad["not_supplied"].append(cid)
                        else:
                            n["supplied"] += 1
                        if x.get("reader_error"):
                            bad["reader_error"].append(cid)
                        if x.get("equal"):
                            n["equal"] += 1
                            b["equal"] += 1
                        elif x.get("supplied"):
                            bad["differs"].append([cid, x.get("n_passed"), x.get("n_reader")])
                        if x.get("x_span_reversed"):
                            bad["reversed"].append(cid)
                        if x.get("n_passed") == 0:
                            n["empty_list"] += 1
                            b["empty"] += 1
                    fo.write(json.dumps({
                        "unit": d["unit"], "rtol": d["rtol"], "kind": kind, "index": c["index"], "label": c["notify_label"],
                        "x_span": [hx(e) for e in c["x_span"]], "atol": c.get("atol"), "value": hx(c["value"]),
                        "abserr": hx(c["abserr"]), "converged": c["converged"], "num_regions": c["num_regions"],
                        "max_depth": c["max_depth"], "num_knot_checks": c.get("num_knot_checks"),
                        "num_knot_values": c.get("num_knot_values"), "num_knot_solves": c.get("num_knot_solves"),
                        "knots_supplied": c.get("knots_supplied"),
                        "n_passed": None if not isinstance(x, dict) else x.get("n_passed"),
                        "sha256_passed": None if not isinstance(x, dict) else x.get("sha256_passed"),
                        "x10_equal": None if not isinstance(x, dict) else x.get("equal"),
                        "x9": None if not isinstance(k, dict) else {kk: vv for kk, vv in k.items() if kk != "x10"},
                        "num_cc_solves": c.get("num_cc_solves"), "num_untrusted_regions": c.get("num_untrusted_regions"),
                    }) + "\n")
    holds = (n["calls"] > 0 and not bad["differs"] and not bad["reader_error"] and not bad["no_record"]
             and n["equal"] == n["supplied"])
    doc = {"header": hdr, "checkpoint_sha256": CKPT_SHA, "counts": n, "by_rtol_kind": by,
           "listed": {k: {"n": len(v), "first": v[:50]} for k, v in bad.items()}, "x10_holds": holds,
           "calls_jsonl": str(calls_p), "calls_jsonl_sha256": sha256(calls_p)}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    for l in hdr:
        print(l)
    print("counts", n)
    print("by rtol|kind", by)
    print("listed", {k: len(v) for k, v in bad.items()}, {k: v[:5] for k, v in bad.items() if v})
    print(f"X10 {'HOLDS' if holds else 'FAILS'}")
    print(f"wrote {calls_p} sha256 {doc['calls_jsonl_sha256']}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if holds else 3


if __name__ == "__main__":
    sys.exit(main())
