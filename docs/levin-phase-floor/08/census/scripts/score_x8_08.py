"""levin-phase-floor prompt 08 section 9.3.4, X8 ("the code is VKDH5"), at the census's stop check (third, after X10 and X1).
New in 08, after 07d's score_z8_07d.py (a record, not edited), whose form it keeps. Read only.

The records (state/predictions.md part 7, X8): every file of Part A''s
var/levin-phase-floor-08/measurement-add/out/replays/VKDH5/ (4,294), each checked first against its SHA-256 and size in
docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt. Each record names its census call in its
``capture.census``: a string ``<unit>|<g|a><index>`` (the 4,220 ``a2:`` records; an entry with an ``override`` was
replayed at the override's rtol and its name is the call at that rtol), or a dict with ``unit`` and ``index`` and 07d's
census record of the call (the 74 ``cap:`` records, group calls).

**The mapping is checked**: the census call so named must exist, with the record's rtol (a record whose rtol no census
call so named has is not scored, listed), and the record's atol, x_span and notify_label equal to the census call's
(hex; a mismatch is listed and the record not scored, as a fault). For a ``cap:`` record, its ``census`` dict (07d's
record) must equal 07d's census call (this census's compare record) in value, abserr, converged, num_regions, max_depth.

**The comparison**: the record's ``replay`` against this census's call in value and abserr (``float.hex``),
``converged``, ``num_regions`` and ``max_depth``; its ``extra_08`` against the call's counts by section 1.4's mapping
(``num_knot_checks`` = ``num_08_checks``, ``num_knot_values`` = ``num_08_value_changed``, ``num_knot_solves`` =
``num_08_extra_solves``; ``knots_supplied`` = not ``num_08_no_knots``); and the call's passed list's SHA-256 against
measurement-add/state/knots_lists_add.json's ``knots_sha256`` for the record's sid (and the record's own ``knots_sha256``).
X8 holds iff every scored record is equal in all of these.
Usage: python -B score_x8_08.py CENSUS_CALLS_JSONL COMPARE_CALLS_JSONL OUT_JSON
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import KNOTS_LISTS_ADD, MAIN, REPLAYS_VKDH5, REPLAYS_VKDH5_LIST, header, sha256  # noqa: E402

KEYS = ("value", "abserr", "converged", "num_regions", "max_depth")
MAP = (("num_knot_checks", "num_08_checks"), ("num_knot_values", "num_08_value_changed"),
       ("num_knot_solves", "num_08_extra_solves"))


def main():
    calls_p, cmp_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: X8, the census against VKDH5's replays",
                 [REPLAYS_VKDH5_LIST, KNOTS_LISTS_ADD, calls_p, cmp_p])
    for l in hdr:
        print(l, flush=True)
    kept = {}
    for line in REPLAYS_VKDH5_LIST.read_text().splitlines():
        if line and not line.startswith("#"):
            s, z, rel = line.split(None, 2)
            kept[rel] = (s, int(z))
    files = sorted(REPLAYS_VKDH5.glob("*.json"))
    bad_files = [str(f) for f in files if kept.get(str(f.relative_to(MAIN))) != (sha256(f), f.stat().st_size)]
    if bad_files or len(files) != len(kept):
        raise SystemExit(f"replay files differ from their list: {bad_files[:5]} ({len(files)} files, {len(kept)} listed)")
    kl = json.loads(KNOTS_LISTS_ADD.read_text())["calls"]
    C = {}
    for line in open(calls_p):
        c = json.loads(line)
        C[(c["unit"], c["kind"], c["index"])] = c
    B = {}
    for line in open(cmp_p):
        c = json.loads(line)
        B[(c["unit"], c["kind"], c["index"])] = c
    rows, not_scored, faults = [], [], []
    for f in files:
        d = json.loads(f.read_text())
        cap = d["capture"]
        cen = cap["census"]
        if isinstance(cen, str) and "|" not in cen:  # e.g. R:r31, "r32:h-1e-7-3-122": R31's rehearsal row, not a census call
            not_scored.append([f.name, f"not a census call ({cen})", None])
            continue
        if isinstance(cen, str):
            u, rest = cen.split("|")
            key = (u, "group" if rest[0] == "g" else "analytic", int(rest[1:]))
            rec07d = None
        else:
            key = (cen["unit"] if "unit" in cen else cap["unit"], "group", cap["index"])
            rec07d = cen
        c = C.get(key)
        if c is None:
            not_scored.append([f.name, "no census call so named", list(key)])
            continue
        if float(c["rtol"]).hex() != d["rtol"]:
            not_scored.append([f.name, f"rtol {d['rtol']} is not the census call's ({c['rtol']})", list(key)])
            continue
        mism = []
        if c["atol"] is not None and float(c["atol"]).hex() != d["atol"]:
            mism.append("atol")
        if list(c["x_span"]) != list(d["x_span"]):
            mism.append("x_span")
        if c["label"] != d["notify_label"]:
            mism.append("notify_label")
        if rec07d is not None:
            b = B.get(key)
            got = None if b is None else [b["value"][1], b["abserr"][1], b["converged"][1], b["num_regions"][1], b["max_depth"][1]]
            want = [rec07d[k] for k in KEYS]
            if got != want:
                mism.append("cap census record against 07d's census")
        if mism:
            faults.append([f.name, mism, list(key)])
            continue
        rp = d["replay"]
        eq5 = [rp[k] == c[k] for k in KEYS]
        e8 = d["extra_08"]
        eqc = [c[a] == e8[b] for a, b in MAP] + [c["knots_supplied"] == (not e8["num_08_no_knots"])]
        ks = (kl.get(d["sid"]) or {}).get("knots_sha256")
        eqk = [c["sha256_passed"] == ks, c["sha256_passed"] == d.get("knots_sha256")]
        ok = all(eq5) and all(eqc) and all(eqk)
        rows.append({"file": f.name, "sid": d["sid"], "census": "|".join(map(str, key)), "set": cap.get("set"),
                     "override": cap.get("override"), "ok": ok,
                     "five_differing": [k for k, e in zip(KEYS, eq5) if not e],
                     "counts_differing": [n for n, e in zip(("checks", "values", "solves", "supplied"), eqc) if not e],
                     "knots_sha_equal_lists_json": eqk[0], "knots_sha_equal_record": eqk[1],
                     "acted": (c["num_knot_checks"] or 0) > 0})
    n_fail = sum(1 for r in rows if not r["ok"])
    distinct = len({r["census"] for r in rows})
    holds = n_fail == 0 and not faults
    doc = {"header": hdr, "n_files": len(files), "n_scored": len(rows), "n_distinct_census_calls": distinct,
           "n_equal": len(rows) - n_fail, "n_differing": n_fail, "not_scored": not_scored, "mapping_faults": faults,
           "n_acted": sum(r["acted"] for r in rows), "x8_holds": holds,
           "differing": [r for r in rows if not r["ok"]][:100], "records": rows}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    print(f"{len(files)} replay files equal to their list; scored {len(rows)} ({distinct} distinct census calls); "
          f"not scored {len(not_scored)} {not_scored[:5]}; mapping faults {len(faults)} {faults[:5]}")
    print(f"equal {len(rows) - n_fail}; differing {n_fail} {[r for r in rows if not r['ok']][:5]}; acted {doc['n_acted']}")
    print(f"X8 {'HOLDS' if holds else 'FAILS'}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if holds else 3


if __name__ == "__main__":
    sys.exit(main())
