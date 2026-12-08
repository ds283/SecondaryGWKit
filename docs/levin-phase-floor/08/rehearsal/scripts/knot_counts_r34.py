"""Section 9.3.4's knot prediction for section 5, scored every way round, and the knot counts of the rows and records S3
lists (prompt 08 section 5 and 9.3.4; descriptive beside S3).

levin-phase-floor 08, rehearsal agent, R34. New (prompt 08; after 07d's cc_counts_r33.py in form). Reads only:
out/replay_calls.checks.json (the replay's record-by-record check: every check holds the knot_08 of the one call that
reproduces its record bit for bit, and rows_knot_08 holds, per row, the counts summed over EVERY call of its unit),
out/qsi_rows_r33_r34.csv (the moved rows of R33 -> R34), out/qsi_records_r33_r34.csv (the Levin records differing in a
non-timing field), out/s3_scores.json and state/replay_rows.json. Imports no tree code.

The prediction (section 9.3.4, "section 5, R34 against R33"): "Inside [QuadSourceIntegral], a row may move only if one of
its calls has num_knot_checks above 0; every other row equals R33's." Scored on the rows: (moved, a call with a check),
(moved, no call with a check) -- each one a failure --, (unmoved, a call with a check), (unmoved, none). Holds iff the
second class is empty. The same four classes on the Levin records (a record differing iff it is in the records CSV, its
call's num_knot_checks from the check), descriptive: a record of a call with no check that differs is listed. Also: every
call given knots (knots_supplied), and none with a reversed span; the knot counts by kind; the knot counts of the four
group records beyond e33 + e34 and of the rows whose new declaration is smaller (S3 (a)) and S3's largest row.

    python -B knot_counts_r34.py
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

Z = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal")
CK = Z / "out" / "replay_calls.checks.json"
ROWS = Z / "out" / "qsi_rows_r33_r34.csv"
RECS = Z / "out" / "qsi_records_r33_r34.csv"
S3 = Z / "out" / "s3_scores.json"
RR = Z / "state" / "replay_rows.json"
K3 = ("num_knot_checks", "num_knot_values", "num_knot_solves")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def k4(x):
    return tuple(float(v) for v in x)


def main():
    print(f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}")
    for p in (CK, ROWS, RECS, S3, RR):
        print(f"# input {p} sha256 {sha256(p)}")
    d = json.loads(CK.read_text())
    checks = d["checks"]
    assert all(c["reproduces"] for c in checks), "a check that does not reproduce"
    rows_all = [k4(e["key"]) for e in json.loads(RR.read_text())["rows"]]
    per_row = {k4(r["key"]): r for r in d["rows_knot_08"]}
    assert set(per_row) == set(rows_all) and len(rows_all) == 864
    assert all(r["status"] == "done" for r in per_row.values())
    with open(ROWS) as f:
        moved = {k4((r["k"], r["q"], r["r"], r["z_response"])): r for r in csv.DictReader(f)}
    with open(RECS) as f:
        recdiff = {(k4((r["k"], r["q"], r["r"], r["z_response"])), r["record"]): r for r in csv.DictReader(f)}
    print(f"rows {len(rows_all)}; moved {len(moved)}; records checked {len(checks)}; records differing {len(recdiff)}")
    print(f"calls given no knots: {len(d['calls_no_knots_08'])}; calls given knots over a reversed span: "
          f"{len(d['calls_reversed_with_knots_08'])}")
    for x in d["calls_no_knots_08"] + d["calls_reversed_with_knots_08"]:
        print(f"  {x}")
    # --- rows, every way round
    cls = Counter()
    fail, unmoved_acted = [], []
    for key in rows_all:
        c = per_row[key]["counts"]
        acted = (c.get("group|calls with a knot check", 0) + c.get("other|calls with a knot check", 0)) > 0
        nochk = c.get("group|<no count>", 0) + c.get("other|<no count>", 0)
        assert nochk == 0, (key, c)
        mv = key in moved
        cls[(("moved" if mv else "unmoved"), ("a call with a knot check" if acted else "no call with a knot check"))] += 1
        if mv and not acted:
            fail.append({"key": list(key), "counts": c, "kinds_differing": moved[key]["kinds_differing"]})
        if acted and not mv:
            unmoved_acted.append({"key": list(key), "counts": c})
    print("ROWS (section 9.3.4: a row may move only if one of its calls has num_knot_checks above 0):")
    for k, v in sorted(cls.items()):
        print(f"  {k[0]:8s} | {k[1]}: {v}")
    print(f"  moved rows with no call acted on (the prediction's failures): {len(fail)}")
    for x in fail:
        print(f"    {x}")
    print(f"  unmoved rows with a call acted on: {len(unmoved_acted)}")
    for x in unmoved_acted[:40]:
        print(f"    {x['key']} {x['counts']}")
    print(f"PREDICTION {'HOLDS' if not fail else 'FAILS'}: {len(fail)} moved rows without a knot check")
    # --- records, every way round
    rc = Counter()
    rec_fail, rec_acted_same = [], []
    for c in checks:
        key = k4(c["key"])
        kind = "group" if c["path"].startswith("WKB_Levin") else "analytic"
        kn = c["knot_08"]
        assert kn is not None and kn["num_knot_checks"] is not None, c["path"]
        acted = kn["num_knot_checks"] > 0
        dif = (key, c["path"]) in recdiff
        rc[(kind, "differs" if dif else "equal", "checked" if acted else "no check")] += 1
        if dif and not acted:
            rec_fail.append({"key": list(key), "path": c["path"], "knot_08": kn,
                             "fields": recdiff[(key, c["path"])]["fields_differing"]})
        if acted and not dif:
            rec_acted_same.append({"key": list(key), "path": c["path"], "knot_08": kn})
    print("RECORDS (kind | differs from R33 in a stored non-timing field | its call had a knot check):")
    for k, v in sorted(rc.items()):
        print(f"  {k[0]:8s} | {k[1]:7s} | {k[2]}: {v}")
    print(f"  records differing whose call had no knot check: {len(rec_fail)}")
    for x in rec_fail[:40]:
        print(f"    {x}")
    ac = Counter(x["path"].split(".")[-1] if x["path"].startswith("analytic") else "group" for x in rec_acted_same)
    print(f"  records equal to R33 whose call had a knot check: {len(rec_acted_same)} by block {dict(sorted(ac.items()))}")
    # --- totals
    tot = Counter()
    for c in checks:
        kind = "group" if c["path"].startswith("WKB_Levin") else "analytic"
        for k in K3:
            tot[(kind, k)] += c["knot_08"][k]
        tot[(kind, "calls")] += 1
        tot[(kind, "calls with a check")] += c["knot_08"]["num_knot_checks"] > 0
        tot[(kind, "calls returning K")] += c["knot_08"]["num_knot_values"] > 0
        tot[(kind, "calls given an empty list")] += c["knot_08"]["knots_len"] == 0
    print(f"knot counts by kind over the checked calls: {dict(sorted(tot.items()))}")
    # --- S3's lists
    s3 = json.loads(S3.read_text())
    by = {(k4(c["key"]), c["path"]): c for c in checks}
    print("S3 (b): the group records beyond e33 + e34, with their calls' counts:")
    for x in s3["records_beyond_bound"]:
        c = by[(k4(x["key"]), x["record"])]
        print(f"  {x['key']} {x['record']} {x['label']}: ratio {x['ratio']:.4f}; smaller declaration {x['smaller_declaration']}; "
              f"knot {c['knot_08']}; refusals {c['refusals_07b']}; chase {c['chase_07c']}; cc {c['cc_07d']}")
    print(f"S3 (a): rows whose new declaration is smaller: {s3['smaller_declaration_rows']}; failing {len(s3['smaller_declaration_failing'])}")
    sm = [k for k in rows_all if k in moved and float.fromhex(moved[k]["total_abserr_34"]) < float.fromhex(moved[k]["total_abserr_33"])]
    for k in sm:
        print(f"  {list(k)}: |d|/(e33+e34) {float(moved[k]['s3_abs_dtotal_over_sum_abserr']):.3e}; counts {per_row[k]['counts']}")
    w = max(moved, key=lambda k: float(moved[k]["s3_abs_dtotal_over_sum_abserr"]))
    print(f"S3's largest row {list(w)}: {float(moved[w]['s3_abs_dtotal_over_sum_abserr']):.4e}; counts {per_row[w]['counts']}")
    out = Z / "out" / "knot_counts.json"
    out.write_text(json.dumps({"row_classes": {"|".join(k): v for k, v in cls.items()}, "row_failures": fail,
                               "unmoved_rows_acted": unmoved_acted, "record_classes": {"|".join(k): v for k, v in rc.items()},
                               "records_differing_without_check": rec_fail, "records_equal_with_check": rec_acted_same,
                               "totals": {"|".join(k): v for k, v in tot.items()}, "holds": not fail}, indent=1))
    print(f"wrote {out} sha256 {sha256(out)}")
    return 0 if not fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
