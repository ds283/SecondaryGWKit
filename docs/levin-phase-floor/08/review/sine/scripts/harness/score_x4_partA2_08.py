"""levin-phase-floor prompt 08 section 6, X4 (the rest of section 2.1's referenced calls): 08 Part A's scored set as Part
A'' scored it (493 calls: 07d Part A's (Rt) and (Ra), the regression sets of 07d Part A''s table 7, the carriers R2-28
and R:a:W2-0-12977-5 at both rtols and refs7's seven at both rtols with refs7's references, and 08 Part A's (Rb) on its
readings), scored from 08's census. New in 08, after Part A'''s score_add.py (docs/levin-phase-floor/08/measurement-add/
scripts/score_add.py, a record), whose reference look-up and rule it keeps: the references are those score_add.py read
(07d Part A's scores_07d.json, refs7's scores.json, Part A's rb_refs.json), the scored set is Part A's table 4 flag
(t4_variants.json ``scored``); each replay file names its census call in its ``capture.census`` (the VKDH5 records of
Part A''s replay directory, the mapping X8 checked); a call is honest iff |v - ref| <= abserr (mpmath, 40 digits, v and
abserr from the hex), unconverged if the census call is. Beside it, the rule's own flag over this census's and 07d's
census's abserr (spread <= min abserr / 100, or / 10 for (Rb), Part A's form), and 07d's census verdict. Read only.
Usage: python -B score_x4_partA2_08.py CENSUS_CALLS_JSONL COMPARE_CALLS_JSONL OUT_JSON OUT_MD
"""
import json
import sys
from collections import Counter
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import H_TREE, MAIN, REPLAYS_VKDH5, header, sha256  # noqa: E402

PARTA = MAIN / "var" / "levin-phase-floor-08" / "measurement"
PARTA_07D = MAIN / "var" / "levin-phase-floor-07d" / "measurement"
SC = PARTA_07D / "out" / "tables" / "scores_07d.json"
R7 = H_TREE / "docs" / "levin-phase-floor" / "07d" / "refs7" / "out" / "scores.json"
RB = PARTA / "out" / "refs" / "rb_refs.json"
T4 = PARTA / "out" / "tables" / "t4_variants.json"
CARRIER_SIDS = {"R:a:R2-28", "R:a:R2-28~o", "R:c-1e-7-0-13757-5", "R:c-1e-8-0-13757-5", "R:a:W2-0-12977-5",
                "R:a:W2-0-12977-5~o"}
REFS7_ROWS = {("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3), ("0-33699", 4), ("3-13905", 2),
              ("3-13905", 3)}
fx = float.fromhex


def main():
    calls_p, cmp_p, out_p, md_p = map(Path, sys.argv[1:5])
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: X4 on Part A''s scored set (493), from 08's census",
                 [SC, R7, RB, T4, calls_p, cmp_p])
    sc = json.loads(SC.read_text())["calls"]
    r7 = {}
    for c in json.loads(R7.read_text())["calls"]:
        uid, g = c["sid"].split("|g")
        r7[("-".join(uid.split("-")[-2:]), int(g))] = c
    rb = json.loads(RB.read_text())["calls"]
    t4 = json.loads(T4.read_text())["calls"]
    C = {}
    for line in open(calls_p):
        c = json.loads(line)
        C[(c["unit"], c["kind"], c["index"])] = c
    B = {}
    for line in open(cmp_p):
        c = json.loads(line)
        B[(c["unit"], c["kind"], c["index"])] = c
    rows = []
    not_census = []
    for f in sorted(REPLAYS_VKDH5.glob("*.json")):
        d = json.loads(f.read_text())
        fn = f.name
        if fn not in t4 or not t4[fn]["scored"]:
            continue
        sid = d["sid"]
        cap = d["capture"]
        ref = spread = setname = rule = None
        carrier = False
        if sid.startswith("a2:"):
            rec_sid = json.loads(Path(d["source"]["record"]).read_text())["sid"]
            e = sc.get(rec_sid)
            if e:
                ref, spread, setname, rule = mpf(e["ref"]), float(e["spread"]), e["set"], "partA"
            carrier = rec_sid in CARRIER_SIDS
            name = rec_sid
            if "|" not in cap["census"]:  # R:r31: R31's rehearsal row (R32's capture), not a census call
                not_census.append({"file": fn, "sid": sid, "name": name, "census": cap["census"], "set": setname})
                continue
            u, rest = cap["census"].split("|")
            key = (u, "group" if rest[0] == "g" else "analytic", int(rest[1:]))
        else:
            uid, idx = cap["unit"], cap["index"]
            row = "-".join(uid.split("-")[-2:])
            name = f"{uid}|g{idx}"
            carrier = (row, idx) in REFS7_ROWS
            if carrier:
                e = r7[(row, idx)]
                ref, spread, setname, rule = mpf(e["reference_30"]), float(e["spread"]), "refs7", "partA"
            elif f"{row}|g{idx}" in rb:
                e = rb[f"{row}|g{idx}"]
                ref, spread, setname, rule = mpf(e["reference_30"]), float(e["spread"]), "Rb", "rb"
            key = (uid, "group", idx)
        if ref is None:
            raise SystemExit(f"{fn}: scored in Part A's table 4 but no reference found")
        c, b = C[key], B[key]
        ab, v = fx(c["abserr"]), fx(c["value"])
        err = abs(mpf(v) - ref)
        ratio = float(err / mpf(ab)) if ab > 0 else float("inf")
        verdict = ("honest" if ratio <= 1 else "dishonest") if c["converged"] else "unconverged"
        ab7, v7 = fx(b["abserr"][1]), fx(b["value"][1])
        ratio7 = float(abs(mpf(v7) - ref) / mpf(ab7)) if ab7 > 0 else float("inf")
        verdict7 = ("honest" if ratio7 <= 1 else "dishonest") if b["converged"][1] else "unconverged"
        own = spread <= min(ab, ab7) / (100 if rule == "partA" else 10)
        rows.append({"file": fn, "sid": sid, "name": name, "census": "|".join(map(str, key)), "set": setname,
                     "carrier": carrier, "ratio": ratio, "verdict": verdict, "ratio_07d": ratio7, "verdict_07d": verdict7,
                     "spread": spread, "scored_own_rule_08_07d": own, "counts_08": [c["num_knot_checks"], c["num_knot_values"],
                                                                                    c["num_knot_solves"]]})
    tot = Counter(r["verdict"] for r in rows)
    tot7 = Counter(r["verdict_07d"] for r in rows)
    by_set = {}
    for r in rows:
        by_set.setdefault(r["set"].split("~")[0], Counter())[r["verdict"]] += 1
    dis = [r for r in rows if r["verdict"] == "dishonest"]
    holds = not dis
    hon = [r["ratio"] for r in rows if r["verdict"] == "honest"]
    doc = {"header": hdr, "n_scored": len(rows), "n_distinct_census_calls": len({r["census"] for r in rows}),
           "verdicts": dict(tot), "verdicts_07d": dict(tot7), "by_set": {k: dict(v) for k, v in by_set.items()},
           "dishonest": dis, "unconverged": [r for r in rows if r["verdict"] == "unconverged"],
           "max_ratio_honest": max(hon) if hon else None,
           "own_rule_not_scored": [r["name"] for r in rows if not r["scored_own_rule_08_07d"]],
           "carriers": [{k: r[k] for k in ("name", "census", "set", "ratio", "verdict", "ratio_07d", "verdict_07d", "counts_08")}
                        for r in rows if r["carrier"]],
           "rb_rows": [{k: r[k] for k in ("name", "ratio", "verdict", "ratio_07d", "counts_08")} for r in rows if r["set"] == "Rb"],
           "not_a_census_call": not_census, "holds": holds, "rows": rows}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    L = ["# levin-phase-floor 08 census: X4 on Part A''s scored set", ""] + [f"<!-- {h[2:]} -->" for h in hdr] + [""]
    L.append(f"{len(rows)} scored calls ({doc['n_distinct_census_calls']} distinct census calls): 08 {dict(tot)}; 07d's census {dict(tot7)}.")
    L.append(f"By set: {doc['by_set']}. Largest honest ratio {doc['max_ratio_honest']:.4g}.")
    L.append(f"In Part A's scored set but not a census call (not scored here): {not_census}.")
    L += ["", "| carrier | census call | ratio 08 | verdict | ratio 07d | verdict 07d | checks/values/solves |", "|---|---|---|---|---|---|---|"]
    for r in sorted(doc["carriers"], key=lambda x: x["name"]):
        L.append(f"| {r['name']} | {r['census']} | {r['ratio']:.3g} | {r['verdict']} | {r['ratio_07d']:.3g} | {r['verdict_07d']} | {'/'.join(map(str, r['counts_08']))} |")
    md_p.write_text("\n".join(L) + "\n")
    print("\n".join(L[-len(doc['carriers']) - 6:]))
    print(f"X4 on Part A''s set: {'holds' if holds else 'FAILS'}; dishonest {[(r['name'], r['ratio']) for r in dis]}; unconverged "
          f"{[(r['name'], r['ratio']) for r in doc['unconverged']]}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}; {md_p} sha256 {sha256(md_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
