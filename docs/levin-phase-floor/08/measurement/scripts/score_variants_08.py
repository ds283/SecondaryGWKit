"""levin-phase-floor prompt 08 Part A (section 2.5; section 2.6 tables 4 and 5): the variants scored. New in 08 Part A,
after 07d Part A''s score_a2.py (its rule).

References (read only; exact, by mpmath at 40 digits as score_a2.py):
- the a2 calls: 07d Part A''s out/tables/scores_07d.json ``calls`` (ref to 25 digits, spread, set), keyed by the V93T10
  record's ``sid``; scored where spread <= min abserr / 100 over the codes scored (score_a2.py's rule);
- refs7's seven calls: docs/levin-phase-floor/07d/refs7/out/scores.json (fccsplit-r2, its spread), applied at both rtols
  (the integrand does not depend on rtol); the same scoring rule;
- (Rb): out/refs/rb_refs.json (score_rb_08.py: fccsplit-r2, spread = max - min over the call's readings); scored where
  the spread is below a tenth of min abserr (prompt section 2.1), else reported.
Verdicts: converged and |v - ref| <= abserr honest; converged and above dishonest; else unconverged.

The carriers: R2-28 (R:a:R2-28, ~o, R:c-1e-7-0-13757-5, R:c-1e-8-0-13757-5), R:a:W2-0-12977-5 (and ~o), refs7's seven at
both rtols. A variant **qualifies** if no referenced scored call honest or unconverged at the tree is dishonest under it,
and every carrier is honest or unconverged.
Table 5: per call kind (group / analytic, by the label), sums over every replayed call of regions, subregion solves,
wall, the variant's num_08_* counts, and the calls given no knots.
Usage: python -B score_variants_08.py REPLAY_DIR VARIANT [VARIANT ...]
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import PARTA_07D, ROOT, TREE, header_dict  # noqa: E402

fx = float.fromhex


def num(x):
    """v2: a count as the replay record holds it (replay_07d's jsonable writes floats as hex strings)."""
    return 0 if x is None else (float.fromhex(x) if isinstance(x, str) else x)
CARRIER_SIDS = {"R:a:R2-28", "R:a:R2-28~o", "R:c-1e-7-0-13757-5", "R:c-1e-8-0-13757-5", "R:a:W2-0-12977-5",
                "R:a:W2-0-12977-5~o"}
REFS7_ROWS = {("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3), ("0-33699", 4), ("3-13905", 2),
              ("3-13905", 3)}


def main():
    rep_dir, variants = Path(sys.argv[1]), sys.argv[2:]
    codes = ["tree"] + variants
    out_md, out_json = ROOT / "out" / "tables" / "t4_variants.md", ROOT / "out" / "tables" / "t4_variants.json"
    out5 = ROOT / "out" / "tables" / "t5_cost.md"
    for p in (out_md, out_json, out5):
        if p.exists():
            raise SystemExit(f"{p} exists")
    sc_p = PARTA_07D / "out" / "tables" / "scores_07d.json"
    r7_p = TREE / "docs" / "levin-phase-floor" / "07d" / "refs7" / "out" / "scores.json"
    rb_p = ROOT / "out" / "refs" / "rb_refs.json"
    sc = json.loads(sc_p.read_text())["calls"]
    r7 = {}
    for c in json.loads(r7_p.read_text())["calls"]:
        uid, g = c["sid"].split("|g")
        row = "-".join(uid.split("-")[-2:])
        r7[(row, int(g))] = c
    rb = json.loads(rb_p.read_text())["calls"] if rb_p.exists() else {}
    files = sorted(p.name for p in (rep_dir / "tree").glob("*.json"))
    calls = {}
    T4 = {c: Counter() for c in codes}
    T4set = defaultdict(lambda: {c: Counter() for c in codes})
    T5 = {c: defaultdict(Counter) for c in codes}
    conv = {v: Counter() for v in variants}
    for fn in files:
        docs = {c: json.loads((rep_dir / c / fn).read_text()) for c in codes if (rep_dir / c / fn).exists()}
        if set(docs) != set(codes):
            raise SystemExit(f"{fn}: missing replays {set(codes) - set(docs)}")
        tr = docs["tree"]
        sid = tr["sid"]
        label = tr.get("notify_label") or ""
        kind = "g" if "group" in label else "a"
        ref, spread, setname, rule = None, None, None, None
        if sid.startswith("a2:"):
            rec_sid = json.loads(Path(tr["source"]["record"]).read_text())["sid"]
            e = sc.get(rec_sid)
            if e:
                ref, spread, setname, rule = mpf(e["ref"]), float(e["spread"]), e["set"], "partA"
            carrier = rec_sid in CARRIER_SIDS
            name = rec_sid
        else:
            cap = tr["capture"]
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
        ab = {c: fx(docs[c]["replay"]["abserr"]) for c in codes}
        by = {}
        for c in codes:
            r = docs[c]["replay"]
            by[c] = {"value": r["value"], "abserr": r["abserr"], "converged": r["converged"],
                     "num_regions": r["num_regions"], "wall_s": num(docs[c]["wall_s"]),
                     "solves": docs[c].get("num_subregion_solves"), "extra": docs[c].get("extra_08", {}),
                     "equals_tree": all(r[k] == tr["replay"][k] for k in ("value", "abserr", "converged", "num_regions",
                                                                         "max_depth"))}
            T5[c][kind]["calls"] += 1
            T5[c][kind]["regions"] += r["num_regions"]
            T5[c][kind]["solves"] += int(num(docs[c].get("num_subregion_solves")))
            T5[c][kind]["wall_ms"] += int(1000 * num(docs[c]["wall_s"]))
            for k, v in (docs[c].get("extra_08") or {}).items():
                T5[c][kind][k] += int(num(v))
            if c != "tree":
                T5[c][kind]["touched"] += int(not by[c]["equals_tree"])
        for v in variants:
            a, b = tr["replay"]["converged"], docs[v]["replay"]["converged"]
            if a and not b:
                conv[v]["lost"] += 1
            if b and not a:
                conv[v]["gained"] += 1
        scored = None
        if ref is not None:
            scored = spread <= min(ab.values()) / (100 if rule == "partA" else 10)
            for c in codes:
                r = docs[c]["replay"]
                ratio = float(abs(mpf(fx(r["value"])) - ref) / mpf(ab[c])) if ab[c] > 0 else float("inf")
                by[c]["ratio"] = ratio
                by[c]["verdict"] = ("honest" if ratio <= 1 else "dishonest") if r["converged"] else "unconverged"
                if scored:
                    T4[c][by[c]["verdict"]] += 1
                    T4set[setname.split("~")[0]][c][by[c]["verdict"]] += 1
        calls[fn] = {"sid": sid, "name": name, "kind": kind, "set": setname, "carrier": carrier, "scored": scored,
                     "spread": spread, "by": by}
    qual = {}
    for v in variants:
        new_dis = [k for k, c in calls.items() if c["scored"] and c["by"]["tree"].get("verdict") in
                   ("honest", "unconverged") and c["by"][v].get("verdict") == "dishonest"]
        car_bad = [k for k, c in calls.items() if c["carrier"] and c["by"][v].get("verdict") == "dishonest"]
        qual[v] = {"qualifies": not new_dis and not car_bad, "new_dishonest": [calls[k]["name"] for k in new_dis],
                   "carriers_dishonest": [calls[k]["name"] for k in car_bad]}
    doc = {"header": header_dict(__file__, inputs=[sc_p, r7_p] + ([rb_p] if rb_p.exists() else [])),
           "codes": codes, "table4": {c: dict(T4[c]) for c in codes},
           "table4_by_set": {s: {c: dict(v[c]) for c in codes} for s, v in T4set.items()},
           "converged_changes": {v: dict(conv[v]) for v in variants}, "qualification": qual,
           "table5": {c: {k: dict(v) for k, v in T5[c].items()} for c in codes}, "calls": calls}
    out_json.write_text(json.dumps(doc, indent=1))
    L = ["# levin-phase-floor 08 Part A: table 4, the variants on the referenced calls, the carriers and (Rb)", "",
         "| code | honest | dishonest | unconverged | conv lost / gained | qualifies | new dishonest | carriers dishonest |",
         "|---|---|---|---|---|---|---|---|"]
    for c in codes:
        q = qual.get(c, {})
        cv = conv.get(c, {})
        L.append(f"| {c} | {T4[c]['honest']} | {T4[c]['dishonest']} | {T4[c]['unconverged']} | "
                 f"{cv.get('lost', 0) if c != 'tree' else '–'} / {cv.get('gained', 0) if c != 'tree' else '–'} | "
                 f"{'–' if c == 'tree' else ('yes' if q['qualifies'] else 'no')} | {', '.join(q.get('new_dishonest', []))} |"
                 f" {', '.join(q.get('carriers_dishonest', []))} |")
    L += ["", "### By set (scored calls)", ""]
    for s, v in sorted(T4set.items()):
        L.append(f"- {s}: " + "; ".join(f"{c} {dict(v[c])}" for c in codes))
    L += ["", "### The carriers (ratio |v - ref| / abserr, verdict)", "",
          "| call | " + " | ".join(codes) + " |", "|---|" + "---|" * len(codes)]
    for k, c in sorted(calls.items(), key=lambda kv: kv[1]["name"]):
        if c["carrier"]:
            L.append(f"| {c['name']} | " + " | ".join(f"{c['by'][x].get('ratio', float('nan')):.3g} "
                                                     f"{c['by'][x].get('verdict', '')[:4]}" for x in codes) + " |")
    L += ["", "### (Rb) (scored: spread < min abserr / 10)", "",
          "| call | scored | spread | " + " | ".join(codes) + " |", "|---|---|---|" + "---|" * len(codes)]
    for k, c in sorted(calls.items(), key=lambda kv: kv[1]["name"]):
        if c["set"] == "Rb":
            L.append(f"| {c['name']} | {c['scored']} | {c['spread']:.2g} | " + " | ".join(
                f"{c['by'][x].get('ratio', float('nan')):.3g} {c['by'][x].get('verdict', '')[:4]}" for x in codes) + " |")
    out_md.write_text("\n".join(L) + "\n")
    M = ["# levin-phase-floor 08 Part A: table 5, the cost of each variant against 07d's code, per call kind", "",
         "| code | kind | calls | regions / 07d | solves / 07d | wall / 07d | touched | num_08 counts |",
         "|---|---|---|---|---|---|---|---|"]
    for c in codes:
        for kind in ("g", "a"):
            t, b = T5[c].get(kind, {}), T5["tree"].get(kind, {})
            if not t:
                continue
            ext = {k: v for k, v in t.items() if k.startswith("num_08_")}
            M.append(f"| {c} | {kind} | {t['calls']} | {t['regions'] / max(b['regions'], 1):.3f} | "
                     f"{t['solves'] / max(b['solves'], 1):.3f} | {t['wall_ms'] / max(b['wall_ms'], 1):.3f} | "
                     f"{t.get('touched', 0)} | {ext} |")
    out5.write_text("\n".join(M) + "\n")
    print("\n".join(L[:14]))
    print("\n".join(M))


if __name__ == "__main__":
    main()
