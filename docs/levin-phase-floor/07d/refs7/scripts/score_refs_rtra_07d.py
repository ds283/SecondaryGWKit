"""levin-phase-floor prompt 07d section 6, Z4 (c): 07d Part A's (Rt) and (Ra) referenced census calls (sets ``Rt``, ``Rt~o``,
``Ra``, ``Ra~o`` of Part A's out/tables/scores_07d.json ``calls``, 120 entries), scored from 07d's census against Part A's
references (state/predictions.md part 5, Z4 (c)). New in 07d, after 07c's score_refs_partA_07c.py (a record, not edited),
whose rule and arithmetic it keeps. Read only.

- **The calls:** each entry's census call by Part A's manifests (var/levin-phase-floor-07d/measurement/state/
  calls_07d*.json ``calls``, its ``census``: ``<unit>|<g|a><index>``), as score_z8_07d.py reads them.
- **The reference and its stated error** are Part A's (``ref``, a decimal string; ``spread``).
- **The rule:** scored iff spread <= min(abserr)/100 over this census's abserr and 07c's census's for the call; otherwise
  "reported, not scored". A scored call unconverged here is "unconverged"; otherwise honest iff |v - ref| <= abserr, else
  "converged and NOT honest". Ratios are exact (Fractions of the hex values and of the reference's decimal string).
- **Beside (descriptive, not Z4 (c)):** every other entry of Part A's ``calls`` (the ``regression`` sets: 07b's U4 and 07c
  Part A's calls, R2-28, the W2 rows), scored the same way, so that Part A's own population is shown whole from this
  census; and Part A's verdict at 07c's code (``by.tree``) and Part A′'s V93T10 ratio where its table 7 has the call.

Writes OUT_JSON and prints a summary. Usage: python -B score_refs_rtra_07d.py RUN_DIR OUT_JSON
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import MAIN, RUN07C, header, sha256  # noqa: E402

PART_A = MAIN / "var" / "levin-phase-floor-07d" / "measurement"
SCORES = PART_A / "out" / "tables" / "scores_07d.json"
T7 = MAIN / "var" / "levin-phase-floor-07d" / "measurement-a2" / "out" / "tables" / "t7_scores.json"
MANIFESTS = sorted((PART_A / "state").glob("calls_07d*.json"))
SETS_C = ("Rt", "Rt~o", "Ra", "Ra~o")
COUNTS = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")


def FX(h):
    return Fraction(float.fromhex(h))


def reader(ck, units):
    out = {}
    with open(ck) as f:
        for line in f:
            u = line[10:60].split('"', 1)[0]
            if u in units:
                out[u] = json.loads(line)["data"]
    return out


def call_of(d, kind, index):
    cs = [c for c in d.get("calls" if kind == "group" else "other_calls") or [] if c["index"] == index]
    if len(cs) != 1:
        raise SystemExit(f"{d['unit']} {kind} #{index}: {len(cs)} calls")
    return cs[0]


def main():
    run, out_p = Path(sys.argv[1]), Path(sys.argv[2])
    ck = run / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Z4 (c), Part A's (Rt) and (Ra), scored from 07d's census",
                 [SCORES, T7] + MANIFESTS)
    man = {}
    for p in MANIFESTS:
        man.update(json.loads(p.read_text())["calls"])
    sc = json.loads(SCORES.read_text())["calls"]
    t7 = json.loads(T7.read_text())["calls"]
    want = {k: v for k, v in sc.items() if not man[k]["census"].startswith("r32:")}
    skipped = sorted(k for k in sc if k not in want)
    keys = {}
    for k in want:
        unit, rest = man[k]["census"].split("|")
        keys[k] = (unit, "group" if rest[0] == "g" else "analytic", int(rest[1:]))
    units = {t[0] for t in keys.values()}
    mine = reader(ck, units)
    theirs = reader(RUN07C / "checkpoint.jsonl", units)
    rows = {}
    for sid in sorted(want):
        t = keys[sid]
        w = want[sid]
        c, c7 = call_of(mine[t[0]], t[1], t[2]), call_of(theirs[t[0]], t[1], t[2])
        if "ref" not in w or w.get("spread") is None:
            rows[sid] = {"set": w["set"], "unit": t[0], "kind": t[1], "index": t[2], "verdict": "no reference",
                         "z4c": w["set"] in SETS_C}
            continue
        ref, spread = Fraction(w["ref"]), Fraction(w["spread"])
        v, e, v7, e7 = FX(c["value"]["hex"]), FX(c["abserr"]["hex"]), FX(c7["value"]["hex"]), FX(c7["abserr"]["hex"])
        scored = spread <= min(e, e7) / 100
        ratio = abs(v - ref) / e
        verdict = ("reported, not scored" if not scored else "unconverged" if not c["converged"]
                   else "honest" if ratio <= 1 else "converged and NOT honest")
        rows[sid] = {"set": w["set"], "z4c": w["set"] in SETS_C, "unit": t[0], "kind": t[1], "index": t[2],
                     "ref": w["ref"], "spread": w["spread"], "value": c["value"]["hex"], "abserr": c["abserr"]["hex"],
                     "converged": c["converged"], "regions": c["num_regions"], "max_depth": c["max_depth"],
                     "counts_07d": [c.get(k_) for k_ in COUNTS], "ratio": float(ratio),
                     "ratio_07c": float(abs(v7 - ref) / e7), "converged_07c": c7["converged"], "scored": scored,
                     "verdict": verdict, "partA_tree": (w.get("by") or {}).get("tree"),
                     "partA2_V93T10": ((t7.get(sid) or {}).get("by") or {}).get("V93T10")}

    def tally(xs):
        t = {}
        for x in xs:
            t.setdefault(x["set"], {}).setdefault(x["verdict"], 0)
            t[x["set"]][x["verdict"]] += 1
        return t

    c_rows = {k: x for k, x in rows.items() if x["z4c"]}
    bad = sorted(k for k, x in c_rows.items() if x["verdict"] == "converged and NOT honest")
    bad_all = sorted(k for k, x in rows.items() if x["verdict"] == "converged and NOT honest")
    doc = {"header": hdr, "rule": __doc__, "n_partA_entries": len(sc), "skipped_not_census": skipped,
           "z4c": {"n": len(c_rows), "by_set": tally(c_rows.values()), "converged_dishonest": bad,
                   "unconverged": {k: x["ratio"] for k, x in c_rows.items() if x["verdict"] == "unconverged"},
                   "not_scored": sorted(k for k, x in c_rows.items() if x["verdict"] in ("reported, not scored", "no reference")),
                   "max_ratio_honest": max((x["ratio"] for x in c_rows.values() if x["verdict"] == "honest"), default=None),
                   "route_changed": sum(1 for x in c_rows.values() if (x.get("counts_07d") or [0, 0])[1]),
                   "acted": sum(1 for x in c_rows.values() if (x.get("counts_07d") or [0])[0]),
                   "n_distinct_census_calls": len({(x["unit"], x["kind"], x["index"]) for x in c_rows.values()})},
           "all_partA": {"n": len(rows), "by_set": tally(rows.values()), "converged_dishonest": bad_all,
                         "converged_dishonest_ratios": {k: rows[k]["ratio"] for k in bad_all},
                         "unconverged": {k: x["ratio"] for k, x in rows.items() if x["verdict"] == "unconverged"},
                         "max_ratio_honest": max((x["ratio"] for x in rows.values() if x["verdict"] == "honest"), default=None)},
           "calls": rows}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("header", "rule", "calls")}, indent=1, default=str))
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
