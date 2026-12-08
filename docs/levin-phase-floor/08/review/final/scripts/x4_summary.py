"""Final review (levin-phase-floor 08 Part C, §C.2; new in 08): X4's tallies from my x4x6.json. Read only but for stdout.
usage: python -I -B x4_summary.py
By source: honest / NOT honest / unconverged-and-past (verdicts at 08's census, and at 07d's census for the same rows);
Part A''s set split by its `scored` flag; the carriers' ratios against §9.3.4's predictions; the newly knotted analytic
referenced calls (knots_lists_add.json old_n 0, new_n > 0); the largest ratios. Ratios were taken in exact Fractions
in x4x6.py and printed here as floats."""
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
FIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/final")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")
print("script", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
print("x4x6.json", hashlib.sha256((FIN / "x4x6.json").read_bytes()).hexdigest())
X = json.load(open(FIN / "x4x6.json"))
rows = X["Y4"]["rows"]
KL = json.load(open(WT / "docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json"))["calls"]
by = defaultdict(Counter)
for r in rows:
    grp = r["src"] if not r["src"].startswith("08-A:") else "08-A (Part A'' set) " + ("scored" if r.get("t4_scored") else "NOT scored by Part A")
    by[grp][r["verdict"]] += 1; by[grp]["07d:" + r["verdict_07b"]] += 1
    by[grp]["converged_false"] += not r["converged"]
for k, v in by.items():
    print(f"  {k:44} {dict(v)}")
A = [r for r in rows if r["src"].startswith("08-A:")]
sc = [r for r in A if r.get("t4_scored")]
print("Part A'' set: rows", len(A), "scored", len(sc), "distinct calls scored", len({r["census"] for r in sc}))
print("  scored at 08:", dict(Counter(r["verdict"] for r in sc)), " converged false:", [(r["sid"], r["ratio"]) for r in sc if not r["converged"]])
print("  scored at 07d:", dict(Counter(r["verdict_07b"] for r in sc)))
print("  dishonest at 07d (sid, ratio 07d -> 08):", [(r["sid"][-40:], round(r["ratio_07b"], 4), r["ratio"]) for r in sc if r["verdict_07b"] == "NOT honest"])
print("  not scored by Part A:", [(r["sid"], r["set"], r["ratio"], r["verdict"], r["agree_min"]) for r in A if not r.get("t4_scored")])
# carriers
pred = {"R2-28": "0.000132 and 0.000133", "W2-0-12977-5": "0.00033 and 0.00215", "refs7": "9.9e-7 to 0.00072", "Rb 2-21710 #3": "6.4e-5"}
car = []
for r in rows:
    tag = None
    if r["key"].startswith("0-13757@") and r["index"] == 5 and r["kind"] == "group":
        tag = "R2-28"
    elif "W2-0-12977-5" in r["sid"]:
        tag = "W2-0-12977-5"
    elif r["src"] == "08-A:refs7":
        tag = "refs7"
    elif r["src"] == "08-A:Rb" and r["key"].startswith("2-21710@") and r["index"] == 3:
        tag = "Rb 2-21710 #3"
    if tag:
        car.append((tag, r["sid"][-60:], r["unit"], r["index"], r["ratio"], r["ratio_07b"], r["verdict"], r["converged"]))
for c in sorted(car):
    print(f"  carrier {c[0]:14} pred {pred[c[0]]:22} {c[2]:18} #{c[3]} ratio 08 {c[4]:.4g} (07d {c[5]:.4g}) {c[6]} conv {c[7]}  [{c[1]}]")
for t in pred:
    rs = [c[4] for c in car if c[0] == t]
    print(f"  carrier {t}: n {len(rs)} min {min(rs):.4g} max {max(rs):.4g}")
# newly knotted analytic referenced calls
# newly read: Part A's reader did not read the call (old_n None; §9.3.1's 1,760); 82 referenced predicted
for nm, pr in (("newly read (old_n None)", lambda v: v["old_n"] is None),
               ("newly read and given knots (old_n None, new_n > 0)", lambda v: v["old_n"] is None and v["new_n"] > 0)):
    nk = [r for r in A if r["kind"] == "analytic" and r["sid"] in KL and pr(KL[r["sid"]])]
    print(f"{nm}: referenced rows", len(nk), "distinct", len({r["census"] for r in nk}), "scored", sum(bool(r.get("t4_scored")) for r in nk),
          dict(Counter(r["verdict"] for r in nk)), "max ratio", max((r["ratio"], r["sid"]) for r in nk))
# the largest ratios
conv = sorted((r for r in rows if r["converged"]), key=lambda r: -r["ratio"])[:6]
print("largest converged ratios at 08:", [(r["sid"][-40:], r["src"], round(r["ratio"], 5), round(r["ratio_07b"], 5)) for r in conv])
print("converged and dishonest at 08:", [r["sid"] for r in rows if r["converged"] and r["ratio"] > 1])
print("distinct calls overall", X["Y4"]["n_distinct_calls"], "rows", len(rows), "R2-28 rows", [(r["sid"], r["ratio"]) for r in rows if r["r228"]])
