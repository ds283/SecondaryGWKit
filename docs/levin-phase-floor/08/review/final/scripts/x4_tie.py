"""Final review (08 Part C; new in 08): a check of X4's references and call mapping together. For every row of my
x4x6.json from Part A''s set (src "08-A:..."), my ratio at 07d's census against Part A''s t4_variants.json
calls_add.json by.tree.ratio (tree = 07d's code, whose replays reproduce 07d's census), and my ratio at 08's census against
by.VKDH5.ratio (X8 holds: VKDH5's replays equal 08's census); equal to 1e-9 relative. (x4x6.py's own
tree_ratio_mismatch_07d_A compares 07d Part A's tree, 07c's code, with my "before", now 07d's census, so it no longer
ties anything and is not read.) Read only but for stdout. usage: python -I -B x4_tie.py"""
import hashlib, json
from pathlib import Path
FIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/final")
T4 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement-add/out/tables/calls_add.json")  # Part A''s per-call table (second attempt: Part A's t4 has no VKDH5)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("script", sha(__file__), "x4x6.json", sha(FIN / "x4x6.json"), "t4", sha(T4))
t4 = json.load(open(T4))["calls"]
rows = [r for r in json.load(open(FIN / "x4x6.json"))["Y4"]["rows"] if r["src"].startswith("08-A:")]
close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
bad = []; n = 0
for r in rows:
    by = t4[r["file"]]["by"]
    if by["tree"].get("ratio") is None or by["VKDH5"].get("ratio") is None:
        bad.append((r["file"], "no ratio in t4")); continue
    n += 1
    ok = close(r["ratio_07b"], by["tree"]["ratio"]) and close(r["ratio"], by["VKDH5"]["ratio"]) \
        and r["converged_07b"] == by["tree"]["converged"] and r["converged"] == by["VKDH5"]["converged"]
    if not ok:
        bad.append((r["file"], r["ratio_07b"], by["tree"]["ratio"], r["ratio"], by["VKDH5"]["ratio"]))
print("rows", len(rows), "compared", n, "differing", len(bad), bad[:10])
