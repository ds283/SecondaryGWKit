"""Final review (08 Part C; new in 08): my moved-past-the-sum list (moved_past_sum.json) against the census agent's
(census/out/scores/values_past_the_sum.md, read only), by (unit, kind, index) and move/sum to the agent's 4 significant
digits, and the knot counts. Read only but for stdout. usage: python -I -B compare_moved_past_sum.py"""
import hashlib, json, re
from pathlib import Path
FIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/final")
AG = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/census/out/scores/values_past_the_sum.md")
print("script", hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "agent md", hashlib.sha256(AG.read_bytes()).hexdigest())
mine = {(p[1], p[2], p[3]): p for p in json.load(open(FIN / "moved_past_sum.json"))["past"]}
ag = {}
for l in AG.read_text().splitlines():
    m = re.match(r"\| (\d+) \| (h-\S+) \| (\w+) \| (\d+) \| ([\d.]+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) \| (\d+)/(\d+)/(\d+) \|", l)
    if m:
        ag[(m[2], m[3], int(m[4]))] = (float(m[5]), int(m[10]), int(m[11]), int(m[12]))
print("mine", len(mine), "agent's", len(ag), "same set", set(mine) == set(ag))
print("only mine", sorted(set(mine) - set(ag)), "only agent's", sorted(set(ag) - set(mine)))
bad = [(k, mine[k][0], ag[k]) for k in set(mine) & set(ag)
       if float(f"{mine[k][0]:.4g}") != ag[k][0] or tuple(mine[k][6:9]) != ag[k][1:]]
print("differing in move/sum (4 s.f.) or counts:", bad)
