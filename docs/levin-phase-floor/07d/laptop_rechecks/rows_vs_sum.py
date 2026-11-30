"""Laptop orchestrator, 07d §C.4: row totals moved past 07c's total_abserr, and past the sum of 07c's and 07d's, from the
review's extracts (read-only, stdout only). usage: python -I - < rows_vs_sum.py"""
import json
from fractions import Fraction as F
M = "/Users/ds283/Documents/Code/SecondaryGWKit/var/"
def load(p):
    out = {}
    for l in open(p):
        d = json.loads(l)
        if not d.get("header"): out[d["key"]] = d
    return out
D = load(M + "levin-phase-floor-07d/review/final/extract_07d.jsonl")
C = load(M + "levin-phase-floor-07c/review/final/extract_07c.jsonl")
fx = lambda h: F(float.fromhex(h))
p1 = []; p2 = []
for k, d in D.items():
    c = C[k]
    if not (d["total"] and c["total"]): continue
    mv = abs(fx(d["total"]) - fx(c["total"]))
    if mv > fx(c["total_abserr"]):
        p1.append((float(mv / fx(c["total_abserr"])), float(mv / (fx(c["total_abserr"]) + fx(d["total_abserr"]))),
                   float(fx(d["total_abserr"]) / fx(c["total_abserr"])), k))
    if mv > fx(c["total_abserr"]) + fx(d["total_abserr"]): p2.append(k)
p1.sort(reverse=True)
print("rows past 07c's total_abserr", len(p1), "; past the sum", len(p2), p2)
for r in p1: print("  move/e07c %.4f  move/(e07c+e07d) %.4f  e07d/e07c %.3f  %s" % r)
