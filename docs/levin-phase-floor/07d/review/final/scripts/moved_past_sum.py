"""Final review (levin-phase-floor 07d Part C, §C.2): descriptive recount from my extracts. Calls whose value moved past
the sum of 07c's and 07d's abserrs (exact Fractions), by converged state; row totals that moved past 07c's
total_abserr, and that differ at all. Read only but for stdout.
usage: python -I -B moved_past_sum.py"""
import hashlib, json
from fractions import Fraction as F
M = "/Users/ds283/Documents/Code/SecondaryGWKit/var/"
print("script", hashlib.sha256(open(__file__, "rb").read()).hexdigest())
def load(p):
    out = {}
    for l in open(p):
        d = json.loads(l)
        if not d.get("header"): out[d["key"]] = d
    return out
D = load(M + "levin-phase-floor-07d/review/final/extract_07d.jsonl")
C = load(M + "levin-phase-floor-07c/review/final/extract_07c.jsonl")
fx = lambda h: F(float.fromhex(h))
past = []; rows_diff = 0; rows_past = []
for k, d in D.items():
    c = C[k]; cc = {(x["kind"], x["index"]): x for x in c["calls"]}
    for x in d["calls"]:
        y = cc[(x["kind"], x["index"])]
        s = fx(x["abserr"]) + fx(y["abserr"])
        mv = abs(fx(x["value"]) - fx(y["value"]))
        if mv > s: past.append((float(mv / s), d["unit"], x["kind"], x["index"], x["converged"], y["converged"]))
    if (d["total"], d["total_abserr"]) != (c["total"], c["total_abserr"]):
        rows_diff += 1
        if d["total"] and c["total"] and abs(fx(d["total"]) - fx(c["total"])) > fx(c["total_abserr"]):
            rows_past.append((float(abs(fx(d["total"]) - fx(c["total"])) / fx(c["total_abserr"])), k))
past.sort(reverse=True); rows_past.sort(reverse=True)
print("calls moved past the sum", len(past), "converged under both", sum(p[4] and p[5] for p in past))
for p in past: print("  ", p)
print("rows whose totals differ", rows_diff, "rows moved past 07c's total_abserr", len(rows_past), "largest", rows_past[:3])
