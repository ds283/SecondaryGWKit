"""Final review (levin-phase-floor 08 Part C, §C.2; copied from 07d's review, "prompt 08": 08's census (my extract) is the
after, 07d's (07d's review's extract, SHA-256 asserted) the before; the list written to OUT_JSON; each call's knot
counts kept): descriptive recount from my extracts. Calls whose value moved past the sum of 07d's and 08's abserrs
(exact Fractions), by converged state; row totals that moved past 07d's total_abserr, and that differ at all. Read
only but for stdout and OUT_JSON.
usage: python -I -B moved_past_sum.py OUT_JSON"""
import hashlib, json, sys
from fractions import Fraction as F
M = "/Users/ds283/Documents/Code/SecondaryGWKit/var/"
print("script", hashlib.sha256(open(__file__, "rb").read()).hexdigest())
def load(p, want=None):  # prompt 08: SHA-256 asserted
    h = hashlib.sha256(open(p, "rb").read()).hexdigest(); assert want is None or h == want; print(p, h)
    out = {}
    for l in open(p):
        d = json.loads(l)
        if not d.get("header"): out[d["key"]] = d
    return out
D = load(M + "levin-phase-floor-08/review/final/extract_08.jsonl")  # prompt 08
C = load(M + "levin-phase-floor-07d/review/final/extract_07d.jsonl",
         "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82")  # prompt 08
fx = lambda h: F(float.fromhex(h))
past = []; rows_diff = 0; rows_past = []
for k, d in D.items():
    c = C[k]; cc = {(x["kind"], x["index"]): x for x in c["calls"]}
    for x in d["calls"]:
        y = cc[(x["kind"], x["index"])]
        s = fx(x["abserr"]) + fx(y["abserr"])
        mv = abs(fx(x["value"]) - fx(y["value"]))
        if mv > s: past.append((float(mv / s), d["unit"], x["kind"], x["index"], x["converged"], y["converged"],
                                x["num_knot_checks"], x["num_knot_values"], x["num_knot_solves"]))  # prompt 08
    if (d["total"], d["total_abserr"]) != (c["total"], c["total_abserr"]):
        rows_diff += 1
        if d["total"] and c["total"] and abs(fx(d["total"]) - fx(c["total"])) > fx(c["total_abserr"]):
            rows_past.append((float(abs(fx(d["total"]) - fx(c["total"])) / fx(c["total_abserr"])), k))
past.sort(reverse=True); rows_past.sort(reverse=True)
print("calls moved past the sum", len(past), "converged under both", sum(p[4] and p[5] for p in past),
      "by rtol", {rt: sum(p[1].startswith("h-" + rt) for p in past) for rt in ("1e-7", "1e-8")},
      "by kind", {k: sum(p[2] == k for p in past) for k in ("group", "analytic")})  # prompt 08
for p in past: print("  ", p)
print("rows whose totals differ", rows_diff, "rows moved past 07d's total_abserr", len(rows_past), "largest", rows_past[:6])
open(sys.argv[1], "w").write(json.dumps(dict(past=past, rows_diff=rows_diff, rows_past=rows_past), indent=1))  # prompt 08
