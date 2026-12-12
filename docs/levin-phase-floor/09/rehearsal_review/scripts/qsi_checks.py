"""
levin-phase-floor 09 Part C review: P3 (named columns), P4 (a)(b)(c), P5 and the False counts,
on the QuadSourceIntegral row pairs compare_stores.py matched by identity (A = R34, B = R35).
Exact arithmetic with fractions.Fraction on the stored doubles; ulps with math.ulp.
"""

import json
import math
import statistics
import struct
import sys
from collections import Counter
from fractions import Fraction as F

PAIRS = sys.argv[1]
OUT = sys.argv[2]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def bits(x):
    return (
        None
        if x is None
        else struct.pack("<d", x) if isinstance(x, float) else ("i", x)
    )


def quant(xs):
    xs = sorted(xs)
    n = len(xs)
    q = lambda p: xs[min(n - 1, int(p * (n - 1) + 0.5))]
    return {
        "n": n,
        "min": xs[0],
        "median": statistics.median(xs),
        "p90": q(0.90),
        "p99": q(0.99),
        "max": xs[-1],
    }


pairs = json.load(open(PAIRS))
say(f"# pairs {PAIRS}: {len(pairs)}")

# ---- P3, the named columns, bit for bit
NAMED = [
    "total",
    "total_abserr",
    "total_converged",
    "numeric_quad",
    "WKB_Levin",
    "analytic_rad",
    "b",
    "total_phase_limited",
]
p3 = Counter()
meta_existing_equal = 0
for p in pairs:
    a, b = p["A"]["row"], p["B"]["row"]
    for c in NAMED:
        p3[c] += bits(a[c]) == bits(b[c])
say("P3 named columns bit-identical (rows of %d): %s" % (len(pairs), dict(p3)))

# ---- P5
tcA = sum(1 for p in pairs if p["A"]["row"]["total_converged"] == 1)
tcB = sum(1 for p in pairs if p["B"]["row"]["total_converged"] == 1)
say(f"P5 total_converged True: R34 {tcA}, R35 {tcB}, of {len(pairs)}")

# ---- P4 (a)
dis_a, decided, margins, float_dis, sum_mismatch, null_new = (
    [],
    Counter(),
    [],
    0,
    0,
    Counter(),
)
rtols, atols = Counter(), Counter()
for p in pairs:
    r = p["B"]["row"]
    meta = json.loads(r["metadata"])
    for c in ("total_within_request", "numeric_quad_converged"):
        null_new[(c, type(r[c]).__name__, r[c])] += 1
    rtol = pow(10.0, p["B"]["rtol_log10"])
    atol = pow(10.0, p["B"]["atol_log10"])
    rtols[rtol] += 1
    atols[atol] += 1
    total, err, A_row = r["total"], r["total_abserr"], meta["A_row"]
    if r["numeric_quad"] + r["WKB_Levin"] != total or bits(
        r["numeric_quad"] + r["WKB_Levin"]
    ) != bits(total):
        sum_mismatch += 1
    rel = F(rtol) * abs(F(total))
    bound = max(rel, F(A_row))
    decided["rtol*|total|" if rel >= F(A_row) else "A_row"] += 1
    exact = F(err) <= bound
    stored = bool(r["total_within_request"])
    if exact != stored:
        dis_a.append((r["label"], float(err), float(bound), stored))
    # the code's own floating-point form, for comparison
    fl = err <= max(rtol * abs(r["numeric_quad"] + r["WKB_Levin"]), A_row)
    float_dis += fl != stored
    # distance of total_abserr from the exact bound, in ulps of the bound (signed: + inside)
    margins.append(float((bound - F(err)) / F(math.ulp(float(bound)))))
say(f"P4 rtol values (float) used: {dict(rtols)}; atol values: {dict(atols)}")
say(f"P4 new columns' stored (column, type, value) counts: {dict(null_new)}")
say(f"P4 (a) disagreements (exact rationals vs stored): {len(dis_a)} {dis_a[:10]}")
say(f"P4 (a) disagreements (float form vs stored): {float_dis}")
say(f"P4 (a) bound decided by: {dict(decided)}")
near = [m for m in margins if abs(m) <= 16]
say(
    f"P4 (a) rows within 16 ulps of the boundary: {len(near)}; min |margin| ulps {min(abs(m) for m in margins):.4g}"
)
say(f"P4 (a) stored total != numeric_quad + WKB_Levin (bitwise): {sum_mismatch}")

# ---- P4 (b)
dis_b, rows_with_sub, sub_count, missing_key, msgs = [], 0, 0, 0, Counter()
for p in pairs:
    r = p["B"]["row"]
    subs = json.loads(r["metadata"])["numeric_quad"]["subintervals"]
    if subs:
        rows_with_sub += 1
    sub_count += len(subs)
    for s in subs:
        if "quad_message" not in s:
            missing_key += 1
        msgs[repr(s.get("quad_message"))] += 1
    want = all(s.get("quad_message") is None for s in subs)
    if want != bool(r["numeric_quad_converged"]):
        dis_b.append(r["label"])
    # R34 sub-intervals carry no quad_message
    subsA = json.loads(p["A"]["row"]["metadata"])["numeric_quad"]["subintervals"]
    if any("quad_message" in s for s in subsA):
        dis_b.append(("R34 has quad_message", r["label"]))
say(f"P4 (b) disagreements: {len(dis_b)} {dis_b[:10]}")
say(
    f"P4 (b) rows with a numeric_quad sub-interval {rows_with_sub}, sub-intervals {sub_count}, "
    f"sub-intervals lacking the quad_message key {missing_key}, messages {dict(msgs)}"
)

# ---- P4 (c)
ulps_exact, ulps_exact_fl1pz, ulps_float, zero, far, zmeta = [], [], Counter(), 0, [], 0
for p in pairs:
    r = p["B"]["row"]
    meta = json.loads(r["metadata"])
    A_row = meta["A_row"]
    z = p["B"]["z_response"]
    if meta["partition"]["z_response"] != z:
        zmeta += 1
    atol = pow(10.0, p["B"]["atol_log10"])
    if A_row == 0.0:
        zero += 1
    u = F(math.ulp(A_row))
    exact = (1 + F(z)) * F(atol)
    ulps_exact.append(float(abs(F(A_row) - exact) / u))
    ulps_exact_fl1pz.append(float(abs(F(A_row) - F(1.0 + z) * F(atol)) / u))
    fp = (1.0 + z) * atol
    ulps_float[round(abs(A_row - fp) / math.ulp(A_row))] += 1
    if ulps_exact[-1] > 16:
        far.append((r["label"], ulps_exact[-1]))
say(
    f"P4 (c) z_response from the redshift row (via z_response_serial); differs from metadata.partition.z_response on {zmeta} rows"
)
say(f"P4 (c) ulps of A_row from the exact (1+z)*atol: {quant(ulps_exact)}")
say(f"P4 (c) ulps of A_row from the exact fl(1+z)*atol: {quant(ulps_exact_fl1pz)}")
say(
    f"P4 (c) integer ulps of A_row from the float product fl(fl(1+z)*atol): {dict(sorted(ulps_float.items()))}"
)
say(f"P4 (c) rows beyond 16 ulps: {len(far)} {far[:10]}; A_row == 0: {zero}")

# ---- False counts
twr_false = sum(1 for p in pairs if p["B"]["row"]["total_within_request"] == 0)
nqc_false = sum(1 for p in pairs if p["B"]["row"]["numeric_quad_converged"] == 0)
say(
    f"False counts in R35: total_within_request {twr_false} of {len(pairs)}, numeric_quad_converged {nqc_false}"
)

with open(OUT, "w") as f:
    f.write("\n".join(lines) + "\n")
