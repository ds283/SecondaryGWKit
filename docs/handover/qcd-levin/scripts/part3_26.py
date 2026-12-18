"""handover prompt 26: what the replay adds to Part 1 (no reference). Reads out/replay/*.jsonl (replay26.py: every
group call of the 67 replayed Q-a rows, with its phase at both ends, cycles, knots, evaluations, regions) and the Q-a
reading. Writes nothing but its stdout (logs/part3_26.out).
  1. Q1's cycles: the 76 failing groups' cycles (rules.md section 3) and largest raw phase |theta|, against the
     converged groups of the same sub-intervals (the lowest one, below 4.25e7) and of every other sub-interval.
  2. knots: did every failing group receive knots (knots_supplied, n_knots)? (bears on [08-...]).
  3. Q7 per cycle: for every declared point, the sub-interval just above and just below it in the same row, the same
     group label in both: evaluations and regions per cycle above over below, by point and k.
  4. Q5: the failing groups' sub-intervals against the ripple's place (above QCD's discontinuity D) and against the
     three edge hypotheses (short width, small share, flat phase).
Usage: PYTHONPATH=<main>:<scripts> python -B part3_26.py"""

import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rd26  # noqa: E402

Qa, h_a = rd26.load("Q-a")
qa_by_hex = {rd26.hexkey(k): (k, v) for k, v in Qa.items()}
rows = {}
for p in sorted((ROOT / "out" / "replay").glob("*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        rows[tuple(r["key"])] = r
print(f"# tree fa91dc6a829be502b1676b916184cd8d75112450; Q-a reading sha256 {h_a}; replayed rows {len(rows)}")


def q(xs):
    xs = sorted(xs)
    if not xs:
        return "n 0"
    n = len(xs)
    return (f"n {n}, min {xs[0]:.3g}, q1 {xs[n // 4]:.3g}, median {st.median(xs):.3g}, q3 {xs[(3 * n) // 4]:.3g}, "
            f"max {xs[-1]:.3g}")


def fx(h):
    return float.fromhex(h)


recs = []  # one per group call, with its row's sub-interval
for key, r in rows.items():
    kd, row = qa_by_hex[key]
    meta = row["meta"]
    pts = rd26.points_of(meta)
    subs = rd26.levin_subs(meta)
    for c in r["calls"]:
        if c["kind"] != "group":
            continue
        ua, ub = fx(c["x_span"][0]), fx(c["x_span"][1])
        si = min(range(len(subs)), key=lambda i: abs(math.log1p(subs[i]["z_min"]) - ua)
                 + abs(math.log1p(subs[i]["z_max"]) - ub))
        sub = subs[si]
        pl = rd26.places(sub, pts)
        th = max(abs(fx(c["theta_a"])), abs(fx(c["theta_b"])))
        recs.append(dict(key=key, k=kd[0], zr=kd[3], si=si, z_max=sub["z_max"], z_min=sub["z_min"],
                         width=rd26.width(sub["z_max"], sub["z_min"]), places=pl, label=c["group"],
                         cycles=c["cycles"], theta=th, conv=c["converged"], n_knots=c["n_knots"],
                         knots=c["knots_supplied"], ev=c["evaluations"], reg=c["regions"],
                         share=fx(c["atol"]), value=fx(c["value"]), abserr=fx(c["abserr"]),
                         phase_limited=c["phase_limited"], max_depth=c["max_depth"], ua=ua, ub=ub, pts=pts))

fail = [x for x in recs if not x["conv"]]
print(f"\ngroup calls replayed: {len(recs)}; failing (converged False): {len(fail)}")
lowest = [x for x in recs if any(rd26.point_name(p[0]) == "P4.253e+07" and p[1] == "below" for p in x["places"])]
print("\n## 1. Q1: cycles and raw phase")
print("failing groups, cycles:      ", q([x["cycles"] for x in fail]))
print("failing groups, max |theta|: ", q([x["theta"] for x in fail]))
for kk in sorted({x["k"] for x in fail}):
    f = [x for x in fail if x["k"] == kk]
    print(f"  k={kk:.4g}: {len(f)} failing; cycles {q([x['cycles'] for x in f])}")
cl = [x for x in lowest if x["conv"]]
print("converged groups in sub-intervals just below P4.253e+07 (the failing groups' place):")
print("  cycles:      ", q([x["cycles"] for x in cl]))
print("  max |theta|: ", q([x["theta"] for x in cl]))
other = [x for x in recs if x not in lowest]
print("every other group call of these rows, cycles:", q([x["cycles"] for x in other]))
print("failing fraction below P4.253e+07 by max |theta| bin:")
for lo, hi in ((0, 1e8), (1e8, 1e9), (1e9, 1e10), (1e10, 1e11), (1e11, 1e13)):
    b = [x for x in lowest if lo <= x["theta"] < hi]
    print(f"  [{lo:.0e}, {hi:.0e}): {sum(not x['conv'] for x in b)} / {len(b)}")
print("failing fraction below P4.253e+07 by cycles bin:")
for lo, hi in ((0, 1e6), (1e6, 1e8), (1e8, 1e9), (1e9, 1e10), (1e10, 1e12)):
    b = [x for x in lowest if lo <= x["cycles"] < hi]
    print(f"  [{lo:.0e}, {hi:.0e}): {sum(not x['conv'] for x in b)} / {len(b)}")
print("failing groups: phase_limited", sum(x["phase_limited"] for x in fail), "of", len(fail),
      "; max_depth", q([x["max_depth"] for x in fail]))

print("\n## 2. knots")
print(f"failing groups with knots supplied: {sum(1 for x in fail if x['knots'])} of {len(fail)}; "
      f"with n_knots > 0: {sum(1 for x in fail if x['n_knots'] > 0)}; n_knots {q([x['n_knots'] for x in fail])}")
print(f"every replayed group call with knots supplied: {sum(1 for x in recs if x['knots'])} of {len(recs)}")

print("\n## 3. Q7 per cycle: same row, same group label, the sub-interval just above a point over the one just below")
by = {}
for key in rows:
    rr = [x for x in recs if x["key"] == key]
    pts = rr[0]["pts"] if rr else {}
    for zp in pts:
        up = math.log1p(zp)
        name = rd26.point_name(zp)
        above = {x["label"]: x for x in rr if abs(x["ua"] - up) <= 1e-12 * up}
        below = {x["label"]: x for x in rr if abs(x["ub"] - up) <= 1e-12 * up}
        for lab in set(above) & set(below):
            a, b = above[lab], below[lab]
            if a["cycles"] > 0 and b["cycles"] > 0:
                by.setdefault((name, a["k"]), []).append(
                    dict(ev=(a["ev"] / a["cycles"]) / (b["ev"] / b["cycles"]),
                         reg=(a["reg"] / a["cycles"]) / (b["reg"] / b["cycles"]),
                         ev_log=(a["ev"] / a["width"]) / (b["ev"] / b["width"]),
                         cyc_a=a["cycles"], cyc_b=b["cycles"], ev_a=a["ev"], ev_b=b["ev"]))
allv = [d for v in by.values() for d in v]
print("all pairs, evaluations per cycle above/below:", q([d["ev"] for d in allv]))
print("all pairs, regions per cycle above/below:    ", q([d["reg"] for d in allv]))
print("all pairs, evaluations per unit log(1+z) above/below (the replayed rows only, for comparison with Part 1):",
      q([d["ev_log"] for d in allv]))
for (name, kk), v in sorted(by.items(), key=lambda t: (t[0][0], t[0][1])):
    print(f"  {name:11s} k={kk:.4g}: ev/cycle {q([d['ev'] for d in v])}")
    print(f"  {'':11s} {'':11s} reg/cycle {q([d['reg'] for d in v])}")
    print(f"  {'':11s} {'':11s} cycles above {q([d['cyc_a'] for d in v])}; below {q([d['cyc_b'] for d in v])}")
    print(f"  {'':11s} {'':11s} evaluations above {q([d['ev_a'] for d in v])}; below {q([d['ev_b'] for d in v])}")

print("\n## 4. Q5: the failing groups' place against the ripple and the edge hypotheses")
d_z = [zp for x in fail for zp, f in x["pts"].items() if rd26.point_name(zp) == "D"]
print(f"QCD's discontinuity D at z = {sorted(set(d_z))}; the ripple of R1 lies above it")
print(f"failing groups' sub-intervals: z_max {sorted({round(x['z_max'], 1) for x in fail})}; "
      f"z_min {q([x['z_min'] for x in fail])}")
print(f"  any failing sub-interval reaching above D: {any(x['z_max'] > min(d_z) for x in fail) if d_z else 'no D'}")
print(f"  width in log(1+z): {q([x['width'] for x in fail])}")
print(f"  cycles: {q([x['cycles'] for x in fail])}")
for x in fail:
    rr = [y for y in recs if y["key"] == x["key"]]
    x["share_rank"] = sorted({y["share"] for y in rr}).index(x["share"]) + 1
    x["share_n"] = len({y["share"] for y in rr})
print(f"  share's rank among the row's distinct shares (1 = smallest): "
      f"{sorted((x['share_rank'], x['share_n']) for x in fail)[:5]} ... smallest-share failing groups "
      f"{sum(1 for x in fail if x['share_rank'] == 1)} of {len(fail)}")
print(f"  abserr over share: {q([x['abserr'] / x['share'] for x in fail])}")
