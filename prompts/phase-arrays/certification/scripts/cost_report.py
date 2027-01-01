"""phase-arrays prompt 02 (P2, P3, Q2-Q4): per cosmology, the QuadSourceIntegral rows of the old reading
beside the new one: sums of WKB_Levin_evaluations and WKB_Levin_num_regions (P2); summed compute_time,
WKB_Levin_elapsed, analytic_compute_time and numeric_quad_compute_time; how a row's time divides; and
every row whose compute_time is larger than before. Reads only the two readings. Run from the checkout.

Usage: PYTHONPATH=. cost_report.py NAME OLD_READING NEW_READING"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "prompts/perturbation-sound-speed/certification/scripts"))  # fmt: skip
from rdlib import Reading

C = "QuadSourceIntegral"
TIMES = ("compute_time", "WKB_Levin_elapsed", "analytic_compute_time", "numeric_quad_compute_time")  # fmt: skip
COUNTS = ("WKB_Levin_evaluations", "WKB_Levin_num_regions")

name, old, new = sys.argv[1:]
R = {"before": Reading(old, {C}), "after": Reading(new, {C})}
rows = {s: r.rows(C) for s, r in R.items()}
print(f"# {name}")
for s, r in R.items():
    print(f"# {s}: {r.path}  sha256 {r.sha256}  rows {len(rows[s])}")
assert set(rows["before"]) == set(rows["after"]), "rows do not pair"
keys = sorted(rows["before"])

print("\n## P2: sums of counts (before, after)")
for c in COUNTS:
    a, b = (sum(rows[s][k][c] or 0 for k in keys) for s in ("before", "after"))
    differ = sum(rows["before"][k][c] != rows["after"][k][c] for k in keys)
    print(f"  {c}: {a} {b}  rows that differ: {differ}")

print("\n## summed times in seconds (None counted as 0)")
print("column | before | after | before/after | rows None before/after")
tot = {}
for c in TIMES:
    a, b = (sum(rows[s][k][c] or 0.0 for k in keys) for s in ("before", "after"))
    tot[c] = (a, b)
    nn = [sum(rows[s][k][c] is None for k in keys) for s in ("before", "after")]
    print(
        f"{c} | {a:.1f} | {b:.1f} | {a / b if b else float('nan'):.3f} | {nn[0]}/{nn[1]}"
    )

print("\n## how compute_time divides (share of the summed compute_time)")
print("part | before s | share | after s | share")
parts = [(c, tot[c]) for c in TIMES[1:]]
rest = tuple(tot["compute_time"][i] - sum(v[i] for _, v in parts) for i in (0, 1))
for label, (a, b) in parts + [("the rest (compute_time less the three)", rest)]:
    A, B = tot["compute_time"]
    print(f"{label} | {a:.1f} | {a / A:.1%} | {b:.1f} | {b / B:.1%}")

ratios = sorted(rows["before"][k]["compute_time"] / rows["after"][k]["compute_time"] for k in keys)  # fmt: skip
n = len(ratios)
print(f"\n## row by row, compute_time before/after: min {ratios[0]:.3f}, median {ratios[n // 2]:.3f}, max {ratios[-1]:.3f}")  # fmt: skip
for label, s in (("before", "before"), ("after", "after")):
    t = sorted(rows[s][k]["compute_time"] for k in keys)
    print(f"  {label}: compute_time of a row min {t[0]:.3f}, median {t[n // 2]:.3f}, max {t[-1]:.3f} s")  # fmt: skip

slow = sorted(
    (rows["after"][k]["compute_time"] - rows["before"][k]["compute_time"], k)
    for k in keys
    if rows["after"][k]["compute_time"] > rows["before"][k]["compute_time"]
)[::-1]
print(f"\n## rows slower than before: {len(slow)} of {n}; summed excess {sum(d for d, _ in slow):.2f} s")  # fmt: skip
print(
    "k | q | r [1/Mpc] | z_response | before s | after s | excess s | after/before | evaluations"
)
A = R["after"]
for d, k in slow:
    z = A.z(A.leaves(C, k)["z_response"])
    ks = " | ".join(f"{A.kinv(C, k, f):.4g}" for f in "kqr")
    a, b = rows["before"][k]["compute_time"], rows["after"][k]["compute_time"]
    print(f"{ks} | {z:.6g} | {a:.3f} | {b:.3f} | {d:.3f} | {b / a:.3f} | {rows['after'][k]['WKB_Levin_evaluations']}")  # fmt: skip
