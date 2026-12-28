"""perturbation-sound-speed prompt 02 §2.5 (Q4): how far the source integral's `total` moves
between two readings, matched by (k, q, r, z_response). D = after - before.
  relative      |D| / |total_before|
  against peak  |D| / max over z_response of |total_before| for the same (k, q, r)
Three groups are kept apart: converged (total_converged) and not total_phase_limited in both;
phase-limited in either; the rest.

Usage: q4_source_integral.py BEFORE.jsonl.gz AFTER.jsonl.gz NAME"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import Reading, kl

pa, pb, name = sys.argv[1:]
KEEP = {"QuadSourceIntegral"}
A, B = Reading(pa, KEEP), Reading(pb, KEEP)
print(f"# Q4, the source integral, pair {name}")
for tag, R, p in (("before", A, pa), ("after", B, pb)):
    print(f"# {tag}: store {R.header['store']}\n#   reading {p} sha256 {R.sha256}")


def rows(R):
    out = {}
    for d, v in R.rows("QuadSourceIntegral").items():
        l = R.leaves("QuadSourceIntegral", d)
        key = tuple(kl(R.kinv("QuadSourceIntegral", d, f)) for f in ("k", "q", "r")) + (R.z(l["z_response"]),)
        assert key not in out, key
        out[key] = v
    return out


ra, rb = rows(A), rows(B)
both = sorted(set(ra) & set(rb), key=lambda t: (float(t[0]), float(t[1]), float(t[2]), t[3]))
print(f"\nrows before {len(ra)}, after {len(rb)}, paired {len(both)}, unpaired {len(set(ra) ^ set(rb))}")

peak = {}
for key in ra:
    t = abs(ra[key]["total"])
    peak[key[:3]] = max(peak.get(key[:3], 0.0), t)


def group(key):
    a, b = ra[key], rb[key]
    if a["total_phase_limited"] or b["total_phase_limited"]:
        return "phase-limited in either"
    if a["total_converged"] and b["total_converged"]:
        return "converged, not phase-limited, in both"
    return "rest"


M = {}
for key in both:
    a, b = ra[key]["total"], rb[key]["total"]
    d = abs(b - a)
    M[key] = (
        d / abs(a) if a != 0 else (0.0 if d == 0 else math.inf),
        d / peak[key[:3]] if peak[key[:3]] != 0 else (0.0 if d == 0 else math.inf),
        d,
    )

GROUPS = ("converged, not phase-limited, in both", "phase-limited in either", "rest")
members = {g: [k for k in both if group(k) == g] for g in GROUPS}
print("\ngroup row counts:")
for g in GROUPS:
    print(f"  {g}: {len(members[g])}")
print(f"  total: {sum(map(len, members.values()))}")


def stats(keys):
    out = []
    for i in (0, 1):
        x = np.array([M[k][i] for k in keys])
        out.append(f"{np.median(x):.3e} {np.percentile(x, 90, method='linear'):.3e} {x.max():.3e}")
    return f"{len(keys):6d}   relative: {out[0]}   against peak: {out[1]}"


first = members[GROUPS[0]]
print(f"\n## group 1 ({GROUPS[0]}): median, 90th percentile, largest of each measure")
if first:
    zero = sum(1 for k in first if ra[k]["total"] == 0)
    print(f"rows with total_before == 0 (relative measure infinite if they moved): {zero}")
    print(f"{'all':34s} {stats(first)}")
    print("\n### by (k, q, r)")
    for t in sorted({k[:3] for k in first}, key=lambda t: tuple(map(float, t))):
        print(f"k={t[0]:>9s} q={t[1]:>9s} r={t[2]:>9s}  {stats([k for k in first if k[:3] == t])}")
    print("\n### by decade of z_response")
    dec = lambda z: int(math.floor(math.log10(z)))
    for d in sorted({dec(k[3]) for k in first}, reverse=True):
        print(f"z_response in [1e{d}, 1e{d + 1}){'':12s}  {stats([k for k in first if dec(k[3]) == d])}")

    print("\n### the ten rows with the largest move against the peak")
    print("k | q | r | z_response | total before | total_abserr before | total after | total_abserr after | relative | against peak")
    for k in sorted(first, key=lambda k: -M[k][1])[:10]:
        a, b = ra[k], rb[k]
        print(
            f"{k[0]} | {k[1]} | {k[2]} | {k[3]:.6g} | {a['total']:.6e} | {a['total_abserr']:.3e} | "
            f"{b['total']:.6e} | {b['total_abserr']:.3e} | {M[k][0]:.3e} | {M[k][1]:.3e}"
        )
    more = [k for k in first if M[k][2] > abs(ra[k]["total_abserr"]) + abs(rb[k]["total_abserr"])]
    print(f"\nrows moved by more than the sum of the two total_abserr: {len(more)} of {len(first)}")

print("\n## the other two groups, the same two measures, for completeness")
for g in GROUPS[1:]:
    if members[g]:
        ks = members[g]
        more = sum(1 for k in ks if M[k][2] > abs(ra[k]["total_abserr"]) + abs(rb[k]["total_abserr"]))
        print(f"{g:40s} {stats(ks)}   beyond summed abserr: {more}")
    else:
        print(f"{g:40s} no rows")

print("\n## changes of the three flags, over all paired rows")
for col in ("total_converged", "total_within_request", "total_phase_limited"):
    up = sum(1 for k in both if not ra[k][col] and rb[k][col])
    down = sum(1 for k in both if ra[k][col] and not rb[k][col])
    na = sum(1 for k in both if ra[k][col])
    nb = sum(1 for k in both if rb[k][col])
    print(f"  {col:22s} False->True {up:4d}   True->False {down:4d}   (True before {na}, after {nb}, of {len(both)})")
