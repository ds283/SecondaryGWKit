"""handover prompt 24 Part B, Q3: the largest relative and absolute moves of QuadSourceIntegral.total, with their components. Usage: qsi_worst.py A B NAME"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rdlib import Reading
A, B = Reading(sys.argv[1]), Reading(sys.argv[2])
def rows(R):
    out = {}
    for d, v in R.rows("QuadSourceIntegral").items():
        l = R.leaves("QuadSourceIntegral", d)
        out[(R.kinv(l["k"]), R.kinv(l["q"]), R.kinv(l["r"]), R.z(l["z_response"]))] = v
    return out
a, b = rows(A), rows(B)
print(f"# QuadSourceIntegral worst moves, pair {sys.argv[3]}; A {A.sha256[:16]} B {B.sha256[:16]}")
L = []
for k in set(a) & set(b):
    x, y = a[k], b[k]
    if x["total"] == y["total"]: continue
    d = y["total"] - x["total"]
    comp = max(abs(x["numeric_quad"] or 0), abs(x["WKB_Levin"] or 0), abs(x["analytic_rad"] or 0))
    L.append((abs(d) / abs(x["total"]) if x["total"] else float("inf"), abs(d), abs(d) / comp if comp else float("inf"), k, x, y))
for title, idx in (("relative to |total_A|", 0), ("absolute", 1), ("relative to the largest of |numeric_quad|, |WKB_Levin|, |analytic_rad| of A", 2)):
    L.sort(key=lambda t: -t[idx]); print(f"\n## largest {title}")
    for r, ab, rc, k, x, y in L[:6]:
        print(f"  k,q,r,zresp={tuple(float('%.5g' % v) for v in k)}  total A {x['total']:.4g} B {y['total']:.4g} |d|={ab:.3g} rel_total={r:.3g} rel_comp={rc:.3g}  A: nq={x['numeric_quad']:.3g} WKB={x['WKB_Levin']:.3g} abserr {x['total_abserr']:.3g} B abserr {y['total_abserr']:.3g}  req_ok A {x['total_within_request']} B {y['total_within_request']} phase_limited A {x['total_phase_limited']} B {y['total_phase_limited']}")
import statistics
rc = sorted(t[2] for t in L)
print(f"\nrows that differ: {len(L)}; rel_comp quantiles (median, 90%, 99%, max): {statistics.median(rc):.3g} {rc[int(.9*len(rc))]:.3g} {rc[int(.99*len(rc))]:.3g} {rc[-1]:.3g}")
for thr in (1e-4, 1e-6, 1e-8):
    print(f"   rows with rel_comp > {thr:g}: {sum(1 for v in rc if v > thr)}")
