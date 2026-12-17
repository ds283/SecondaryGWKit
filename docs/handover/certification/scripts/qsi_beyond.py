"""handover prompt 24 Part B, Q3/P3: QuadSourceIntegral rows whose total moves by more than P3's bar (L 1.5e-4, Q 1.6e-2, relative), and whether each
such move is within the rows' own total_abserr (the integrator's error estimate, the larger of the two rows'). Usage: qsi_beyond.py A B NAME BAR"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rdlib import Reading
A, B, NAME, BAR = Reading(sys.argv[1]), Reading(sys.argv[2]), sys.argv[3], float(sys.argv[4])
def rows(R):
    o = {}
    for d, v in R.rows("QuadSourceIntegral").items():
        l = R.leaves("QuadSourceIntegral", d); o[(R.kinv(l["k"]), R.kinv(l["q"]), R.kinv(l["r"]), R.z(l["z_response"]))] = v
    return o
a, b = rows(A), rows(B)
n = beyond = within_err = phase_lim = 0; by_k = {}
for k in a:
    x, y = a[k], b[k]
    if x["total"] == y["total"] or not x["total"]: continue
    n += 1; d = abs(y["total"] - x["total"])
    if d / abs(x["total"]) > BAR:
        beyond += 1; w = d <= max(abs(x["total_abserr"] or 0), abs(y["total_abserr"] or 0)); within_err += w
        pl = bool(x["total_phase_limited"] or y["total_phase_limited"]); phase_lim += pl
        e = by_k.setdefault(k[0], [0, 0, 0]); e[0] += 1; e[1] += w; e[2] += pl
print(f"# pair {NAME}: rows with a changed total {n} of {len(a)}; with |d|/|total_A| > {BAR:g}: {beyond}; of those within the larger of the two rows' own total_abserr: {within_err}; phase-limited in either: {phase_lim}")
for k, (c, w, p) in sorted(by_k.items()): print(f"   k={k:.5g}: {c} beyond the bar, {w} within own abserr, {p} phase-limited")
