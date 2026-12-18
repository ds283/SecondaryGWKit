"""Probe: capture the four calls at 980 and 1e8 and report spans, edges and the knot comparison."""
import sys, time
sys.path.insert(0, "/Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/scripts")
import build_r25 as B
from math import exp
for x in ("980", "1e8"):
    t0 = time.time()
    for lab in B.LABELS:
        c = B.call(x, lab)
        e, rec = B.edges_of(c)
        a, b = c["x_span"]
        print(x, lab, f"z ({exp(min(a,b))-1:.6g}, {exp(max(a,b))-1:.6g})", len(e), rec, "keys", sorted(c["kw"].keys()), flush=True)
    print(x, f"capture {time.time()-t0:.1f} s", flush=True)
