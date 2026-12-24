"""Condition 3 of the ruling on deviation 16: the smallest x at which Part C's as-built and numerical rows read the exact Bessel phase, for G and for T. No total is printed or kept.
    g29_reads.py bound   every distinct geometry of the plan: x at the top of each factor's oscillatory range, from the partition the integral uses; and x at z_resp, which ExactGk reads when built
    g29_reads.py run     cells run in full under the watch: what was read
"""
import sys, warnings
from collections import defaultdict
import g29_fix_rows as W
import g29_fix_turns as T
X = W.X; TQ = X.TQ
warnings.simplefilter("ignore")
fmt = lambda d: ", ".join(f"nu {k}: {v['smallest_x']:.4g} ({v['reads']})" for k, v in sorted(d.items()))
plan = [c for c in W.plan() if c[7] != "phase"]
if sys.argv[1] == "bound":
    geo = defaultdict(int)
    for part, b, nt, n, s, x, o, row in plan:
        geo[(b, nt, s, x, row)] += 1
    print(len(plan), "cells,", len(geo), "geometries")
    least = {}
    for (b, nt, s, x, row), cells in sorted(geo.items()):
        for n in (-0.5, 3.5) if row == "mixed" else (0.0,):
            for o in ("Ep", "R"):
                with X.g_setting(n, row), X.F.setting(0, []):
                    case, _, _ = X.D.build_case(b, nt, s, x, o)
                    P = case.partition()["subintervals"]
                tau, cs = case.model.tau, case.w**0.5
                top = {}
                for i, (f, k) in enumerate((("G", case.shape.k), ("Tq", case.shape.q * cs), ("Tr", case.shape.r * cs))):
                    zs = [q["z_max"] for q in P if q["regime"][i]]
                    top[f] = k * tau(max(zs)) if zs else None
                top["G at z_resp"] = case.shape.k * tau(case.z_resp)
                for f, v in top.items():
                    if v is not None and v < least.get((b, row, f), (9e9,))[0]:
                        least[(b, row, f)] = (v, f"N_T={nt:g} {s} {x:g} {o}")
        print(b, nt, s, x, row, cells, {f: None if v is None else float(f"{v:.4g}") for f, v in top.items()}, flush=True)
    for k, v in sorted(least.items()):
        print("LEAST", k, f"{v[0]:.5g}", v[1])
else:
    for b in (0.2, 0.0):
        for nt in (1.0, 1.5, 2.25):
            for s in X.D.LADDER:
                for o in ("Ep", "R", "Ep+Tphase") if b else ("Ep",):
                    r = X.run(b, nt, 1.5, s, 980.0, o)
                    print(b, nt, s, 980, o, "mixed", r["status"], fmt(r["exact_bessel_reads"]), flush=True)
        for s in X.SMALL_SHAPES:
            for x in X.SMALL_X:
                for o in ("Ep", "R") if b else ("Ep",):
                    r = X.run(b, 1.5, 0.0, s, x, o, "numeric")
                    print(b, 1.5, s, x, o, "numeric", r["status"], fmt(r["exact_bessel_reads"]), flush=True)
