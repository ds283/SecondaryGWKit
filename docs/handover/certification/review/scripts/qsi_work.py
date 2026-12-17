"""Orchestrator review, handover 24 Part B: load-independent work of the QSI stage, before against after: sums of
WKB_Levin_evaluations, WKB_Levin_num_regions and numeric_quad RHS evaluations, and the sum of WKB_Levin_elapsed. Usage: A B"""
import gzip, json, sys
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def sums(p):
    cols = None; t = {"rows": 0}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line)
            if o["t"] == "class" and o["c"] == "QuadSourceIntegral": cols = o["columns"]
            elif o["t"] == "row" and o["c"] == "QuadSourceIntegral":
                r = dict(zip(cols, o["v"])); t["rows"] += 1
                for c in ("WKB_Levin_evaluations", "WKB_Levin_num_regions", "numeric_quad_RHS_evaluations", "WKB_Levin_elapsed", "compute_time"):
                    v = fx(r.get(c)); t[c] = t.get(c, 0) + (v or 0)
    return t
a, b = sums(sys.argv[1]), sums(sys.argv[2])
for c in a: print(f"{c:30s} A {a[c]:14.6g} B {b[c]:14.6g} B/A {b[c]/a[c] if a[c] else float('nan'):.3f}")
