"""Orchestrator review, handover 24 Part B: every QSI row's |delta total| over the largest magnitude among A's
numeric_quad, analytic_rad and every Levin group value (the largest term before cancellation). Usage: A B bar"""
import gzip, json, sys
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def s(x): return x[1] if isinstance(x, list) and len(x) == 2 and x[0] == "s" else x
def load(p):
    cls, rec, row = {}, {}, {}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line); t = o["t"]
            if t == "class" and o["c"] == "QuadSourceIntegral": cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("QuadSourceIntegral", "redshift", "wavenumber", "wavenumber_exit_time"): rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "row" and o["c"] == "QuadSourceIntegral": row[o["d"]] = o["v"]
    cols = cls["QuadSourceIntegral"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"]); ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    return {(ke(rec["QuadSourceIntegral"][d]["k"]), ke(rec["QuadSourceIntegral"][d]["q"]), ke(rec["QuadSourceIntegral"][d]["r"]), z(rec["QuadSourceIntegral"][d]["z_response"])): dict(zip(cols, v)) for d, v in row.items()}
A, B, bar = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
res = []
for k in A:
    a, b = A[k], B[k]; ta, tb = fx(a["total"]), fx(b["total"])
    if ta == tb: continue
    m = json.loads(s(a["metadata"])); terms = [abs(fx(a["numeric_quad"]) or 0), abs(fx(a["analytic_rad"]) or 0)]
    for sub in m.get("WKB_Levin", {}).get("subintervals", []):
        terms.append(abs(sub.get("value") or 0))
        for g in sub.get("groups", []): terms.append(abs(g.get("value") or 0))
    big = max(terms)
    res.append((abs(tb - ta) / big, abs(tb - ta) / abs(ta), bool(a["total_phase_limited"] or b["total_phase_limited"]), k))
res.sort(reverse=True)
beyond = [r for r in res if r[1] > bar]
print(f"rows with a changed total: {len(res)}; beyond the bar {bar} relative to |total_A|: {len(beyond)}")
print(f"  of those, beyond the bar relative to the largest term: {sum(1 for r in beyond if r[0] > bar)} (phase-limited among them: {sum(1 for r in beyond if r[0] > bar and r[2])})")
print("largest five relative to the largest term (rel_term, rel_total, phase_limited, key):")
for r in res[:5]: print("  %.4g %.4g %s %s" % r)
