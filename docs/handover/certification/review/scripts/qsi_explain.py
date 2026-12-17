"""Orchestrator review, handover 24 Part B: for LambdaCDM QSI rows beyond P3's bar and phase-limited in neither store,
print the Levin metadata's sub-interval and group values and abserrs, before against after. Usage: A B bar"""
import gzip, json, sys
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def load(p):
    cls, rec, row = {}, {}, {}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line); t = o["t"]
            if t == "class" and o["c"] in ("QuadSourceIntegral",): cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("QuadSourceIntegral", "redshift", "wavenumber", "wavenumber_exit_time"): rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "row" and o["c"] == "QuadSourceIntegral": row[o["d"]] = o["v"]
    cols = cls["QuadSourceIntegral"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"]); ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    out = {}
    for d, v in row.items():
        l = rec["QuadSourceIntegral"][d]; r = dict(zip(cols, v))
        out[(ke(l["k"]), ke(l["q"]), ke(l["r"]), z(l["z_response"]))] = r
    return out
def s(x):
    if isinstance(x, list) and len(x) == 2 and x[0] == "s": return x[1]
    return x
A, B, bar = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
n = 0
for k in sorted(A):
    a, b = A[k], B[k]; ta, tb = fx(a["total"]), fx(b["total"])
    if ta == tb or abs(tb - ta) <= bar * abs(ta): continue
    if a["total_phase_limited"] or b["total_phase_limited"]: continue
    n += 1
    print(f"\n### k,q,r,zresp={k} total A {ta:.6g} B {tb:.6g} rel {abs(tb-ta)/abs(ta):.3g}; nq A {fx(a['numeric_quad']):.4g} B {fx(b['numeric_quad']):.4g}; WKB A {fx(a['WKB_Levin']):.6g} B {fx(b['WKB_Levin']):.6g}; abserr A {fx(a['total_abserr']):.3g} B {fx(b['total_abserr']):.3g}; regions A {a['WKB_Levin_num_regions']} B {b['WKB_Levin_num_regions']} depth A {a['WKB_Levin_max_depth']} B {b['WKB_Levin_max_depth']}")
    ma, mb = json.loads(s(a["metadata"])), json.loads(s(b["metadata"]))
    la, lb = ma.get("WKB_Levin", {}), mb.get("WKB_Levin", {})
    for i, (sa, sb) in enumerate(zip(la.get("subintervals", []), lb.get("subintervals", []))):
        print(f"  sub[{i}] value A {sa.get('value'):.6g} B {sb.get('value'):.6g} abserr A {sa.get('abserr'):.3g} B {sb.get('abserr'):.3g}")
        for j, (ga, gb) in enumerate(zip(sa.get("groups", []), sb.get("groups", []))):
            print(f"     grp[{j}] value A {ga.get('value'):.6g} B {gb.get('value'):.6g} abserr A {ga.get('abserr'):.3g} B {gb.get('abserr'):.3g} regions A {ga.get('regions')} B {gb.get('regions')} evals A {ga.get('evaluations')} B {gb.get('evaluations')} keys {sorted(set(ga)-{'value','abserr','regions','evaluations','elapsed','simple_regions'})}")
print(f"\n{n} rows beyond the bar and phase-limited in neither store")
