"""Orchestrator review, handover 24 Part B: QSI total_converged flips against the change in the row's partition
(Levin sub-intervals) and phase groups, before against after. Usage: A B"""
import gzip, json, sys
from collections import Counter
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
def shape(r):
    m = json.loads(s(r["metadata"])).get("WKB_Levin", {}); subs = m.get("subintervals", [])
    return len(subs), sum(len(x.get("groups", [])) for x in subs), sum(1 for x in subs for g in x.get("groups", []) if g.get("converged") is False)
A, B = load(sys.argv[1]), load(sys.argv[2])
c = Counter(); fails = Counter()
for k in A:
    a, b = A[k], B[k]; ta, tb = a["total_converged"], b["total_converged"]
    sa, sb = shape(a), shape(b)
    c[(f"{ta}->{tb}", "more sub-intervals" if sb[0] > sa[0] else ("same" if sb[0] == sa[0] else "fewer"))] += 1
    if ta and not tb: fails[(sa[2], sb[2])] += 1
for key in sorted(c, key=str): print(key, c[key])
print("True->False rows: (unconverged groups before, after):", dict(fails))
