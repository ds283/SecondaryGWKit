"""Orchestrator review of handover prompt 24 Part B (check 5 and the QSI flags): an independent reading of two
store_value_diff readings, pairing by physical keys. Usage: review_moves.py A.jsonl.gz B.jsonl.gz"""
import gzip, json, math, sys
from collections import Counter

def fx(x):
    return float.fromhex(x) if isinstance(x, str) else x

def load(path):
    cls, rec, row, val = {}, {}, {}, {}
    with gzip.open(path, "rt") as f:
        for line in f:
            o = json.loads(line); t = o["t"]
            if t == "class": cls[o["c"]] = o
            elif t == "rec": rec.setdefault(o["c"], {})[o["d"]] = dict((k, v) for k, v in o["k"])
            elif t == "row": row.setdefault(o["c"], {})[o["d"]] = o["v"]
            elif t == "val" and o["c"] in ("GkWKBIntegration", "TkWKBIntegration"): val.setdefault((o["c"], o["vt"]), []).append(o)
    return cls, rec, row, val

def side(path):
    cls, rec, row, val = load(path)
    z = lambda d: fx(rec["redshift"][d]["z"])
    kw = lambda d: fx(rec["wavenumber"][d]["k_inv_Mpc"])
    ke = lambda d: kw(rec["wavenumber_exit_time"][d]["k"])
    def rows(c):
        cols = cls[c]["columns"]; return {d: dict(zip(cols, v)) for d, v in row.get(c, {}).items()}
    def vals(c, vt, objkey):
        cols = cls[c]["values"][vt]["columns"]; out = {}
        for o in val.get((c, vt), []):
            zs = tuple(z(x[2]) for x in o["n"] if x[1] == "redshift")
            out[(objkey(o["p"]), zs)] = dict(zip(cols, o["v"]))
        return out
    S = {}
    q = rows("QuadSourceIntegral")
    S["qsi"] = {(ke(rec["QuadSourceIntegral"][d]["k"]), ke(rec["QuadSourceIntegral"][d]["q"]), ke(rec["QuadSourceIntegral"][d]["r"]), z(rec["QuadSourceIntegral"][d]["z_response"])): v for d, v in q.items()}
    S["G"] = vals("GkWKBIntegration", "GkWKBValue", lambda p: (ke(rec["GkWKBIntegration"][p]["k"]), z(rec["GkWKBIntegration"][p]["z_source"])))
    S["T"] = vals("TkWKBIntegration", "TkWKBValue", lambda p: (ke(rec["TkWKBIntegration"][p]["k"]),))
    return S

A, B = side(sys.argv[1]), side(sys.argv[2])
wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi

print("== QuadSourceIntegral flag transitions (A -> B)")
qa, qb = A["qsi"], B["qsi"]
print(f"rows A {len(qa)} B {len(qb)} paired {len(set(qa)&set(qb))}")
for col in ("numeric_quad_converged", "total_converged", "total_within_request", "total_phase_limited"):
    c = Counter((qa[k].get(col), qb[k].get(col)) for k in qa if k in qb)
    print(f"  {col}: {dict(c)}")
moves = []
for k in qa:
    a, b = fx(qa[k]["total"]), fx(qb[k]["total"])
    if a != b: moves.append((abs(b - a) / abs(a) if a else math.inf, abs(b - a), k, a, b, qa[k]["total_phase_limited"], qb[k]["total_phase_limited"], fx(qa[k]["total_abserr"]), fx(qb[k]["total_abserr"])))
moves.sort(reverse=True)
print(f"  total differs in {len(moves)} rows; three largest relative moves:")
for m in moves[:3]: print("   rel %.4g |d| %.3g key(k,q,r,zresp)=%s A %.4g B %.4g phase_limited A %s B %s abserr A %.3g B %.3g" % m)
flips = [k for k in qa if qa[k].get("total_converged") != qb[k].get("total_converged")]
if flips:
    print("  total_converged flips by k (first leaf):", dict(Counter(f"{k[0]:.5g}" for k in flips)))
    for k in flips[:5]:
        print("   ", k, "A", qa[k].get("total_converged"), qa[k].get("total_within_request"), "B", qb[k].get("total_converged"), qb[k].get("total_within_request"), "total A %.4g B %.4g" % (fx(qa[k]["total"]), fx(qb[k]["total"])))

for name, env in (("T", "M"), ("G", "amplitude")):
    va, vb = A[name], B[name]
    common = set(va) & set(vb)
    print(f"== {name} values: A {len(va)} B {len(vb)} paired {len(common)}")
    ph, am = [], []
    for k in common:
        a, b = va[k], vb[k]
        ta, tb = fx(a["theta_mod_2pi"]), fx(b["theta_mod_2pi"])
        ph.append((abs(wrap(tb - ta)), k, b.get("piece_index")))
        col = "T_WKB" if name == "T" else "G_WKB"
        e = abs(fx(b[env])) if b.get(env) is not None else None
        if e: am.append((abs(fx(b[col]) - fx(a[col])) / e, k, b.get("piece_index")))
    ph.sort(reverse=True); am.sort(reverse=True)
    print("  three largest wrapped phase moves:"); [print("   %.4g rad  key=%s piece=%s" % m) for m in ph[:3]]
    print("  three largest envelope-normalised moves:"); [print("   %.4g  key=%s piece=%s" % m) for m in am[:3]]
