"""Orchestrator review, handover 24 Part B: does GkSourceValue.theta_div_2pi after equal raw_theta_div_2pi before
(the rectifier's removal restoring the producer's count)? Pieces 0 only on QCD. Usage: A B"""
import gzip, json, sys
from collections import Counter
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def load(p):
    cls, rec, val = {}, {}, []
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line); t = o["t"]
            if t == "class" and o["c"] == "GkSource": cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("GkSource", "redshift", "wavenumber", "wavenumber_exit_time"): rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "val" and o["c"] == "GkSource" and o["vt"] == "GkSourceValue": val.append(o)
    cols = cls["GkSource"]["values"]["GkSourceValue"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"]); ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    return {(ke(rec["GkSource"][o["p"]]["k"]), z(rec["GkSource"][o["p"]]["z_response"]), tuple(z(x[2]) for x in o["n"] if x[1] == "redshift")): dict(zip(cols, [fx(v) for v in o["v"]])) for o in val}
A, B = load(sys.argv[1]), load(sys.argv[2])
c = Counter()
for k, a in A.items():
    b = B[k]
    if b.get("piece_index") not in (0, None): c["piece>=1 (skipped)"] += 1; continue
    if a.get("theta_div_2pi") is None or b.get("theta_div_2pi") is None: c["unset"] += 1; continue
    moved = a["theta_div_2pi"] != b["theta_div_2pi"]
    eq_raw = a.get("raw_theta_div_2pi") == b["theta_div_2pi"]
    c[("moved" if moved else "unmoved", "after==raw_before" if eq_raw else "after!=raw_before")] += 1
print(dict(c))
