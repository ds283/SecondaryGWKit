"""Orchestrator's own re-score of the sine agent's leaf records (08 Part C, §C.1), independent of its tables_sine.py.
Reads only the leaf records' census hex values and final reference; exact Fractions. Read only but for stdout.
usage: python -I -B rescore_sine_own.py"""
import hashlib, json, glob
from fractions import Fraction as F
from collections import Counter, defaultdict
L = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/sine/out/leaves"
x = lambda h: F(float.fromhex(h))
print("script", hashlib.sha256(open(__file__, "rb").read()).hexdigest())
files = sorted(glob.glob(L + "/b*/*.json")); recs = [json.load(open(f)) for f in files]
print("leaf records", len(recs), "distinct ids", len({r["id"] for r in recs}))
T0 = defaultdict(Counter); T2 = defaultdict(lambda: defaultdict(Counter)); mx = defaultdict(lambda: (F(0), None))
KQ = defaultdict(Counter); probs = []
for r in recs:
    c = r["census"]; s = r["stratum"]
    if not r.get("settled"):
        T0[s]["not settled"] += 1; continue
    R, eps = x(r["final_ref"]["ref"]), x(r["final_ref"]["eps"])
    K, Q, v, m = x(c["knot_K_08"]), x(c["knot_Q_08"]), x(c["value"]), c["knot_m_08"]
    if v != (K if m >= 5 else Q): probs.append((r["id"], "value is not K/Q by m"))
    D, t, be, dr = x(c["knot_D_08"]), x(c["knot_term_08"]), x(c["budget_err"]), x(c["declared_resolution"])
    if t != abs(K - Q): probs.append((r["id"], "term != |K-Q|"))
    if dr != D + t: probs.append((r["id"], "declared_resolution != D+term"))
    if be < dr: probs.append((r["id"], "budget_err < D+term"))
    te = abs(v - R)
    for name, d in (("e08", be), ("e08+t", be + t), ("D+t", D + t)):
        vd = "bounded" if d >= te + eps else ("understates" if d < te - eps else "undecided")
        T2[name][s][vd] += 1; T2[name]["all"][vd] += 1
        if vd != "undecided" and te / d > mx[name][0]: mx[name] = (te / d, r["id"])
        if name == "e08":
            T0[s]["scored" if vd != "undecided" else "undecided"] += 1
            if vd != (r["verdicts"]["decl"]): probs.append((r["id"], "decl verdict differs from agent's"))
    tk, tq = abs(K - R), abs(Q - R)
    kq = "K closer" if tk < tq - 2 * eps else ("Q closer" if tk > tq + 2 * eps else "undecided")
    KQ[s][kq] += 1; KQ["all"][kq] += 1
    if kq != r["verdicts"]["K_vs_Q"]: probs.append((r["id"], "K_vs_Q differs", kq, r["verdicts"]["K_vs_Q"]))
print("problems", len(probs), dict(Counter(p[1] for p in probs)), "(D+term exact Fraction vs the float sum; see classify_probs.out)")
for s in sorted(T0): print("T0", s, dict(T0[s]))
for n in T2:
    print("T2", n, {s: dict(T2[n][s]) for s in sorted(T2[n])}, "largest", float(mx[n][0]), mx[n][1])
for s in sorted(KQ): print("KQ", s, dict(KQ[s]))
und = [r for r in recs if r.get("settled")]
# where D+|K-Q| understates: how much of e08 is beyond D+|K-Q|
for r in und:
    c = r["census"]; R, eps = x(r["final_ref"]["ref"]), x(r["final_ref"]["eps"]); v = x(c["value"])
    D, t, be = x(c["knot_D_08"]), x(c["knot_term_08"]), x(c["budget_err"])
    if D + t < abs(v - R) - eps:
        print("D+t understates", r["id"], r["uid"], "#%s" % r["index"], "m", c["knot_m_08"], "te/(D+t) %.3g" % float(abs(v - R) / (D + t)),
              "te/e08 %.3g" % float(abs(v - R) / be), "e08/(D+t) %.3g" % float(be / (D + t)))
