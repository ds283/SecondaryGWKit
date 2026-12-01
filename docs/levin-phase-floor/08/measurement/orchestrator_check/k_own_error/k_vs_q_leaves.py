"""08 Part A's stop: on every B-M leaf with a settled reference and a knot re-solve, is K (VKDV's value) closer to
the reference than Q (07d's), by knot band; and the leaves where K is farther and its error passes e'.
Rules as vkdv_leaf_bound.py. Decided where the two errors differ by more than 2 eps_ref. Usage: python
k_vs_q_leaves.py <measurement dir>"""
import collections
import json
import sys
from fractions import Fraction as F
from pathlib import Path

R0 = Path(sys.argv[1])
Fh = lambda h: F(float.fromhex(h))  # noqa: E731
r48 = {}
for s in ("a", "b"):
    for p in sorted((R0 / "out/bm_ref48" / s).glob("*.json")):
        x = json.loads(p.read_text())
        r48[x["id"]] = x


def kb(n):
    return "0" if n == 0 else "1" if n == 1 else "2-4" if n < 5 else "5-19" if n < 20 else "20-59" if n < 60 else "60+"


tab = collections.Counter()
worse = []
for sub in ("b1", "b2", "carriers"):
    for p in sorted((R0 / "out/bm" / sub).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("error") or "ref" not in d:
            continue
        ref = d["ref"]
        R, eps = Fh(ref["ref"]), Fh(ref["eps_ref"])
        st = (ref["rule"] == "v4" and ref["v4"]["settled"]) or (
            ref["rule"] == "ref48" and not ref["ref48"].get("moving_at_2048"))
        x = r48.get(d["id"])
        if x and x.get("moving_at_2048") in (None, "None", False):
            R, eps, st = Fh(x["ref48"]), Fh(x["eps48"]), True
        if not st:
            continue
        kr = ((d.get("knots") or {}).get("intervals") or {}).get("route") or {}
        if kr.get("value") is None:
            continue
        e = Fh(d["census"]["budget_err"])
        Q, K = Fh(d["levels_N"]["Q"]), Fh(kr["value"])
        tq, tk = abs(Q - R), abs(K - R)
        c = "K closer" if tk < tq - 2 * eps else "K farther" if tk > tq + 2 * eps else "undecided"
        V = float.fromhex(d["census"]["V"]) / 3.141592653589793
        tab[(kb(d["n_knots"]), c)] += 1
        if c == "K farther" and tk > e + eps:
            worse.append((float(tk / e), d["id"], d["n_knots"], round(V, 1), kr["routes"], float(tq / e)))
for k in sorted(tab):
    print(k, tab[k])
print("K farther and |te_K| > e' + eps:", len(worse))
for w in sorted(worse, reverse=True):
    print("  |te_K|/e' %.3g  %s  knots %d  V/pi %s  routes %s  |te_Q|/e' %.3g" % w)
