"""Does VKDV's declaration bound the value it returns, on every scored B-M leaf with knots? (08 Part A's stop.)

Reads Part A's leaf records out/bm/{b1,b2,carriers}/ and the 48-point passes out/bm_ref48/{a,b}/ (b over a), with
tables_bm_08.py's rules: settled = v4 settled, or ref48 not moving at 2,048; a ref48b reading not moving replaces the
reference; e' = the census's budget_err; verdict(D, te, eps): bounded if D >= |te| + eps, understates if
D < |te| - eps, else undecided. For each settled leaf whose knot re-solve (production route) has a value K:
  - Q against e' (07d's code);
  - K against e' (K returned, declaration unchanged);
  - K against e' + |K - Q| (VKDV: K returned, the declaration widened by |K - Q|).
Exact arithmetic (Fraction). Usage: python vkdv_leaf_bound.py <measurement dir>
"""

import json
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

R = Path(sys.argv[1])
Fh = lambda h: F(float.fromhex(h))  # noqa: E731


def verdict(D, te, eps):
    if D >= abs(te) + eps:
        return "bounded"
    if D < abs(te) - eps:
        return "understates"
    return "undecided"


r48 = {}
for sub in ("a", "b"):
    for p in sorted((R / "out/bm_ref48" / sub).glob("*.json")):
        x = json.loads(p.read_text())
        r48[x["id"]] = x
tab = Counter()
worst = []
for sub in ("b1", "b2", "carriers"):
    for p in sorted((R / "out/bm" / sub).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("error") or "ref" not in d:
            continue
        ref = d["ref"]
        Rv, eps = Fh(ref["ref"]), Fh(ref["eps_ref"])
        settled = (ref["rule"] == "v4" and ref["v4"]["settled"]) or (
            ref["rule"] == "ref48" and not ref["ref48"].get("moving_at_2048"))
        x = r48.get(d["id"])
        if x is not None and x.get("moving_at_2048") in (None, "None", False):
            Rv, eps, settled = Fh(x["ref48"]), Fh(x["eps48"]), True
        if not settled:
            continue
        kv = ((d.get("knots") or {}).get("intervals") or {}).get("route", {}).get("value")
        if kv is None:
            continue
        e = Fh(d["census"]["budget_err"])
        Q, K = Fh(d["levels_N"]["Q"]), Fh(kv)
        vq, vk, vkd = verdict(e, Q - Rv, eps), verdict(e, K - Rv, eps), verdict(e + abs(K - Q), K - Rv, eps)
        grp = "carrier" if sub == "carriers" else "sample"
        tab[(grp, "Q vs e'", vq)] += 1
        tab[(grp, "K vs e'", vk)] += 1
        tab[(grp, "K vs e'+|K-Q|", vkd)] += 1
        if vkd != "undecided":
            worst.append((float(abs(K - Rv) / (e + abs(K - Q))), d["id"], vq))
for k in sorted(tab):
    print(k, tab[k])
worst.sort(reverse=True)
print("largest |te_K| / (e' + |K-Q|) on decided leaves:")
for w in worst[:8]:
    print(f"  {w[0]:.4g}  {w[1]}  (Q at 07d's code: {w[2]})")
