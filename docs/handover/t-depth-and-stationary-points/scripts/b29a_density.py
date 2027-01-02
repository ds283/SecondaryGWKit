"""handover prompt 29a, Part B: the count on the full grid against the count on every second point of it, root by root.  b29a_density.py OUT.json MODEL..."""

import gzip
import json
import sys

import h29a_common as H

S = {}
for m in sys.argv[2:]:
    L = []
    for n in ("", ".stride2"):
        d = json.load(gzip.open(H.WORK / f"out/count/{m}{n}.json.gz", "rt"))
        L.append({(p["place"], p["k"], p["q"], p["r"], p["group"], i): p["u"] for g in [[p for p in d["points"] if p["kind"] == "root"]] for i, p in enumerate(sorted(g, key=lambda p: (p["place"], p["k"], p["q"], p["r"], p["group"], p["u"])))})
    S[m] = dict(roots=[len(x) for x in L], same_keys=set(L[0]) == set(L[1]), largest_move=max((abs(L[0][k] - L[1][k]) for k in L[0] if k in L[1]), default=None))
H.write_json(sys.argv[1], dict(S, provenance=H.provenance(__file__)))
print(S)
