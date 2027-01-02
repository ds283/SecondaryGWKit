"""
handover prompt 29a, Q7 and Q8 at the other depths of T (G at N = 0): triangles, rows and calls, from out/count_candidates/. b29a_q7.py's definitions.

    python -B d29a_candidates.py
"""

import gzip
import json
from collections import Counter

import h29a_common as H

V = H.HERE.parent
S = {}
for m in H.MODELS:
    d = json.load(gzip.open(V / f"out/count_candidates/{m}.json.gz", "rt"))
    for pl, what in d["places"].items():
        tri, early, rows, calls = set(), set(), set(), Counter()
        for p in d["points"]:
            if p["place"] != pl or p["kind"] != "root":
                continue
            t, cell = (p["k"], p["q"], p["r"]), sum(p["z"] > z for z in d["declared"])
            for j in range(p["first_row"], p["last_row"] + 1):
                rows.add((*t, j))
                calls[(*t, j, p["group"], cell)] += 1
                if p["z"] > 1e5:
                    early.add((*t, j))
            if p["z"] > 1e5:
                tri.add(t)
        S[f"{m}|{pl}"] = dict(
            T_G=what,
            early_triangles=len(tri),
            early_rows=len(early),
            rows_with_a_point=len(rows),
            calls_with_two_or_more=sum(v > 1 for v in calls.values()),
            most=max(calls.values(), default=0),
        )
S["provenance"] = H.provenance(__file__)
H.write_json(V / "out/count_candidates/q7.json", S)
for k, v in S.items():
    if k != "provenance":
        print(k, v)
