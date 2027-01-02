"""
handover prompt 29a, Q7 and Q8 by place, group and early/late, and the prompt's section 0.3 beside them.

    python -B b29a_q7.py DIR OUT.json       DIR holds {model}.json.gz of b29a_count.py

A triangle is (k, q <= r); a row is (k, q, r, z_r); a call is one group of one sub-interval of one row (here: of one T regime). "late" is z < 1e5.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h29a_common as H

PLAN = {  # prompt 29a section 0.3: triangles
    "LambdaCDM": {"late": 2371, "today early G+q+r": 0, "new early G+q+r": 95, "today G+r": 0, "new G+r": 184},
    "QCD_Cosmology": {"late": 2371, "today early G+q+r": 266, "new early G+q+r": 363, "today G+r": 22, "new G+r": 115},
    "QCD_Consistent": {"late": 2371, "today early G+q+r": 156, "new early G+q+r": 333, "today G+r": 20, "new G+r": 127},
}
S = {}
for m in PLAN:
    d = json.load(gzip.open(Path(sys.argv[1]) / f"{m}.json.gz", "rt"))
    for pl in d["places"]:
        tri, rows, pts = defaultdict(set), defaultdict(set), Counter()
        calls = Counter()
        for p in d["points"]:
            if p["place"] != pl or p["kind"] != "root":
                continue
            t = (p["k"], p["q"], p["r"])
            age = "late" if p["z"] < 1e5 else "early"
            js = range(p["first_row"], p["last_row"] + 1)
            assert len(js) == p["rows"], "a point's rows are not contiguous"
            for key in (f"{p['group']}|{age}", f"any|{age}", "any|any"):
                tri[key].add(t)
                rows[key].update((*t, j) for j in js)
                pts[key] += 1
            # a declared point cuts a sub-interval: the cell between the declared points names the call
            cell = sum(p["z"] > z for z in d["declared"])
            for j in js:
                calls[(*t, j, p["group"], cell)] += 1
        S[f"{m}|{pl}"] = {k: dict(points=pts[k], triangles=len(tri[k]), rows=len(rows[k])) for k in sorted(pts)}
        S[f"{m}|{pl}"]["calls"] = dict(with_a_point=len(calls), two_or_more=sum(v > 1 for v in calls.values()), most=max(calls.values(), default=0), by_points=dict(sorted(Counter(calls.values()).items())))
        S[f"{m}|{pl}"]["all"] = dict(triangles=d["triangles"], rows=d["rows_all"])
    g = lambda pl, k: S[f"{m}|{pl}"].get(k, dict(triangles=0))["triangles"]
    mine = {"late": g("new", "G+q+r|late"), "today early G+q+r": g("today", "G+q+r|early"), "new early G+q+r": g("new", "G+q+r|early"), "today G+r": g("today", "G+r|early"), "new G+r": g("new", "G+r|early")}
    S[f"{m}|section 0.3"] = {k: dict(plan=v, here=mine[k]) for k, v in PLAN[m].items()}
    S[f"{m}|other groups"] = sorted({p["group"] for p in d["points"] if p["kind"] == "root"} - {"G+q+r", "G+r"})
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[2], S)
for k, v in S.items():
    if k != "provenance":
        print(k, json.dumps(v))
