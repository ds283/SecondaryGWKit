"""
handover prompt 29a, Part C's projection: each sampled call's time from the seven timed off-list calls (run stationary-refs-test).

    python -B c29a_project.py TEST_RUN_DIR TABLES_DIR SAMPLE_DIR OUT.json

A call's span comes from Part B's tables (the switch nodes, the declared points, the response), its phase from the exact rates over it, its
segments from the span at the density the timed calls of the same cosmology had. Cost a segment: each reading's, from the timed calls of the
same cosmology (the largest); QAWO pays by its panels of 4,096 and 1,024 rad where they outnumber the segments; a long call pays FCC three times over. Rows: the largest of the cosmology's.
"""

import json
import sys
from collections import defaultdict
from math import expm1, log1p
from pathlib import Path

import h29a_common as H
import numpy as np

test, tables, sample, out = map(Path, sys.argv[1:5])
W = 5
unit = defaultdict(lambda: dict(density=0, qawo1=0, qawo2=0, fcc1=0, fcc2=0, rows=0))
tests = {}
for f in sorted((test / "cells").glob("*.json")):
    d = json.loads(f.read_text())
    w, n, u = d["wall"], d["n_edges"] + d["edges_added"], unit[d["case"]["model"]]
    span = d["span"][1] - d["span"][0]
    u["density"] = max(u["density"], n / span)
    for a, b in (("qawo1", "qawo|1"), ("qawo2", "qawo|2"), ("fcc1", "fcc|1"), ("fcc2", "fcc|2")):
        if b in w:
            u[a] = max(u[a], w[b] / n)
    u["rows"] = max(u["rows"], w["row"] + w["today"] + w["rates"])
    tests[f.stem] = dict(model=d["case"]["model"], segments=n, turns=d["turns"], long=d["long"], wall=w)
rows, cache = [], {}


def table(m, i):
    if (m, i) not in cache:
        f = np.load(tables / f"{m}__{i:02d}.npz")
        cache[m, i] = dict(u=f["u"], T=f["alpha_Tk"], G=f["alpha_Gk"], declared=list(f["declared"]), meta=json.loads(str(f["meta"])))
    return cache[m, i]


def project(c, scale=1.0):
    m, (k, q, r) = c["model"], c["index"]
    tk, tq, tr = (table(m, i) for i in (k, q, r))
    sw = lambda t: log1p(t["meta"]["stops"]["1.5"][1])
    ends = [log1p(c["z_r"]), sw(tq), sw(tr), log1p(tk["meta"]["source_max"]), *tk["declared"]]
    lo = max(e for e in ends if e < c["u"])
    hi = min(e for e in ends if e > c["u"])
    s = "+" + c["group"]
    sg = {b: (1 if a == "+" else -1) for a, b in zip(s[::2], s[1::2])}
    on = (tk["u"] >= lo) & (tk["u"] <= hi)
    rate = sum(x * t["G" if n == "G" else "T"][on] for n, x, t in (("G", sg.get("G", 0), tk), ("q", -sg.get("q", 0), tq), ("r", -sg.get("r", 0), tr)) if x)
    turns = float(np.trapezoid(np.abs(np.nan_to_num(rate)), tk["u"][on])) if on.sum() > 1 else 0.0
    a = unit[m]
    n = max(40, a["density"] * (hi - lo))
    long = turns > 1e7
    if long:
        t = 3 * n * (a["fcc1"] + a["fcc2"])
    else:
        t = n * (a["fcc1"] + a["fcc2"]) + max(n, turns / 4096) * a["qawo1"] + max(n, turns / 1024) * a["qawo2"]
    return dict(model=m, cls=c["cls"], far=c["far"], lo=lo, hi=hi, segments=n, turns=turns, long=long, seconds=scale * (t + a["rows"] + 120))


check = {}
for f in sorted((test / "cells").glob("*.json")):  # the same formula on the timed calls, from their own segments and phase
    d = json.loads(f.read_text())
    a, n, w = unit[d["case"]["model"]], d["n_edges"] + d["edges_added"], d["turns"]
    t = 3 * n * (a["fcc1"] + a["fcc2"]) if d["long"] else n * (a["fcc1"] + a["fcc2"]) + max(n, w / 4096) * a["qawo1"] + max(n, w / 1024) * a["qawo2"]
    check[f.stem] = [t + a["rows"] + 120, d["wall"]["all"]]
for f in sorted(sample.glob("*__*.json")):
    rows.append(dict(project(json.loads(f.read_text())), uid=f.stem))
order = sorted(rows, key=lambda r: -r["seconds"])


def schedule(ts):
    w = [0.0] * W
    for t in ts:
        w[w.index(min(w))] += t
    return max(w)


S = dict(unit_costs={k: dict(v) for k, v in unit.items()}, tests=tests, formula_against_timed=check, calls=len(rows), long=sum(r["long"] for r in rows), total_s=sum(r["seconds"] for r in rows), longest_s=order[0]["seconds"], elapsed_s=schedule([r["seconds"] for r in order]))
S["elapsed_high_s"] = 2 * S["elapsed_s"]
S["by_class"] = {}
for c in dict.fromkeys(r["cls"] for r in rows):
    for m in H.MODELS:
        x = [r for r in rows if r["cls"] == c and r["model"] == m]
        S["by_class"][f"{c}|{m}"] = dict(calls=len(x), long=sum(r["long"] for r in x), seconds=sum(r["seconds"] for r in x), largest_phase=max((r["turns"] for r in x), default=None))
S["rows"] = rows
S["provenance"] = H.provenance(__file__)
H.write_json(out, S)
L = json.loads((sample / "launch.json").read_text())
rank = {r["uid"]: i for i, r in enumerate(order)}
L["units"].sort(key=lambda x: rank[x["uid"]])
H.write_json(sample / "launch.json", L)
print({k: S[k] for k in ("unit_costs", "formula_against_timed", "calls", "long", "total_s", "longest_s", "elapsed_s", "elapsed_high_s")})
for k, v in S["by_class"].items():
    print(k, v)
