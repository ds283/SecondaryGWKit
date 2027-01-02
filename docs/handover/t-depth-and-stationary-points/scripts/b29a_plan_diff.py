"""handover prompt 29a: the plan check's count (stationary_count.py's rule: signs at the source grid's nodes, T on its phase where N >= depth) made again from Part B's tables, and its G+q+r list above z = 1e5 against b29a_count.py's.   b29a_plan_diff.py TABLES OUT"""

import gzip
import json
import sys

import h29a_common as H
import numpy as np

S = {}
for m in H.MODELS:
    T = []
    for i in range(50):
        f = np.load(f"{sys.argv[1]}/{m}__{i:02d}.npz")
        g = np.sort(f["src"])
        if g[-1] > 100:
            g = np.log1p(g)
        T.append([np.interp(g, f["u"], f[x]) for x in ("alpha_Tk", "alpha_Gk", "N")] + [json.loads(str(f["meta"]))])
    K = [t[3]["k_inv_Mpc"] for t in T]
    top = np.log1p(T[0][3]["source_max"]) * (1 + 1e-12)
    d = json.load(gzip.open(H.WORK / f"out/count/{m}.json.gz", "rt"))
    for place, depth in (("today", 3.29), ("new", 1.5)):
        plan = set()
        for q in range(50):
            for r in range(q, 50):
                for i in range(50):
                    if not (K[r] - K[q] <= K[i] <= K[q] + K[r]):
                        continue
                    f = T[i][1] - T[q][0] - T[r][0]
                    for j in np.nonzero((f[:-1] * f[1:] < 0) & (g[1:] <= top) & (T[q][2][1:] >= depth) & (T[i][2][1:] >= 0))[0]:
                        if g[j + 1] > np.log1p(1e5):
                            plan.add((i, q, r, int(j)))
        here = {}
        for p in d["points"]:
            if p["place"] == place and p["group"] == "G+q+r" and p["kind"] == "root" and p["z"] > 1e5:
                here.setdefault((p["k"], p["q"], p["r"], int(np.searchsorted(g, p["u"])) - 1), []).append(p["z"])
        sw = lambda q: float(np.interp(np.log1p(T[q][3]["stops"]["today" if place == "today" else "1.5"][1]), g, T[q][2]))
        S[f"{m}|{place}"] = dict(plan=len(plan), here=sum(map(len, here.values())), only_plan=[dict(t=x, z=float(np.expm1(g[x[3]])), N_q=[float(T[x[1]][2][x[3] + s]) for s in (0, 1)], switch_N_q=sw(x[1])) for x in sorted(plan - set(here))], only_here=[dict(t=x, z=here[x], interval=[float(np.expm1(g[x[3]])), float(np.expm1(g[x[3] + 1]))], switch_N_q=sw(x[1])) for x in sorted(set(here) - plan)], pairs_in_an_interval=sum(len(v) > 1 for v in here.values()))
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[2], S)
for k, v in S.items():
    if k != "provenance":
        print(k, v)
