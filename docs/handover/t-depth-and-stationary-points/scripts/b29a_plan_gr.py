"""handover prompt 29a: the plan check's G+r points at today's place on QCD_Cosmology (stationary_count.one_k, unedited; r at N >= 3.29, q below it) against b29a_count.py's.   b29a_plan_gr.py OUT"""

import gzip
import json
import sys

import h29a_common as H
import numpy as np

sys.path.insert(0, str(H.REPO / "docs/handover/plan-checks-2027-01-01"))
import stationary_count as P

m = "QCD_Cosmology"
D = [P.one_k((m, i)) for i in range(50)]
N, T, G = np.array([d[4] for d in D]), np.array([d[5]["Tk"] for d in D]), np.array([d[5]["Gk"] for d in D])
z = D[0][7]
K = np.array(P.KS)
plan = {}
for q in range(50):
    for r in range(q, 50):
        for i in range(50):
            if K[i] <= K[q] + K[r] and K[i] >= K[r] - K[q]:
                f = G[i] - T[r]
                on = (N[r] >= 3.29) & (N[q] < 3.29) & (N[i] >= 0)
                for j in np.nonzero((f[1:] * f[:-1] < 0) & (z[1:] <= z[-11]) & on[1:])[0]:
                    plan[i, q, r] = dict(z=[float(z[j]), float(z[j + 1])], N_q=[float(N[q][j]), float(N[q][j + 1])], N_r=[float(N[r][j]), float(N[r][j + 1])])
here = {}
for p in json.load(gzip.open(H.WORK / f"out/count/{m}.json.gz", "rt"))["points"]:
    if p["place"] == "today" and p["group"] == "G+r" and p["kind"] == "root":
        here[p["k"], p["q"], p["r"]] = p
other = {}
for p in json.load(gzip.open(H.WORK / f"out/count/{m}.json.gz", "rt"))["points"]:
    if p["place"] == "today" and p["kind"] == "root" and p["z"] > 1e5:
        other.setdefault((p["k"], p["q"], p["r"]), []).append([p["group"], p["z"]])
near = lambda t, j: {n: float(v[j]) for n, v in (("N_k", N[t[0]]), ("N_q", N[t[1]]), ("N_r", N[t[2]]))}
only_here = [dict(t=t, point={x: here[t].get(x) for x in ("z", "N_q", "N_r", "rate")}, plan_grid=[dict(z=float(z[j]), rate=float(G[t[0]][j] - T[t[2]][j]), **near(t, j)) for j in range(np.searchsorted(z, here[t]["z"]) - 2, np.searchsorted(z, here[t]["z"]) + 2)]) for t in sorted(set(here) - set(plan))]
only_plan = [dict(t=t, **plan[t], here_as=other.get(t)) for t in sorted(set(plan) - set(here))]
H.write_json(sys.argv[1], dict(plan=len(plan), here=len(here), common=len(set(plan) & set(here)), only_plan=only_plan, only_here=only_here, provenance=H.provenance(__file__)))
print(len(plan), len(here), len(set(plan) & set(here)))
for x in only_plan + only_here:
    print(x)
