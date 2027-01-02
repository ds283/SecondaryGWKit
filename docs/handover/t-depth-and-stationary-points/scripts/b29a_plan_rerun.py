"""handover prompt 29a: the plan check's count (stationary_count.py's one_k and count, unedited, in one process) on QCD_Cosmology on this machine, and the triangles its rule gives at the new place against b29a_count.py's.   b29a_plan_rerun.py OUT"""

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
text = P.count((m, z, N, T, G))
K = np.array(P.KS)
plan = {}
for q in range(50):
    for r in range(q, 50):
        for i in range(50):
            if K[i] <= K[q] + K[r] and K[i] >= K[r] - K[q]:
                f = G[i] - T[q] - T[r]
                on = (N[r] >= 1.5) & (N[q] >= 1.5) & (N[i] >= 0)
                for j in np.nonzero((f[1:] * f[:-1] < 0) & (z[1:] <= z[-11]) & on[1:] & (z[1:] > 1e5))[0]:
                    plan.setdefault((i, q, r), []).append([float(z[j]), float(z[j + 1]), float(N[q][j]), float(N[q][j + 1])])
here = {}
for p in json.load(gzip.open(H.WORK / f"out/count/{m}.json.gz", "rt"))["points"]:
    if p["place"] == "new" and p["group"] == "G+q+r" and p["kind"] == "root" and p["z"] > 1e5:
        here.setdefault((p["k"], p["q"], p["r"]), []).append([p["z"], p["N_q"]])
diff = [dict(t=t, plan=plan.get(t), here=here.get(t)) for t in sorted(set(plan) | set(here)) if len(plan.get(t, [])) != len(here.get(t, []))]
H.write_json(sys.argv[1], dict(text=text, plan_triangles=len(plan), here_triangles=len(here), differ=diff, provenance=H.provenance(__file__)))
print("\n".join(x for x in text if "G+q+r" in x or "G+r" in x))
print(len(plan), len(here), diff)
