"""handover prompt 29a: the G+r points the plan check counts today and b29a_count.py does not (section 0.3: 22 against 19 on QCD_Cosmology).

The plan check has T on its phase where N >= 3.29 at a node; production, below the switch node of each k's own stop. Every zero of G's rate less
r's above N_r = 3.29 with q still above that depth is listed with the depth of r's own switch node.   b29a_plan_gap.py TABLES MODEL OUT
"""

import gzip
import json
import sys

import h29a_common as H
import numpy as np

T = []
for i in range(50):
    f = np.load(f"{sys.argv[1]}/{sys.argv[2]}__{i:02d}.npz")
    T.append(dict(u=f["u"], aT=f["alpha_Tk"], aG=f["alpha_Gk"], N=f["N"], meta=json.loads(str(f["meta"]))))
K = [t["meta"]["k_inv_Mpc"] for t in T]
u = T[0]["u"]
mine = {(p["k"], p["q"], p["r"]) for p in json.load(gzip.open(H.WORK / f"out/count/{sys.argv[2]}.json.gz", "rt"))["points"] if p["place"] == "today" and p["group"] == "G+r" and p["kind"] == "root"}
out = []
for r in range(50):
    sw = np.log1p(T[r]["meta"]["stops"]["today"][1])
    for i in range(50):
        f = T[i]["aG"] - T[r]["aT"]
        for j in np.nonzero((f[:-1] * f[1:] < 0) & (u[1:] > np.log(1e5)))[0]:
            for q in range(r + 1):
                if not (abs(K[q] - K[r]) <= K[i] * (1 + 1e-7) and K[i] <= (K[q] + K[r]) * (1 + 1e-7)):
                    continue
                if T[r]["N"][j + 1] >= 3.29 and T[q]["N"][j + 1] < 3.29 and T[i]["N"][j + 1] >= 0:
                    qsw = np.log1p(T[q]["meta"]["stops"]["today"][1])
                    out.append(dict(index=[i, q, r], z=float(np.expm1(u[j])), N_r=float(T[r]["N"][j]), N_q=float(T[q]["N"][j]), N_r_switch=float(np.interp(sw, u, T[r]["N"])), N_q_switch=float(np.interp(qsw, u, T[q]["N"])), r_on=bool(u[j] < sw), q_on=bool(u[j] < qsw), counted_here=(i, q, r) in mine))
H.write_json(sys.argv[3], dict(rows=out, provenance=H.provenance(__file__)))
print(len(out), sum(x["counted_here"] for x in out))
for x in out:
    if not x["counted_here"]:
        print(x)
