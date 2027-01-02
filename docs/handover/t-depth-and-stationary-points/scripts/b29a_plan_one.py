"""handover prompt 29a: the plan check's own rates (stationary_count.one_k, unedited) at the two triangles whose only early point lies just below QCD_Cosmology's declared point at 8.645e11.   b29a_plan_one.py OUT"""

import json
import sys

import h29a_common as H
import numpy as np

sys.path.insert(0, str(H.REPO / "docs/handover/plan-checks-2027-01-01"))
import stationary_count as P

R = {i: P.one_k(("QCD_Cosmology", i)) for i in (28, 29, 30)}
z = R[30][7]
out = []
for i, q, r in ((30, 30, 30), (29, 28, 30)):
    f = R[i][5]["Gk"] - R[q][5]["Tk"] - R[r][5]["Tk"]
    for j in range(int(np.searchsorted(z, 8.645e11)) - 4, int(np.searchsorted(z, 8.645e11)) + 4):
        out.append(dict(index=[i, q, r], z=float(z[j]), rate=float(f[j]), N_q=float(R[q][4][j])))
H.write_json(sys.argv[1], dict(rows=out, provenance=H.provenance(__file__)))
for x in out:
    print(x)
