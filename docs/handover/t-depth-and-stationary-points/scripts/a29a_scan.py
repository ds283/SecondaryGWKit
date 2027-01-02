"""
handover prompt 29a, Q2 and Q3: every depth of the wide scan as if it were the depth, over all k; and the k where 1.5 costs most against each pick.

    python -B a29a_scan.py CELLS_DIR OUT.json
"""

import json
import sys
from pathlib import Path
from statistics import median

import h29a_common as H

H.seam("LambdaCDM")
from d28a_tables_a import label_points, quantities  # noqa: E402

S = {}
for m in ("QCD_Consistent", "QCD_Cosmology"):
    cells = sorted((json.loads(f.read_text()) for f in Path(sys.argv[1]).glob(f"{m}__*.json")), key=lambda c: c["k_inv_Mpc"])
    per = {}
    for c in cells:
        for p in c["points"]:
            if p["kind"] == "fixed":
                per.setdefault(p["N_fixed"], {})[c["k_inv_Mpc"]] = quantities(p)
    full = {n: v for n, v in per.items() if len(v) == 50}
    S[m] = dict(by_depth={f"{n:g}": {x: [median(q[x] for q in v.values()), max(q[x] for q in v.values())] for x in ("S", "S_f", "rep_dT", "rep_T", "num_dT", "f")} | dict(holds=sum(q["holds"] for q in v.values())) for n, v in sorted(full.items())})
    scan = {n: v for n, v in S[m]["by_depth"].items() if 1.25 <= float(n) <= 1.75}
    for x in ("S", "S_f", "rep_dT"):
        for j, w in enumerate(("median", "largest")):
            v = sorted(d[x][j] for d in scan.values())
            mine = scan["1.5"][x][j]
            S[m][f"scan_{x}_{w}"] = dict(depths=len(v), least=v[0], middle=median(v), largest=v[-1], at_1p5=mine, below_1p5=sum(y < mine for y in v))
    # per k: 1.5 against the picks
    S[m]["worst_k"] = {}
    lab = [{l: quantities(p) for l, p in label_points(dict(c, points=[p for p in c["points"] if p.get("N_fixed") not in set(c["added_29a"]["fine"])])).items()} for c in cells]
    for l in ("N=1.25", "N=1.75", "N=2", "N=2.25", "min#1", "max#1", "max#2"):
        r = sorted(((q["N=1.5"]["S"] / q[l]["S"], c["k_inv_Mpc"], q["N=1.5"]["S"], q[l]["S"]) for c, q in zip(cells, lab)), reverse=True)
        S[m]["worst_k"][l] = dict(worst=r[0], best=r[-1], k_1p5_worse_by_2=sum(x[0] > 2 for x in r), k_1p5_better_by_2=sum(x[0] < 0.5 for x in r))
    S[m]["largest_S_at"] = {l: max((q[l]["S"], c["k_inv_Mpc"]) for c, q in zip(cells, lab)) for l in ("N=1.25", "N=1.5", "N=2", "N=2.25", "max#2")}
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[2], S)
for m in ("QCD_Consistent", "QCD_Cosmology"):
    print(m)
    for n, d in S[m]["by_depth"].items():
        if 1.25 <= float(n) <= 1.75:
            print(n, {x: [f"{y:.3g}" for y in d[x]] for x in ("S", "S_f", "rep_dT")}, d["holds"])
    for k, v in S[m].items():
        if k != "by_depth":
            print(k, json.dumps(v))
