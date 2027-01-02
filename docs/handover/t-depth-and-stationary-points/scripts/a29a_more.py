"""
handover prompt 29a, Part A: what sets Q3's variation, which k's numerical T carries a solver error far above its neighbours', and the criteria beside 28a's.

    python -B a29a_more.py CELLS_DIR OUT.json
"""

import json
import sys
from math import log1p
from pathlib import Path
from statistics import median

import h29a_common as H
import numpy as np

H.seam("LambdaCDM")
from d28a_tables_a import highest, label_points, quantities  # noqa: E402

CELLS = Path(sys.argv[1])
OLD = H.REPO / "var/runs/handover-28a-place-prod-20261220T234518/cells"
S = {}
cross = json.loads((H.WORK / "state/crossover.json").read_text())
for m in ("QCD_Consistent", "QCD_Cosmology"):
    rows, moved, solver = [], dict(first=0, second_third=0, later=0), []
    at15 = dict(first=0, second_third=0, later=0)
    for f in sorted(CELLS.glob(f"{m}__*.json"), key=lambda f: float(f.stem.split("__")[1])):
        c = json.loads(f.read_text())
        w = np.load(str(f)[:-5] + ".rows.npz")
        scan = sorted((p for p in c["points"] if p["kind"] == "fixed" and 1.25 <= p["N_fixed"] <= 1.75), key=lambda p: p["N_fixed"])
        q15 = [p for p in scan if p["N_fixed"] == 1.5][0]
        r = dict(k=c["k_inv_Mpc"], by_depth=[])
        for p in scan:
            t, x = highest(p)
            z = x["c"]["dT"]["z"]
            # where the worst of (c) lies: source intervals below the switch node, by the nodes the solver rows hold above and the spacing there
            du = log1p(p["switch"]["z_above_sw"]) - log1p(p["switch"]["z_sw"])
            n = (log1p(p["switch"]["z_sw"]) - log1p(z)) / du
            r["by_depth"].append([p["N_fixed"], quantities(p)["rep_dT"], z, round(n, 2)])
            b = "first" if n < 1.01 else "second_third" if n < 3.01 else "later"
            moved[b] += 1
            if p is q15:
                at15[b] += 1
        v = [x[1] for x in r["by_depth"]]
        by_cell = {}
        for p, x in zip(scan, v):
            by_cell.setdefault(p["switch"]["z_sw"], []).append(x)
        r["spread"] = max(v) / min(v)
        r["spread_inside_one_interval"] = max(max(x) / min(x) for x in by_cell.values())
        r["neighbouring_intervals"] = max(max(a[0] / b[0], b[0] / a[0]) for a, b in zip(list(by_cell.values()), list(by_cell.values())[1:]))
        r["z_handover"] = q15["z"]
        r["in_crossover"] = bool(cross[m][0] < q15["z"] < cross[m][1])
        rows.append(r)
        # the numerical T itself: where it is worst, and what is left of it in the last e-fold before 1.5
        s = q15["b"]["solver"]
        solver.append([c["k_inv_Mpc"], s["T"]["value"], s["dT"]["value"], s["dT"]["z"], s["T_last_efold"]["value"], s["dT_last_efold"]["value"], s["ref_dT"]["value"]])
    md = median(x[2] for x in solver)
    med_T = median(x[1] for x in solver)
    S[m] = dict(
        worst_c_dT_place=dict(moved, at_1p5=at15), rows=rows,
        spread_median=median(r["spread"] for r in rows), inside_median=median(r["spread_inside_one_interval"] for r in rows), inside_largest=max(r["spread_inside_one_interval"] for r in rows),
        neighbours_median=median(r["neighbouring_intervals"] for r in rows), neighbours_largest=max(r["neighbouring_intervals"] for r in rows),
        spread_in_crossover=median([r["spread"] for r in rows if r["in_crossover"]]), spread_outside=median([r["spread"] for r in rows if not r["in_crossover"]]), k_in_crossover=sum(r["in_crossover"] for r in rows),
        rep_dT_1p5_in=median([[x[1] for x in r["by_depth"] if x[0] == 1.5][0] for r in rows if r["in_crossover"]]), rep_dT_1p5_out=median([[x[1] for x in r["by_depth"] if x[0] == 1.5][0] for r in rows if not r["in_crossover"]]),
        solver=dict(columns=["k", "T", "dT", "z of dT", "T last e-fold", "dT last e-fold", "the reference's own dT"], rows=solver, median_dT=md, median_T=med_T, above_5_medians=[x for x in solver if x[2] > 5 * md or x[1] > 5 * med_T]),
    )  # fmt: skip
old = []
for f in sorted(OLD.glob("QCD__*.json"), key=lambda f: float(f.stem.split("__")[1])):
    c = json.loads(f.read_text())
    s = label_points(c)["N=1.5"]["b"]["solver"]
    old.append([c["k_inv_Mpc"], s["T"]["value"], s["dT"]["value"]])
S["28a_solver"] = dict(rows=old, median_dT=median(x[2] for x in old), above=[x for x in old if x[2] > 5 * median(y[2] for y in old) or x[1] > 5 * median(y[1] for y in old)])
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[2], S)
for m in ("QCD_Consistent", "QCD_Cosmology"):
    d = S[m]
    print(m, {k: v for k, v in d.items() if k not in ("rows", "solver")})
    print("  solver medians", d["solver"]["median_T"], d["solver"]["median_dT"], *d["solver"]["above_5_medians"], sep="\n    ")
    for r in d["rows"][::7]:
        print(f"{r['k']:.3g}", [(a, f"{b:.1e}", n) for a, b, z, n in r["by_depth"]])
print("28a", S["28a_solver"]["median_dT"], S["28a_solver"]["above"])
