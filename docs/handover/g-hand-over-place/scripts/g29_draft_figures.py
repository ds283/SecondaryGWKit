"""handover prompt 29: summaries of out/partB.json and out/partB_more.json for the record's Q1, Q5 and Q6 (no new measurement; one
saved cell a model is opened for its source grid).   python -B g29_draft_figures.py"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import g29_read as R

here = Path(__file__).resolve().parents[1]
B = json.loads((here / "out/partB.json").read_text())["cells"]
M = json.loads((here / "out/partB_more.json").read_text())
V = lambda x: np.nan if x is None else x["v"]
f = lambda v: f"{np.nanmedian(v):.2e} / {np.nanmax(v):.2e} (least {np.nanmin(v):.2e})"
for m in B:
    cs = {float(k): c for k, c in B[m].items()}
    ks = sorted(cs)
    judged = [k for k in ks if m == "LambdaCDM" or k < 6e7]
    d = R.load(here / "state/partB_cells" / f"{m}__1.000000e+06.json") if False else None
    p = sorted((here / "state/partB_cells").glob(f"{m}__*.json"))[0]
    u = np.log1p(np.array(R.load(p)["src"]))
    print(f"\n#### {m}: {len(ks)} k, {len(judged)} in the away figures; median / largest over k")
    deep = [max(x["N_r"] for x in c["density"] if x["place"] == "today" and x["side"] == "num") for c in M[m]]
    print(
        "today: deepest scored numerical row, N_r:",
        f(deep),
        "| numerical core rows",
        sum(c["types"]["today/6"].get("numeric", 0) for c in M[m]),
        "with density",
        sum(x["place"] == "today" and x["side"] == "num" for c in M[m] for x in c["density"]),
    )
    for a in ("today/6", "joined(1.5)/N", "joined(3.5)/N", "joined(2.5)/N"):
        w = [cs[k][a]["away"]["E_num"] for k in judged]
        rad = [np.exp(x["N_s"]) * abs(np.diff(u))[np.searchsorted(-u, -np.log1p(x["z_s"])) - 1] for x in w]
        print(
            f"{a}: worst numerical error {f([x['v'] for x in w])}; at N_r {f([x['N_r'] for x in w])}; N_s {f([x['N_s'] for x in w])}; radians in its interval {f(rad)}; N_s - N_r largest {max(x['N_s']-x['N_r'] for x in w):.2f} least {min(x['N_s']-x['N_r'] for x in w):.2f}"
        )
    print("today mixed rows, at the crossover: numerical", f([V(cs[k]["today/6"]["cross_num"]) for k in ks]), "phase", f([V(cs[k]["today/6"]["cross_rep"]) for k in ks]))
    e = [cs[k]["today/6"]["away"]["E_mix"] for k in judged]
    print("today E_mix by size:", sum(V(x) > 1e-4 for x in e), "k above 1e-4;", sum(V(x) > 1e-6 for x in e), "above 1e-6; worst", max(e, key=V))
    for a in ("today/6", "joined(0)/N", "joined(1)/N", "joined(1.5)/N", "joined(2)/N", "joined(3)/N", "shifted(1.5)/N+3"):
        print(
            "  split",
            a,
            "|",
            " | ".join(
                f"{key} {np.nanmedian([V(cs[k][a][key]) for k in ks]):.1e}/{np.nanmax([V(cs[k][a][key]) for k in ks]):.1e}"
                for key in ("E_rep", "stored", "split_lnA", "split_phi", "rep_seeded", "rep_started", "rep_outside", "solver_num", "num_spline", "rate_abs")
            ),
        )
    for a in ("joined(-1)/N", "joined(0)/N", "joined(1.5)/N", "joined(3)/N"):
        w = [cs[k][a]["away"]["E_rep"] for k in judged]
        print(
            "  worst of E_rep",
            a,
            "N_s",
            f([x["N_s"] for x in w]),
            "; N_s < 0 at",
            sum(x["N_s"] < 0 for x in w),
            "k; within one e-fold of z_r at",
            sum(np.log1p(x["z_s"]) - np.log1p(x["z_r"]) < 1 for x in w),
            "; N_r",
            f([x["N_r"] for x in w]),
        )
