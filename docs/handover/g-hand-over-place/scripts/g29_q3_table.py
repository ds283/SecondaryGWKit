"""handover prompt 29, Q3: the tables from g29_q3.py's 100 cells. Usage: g29_q3_table.py RUN_DIR"""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

run = Path(sys.argv[1])
cells = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
print(f"# run {run.name}: {len(cells)} cells")
print("# git", {c["provenance"]["tree_head"] for c in cells}, "script", {c["provenance"]["script_sha256"] for c in cells})
e = lambda v: "-" if v is None else f"{v:.2e}"
for m in ("LambdaCDM", "QCD"):
    C = [c for c in cells if c["model"] == m]
    print(f"\n## {m}: {len(C)} k; grid equal at {sum(c['grid_equal'] for c in C)}; "
          f"depth 0 is z_exit at {sum(c['depth0_is_z_exit'] for c in C)}")
    for t in ("2", "1", "0", "-1"):
        T = [c["tops"][t] for c in C]
        ok = [x for x in T if x["status"] == "ok"]
        print(f"top {t}: solved {len(ok)}, passed {sum(x['passed'] for x in ok)}, K tight ok "
              f"{sum(x['K_tight'] == 'ok' for x in ok)}, K rerun equal {sum(x['K_rerun_equal'] for x in ok)}, "
              f"failures {Counter(str(x.get('reason')) for x in T if x['status'] != 'ok')}, "
              f"K steps {min(x['K_steps'] for x in ok)}-{max(x['K_steps'] for x in ok)}")
        b = [x["below_e2_vs_top2"] for x in ok if "below_e2_vs_top2" in x]
        if b:
            print(f"   nodes from z_e2 to z_e6 against top 2: {sum(x['nodes'] for x in b)}, bit-identical "
                  f"{sum(x['bit_identical'] for x in b)}; largest change alpha {e(max(x['alpha_rel_max'] for x in b))}, "
                  f"R {e(max(x['R_abs_max_rad'] for x in b))}")
    print("at top -1, against depth: K's own error (alpha relative, largest and median over k), 2 theta "
          "admixture (largest, median, k with a figure), |alpha/leading - 1| largest")
    for i, N in enumerate([r["N"] for r in C[0]["tops"]["-1"].get("against_depth", [])] if C[0]["tops"]["-1"]["status"] == "ok" else []):
        R = [c["tops"]["-1"]["against_depth"][i] for c in C if c["tops"]["-1"]["status"] == "ok"]
        K = [r["K_error"]["alpha_rel"] for r in R if "K_error" in r and "alpha_rel" in r["K_error"]]
        A = [r["admixture"] for r in R if r["admixture"] is not None]
        L = [abs(r["alpha_over_leading"] - 1) for r in R if "alpha_over_leading" in r]
        print(f"  N {N:5.2f}  K {e(max(K))} {e(median(K))}  2theta {e(max(A)) if A else '-'} "
              f"{e(median(A)) if A else '-'} ({len(A)})  leading {e(max(L))}")
    print("candidate depths whose z_init lies above their own nearest top:",
          [(c["k_inv"], x["N"]) for c in C for x in c["candidates"]
           if not x["covered"].get(str(max([t for t in (-1, 0, 1, 2) if t <= x["N"]])), False)])
    w = {x["N"]: [c["candidates"][j]["omega_sq_1pz2"] for c in C] for j, x in enumerate(C[0]["candidates"])}
    print("smallest (1+z)^2 omega_eff^2 over k:", {n: f"{min(v):.3g}" for n, v in w.items()})
