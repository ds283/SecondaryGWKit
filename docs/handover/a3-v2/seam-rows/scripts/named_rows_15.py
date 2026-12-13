"""handover prompt 15: the 96.9, 20.5 and 17.8 rows' values at A, H7 and H8 (from state/listed_15.json). Stdlib only.
usage: ./venv/bin/python -I var/handover-15/scripts/named_rows_15.py"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = json.load(open(os.path.join(BASE, "state", "listed_15.json")))["listed"]
KEYS = ("z_response", "k_inv_Mpc", "q_inv_Mpc", "r_inv_Mpc", "n_window", "why_listed", "tau")
for x in L:
    if x["row"] in ("0-33627", "1-10932", "2-21499"):
        print(f"row {x['row']}: " + ", ".join(f"{k} {x[k]!r}" for k in KEYS))
        for t in ("A", "H7", "H8"):
            print(f"   {t}: " + ", ".join(f"{k} {x[f'{t}_{k}']!r}" for k in (
                "total", "analytic_rad", "rho", "delta", "E", "sigma", "class", "total_abserr", "total_converged",
                "analytic_abserr", "analytic_converged", "arad_over_E", "sign_change", "sign_change_adjacent")))
