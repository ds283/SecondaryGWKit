"""handover prompt 15: the D rows at H7 whose delta exceeds the oracle's declared abserr, and every D row's delta against
the oracle's abserr at A and H7 (from state/records_15.json). Stdlib only.
usage: ./venv/bin/python -I peek_d_oracle_15.py var/handover-15/state/records_15.json"""
import json
import sys

R = json.load(open(sys.argv[1]))["rows"]
D = [r for r in R if r["class"]["H7"] == "D"]
print(f"{'row':>9} {'z':>10} {'sigma7':>9} {'tau':>9} {'delta7':>10} {'an_abserr7':>10} {'d7/an7':>8} {'anconv7':>7} {'dA/anA':>8}")
for r in sorted(D, key=lambda r: -r["H7_delta_over_analytic_abserr"]):
    print(f"{r['row']:>9} {r['z_response']:10.4e} {r['sigma']['H7']:9.3e} {r['tau']:9.3e} {r['delta']['H7']:10.3e} "
          f"{r['H7_analytic_abserr']:10.3e} {r['H7_delta_over_analytic_abserr']:8.3f} {str(r['H7_analytic_converged']):>7} "
          f"{r['A_delta_over_analytic_abserr']:8.3f}")
