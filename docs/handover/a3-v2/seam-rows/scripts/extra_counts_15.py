"""handover prompt 15: extra counts over the listed rows for verification.md (from state/listed_15.json). Stdlib only.
usage: ./venv/bin/python -I var/handover-15/scripts/extra_counts_15.py"""
import json
import os
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = json.load(open(os.path.join(BASE, "state", "listed_15.json")))["listed"]
big = [r for r in L if r["A_rho"] > 1]
print("rho>1 at A:", len(big), "by decade", sorted(Counter(r["decade"] for r in big).items()))
print("rho>1 at A, the oracle's converged flag at A:", dict(Counter(r["A_analytic_converged"] for r in big)))
print("rho>1 at A: rho_H7 <= 0.1:", sum(r["H7_rho"] <= 0.1 for r in big), "; rho_H7 > 1:", sum(r["H7_rho"] > 1 for r in big))
print("rho>1 at H7 (listed):", sum(r["H7_rho"] > 1 for r in L), "; by the oracle's flag at H7:",
      dict(Counter(r["H7_analytic_converged"] for r in L if r["H7_rho"] > 1)), "; by class at H7:",
      dict(Counter(r["H7_class"] for r in L if r["H7_rho"] > 1)))
print("rho>0.1 at H7:", sum(r["H7_rho"] > 0.1 for r in L), "; by the oracle's flag at H7:",
      dict(Counter(r["H7_analytic_converged"] for r in L if r["H7_rho"] > 0.1)), "; by decade:",
      sorted(Counter(r["decade"] for r in L if r["H7_rho"] > 0.1).items()))
for r in L:
    if r["H7_rho"] > 0.1 and r["H7_analytic_converged"]:
        print(f"   rho_H7 > 0.1 with the oracle converged at H7: row {r['row']} z {r['z_response']:.4e} k {r['k_inv_Mpc']:.3e} "
              f"q {r['q_inv_Mpc']:.3e} r {r['r_inv_Mpc']:.3e} rho_A {r['A_rho']:.3e} rho_H7 {r['H7_rho']:.3e} sigma_H7 "
              f"{r['H7_sigma']:.3e} class A/H7 {r['A_class']}/{r['H7_class']} |arad|/E {r['H7_arad_over_E']:.3e}")
print("rho>0.1 at A:", sum(r["A_rho"] > 0.1 for r in L), "; by the oracle's flag at A:",
      dict(Counter(r["A_analytic_converged"] for r in L if r["A_rho"] > 0.1)))
nstar = [r for r in L if r["H7_class"] == "N" and r["oracle_limited"]]
print("N at H7 in the '*' decades:", len(nstar), "; with sigma_H7 > 0.0322 (the non-* tau):",
      sum(r["H7_sigma"] > 0.0322 for r in nstar), "; > 0.1:", sum(r["H7_sigma"] > 0.1 for r in nstar),
      "; max sigma_H7:", max(r["H7_sigma"] for r in nstar))
print("N at H7 outside the '*' decades: max sigma_H7", max(r["H7_sigma"] for r in L if r["H7_class"] == "N" and not r["oracle_limited"]))
print("listed rows N at H7 by which near-zero test holds: ",
      dict(Counter((r["H7_arad_over_E"] <= 0.1, r["H7_sign_change"]) for r in L if r["H7_class"] == "N")),
      "(keys: (|arad|<=E/10, sign change in window))")
