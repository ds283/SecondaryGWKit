"""handover prompt 15: checks of three statements in verification.md, from state/records_15.json and
state/listed_15.json. Stdlib only. usage: ./venv/bin/python -I var/handover-15/scripts/checks_doc_15.py"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(BASE, "state", "records_15.json")))["rows"]
L = json.load(open(os.path.join(BASE, "state", "listed_15.json")))["listed"]
D = [r for r in R if r["class"]["H7"] == "D"]
print("D rows at H7: leaves at depth_max in any H7 group call:", sum((c["n_at_depth_max"] or 0) for r in D for c in r["H7_calls"]),
      "; depth_max values:", sorted({c["depth_max"] for r in D for c in r["H7_calls"]}),
      "; any H7 group call unconverged:", sum(1 for r in D for c in r["H7_calls"] if not c["converged"]))
print("all 77 rows: leaves at depth_max in any H7 group call:", sum((c["n_at_depth_max"] or 0) for r in R for c in r["H7_calls"]),
      "; any H7 group call unconverged:", sum(1 for r in R for c in r["H7_calls"] if not c["converged"]))
for t in ("H7", "H8"):
    has_h = sum(1 for r in R if r[f"{t}_handover"])
    gaps = sum(1 for r in R for s in (r[f"{t}_subintervals"] or []) if s["clamp_gaps_log1pz"])
    nsub = sum(len(r[f"{t}_subintervals"] or []) for r in R)
    print(f"{t}, the 77 rows read from the pickles: 'handover' record present in {has_h}; sub-intervals {nsub}, "
          f"with a non-empty clamp_gaps_log1pz {gaps}")
hi = [r for r in L if r["decade"] >= 10]
conv = [r for r in hi if r["H7_analytic_converged"]]
print(f"listed rows at decades >= 1e10: {len(hi)}; with the oracle converged at H7: {len(conv)}; their classes at H7: "
      f"{sorted({r['H7_class'] for r in conv})}; max sigma_H7 {max(r['H7_sigma'] for r in conv):.3e}; max rho_H7 "
      f"{max(r['H7_rho'] for r in conv):.3e}")
nn = [r for r in hi if r["H7_class"] == "N"]
m = max(nn, key=lambda r: r["H7_sigma"])
print(f"N rows at decades >= 1e10: {len(nn)}; largest sigma_H7 {m['H7_sigma']:.3e} at row {m['row']} (oracle converged at H7: "
      f"{m['H7_analytic_converged']})")

# every seam-band row (listed or not), decades >= 1e10, by the oracle's flag at H7 (the census's analytic_06h.h)
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics_15 as M  # noqa: E402

rows = M.load(os.path.join(BASE, "tmp", "joined_15.jsonl"))
m7 = M.metrics(rows, "H7")
seam_hi = [r for r in rows if M.is_seam(r) and M.decade(r["zf"]) >= 10]
for flag in (True, False):
    sub = [r for r in seam_hi if bool(r["H7"]["analytic_converged"]) is flag]
    if sub:
        mx = max(sub, key=lambda r: m7[r["row"]]["sigma"])
        print(f"every seam row at >= 1e10 with the oracle converged at H7 = {flag}: n {len(sub)}; max sigma_H7 "
              f"{m7[mx['row']]['sigma']:.3e} (row {mx['row']}); max rho_H7 {max(m7[r['row']]['rho'] for r in sub):.3e}")
seam_all = [r for r in rows if M.is_seam(r)]
print("every seam row, the oracle's flag at H7:", {f: sum(1 for r in seam_all if bool(r["H7"]["analytic_converged"]) is f) for f in (True, False)},
      "; at A:", {f: sum(1 for r in seam_all if bool(r["A"]["analytic_converged"]) is f) for f in (True, False)})
