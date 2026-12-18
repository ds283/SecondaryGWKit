"""handover prompt 26: the record's tables from out/score/calls.csv and rows.csv (score26.py): one line per
referenced call (prompt section 5: row, sub-interval, group, value, reference, true error, declared error, share,
request, verdict) and one per scored row. Writes out/score/calls_table.md and out/score/rows_table.md.
Usage: python -B tables26.py"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C = list(csv.DictReader(open(ROOT / "out" / "score" / "calls.csv")))
R = list(csv.DictReader(open(ROOT / "out" / "score" / "rows.csv")))
order = {"TF": 0, "TF-supplement": 1, "control": 2}
C.sort(key=lambda c: (order[c["role"]], float(c["k"]), c["key"], int(c["sub"]), c["group"]))


def g(x, n=4):
    return f"{float(x):.{n}g}"


lines = ["| set | k, q, r | z_resp | sub [z_max, z_min] | group | cycles | conv | value | reference (b) | readings | "
         "scatter | true error | declared | share | request | true/declared | verdict: declared / request / row | "
         "(a) and (b) differ beyond scatter | verdict against (a) |",
         "|" + "---|" * 19]
for c in C:
    lines.append(
        f"| {c['role']} | {c['k']}, {c['q']}, {c['r']} | {c['z_response']} | {c['sub']} [{c['z_max']}, {c['z_min']}] "
        f"| {c['group']} | {g(c['cycles'], 3)} | {'T' if c['converged'] == 'True' else '**F**'} | {g(c['value_g'], 10)} "
        f"| {g(c['ref_b'], 10)} | {c['readings'].replace('+', ' ')} | {g(c['scatter'], 3)} | {g(c['err'], 3)} "
        f"| {g(c['abserr'], 3)} | {g(c['atol_share'], 3)} | {g(c['request'], 3)} | {g(c['err_over_abserr'], 3)} "
        f"| {c['v_declared']} / {c['v_request']} / {c['v_row_request']} | {'yes' if c['a_b_disagree'] == 'True' else 'no'} "
        f"| {c['v_declared_vs_a'] or '—'} |")
(ROOT / "out" / "score" / "calls_table.md").write_text("\n".join(lines) + "\n")

lines = ["| set | k, q, r | z_resp | calls referenced / not | total | total_abserr | request (set by) | "
         "total_converged | total_within_request | true total error | unreferenced remainder | "
         "|true| / total_abserr | (|true| + remainder) / request | P-26.3 |",
         "|" + "---|" * 14]
R.sort(key=lambda r: (order[r["role"]], float(r["k"]), r["key"]))
for r in R:
    lines.append(
        f"| {r['role']} | {r['k']}, {r['q']}, {r['r']} | {r['z_response']} | {r['n_referenced']} / {r['n_unreferenced']} "
        f"| {g(r['total'], 10)} | {g(r['total_abserr'], 4)} | {g(r['row_request'], 4)} ({r['request_by']}) "
        f"| {r['total_converged']} | {r['total_within_request']} | {g(r['true_err'], 4)} | {g(r['remainder'], 4)} "
        f"| {g(r['true_over_abserr'], 3)} | {g(r['true_plus_rem_over_request'], 3)} | {'holds' if r['p26_3'] == 'True' else '**fails**'} |")
(ROOT / "out" / "score" / "rows_table.md").write_text("\n".join(lines) + "\n")
print(f"calls {len(C)}, rows {len(R)}")
