"""qcd-consistent-eos prompt 04 §2.4 items 2 to 4: beside what `source_integral.py stores` prints,
- Q4 for each mode from the two stores, window 240 <= z_response < 5e3, with what it can resolve: the two
  fits' largest residual over A, and the largest total_abserr / (1 + z) over A of the rows in the window;
- P4 against the store numbers, and the direct solution's own lowest-decade A and phi beside each store's;
- Q3 as the largest difference from the direct solution in each range of k (1 + z) / H, taken from the
  table in stores.txt;
- the rows of each store not total_converged, not total_within_request, or total_phase_limited.
It imports the plan check's reader and fit and copies neither.

Usage, from the tree's root: PYTHONPATH=. q34_report.py OUT_DIR READINGS_DIR"""

import pickle
import sys
from math import log, pi
from pathlib import Path

import numpy as np

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "prompts/qcd-consistent-eos/plan-checks"))
import source_integral as S

out, readings = Path(sys.argv[1]), Path(sys.argv[2])
facts, direct = pickle.load(open(out.parent / "direct" / "direct.pkl", "rb"))
Q, C = S.NAMES
loaded = {Q: S.read(readings / "Q.jsonl.gz"), C: S.read(readings / "C.jsonl.gz")}
lo, hi = S.WINDOWS["last"]

fits = {}
for name, (R, rows) in loaded.items():
    for m in S.MODES:
        t = rows[m][(rows[m][:, 0] >= lo) & (rows[m][:, 0] < hi)]
        A, phi, res = S.fit(t[:, 3], t[:, 1])
        fits[name, m] = dict(A=A, phi=phi, res=res, err=(t[:, 2] / A).max(), n=len(t))


def wrap(x):
    return (x + pi) % (2 * pi) - pi


print(f"# Q4 from the stores, {lo} <= z_response < {hi:g}; resolution = largest of the four numbers before it")  # fmt: skip
for name, (R, _) in loaded.items():
    print(f"# {name}: reading sha256 {R.sha256}")
print("k, q, r [1/Mpc]                 A Q [Mpc^2]   A C [Mpc^2]   rows Q/C | ln C/Q      dphi [rad] | resid Q resid C abserr/A Q abserr/A C | resolution | ln   dphi")  # fmt: skip
table = {}
for m in S.MODES:
    q, c = fits[Q, m], fits[C, m]
    ln, dphi = log(c["A"] / q["A"]), wrap(c["phi"] - q["phi"])
    lim = max(q["res"], c["res"], q["err"], c["err"])
    table[m] = (c["A"], ln, dphi)
    print(f"{S.label(m)}  {q['A']:.6e}  {c['A']:.6e}  {q['n']:3d}/{c['n']:<3d} | {ln:+.4e} {dphi:+.4e} | {q['res']:.1e} {c['res']:.1e} {q['err']:.1e}    {c['err']:.1e}    | {lim:.1e}    | {'yes' if abs(ln) > lim else 'NO'}  {'yes' if abs(dphi) > lim else 'NO'}")  # fmt: skip

# P4's table, as the prompt fixes it, in the order of S.MODES
P4 = [
    (1.0444e-24, -0.0007, +0.0009),
    (1.8616e-26, -0.0109, -0.0060),
    (2.5724e-28, +0.0017, +0.0032),
    (2.4024e-28, +0.0200, +0.0116),
    (5.6825e-28, +0.0116, -0.0371),
    (9.6769e-30, +0.0013, -0.0035),
    (1.1771e-31, +0.0013, +0.0101),
    (1.1891e-31, -0.0015, -0.0147),
    (2.4027e-31, -0.0321, -0.0154),
]
print("\n# P4: store less prediction, against its stated 1e-3 (k <= 2.449e7) and 5e-3 (k = 3e8).")  # fmt: skip
print("# The prediction's C side is the direct solution (lowest decade), its Q side the kept store Q-a.")  # fmt: skip
print("k, q, r [1/Mpc]                 ln A C/predicted  ln ratio: store - P4  dphi: store - P4 | allowed | holds")  # fmt: skip
for m, (A4, ln4, dphi4) in zip(S.MODES, P4):
    A, ln, dphi = table[m]
    tol = 5e-3 if m[0] == 2 else 1e-3
    d = (log(A / A4), ln - ln4, wrap(dphi - dphi4))
    print(f"{S.label(m)}  {d[0]:+.2e}         {d[1]:+.2e}            {d[2]:+.2e}       | {tol:.0e}   | {'yes' if max(map(abs, d)) <= tol else 'NO'}")  # fmt: skip

print("\n# The direct solution's lowest decade against each store's last window: ln (A store / A direct), phi store - phi direct")  # fmt: skip
print("k, q, r [1/Mpc]                 QCD_Cosmology           QCD_Consistent")
for m in S.MODES:
    cells = []
    for name in (Q, C):
        A, phi, _ = direct[name, m][1]["lowest decade"]
        A /= facts[name]["units"] ** 2
        f = fits[name, m]
        cells.append(f"{log(f['A'] / A):+.2e} {wrap(f['phi'] - phi):+.2e}")
    print(f"{S.label(m)}  {cells[0]}      {cells[1]}")

print("\n# Q3: the largest difference of total from the direct solution, by k (1 + z) / H (from stores.txt)")  # fmt: skip
print("store          | modes           |  < 0.1   0.1 to 1  1 to 10  10 to 100  100 to 1e5  > 1e5")  # fmt: skip
name, grid, inside = None, {}, False
for line in (out / "stores.txt").read_text().splitlines():
    if line.startswith("# QCD_"):
        name = line[2:].split(":")[0]
    if line.startswith("## "):
        inside = line.startswith("## Every row")  # the table of differences only
    f = line.split("|")[0].split()
    if inside and len(f) == 9 and "|" in line and "e+0" in f[0]:
        key = (name, "k = 3e8" if float(f[0]) > 1e8 else "k <= 2.449e7")
        row = [0.0 if x == "-" else float(x) for x in f[3:9]]
        grid.setdefault(key, []).append(row)
for (name, group), rows in grid.items():
    print(f"{name:14s} | {group:12s} ({len(rows)}) | " + "  ".join(f"{x:.1e}" for x in np.max(rows, axis=0)))  # fmt: skip

print("\n# QuadSourceIntegral rows by flag")
for name, (R, _) in loaded.items():
    v = R.rows("QuadSourceIntegral").values()
    print(f"{name:14s} rows {len(v)}: not total_converged {sum(not r['total_converged'] for r in v)}, not total_within_request {sum(not r['total_within_request'] for r in v)}, total_phase_limited {sum(bool(r['total_phase_limited']) for r in v)}")  # fmt: skip
