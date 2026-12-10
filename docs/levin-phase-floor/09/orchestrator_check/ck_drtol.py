"""levin-phase-floor 09, laptop orchestrator's check (the brief's check 5, second half), run on the laptop: the 49 rows
with d/e7 > 1 that ck_rec.py recounted from Part D's index on the Mac Studio (ck_rec.out, the MOVERS line) against the
49 rows of docs/levin-phase-floor/08/factfinding/out/tables/D-rtol.md ("The rows with d/e7 > 1"), row and d/e7 to the
table's four significant figures.
Run from the repository root: python3 docs/levin-phase-floor/09/orchestrator_check/ck_drtol.py
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
table = (HERE.parents[1] / "08/factfinding/out/tables/D-rtol.md").read_text()
sec = table.split("### The rows with d/e7 > 1", 1)[1]
d_rows = {}
for l in sec.splitlines():
    m = re.match(r"\| `([0-9]+-[0-9]+)` \| [^|]+ \| [^|]+ \| ([0-9.e+-]+) \|", l)
    if m:
        d_rows[m.group(1)] = float(m.group(2))
line = [l for l in (HERE / "ck_rec.out").read_text().splitlines() if l.strip().startswith("MOVERS")][0]
mine = {}
for tok in line.split()[1:]:
    n, x = tok.split(":")
    mine[n] = float(x)
print(f"D-rtol.md rows {len(d_rows)}; recounted {len(mine)}; same set {set(d_rows) == set(mine)}")
print(f"  only in D-rtol.md {sorted(set(d_rows) - set(mine))}; only recounted {sorted(set(mine) - set(d_rows))}")
off = [(n, d_rows[n], mine[n]) for n in d_rows if n in mine and abs(mine[n] / d_rows[n] - 1) > 5e-3]
print(f"  d/e7 differing beyond the table's rounding: {off}")
