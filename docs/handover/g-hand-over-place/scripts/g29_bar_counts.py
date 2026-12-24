"""handover prompt 29: criterion C-a's counts against N, from out/partB.json (the away reading, the k the picks use): at 5 / 10 / 20 times the solver's own error, how many k hold the bar.
python -B g29_bar_counts.py      -> out/bar_counts.txt"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"
C = json.loads((OUT / "partB.json").read_text())["criteria"]
L = []
for key, c in C.items():
    if not key.endswith("(the pick)"):
        continue
    n = c["bar_counts"]
    today = n["today/6"]
    L.append(
        f"\n{key}; of {c['k_judged']} k; today/6 {' / '.join(map(str, today.values()))}; picks {c['bar']}"
    )
    names = [a for a in n if a != "today/6"]
    for a in names:
        L.append(f"  {a:18s} " + " / ".join(f"{v:2d}" for v in n[a].values()))
    for m in today:
        ok = [n[a][m] >= today[m] for a in names]
        pick = next((i for i, v in enumerate(ok) if v), None)
        drop = [
            names[i]
            for i in range(len(names))
            if pick is not None and i > pick and not ok[i]
        ]
        L.append(
            f"  at {m}: deeper than the pick and short of today's count at {len(drop)} depths: {', '.join(drop) or 'none'}"
        )
(OUT / "bar_counts.txt").write_text("\n".join(L).lstrip() + "\n")
print("\n".join(L))
