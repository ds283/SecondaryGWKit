"""
handover prompt 29a: puts the tables of out/ into the record's text. Reads scratch/record.src.md, writes T-DEPTH-AND-STATIONARY-POINTS.md.

    python -B d29a_build.py
"""

import re
from pathlib import Path

V = Path(__file__).resolve().parent.parent
t = (V / "scratch/record.src.md").read_text()
A = (V / "out/partA/tables_partA.md").read_text()
ver = (V / "out/verdicts.md").read_text()
table = lambda s: "\n".join(x for x in s.splitlines() if x.startswith("|"))
sec = lambda s, a, b: s[s.index(a) : s.index(b)]
depths = sec(A, "## 2. LambdaCDM", "## 3. ")
depths = re.sub(r"^## 2\. ", "### ", depths, flags=re.M)
parts = {
    "Q8": table((V / "out/q8.md").read_text()),
    "CLASSES": "*Ordinary calls: both rules over the whole call*\n\n"
    + table(sec(ver, "## Ordinary calls", "## Long calls"))
    + "\n\n*Long calls: FCC alone over the whole call*\n\n"
    + table(sec(ver, "## Long calls", "## Call by call")),
    "COST": table((V / "out/cost.md").read_text()),
    "DEPTHS": "From `out/partA/tables_partA.md` §2. `bar holds` is the number of k at which the phase side holds prompt 18's bar in T and in dT/dz. `k refused` is where production's constructor refuses the depth. x_T is T's own argument, k c_s tau.\n\n"
    + depths.strip(),
    "PICKS": "From `out/partA/tables_partA.md` §3.\n\n"
    + sec(A, "## 3. ", "## 4. ").split("\n", 1)[1].strip(),
    "CALLS": ver[ver.index("err and e_ref are over") :].strip(),
}
for k, v in parts.items():
    assert f"{{{{{k}}}}}" in t, k
    t = t.replace(f"{{{{{k}}}}}", v)
assert "{{" not in t
(V / "T-DEPTH-AND-STATIONARY-POINTS.md").write_text(t + "\n")
