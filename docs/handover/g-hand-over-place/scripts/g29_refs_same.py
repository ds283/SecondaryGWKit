"""handover prompt 29, section 3.5: are the reference calls at N_G = -0.5 and 1.5 different calls? By float.hex, on the cells' group values and on the references' own readings.
python -B g29_refs_same.py REFS_RUN_DIR FIXTURE_RUN_DIR      -> out/refs_same.txt"""

import json
import sys
from pathlib import Path

refs, fix = map(Path, sys.argv[1:3])
L, same = [], 0
h = lambda g: (float(g["raw_value"]).hex(), float(g["raw_abserr"]).hex())
for b in ("0", "0.2"):
    for s in ("together", "q-smooth"):
        c = [
            json.loads(
                (
                    fix / "cells" / f"3.1p__b{b}__NT1.5__NG{n}__{s}__980__R__phase.json"
                ).read_text()
            )["groups"]
            for n in ("-0.5", "1.5")
        ]
        r = {p["label"]: h(p) == h(q) for p, q in zip(*c)}
        same += sum(v for k, v in r.items() if "q" in k)
        L.append(
            f"b = {b}, {s} 980, R on the whole-phase row: identical at the two N_G: {', '.join(k for k, v in r.items() if v)}; different: {', '.join(k for k, v in r.items() if not v)}"
        )
R = {}
for line in open(refs / "checkpoint.jsonl"):
    d = json.loads(line)["data"]
    R.setdefault((d["shape"], d["b"], d["label"], d["impl"], d["res"]), {})[
        d["N_G"]
    ] = d["reading"]["value_hex"]
L.append(
    f"The 32 calls are {32 - same} different ones, each taken at two N_G. Reference readings identical at the two N_G: {sum(len(set(v.values())) == 1 for v in R.values())} of {len(R)} pairs"
)
(Path(__file__).resolve().parent.parent / "out/refs_same.txt").write_text(
    "\n".join(L) + "\n"
)
print("\n".join(L))
