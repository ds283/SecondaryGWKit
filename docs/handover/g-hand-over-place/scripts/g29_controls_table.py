"""
handover prompt 29, section 2.3: the controls' verdicts, from the g-controls run's cells.

    python -B g29_controls_table.py CELLS_DIR  (writes ../out/controls.txt)
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNGS = ("4.0", "3.0", "2.0", "1.0", "0.0", "-2.0")
TITLE = {"Radiation": "RadiationModel", "LambdaCDM": "LambdaCDMModel", "QCD": "QCDModel"}
# maximum over k, as [03-numeric-g-consumer-spline-...] prints them
PRINTED = {
    "Radiation": "4.57e-04 1.64e-04 3.39e-06 3.08e-08 4.93e-08 2.24e-08",
    "LambdaCDM": "9.35e-03 1.73e-04 3.63e-06 3.26e-08 1.01e-07 3.01e-08",
    "QCD": "7.79e-03 1.86e-04 3.61e-06 2.20e-06 1.96e-07 3.90e-08",
}
out = []
say = lambda *a: out.append(" ".join(str(x) for x in a))
cells = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
say("cells", len(cells))
say("\n(a) today's stop against prompt 23's seeded anchor, bit for bit")
for m in ("LambdaCDM", "QCD"):
    c = [x for x in cells if x["model"] == m]
    say(f"  {m}: {sum(x['stop']['equal'] for x in c)} of {len(c)} equal")
say("\n(b) prompt 23's Q2 figure: |G consumer - tight reference| / envelope, worst over the band")
say("  model k | recorded (z) | this harness, all started (z) | relative difference | today's arrangement (z), sources seeded | below the switch")
for x in cells:
    if "q2" in x:
        q = x["q2"]
        a, s, t = q["recorded"], q["started"], q["today"]
        say(f"  {x['model']} {x['k_inv']:.4e} | {a['worst']:.6e} ({a['z']:.6e}) | {s['worst']:.6e} ({s['z']:.6e}) |"
            f" {s['worst'] / a['worst'] - 1:+.1e}, same point {a['z'] == s['z']}, points {a['points']}/{s['points']} |"
            f" {t['worst']:.3e} ({t['z']:.4e}), {t['seeded']} | {t['worst_below_switch']:.3e}")
say("\n(c) the numeric spline's table, maximum over k: printed / the sweep's own function / this harness")
for m in PRINTED:
    c = [x for x in cells if x["model"] == m]
    sw = [f"{max(x['sweep'][r] for x in c):.2e}" for r in RUNGS]
    say(f"  {m} ({len(c)} k)\n    printed {PRINTED[m]}\n    sweep   {' '.join(sw)}   equal: {' '.join(sw) == PRINTED[m]}")
    say("    sweep, median  " + " ".join(f"{np.median([x['sweep'][r] for x in c]):.2e}" for r in RUNGS))
    if m != "Radiation":
        hs = [f"{max(x['harness'][r] for x in c):.2e}" for r in RUNGS]
        d = max(abs(x["harness"][r] / x["sweep"][r] - 1) for x in c for r in RUNGS)
        n = sum(x["harness"][r] == x["sweep"][r] for x in c for r in RUNGS)
        say(f"    harness {' '.join(hs)}   equal: {' '.join(hs) == PRINTED[m]}; bit-identical {n} of {len(c) * 6}, largest relative difference {d:.1e}")
text = "\n".join(out) + "\n"
(HERE.parent / "out/controls.txt").write_text(text)
print(text)
