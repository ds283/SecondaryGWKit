"""
handover prompt 29, section 3.5: the 32 calls against their references, by B2-AT-HEAD section 7.2's rule as 28a's `refs_d28a_score.py` applies it: with err = |raw_value - ref| and the four readings' scatter,
honest if err + scatter <= raw_abserr, dishonest if err - scatter > raw_abserr, between otherwise. The reference is FCC at resolution 2.
    python -B g29_refs_score.py REFS_RUN_DIR FIXTURE_RUN_DIR
"""

import json
import sys
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40


def main():
    refs, fix = map(Path, sys.argv[1:3])
    by = {}
    for line in open(refs / "checkpoint.jsonl"):
        d = json.loads(line)["data"]
        by.setdefault((d["shape"], d["b"], d["N_G"]), {}).setdefault(d["label"], {})[d["impl"], d["res"]] = d
    out, counts = [], {}
    print("| shape | b | N_G | call | edges | reference | scatter/value | declared/value | true/value | true/declared | scatter/declared | verdict |\n|" + "---|" * 12)
    for (s, b, ng), calls in sorted(by.items()):
        cell = json.loads((fix / "cells" / f"3.1p__b{b:g}__NT1.5__NG{ng:g}__{s}__980__R__phase.json").read_text())
        for g, rd in calls.items():
            assert len(rd) == 4
            vals = [mpf(d["reading"]["value_30"]) for d in rd.values()]
            ref, sc = mpf(rd["fcc", 2]["reading"]["value_30"]), max(vals) - min(vals)
            hit = [q for q in cell["groups"] if q["label"] == g]
            assert len(hit) == 1, (s, b, ng, g, len(hit))
            from math import expm1

            lo, hi = sorted(expm1(v) for v in rd["fcc", 2]["x_span"])
            assert abs(hit[0]["z_min"] - lo) <= 1e-9 * lo and abs(hit[0]["z_max"] - hi) <= 1e-9 * hi
            v, a = mpf(hit[0]["raw_value"]), mpf(hit[0]["raw_abserr"])
            err = abs(v - ref)
            verdict = "honest" if err + sc <= a else "dishonest" if err - sc > a else "between"
            counts[verdict] = counts.get(verdict, 0) + 1
            f = lambda q: f"{float(q):.3g}"
            print(f"| {s} | {b:g} | {ng:g} | `{g}` | {rd['fcc', 2]['n_edges']} | {mp.nstr(ref, 16)} | {f(sc / abs(ref))} | {f(a / abs(ref))} | {f(err / abs(ref))} | {f(err / a)} | {f(sc / a)} | {verdict} |")
    print("\n", counts)


if __name__ == "__main__":
    main()
