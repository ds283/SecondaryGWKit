"""
prompt 25 section 2.4 item 4: B2's R at the dispatch SHA (controls/B2R-together-*.json) against
B2-AT-HEAD's R cells (docs/handover/b2-at-head/cells/) and its references
(reference/R-together-980-base.txt, reference-1e8/readings-without-segments.jsonl), by
B2-AT-HEAD section 7.2's rule: honest when |value - ref| + scatter <= abserr, dishonest when
|value - ref| - scatter > abserr, between otherwise; on the Levin call's own raw_value and
raw_abserr. Writes state/control_b2r.{txt,json}.
"""

import json, re, sys
from pathlib import Path
from mpmath import mp, mpf

mp.dps = 40
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[2]
AH = REPO / "docs/handover/b2-at-head"
refs = {"980": {}, "1e8": {}}
text = (AH / "reference/R-together-980-base.txt").read_text()
for m in re.finditer(r"^(G[+-]q[+-]r) z in .*?\n  ref (\S+) scatter (\S+)", text, re.M):
    refs["980"][m.group(1)] = {
        "value": mpf(m.group(2)),
        "scatter": mpf(m.group(3)),
        "source": "reference/R-together-980-base.txt",
    }
rows = {}
for line in (
    (AH / "reference-1e8/readings-without-segments.jsonl").read_text().splitlines()
):
    r = json.loads(line)
    rows.setdefault(r["label"], []).append(r)
for label, rs in rows.items():
    vals = [mpf(r["reading"]["value_30"]) for r in rs]
    chosen = next(r for r in rs if r["impl"] == "fcc" and r["res"] == 2)
    refs["1e8"][label] = {
        "value": mpf(chosen["reading"]["value_30"]),
        "scatter": max(vals) - min(vals),
        "source": "reference-1e8 (FCC res 2; scatter of 4 readings)",
    }
out, lines = {}, []
for x, ours, theirs in (
    ("980", "B2R-together-980.0.json", "R-together-980.json"),
    ("1e8", "B2R-together-100000000.0.json", "R-together-1e+08.json"),
):
    d = json.loads((ROOT / "controls" / ours).read_text())
    h = json.loads((AH / "cells" / theirs).read_text())
    lines.append(
        f"== together {x}: N+9/8 dispatch {d['N_plus_9_8']:+.10e} (declared in N {abs(d['N_plus_9_8']-1.125)*d['declared']:.2e}); B2-AT-HEAD (07c) {h['N_plus_9_8']:+.10e}; difference {d['N_plus_9_8']-h['N_plus_9_8']:+.3e}"
    )
    lines.append(
        f"   dispatch: {d['Levin_regions']} Levin regions, depth {d['max_depth']}, integral {d['integral_time']:.1f} s, cell wall {d['cell_wall']:.1f} s, load {d['loadavg_before'][0]:.1f}; 07c: {h['Levin_regions']} regions, depth {h['max_depth']}, integral {h['integral_time']:.1f} s"
    )
    hg = {(g["subinterval"], g["label"]): g for g in h["groups"]}
    calls = []
    for g in d["groups"]:
        if g["regime"] != "Gqr":
            continue
        o = hg[(g["subinterval"], g["label"])]
        v, a = mpf(g["raw_value"]), mpf(g["raw_abserr"])
        rec = {
            "label": g["label"],
            "z": [g["z_min"], g["z_max"]],
            "raw_value": g["raw_value"],
            "raw_abserr": g["raw_abserr"],
            "regions": g["num_regions"],
            "depth": g["max_depth"],
            "converged": g["converged"],
            "07c_raw_value": o["raw_value"],
            "07c_raw_abserr": o["raw_abserr"],
            "07c_regions": o["num_regions"],
            "moved_over_summed_errors": float(
                abs(v - mpf(o["raw_value"])) / (a + mpf(o["raw_abserr"]))
            ),
        }
        R = refs[x].get(g["label"])
        if R is not None:
            err = abs(v - R["value"])
            verdict = (
                "honest"
                if err + R["scatter"] <= a
                else ("dishonest" if err - R["scatter"] > a else "between")
            )
            rec.update(
                ref=str(R["value"]),
                ref_scatter=float(R["scatter"]),
                true_over_declared=float(err / a),
                true_rel=float(err / abs(R["value"])),
                declared_rel=float(a / abs(v)),
                verdict=verdict,
                ref_07c_true_over_declared=float(
                    abs(mpf(o["raw_value"]) - R["value"]) / mpf(o["raw_abserr"])
                ),
            )
        calls.append(rec)
        lines.append(
            f"   {g['label']}: dispatch {g['raw_value']!r} +- {g['raw_abserr']:.2e} ({g['num_regions']} regions, depth {g['max_depth']}, conv {g['converged']}); 07c {o['raw_value']!r} +- {o['raw_abserr']:.2e} ({o['num_regions']} regions); moved {rec['moved_over_summed_errors']:.3g} x summed errors"
            + (
                f"; vs reference {rec['ref'][:22]}: true/declared {rec['true_over_declared']:.3g} ({rec['verdict']}), true/value {rec['true_rel']:.2e}, declared/value {rec['declared_rel']:.2e}; 07c's true/declared {rec['ref_07c_true_over_declared']:.3g}"
                if R
                else "; no reference"
            )
        )
    out[x] = {
        "N_plus_9_8": d["N_plus_9_8"],
        "N_07c": h["N_plus_9_8"],
        "calls": calls,
        "regions": d["Levin_regions"],
        "integral_time": d["integral_time"],
        "cell_wall": d["cell_wall"],
    }
print("\n".join(lines))
(ROOT / "state/control_b2r.txt").write_text("\n".join(lines) + "\n")
(ROOT / "state/control_b2r.json").write_text(json.dumps(out, indent=1, default=str))
