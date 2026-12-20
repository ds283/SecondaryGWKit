"""
handover prompt 28 §2.7: score R's G±q±r group calls at `together` 980, at N = 2.25 and 4.0 and
b = 0 and 0.2, against the Filon references. The successor of prompt 25's
`docs/handover/residue-25/scripts/refs_score.py` (a record, not edited), changed to read four
(b, N) points at one rung, and to read each R cell's groups from the cell's full JSON in the main
run's `cells/` (the checkpoint records it without its groups), after checking that JSON's
SHA-256 against the checkpoint's `cell_json_sha256`. Prompt 25's comparison with B2's R is not
carried: this prompt has no B2 control.

    python -B refs_d28_score.py REFS_CHECKPOINT.jsonl MAIN_RUN_DIR [--json OUT.json] > refs.md

Prints, as Markdown:
1. each reference: its four readings, their scatter (max - min), and the value (FCC at
   resolution 2, B2-AT-HEAD's choice);
2. each call of R: regions, depth, converged, declared error, true error against the
   reference, and the verdict by B2-AT-HEAD section 7.2's rule, on the Levin call's own
   `raw_value` and `raw_abserr`: **honest** when |value - ref| + scatter <= abserr, **dishonest**
   when |value - ref| - scatter > abserr, **between** otherwise;
3. each cell: the four calls' summed true error, relative to the cell's total and in N, against
   the cell's declared relative error.
"""

import hashlib
import json
import sys
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 40

LABELS = ("G+q+r", "G+q-r", "G-q+r", "G-q-r")
POINTS = ((0.0, 2.25), (0.0, 4.0), (0.2, 2.25), (0.2, 4.0))
XS = tuple(
    (f"b={b:g}, N={N:g}", b, N, f"b={b:g}|N={N:g}|R|together|980") for b, N in POINTS
)


def load_refs(path):
    by = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)["data"]
        by.setdefault((f"b={d['b']:g}, N={d['N']:g}", d["label"]), []).append(d)
    out = {}
    for key, rs in by.items():
        vals = [mpf(r["reading"]["value_30"]) for r in rs]
        chosen = next(r for r in rs if r["impl"] == "fcc" and r["res"] == 2)
        out[key] = {
            "readings": rs,
            "value": mpf(chosen["reading"]["value_30"]),
            "scatter": max(vals) - min(vals),
            "z": (rs[0]["z_min"], rs[0]["z_max"]),
            "n_edges": rs[0]["n_edges"],
            "wall": sum(r["wall"] for r in rs),
        }
    return out


def load_cells(run_dir):
    """The R cells, each read from its full JSON, checked against the checkpoint's hash."""
    run_dir = Path(run_dir)
    cells = {}
    wanted = {u for _, _, _, u in XS}
    for line in open(run_dir / "checkpoint.jsonl"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec["unit"] not in wanted:
            continue
        data = rec["data"]
        path = run_dir / "cells" / Path(data["cell_json"]).name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != data["cell_json_sha256"]:
            raise SystemExit(f"{path}: SHA-256 differs from the checkpoint's")
        full = json.loads(path.read_text())
        full["_checkpoint"] = {
            "unit": rec["unit"],
            "cell_json_sha256": digest,
            "script_sha256": rec["script_sha256"],
            "git_head": rec["git_head"],
            "git_dirty": rec["git_dirty"],
        }
        cells[rec["unit"]] = full
    if set(cells) != wanted:
        raise SystemExit(f"missing R cells: {wanted - set(cells)}")
    return cells


def group(cell, label, z):
    hits = [
        g
        for g in cell["groups"]
        if g["label"] == label
        and abs(g["z_min"] - z[0]) <= 1e-9 * z[0]
        and abs(g["z_max"] - z[1]) <= 1e-9 * z[1]
    ]
    assert len(hits) == 1, (label, len(hits))
    return hits[0]


def g3(x):
    return f"{float(x):.3g}"


def main():
    refs = load_refs(sys.argv[1])
    cells = load_cells(sys.argv[2])
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None

    print("## References (route B, four readings each), together 980\n")
    print(
        "| (b, N) | call | z range | edges | QAWO 1 | FCC 1 | QAWO 2 | FCC 2 (the value) | scatter "
        "| scatter / value | wall |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x, _, _, _ in XS:
        for label in LABELS:
            R = refs[(x, label)]
            by = {
                (r["impl"], r["res"]): r["reading"]["value_30"] for r in R["readings"]
            }
            cols = [
                mp.nstr(mpf(by[k]), 16)
                for k in (("qawo", 1), ("fcc", 1), ("qawo", 2), ("fcc", 2))
            ]
            print(
                f"| {x} | `{label}` | ({R['z'][0]:.6g}, {R['z'][1]:.6g}) | {R['n_edges']} | "
                + " | ".join(cols)
                + f" | {g3(R['scatter'])} | {g3(R['scatter'] / abs(R['value']))} | "
                f"{R['wall']:.0f} s |"
            )

    print("\n## R's calls against the references\n")
    print(
        "| (b, N) | call | regions | depth | converged | declared / value | true error / value "
        "| true / declared | scatter / declared | verdict |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    verdicts = []
    for x, _, _, unit in XS:
        cell = cells[unit]
        for label in LABELS:
            R = refs[(x, label)]
            g = group(cell, label, R["z"])
            v, a = mpf(g["raw_value"]), mpf(g["raw_abserr"])
            err = abs(v - R["value"])
            if err + R["scatter"] <= a:
                verdict = "honest"
            elif err - R["scatter"] > a:
                verdict = "**dishonest**"
            else:
                verdict = "between"
            verdicts.append((x, label, verdict, err / a, R["scatter"] / a))
            print(
                f"| {x} | `{label}` | {g['num_regions']} | {g['max_depth']} | {g['converged']} | "
                f"{g3(a / abs(R['value']))} | {g3(err / abs(R['value']))} | {g3(err / a)} | "
                f"{g3(R['scatter'] / a)} | {verdict} |"
            )

    print("\n## Each cell\n")
    print(
        "| (b, N) | Levin regions | max depth | N + K | four calls' summed true error / total "
        "| the same, in N | reference scatter / total | declared (cell) | R's checkpoint unit |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for x, b, N, unit in XS:
        cell = cells[unit]
        total = mpf(cell["total"])
        s = sc = mpf(0)
        for label in LABELS:
            R = refs[(x, label)]
            g = group(cell, label, R["z"])
            scale = mpf(g["value"]) / mpf(g["raw_value"])
            s += (mpf(g["raw_value"]) - R["value"]) * scale
            sc += R["scatter"] * abs(scale)
        Nv = mpf(cell["ref"]["K"]) * total / mpf(cell["ref"]["predicted"])
        print(
            f"| {x} | {cell['Levin_regions']} | {cell['max_depth']} | "
            f"{cell['N_plus_K']:.12e} | {g3(s / total)} | {g3(abs(Nv) * s / abs(total))} | "
            f"{g3(sc / abs(total))} | {g3(cell['declared'])} | `{unit.replace('|', '\\|')}` |"
        )

    n = {
        v: sum(1 for t in verdicts if t[2] == v)
        for v in ("honest", "**dishonest**", "between")
    }
    print(
        f"\n{len(verdicts)} calls referenced: {n['honest']} honest, {n['**dishonest**']} "
        f"dishonest, {n['between']} between; largest true / declared "
        f"{max(float(t[3]) for t in verdicts):.3g}"
    )
    if out_json:
        Path(out_json).write_text(
            json.dumps(
                {
                    "verdicts": [
                        {
                            "point": t[0],
                            "label": t[1],
                            "verdict": t[2].strip("*"),
                            "true_over_declared": float(t[3]),
                            "scatter_over_declared": float(t[4]),
                        }
                        for t in verdicts
                    ],
                    "counts": {k.strip("*"): v for k, v in n.items()},
                    "cells": {u: cells[u]["_checkpoint"] for _, _, _, u in XS},
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
