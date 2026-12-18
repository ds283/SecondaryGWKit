"""
handover prompt 25 section 2.6: score the new R's G±q±r group calls at `together` 980 and 1e8
against the Filon references. The successor of B2-AT-HEAD's
`docs/handover/b2-at-head/scripts/score_1e8.py` (a record, not edited), at both rungs.

    python -B refs_score.py REFS_CHECKPOINT.jsonl RESIDUE_CHECKPOINT.jsonl CONTROL_B2R.json > refs.md

Reads the references run's checkpoint (`refs_driver.py`: four readings per call, route B, QAWO and
FCC at resolutions 1 and 2), the residue run's checkpoint (the R cells `R|together|980` and
`R|together|1e+08`) and the B2 `R` control's scores at the dispatch SHA (`b2r_score.py`'s
`state/control_b2r.json`), and prints, as Markdown:

1. each reference: its four readings, their scatter (max - min), and the value (FCC at
   resolution 2, B2-AT-HEAD's choice);
2. each call of the new R: regions, depth, converged, declared error, true error against the
   reference, and the verdict by B2-AT-HEAD section 7.2's rule, on the Levin call's own
   `raw_value` and `raw_abserr`: **honest** when |value - ref| + scatter <= abserr, **dishonest**
   when |value - ref| - scatter > abserr, **between** otherwise; beside it the same call's
   true / declared for B2's R at the dispatch SHA and at 07c (B2-AT-HEAD), on B2's fixture;
3. each cell: the four calls' summed true error, relative to the cell's total and in N + 9/8,
   against the cell's declared relative error.
"""

import json
import sys

from mpmath import mp, mpf

mp.dps = 40

LABELS = ("G+q+r", "G+q-r", "G-q+r", "G-q-r")
XS = (("980", "R|together|980"), ("1e8", "R|together|1e+08"))
KT_NORM = mpf(-9) / 8


def load_refs(path):
    by = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)["data"]
        by.setdefault((d["x"], d["label"]), []).append(d)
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


def load_cells(path):
    cells = {}
    for line in open(path):
        line = line.strip()
        if line:
            rec = json.loads(line)
            cells[rec["unit"]] = rec["data"]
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
    b2r = json.loads(open(sys.argv[3]).read())

    print("## References (route B, four readings each)\n")
    print(
        "| rung | call | z range | edges | QAWO 1 | FCC 1 | QAWO 2 | FCC 2 (the value) | scatter "
        "| scatter / value | wall |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x, _ in XS:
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

    print("\n## The new R's calls against the references\n")
    print(
        "| rung | call | regions | depth | converged | declared / value | true error / value "
        "| true / declared | scatter / declared | verdict | B2's R at `fa91dc6a8`: true / declared "
        "| B2's R at 07c: true / declared |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    verdicts = []
    for x, unit in XS:
        cell = cells[unit]
        ctrl = {c["label"]: c for c in b2r[x]["calls"]}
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
            verdicts.append((x, label, verdict, err / a))
            c = ctrl.get(label, {})
            b2d = (
                g3(c["true_over_declared"])
                if "true_over_declared" in c
                else "no reference"
            )
            b2h = (
                g3(c["ref_07c_true_over_declared"])
                if "ref_07c_true_over_declared" in c
                else "no reference"
            )
            print(
                f"| {x} | `{label}` | {g['num_regions']} | {g['max_depth']} | {g['converged']} | "
                f"{g3(a / abs(R['value']))} | {g3(err / abs(R['value']))} | {g3(err / a)} | "
                f"{g3(R['scatter'] / a)} | {verdict} | {b2d} | {b2h} |"
            )

    print("\n## Each cell\n")
    print(
        "| rung | Levin regions | max depth | N + 9/8 | four calls' summed true error / total "
        "| the same, in N + 9/8 | reference scatter / total | declared (cell) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for x, unit in XS:
        cell = cells[unit]
        total = mpf(cell["total"])
        s = sc = mpf(0)
        for label in LABELS:
            R = refs[(x, label)]
            g = group(cell, label, R["z"])
            scale = mpf(g["value"]) / mpf(g["raw_value"])
            s += (mpf(g["raw_value"]) - R["value"]) * scale
            sc += R["scatter"] * abs(scale)
        N = KT_NORM * total / mpf(cell["ref"]["predicted"])
        print(
            f"| {x} | {cell['Levin_regions']} | {cell['max_depth']} | "
            f"{cell['N_plus_9_8']:.12e} | {g3(s / total)} | {g3(abs(N) * s / abs(total))} | "
            f"{g3(sc / abs(total))} | {g3(cell['declared'])} |"
        )

    n = {
        v: sum(1 for t in verdicts if t[2] == v)
        for v in ("honest", "**dishonest**", "between")
    }
    print(
        f"\n{len(verdicts)} calls referenced: {n['honest']} honest, {n['**dishonest**']} dishonest, "
        f"{n['between']} between; largest true / declared {max(float(t[3]) for t in verdicts):.3g}"
    )


if __name__ == "__main__":
    main()
