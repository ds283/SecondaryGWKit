"""
`handover` prompt 23 §2.8: the summary of ``q123_reproduction.py``'s shards (Q1-Q3, the round trip, Q2's
tight-reference figures and Q12 (a) for G after), per model and kind, against ``state/rules.md``
§2's bars.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q123_summary.py

writes ``out/q123_summary.{json,txt}``.
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()
BAR = 1.0e-9
NSHARDS = 5
#: Part 4's G figures against the tight reference (HYBRID-BREAKPOINTS §6; prompt §0.2 Q2)
PART4 = {"LambdaCDM": 1.12e-7, "QCD": 1.41e-4}
#: prompt 19's B_j/B_equiv - 1 - (1/2) Delta H/H in K's band (HYBRID-BREAKPOINTS §5.2)
P19_Q3 = -2.37e-9


def _max(items, key=lambda r: r):
    best = None
    for it in items:
        if it is None:
            continue
        if best is None or key(it) > key(best):
            best = it
    return best


def main():
    shards = []
    for i in range(NSHARDS):
        path = ge.OUT / f"q123_reproduction_shard{i}of{NSHARDS}.json"
        shards.append(json.loads(path.read_text()))
    prov = ge.provenance(SCRIPT, extra=("q123_reproduction.py",))
    prov["inputs_sha256"] = {
        f"q123_reproduction_shard{i}of{NSHARDS}.json": ge.sha256_of(
            ge.OUT / f"q123_reproduction_shard{i}of{NSHARDS}.json"
        )
        for i in range(NSHARDS)
    }
    prov["inputs_git_head"] = sorted({s["provenance"]["git_head"] for s in shards})
    cells = [c for s in shards for c in s["cells"]]
    lines, out, stops = [], {}, []
    for model in ge.MODELS:
        mc = sorted(
            (c for c in cells if c["model"] == model), key=lambda c: c["k_index"]
        )
        a = [c["seeded"] for c in mc]
        b = [(c, c["pure"]) for c in mc if "pure" in c]
        rec = {"cells": len(mc), "pure_cells": len(b)}

        def worst(rows, key, getter):
            r = _max(rows, key=lambda x: getter(x)[key]["value"])
            return None if r is None else (getter(r)[key], r)

        # Q1 (a)
        wa = {
            q: _max(
                (
                    (x[q]["value"], c["k_index"], x[q]["z"], x[q]["where"])
                    for c, x in zip(mc, a)
                ),
                key=lambda t: t[0],
            )
            for q in ("G", "dG", "G_cols")
        }
        rec["Q1a"] = {
            "G": wa["G"],
            "dG": wa["dG"],
            "G_cols": wa["G_cols"],
            "B_ratio": max(x["B_ratio"] for x in a),
            "delta": max(x["delta"] for x in a),
            "anchors_identical": all(x["anchors_identical"] for x in a),
            "pieces_count_equal": all(x["pieces_count_equal"] for x in a),
            "stored_is_cols": all(x["stored_is_cols"] for x in a),
            "z_init_is_stop": all(x["z_init_is_stop"] for x in a),
            "harness_failed": any(x["harness_failed"] for x in a),
            "values": sum(x["values"] for x in a),
            "pieces": sum(x["pieces"] for x in a),
            "pieces_hist": {
                n: sum(1 for x in a if x["pieces"] == n)
                for n in sorted({x["pieces"] for x in a})
            },
        }
        # Q1 (b), Q2, Q12
        if b:
            rec["Q1b"] = {
                q: _max(
                    (
                        (
                            p["Q1"][q]["value"],
                            c["k_index"],
                            p["Q1"][q]["z"],
                            p["Q1"][q]["where"],
                        )
                        for c, p in b
                    ),
                    key=lambda t: t[0],
                )
                for q in ("G", "dG", "G_cols")
            }
            rec["Q1b"].update(
                {
                    "B_ratio": max(p["Q1"]["B_ratio"] for _, p in b),
                    "delta": max(p["Q1"]["delta"] for _, p in b),
                    "anchors_identical": all(
                        p["Q1"]["anchors_identical"] for _, p in b
                    ),
                    "pieces_count_equal": all(p["pieces_count_equal"] for _, p in b),
                    "stored_is_cols": all(p["Q1"]["stored_is_cols"] for _, p in b),
                    "harness_failed": any(p["harness_failed"] for _, p in b),
                    "sources": sum(p["sources"] for _, p in b),
                    "values": sum(p["values"] for _, p in b),
                    "warnings": any(p["warnings"] for _, p in b),
                }
            )
            per_cell = []
            for c, p in b:
                per_cell.append(
                    {
                        "k_index": c["k_index"],
                        "k_inv_Mpc": c["k_inv_Mpc"],
                        "Q2": p["Q2"]["G"]["value"],
                        "ref_prod": p["Q2"]["ref_prod"]["value"],
                        "ref_prod_where": p["Q2"]["ref_prod"]["where"],
                        "ref_d": p["Q2"]["ref_d"]["value"],
                        "ref_prod_ends": p["Q2"]["ref_prod_ends"]["value"],
                        "ref_d_ends": p["Q2"]["ref_d_ends"]["value"],
                        "part4_d": p["Q2"]["part4_worst"]["d"],
                        "part4_d_exact": p["Q2"]["part4_worst"]["d_exact"],
                        "Q12_prod": p["Q12"]["prod"]["value"],
                        "Q12_own_A": p["Q12"]["own_A"]["value"],
                        "Q12_own_lnA": p["Q12"]["own_lnA"]["value"],
                        "Q12_h4p4_max": p["Q12"]["h4p4_max"],
                        "pieces_at_z_R": p["pieces_at_z_R"],
                        "break_points": len(p["consumer_break_points"]),
                    }
                )
            rec["per_cell"] = per_cell
            rec["Q2"] = {
                "G": max(r["Q2"] for r in per_cell),
                "ref_prod": max(r["ref_prod"] for r in per_cell),
                "ref_d": max(r["ref_d"] for r in per_cell),
                "ref_prod_ends": max(r["ref_prod_ends"] for r in per_cell),
                "ref_d_ends": max(r["ref_d_ends"] for r in per_cell),
                "part4": PART4[model],
                "part4_from_shards": max(r["part4_d"] for r in per_cell),
            }
            rec["Q12"] = {
                "prod": max(r["Q12_prod"] for r in per_cell),
                "own_A": max(r["Q12_own_A"] for r in per_cell),
                "own_lnA": max(r["Q12_own_lnA"] for r in per_cell),
                "h4p4_max": max(r["Q12_h4p4_max"] for r in per_cell),
            }
            rts = [p["round_trip"] for _, p in b if p["round_trip"] is not None]
            rec["round_trip"] = rts
        # Q3, both kinds
        q3 = [r for x in a for r in x["Q3"]] + [r for _, p in b for r in p["Q3"]]
        rec["Q3"] = {
            "points_crossed": len(q3),
            "G": max((r["G"] for r in q3), default=None),
            "dG": max((r["dG"] for r in q3), default=None),
            "by_point": {},
        }
        for r in q3:
            key = f"{r['z']:.6e} ({r['region']})"
            d = rec["Q3"]["by_point"].setdefault(
                key,
                {
                    "n": 0,
                    "B_less_half_dH": [],
                    "rep": [],
                    "H_jump_half": r["H_jump_half"],
                },
            )
            d["n"] += 1
            d["B_less_half_dH"].append(r["B_ratio_less_half_dH"])
            if r["rep"] is not None:
                d["rep"].append(r["rep"]["B_ratio_less_half_dH"])
        for d in rec["Q3"]["by_point"].values():
            v, rv = d.pop("B_less_half_dH"), d.pop("rep")
            d["B_less_half_dH_min"], d["B_less_half_dH_max"] = min(v), max(v)
            d["rep_min"] = min(rv) if rv else None
            d["rep_max"] = max(rv) if rv else None
        out[model] = rec

        # the stops
        for kind in ("Q1a", "Q1b"):
            if kind not in rec:
                continue
            for q in ("G", "dG"):
                if rec[kind][q] is not None and rec[kind][q][0] > BAR:
                    stops.append(f"{model} {kind} {q} {rec[kind][q]}")
            if rec[kind]["B_ratio"] > BAR or rec[kind]["delta"] > BAR:
                stops.append(f"{model} {kind} pieces")
            if not (rec[kind]["anchors_identical"] and rec[kind]["pieces_count_equal"]):
                stops.append(f"{model} {kind} anchors/count")
        if "Q2" in rec and rec["Q2"]["G"] > BAR:
            stops.append(f"{model} Q2 {rec['Q2']['G']}")

        # lines
        q = rec["Q1a"]
        lines.append(
            f"== {model}: {rec['cells']} cells, {rec['pure_cells']} of Part 4's G cells"
        )
        lines.append(
            f"Q1 (a) seeded, {q['values']} stored samples, pieces per object "
            f"{q['pieces_hist']}: |dG|/env {q['G'][0]:.3e} (k index {q['G'][1]}, z {q['G'][2]:.6e}, "
            f"{q['G'][3]}); |dG'|/(env omega) {q['dG'][0]:.3e} (k index {q['dG'][1]}); "
            f"from the columns {q['G_cols'][0]:.3e}; stored = A sin Theta {q['stored_is_cols']}; "
            f"|B/B_Rep - 1| {q['B_ratio']:.2e}; |wrap(delta - delta_Rep)| {q['delta']:.2e} rad; "
            f"anchors identical {q['anchors_identical']}; piece counts equal "
            f"{q['pieces_count_equal']}; z_init = stop {q['z_init_is_stop']}; harness failed "
            f"{q['harness_failed']} (bar {BAR:g})"
        )
        if b:
            q = rec["Q1b"]
            lines.append(
                f"Q1 (b) pure WKB, {q['sources']} sources, {q['values']} stored samples: "
                f"|dG|/env {q['G'][0]:.3e} (k index {q['G'][1]}, {q['G'][3]}); |dG'|/(env omega) "
                f"{q['dG'][0]:.3e}; |B/B_Rep - 1| {q['B_ratio']:.2e}; delta {q['delta']:.2e} rad; "
                f"anchors identical {q['anchors_identical']}; piece counts equal "
                f"{q['pieces_count_equal']}; stored = A sin Theta {q['stored_is_cols']}; "
                f"harness failed {q['harness_failed']}; an unwrap WARNING {q['warnings']}"
            )
            q = rec["Q2"]
            lines.append(
                f"Q2: production against consumer_d (unsplit, ln A) {q['G']:.3e} (bar {BAR:g}); "
                f"against the tight reference: production {q['ref_prod']:.4e}, consumer_d "
                f"{q['ref_d']:.4e} over the band; in the end intervals {q['ref_prod_ends']:.4e} "
                f"and {q['ref_d_ends']:.4e}; Part 4 {q['part4']:.3g} (its shards' worst d "
                f"{q['part4_from_shards']:.4e})"
            )
            q = rec["Q12"]
            lines.append(
                f"Q12 (a) G after: production's amplitude at the band's log-midpoints "
                f"{q['prod']:.3e}; a cubic spline of A on the same sources {q['own_A']:.3e}; of "
                f"ln A {q['own_lnA']:.3e}; h^4 p^4/384 at most {q['h4p4_max']:.2e}"
            )
            lines.append(
                "  per cell: k index, Q2, tight prod / d (Part 4's d), ends prod / d, Q12 prod / A, "
                "pieces at z_R, points"
            )
            for r in per_cell:
                lines.append(
                    f"  {r['k_index']:2d} ({r['k_inv_Mpc']:.4e}): {r['Q2']:.2e}; "
                    f"{r['ref_prod']:.3e} / {r['ref_d']:.3e} ({r['part4_d']:.3e}) "
                    f"[{r['ref_prod_where']}]; {r['ref_prod_ends']:.3e} / {r['ref_d_ends']:.3e}; "
                    f"{r['Q12_prod']:.2e} / {r['Q12_own_A']:.2e}; {r['pieces_at_z_R']}; "
                    f"{r['break_points']}"
                )
            for rt in rec["round_trip"]:
                lines.append(
                    f"store round trip: {rt['objects']} objects (pieces up to {rt['pieces_max']}), "
                    f"{rt['readings']} float.hex readings, {rt['mismatch_count']} differ; the "
                    f"relabelled objects' functions equal the run's {rt['relabelled_equal_run']}"
                )
        q = rec["Q3"]
        if q["points_crossed"]:
            lines.append(
                f"Q3: {q['points_crossed']} re-matches; |G_above - G_below|/env {q['G']:.2e}, "
                f"|G'_above - G'_below|/(env omega) {q['dG']:.2e}"
            )
            for key, d in sorted(q["by_point"].items()):
                lines.append(
                    f"  z = {key}: {d['n']} objects; (1/2) dH/H {d['H_jump_half']:.4e}; "
                    f"B_j/B_equiv - 1 - (1/2) dH/H in [{d['B_less_half_dH_min']:.3e}, "
                    f"{d['B_less_half_dH_max']:.3e}]; Rep's in "
                    + (
                        f"[{d['rep_min']:.3e}, {d['rep_max']:.3e}]"
                        if d["rep_min"] is not None
                        else "(none)"
                    )
                    + f" (prompt 19: {P19_Q3:g} in K's band)"
                )
        else:
            lines.append("Q3: no object crossed a declared point")
        lines.append("")
    lines.append(f"stops: {stops if stops else 'none'}")
    ge.write_outputs("q123_summary", prov, {"models": out, "stops": stops}, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
