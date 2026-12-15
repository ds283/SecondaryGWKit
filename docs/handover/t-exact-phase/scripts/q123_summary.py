"""
`handover` prompt 22 §2.8, Q1-Q3: the reproduction's shards (``q123_reproduction.py``) read against
the bars of ``state/rules.md`` §2 (all 1e-9), per model and over all 100 cells.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q123_summary.py

writes ``out/q123_summary.{json,txt}``. Reads only the shards; computes nothing.
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

SCRIPT = Path(__file__).resolve()
BAR = 1.0e-9
NSHARDS = 5
#: Part 4's per-model worst against the tight reference (rules.md §3, Q2): (T, dT/dz)
PART4_REF = {"LambdaCDM": (1.17e-7, 6.02e-8), "QCD": (1.46e-4, 2.40e-4)}
#: prompt 19's B_j/B_equiv - 1 - (1/2) Delta H/H at QCD's points (rules.md §3, Q3)
P19_SECOND_ORDER = -2.37e-9


def worst(cells, getter):
    best = None
    for c in cells:
        r = getter(c)
        if r is None:
            continue
        if best is None or r["value"] > best[1]["value"]:
            best = (c, r)
    return best


def main():
    prov = te.provenance(SCRIPT)
    cells = []
    shard_sha = {}
    for i in range(NSHARDS):
        path = te.OUT / f"q123_reproduction_shard{i}of{NSHARDS}.json"
        body = json.loads(path.read_text())
        shard_sha[path.name] = te.sha256_of(path)
        cells.extend(body["cells"])
    assert len(cells) == 100, len(cells)

    lines, out = [], {"shards_sha256": shard_sha, "models": {}}
    over = []
    for model in te.MODELS:
        mc = [c for c in cells if c["model"] == model]
        rec = {"cells": len(mc)}
        readings = {
            "Q1 T": lambda c: c["Q1"]["T"],
            "Q1 T (columns)": lambda c: c["Q1"]["T_cols"],
            "Q1 dT": lambda c: c["Q1"]["dT"],
            "Q1@Part4 T": lambda c: c["Q1_part4"]["T"],
            "Q1@Part4 dT": lambda c: c["Q1_part4"]["dT"],
            "Q2 T": lambda c: c["Q2"]["T"],
            "Q2 dT": lambda c: c["Q2"]["dT"],
            "Q2 T (T_WKB)": lambda c: c["Q2"]["T_convenience"],
            "Q2 dT (dT_WKB_dz)": lambda c: c["Q2"]["dT_convenience"],
            "ref prod T": lambda c: c["Q2"]["ref_prod_T"],
            "ref prod dT": lambda c: c["Q2"]["ref_prod_dT"],
            "ref d T": lambda c: c["Q2"]["ref_d_T"],
            "ref d dT": lambda c: c["Q2"]["ref_d_dT"],
        }
        barred = {"Q1 T", "Q1 dT", "Q1@Part4 T", "Q1@Part4 dT", "Q2 T", "Q2 dT"}
        lines.append(f"## {model} ({len(mc)} cells)")
        for name, g in readings.items():
            c, r = worst(mc, g)
            p4 = c["part4_worst_d"]
            entry = {
                "value": r["value"],
                "k_index": c["k_index"],
                "k_inv_Mpc": c["k_inv_Mpc"],
                "z": r["z"],
                "where": r.get("where"),
                "part4_worst_d_of_cell": p4,
                "barred": name in barred,
                "over_bar": name in barred and r["value"] > BAR,
            }
            rec[name] = entry
            if entry["over_bar"]:
                over.append((model, name, entry))
            lines.append(
                f"{name:22s} {r['value']:.3e} at k index {c['k_index']} "
                f"(k={c['k_inv_Mpc']:.4e}), z={r['z']:.6e}, {r.get('where')}; Part 4's (d) "
                f"for the cell T {p4['T']:.3e} dT {p4['dT']:.3e}"
                + (
                    f"; bar {BAR:.0e}: {'OVER' if entry['over_bar'] else 'within'}"
                    if name in barred
                    else ""
                )
            )
        # the pieces
        Bw = max(c["Q1"]["B_ratio"] for c in mc)
        dw = max(c["Q1"]["delta"] for c in mc)
        anchors = all(c["Q1"]["anchors_identical"] for c in mc)
        counts = all(c["pieces_count_equal"] for c in mc)
        rec["pieces"] = {
            "B_ratio": Bw,
            "delta": dw,
            "anchors_identical": anchors,
            "piece_counts_equal": counts,
            "pieces_per_cell": sorted({c["pieces"] for c in mc}),
        }
        if Bw > BAR or dw > BAR or not anchors or not counts:
            over.append((model, "Q1 pieces", rec["pieces"]))
        lines.append(
            f"Q1 pieces: |B/B_Rep - 1| {Bw:.3e}, |wrap(delta - delta_Rep)| {dw:.3e} rad, anchors "
            f"identical in float.hex: {anchors}, piece counts equal: {counts}; pieces per cell "
            f"{rec['pieces']['pieces_per_cell']}"
        )
        # Q2 beside it
        ownT = max(c["Q2"]["own_samples_T"] for c in mc)
        owndT = max(c["Q2"]["own_samples_dT"] for c in mc)
        unrep = sum(c["Q2"]["own_samples_unrepresented"] for c in mc)
        rec["own_samples"] = {"T": ownT, "dT": owndT, "unrepresented": unrep}
        lines.append(
            f"Q2 beside (split_splines on production's own samples vs consumer_d): T {ownT:.3e} "
            f"dT {owndT:.3e}, {unrep} points unrepresented"
        )
        rT, rP = PART4_REF[model]
        lines.append(
            f"Q2 against the tight reference: production T {rec['ref prod T']['value']:.3e} dT "
            f"{rec['ref prod dT']['value']:.3e}; consumer_d T {rec['ref d T']['value']:.3e} dT "
            f"{rec['ref d dT']['value']:.3e}; Part 4's T {rT:.3e} dT {rP:.3e}"
        )
        # Q3, by region (K's band above the junction, K_c's below it) and by kind of point
        q3 = [(c, r) for c in mc for r in c["Q3"]]
        rec["Q3"] = {"rematches": len(q3), "groups": []}
        if q3:
            cT, rTq = max(q3, key=lambda cr: cr[1]["T"])
            cP, rPq = max(q3, key=lambda cr: cr[1]["dT"])
            rec["Q3"]["T"] = {
                "value": rTq["T"],
                "k_index": cT["k_index"],
                "z": rTq["z"],
            }
            rec["Q3"]["dT"] = {
                "value": rPq["dT"],
                "k_index": cP["k_index"],
                "z": rPq["z"],
            }
            lines.append(
                f"Q3: {len(q3)} re-matches; |T_above - T_below|/env {rTq['T']:.3e} (k index "
                f"{cT['k_index']}, z={rTq['z']:.4e}); |T'_above - T'_below|/(env omega) "
                f"{rPq['dT']:.3e} (k index {cP['k_index']}, z={rPq['z']:.4e})"
            )
            keys = sorted({(r["region"], r["u"]) for _, r in q3}, key=lambda x: -x[1])
            for region, u in keys:
                rs = [r for _, r in q3 if r["region"] == region and r["u"] == u]
                sec = [r["B_ratio_less_half_dH"] for r in rs]
                rep = [r["rep"]["B_ratio_less_half_dH"] for r in rs if r["rep"]]
                aj = [abs(r["alpha_jump"]) for r in rs]
                pj = [abs(r["p_over_2alpha_jump"]) for r in rs]
                hj = [r["H_jump_half"] for r in rs]
                diff = max(
                    (
                        abs(
                            r["B_ratio_less_half_dH"] - r["rep"]["B_ratio_less_half_dH"]
                        )
                        for r in rs
                        if r["rep"]
                    ),
                    default=None,
                )
                g = {
                    "u": u,
                    "z": rs[0]["z"],
                    "region": region,
                    "rematches": len(rs),
                    "B_ratio_less_half_dH": [min(sec), max(sec)],
                    "rep_B_ratio_less_half_dH": [min(rep), max(rep)] if rep else None,
                    "production_minus_rep_max": diff,
                    "H_jump_half": [min(hj), max(hj)],
                    "abs_alpha_jump_max": max(aj),
                    "abs_p_over_2alpha_jump_max": max(pj),
                }
                rec["Q3"]["groups"].append(g)
                lines.append(
                    f"  point u={u:.6f} (z={rs[0]['z']:.4e}), in {region}'s range, {len(rs)} "
                    f"re-matches: B_j/B_equiv - 1 - (1/2) dH/H in [{min(sec):.3e}, {max(sec):.3e}]"
                    f" (Rep's own [{g['rep_B_ratio_less_half_dH'][0]:.3e}, "
                    f"{g['rep_B_ratio_less_half_dH'][1]:.3e}], production - Rep at most "
                    f"{diff:.1e}); (1/2) dH/H in [{min(hj):.4e}, {max(hj):.4e}]; |d alpha/alpha| "
                    f"<= {max(aj):.3e}; |d(p/2 alpha)| <= {max(pj):.3e}"
                )
            lines.append(
                f"  prompt 19 (R1, discontinuities in K's band): {P19_SECOND_ORDER:.2e} at every one"
            )
        else:
            lines.append("Q3: no re-match in any cell")
        # controls and the round trip
        # since consumer_d splines (1+z) d ln M/dz (the user's decision after the Q2 stop), only
        # T is reproduced bit for bit; dT's worst is compared with Part 4's, not barred
        ctrl = all(c["control_part4_equal"]["T"] for c in mc)
        dT_ratio = [c["d_worst_now"]["dT"] / c["part4_worst_d"]["dT"] for c in mc]
        dT_equal = sum(1 for c in mc if c["control_part4_equal"]["dT"])
        failed = [c["k_index"] for c in mc if c["harness_failed"]]
        missing = sum(len(c["Q1_part4"]["missing"]) for c in mc)
        rt = [c["round_trip"] for c in mc if c["round_trip"] is not None]
        rec["controls"] = {
            "part4_T_reproduced_in_every_cell": ctrl,
            "part4_dT_equal_cells": dT_equal,
            "dT_worst_now_over_part4": [min(dT_ratio), max(dT_ratio)],
            "harness_failed_cells": failed,
            "q1_part4_samples_missing": missing,
            "round_trip": rt,
        }
        lines.append(
            f"control: Part 4's (d) worst T reproduced bit for bit in every cell: {ctrl}; dT "
            f"(consumer_d now splines (1+z) dlnM/dz) equal in {dT_equal} of {len(mc)} cells, "
            f"now/Part 4 in {min(dT_ratio):.4f}..{max(dT_ratio):.4f}; harness "
            f"solves failed in cells {failed}; Part 4 samples with no production counterpart: "
            f"{missing}"
        )
        for r in rt:
            lines.append(
                f"round trip (k index 47): {r['readings']} float.hex readings, "
                f"{r['mismatch_count']} differ; {r['values']} values, {r['pieces']} pieces, "
                f"{r['points_read']} consumer points"
            )
        lines.append("")
        out["models"][model] = rec
    out["over_bar"] = [{"model": m, "reading": n, "entry": e} for m, n, e in over]
    lines.append(
        "VERDICT: every barred reading within 1e-9 in both models"
        if not over
        else f"VERDICT: {len(over)} reading(s) over the bar: {[(m, n) for m, n, _ in over]}"
    )
    te.write_outputs("q123_summary", prov, out, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
