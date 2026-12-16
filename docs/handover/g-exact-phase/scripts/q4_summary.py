"""
`handover` prompt 23 §2.1 step 4, Q4's verdict: reads ``out/q4_arrangements_shard{0..4}of5.json`` and
applies ``state/rules.md`` §1's rule, unchanged.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q4_summary.py

writes ``out/q4_summary.{json,txt}``.
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()
NSHARDS = 5


def fmt(v):
    return "none" if v is None else f"{v:.3e}"


def worst_of(vals):
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def main():
    prov = ge.provenance(SCRIPT)
    cells, shard_prov = [], {}
    for i in range(NSHARDS):
        name = f"q4_arrangements_shard{i}of{NSHARDS}.json"
        body = json.loads((ge.OUT / name).read_text())
        shard_prov[name] = {
            "script_sha256": body["provenance"]["script_sha256"],
            "git_head": body["provenance"]["git_head"],
        }
        cells += body["cells"]
    assert len(cells) == 100, len(cells)
    disc = {m: ge.discontinuities_z(ge.p2.model_bundle(m)) for m in ge.MODELS}

    per_model = {}
    lines = [
        "Q4: the worst |G_c - G_Rep|/env per model, over the band and over the intervals holding "
        "or next to a declared point (rules.md §1)",
        "",
    ]
    for m in ge.MODELS:
        cs = [c for c in cells if c["model"] == m]
        d = {}
        for arr in ge.ARRANGEMENTS:
            d[arr] = {
                "band": worst_of(c["arrangements"][arr]["worst_band"] for c in cs),
                "near": worst_of(c["arrangements"][arr]["worst_near"] for c in cs),
                "unrepresented": sum(
                    c["arrangements"][arr]["unrepresented"] for c in cs
                ),
                "tight": worst_of(
                    c["arrangements"][arr].get("worst_tight") for c in cs
                ),
                "tight_end_intervals": worst_of(
                    max(
                        c["arrangements"][arr]["errs_tight"][0],
                        c["arrangements"][arr]["errs_tight"][-1],
                    )
                    for c in cs
                    if "errs_tight" in c["arrangements"][arr]
                ),
                "d_exact": worst_of(
                    c["arrangements"][arr].get("worst_d_exact") for c in cs
                ),
            }
        d["cells_near_a_point"] = sum(1 for c in cs if c["near_point_intervals"])
        d["side_equals_G_part"] = [
            c["side_equals_G_part"] for c in cs if "side_equals_G_part" in c
        ]
        d["shard_worst_d"] = worst_of(c.get("shard_worst_d") for c in cs)
        per_model[m] = d
        lines.append(
            f"{m} ({len(cs)} cells, {d['cells_near_a_point']} with an interval near a point):"
        )
        for arr in ge.ARRANGEMENTS:
            x = d[arr]
            lines.append(
                f"  {arr:<8s} band {fmt(x['band'])} (3 s.f. {ge.sig3(x['band'])}), near a point "
                f"{fmt(x['near'])} (3 s.f. {ge.sig3(x['near'])}); unrepresented sources "
                f"{x['unrepresented']}; on Part 4's 6 cells vs tight {fmt(x['tight'])} (end "
                f"intervals {fmt(x['tight_end_intervals'])}), (d) exact {fmt(x['d_exact'])}"
            )
        lines.append(
            f"  Part 4's shards, (d) vs tight: {fmt(d['shard_worst_d'])}; side == G_part bit "
            f"for bit in {sum(d['side_equals_G_part'])}/{len(d['side_equals_G_part'])} cells"
        )
        lines.append("")

    def passes(arr):
        return all(
            ge.no_larger(per_model[m][arr]["band"], per_model[m]["side"]["band"])
            and ge.no_larger(per_model[m][arr]["near"], per_model[m]["side"]["near"])
            for m in ge.MODELS
        )

    verdict = "unsplit" if passes("unsplit") else ("pair" if passes("pair") else "side")
    lines.append(
        f"RULE: unsplit passes {passes('unsplit')}; pair passes {passes('pair')}; VERDICT: "
        f"{verdict}"
    )
    lines.append("")

    # the cells where unsplit and pair differ most from side
    for arr in ("unsplit", "pair"):
        rows = []
        for c in cells:
            a, s = c["arrangements"][arr], c["arrangements"]["side"]
            if s["worst_band"] in (None, 0.0) or a["worst_band"] is None:
                continue
            i = max(range(len(a["errs"])), key=lambda j: a["errs"][j])
            zl, zh = c["intervals"][i]
            rows.append(
                {
                    "model": c["model"],
                    "k_index": c["k_index"],
                    "ratio": a["worst_band"] / s["worst_band"],
                    "worst": a["worst_band"],
                    "side": s["worst_band"],
                    "interval": i,
                    "z_lo": zl,
                    "z_hi": zh,
                    "near": i in c["near_point_intervals"],
                    "where": ge.location(zl, zh, disc[c["model"]]),
                }
            )
        rows.sort(key=lambda r: -r["ratio"])
        per_model[f"top_{arr}"] = rows[:10]
        lines.append(f"the ten cells where {arr}/side is largest:")
        for r in rows[:10]:
            lines.append(
                f"  {r['model']} k index {r['k_index']}: {arr} {r['worst']:.3e} side "
                f"{r['side']:.3e} (ratio {r['ratio']:.3g}); worst interval {r['interval']} z "
                f"{r['z_lo']:.6e}..{r['z_hi']:.6e} ({r['where']}; near a point {r['near']})"
            )
        lines.append("")

    # the seeded count
    seeded = []
    for c in cells:
        s = c["seeded"]
        seeded.append(
            {
                "model": c["model"],
                "k_index": c["k_index"],
                "z_R": c["z_R"],
                "z_seeded_limit": s["z_seeded_limit"],
                "to_band_top": s["to_band_top"],
                "to_grid_top": s["to_grid_top"],
            }
        )
    n_band = sum(1 for r in seeded if r["to_band_top"])
    n_grid = sum(1 for r in seeded if r["to_grid_top"])
    lines.append(
        f"SEEDED: (k, z_R) whose seeded z_s range holds a declared point: {n_band} of "
        f"{len(seeded)} up to Part 4's band top; {n_grid} of {len(seeded)} up to the grid's top"
    )
    for r in seeded:
        if r["to_grid_top"]:
            lines.append(
                f"  {r['model']} k index {r['k_index']} (z_R {r['z_R']:.6e}, seeded from "
                f"{r['z_seeded_limit']:.6e}): to band top "
                f"{[(p['kind'], f'{p['z']:.6e}') for p in r['to_band_top']]}; to grid top "
                f"{[(p['kind'], f'{p['z']:.6e}') for p in r['to_grid_top']]}"
            )
    ge.write_outputs(
        "q4_summary",
        prov,
        {
            "shards": shard_prov,
            "per_model": per_model,
            "verdict": verdict,
            "seeded": seeded,
            "seeded_count_band_top": n_band,
            "seeded_count_grid_top": n_grid,
        },
        lines,
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
