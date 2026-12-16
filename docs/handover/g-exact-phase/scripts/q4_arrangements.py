"""
`handover` prompt 23 §2.1 step 4, Q4: which arrangement of samples ends each piece of G's consumer in
z_s (``state/rules.md`` §1)?

Per (model, k), all 100 cells, in one process: Part 4's G construction recomputed live
(``ge_common.G_inputs``), its option (d) solve stopped as Part 4 stopped it (``G_src``, one per
cell), and its consumer in three arrangements (``G_part_d``): "unsplit" (one spline across every
point), "pair" (the source-grid nodes only, each piece extrapolated to its point) and "side" (Part
4's side samples). Each read at every off-node source of the band against the representation read
directly (``G_exact``); on Part 4's 12 G cells also against the tight reference, and there the
"side" arrangement's rows are checked bit for bit against ``p4_consumers.G_part`` itself (with
rules.md §0's change made). Also, per cell, the declared points in production's seeded z_s range
(rules.md §1, "the seeded count").

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q4_arrangements.py --shard i --nshards 5

writes ``out/q4_arrangements_shard{i}of{N}.{json,txt}``; ``q4_summary.py`` applies the rule.
No Ray, no store, no lock.
"""

import argparse
import sys
import time
from math import expm1, log1p, sqrt
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()


def seeded_points(M, S, inp, bps):
    F = S["F"]
    z_lim = sqrt(F["z_e"]["e3"] * F["z_e"]["e4"])
    disc = set(ge.discontinuities_z(M))
    band_top = max(inp["d_nodes"])
    grid_top = M["z_hi"]

    def pts(z_hi):
        return [
            {
                "z": expm1(u),
                "kind": (
                    "discontinuity"
                    if any(abs(expm1(u) / d - 1.0) < 1e-12 for d in disc)
                    else "kink"
                ),
            }
            for u in bps
            if z_lim <= expm1(u) <= z_hi
        ]

    return {
        "z_seeded_limit": z_lim,
        "band_top": band_top,
        "grid_top": grid_top,
        "to_band_top": pts(band_top),
        "to_grid_top": pts(grid_top),
    }


def run_cell(M, ik, k_inv, shard_rec):
    S = ge.k_setup(M, k_inv)
    bps = S["bps"]
    in12 = ik in ge.G_K_INDICES
    inp = ge.G_inputs(M, S, with_ref=in12)
    src, bg, failed, side = ge.G_src(M, S, bps, inp)
    exact0 = ge.G_exact(M, bps, src, bg, inp["z_R"])
    memo = {}

    def exact(z):
        if z not in memo:
            memo[z] = exact0(z)
        return memo[z]

    near = ge.near_point_intervals(inp["band"], bps)
    out = {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "z_R": inp["z_R"],
        "band_intervals": len(inp["band"]),
        "intervals": [[zl, zh] for zl, zh in inp["band"]],
        "near_point_intervals": near,
        "side_samples": side,
        "d_failed": failed,
        "junction_moved": inp["J5"]["moved"],
        "seeded": seeded_points(M, S, inp, bps),
        "arrangements": {},
    }
    for arr in ge.ARRANGEMENTS:
        c = ge.G_part_d(M, bps, inp, src, bg, side, arr, exact=exact)
        rows = ge.score_band(inp, c["consumer"], exact, against="rep")
        errs = [r["err"] for r in rows]
        rec = {
            "pieces": len(c["pieces"]),
            "samples": len(c["samples"]),
            "errs": errs,
            "worst_band": max(errs) if errs else None,
            "worst_near": max((errs[i] for i in near), default=None),
            "unrepresented": sum(len(r["unrepresented"]) for r in rows),
        }
        if in12:
            rows_t = ge.score_band(inp, c["consumer"], exact, against="tight")
            rec["errs_tight"] = [r["err"] for r in rows_t]
            rec["worst_tight"] = max(rec["errs_tight"])
            # the representation itself against the tight reference (G_part's d_exact)
            rec["worst_d_exact"] = max(
                max(abs(exact(z)[0] - inp["ref"][z]) / exact(z)[2] for z in pts)
                for pts in inp["offs_band"]
            )
        out["arrangements"][arr] = rec
    if in12:
        # the check: "side" here is G_part itself, bit for bit
        g = ge.p4.G_part(M, S, bps)
        mine = out["arrangements"]["side"]["errs_tight"]
        out["side_equals_G_part"] = [r["d"] for r in g["band"]] == mine
        out["G_part_worst_d"] = g["worst"]["d"]
        out["shard_worst_d"] = shard_rec["worst"]["d"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = ge.provenance(SCRIPT)
    shards = ge.load_p4_G()
    t0 = time.perf_counter()
    cells, lines = [], []
    for model in ge.MODELS:
        if args.model is not None and args.model != model:
            continue
        M = ge.p2.model_bundle(model)
        for ik, k_inv in enumerate(ge.p2.K_INV_MPC):
            if args.k_index is not None and ik != args.k_index:
                continue
            if (
                args.k_index is None
                and ge.shard_of(model, ik, args.nshards) != args.shard
            ):
                continue
            tc = time.perf_counter()
            c = run_cell(M, ik, k_inv, shards.get((model, ik)))
            c["model"] = model
            c["wall_seconds"] = time.perf_counter() - tc
            cells.append(c)
            a = c["arrangements"]

            def f(v):
                return "-" if v is None else f"{v:.3e}"

            line = (
                f"{model} k={k_inv:.4e} (index {ik}): {c['band_intervals']} band intervals, "
                f"{len(c['near_point_intervals'])} near a point, {len(c['side_samples'])} side "
                f"samples | vs Rep band: unsplit {f(a['unsplit']['worst_band'])} pair "
                f"{f(a['pair']['worst_band'])} side {f(a['side']['worst_band'])} | near: unsplit "
                f"{f(a['unsplit']['worst_near'])} pair {f(a['pair']['worst_near'])} side "
                f"{f(a['side']['worst_near'])} | pair unrepresented {a['pair']['unrepresented']}"
                f" | seeded points to band top {len(c['seeded']['to_band_top'])}, to grid top "
                f"{len(c['seeded']['to_grid_top'])}"
            )
            if "side_equals_G_part" in c:
                line += (
                    f" | vs tight: unsplit {f(a['unsplit']['worst_tight'])} pair "
                    f"{f(a['pair']['worst_tight'])} side {f(a['side']['worst_tight'])} (shard "
                    f"{f(c['shard_worst_d'])}); side == G_part {c['side_equals_G_part']}"
                )
            line += f"; {c['wall_seconds']:.1f} s"
            lines.append(line)
            print(line, flush=True)
    lines.append(f"wall time {time.perf_counter() - t0:.1f} s")
    if args.model is not None or args.k_index is not None:
        return
    ge.write_outputs(
        f"q4_arrangements_shard{args.shard}of{args.nshards}",
        prov,
        {"cells": cells},
        lines,
    )


if __name__ == "__main__":
    main()
