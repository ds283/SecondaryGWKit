"""
`handover` prompt 22 §2.1, Q4: can the source grid's straddling pair end each piece in place of the
side samples at u -+ 2 sigma? Measured in prompt 19's own harness, before any production change
(``state/rules.md`` §1).

For each (model, k) of the shard: Part 4's T part's option (d), from ``te_common.T_inputs`` and
``te_common.T_part_d``, in the arrangement "side" (Part 4 as it ran) and "pair" (``side_samples``
removed from the samples and from K's stops); each consumer read at Part 4's off-node points of the
band against the tight reference, as ``T_part.read`` scores it. The "side" worst per cell is checked
against the shard of Part 4 (the control).

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q4_end_samples.py --shard i --nshards N

writes ``out/q4_end_samples_shard{i}of{N}.{json,txt}``; ``q4_summary.py`` applies the rule.
No Ray, no store, no lock.
"""

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

SCRIPT = Path(__file__).resolve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = te.provenance(SCRIPT)
    shards = te.load_p4_T()
    t0 = time.perf_counter()
    cells, lines = [], []
    for model in te.MODELS:
        if args.model is not None and args.model != model:
            continue
        M = te.p2.model_bundle(model)
        disc = te.discontinuities_z(te.p2.model_bundle("QCD") if model != "QCD" else M)
        for ik, k_inv in enumerate(te.p2.K_INV_MPC):
            if args.k_index is not None and ik != args.k_index:
                continue
            if (
                args.k_index is None
                and te.shard_of(model, ik, args.nshards) != args.shard
            ):
                continue
            tc = time.perf_counter()
            S = te.k_setup_T(M, k_inv)
            bps = S["bps"]
            inp = te.T_inputs(M, S)
            res = {}
            for arr in ("side", "pair"):
                r = te.T_part_d(M, S, bps, inp, arr)
                res[arr] = r
            shard = shards[(model, ik)]
            control = {
                q: res["side"]["worst"][q] == shard["worst"]["d"][q]
                for q in ("T", "dT")
            }
            rows = []
            for rs, rp in zip(res["side"]["rows"], res["pair"]["rows"]):
                assert rs["z_lo"] == rp["z_lo"] and rs["z_hi"] == rp["z_hi"]
                rows.append(
                    {
                        "z_lo": rs["z_lo"],
                        "z_hi": rs["z_hi"],
                        "dx": rs["dx"],
                        "where": te.location(rs["z_lo"], rs["z_hi"], disc),
                        "side": rs["d"],
                        "pair": rp["d"],
                        "pair_unrepresented": rp["unrepresented"],
                    }
                )
            cell = {
                "model": model,
                "k_index": ik,
                "k_inv_Mpc": k_inv,
                "junction_moved": inp["J5"]["moved"],
                "band_intervals": len(rows),
                "side_samples": len(res["side"]["d_samples"])
                - len(res["pair"]["d_samples"]),
                "d_failed": {a: res[a]["d_failed"] for a in res},
                "worst": {a: res[a]["worst"] for a in res},
                "pair_unrepresented_points": sum(
                    len(r["unrepresented"]) for r in res["pair"]["rows"]
                ),
                "part4_worst_d": shard["worst"]["d"],
                "control_equal": control,
                "rows": rows,
                "wall_seconds": time.perf_counter() - tc,
            }
            cells.append(cell)
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): {len(rows)} band intervals, "
                f"{cell['side_samples']} side samples; worst T side {res['side']['worst']['T']:.3e} "
                f"pair {res['pair']['worst']['T']:.3e}; dT/dz side {res['side']['worst']['dT']:.3e} "
                f"pair {res['pair']['worst']['dT']:.3e}; pair leaves "
                f"{cell['pair_unrepresented_points']} points with no piece; control (side = Part 4's shard) "
                f"T {control['T']} dT {control['dT']}; {cell['wall_seconds']:.1f} s"
            )
            lines.append(line)
            print(line, flush=True)
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    if args.model is not None or args.k_index is not None:
        return
    te.write_outputs(
        f"q4_end_samples_shard{args.shard}of{args.nshards}",
        prov,
        {"cells": cells, "wall_seconds": wall},
        lines,
    )


if __name__ == "__main__":
    main()
