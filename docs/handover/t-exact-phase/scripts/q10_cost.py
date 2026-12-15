"""
`handover` prompt 22, Q10: the cost of a T object (``state/rules.md`` §6).

For each cell of rules.md §6 (k indices 0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49, both models),
in one process: today's numerical T run (outside the timing), then three repetitions of

  * ``--path today`` (the dispatch SHA): the residual cache cleared, compute (its plain
    function) and ``store()`` (fake Ray), then ``TkSourceFunctions``;
  * ``--path new`` (after the change): the adapter's cache cleared, the same calls; and the
    sparse stop set: the solve through ``build_exact_phase(..., stops=...)`` with t_j, t_top and
    the side stops of the points in (t_j, t_top) only, then the same representation, with the
    largest change it makes to a stored T over the envelope (env = the stored M);

best of three (the repetition with the smallest compute + store + TkSourceFunctions).

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q10_cost.py --path today
    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q10_cost.py --path new

writes ``out/q10_cost_{path}.{json,txt}``. No Ray, no store, no lock.
"""

import argparse
import statistics
import sys
import time
from math import log1p
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402
import te_prod as tp  # noqa: E402

SCRIPT = Path(__file__).resolve()
CELLS = (0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49)
REPEATS = 3


def clear_caches(path):
    if path == "today":
        from ComputeTargets.phase_residual import clear_phase_residual_cache

        clear_phase_residual_cache()
    else:
        from ComputeTargets.exact_phase import clear_exact_phase_cache

        clear_exact_phase_cache()


def sparse_stops(phase):
    """t_j, t_top and u -+ sigma, u -+ 2 sigma of each declared point in (t_j, t_top), kept
    only where they lie in [t_j, t_top], as exact_phase.stop_set keeps them: on a moved junction
    u - 2 sigma lies below t_j (QCD k index 22)."""
    t_j = phase.junction.t_j
    t_top = phase.t_top
    so = phase.standoff
    out = {t_j, t_top}
    for u in phase.points:
        if t_j < u < t_top:
            for s in (-2.0, -1.0, 1.0, 2.0):
                if t_j <= u + s * so <= t_top:
                    out.add(u + s * so)
    return sorted(out)


def one(M, kw, kx, today, path, phase=None):
    clear_caches(path)
    obj, w_cs = tp.tk_object(M, kx, today, path, phase=phase)
    f, w_f = tp.tk_functions(M, kw, kx, today, obj)
    return obj, f, w_cs, w_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, choices=("today", "new"))
    args = ap.parse_args()
    prov = te.provenance(SCRIPT)
    lines, cells = [], []
    for model in te.MODELS:
        M = te.p2.model_bundle(model)
        for ik in CELLS:
            k_inv = te.p2.K_INV_MPC[ik]
            S = te.k_setup_T(M, k_inv)
            kw, kx = te.p2.exit_times(M["cosmo"], M["units"], k_inv)[:2]
            today = S["num"]["T"]["prod"]
            reps = []
            for _ in range(REPEATS):
                obj, f, w_cs, w_f = one(M, kw, kx, today, args.path)
                reps.append((w_cs + w_f, w_cs, w_f))
            best = min(reps)
            cell = {
                "model": model,
                "k_index": ik,
                "k_inv_Mpc": k_inv,
                "samples": len(obj.values),
                "repeats": reps,
                "best": {
                    "total": best[0],
                    "compute_store": best[1],
                    "functions": best[2],
                },
            }
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): {len(obj.values)} samples; best of "
                f"{REPEATS}: compute+store {best[1]:.3f} s, TkSourceFunctions {best[2]:.3f} s, "
                f"total {best[0]:.3f} s"
            )
            if args.path == "new":
                from ComputeTargets.exact_phase import build_exact_phase

                from ComputeTargets.exact_phase import cached_exact_phase

                # the fixed-stop-set solve the object just used, from the cache
                phase, reused = cached_exact_phase(
                    M["model"], kx, "Tk", M["model"].z_sample
                )
                assert reused
                stops = sparse_stops(phase)
                sreps = []
                for _ in range(REPEATS):
                    t0 = time.perf_counter()
                    sp = build_exact_phase(
                        M["model"], kx, "Tk", M["model"].z_sample, stops=stops
                    )
                    w_solve = time.perf_counter() - t0
                    o2, f2, w_cs2, w_f2 = one(M, kw, kx, today, "new", phase=sp)
                    sreps.append((w_solve + w_cs2 + w_f2, w_solve, w_cs2, w_f2))
                sbest = min(sreps)
                dT = max(
                    abs(a.T_WKB - b.T_WKB) / abs(a.M)
                    for a, b in zip(obj.values, o2.values)
                )
                cell["sparse"] = {
                    "stops": len(stops),
                    "fixed_stops": len(phase.stops),
                    "repeats": sreps,
                    "best": {
                        "total": sbest[0],
                        "solve": sbest[1],
                        "compute_store": sbest[2],
                        "functions": sbest[3],
                    },
                    "max_dT_over_env": dT,
                }
                line += (
                    f" | sparse stop set ({len(stops)} stops against {len(phase.stops)}): "
                    f"total {sbest[0]:.3f} s, largest |dT|/env {dT:.3e}"
                )
            cells.append(cell)
            lines.append(line)
            print(line, flush=True)
    for model in te.MODELS:
        mc = [c for c in cells if c["model"] == model]
        for key in ("compute_store", "functions", "total"):
            vs = [c["best"][key] for c in mc]
            lines.append(
                f"{model} {key}: median {statistics.median(vs):.3f} s, range "
                f"{min(vs):.3f}..{max(vs):.3f} s over {len(vs)} cells"
            )
        if args.path == "new":
            vs = [c["sparse"]["best"]["total"] for c in mc]
            ds = [c["sparse"]["max_dT_over_env"] for c in mc]
            lines.append(
                f"{model} sparse total: median {statistics.median(vs):.3f} s, range "
                f"{min(vs):.3f}..{max(vs):.3f} s; largest |dT|/env {max(ds):.3e}"
            )
    te.write_outputs(f"q10_cost_{args.path}", prov, {"cells": cells}, lines)


if __name__ == "__main__":
    main()
