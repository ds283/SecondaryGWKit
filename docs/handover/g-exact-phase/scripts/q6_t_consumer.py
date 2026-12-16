"""
`handover` prompt 23 §2.1 step 5 and §2.8, Q6 (b), (c) and Q12 for T (``state/rules.md`` §5, §7): on
prompt 22's Q2 cells (all 100), production's ``TkSourceFunctions`` against Part 4's T consumer in
prompt 22's arrangement (``te_common.T_part_d``, "side").

Per cell, in one process, as prompt 22's ``q123_reproduction.py`` builds them:

1. Part 4's inputs recomputed live (``te_common.k_setup_T``, ``T_inputs``) and ``T_part_d``;
2. production: ``TkWKBIntegration`` compute and store (``te_prod.tk_object``, "new" path), then
   ``TkSourceFunctions`` on it;
3. **Q6 (b):** at every off-node point of the band, production's T and dT/dz
   (``q123_reproduction.prod_consumer``) against ``consumer_d``: |dT|/env, |dT'|/(env omega), bar
   1e-9; and both against the tight reference, over the band and in its end intervals (Q12 (b));
4. **Q6 (c):** at the same points, ``phase.theta_mod_2pi``, ``dlnM_dz``, ``omega`` and ``M`` in
   ``float.hex``, for ``q6_t_compare.py`` to set before beside after; and in this tree whether
   ``T_WKB`` = M sin(theta) and ``dT_WKB_dz`` = M (dlnM_dz sin + omega cos) exactly;
5. **Q12 (a):** ``M``'s spline error at the log-midpoints of the stored samples of each piece, from
   the switch node down (prompt 22's ``m_spline_error.measure``, unchanged).

At the dispatch SHA (``--label before``) ``te_common`` is the dispatch's, and ``T_part_d`` splines
A; after, both production and ``T_part_d`` spline ln A (rules.md §0).

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_t_consumer.py --label before --shard i --nshards 5

writes ``out/q6_t_consumer_{label}_shard{i}of{N}.{json,txt}``. No Ray, no store, no lock.
"""

import argparse
import sys
import time
from math import cos, sin
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

te = ge.te
import te_prod as tp  # noqa: E402
import q123_reproduction as q22  # noqa: E402  (prompt 22's; prod_consumer only)
import m_spline_error as mse  # noqa: E402  (prompt 22's; measure only)

from ComputeTargets.exact_phase import (  # noqa: E402
    cached_exact_phase,
    clear_exact_phase_cache,
)

SCRIPT = Path(__file__).resolve()
BAR = 1.0e-9


def run_cell(M, ik, k_inv, disc):
    clear_exact_phase_cache()
    model = M["model"]
    S = te.k_setup_T(M, k_inv)
    kw, kx = te.p2.exit_times(M["cosmo"], M["units"], k_inv)[:2]
    bps = S["bps"]
    today = S["num"]["T"]["prod"]
    inp = te.T_inputs(M, S)
    part4 = te.T_part_d(M, S, bps, inp, "side")
    obj, wall = tp.tk_object(M, kx, today, "new")
    fns, _ = tp.tk_functions(M, kw, kx, today, obj)
    phase, reused = cached_exact_phase(model, kx, "Tk", model.z_sample)
    assert reused

    cd, ref = part4["consumer_d"], inp["ref"]
    rows, readings, exact_ok = [], [], True
    n_band = len(inp["band"])
    for i, ((zl, zh), pts) in enumerate(zip(inp["band"], inp["offs_band"])):
        for z in pts:
            T_r, Tp_r, env, om, *_ = part4["rep"].at(z)
            T_d, Tp_d = cd(z)
            T_p, Tp_p = q22.prod_consumer(fns, z)
            rv, rvp = ref[z]
            th = fns.phase.theta_mod_2pi(z)
            Mz, dl, omz = fns.M(z), fns.dlnM_dz(z), fns.omega(z)
            readings.append(
                [ge.hx(z), ge.hx(th), ge.hx(dl), ge.hx(omz), ge.hx(Mz), ge.hx(T_p)]
            )
            ok_T = fns.T_WKB(z) == Mz * sin(th)
            ok_dT = fns.dT_WKB_dz(z) == Mz * (dl * sin(th) + omz * cos(th))
            exact_ok = exact_ok and ok_T and ok_dT
            rows.append(
                {
                    "z": z,
                    "interval": i,
                    "end_interval": i in (0, n_band - 1),
                    "where": te.location(zl, zh, disc),
                    "T": abs(T_p - T_d) / env,
                    "dT": abs(Tp_p - Tp_d) / (env * om),
                    "ref_prod_T": abs(T_p - rv) / env,
                    "ref_prod_dT": abs(Tp_p - rvp) / (env * om),
                    "ref_d_T": abs(T_d - rv) / env,
                    "ref_d_dT": abs(Tp_d - rvp) / (env * om),
                    "ref_rep_T": abs(T_r - rv) / env,
                    "ref_rep_dT": abs(Tp_r - rvp) / (env * om),
                }
            )
    ms = mse.measure(model, obj, fns, phase, fns.crossover_z)

    def w(key, ends=False):
        rs = [r for r in rows if r["end_interval"]] if ends else rows
        r = max(rs, key=lambda r: r[key], default=None)
        return (
            None
            if r is None
            else {
                "value": r[key],
                "z": r["z"],
                "where": r["where"],
                "interval": r["interval"],
            }
        )

    return {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "points": len(rows),
        "band_intervals": n_band,
        "pieces": len(obj.pieces),
        "Q6b": {"T": w("T"), "dT": w("dT")},
        "ref": {
            key: {"band": w(key), "ends": w(key, ends=True)}
            for key in (
                "ref_prod_T",
                "ref_prod_dT",
                "ref_d_T",
                "ref_d_dT",
                "ref_rep_T",
                "ref_rep_dT",
            )
        },
        "exact_T_eq_M_sin": exact_ok,
        "readings_hex": readings,
        "m_spline": ms,
        "wall_compute_store": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("before", "after"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = ge.provenance(SCRIPT)
    prov["p22_scripts_sha256"] = {
        n: ge.sha256_of(ge.P22_SCRIPTS / n)
        for n in (
            "te_common.py",
            "te_prod.py",
            "q123_reproduction.py",
            "m_spline_error.py",
        )
    }
    t0 = time.perf_counter()
    cells, lines = [], []
    disc = te.discontinuities_z(te.p2.model_bundle("QCD"))
    for model in ge.MODELS:
        if args.model is not None and args.model != model:
            continue
        M = te.p2.model_bundle(model)
        for ik, k_inv in enumerate(te.p2.K_INV_MPC):
            if args.k_index is not None and ik != args.k_index:
                continue
            if (
                args.k_index is None
                and ge.shard_of(model, ik, args.nshards) != args.shard
            ):
                continue
            tc = time.perf_counter()
            # each model's own discontinuities (LambdaCDM declares none)
            c = run_cell(M, ik, k_inv, disc if model == "QCD" else [])
            c["model"] = model
            c["wall_seconds"] = time.perf_counter() - tc
            cells.append(c)
            r = c["ref"]
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): {c['points']} points, {c['pieces']} "
                f"pieces; Q6b prod vs consumer_d T {c['Q6b']['T']['value']:.2e} dT "
                f"{c['Q6b']['dT']['value']:.2e}; vs tight prod "
                f"{r['ref_prod_T']['band']['value']:.3e}/{r['ref_prod_dT']['band']['value']:.3e} "
                f"(ends {r['ref_prod_T']['ends']['value']:.3e}/"
                f"{r['ref_prod_dT']['ends']['value']:.3e}) d "
                f"{r['ref_d_T']['band']['value']:.3e}/{r['ref_d_dT']['band']['value']:.3e} rep "
                f"{r['ref_rep_T']['band']['value']:.3e}/{r['ref_rep_dT']['band']['value']:.3e}; "
                f"T = M sin exact {c['exact_T_eq_M_sin']}; M spline worst "
                f"{c['m_spline']['M_spline']:.3e} median {c['m_spline']['M_spline_median']:.3e} "
                f"(ln M beside {c['m_spline']['lnM_spline']:.3e}); {c['wall_seconds']:.1f} s"
            )
            lines.append(line)
            print(line, flush=True)
    lines.append(f"wall time {time.perf_counter() - t0:.1f} s")
    if args.model is not None or args.k_index is not None:
        return
    ge.write_outputs(
        f"q6_t_consumer_{args.label}_shard{args.shard}of{args.nshards}",
        prov,
        {"label": args.label, "cells": cells},
        lines,
    )


if __name__ == "__main__":
    main()
