"""
`handover` prompt 21, §2.8: the cost (Q6) and the cache's footprint (Q7), to ``state/rules.md`` §5.

Per cell (all 200 at n = 5, sharded as ``production_comparison.py``), best of three wall times:
* the adapter's ``build_exact_phase``, with the problem's calls by method;
* production's ``cached_phase_residual`` for the same (model, k, sector), built fresh
  (``clear_phase_residual_cache`` before each), on the model's grid as ``p2.production_rho``
  passes it, with its ``total_evaluations`` (``CumulativeTable.evaluations``).
Both sides run in the same process, one after the other per cell, under the same load.

``--extras`` measures, on QCD and LambdaCDM at C1's and C2's k: one short integration's cost
(wall, best of three, and problem calls) to an off-stop t in K's band, halfway between two
stops; and the bytes one cache entry holds (``tracemalloc``, over the entries
``cached_exact_phase`` builds for both models at 10 k in both sectors, as ``phase_residual``
measured its own tables).

Run:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/cost.py \
        --shard 0 --nshards 5
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/cost.py --extras
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/cost.py \
        --summary --nshards 5

No Ray, no store, no lock.
"""

import argparse
import gc
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ea_common as ea  # noqa: E402

from Collocation.kummer_ivp import integrate_kummer  # noqa: E402
from Collocation.problem import CountingProblem  # noqa: E402
from ComputeTargets.phase_residual import (  # noqa: E402
    cached_phase_residual,
    clear_phase_residual_cache,
)

SCRIPT = Path(__file__).resolve()
N = 5
REPS = 3
#: prompt 19's ratios (design §2, P2): adapter over production, problem calls and wall
P19 = {
    "LambdaCDM T": (0.67, 1.54),
    "LambdaCDM G": (0.097, 0.154),
    "QCD T": (0.92, 1.63),
    "QCD G": (0.74, 1.08),
}


def adapter_cost(M, kx, sector):
    best, ph = float("inf"), None
    for _ in range(REPS):
        ph = None
        gc.collect()
        t0 = time.perf_counter()
        ph = ea.xp.build_exact_phase(M["model"], kx, ea.SECT[sector], M["z_nodes"])
        best = min(best, time.perf_counter() - t0)
    calls = dict(ph.problem_calls)
    return ph, {"wall": best, "calls": calls, "calls_total": sum(calls.values())}


def residual_cost(M, k, sector):
    best, tab = float("inf"), None
    for _ in range(REPS):
        clear_phase_residual_cache()
        tab = None
        gc.collect()
        t0 = time.perf_counter()
        tab, reused = cached_phase_residual(
            M["model"], k, M["z_nodes"], ea.SECT[sector]
        )
        best = min(best, time.perf_counter() - t0)
        assert not reused
    clear_phase_residual_cache()
    return {"wall": best, "evaluations": int(tab.evaluations), "nodes": int(len(tab))}


def run_shard(args):
    prov = ea.provenance(SCRIPT)
    rows, lines = [], []
    t_start = time.perf_counter()
    for mi, m in enumerate(ea.MODELS):
        M = None
        for ik in range(len(ea.p2.K_INV_MPC)):
            if (mi * 50 + ik) % args.nshards != args.shard:
                continue
            if M is None:
                M = ea.p2.model_bundle(m)
            k_inv = ea.p2.K_INV_MPC[ik]
            kw, kx, _ = ea.p2.exit_times(M["cosmo"], M["units"], k_inv)
            for s in ("T", "G"):
                ph, a = adapter_cost(M, kx, s)
                r = residual_cost(M, kw.k, s)
                row = {
                    "model": m,
                    "k_index": ik,
                    "k_inv_Mpc": k_inv,
                    "sector": s,
                    "adapter": a,
                    "residual": r,
                    "ratio_calls": a["calls_total"] / r["evaluations"],
                    "ratio_q_rest": a["calls"]["q_rest"] / r["evaluations"],
                    "ratio_wall": a["wall"] / r["wall"],
                    "moved": ph.junction.moved,
                    "kc_intervals": len(ph.kc.intervals),
                    "K_steps": ph.K.nsteps,
                    "stops": len(ph.stops),
                }
                rows.append(row)
                lines.append(
                    f"{m:9s} {s} k={k_inv:.4e}: adapter {a['wall']:.3f} s, "
                    f"{a['calls_total']} calls ({a['calls']['q_rest']} q_rest) | residual "
                    f"{r['wall']:.3f} s, {r['evaluations']} evaluations | ratios calls "
                    f"{row['ratio_calls']:.3f} wall {row['ratio_wall']:.3f}"
                )
                print(lines[-1], flush=True)
    lines.append(f"wall {time.perf_counter() - t_start:.0f} s")
    ea.write_outputs(
        args.out,
        f"cost_shard{args.shard}of{args.nshards}",
        prov,
        {"shard": args.shard, "nshards": args.nshards, "reps": REPS, "rows": rows},
        lines,
    )


def short_integration(ph):
    """One short integration to the midpoint of two stops in K's band, as ``_short`` makes it."""
    st = [s for s in ph.stops if s > ph.junction.t_j]
    i = len(st) // 2
    s0, t = st[i], 0.5 * (st[i] + st[i + 1])
    best = float("inf")
    for _ in range(REPS):
        t0 = time.perf_counter()
        ph.read_t(t)
        best = min(best, time.perf_counter() - t0)
    cp = CountingProblem(ph.problem)
    res = integrate_kummer(
        cp,
        s0,
        ph.states[s0],
        t,
        points=ph.points,
        standoff=ph.standoff,
        tol=ph.settings["k_tol"],
    )
    assert res.states[t] == ph.state_t(t)
    return {
        "t": t,
        "wall": best,
        "calls": dict(cp.calls),
        "steps": res.nsteps,
        "build_calls_total": sum(ph.problem_calls.values()),
    }


def extras(args):
    prov = ea.provenance(SCRIPT)
    lines, out = [], {"short": [], "footprint": {}}
    bundles = {m: ea.p2.model_bundle(m) for m in ea.MODELS}
    for m in ea.MODELS:
        M = bundles[m]
        for ik in (22, 47):
            kw, kx, _ = ea.p2.exit_times(M["cosmo"], M["units"], ea.p2.K_INV_MPC[ik])
            for s in ("T", "G"):
                ph = ea.xp.build_exact_phase(M["model"], kx, ea.SECT[s], M["z_nodes"])
                r = short_integration(ph)
                r.update({"model": m, "k_inv_Mpc": ea.p2.K_INV_MPC[ik], "sector": s})
                out["short"].append(r)
                lines.append(
                    f"short integration {m:9s} {s} k={ea.p2.K_INV_MPC[ik]:.4e}: "
                    f"{r['wall'] * 1e3:.2f} ms, {sum(r['calls'].values())} calls, "
                    f"{r['steps']} steps (the build: {r['build_calls_total']} calls)"
                )
                print(lines[-1], flush=True)
    # the footprint: ten k (every fifth) in both sectors on both models, through the cache
    kis = list(range(0, 50, 5))
    setups = {
        m: [
            ea.p2.exit_times(
                bundles[m]["cosmo"], bundles[m]["units"], ea.p2.K_INV_MPC[i]
            )[1]
            for i in kis
        ]
        for m in ea.MODELS
    }
    ea.xp.clear_exact_phase_cache()
    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    for m in ea.MODELS:
        M = bundles[m]
        for i, kx in enumerate(setups[m]):
            for s in ("Tk", "Gk"):
                ea.xp.cached_exact_phase(M["model"], kx, s, M["z_nodes"], store_id=None)
    gc.collect()
    after = tracemalloc.get_traced_memory()[0]
    n = ea.xp.exact_phase_cache_size()
    ea.xp.clear_exact_phase_cache()
    gc.collect()
    released = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    per = (after - before) / n
    per_released = (after - released) / n
    out["footprint"] = {
        "entries": n,
        "bytes_held": after - before,
        "bytes_per_entry": per,
        "bytes_released_per_entry": per_released,
    }
    lines.append("")
    lines.append(
        f"cache footprint: {n} entries (both models, 10 k, both sectors) hold "
        f"{(after - before) / 1e6:.2f} MB, {per / 1e6:.3f} MB per entry; clearing the cache "
        f"releases {per_released / 1e6:.3f} MB per entry"
    )
    print(lines[-1], flush=True)
    ea.write_outputs(args.out, "cost_extras", prov, out, lines)


def summarise(args):
    prov = ea.provenance(SCRIPT)
    out = Path(args.out)
    rows, sp = [], {}
    for i in range(args.nshards):
        body = json.loads((out / f"cost_shard{i}of{args.nshards}.json").read_text())
        rows += body["rows"]
        sp[i] = body["provenance"]
    lines = [
        f"{len(rows)} cells, best of {REPS} each side. Ratios are adapter over production's "
        "residual. Prompt 19 counted one 'Q evaluation' per rates call (one per K right-hand "
        "side or Jacobian, one per K_c node and centre); the package counts every method call "
        "(alpha_lead, dln_alpha_lead, q_rest, y_guess, friction), so the call counts are not the "
        "same unit as prompt 19's. q_rest calls alone are given as well.",
        "",
        "model sector | calls ratio median [min, max] | q_rest ratio median | wall ratio median "
        "[min, max] | prompt 19 calls, wall | adapter wall median, total | residual wall "
        "median, total",
    ]
    table = {}
    for m in ea.MODELS:
        for s in ("T", "G"):
            sub = [r for r in rows if r["model"] == m and r["sector"] == s]
            rc = [r["ratio_calls"] for r in sub]
            rq = [r["ratio_q_rest"] for r in sub]
            rw = [r["ratio_wall"] for r in sub]
            aw = [r["adapter"]["wall"] for r in sub]
            pw = [r["residual"]["wall"] for r in sub]
            key = f"{m} {s}"
            table[key] = {
                "cells": len(sub),
                "calls": (statistics.median(rc), min(rc), max(rc)),
                "q_rest": (statistics.median(rq), min(rq), max(rq)),
                "wall": (statistics.median(rw), min(rw), max(rw)),
                "adapter_wall": (statistics.median(aw), sum(aw)),
                "residual_wall": (statistics.median(pw), sum(pw)),
                "p19": P19[key],
            }
            t = table[key]
            lines.append(
                f"{key:11s} | {t['calls'][0]:.3f} [{t['calls'][1]:.3f}, {t['calls'][2]:.3f}] | "
                f"{t['q_rest'][0]:.3f} | {t['wall'][0]:.3f} [{t['wall'][1]:.3f}, "
                f"{t['wall'][2]:.3f}] | {P19[key][0]}, {P19[key][1]} | "
                f"{t['adapter_wall'][0]:.3f} s, {t['adapter_wall'][1]:.1f} s | "
                f"{t['residual_wall'][0]:.3f} s, {t['residual_wall'][1]:.1f} s"
            )
    # the same cells against prompt 19's own counts (the JSON at the reference setting): its Q
    # evaluations (K's plus K_c's, one per rates call) and wall, over this run's residual; and the
    # adapter's q_rest calls, wall and K steps over prompt 19's (K's steps without the reading stops)
    cells = ea.load_p19_cells()
    lines.append("")
    lines.append(
        "against prompt 19's own figures for the same cells (its JSON at 24:1e-11): its Q "
        "evaluations and wall over this run's residual (median), then the adapter's q_rest calls, "
        "wall and K steps over prompt 19's (median [min, max]; prompt 19's K steps are its run "
        "without the reading stops):"
    )
    against = {}
    for m in ea.MODELS:
        for s in ("T", "G"):
            sub = [r for r in rows if r["model"] == m and r["sector"] == s]
            v = {
                "p19_q": [],
                "p19_wall": [],
                "q": [],
                "wall": [],
                "steps": [],
                "steps_rr": [],
            }
            for r in sub:
                j = cells[(m, r["k_index"], s, N)]["settings"][ea.REF]
                qe = j["K"]["q_evals"] + j["kc"]["q_evals"]
                wa = j["K"]["wall"] + j["kc"]["wall"]
                v["p19_q"].append(qe / r["residual"]["evaluations"])
                v["p19_wall"].append(wa / r["residual"]["wall"])
                v["q"].append(r["adapter"]["calls"]["q_rest"] / qe)
                v["wall"].append(r["adapter"]["wall"] / wa)
                v["steps"].append(r["K_steps"] / j["K"]["steps"])
                v["steps_rr"].append(r["K_steps"] / j["K"]["steps_readings_run"])
            st = {q: (statistics.median(x), min(x), max(x)) for q, x in v.items()}
            against[f"{m} {s}"] = st
            lines.append(
                f"  {m:9s} {s}: prompt 19 over residual Q {st['p19_q'][0]:.3f}, wall "
                f"{st['p19_wall'][0]:.3f} | adapter over prompt 19: q_rest "
                f"{st['q'][0]:.3f} [{st['q'][1]:.3f}, {st['q'][2]:.3f}], wall "
                f"{st['wall'][0]:.3f} [{st['wall'][1]:.3f}, {st['wall'][2]:.3f}], K steps "
                f"{st['steps'][0]:.3f} [{st['steps'][1]:.3f}, {st['steps'][2]:.3f}] (over "
                f"its run with its reading stops {st['steps_rr'][0]:.3f} "
                f"[{st['steps_rr'][1]:.3f}, {st['steps_rr'][2]:.3f}])"
            )
    aw = sum(r["adapter"]["wall"] for r in rows)
    pw = sum(r["residual"]["wall"] for r in rows)
    lines.append("")
    lines.append(
        f"all 200 cells: adapter {aw:.1f} s, residual {pw:.1f} s, ratio of totals {aw / pw:.3f}"
    )
    print("\n".join(lines))
    ea.write_outputs(
        out,
        "cost_summary",
        prov,
        {"shards": sp, "table": table, "against_p19": against},
        lines,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=5)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--out", default=str(ea.OUT))
    args = ap.parse_args()
    if args.summary:
        summarise(args)
    elif args.extras:
        extras(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
