"""
`handover` prompt 21, §2.8: the production comparison (Q2-Q4), all 200 cells at n = 5, to
``state/rules.md`` §4.

The adapter as production will call it (its own operators, its own stop set, short integrations
to off-stop points), read at each cell's reading points and compared with prompt 19's JSON at the
reference setting by rules.md §1's formulas, with the same cell's and point's difference between
the JSON's two settings beside it. The structural facts are compared exactly; a difference is a
stop. No numerical run is made: the points that need one come from the JSON's z.

Run one shard (cells with (model_index * 50 + k_index) % nshards == shard):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/production_comparison.py \
        --shard 0 --nshards 5
Summarise the shards (writes out/production_comparison_summary.{json,txt}):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/production_comparison.py \
        --summary --nshards 5
One cell, printed only:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/production_comparison.py \
        --model QCD --k 2.1637e8 --sector T

No Ray, no store, no lock.
"""

import argparse
import json
import sys
import time
from math import expm1, log1p
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ea_common as ea  # noqa: E402
import numpy as np  # noqa: E402

SCRIPT = Path(__file__).resolve()
N = 5


def ulps(a, b):
    """How many representable doubles lie between a and b (signed, b - a)."""
    if a == b:
        return 0
    n = 0
    x = a
    step = np.inf if b > a else -np.inf
    while x != b and n < 64:
        x = float(np.nextafter(x, step))
        n += 1
    return n if b > a else -n


def reading_points(M, kx, ph, jc):
    """rules.md §4: the cell's points' t and side, rebuilt (or from the JSON's z)."""
    so = M["standoff"]
    t_bot = log1p(M["z_bot"])
    bps = ea.declared_points(M)
    t_e2 = log1p(kx.z_exit_subh_e2)
    jr = jc["settings"][ea.REF]["reads"]
    pts = {}
    for nm in jc["points"]:
        if nm in ("stop", "num_stop", "num_stop_tight"):
            t, sd, src = log1p(jr[nm]["z"]), None, "json z"
        elif nm == "junction":
            t, sd, src = ph.junction.t_j, None, "rebuilt"
        elif nm == "e3":
            t, sd, src = log1p(kx.z_exit_subh_e3), None, "rebuilt"
        elif nm == "e2":
            t, sd, src = t_e2, None, "rebuilt"
        elif nm.startswith("bp"):
            t, sd, src = bps[int(nm[2:])] - so, "lo", "rebuilt"
        elif nm == "z_eq":
            t = log1p(float(M["cosmo"].z_matter_radiation_equality))
            sd, src = None, "rebuilt"
        elif nm == "z=0.1":
            t, sd, src = t_bot, None, "rebuilt"
        else:
            raise SystemExit(f"STOP: unknown reading point {nm!r}")
        if t > ph.junction.t_j:
            t = ea.gap_move(t, ph.points, so)
        pts[nm] = (t, sd, src)
    return pts


def structural(M, S, sector, ph, jc):
    """rules.md §4's structural facts; returns a list of differences (a stop if not empty)."""
    model, so = M["model"], M["standoff"]
    t_bot = log1p(M["z_bot"])
    J = ph.junction
    jj = jc["junction"]
    kcj = jc["settings"][ea.REF]["kc"]
    d = []
    if ea.hx(J.t_j) != ea.hx(jj["t_j"]):
        d.append(("t_j", J.t_j, jj["t_j"]))
    if J.moved != jj["moved"]:
        d.append(("moved", J.moved, jj["moved"]))
    if list(ph.crossed) != list(jc["crossed_u"]):
        d.append(("crossed", list(ph.crossed), jc["crossed_u"]))
    segs, _ = ea.p2h.own_segments(model, sector, S["k"], t_bot, J.t_j, S["bps"], so)
    hsegs = [(a, b, n0) for a, b, n0, _ in segs]
    if [tuple(s) for s in ph.kc_segments] != hsegs:
        d.append(("kc.segments", ph.kc_segments, hsegs))
    ivs, att, _, _ = ea.hy.solve_kc(model, sector, S["k"], segs, 1.0e-11, 24)
    h_ivs = [(iv.ta, iv.tb, iv.depth) for iv in ivs]
    a_ivs = [(iv.t_a, iv.t_b, iv.depth) for iv in ph.kc.intervals]
    if a_ivs != h_ivs:
        d.append(("kc.intervals (live harness)", len(a_ivs), len(h_ivs)))
    if len(ph.kc.attempts) != att:
        d.append(("kc.attempts (live harness)", len(ph.kc.attempts), att))
    if len(a_ivs) != kcj["intervals"]:
        d.append(("kc.intervals (JSON)", len(a_ivs), kcj["intervals"]))
    if len(ph.kc.attempts) != kcj["attempts"]:
        d.append(("kc.attempts (JSON)", len(ph.kc.attempts), kcj["attempts"]))
    if ph.kc.failed or kcj["failed"] != 0:
        d.append(("every interval accepted", ph.kc.failed, kcj["failed"]))
    if not (ph.kc.strict.holds and kcj["strict"]["holds"]):
        d.append(("strict test", ph.kc.strict.holds, kcj["strict"]["holds"]))
    if not ph.passed:
        d.append(("passed", ph.passed, True))
    return d


def compare_cell(M, S, sector, jc):
    t0 = time.perf_counter()
    ph = ea.xp.build_exact_phase(M["model"], S["kx"], ea.SECT[sector], M["z_nodes"])
    wall = time.perf_counter() - t0
    sdiff = structural(M, S, sector, ph, jc)
    pts = reading_points(M, S["kx"], ph, jc)
    jr = jc["settings"][ea.REF]["reads"]
    ja = jc["settings"][ea.ALT]["reads"]
    reads = {}
    for nm, (t, sd, src) in pts.items():
        h = jr[nm]
        if h is None:
            reads[nm] = None
            continue
        r = ph.read_t(t, sd)
        a = ea.adapter_read_dict(r)
        dd = ea.diffs(a, h)
        alt = ja.get(nm)
        sc = ea.diffs(alt, h) if alt is not None else None
        reads[nm] = {
            "t": t,
            "side": sd,
            "source": src,
            "t_ulps_vs_json_z": ulps(log1p(h["z"]), t),
            "z_same_hex": ea.hx(r.z) == ea.hx(h["z"]),
            "diff": dd,
            "self_convergence": sc,
            "stop": t in ph.states,
            "from": (
                "K_c"
                if t <= ph.junction.t_j
                else ("K stop" if t in ph.states else "short integration")
            ),
        }
    return ph, wall, sdiff, reads


def cells_of_shard(cells, shard, nshards, flt):
    out = []
    for mi, m in enumerate(ea.MODELS):
        for ik in range(len(ea.p2.K_INV_MPC)):
            if flt is None and (mi * 50 + ik) % nshards != shard:
                continue
            for s in ("T", "G"):
                if flt is not None:
                    fm, fk, fs = flt
                    if fm not in (None, m) or fs not in (None, s):
                        continue
                    if fk is not None and abs(ea.p2.K_INV_MPC[ik] / fk - 1.0) > 1e-3:
                        continue
                out.append((m, ik, s, cells[(m, ik, s, N)]))
    return out


def run_shard(args):
    prov = ea.provenance(SCRIPT)
    cells = ea.load_p19_cells()
    flt = None
    if any(v is not None for v in (args.model, args.k, args.sector)):
        flt = (args.model, args.k, args.sector)
    todo = cells_of_shard(cells, args.shard, args.nshards, flt)
    t_start = time.perf_counter()
    bundles, setups = {}, {}
    results, lines, stops = [], [], []
    for m, ik, s, jc in todo:
        if m not in bundles:
            bundles[m] = ea.p2.model_bundle(m)
        M = bundles[m]
        k_inv = ea.p2.K_INV_MPC[ik]
        if (m, ik) not in setups:
            kw, kx, _ = ea.p2.exit_times(M["cosmo"], M["units"], k_inv)
            setups[(m, ik)] = {"kx": kx, "k": kw.k, "bps": ea.declared_points(M)}
        S = setups[(m, ik)]
        ph, wall, sdiff, reads = compare_cell(M, S, s, jc)
        worst = {q: [0.0, None] for q in ea.BARS}
        for nm, r in reads.items():
            if r is None:
                continue
            for q, v in r["diff"].items():
                if v > worst[q][0]:
                    worst[q] = [v, nm]
        over = [
            (q, v[0], v[1]) for q, v in worst.items() if not v[0] <= ea.BARS[q]
        ]  # NaN is over
        rec = {
            "model": m,
            "k_index": ik,
            "k_inv_Mpc": k_inv,
            "sector": s,
            "moved": ph.junction.moved,
            "crossed": list(ph.crossed),
            "structural_differences": sdiff,
            "kc_segments": len(ph.kc_segments),
            "kc_intervals": len(ph.kc.intervals),
            "kc_attempts": len(ph.kc.attempts),
            "stops": len(ph.stops),
            "K_steps": ph.K.nsteps,
            "problem_calls": dict(ph.problem_calls),
            "build_wall": wall,
            "worst": worst,
            "over_bar": over,
            "reads": reads,
        }
        results.append(rec)
        if sdiff or over:
            stops.append((m, k_inv, s, sdiff, over))
        lines.append(
            f"{m:9s} {s} k={k_inv:.4e} moved {str(ph.junction.moved):5s} "
            f"segs {len(ph.kc_segments)} ivs {len(ph.kc.intervals):3d} "
            f"stops {len(ph.stops):4d} K {ph.K.nsteps:6d} wall {wall:6.2f}s | "
            + " ".join(f"{q} {v[0]:.2e} ({v[1]})" for q, v in worst.items())
            + (f" | STRUCTURAL {sdiff!r}" if sdiff else "")
            + (f" | OVER BAR {over!r}" if over else "")
        )
        print(lines[-1], flush=True)
    lines.append("")
    lines.append(
        f"{len(results)} cells; structural differences in "
        f"{sum(1 for r in results if r['structural_differences'])}; readings over a bar in "
        f"{sum(1 for r in results if r['over_bar'])}; wall {time.perf_counter() - t_start:.0f} s"
    )
    print(lines[-1], flush=True)
    if flt is not None:
        return
    ea.write_outputs(
        args.out,
        f"production_comparison_shard{args.shard}of{args.nshards}",
        prov,
        {"shard": args.shard, "nshards": args.nshards, "cells": results},
        lines,
    )


def summarise(args):
    prov = ea.provenance(SCRIPT)
    out = Path(args.out)
    cells, shard_prov = [], {}
    for i in range(args.nshards):
        body = json.loads(
            (out / f"production_comparison_shard{i}of{args.nshards}.json").read_text()
        )
        shard_prov[i] = body["provenance"]
        cells += body["cells"]
    keys = {(c["model"], c["k_index"], c["sector"]) for c in cells}
    lines = [
        f"{len(cells)} cells ({len(keys)} distinct) at n = {N}, from {args.nshards} shards; "
        "shards' script and exact_phase.py SHA-256: "
        + ", ".join(
            sorted(
                {
                    f"{p['script_sha256'][:12]}/{p['exact_phase_sha256'][:12]}"
                    for p in shard_prov.values()
                }
            )
        ),
        "",
    ]
    nstruct = sum(1 for c in cells if c["structural_differences"])
    nover = sum(1 for c in cells if c["over_bar"])
    nreads = sum(1 for c in cells for r in c["reads"].values() if r is not None)
    nnull = sum(1 for c in cells for r in c["reads"].values() if r is None)
    lines.append(
        f"structural facts identical in {len(cells) - nstruct} of {len(cells)} cells; "
        f"readings within every bar in {len(cells) - nover} of {len(cells)} cells "
        f"({nreads} readings compared, {nnull} points the JSON does not read)"
    )
    moved = [c for c in cells if c["moved"]]
    crossed = [c for c in cells if c["crossed"]]
    lines.append(
        f"moved junctions: {len(moved)} cells ("
        + ", ".join(
            f"{c['model']} {c['sector']} {c['k_inv_Mpc']:.3e}"
            for c in sorted(moved, key=lambda c: (c["sector"], c["k_inv_Mpc"]))
        )
        + f"); cells in which K crosses a point: {len(crossed)}"
    )
    # the t of the rebuilt points against the JSON's own z, re-mapped
    tdev = {}
    for c in cells:
        for nm, r in c["reads"].items():
            if r is None:
                continue
            key = "json z" if r["source"] == "json z" else nm
            key = "bp" if key.startswith("bp") else key
            tdev.setdefault(key, []).append(abs(r["t_ulps_vs_json_z"]))
    lines.append(
        "the points' t against log1p of the JSON's z, in ulps (worst): "
        + ", ".join(f"{k} {max(v)}" for k, v in sorted(tdev.items()))
    )
    lines.append("")
    lines.append(
        "worst value per model and sector (rules.md §1), with its cell and point, and that "
        "cell's and point's self-convergence (24:1e-11 against 32:1e-10) beside it:"
    )
    table = {}
    for m in ea.MODELS:
        for s in ("T", "G"):
            sub = [c for c in cells if c["model"] == m and c["sector"] == s]
            row = {}
            for q in ea.BARS:
                best = (0.0, None, None, None)
                for c in sub:
                    for nm, r in c["reads"].items():
                        if r is None:
                            continue
                        v = r["diff"][q]
                        if v > best[0] or best[1] is None:
                            sc = r["self_convergence"]
                            best = (v, c["k_inv_Mpc"], nm, sc[q] if sc else None)
                row[q] = best
            table[f"{m} {s}"] = row
            lines.append(
                f"  {m:9s} {s}: "
                + "; ".join(
                    f"{q} {v[0]:.2e} (k {v[1]:.4e}, {v[2]}; self-conv "
                    + (f"{v[3]:.1e}" if v[3] is not None else "n/a")
                    + f"; bar {ea.BARS[q]:.0e})"
                    for q, v in row.items()
                )
            )
    worst_all = {q: max(t[q][0] for t in table.values()) for q in ea.BARS}
    lines.append("")
    lines.append(
        "worst over all 200 cells: "
        + ", ".join(
            f"{q} {v:.2e} ({ea.BARS[q] / v:.0f}x below the bar)" if v > 0 else f"{q} 0"
            for q, v in worst_all.items()
        )
    )
    # stops against off-stop points (short integrations), and the moved cells' worst
    for lab, sel in (
        ("from K_c (at or below t_j)", lambda r: r["from"] == "K_c"),
        ("at a K stop", lambda r: r["from"] == "K stop"),
        ("by a short integration", lambda r: r["from"] == "short integration"),
    ):
        w = {q: 0.0 for q in ea.BARS}
        cnt = 0
        for c in cells:
            for r in c["reads"].values():
                if r is None or not sel(r):
                    continue
                cnt += 1
                for q in ea.BARS:
                    w[q] = max(w[q], r["diff"][q])
        lines.append(
            f"  readings {lab} ({cnt}): "
            + ", ".join(f"{q} {v:.2e}" for q, v in w.items())
        )
    w = {q: 0.0 for q in ea.BARS}
    for c in moved:
        for r in c["reads"].values():
            if r is not None:
                for q in ea.BARS:
                    w[q] = max(w[q], r["diff"][q])
    lines.append(
        f"  the {len(moved)} moved-junction cells: "
        + ", ".join(f"{q} {v:.2e}" for q, v in w.items())
    )
    ivd = [
        (c["model"], c["sector"], c["k_inv_Mpc"], c["structural_differences"])
        for c in cells
        if c["structural_differences"]
    ]
    if ivd:
        lines.append("")
        lines.append("STRUCTURAL DIFFERENCES:")
        lines += [f"  {x!r}" for x in ivd]
    print("\n".join(lines))
    ea.write_outputs(
        out,
        "production_comparison_summary",
        prov,
        {
            "shards": shard_prov,
            "cells": len(cells),
            "structural_differences": ivd,
            "over_bar": [
                (c["model"], c["sector"], c["k_inv_Mpc"], c["over_bar"])
                for c in cells
                if c["over_bar"]
            ],
            "worst": table,
            "worst_all": worst_all,
        },
        lines,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=5)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--out", default=str(ea.OUT))
    args = ap.parse_args()
    if args.summary:
        summarise(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
