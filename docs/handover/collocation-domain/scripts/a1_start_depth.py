"""
Prompt 17, addendum 1 (2026-12-14, after the review): how much starting the K_c solve deeper inside
the horizon helps.

Prompt 17's Part 2 started the solve at z_e3 and z_e2. On QCD its failures and its disagreements
between settings all arose in the top segment: the piece from the start down to the first break
point below it, which is short whenever a break point falls just below the start. This script
starts the solve at z_en for n = 3, 4, 5, 6 and 7 (k/(aH) = e^n) and otherwise repeats Part 2's
solve unchanged: the same models, k, partition (split at the break points, one interval per decade
of x, halved to at most 6 levels), degrees, tolerances and acceptance test, through
``p2_backgrounds.segments_for`` and ``kc_solver.solve_segments``.

Per (model, k, sector, start) cell it records:
- x at the start, the number of segments, and the top segment's span 2 (x_bp - x_top), with x_bp
  the x of the first break point below the start (x = k cs_tau for T, k tau for G; the phase
  crossed is close to x's change there, so the span is close to 2 omega L);
- per (degree, tolerance): the number of intervals not accepted, the segments they lie in (0 is
  the top segment), the largest condition number among accepted intervals, overall and in the top
  segment, and R(start -> z) at the first break point below the start and at z = 0.1;
- self-convergence: the largest |difference| in R(start -> z = 0.1) over the pairs of settings
  in which no interval failed.

R is anchored at the start, which is the same z for every setting of a cell. Prompt 17's Part 2
anchored it at T's stop; the two anchors differ only by R's value at the stop, which the
comparison between settings at a fixed start does not need.

The readings are counts and maxima. They were not fixed in advance: the orchestrator's scratch
probes of the same question (e3-e6, degree 24) came first, and are why this was asked.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/a1_start_depth.py

No Ray, no store, no lock. Nothing here changes production.
"""

import sys
import time
from math import expm1, log1p
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cd_common as cd  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = cd.launch_provenance(
    SCRIPT,
    imports=("p2_backgrounds.py", "kc_solver.py", "ep_common.py", "s04_Kc.py"),
)

STARTS = (3, 4, 5, 6, 7)
DEGREES = (24, 32)
SETTINGS = tuple((d, t) for d in DEGREES for t in cd.TOLS)
SPAN_BINS = (0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 300.0, float("inf"))
COND_ILL = 1.0e6
RULE_THRESHOLDS = (100.0, 150.0)


def skey(d, t):
    return f"{d}:{t:g}"


def run_cell(M, k_inv, n, sector):
    from CosmologyConcepts import wavenumber
    from CosmologyConcepts.wavenumber import _solve_horizon_exit

    model, cosmo, units = M["model"], M["cosmo"], M["units"]
    kw = wavenumber(store_id=1, k_inv_Mpc=k_inv, units=units)
    k = kw.k
    z_top = float(_solve_horizon_exit(cosmo, kw, float(n)))
    segs, bps = p2.segments_for(
        model, cosmo, sector, k, M["z_bot"], z_top, M["standoff"]
    )
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau

    def x_of_t(t):
        return k * float(xs(expm1(t)))

    t_top = log1p(z_top)
    x_top = x_of_t(t_top)
    top = len(segs) - 1  # segments ascend in t; the last is the top segment
    t_seg_lo = segs[top][0]
    has_bp = len(segs) > 1
    x_bp = x_of_t(t_seg_lo) if has_bp else None
    span = 2.0 * (x_bp - x_top) if has_bp else None
    t_bot = log1p(0.1)

    solves = {}
    for d, tol in SETTINGS:
        t0 = time.perf_counter()
        ivs, attempts, q_evals = kc.solve_segments(model, sector, k, segs, tol, d)
        wall = time.perf_counter() - t0
        seg_of = []
        for iv in ivs:
            for j, (ta, tb, _, _) in enumerate(segs):
                if ta - 1e-14 <= iv.ta and iv.tb <= tb + 1e-14:
                    seg_of.append(j)
                    break
            else:
                seg_of.append(-1)
        failed = [(iv, j) for iv, j in zip(ivs, seg_of) if iv.failed]
        acc = [(iv, j) for iv, j in zip(ivs, seg_of) if not iv.failed]
        cond_all = max((iv.cond for iv, _ in acc), default=None)
        cond_top = max((iv.cond for iv, j in acc if j == top), default=None)
        rec = {
            "intervals": len(ivs),
            "attempts": attempts,
            "q_evaluations": q_evals,
            "wall": wall,
            "failed": len(failed),
            "failed_segments_from_top": sorted(set(top - j for _, j in failed)),
            "failed_x": (
                [
                    min(x_of_t(iv.tb) for iv, _ in failed),
                    max(x_of_t(iv.ta) for iv, _ in failed),
                ]
                if failed
                else None
            ),
            "max_cond_accepted": cond_all,
            "max_cond_accepted_top": cond_top,
            "R_bp": None,
            "R_bot": None,
        }
        if not failed:
            sol = kc.Solution(ivs)
            R_top = sol.state(t_top)[3]
            rec["R_bot"] = R_top - sol.state(t_bot)[3]
            if has_bp:
                rec["R_bp"] = R_top - sol.state(t_seg_lo, "lo")[3]
        solves[skey(d, tol)] = rec

    good = [s for s in solves if solves[s]["failed"] == 0]
    worst_bot, worst_bp, worst_pair = 0.0, 0.0, None
    for i, a in enumerate(good):
        for b in good[i + 1 :]:
            db = abs(solves[a]["R_bot"] - solves[b]["R_bot"])
            if db > worst_bot:
                worst_bot, worst_pair = db, f"{a} vs {b}"
            if has_bp:
                worst_bp = max(worst_bp, abs(solves[a]["R_bp"] - solves[b]["R_bp"]))
    return {
        "model": M["name"],
        "k_inv_Mpc": k_inv,
        "start": n,
        "sector": sector,
        "z_top": z_top,
        "x_top": x_top,
        "n_segments": len(segs),
        "break_points_u": [float(u) for u in bps],
        "x_bp_first": x_bp,
        "top_span": span,
        "solves": solves,
        "settings_solved": len(good),
        "selfconv_R_bot": worst_bot if len(good) > 1 else None,
        "selfconv_R_bp": worst_bp if (len(good) > 1 and has_bp) else None,
        "selfconv_pair": worst_pair,
    }


def fmt(v, f=".2e"):
    return "—" if v is None else format(v, f)


def cell_line(c):
    parts = [
        f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} start=e{c['start']}: "
        f"z_top={c['z_top']:.6e} x_top={c['x_top']:.4f} segments {c['n_segments']} "
        f"top-segment span {fmt(c['top_span'], '.2f')} (x_bp {fmt(c['x_bp_first'], '.4f')})"
    ]
    for s, r in c["solves"].items():
        fx = (
            f" failed {r['failed']} in x {r['failed_x'][0]:.2f}..{r['failed_x'][1]:.2f}"
            f" (segments from top {r['failed_segments_from_top']})"
            if r["failed"]
            else " failed 0"
        )
        parts.append(
            f"    {s}: intervals {r['intervals']} ({r['attempts']} attempts){fx}; max cond accepted "
            f"{fmt(r['max_cond_accepted'], '.1e')} (top segment {fmt(r['max_cond_accepted_top'], '.1e')}); "
            f"R(start->bp) {fmt(r['R_bp'], '+.15e')} R(start->0.1) {fmt(r['R_bot'], '+.15e')}"
        )
    parts.append(
        f"    selfconv over {c['settings_solved']} solved settings: |dR| at z=0.1 {fmt(c['selfconv_R_bot'])} "
        f"({c['selfconv_pair'] or '—'}), at the first break point {fmt(c['selfconv_R_bp'])}"
    )
    return parts


def tables(cells):
    L = [
        "# Addendum 1: the start depth",
        "",
        "Written by `a1_start_depth.py`; per-cell lines in `a1_start_depth.txt`. A cell is (model, $k$, sector, start);",
        "each is solved at four settings (degree 24 or 32, tolerance 1e-10 or 1e-11). A cell *fails* at a setting if any",
        "interval is not accepted. Self-convergence is the largest $|\\Delta R|$ at $z = 0.1$, $R$ anchored at the start,",
        "between settings that solved; a cell needs at least two.",
        "",
        "## Failures and self-convergence, by start",
        "",
        "| model | sector | start | $k$ failing at 24:1e-10 | at 24:1e-11 | at any setting | failures outside the top segment | cells with an accepted interval of cond $> 10^6$ | worst accepted cond | worst self-convergence at $z = 0.1$ (rad) | its $k$ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in p2.MODELS:
        for sector in ("T", "G"):
            for n in STARTS:
                cs = [
                    c
                    for c in cells
                    if c["model"] == model and c["sector"] == sector and c["start"] == n
                ]
                f1 = sum(1 for c in cs if c["solves"]["24:1e-10"]["failed"])
                f2 = sum(1 for c in cs if c["solves"]["24:1e-11"]["failed"])
                fa = sum(
                    1 for c in cs if any(r["failed"] for r in c["solves"].values())
                )
                fo = sum(
                    1
                    for c in cs
                    if any(
                        any(j > 0 for j in r["failed_segments_from_top"])
                        for r in c["solves"].values()
                    )
                )
                ill = sum(
                    1
                    for c in cs
                    if any(
                        (r["max_cond_accepted"] or 0) > COND_ILL
                        for r in c["solves"].values()
                    )
                )
                wc = max(
                    (
                        r["max_cond_accepted"]
                        for c in cs
                        for r in c["solves"].values()
                        if r["max_cond_accepted"] is not None
                    ),
                    default=None,
                )
                sc = [
                    (c["selfconv_R_bot"], c["k_inv_Mpc"])
                    for c in cs
                    if c["selfconv_R_bot"] is not None
                ]
                ws, wk = max(sc) if sc else (None, None)
                L.append(
                    f"| {model} | {sector} | e{n} | {f1} | {f2} | {fa} | {fo} | {ill} | {fmt(wc, '.0e')} | "
                    f"{fmt(ws, '.1e')} | {fmt(wk, '.3e')} |"
                )
    L += [
        "",
        "## The top segment's span against failure (all starts pooled)",
        "",
        "The span is $2(x_{\\rm bp} - x_{\\rm top})$, the first break point below the start. Cells with no break point below",
        "the start have no top-segment limit and are counted separately. Each entry: cells failing at the setting / cells.",
        "",
        "| model | sector | span (rad) | 24:1e-10 | 24:1e-11 | 32:1e-10 | 32:1e-11 | worst self-convergence at $z = 0.1$ among cells solved at two or more settings |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model in p2.MODELS:
        for sector in ("T", "G"):
            cs = [c for c in cells if c["model"] == model and c["sector"] == sector]
            rows = [(None, None, [c for c in cs if c["top_span"] is None])]
            for lo, hi in zip(SPAN_BINS, SPAN_BINS[1:]):
                rows.append(
                    (
                        lo,
                        hi,
                        [
                            c
                            for c in cs
                            if c["top_span"] is not None and lo <= c["top_span"] < hi
                        ],
                    )
                )
            for lo, hi, rs in rows:
                if not rs:
                    continue
                lab = "no break point below" if lo is None else f"[{lo:g}, {hi:g})"
                ent = [
                    f"{sum(1 for c in rs if c['solves'][skey(d, t)]['failed'])}/{len(rs)}"
                    for d, t in SETTINGS
                ]
                sc = [
                    c["selfconv_R_bot"] for c in rs if c["selfconv_R_bot"] is not None
                ]
                L.append(
                    f"| {model} | {sector} | {lab} | "
                    + " | ".join(ent)
                    + f" | {fmt(max(sc) if sc else None, '.1e')} |"
                )
    L += [
        "",
        "## A per-$k$ domain rule, applied to these cells",
        "",
        "The rule: a $k$ whose top segment spans less than a threshold is set aside (in production its start would move",
        "below that break point). The table counts the $k$ set aside and reads the rest. **The $k$ set aside are not",
        "solved from below their break point here;** this reads only the cells already above.",
        "",
        "| model | sector | start | threshold (rad) | $k$ set aside | of the rest: failing at any setting | worst self-convergence at $z = 0.1$ (rad) | worst accepted cond |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model in p2.MODELS:
        for sector in ("T", "G"):
            for n in STARTS:
                for thr in RULE_THRESHOLDS:
                    cs = [
                        c
                        for c in cells
                        if c["model"] == model
                        and c["sector"] == sector
                        and c["start"] == n
                    ]
                    rest = [
                        c for c in cs if c["top_span"] is None or c["top_span"] >= thr
                    ]
                    fa = sum(
                        1
                        for c in rest
                        if any(r["failed"] for r in c["solves"].values())
                    )
                    sc = [
                        c["selfconv_R_bot"]
                        for c in rest
                        if c["selfconv_R_bot"] is not None
                    ]
                    wc = [
                        r["max_cond_accepted"]
                        for c in rest
                        for r in c["solves"].values()
                        if r["max_cond_accepted"] is not None
                    ]
                    L.append(
                        f"| {model} | {sector} | e{n} | {thr:g} | {len(cs) - len(rest)} | {fa} | "
                        f"{fmt(max(sc) if sc else None, '.1e')} | {fmt(max(wc) if wc else None, '.0e')} |"
                    )
    return L


def main():
    t_start = time.perf_counter()
    cells = []
    for name in p2.MODELS:
        M = p2.model_bundle(name)
        for n in STARTS:
            t0 = time.perf_counter()
            for k_inv in p2.K_INV_MPC:
                for sector in ("T", "G"):
                    cells.append(run_cell(M, k_inv, n, sector))
            print(f"{name} e{n}: {time.perf_counter() - t0:.1f} s", flush=True)
    wall = time.perf_counter() - t_start
    lines = []
    for c in cells:
        lines += cell_line(c)
    lines.append(f"wall time {wall:.1f} s")
    cd.write_text("a1_start_depth.txt", lines, PROV)
    cd.write_json(
        "a1_start_depth.json",
        {
            "starts": STARTS,
            "settings": [skey(d, t) for d, t in SETTINGS],
            "k_inv_Mpc": p2.K_INV_MPC,
            "cells": cells,
            "wall_seconds": wall,
        },
        PROV,
    )
    cd.write_text("a1_tables.md", tables(cells), PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
