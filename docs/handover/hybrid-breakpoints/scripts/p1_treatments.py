"""
Prompt 19, Part 1 (§2.3): R1, R2 and R3 at every declared break point in K's band, on every QCD
(k, sector, n) it affects, against production's numerical T and G (terms.md §1, §3).

**The harness is the only reader of the declaration.** Per k it calls
``ComputeTargets.BackgroundModel._cosmology_break_points(cosmology, z_lo, z_hi, kind=...)`` for
both kinds, asserts that kind ``all`` is the list prompt 18's ``k_setup`` read, and hands the
points (in t) to the solver functions of ``bp_rep`` and the copies as a list. Which cells are
affected is computed from them: a point u with t_j < u < t(numerical stop) is in K's band; one with
t(z_e6) < u <= t_j is in K_c's part of the check window (recorded).

Per affected cell, at the eight settings:
- **R1**: K from the junction to z_e2, crossing every point by prompt 18's variant "c" restart; the
  representation re-matched at every point between the stop and z_e6;
- **R2**: K from the junction up to the lowest point in K's band, u_low; K_c on
  [u_low + standoff, t(z_e2)] (prompt 17's partition) above it; re-matched at every point. Where an
  interval is not accepted or the stricter test fails, R2 is unavailable, with the span and the
  failing intervals; for those cells the same K_c with its top at z_e1 is recorded beside it, once;
- **R3**: production's numerical T (G) re-run with its stop-search window begun at
  min(z_e3, z(u_low - standoff)), so the stop falls below the point; K from the junction to the new
  stop (none if the stop is below the junction); re-matched at every point below.
The readings of terms.md §3: the numerical check at production's and the tight level, the
re-matched constants, the ripple, and the cost (K_c, R2's upper K_c and K apart; wall best of
three at degree 24, one at 32, as prompt 18).

Run one of N shards over QCD's 50 k (writes out/p1_treatments_shard{i}of{N}.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p1_treatments.py --shard i --nshards N
Re-run one cell (prints its lines, which carry no wall time; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p1_treatments.py \
        --k 2.1637e+08 --sector T --n 5

No Ray, no store, no lock. Nothing here changes production.
"""

import argparse
import sys
import time
from math import expm1, log1p
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

import numpy as np  # noqa: E402

import bp_rep as br  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(
    SCRIPT,
    imports=(
        "bp_rep.py",
        "p2_hybrid.py",
        "hybrid.py",
        "p2_backgrounds.py",
        "kc_solver.py",
        "s03_K.py",
        "ep_common.py",
        "s04_Kc.py",
        "cd_common.py",
    ),
)

MODEL = "QCD"
NS = (4, 5, 6)
REPS = 3
RIPPLE_KC_POINTS = 400
TREATMENTS = ("R1", "R2", "R3")


def best_of(fn, reps):
    best, out = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


# ------------------------------------------------------------------------------------------
# the declaration, read by the harness only
# ------------------------------------------------------------------------------------------


def declared(M):
    """Both kinds of declared point on the model's range, in t, from the cosmology."""
    from ComputeTargets.BackgroundModel import (
        BREAK_POINT_ALL,
        BREAK_POINT_DISCONTINUITY,
        _cosmology_break_points,
    )

    cosmo = M["cosmo"]
    allk = [
        float(u)
        for u in _cosmology_break_points(
            cosmo, M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL
        )
    ]
    disc = [
        float(u)
        for u in _cosmology_break_points(
            cosmo, M["z_bot"], M["z_hi"], kind=BREAK_POINT_DISCONTINUITY
        )
    ]
    return allk, disc


# ------------------------------------------------------------------------------------------
# production's numerical T and G with the stop window begun lower (R3), without Ray
# ------------------------------------------------------------------------------------------


def numeric_run_window(M, kx, sector, atol, rtol, begin_cap):
    """
    ``p2_hybrid.numeric_run`` line for line, with one change: the stop-search window begins at
    min(z_e3, z_init, begin_cap) instead of min(z_e3, z_init). With begin_cap >= z_e3 it is
    ``numeric_run`` itself.
    """
    from ComputeTargets.GkNumericIntegration import RHS as G_RHS
    from ComputeTargets.GkNumericIntegration import GkNumericIntegration
    from ComputeTargets.TkNumericIntegration import RHS as T_RHS
    from ComputeTargets.TkNumericIntegration import TkNumericIntegration
    from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
    from ComputeTargets.WKB_Tk import Tk_omegaEff_sq
    from Quadrature.integrators.numeric_with_phase_cut import numeric_with_phase_cut

    grid = M["grid"]
    if sector == "T":
        zs = grid.truncate(kx.z_exit_suph_e5, keep="lower").truncate(
            0.85 * kx.z_exit_subh_e6, keep="higher-include"
        )
        v0, d0, RHS, om, kind = (
            1.0,
            0.0,
            T_RHS,
            Tk_omegaEff_sq,
            TkNumericIntegration.BREAK_POINT_KIND,
        )
    else:
        zs = grid.truncate(kx.z_exit, keep="lower").truncate(
            0.85 * kx.z_exit_subh_e6, keep="higher-include"
        )
        v0, d0, RHS, om, kind = (
            0.0,
            1.0,
            G_RHS,
            Gk_omegaEff_sq,
            GkNumericIntegration.BREAK_POINT_KIND,
        )
    z_init = zs.max
    begin = kx.z_exit_subh_e3
    if begin > z_init.z:
        begin = z_init.z
    if begin > begin_cap:
        begin = begin_cap
    t0 = time.perf_counter()
    out = numeric_with_phase_cut._function(
        p2._Proxy(M["model"]),
        kx,
        z_init,
        zs,
        initial_value=v0,
        initial_deriv=d0,
        RHS=RHS,
        omega_sq=om,
        atol=atol,
        rtol=rtol,
        delta_logz=None,
        mode="stop",
        stop_search_window_z_begin=begin,
        stop_search_window_z_end=kx.z_exit_subh_e6,
        task_label="p19",
        object_label=f"{sector}k(z)",
        warn_unresolved_osc=False,
        break_point_kind=kind,
    )
    wall = time.perf_counter() - t0
    n = len(out["value_sample"])
    return {
        "z_init": float(z_init.z),
        "z_stop": float(kx.z_exit - out["stop_deltaz_subh"]),
        "v": float(out["stop_value"]),
        "vp": float(out["stop_deriv"]),
        "z": [float(zs[i].z) for i in range(n)],
        "val": [float(v) for v in out["value_sample"]],
        "der": [float(v) for v in out["deriv_sample"]],
        "nfev": int(out["data"].compute_steps),
        "wall": wall,
        "begin": float(begin),
    }


# ------------------------------------------------------------------------------------------
# the numerical check of a representation
# ------------------------------------------------------------------------------------------


def check(bg, src, num, sector, bps, so, z_e6, rematch=True):
    """
    Prompt 18's numerical check (terms.md §2 of prompt 18), with the representation re-matched at
    every point of ``bps`` between the stop and z_e6: at production's and the tight level, each
    matched at its own stop; against 10x the numerical solution's own error.
    """
    out = {}
    t_e6 = log1p(z_e6)
    for lev, lev_next in (("prod", "tight"), ("tight", "tightest")):
        nr = num[lev]
        rep = br.Rep(
            bg, src, nr["z_stop"], nr["v"], nr["vp"], bps, so, t_e6, rematch=rematch
        )
        zl = [(i, z) for i, z in enumerate(nr["z"]) if z_e6 <= z <= nr["z_stop"]]
        env, worst, zw, rows = {}, 0.0, None, []
        for i, z in zl:
            T, Tp, e, om, dlnM, ph = rep.at(z)
            env[z] = e
            err = abs(T - nr["val"][i]) / e
            rows.append(err)
            if err > worst:
                worst, zw = err, z
        e_num, z_num, cnt = p2h.num_error(
            {sector: num}, sector, lev, lev_next, z_e6, nr["z_stop"], lambda z: env[z]
        )
        a0 = rep.anchor_check()
        out[lev] = {
            "B": rep.pieces[0].B,
            "delta": rep.pieces[0].delta,
            "z_stop": nr["z_stop"],
            "samples": len(zl),
            "worst": worst,
            "z_worst": zw,
            "num_error": e_num,
            "ratio": worst / e_num if e_num > 0 else None,
            "anchor_residual": (a0[0] - nr["v"], a0[1] - nr["vp"]),
            "failed": rep.failed,
            "rematches": rep.rematches,
        }
    return out


# ------------------------------------------------------------------------------------------
# one affected cell
# ------------------------------------------------------------------------------------------


def run_cell(M, S, sector, n, bps, disc, num_cache, verbose=False):
    model, so = M["model"], M["standoff"]
    k, F, kx = S["k"], S["F"], S["kx"]
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    bg = br.Bg(model, sector, k)
    t_bot = log1p(M["z_bot"])
    J = p2h.junction(M, S, sector, n)
    t_j = J["t_j"]
    num = S["num"][sector]
    t_stop = log1p(num["prod"]["z_stop"])
    z_e6 = F["z_e"]["e6"]
    t_e6 = log1p(z_e6)
    t_e2 = log1p(F["z_e"]["e2"])
    t_e1 = log1p(F["z_e"]["e1"])
    band = [u for u in bps if t_j < u < t_stop]
    kcwin = [u for u in bps if t_e6 < u <= t_j]
    u_low = min(band)
    segs, _ = p2h.own_segments(model, sector, k, t_bot, t_j, bps, so)

    def x_of(t):
        return k * float(xs(expm1(t)))

    cell = {
        "model": M["name"],
        "k_inv_Mpc": F["k_inv"],
        "sector": sector,
        "n": n,
        "junction": J,
        "band": [
            {
                "u": u,
                "z": expm1(u),
                "kind": "discontinuity" if u in disc else "kink",
                "x": x_of(u),
                "span_to_stop_rad": 2.0 * (x_of(u) - x_of(t_stop)),
                "span_to_junction_rad": 2.0 * (x_of(t_j) - x_of(u)),
            }
            for u in band
        ],
        "kc_window": [
            {"u": u, "z": expm1(u), "kind": "discontinuity" if u in disc else "kink"}
            for u in kcwin
        ],
        "t_stop": t_stop,
        "settings": {},
    }
    # K_c below the junction, at its four settings (shared by the three treatments)
    kc_res = {}
    for d in (24, 32):
        for tc in (1.0e-10, 1.0e-11):
            reps = REPS if d == 24 else 1
            res, wall = best_of(
                lambda: hy.solve_kc(model, sector, k, segs, tc, d), reps
            )
            ivs, att, qe, log_ = res
            kc_res[(d, tc)] = {
                "sol": kc.Solution(ivs),
                "summary": {
                    "intervals": len(ivs),
                    "failed": sum(1 for v in ivs if v.failed),
                    "q_evals": qe,
                    "wall": wall,
                    "strict": hy.strict_test(ivs, log_),
                },
            }
    # R2's upper K_c, at the four K_c settings; and, where z_e2 fails, z_e1 beside it once
    up_res = {}
    for d in (24, 32):
        for tc in (1.0e-10, 1.0e-11):
            reps = REPS if d == 24 else 1
            (sol_u, summ), wall = best_of(
                lambda: br.solve_upper(
                    model, sector, k, u_low + so, t_e2, bps, so, tc, d
                ),
                reps,
            )
            summ["wall"] = wall
            up_res[(d, tc)] = {"sol": sol_u, "summary": summ}
    r2_available = all(v["summary"]["available"] for v in up_res.values())
    cell["R2_available"] = r2_available
    cell["R2_upper"] = {f"{d}:{tc:g}": v["summary"] for (d, tc), v in up_res.items()}
    cell["R2_upper_e1"] = None
    if not r2_available:
        e1 = {}
        for d in (24, 32):
            for tc in (1.0e-10, 1.0e-11):
                _, summ = br.solve_upper(
                    model, sector, k, u_low + so, t_e1, bps, so, tc, d
                )
                e1[f"{d}:{tc:g}"] = summ
        cell["R2_upper_e1"] = e1
    # R3's numerical solution, the stop window begun below u_low (cached by its begin)
    begin_cap = expm1(u_low - so)
    # R3 needs the stop below the point and the window's end, z_e6, below that: a point K's band
    # holds below z_e6 (a junction moved below one) leaves R3 no window
    r3_defined = begin_cap > z_e6
    key = (sector, begin_cap)
    r3_error = None
    if r3_defined and key not in num_cache:
        try:
            num_cache[key] = {
                lab: numeric_run_window(M, kx, sector, atol, rtol, begin_cap)
                for lab, atol, rtol in p2h.NUM_LEVELS[sector]
            }
        except RuntimeError as exc:
            num_cache[key] = str(exc)
    if r3_defined and isinstance(num_cache[key], str):
        r3_defined, r3_error = False, num_cache[key]
    num3 = num_cache[key] if r3_defined else None
    t_stop3 = log1p(num3["prod"]["z_stop"]) if r3_defined else None
    # R3's cost on the numerical side, from the geometry
    grid_z = sorted(M["z_nodes"], reverse=True)

    def interval_at(z):
        for a, b in zip(grid_z[:-1], grid_z[1:]):
            if a >= z > b:
                return a, b
        return None

    def dx_interval(z):
        iv = interval_at(z)
        return None if iv is None else x_of(log1p(iv[1])) - x_of(log1p(iv[0]))

    cell["R3"] = None
    if r3_defined:
        cell["R3"] = {
            "begin": num3["prod"]["begin"],
            "z_stop_new": num3["prod"]["z_stop"],
            "z_stop_today": num["prod"]["z_stop"],
            "x_stop_new": x_of(t_stop3),
            "x_stop_today": x_of(t_stop),
            "dx_interval_today": dx_interval(num["prod"]["z_stop"]),
            "dx_interval_new": dx_interval(num3["prod"]["z_stop"]),
            "extra_samples": sum(
                1 for z in grid_z if num3["prod"]["z_stop"] < z <= num["prod"]["z_stop"]
            ),
            "stop_below_junction": t_stop3 <= t_j,
            "nfev": {lab: num3[lab]["nfev"] for lab in num3},
        }
    cell["R3_defined"] = r3_defined
    cell["R3_error"] = r3_error
    # the K stops: every sample of both levels, every stop, for all three treatments
    samp = set()
    for nn in (num, num3) if r3_defined else (num,):
        for lev in ("prod", "tight"):
            nr = nn[lev]
            samp |= {log1p(z) for z in nr["z"] if z_e6 <= z <= nr["z_stop"]}
            samp.add(log1p(nr["z_stop"]))
    samp = sorted(samp)
    for st in bc.SETTINGS:
        d, tc, tk = st
        reps = REPS if d == 24 else 1
        kr = kc_res[(d, tc)]
        sol = kr["sol"]
        iv_j, y_j, p_j, R_j = sol.state(t_j)
        assert iv_j.tb == t_j
        res = {"kc": kr["summary"]}
        for treat in TREATMENTS:
            if treat == "R3" and not r3_defined:
                res["R3"] = None
                continue
            if treat == "R1":
                t_top, upper, t_up, nn = t_e2, None, None, num
            elif treat == "R2":
                t_top = u_low - so
                upper = up_res[(d, tc)]["sol"]
                t_up, nn = u_low + so, num
            else:
                # K up to the higher of the two levels' stops (each level is matched at its own)
                t_top = max(log1p(num3[lev]["z_stop"]) for lev in ("prod", "tight"))
                upper, t_up, nn = None, None, num3
            K, Kcost, Kwall = None, None, None
            if t_top > t_j:
                segsK, _ = hy.k_segments(t_j, t_top, bps, so)
                stops = sorted(
                    set(hy.stop_t(t, segsK) for t in samp if t_j < t <= t_top)
                )
                args = (model, sector, k, t_j, y_j, p_j, R_j, t_top, bps, so, tk)
                K = hy.run_K(*args, stops=stops, restart="continuous")
                Kcost, Kwall = best_of(
                    lambda: hy.run_K(*args, record_steps=False, restart="continuous"),
                    reps,
                )
            src = br.Src(t_j, K, sol, upper=upper, t_up=t_up)
            avail = treat != "R2" or up_res[(d, tc)]["summary"]["failed"] == 0
            chk = (
                check(bg, src, nn, sector, bps, so, z_e6)
                if avail and (K is None or K["status"] == "ok")
                else None
            )
            # the ripple between the point and the stop
            rip = None
            if treat == "R1" and K is not None:
                ref_state = None
                if up_res[(d, tc)]["summary"]["failed"] == 0:
                    usol = up_res[(d, tc)]["sol"]

                    def ref_state(t, _u=usol):
                        return _u.state(t)[1:]

                rip = br.ripple_fits(
                    model, sector, k, K["steps"], u_low + so, t_stop, ref_state
                )
                # the admixture the jump at u_low predicts: (dy, d(p/2alpha)) of the continued
                # solution against the upper non-oscillatory one, at u_low + standoff
                if ref_state is not None:
                    yc, pc, _ = K["states"][u_low + so]
                    yn, pn, _ = ref_state(u_low + so)
                    a = hy.reading(model, sector, k, u_low + so, yc, pc, 0.0)["alpha"]
                    rip["predicted"] = float(np.hypot(yc - yn, (pc - pn) / (2.0 * a)))
            elif treat == "R2" and avail:
                usol = up_res[(d, tc)]["sol"]
                ts = np.linspace(u_low + so, t_stop, RIPPLE_KC_POINTS)
                stps = [(t,) + tuple(usol.state(t)[1:]) for t in ts]
                rip = br.ripple_fits(model, sector, k, stps, u_low + so, t_stop)
            res[treat] = {
                "check": chk,
                "ripple": rip,
                "K": (
                    None
                    if K is None
                    else {
                        "status": K["status"],
                        "steps": Kcost["nsteps"],
                        "q_evals": Kcost["q_evals"],
                        "wall": Kwall,
                        "crossed": K["crossed"],
                    }
                ),
                "upper": (
                    {
                        "q_evals": up_res[(d, tc)]["summary"]["q_evals"],
                        "wall": up_res[(d, tc)]["summary"]["wall"],
                    }
                    if treat == "R2"
                    else None
                ),
            }
        cell["settings"][bc.skey(st)] = res
    return cell


# ------------------------------------------------------------------------------------------
# lines
# ------------------------------------------------------------------------------------------


def fmt(v, f=".2e"):
    return "—" if v is None else format(v, f)


def cell_lines(c):
    J = c["junction"]
    key = f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} n={c['n']}"
    band = " ".join(
        f"[z={b['z']:.4e} {b['kind']} x={b['x']:.2f} 2(x_bp-x_stop)={b['span_to_stop_rad']:.1f}]"
        for b in c["band"]
    )
    kcw = " ".join(f"[z={b['z']:.4e} {b['kind']}]" for b in c["kc_window"]) or "—"
    up = c["R2_upper"]["24:1e-11"]
    r3 = c["R3"]
    out = [
        f"{key}: z_j={J['z_j']:.6e} moved {J['moved']} | K's band {band} | K_c's window {kcw} | "
        f"R2 available {c['R2_available']} (24:1e-11: {up['intervals']} iv {up['failed']} failed, strict {up['strict']['holds']}, "
        f"maxcond {fmt(up['strict']['max_cond_accepted'], '.1e')}, span {up['span_rad']:.1f} rad) | "
        + (
            f"R3 stop {r3['z_stop_today']:.6e} -> {r3['z_stop_new']:.6e} (x {r3['x_stop_today']:.2f} -> {r3['x_stop_new']:.2f}; "
            f"dx/interval {fmt(r3['dx_interval_today'], '.3f')} -> {fmt(r3['dx_interval_new'], '.3f')}; +{r3['extra_samples']} samples; "
            f"below junction {r3['stop_below_junction']})"
            if r3
            else (
                f"R3 failed ({c['R3_error']})"
                if c["R3_error"]
                else "R3 not defined (the point is below z_e6, the stop window's end)"
            )
        )
    ]
    if c["R2_upper_e1"]:
        e1 = c["R2_upper_e1"]
        out.append(
            "    R2 with its top at z_e1: "
            + " ".join(
                f"[{kk}: {v['failed']} failed strict {v['strict']['holds']} available {v['available']} span {v['span_rad']:.1f}]"
                for kk, v in e1.items()
            )
        )
    for sk, v in c["settings"].items():
        parts = []
        for treat in TREATMENTS:
            r = v[treat]
            ch = None if r is None else r["check"]
            if ch is None:
                parts.append(f"{treat}: —")
                continue
            p, t = ch["prod"], ch["tight"]
            rms = " ".join(
                f"(z={m['z']:.4e} Bratio {m['B_ratio']:+.3e} ddelta {m['delta_diff']:+.2e} 1/2dH/H {m['H_jump_half']:+.3e} "
                f"da {m['alpha_jump']:+.2e} d(p/2a) {m['p_over_2alpha_jump']:+.2e})"
                for m in p["rematches"]
            )
            rp = r["ripple"]
            rps = (
                "—"
                if rp is None
                else f"rip y {fmt(rp.get('y'))} dlnM/scale {fmt(rp.get('dlnM'))} dlnM/omega {fmt(rp.get('dlnM_over_omega'))} vsR2 y {fmt(rp.get('diff_y'))} dlnM {fmt(rp.get('diff_dlnM'))} pred {fmt(rp.get('predicted'))} cyc {fmt(rp.get('cycles'), '.3g')}"
            )
            parts.append(
                f"{treat}: prod worst {p['worst']:.3e} own {p['num_error']:.2e} ratio {fmt(p['ratio'], '.3g')} | "
                f"tight worst {t['worst']:.3e} own {t['num_error']:.2e} ratio {fmt(t['ratio'], '.3g')} | n={p['samples']} | {rps} | {rms}"
            )
        out.append(f"    {sk}:")
        out.extend(f"        {pp}" for pp in parts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--n", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    filtered = any(v is not None for v in (args.k, args.sector, args.n))
    tag = "" if args.nshards == 1 else f"_shard{args.shard}of{args.nshards}"
    t_start = time.perf_counter()
    M = p2.model_bundle(MODEL)
    lines, cells, census = [], [], []
    for ik, k_inv in enumerate(p2.K_INV_MPC):
        if args.k is not None and abs(k_inv / args.k - 1.0) > 1e-3:
            continue
        if ik % args.nshards != args.shard:
            continue
        S = p2h.k_setup(M, k_inv)
        S["F"]["k_inv"] = k_inv
        bps, disc = declared(M)
        assert bps == S["bps"], "kind 'all' is not the list k_setup read"
        num_cache = {}
        for sector in ("T", "G"):
            if args.sector is not None and args.sector != sector:
                continue
            t_stop = log1p(S["num"][sector]["prod"]["z_stop"])
            t_e6 = log1p(S["F"]["z_e"]["e6"])
            for n in NS:
                if args.n is not None and args.n != n:
                    continue
                J = p2h.junction(M, S, sector, n)
                band = [u for u in bps if J["t_j"] < u < t_stop]
                kcwin = [u for u in bps if t_e6 < u <= J["t_j"]]
                census.append(
                    {
                        "k_inv_Mpc": k_inv,
                        "sector": sector,
                        "n": n,
                        "band_z": [expm1(u) for u in band],
                        "band_kind": [
                            "discontinuity" if u in disc else "kink" for u in band
                        ],
                        "kc_window_z": [expm1(u) for u in kcwin],
                        "kc_window_kind": [
                            "discontinuity" if u in disc else "kink" for u in kcwin
                        ],
                        "moved": J["moved"],
                    }
                )
                if not band:
                    continue
                c = run_cell(M, S, sector, n, bps, disc, num_cache)
                ls = cell_lines(c)
                lines.extend(ls)
                cells.append(c)
                if filtered:
                    print("\n".join(ls), flush=True)
        if not filtered:
            print(
                f"k={k_inv:.4e} done, {time.perf_counter() - t_start:.1f} s", flush=True
            )
    if filtered:
        return
    wall = time.perf_counter() - t_start
    lines.append(f"wall time {wall:.1f} s")
    bc.write_json(
        f"p1_treatments{tag}.json",
        {
            "shard": [args.shard, args.nshards],
            "settings": [bc.skey(s) for s in bc.SETTINGS],
            "census": census,
            "cells": cells,
            "wall_seconds": wall,
        },
        PROV,
    )
    bc.write_text(f"p1_treatments{tag}.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
