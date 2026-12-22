"""
handover prompt 28a, Part A (§1): one (model, k) cell -- the hand-over on production's models with
the exact phase's domain top raised. `state/terms.md` §A holds the definitions this file
implements; nothing here is judged.

**The successor of prompt 28's `d28_prod.py`**, which it **imports** unchanged (a record,
SHA-256 fba1a651..., checked at import by `d28a_common.check_d28_records`): its route (prompt 17's
models through `p2_backgrounds`, every production object driven as `te_prod.py` drives it), its
three levels and their dense replicas, its envelope, and its readings (a) `readings_a_b`'s f,
(b) its numerical T, (c) `readings_c`'s representation, `k_steps`, `kc_spread`,
`admixture_at`, `k_error`, `wkb_object`, `numeric_object` and `quad_source`. What is new here:

1. **The tops** (§1.2): `TOP_EFOLDS` in {2, 1, 0}, set in this process only (`d28a_common.
   top_efolds`). At each: `cached_exact_phase` (production's solve; a top that raises is recorded
   with its reason), K re-solved at `K_TOL_TIGHT` (uncached), K's accepted steps, Radau's step
   count, K's own error at the top and at z_e2, K's own error and 2 theta admixture at every
   depth from z_e5 up to the top in steps of 0.25 e-folds, and, against top 2, the change of
   alpha and R at the grid nodes from z_e2 down to z_e6.
2. **The points** (§1.2): every extremum from the highest top that solves down to z_e4 (maxima by
   production's route, minima by `find_phase_extremum` on -T over the tight level's dense
   solution, as prompt 28 found them, with the walk begun at that top), and every fixed depth
   N in {0, 0.25, ..., 3.5} at or below that top (stand-in 3: the production-level row ended at
   z_eN, z formed as main.py forms z_init, (T, T') from the production-level dense replica).
3. **At each point:** (a) and (b) once (they do not depend on the top); (c) at every top that
   solves and covers the point, with Q4's split (`split_c`) of the consumer's splines of ln M,
   (1+z) d ln M/dz and phi, and its omega, each against the representation evaluated directly
   (the producer's own formulas on its pieces, with the exact phase read at the point), and the
   representation evaluated directly against the tight reference; and (a), (b) again on
   production's grid refined by two over the last e-fold above the switch node and the overlap
   below it (`density`, Q5).
4. **The control** (§1.4): with `--control PATH` (prompt 28's record of the same cell), the
   points prompt 28 read, at top 2, against its figures, field by field, bit for bit.

The stand-ins (prompt 28a §0.2) are `d28a_common.ExitTimes` (1), `d28a_common.top_efolds` (2),
the fixed-depth row (3), and prompt 28's `ExitAtStop` (z_exit_subh_e3 = max(z_e3, z_init)) as
`d28_prod.wkb_object` applies it. Production's `TkWKBIntegration.compute()` is never called, as in
prompt 28 (its deviation 9): its two checks are read directly (`compute_checks`).

Usage:

    python -B d28a_prod.py --cell MODEL K_INV --out PATH.json [--offlist] [--control PATH]

`--offlist` (tests) refuses a k among production's 50; without it the k must be one of the 50,
which only the registered driver runs. Writes one record and exits 0, or a `raised` record and
exits 3. No Ray, no datastore, no lock.
"""

import argparse
import json
import sys
import time
import traceback
import warnings
from math import cos, exp, expm1, log, log1p, pi, sin, sqrt
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_common as C  # noqa: E402

D28_HASHES = C.check_d28_records()
sys.path.insert(0, str(C.D28_SCRIPTS))

import d28_prod as P  # noqa: E402  (prompt 28's cell, a record)

import numpy as np  # noqa: E402

from Collocation.problem import KummerSolveError  # noqa: E402
from CosmologyConcepts.redshift import redshift, redshift_array  # noqa: E402
from ComputeTargets.TkSourceFunctions import TkSourceFunctions  # noqa: E402
from ComputeTargets.WKB_Tk import Tk_d_ln_omegaEff_dz, Tk_omegaEff_sq  # noqa: E402
from ComputeTargets.handover import HANDOVER_OVERLAP_NODES  # noqa: E402
from LiouvilleGreen.integration_tools import find_phase_extremum  # noqa: E402

p2 = P.p2
xp = P.xp
tk_module = P.tk_module

SCRIPT = Path(__file__).resolve()
SCRIPT_SHA256 = C.sha256_of(SCRIPT)

#: prompt 28a §1.2: the domain tops, highest last
TOPS = (2, 1, 0)
#: prompt 28a Q2: fixed depths N in {0, 0.25, ..., 3.5}
FIXED_N = tuple(0.25 * j for j in range(15))
#: Q1: K's own error and admixture at depths from z_e5 up to the top, in steps of 0.25
ADM_DEPTHS = tuple(5.0 - 0.25 * j for j in range(21))
#: Q5: the refinement factor over the last e-fold above the switch node and the overlap below it
REFINE = 2
#: store ids of the refined nodes (redshift needs one); far from any grid's own
REFINED_ID0 = 10_000_000
#: the fields of prompt 28's per-stop record compared bit for bit at top 2 (§1.4)
CONTROL_FIELDS = (
    "x_T",
    "N",
    "T",
    "Tprime",
    "margin_below_e2_rad",
    "switch.z_sw",
    "switch.dx_T",
    "a.err.value",
    "a.err_last_efold.value",
    "a.spline_only.value",
    "a.ref_own.value",
    "b.solver.T.value",
    "b.solver.dT.value",
    "b.consumer.T.value",
    "b.consumer.dT.value",
    "b.consumer.ref_T.value",
    "c.T.value",
    "c.dT.value",
    "c.own_T.value",
    "c.own_dT.value",
    "c.ref_T.value",
    "c.holds_T",
    "c.holds_dT",
    "c.K_error.alpha_rel",
    "c.K_error.R_stop_to_e6_rad",
    "c.admixture.admixture",
    "c.match.B",
    "c.match.delta",
    "c.match.dT_rel",
    "c.match.dTprime_rel",
    "c.WKB_violation.fires",
    "compute_checks.omega_WKB_sq_init",
)


def dig(d, path):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return "<absent>"
        d = d[part]
    return d


def efolds(model, k, z):
    return P.efolds_subh(model, k, z)


# ---------------------------------------------------------------------------------------------
# the tops
# ---------------------------------------------------------------------------------------------


def solve_top(model, kxs, top, k, z_e):
    """One top: the solve, K tight, K's steps, its errors and admixture against depth."""
    rec = {"top": top}
    with C.top_efolds(top):
        rec["z_top"] = kxs.depth(top)
        t0 = time.perf_counter()
        try:
            phase, reused = xp.cached_exact_phase(model, kxs, "Tk", model.z_sample)
        except KummerSolveError as exc:
            rec.update(
                {
                    "status": "KummerSolveError",
                    "reason": getattr(exc, "reason", None),
                    "error": f"{type(exc).__name__}: {exc}",
                    "notes": list(getattr(exc, "__notes__", [])),
                    "wall_solve": time.perf_counter() - t0,
                }
            )
            return rec, None
        except Exception as exc:  # noqa: BLE001
            rec.update(
                {
                    "status": "raised",
                    "error": f"{type(exc).__name__}: {exc}",
                    "notes": list(getattr(exc, "__notes__", [])),
                    "traceback": traceback.format_exc(),
                    "wall_solve": time.perf_counter() - t0,
                }
            )
            return rec, None
        rec["wall_solve"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        try:
            with mock.patch.object(xp, "K_TOL", P.K_TOL_TIGHT):
                phase_t = xp.build_exact_phase(model, kxs, "Tk", model.z_sample)
            rec["K_tight"] = {
                "status": "ok",
                "passed": bool(phase_t.passed),
                "settings": dict(phase_t.settings),
                "K_steps": int(phase_t.diagnostics["K_steps"]),
            }
        except KummerSolveError as exc:
            phase_t = None
            rec["K_tight"] = {
                "status": "KummerSolveError",
                "reason": getattr(exc, "reason", None),
                "error": f"{type(exc).__name__}: {exc}",
            }
        rec["wall_K_tight"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        steps, steps_equal, nsteps = P.k_steps(phase)
        rec["wall_K_steps"] = time.perf_counter() - t0
    d = phase.diagnostics
    rec.update(
        {
            "status": "ok",
            "passed": bool(phase.passed),
            "reused_first_call": bool(reused),
            "settings": dict(phase.settings),
            "t_top": phase.t_top,
            "junction_t": phase.junction.t_j,
            "junction_z": expm1(phase.junction.t_j),
            "junction_moved": bool(phase.junction.moved),
            "K_steps": int(d["K_steps"]),
            "K_seg_steps": list(d["K_seg_steps"]),
            "K_nfev": int(d["K_nfev"]),
            "K_njev": int(d["K_njev"]),
            "K_nlu": int(d["K_nlu"]),
            "K_status": d["K_status"],
            "K_restarts": len(d["K_restarts"]),
            "kc_intervals": int(d["kc_intervals"]),
            "problem_calls_total": int(d["problem_calls_total"]),
            "K_steps_rerun": nsteps,
            "K_rerun_states_equal": steps_equal,
            "stops": len(phase.stops),
            "points_in_K_band": [
                expm1(u) for u in phase.points if phase.junction.t_j < u < phase.t_top
            ],
        }
    )
    t_e6 = log1p(z_e[6])
    if phase_t is not None:
        rec["K_error_at_top"] = P.k_error(phase, phase_t, phase.t_top, t_e6)
        rec["K_error_at_e2"] = P.k_error(phase, phase_t, log1p(z_e[2]), t_e6)
    adm = []
    for N in ADM_DEPTHS:
        if N < top:
            continue
        zN = kxs.depth(N)
        t = log1p(zN)
        row = {"N": N, "z": zN, "x_T": k * float(model.functions.cs_tau(zN))}
        a = P.admixture_at(model, k, phase, steps, t)
        row["admixture"] = a.get("admixture")
        row["cycles"] = a.get("cycles")
        row["points"] = a.get("points")
        row["reason"] = a.get("reason")
        row["window_t"] = [a.get("t_from"), a.get("t_to")]
        row["stretch_admixture"] = (a.get("stretch") or {}).get("admixture")
        if phase_t is not None:
            row["K_error"] = P.k_error(phase, phase_t, t, t_e6)
        r = P.phase_reading(phase, t)
        row["alpha"] = r.get("alpha")
        row["y"] = None
        try:
            row["y"] = phase.state_t(t)[0]
        except ValueError:
            pass
        adm.append(row)
    rec["against_depth"] = adm
    return rec, {"phase": phase, "phase_t": phase_t, "steps": steps}


def below_e2_change(phase2, phase, grid_desc, z_e):
    """Raised top against top 2 at the grid nodes from z_e2 down to z_e6 (Q1's last part)."""
    nodes = [z for z in grid_desc if z_e[6] <= z <= z_e[2]]
    da, dR, dM, same, n = 0.0, 0.0, 0.0, 0, 0
    worst = {}
    for z in nodes:
        try:
            a, b = phase2.read(z), phase.read(z)
        except ValueError:
            continue
        n += 1
        if (a.alpha, a.R, a.dlnM_dz) == (b.alpha, b.R, b.dlnM_dz):
            same += 1
        ra = abs(b.alpha / a.alpha - 1.0)
        rR = abs(b.R - a.R)
        rM = abs(b.dlnM_dz - a.dlnM_dz) / abs(a.dlnM_dz)
        if ra > da:
            da, worst["alpha_z"] = ra, z
        if rR > dR:
            dR, worst["R_z"] = rR, z
        dM = max(dM, rM)
    return {
        "nodes": n,
        "bit_identical": same,
        "alpha_rel_max": da,
        "R_abs_max_rad": dR,
        "dlnM_rel_max": dM,
        "where": worst,
    }


# ---------------------------------------------------------------------------------------------
# the points
# ---------------------------------------------------------------------------------------------


def maxima_from(M, proxy, kx, zs, k, rep_prod, begin0, z_e4):
    """Prompt 28's `maxima`, its walk begun at begin0 (the highest top that solves)."""
    model = M["model"]
    found, calls = [], []
    begin = begin0
    while True:
        out, wall = P.production_call(M, proxy, kx, zs, "prod", begin)
        z = P.stop_of(kx, out)
        calls.append(
            {
                "begin": begin,
                "z": z,
                "wall": wall,
                "samples_equal_replica": P.same_samples(out, rep_prod),
            }
        )
        found.append({"begin": begin, "z": z, "out": out})
        if z < z_e4:
            break
        begin = z - P.QUARTER_CYCLE / P.omega_T(model, k, z)
    return found, calls


def minima_from(M, kx, k, rep_tight, rep_prod, begin0, z_e4, z_e6):
    """Prompt 28's `minima`, its walk begun at begin0."""
    model = M["model"]

    def neg(z):
        s = rep_tight.dense(z)
        return [-s[0], -s[1]]

    out = []
    begin = begin0
    while True:
        p = find_phase_extremum(
            neg,
            start_z=begin,
            stop_z=z_e6,
            value_index=0,
            deriv_index=1,
            omega_sq=lambda z: Tk_omegaEff_sq(model, k, z),
        )
        z_root = float(p["z"])
        stop_deltaz = kx.z_exit - z_root
        z = kx.z_exit - stop_deltaz
        if z_root < z_e4:
            out.append({"z": z, "root": z_root, "beyond": True})
            break
        T, Tp = rep_prod.at(z)
        out.append(
            {
                "z": z,
                "root": z_root,
                "stop_deltaz_subh": stop_deltaz,
                "T": T,
                "Tprime": Tp,
                "T_tight": float(rep_tight.dense(z)[0]),
                "Tprime_tight": float(rep_tight.dense(z)[1]),
                "beyond": False,
            }
        )
        begin = z_root - P.QUARTER_CYCLE / P.omega_T(model, k, z_root)
    return out


#: the scan for extrema above z_e2: steps in log(1+z) (a radian of T spans 1/x_T >= 0.23 there)
SCAN_DLOG = 1.0e-3


def scan_extrema(rep, z_hi, z_lo):
    """
    Extrema of a level's dense solution between z_hi and z_lo: sign changes of T' on steps of
    SCAN_DLOG in log(1+z), each refined by brentq on T'. Production's stop search cannot be
    begun above z_e2 here (its phase step overshoots where omega_eff^2 is small; recorded per top
    as `production_walk_from_top`), so this scan stands beside it for the stretch above z_e2.
    """
    from scipy.optimize import brentq

    u_hi, u_lo = log1p(z_hi), log1p(z_lo)
    n = int((u_hi - u_lo) / SCAN_DLOG) + 1
    us = [u_hi - (u_hi - u_lo) * j / n for j in range(n + 1)]
    found = []
    prev_z, prev_d = None, None
    for u in us:
        z = expm1(u)
        d = float(rep.dense(z)[1])
        if prev_d is not None and d * prev_d < 0:
            root = brentq(
                lambda zz: float(rep.dense(zz)[1]), z, prev_z, xtol=1e-12, rtol=1e-14
            )
            # stepping down in z, dT/dz from negative to positive is a maximum (find_phase_extremum)
            found.append({"z": root, "kind": "max" if prev_d < 0 else "min"})
        prev_z, prev_d = z, d
    return {"steps": n, "extrema": found}


def with_stop(today, z_exit, z, T, Tp):
    """The production call's payload with its stop fields replaced (prompt 28's deviation 5)."""
    out = dict(today)
    out["stop_deltaz_subh"] = z_exit - z
    out["stop_value"] = T
    out["stop_deriv"] = Tp
    return out


# ---------------------------------------------------------------------------------------------
# Q4's split
# ---------------------------------------------------------------------------------------------


def split_c(model, k, z_point, nn, fns, wkb, phase, reps):
    """
    The consumer's splines of ln M, (1+z) d ln M/dz and phi, and its omega, each against the
    representation evaluated directly (Tk_WKB_payload's formulas on its pieces, with the exact
    phase read at the reading); and the representation evaluated directly against the tight
    reference. At the nodes and log-midpoints from the switch node down to the last node at or
    above z_e6 (readings_c's set), split into the first e-fold below the point and the rest.
    """
    f = model.functions
    cs_tau = f.cs_tau
    z_sw = fns.crossover_z
    i_sw = nn.index(z_sw)
    band = nn[i_sw:]
    N_pt = efolds(model, k, z_point)
    pieces = sorted(wkb.pieces, key=lambda p: p.index)
    builders = {
        p.index: tk_module._PieceBuilder(
            p.index,
            p.t_anchor,
            p.z_anchor,
            p.t_top,
            p.z_top,
            p.B,
            p.delta,
            p.c,
            p.R_anchor,
            p.H_anchor,
        )
        for p in pieces
    }
    rows, skipped = [], []
    for j, z in enumerate(band):
        cand = [(z, "node")]
        if j + 1 < len(band):
            cand.append((P.log_mid(z, band[j + 1]), "mid"))
        for zz, kind in cand:
            t = log1p(zz)
            pc = next(p for p in pieces if t > p.t_bottom or p is pieces[-1])
            b = builders[pc.index]
            try:
                r = phase.read(zz)
            except ValueError as exc:
                skipped.append({"z": zz, "kind": kind, "error": str(exc)})
                continue
            H = f.Hubble(zz)
            M_dir = b.amplitude(model, zz, r.omega, H)
            _, th = tk_module.reduce_exactly_mod_2pi(b.theta_exact(k, cs_tau, zz, r.R))
            T_dir = M_dir * sin(th)
            P_dir = M_dir * (r.dlnM_dz * sin(th) + r.omega * cos(th))
            phi_dir = b.phi(r.R)
            seg = fns._segment(t, None)
            M_c = float(fns.M(zz))
            dl_c = float(fns.dlnM_dz(zz))
            om_c = float(fns.omega(zz))
            phi_c = float(seg["phase"].phi(t, x_is_log=True))
            Tt, Tpt = reps["tight"].at(zz)
            Ts, Tps = reps["tightest"].at(zz)
            rows.append(
                {
                    "z": zz,
                    "kind": kind,
                    "N": efolds(model, k, zz),
                    "lnM": abs(log(M_c) - log(M_dir)),
                    "dlnM": abs(dl_c - r.dlnM_dz) / r.omega,
                    "phi": abs(phi_c - phi_dir),
                    "omega": abs(om_c - r.omega) / r.omega,
                    "rep_T": abs(T_dir - Tt) / M_dir,
                    "rep_dT": abs(P_dir - Tpt) / (M_dir * r.omega),
                    "ref_T": abs(Ts - Tt) / M_dir,
                    "ref_dT": abs(Tps - Tpt) / (M_dir * r.omega),
                    "piece": pc.index,
                }
            )
    first = lambda r: r["N"] <= N_pt + 1.0  # noqa: E731
    rest = lambda r: r["N"] > N_pt + 1.0  # noqa: E731
    out = {"points": len(rows), "skipped": skipped, "N_point": N_pt}
    for key in ("lnM", "dlnM", "phi", "omega", "rep_T", "rep_dT", "ref_T", "ref_dT"):
        out[key] = {
            "all": P.worst(rows, key),
            "first_efold": P.worst(rows, key, first),
            "rest": P.worst(rows, key, rest),
            "first_efold_mid": P.worst(
                rows, key, lambda r: first(r) and r["kind"] == "mid"
            ),
            "rest_mid": P.worst(rows, key, lambda r: rest(r) and r["kind"] == "mid"),
        }
    return out


# ---------------------------------------------------------------------------------------------
# Q5's density
# ---------------------------------------------------------------------------------------------


def density(
    M,
    proxy,
    kx,
    kxs,
    kw,
    k,
    z,
    T,
    Tp,
    today,
    grid_desc,
    nn,
    reps,
    env,
    z_sw,
    top,
    phase,
):
    """(a) and (b) again on production's grid refined by REFINE over the last e-fold above the
    switch node and the overlap below it. The harness forms the refined nodes; production's grid
    is not changed. The refined grid's numerical row is production's call on it."""
    model = M["model"]
    N_sw = efolds(model, k, z_sw)
    i_sw = nn.index(z_sw)
    z_lo = nn[i_sw + HANDOVER_OVERLAP_NODES]
    higher = [g for g in grid_desc if g > z_sw and efolds(model, k, g) <= N_sw - 1.0]
    z_hi = min(higher) if higher else grid_desc[0]
    region = sorted([g for g in grid_desc if z_lo <= g <= z_hi], reverse=True)
    new, dropped = [], []
    for za, zb in zip(region[:-1], region[1:]):
        lo, hi = log1p(zb), log1p(za)
        for j in range(1, REFINE):
            zm = expm1(lo + (hi - lo) * j / REFINE)
            u_gap = [u for u in phase.points if abs(log1p(zm) - u) <= phase.standoff]
            if u_gap:
                dropped.append({"z": zm, "point_z": expm1(u_gap[0])})
                continue
            new.append(zm)
    grid_ref = M["grid"] + redshift_array(
        [redshift(store_id=REFINED_ID0 + j, z=float(v)) for j, v in enumerate(new)]
    )
    Mref = dict(M, grid=grid_ref)
    zs_ref = P.numeric_grid(Mref, kx)
    out_ref, wall = P.production_call(
        Mref, proxy, kx, zs_ref, "prod", kx.z_exit_subh_e3
    )
    rep_ref = P.Replica(Mref, kx, zs_ref, "prod")
    same = P.same_samples(out_ref, rep_ref)
    orig = reps["prod"].by_z
    at_orig = all(
        rep_ref.by_z.get(zz) == v for zz, v in orig.items() if zz in rep_ref.by_z
    )
    out_pt = with_stop(out_ref, kx.z_exit, z, T, Tp)
    num = P.numeric_object(proxy, kx, zs_ref, out_pt)
    qs = P.quad_source(proxy, grid_ref, kx, num)
    with C.top_efolds(top):
        wkb, _, _ = P.wkb_object(Mref, proxy, kxs, z, T, Tp)
    fns = TkSourceFunctions(model, kw, num, wkb)
    reps_ref = {"prod": rep_ref, "tight": reps["tight"], "tightest": reps["tightest"]}
    grid_ref_desc = sorted((float(g.z) for g in grid_ref), reverse=True)
    a, b, sw = P.readings_a_b(
        Mref, k, kx, z, grid_ref_desc, rep_ref.z, reps_ref, env, fns, qs
    )
    return {
        "refined_nodes": len(new),
        "dropped_in_gap": dropped,
        "region_z": [z_lo, z_hi],
        "replica_equal": same,
        "samples_at_original_nodes_equal": at_orig,
        "z_sw_refined": fns.crossover_z,
        "z_sw_moved": fns.crossover_z != z_sw,
        "switch": sw,
        "a": a,
        "b": b,
        "wall_call": wall,
    }


# ---------------------------------------------------------------------------------------------
# the cell
# ---------------------------------------------------------------------------------------------


def read_c_at_top(
    M,
    proxy,
    kx,
    kxs,
    kw,
    k,
    z,
    T,
    Tp,
    num,
    nn,
    reps,
    today_z,
    info,
    z_e,
    top,
    keep_intervals,
):
    model = M["model"]
    phase, phase_t, steps = info["phase"], info["phase_t"], info["steps"]
    with C.top_efolds(top):
        wkb, payload, wall_wkb = P.wkb_object(M, proxy, kxs, z, T, Tp)
    fns = TkSourceFunctions(model, kw, num, wkb)
    c = P.readings_c(M, k, kx, z, nn, reps, fns, wkb, today_z, phase)
    if not keep_intervals:
        c.pop("intervals", None)
    t_stop = log1p(z)
    r0 = phase.read_t(t_stop)
    p0 = wkb.pieces[0]
    amp = p0.B / sqrt(r0.omega)
    T_rep = amp * sin(p0.delta)
    P_rep = T_rep * r0.dlnM_dz + amp * r0.omega * cos(p0.delta)
    c["match"] = {
        "B": p0.B,
        "delta": p0.delta,
        "dT_rel": abs(T_rep - T) / amp,
        "dTprime_rel": abs(P_rep - Tp) / (amp * r0.omega),
        "pieces": len(wkb.pieces),
        "handover_continuity": fns.handover_continuity,
    }
    c["WKB_violation"] = {
        "fires": bool(wkb.has_WKB_violation),
        "z": wkb.WKB_violation_z,
        "efolds_subh": wkb.WKB_violation_efolds_subh,
        "z_over_stop": (
            wkb.WKB_violation_z / z if wkb.WKB_violation_z is not None else None
        ),
    }
    if phase_t is not None:
        c["K_error"] = P.k_error(phase, phase_t, t_stop, log1p(z_e[6]))
    c["admixture"] = P.admixture_at(model, k, phase, steps, t_stop)
    c["admixture"]["beside"] = info["beside"]
    c["phase_at_point"] = {"alpha": r0.alpha, "omega": r0.omega, "y": None}
    try:
        c["phase_at_point"]["y"] = phase.state_t(t_stop)[0]
    except ValueError:
        pass
    sp = split_c(model, k, z, nn, fns, wkb, phase, reps)
    return c, sp, fns, wkb, wall_wkb


def run_cell(model_name: str, k_inv: float, control_path=None) -> dict:
    t_cell = time.perf_counter()
    timings = {}
    t0 = time.perf_counter()
    M = p2.model_bundle(model_name)
    timings["model"] = time.perf_counter() - t0
    model = M["model"]
    f = model.functions
    proxy = p2._Proxy(model)
    kw, kx, pl = p2.exit_times(M["cosmo"], M["units"], k_inv)
    kxs = C.ExitTimes(kx, M["cosmo"])
    k = kw.k
    z_e = {n: getattr(kx, f"z_exit_subh_e{n}") for n in (1, 2, 3, 4, 5, 6)}
    zs = P.numeric_grid(M, kx)
    grid_desc = sorted((float(z.z) for z in M["grid"]), reverse=True)
    facts = {
        "k": k,
        "z_exit": kx.z_exit,
        "z_e": z_e,
        "z_suph_e5": kx.z_exit_suph_e5,
        "x_T_e": {n: k * float(f.cs_tau(z)) for n, z in z_e.items()},
        "N_e": {n: efolds(model, k, z) for n, z in z_e.items()},
        "numeric_top": float(zs.max.z),
        "grid_top": grid_desc[0],
    }

    # 1. three levels, production's calls and their replicas (prompt 28's step 1)
    t0 = time.perf_counter()
    calls, reps, checks = {}, {}, {}
    for level in P.LEVELS:
        out, wall = P.production_call(M, proxy, kx, zs, level, z_e[3])
        rep = P.Replica(M, kx, zs, level)
        calls[level] = out
        reps[level] = rep
        ext = find_phase_extremum(
            rep.dense,
            start_z=z_e[3],
            stop_z=z_e[6],
            value_index=0,
            deriv_index=1,
            omega_sq=lambda z: Tk_omegaEff_sq(model, k, z),
        )
        checks[level] = {
            "samples_equal": P.same_samples(out, rep),
            "stop_equal": (
                kx.z_exit - ext["z"] == out["stop_deltaz_subh"]
                and float(ext["value"]) == float(out["stop_value"])
                and float(ext["derivative"]) == float(out["stop_deriv"])
            ),
            "samples": len(rep.z),
            "wall_call": wall,
            "wall_replica": rep.wall,
            "segmented": rep.segmented,
        }
    timings["levels"] = time.perf_counter() - t0
    nn = reps["prod"].z
    assert nn == reps["tight"].z == reps["tightest"].z

    # 2. today's stop against numeric_T_stop, bit for bit
    st = p2.numeric_T_stop(model, M["grid"], kx)
    today = calls["prod"]
    today_z = P.stop_of(kx, today)
    control = {
        "numeric_T_stop": {"z": st["z"], "T": st["T"], "Tprime": st["Tprime"]},
        "bit_for_bit": (
            st["z"] == today_z
            and st["T"] == float(today["stop_value"])
            and st["Tprime"] == float(today["stop_deriv"])
        ),
    }

    # 3. the tops
    t0 = time.perf_counter()
    tops, infos = {}, {}
    for top in TOPS:
        rec, info = solve_top(model, kxs, top, k, z_e)
        tops[str(top)] = rec
        if info is not None:
            infos[top] = info
    timings["tops"] = time.perf_counter() - t0
    solved = sorted(infos)  # ascending: lowest number = highest top
    if 2 not in infos:
        raise RuntimeError(
            f"the exact phase did not solve at TOP_EFOLDS = 2: {tops['2'].get('error')}"
        )
    top_max = min(solved)
    z_top_max = kxs.depth(top_max)
    for top in solved:
        if top != 2:
            tops[str(top)]["below_e2_vs_top2"] = below_e2_change(
                infos[2]["phase"], infos[top]["phase"], grid_desc, z_e
            )
    t0 = time.perf_counter()
    delta_j, kc4 = P.kc_spread(infos[2]["phase"])
    timings["delta_j"] = time.perf_counter() - t0
    B = 10.0 * max(xp.KC_TOL, xp.K_TOL)
    for top in solved:
        infos[top]["beside"] = max(delta_j, B)
    exit_standin = {
        "z_exit_subh_e0_equals_z_exit": kxs.depth(0) == kx.z_exit,
        "computed": None,
    }

    # 4. the points
    # production's route begun at each raised top, recorded (prompt 30 would need it to work)
    prod_from_top = {}
    for top in solved:
        if top == 2:
            continue
        try:
            out, wall = P.production_call(M, proxy, kx, zs, "prod", kxs.depth(top))
            prod_from_top[str(top)] = {
                "status": "ok",
                "z": P.stop_of(kx, out),
                "wall": wall,
            }
        except Exception as exc:  # noqa: BLE001
            prod_from_top[str(top)] = {
                "status": "raised",
                "error": f"{type(exc).__name__}: {exc}",
            }
    # above z_e2: the scan; from z_e2 down to z_e4: prompt 28's walks, begun at z_e2 as there
    t0 = time.perf_counter()
    scan = {
        lvl: scan_extrema(reps[lvl], z_top_max, z_e[2]) for lvl in ("tight", "prod")
    }
    timings["scan"] = time.perf_counter() - t0
    if scan["tight"]["extrema"]:
        raise RuntimeError(
            f"an extremum lies above z_e2 (between the top and z_e2): {scan['tight']['extrema']}; "
            f"the walk would have to include it"
        )
    t0 = time.perf_counter()
    found, walk = maxima_from(M, proxy, kx, zs, k, reps["prod"], z_e[2], z_e[4])
    timings["maxima"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mins = minima_from(M, kx, k, reps["tight"], reps["prod"], z_e[2], z_e[4], z_e[6])
    timings["minima"] = time.perf_counter() - t0
    x_today = k * float(f.cs_tau(today_z))
    points = []
    for item in found:
        z = item["z"]
        if z < z_e[4]:
            continue
        if abs(k * float(f.cs_tau(z)) - x_today) < P.QUARTER_CYCLE:
            points.append(
                {
                    "kind": "max",
                    "today": True,
                    "z": today_z,
                    "out": today,
                    "begin": z_e[3],
                    "walk_root": z,
                    "walk_begin": item["begin"],
                }
            )
        else:
            points.append(
                {
                    "kind": "max",
                    "today": False,
                    "z": z,
                    "out": item["out"],
                    "begin": item["begin"],
                }
            )
    for m in mins:
        if m["beyond"]:
            continue
        points.append(
            {
                "kind": "min",
                "today": False,
                "z": m["z"],
                "out": with_stop(today, kx.z_exit, m["z"], m["T"], m["Tprime"]),
                "begin": None,
                "tight_root": m["root"],
            }
        )
        # with_stop forms stop_deltaz_subh = z_exit - z; prompt 28 kept the walk's own
        points[-1]["out"]["stop_deltaz_subh"] = m["stop_deltaz_subh"]
    fixed_skipped = []
    for N in FIXED_N:
        if N < top_max:
            fixed_skipped.append(
                {"N": N, "reason": f"above the highest top that solves, e{top_max}"}
            )
            continue
        zN = kxs.depth(N)
        z = kx.z_exit - (kx.z_exit - zN)
        T, Tp = reps["prod"].at(z)
        points.append(
            {
                "kind": "fixed",
                "today": False,
                "z": z,
                "N_fixed": N,
                "z_eN": zN,
                "out": with_stop(today, kx.z_exit, zN, T, Tp),
                "begin": None,
            }
        )
    points.sort(key=lambda s: -s["z"])
    assert (
        sum(1 for s in points if s["today"]) == 1
    ), "today's maximum is not in the walk"
    exit_standin["computed"] = dict(kxs.computed)

    # 5. the envelope
    t0 = time.perf_counter()
    env = P.Envelope(M, k, grid_desc, nn, reps["tight"])
    timings["envelope"] = time.perf_counter() - t0

    # 6. per point
    out_points = []
    t_points = time.perf_counter()
    for s in points:
        ts = time.perf_counter()
        z = s["z"]
        T, Tp = float(s["out"]["stop_value"]), float(s["out"]["stop_deriv"])
        rec = {
            "kind": s["kind"],
            "today": s["today"],
            "N_fixed": s.get("N_fixed"),
            "reachable_by_today_search": s["kind"] == "max",
            "z": z,
            "window_begin": s["begin"],
            "x_T": k * float(f.cs_tau(z)),
            "N": efolds(model, k, z),
            "margin_below_e2_rad": k * (float(f.cs_tau(z)) - float(f.cs_tau(z_e[2]))),
            "T": T,
            "Tprime": Tp,
            "margin_below_top": {
                str(t): {
                    "efolds": efolds(model, k, z) - efolds(model, k, kxs.depth(t)),
                    "rad": k * (float(f.cs_tau(z)) - float(f.cs_tau(kxs.depth(t)))),
                    "covered": z <= kxs.depth(t),
                }
                for t in solved
            },
        }
        for extra in ("walk_root", "walk_begin", "tight_root", "z_eN"):
            if extra in s:
                rec[extra] = s[extra]
        if "z_eN" in s:
            rec["z_minus_z_eN"] = z - s["z_eN"]
        rec["declared_points_to_e6"] = [
            {
                "z": expm1(u),
                "u": u,
                "above_junction": u > infos[2]["phase"].junction.t_j,
                "N": efolds(model, k, expm1(u)),
            }
            for u in infos[2]["phase"].points
            if z_e[6] < expm1(u) < z
        ]
        try:
            num = P.numeric_object(proxy, kx, zs, s["out"])
            qs = P.quad_source(proxy, M["grid"], kx, num)
            z_init = kx.z_exit - num.stop_deltaz_subh
            assert z_init == z, (z_init, z)
            om2 = Tk_omegaEff_sq(model, k, z_init)
            rec["compute_checks"] = {
                "omega_WKB_sq_init": om2,
                "WKB_criterion_init": (
                    abs(Tk_d_ln_omegaEff_dz(model, k, z_init)) / sqrt(om2)
                    if om2 > 0
                    else None
                ),
                "compute_would_refuse": om2 < 0.0,
            }
            rec["tops"] = {}
            fns_first = None
            for top in solved:
                if not z <= kxs.depth(top):
                    rec["tops"][str(top)] = {
                        "status": "not covered",
                        "reason": f"z = {z!r} is above z_e{top} = {kxs.depth(top)!r}",
                    }
                    continue
                try:
                    c, sp, fns, wkb, wall_wkb = read_c_at_top(
                        M,
                        proxy,
                        kx,
                        kxs,
                        kw,
                        k,
                        z,
                        T,
                        Tp,
                        num,
                        nn,
                        reps,
                        today_z,
                        infos[top],
                        z_e,
                        top,
                        keep_intervals=(top == top_max),
                    )
                    rec["tops"][str(top)] = {
                        "status": "ok",
                        "c": c,
                        "split": sp,
                        "wall_wkb": wall_wkb,
                        "wkb_samples": len(wkb.values),
                    }
                    if fns_first is None:
                        fns_first = fns
                except Exception as exc:  # noqa: BLE001
                    rec["tops"][str(top)] = {
                        "status": "raised",
                        "error": f"{type(exc).__name__}: {exc}",
                        "notes": list(getattr(exc, "__notes__", [])),
                        "traceback": traceback.format_exc(),
                    }
            if fns_first is None:
                raise RuntimeError("no top read this point")
            a, b, sw = P.readings_a_b(
                M, k, kx, z, grid_desc, nn, reps, env, fns_first, qs
            )
            rec["switch"] = sw
            rec["a"] = a
            rec["b"] = b
            bridge = {
                "production": {"dx_T": sw["dx_T"], "dx_f": 2.0 * sw["dx_T"]},
                "fixture": {},
            }
            for bb in P.FIXTURE_B:
                w = (1.0 - bb) / (3.0 * (1.0 + bb))
                p = 1.5 * (1.0 + w)
                du = log(10.0) / P.FIXTURE_SAMPLES_PER_LOG10Z
                dx = rec["x_T"] * (1.0 - exp(-(p - 1.0) * du))
                bridge["fixture"][f"b={bb:g}"] = {"dx_T": dx, "dx_f": 2.0 * dx}
            rec["d"] = bridge
            td = time.perf_counter()
            try:
                rec["density"] = density(
                    M,
                    proxy,
                    kx,
                    kxs,
                    kw,
                    k,
                    z,
                    T,
                    Tp,
                    today,
                    grid_desc,
                    nn,
                    reps,
                    env,
                    sw["z_sw"],
                    top_max,
                    infos[top_max]["phase"],
                )
                rec["density"]["status"] = "ok"
            except Exception as exc:  # noqa: BLE001
                rec["density"] = {
                    "status": "raised",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            rec["wall_density"] = time.perf_counter() - td
            bad = [t for t, v in rec["tops"].items() if v["status"] == "raised"]
            rec["status"] = (
                "ok" if not bad and rec["density"]["status"] == "ok" else "raised"
            )
            if bad:
                rec["error"] = f"(c) raised at top(s) {bad}"
            elif rec["status"] != "ok":
                rec["error"] = "density raised"
        except Exception as exc:  # noqa: BLE001
            rec.update(
                {
                    "status": "raised",
                    "error": f"{type(exc).__name__}: {exc}",
                    "notes": list(getattr(exc, "__notes__", [])),
                    "traceback": traceback.format_exc(),
                }
            )
        rec["wall"] = time.perf_counter() - ts
        out_points.append(rec)
    timings["points"] = time.perf_counter() - t_points

    # 7. the control against prompt 28's record of this cell (§1.4)
    ctl28 = None
    if control_path is not None:
        rec28 = json.loads(Path(control_path).read_text())
        ctl28 = {
            "path": str(control_path),
            "sha256": C.sha256_of(control_path),
            "stops": [],
            "all_equal": True,
        }
        for s28 in rec28.get("stops", []):
            mine = next(
                (
                    p
                    for p in out_points
                    if p["kind"] == s28["kind"] and p["z"] == s28["z"]
                ),
                None,
            )
            if mine is None:
                ctl28["stops"].append(
                    {"kind": s28["kind"], "z": s28["z"], "found": False}
                )
                ctl28["all_equal"] = False
                continue
            view = dict(mine)
            view["c"] = dig(mine, "tops.2.c")
            diffs = {}
            for fld in CONTROL_FIELDS:
                a28, a28a = dig(s28, fld), dig(view, fld)
                if a28 != a28a:
                    diffs[fld] = [a28, a28a]
            ctl28["stops"].append(
                {
                    "kind": s28["kind"],
                    "z": s28["z"],
                    "found": True,
                    "diffs": diffs,
                    "equal": not diffs,
                }
            )
            if diffs:
                ctl28["all_equal"] = False
        ctl28["phase_K_steps_28"] = dig(rec28, "phase.K_steps")
        ctl28["phase_K_steps_now"] = tops["2"].get("K_steps")

    return {
        "model": model_name,
        "k_inv_Mpc": k_inv,
        "status": (
            "ok" if all(r["status"] == "ok" for r in out_points) else "point raised"
        ),
        "facts": facts,
        "levels": checks,
        "control": control,
        "control_28": ctl28,
        "tops": tops,
        "solved_tops": solved,
        "top_max": top_max,
        "exit_standin": exit_standin,
        "delta_j": delta_j,
        "kc_alpha_tj": kc4,
        "B": B,
        "walk": walk,
        "production_walk_from_top": prod_from_top,
        "scan_above_e2": scan,
        "first_max_below_e4": found[-1]["z"],
        "minima_walk": mins,
        "fixed_skipped": fixed_skipped,
        "envelope_points": env.points,
        "points": out_points,
        "timings": timings,
        "wall": time.perf_counter() - t_cell,
        "script_sha256": SCRIPT_SHA256,
        "d28_sha256": D28_HASHES,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=2, metavar=("MODEL", "K_INV"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offlist", action="store_true")
    ap.add_argument("--control", default=None)
    args = ap.parse_args()
    model_name, k_inv = args.cell[0], float(args.cell[1])
    in_list = k_inv in p2.K_INV_MPC
    if args.offlist and in_list:
        raise SystemExit(
            f"k = {k_inv!r} is one of production's 50: refused off the list"
        )
    if not args.offlist and not in_list:
        raise SystemExit(f"k = {k_inv!r} is not one of production's 50")
    warnings.simplefilter("ignore")
    prov = C.provenance(SCRIPT)
    try:
        rec = run_cell(model_name, k_inv, args.control)
    except Exception as exc:  # noqa: BLE001
        rec = {
            "model": model_name,
            "k_inv_Mpc": k_inv,
            "status": "raised",
            "error": f"{type(exc).__name__}: {exc}",
            "notes": list(getattr(exc, "__notes__", [])),
            "traceback": traceback.format_exc(),
        }
    rec["provenance"] = prov
    rec["offlist"] = bool(args.offlist)
    C.write_json(args.out, rec)
    print(
        f"{model_name} k={k_inv:.6e}: {rec['status']}"
        + (
            f", {len(rec['points'])} points, tops {rec['solved_tops']}, {rec['wall']:.1f} s"
            if "points" in rec
            else f": {rec.get('error')}"
        ),
        flush=True,
    )
    sys.exit(0 if rec["status"] == "ok" else 3)


if __name__ == "__main__":
    main()
