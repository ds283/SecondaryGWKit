"""
Prompt 18, Part 2 (§2.4): the hybrid on production's LambdaCDM and QCD backgrounds, at production's
50 k, both sectors, nominal junctions n = 4, 5, 6 (terms.md §1.2, §3.2).

The models, the hand-over facts and T's numeric stop are prompt 17's, through the copy of
``p2_backgrounds`` (``model_bundle``, ``k_facts``, ``segments_for``, ``match``, ``production_rho``,
``L_x_phase``). Per (model, k):
- production's numerical T (``numeric_with_phase_cut``'s undecorated function, set up as
  ``TkNumericIntegration`` sets it up in "stop" mode, sampled on the source grid as ``main.py``
  samples it) at production's tolerances and at two tighter pairs, for its own error;
- a numerical G for one source per k, the largest source-grid node at or below horizon exit, set up
  as ``GkNumericIntegration`` sets it up, at production's tolerances and two tighter pairs;
- production's ``cached_phase_residual`` for each sector, timed;
- prompt 17's K_c from z_e3 (the clean K_c), re-solved here with the copied solver at its four
  settings, for the independent checks.
Per (model, k, sector, n): the junction (with the per-k rule), K_c below it, K above it to z_e2 at
every setting and the variant, and the readings of terms.md §3.2.

Run everything (writes out/p2_hybrid.txt and .json, and out/p2_samples.json), or one of N shards,
which take the (model, k) in turn (writes the same names with _shard{i}of{N}):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p2_hybrid.py [--shard i --nshards N]
Re-run one cell (prints its lines, which carry no wall time; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p2_hybrid.py \
        --model QCD --k 3.640e6 --sector T --n 5 [--samples]
``--samples`` also prints the numerical-T check sample by sample at every setting.

No Ray, no store, no lock. Nothing here changes production.
"""

import argparse
import json
import sys
import time
from math import exp, expm1, log, log1p, pi, sin, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hp_common as hp  # noqa: E402

import numpy as np  # noqa: E402

import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = hp.launch_provenance(
    SCRIPT,
    imports=(
        "hybrid.py",
        "p2_backgrounds.py",
        "kc_solver.py",
        "s03_K.py",
        "ep_common.py",
        "s04_Kc.py",
        "cd_common.py",
    ),
)

MODELS = p2.MODELS
NS = (4, 5, 6)
LAMBDA_J = 150.0
LAMBDA_ALT = 100.0
REPS = 3
REF_SETTING = (24, 1.0e-11, 1.0e-11)
VARIANT_NS = (5,)
#: the variant "c" (terms.md §4): the break-point restart carrying the function and its derivative
#: continuously, at (24, 1e-11), wherever K crosses a break point, at every n
#: log addendum 1: the admixture against the clean K_c
DIFF_FIT_DEGREE = 4
DIFF_FIT_MIN_POINTS = 12
C_VARIANT_SETTINGS = tuple((24, 1.0e-11, tk, "c") for tk in hp.K_TOLS)
#: production's numeric tolerances (atol, rtol) and two tighter pairs, per sector (terms.md §1.4)
NUM_LEVELS = {
    "T": (
        ("prod", 1.0e-13, 3.0e-11),
        ("tight", 1.0e-15, 3.0e-13),
        ("tightest", 1.0e-16, 3.0e-14),
    ),
    "G": (
        ("prod", 1.0e-10, 1.0e-8),
        ("tight", 1.0e-12, 1.0e-10),
        ("tightest", 1.0e-14, 1.0e-12),
    ),
}
KC3_SETTINGS = tuple((d, t) for d in hp.KC_DEGREES for t in hp.KC_TOLS)


def best_of(fn, reps):
    best, out = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


# ------------------------------------------------------------------------------------------
# production's numerical T and G, without Ray
# ------------------------------------------------------------------------------------------


def numeric_run(M, kx, sector, atol, rtol):
    """numeric_with_phase_cut's undecorated function, as the sector's integrator calls it."""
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
        task_label="p18",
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
    }


# ------------------------------------------------------------------------------------------
# the representation T = B sqrt(H_s/H) [exp F] omega^-1/2 sin(theta + delta)
# ------------------------------------------------------------------------------------------


def represent(model, sector, k, z_s, v, vp, om_s, dlno_s, pts):
    """
    Production's matching formula at z_s (p2_backgrounds.match), then production's form of the
    solution at each (z, omega, Rdelta) in pts, Rdelta = phase residual's delta(z_s, z).
    Returns (B, delta, [(value, envelope)]).
    """
    f = model.functions
    B, dT = p2.match(model, sector, z_s, om_s, dlno_s, v, vp)
    H_s = f.Hubble(z_s)
    xs = f.cs_tau if sector == "T" else f.tau
    out = []
    for z, om, Rd in pts:
        theta = -(k * xs.delta(z_s, z) + Rd)
        amp = B * sqrt(H_s / f.Hubble(z) / om)
        if sector == "T":
            amp *= exp(f.friction_F.delta(z_s, z))
        out.append((amp * sin(theta + dT), abs(amp)))
    return B, dT, out


# ------------------------------------------------------------------------------------------
# the per-(model, k) facts, numerics, production and clean K_c
# ------------------------------------------------------------------------------------------


def k_setup(M, k_inv):
    from ComputeTargets.BackgroundModel import _cosmology_break_points

    model, cosmo, units = M["model"], M["cosmo"], M["units"]
    F = p2.k_facts(M, k_inv)
    kw, kx, pl = p2.exit_times(cosmo, units, k_inv)
    k = kw.k
    num = {}
    for sector in ("T", "G"):
        num[sector] = {}
        for lab, atol, rtol in NUM_LEVELS[sector]:
            num[sector][lab] = numeric_run(M, kx, sector, atol, rtol)
    # the production-tolerance T stop is p17's facts' stop, bit for bit
    assert num["T"]["prod"]["z_stop"] == F["T_stop"]["z"]
    assert num["T"]["prod"]["v"] == F["T_stop"]["T"]
    bps = [float(u) for u in _cosmology_break_points(cosmo, M["z_bot"], M["z_hi"])]
    rho = {}
    for sector in ("T", "G"):
        tab, cost = p2.production_rho(model, k, M["z_nodes"], sector)
        rho[sector] = (tab, cost)
    return {"F": F, "kx": kx, "k": k, "pl": pl, "num": num, "bps": bps, "rho": rho}


def num_error(num, sector, lev_a, lev_b, z_lo, z_hi, env_of):
    """max |v_a - v_b|/env over the samples both runs produced with z_lo <= z <= z_hi."""
    a, b = num[sector][lev_a], num[sector][lev_b]
    n = min(len(a["z"]), len(b["z"]))
    worst, zw, cnt = 0.0, None, 0
    for i in range(n):
        z = a["z"][i]
        assert z == b["z"][i]
        if not (z_lo <= z <= z_hi):
            continue
        e = abs(a["val"][i] - b["val"][i]) / env_of(z)
        cnt += 1
        if e > worst:
            worst, zw = e, z
    return worst, zw, cnt


# ------------------------------------------------------------------------------------------
# one (model, k, sector, n) cell
# ------------------------------------------------------------------------------------------


def own_segments(model, sector, k, t_bot, t_top, bps, standoff):
    """p2_backgrounds.segments_for in t: the break points strictly inside (t_bot, t_top)."""
    inside = [u for u in bps if t_bot < u < t_top]
    cuts = [t_bot]
    for u in inside:
        cuts += [u - standoff, u + standoff]
    cuts.append(t_top)
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    segs = []
    for ta, tb in zip(cuts[0::2], cuts[1::2]):
        x_big = k * float(xs(expm1(ta)))
        x_small = k * float(xs(expm1(tb)))
        segs.append((ta, tb, kc.n_decades(x_small, x_big), True))
    return segs, inside


def junction(M, S, sector, n):
    model, so = M["model"], M["standoff"]
    k = S["k"]
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau

    def x_of_t(t):
        return k * float(xs(expm1(t)))

    z_en = S["F"]["z_e"][f"e{n}"]
    t_en = log1p(z_en)
    below = [u for u in S["bps"] if u < t_en and u > log1p(M["z_bot"])]
    first = max(below) if below else None
    span = 2.0 * (x_of_t(first + so) - x_of_t(t_en)) if first is not None else None
    moved = span is not None and span < LAMBDA_J
    moved_100 = span is not None and span < LAMBDA_ALT
    t_j = first - so if moved else t_en
    nxt = [u for u in S["bps"] if u < t_j and u > log1p(M["z_bot"])]
    new_span = 2.0 * (x_of_t(max(nxt) + so) - x_of_t(t_j)) if (moved and nxt) else None
    return {
        "n": n,
        "z_en": z_en,
        "t_en": t_en,
        "x_en": x_of_t(t_en),
        "first_bp_below_z": expm1(first) if first is not None else None,
        "top_span": span,
        "moved": moved,
        "moved_100": moved_100,
        "t_j": t_j,
        "z_j": expm1(t_j),
        "x_j": x_of_t(t_j),
        "top_span_after_move": new_span,
    }


def run_cell(M, S, sector, n, kc3, prod_rep, verbose_samples=False):
    model, cosmo, so = M["model"], M["cosmo"], M["standoff"]
    k, F = S["k"], S["F"]
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    t_bot = log1p(M["z_bot"])
    J = junction(M, S, sector, n)
    t_j = J["t_j"]
    t_e2 = log1p(F["z_e"]["e2"])
    t_e3 = log1p(F["z_e"]["e3"])
    # K_c's segments below the junction
    if J["moved"]:
        segs, _ = own_segments(model, sector, k, t_bot, t_j, S["bps"], so)
    else:
        segs, _ = p2.segments_for(model, cosmo, sector, k, M["z_bot"], J["z_en"], so)
        own, _ = own_segments(model, sector, k, t_bot, t_j, S["bps"], so)
        assert own == segs
    assert abs(segs[-1][1] - t_j) == 0.0
    # the reading points
    num = S["num"][sector]
    stop_z = F["T_stop"]["z"] if sector == "T" else F["G_stop"]["z"]
    pts = [("stop", log1p(stop_z), None)]
    pts.append(("num_stop", log1p(num["prod"]["z_stop"]), None))
    pts.append(("num_stop_tight", log1p(num["tight"]["z_stop"]), None))
    pts.append(("junction", t_j, None))
    pts.append(("e3", log1p(F["z_e"]["e3"]), None))
    pts.append(("e2", t_e2, None))
    for i, u in enumerate(S["bps"]):
        if t_bot < u < t_e2:
            pts.append((f"bp{i}", u - so, "lo"))
    z_eq = float(cosmo.z_matter_radiation_equality)
    if t_bot < log1p(z_eq) < t_e2:
        pts.append(("z_eq", log1p(z_eq), None))
    pts.append(("z=0.1", t_bot, None))
    names = [p[0] for p in pts]
    # the numerical check's samples: stop (prod) down to z_e6
    z_e6 = F["z_e"]["e6"]
    samp_z = [z for z in num["prod"]["z"] if z_e6 <= z <= num["prod"]["z_stop"]]
    samp_zt = [z for z in num["tight"]["z"] if z_e6 <= z <= num["tight"]["z_stop"]]
    samp_t = sorted(set(log1p(z) for z in samp_z + samp_zt))
    segsK, crossed = hy.k_segments(t_j, t_e2, S["bps"], so)
    k_stops = sorted(
        set(
            hy.stop_t(t, segsK) for t in [p[1] for p in pts] + samp_t if t_j < t <= t_e2
        )
    )
    # the settings
    settings = list(hp.SETTINGS)
    if n in VARIANT_NS:
        settings += list(hp.VARIANT_SETTINGS)
    if crossed:
        settings += list(C_VARIANT_SETTINGS)
    kc_res = {}
    for d in hp.KC_DEGREES:
        for tc in hp.KC_TOLS:
            reps = REPS if d == 24 else 1
            (res, wall) = best_of(
                lambda: hy.solve_kc(model, sector, k, segs, tc, d), reps
            )
            ivs, att, qe, log_ = res
            sol = kc.Solution(ivs)
            failed = [iv for iv in ivs if iv.failed]
            kc_res[(d, tc)] = {
                "sol": sol,
                "summary": {
                    "intervals": len(ivs),
                    "attempts": att,
                    "failed": len(failed),
                    "failed_t": [(iv.ta, iv.tb) for iv in failed],
                    "q_evals": qe,
                    "wall": wall,
                    "strict": hy.strict_test(ivs, log_),
                },
            }
    # the junction error: the spread of K_c's alpha at t_j over its four solves
    aj = [
        hy.reading(model, sector, k, t_j, *kc_res[key]["sol"].state(t_j)[1:])["alpha"]
        for key in kc_res
    ]
    delta_j = (max(aj) - min(aj)) / min(aj)
    out = {
        "model": M["name"],
        "k_inv_Mpc": S["F"]["k_inv"],
        "sector": sector,
        "junction": J,
        "points": names,
        "crossed_u": crossed,
        "delta_j": delta_j,
        "settings": {},
    }
    sample_rows = {}
    for st in settings:
        d, tc, tk = st[:3]
        tag = st[3] if len(st) == 4 else None
        variant = "q" if tag == "q" else None
        restart = "continuous" if tag == "c" else "same"
        kr = kc_res[(d, tc)]
        sol = kr["sol"]
        kc_failed = kr["summary"]["failed"] > 0
        iv_j, y_j, p_j, R_j = sol.state(t_j)
        assert iv_j.tb == t_j
        K = hy.run_K(
            model,
            sector,
            k,
            t_j,
            y_j,
            p_j,
            R_j,
            t_e2,
            S["bps"],
            so,
            tk,
            stops=k_stops,
            variant=variant,
            restart=restart,
        )
        reps = REPS if d == 24 else 1
        Kcost, Kwall = best_of(
            lambda: hy.run_K(
                model,
                sector,
                k,
                t_j,
                y_j,
                p_j,
                R_j,
                t_e2,
                S["bps"],
                so,
                tk,
                variant=variant,
                record_steps=False,
                restart=restart,
            ),
            reps,
        )
        Jn = hy.Joined(model, sector, k, t_j, sol, K)
        reads = {}
        for nm, t, sd in pts:
            tt = hy.stop_t(t, segsK) if t > t_j else t
            if t > t_j and K["status"] != "ok":
                reads[nm] = None
                continue
            r = Jn.read(tt, sd)
            # a reading below the junction whose R from the stop crosses a failed K_c interval
            lo, hi = min(tt, log1p(stop_z)), max(tt, log1p(stop_z))
            r["R_path_failed"] = any(
                iv.failed and iv.tb >= lo and iv.ta <= hi for iv in sol.ivs
            )
            reads[nm] = r
        # K's cycles, the admixture fits
        rj = reads["junction"]
        re2 = reads["e2"]
        cycles = (
            (J["x_j"] - k * float(xs(F["z_e"]["e2"])) + re2["R"] - rj["R"]) / (2 * pi)
            if re2 is not None
            else None
        )
        windows = []
        edges = [t_j] + [u for u in crossed] + [t_e2]
        for wi, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            a0 = a if wi == 0 else a + so
            b0 = b - so if wi < len(edges) - 2 else b
            pts_w = [s for s in K["steps"] if a0 <= s[0] <= b0]
            if pts_w:
                t0w, y0w, p0w, R0w = pts_w[0]
                ths = [
                    hy.phase_of(model, sector, k, s[0], t0w, s[3], R0w) for s in pts_w
                ]
                adm, rms, npts = hy.fit_2theta(
                    [s[0] for s in pts_w], [s[1] for s in pts_w], ths
                )
            else:
                adm, rms, npts, ths = None, None, 0, [0.0]
            # log addendum 1: the 2 theta amplitude of y_K - y_Kc3, the clean K_c's y (24, 1e-11)
            # from z_e3, on K's step ends in the window below z_e3 (a degree-4 Chebyshev in t for
            # the smooth part of the difference)
            sol3 = kc3["24:1e-11"]["sol"]
            pts_d = [s_ for s_ in pts_w if s_[0] < t_e3]
            d_adm, d_rms, d_n, d_failed = None, None, len(pts_d), None
            if pts_d:
                st3 = [sol3.state(s_[0]) for s_ in pts_d]
                d_failed = any(v[0].failed for v in st3)
                t0w, R0w = pts_d[0][0], pts_d[0][3]
                d_adm, d_rms, d_n = hy.fit_2theta(
                    [s_[0] for s_ in pts_d],
                    [s_[1] - v[1] for s_, v in zip(pts_d, st3)],
                    [
                        hy.phase_of(model, sector, k, s_[0], t0w, s_[3], R0w)
                        for s_ in pts_d
                    ],
                    degree=DIFF_FIT_DEGREE,
                    min_points=DIFF_FIT_MIN_POINTS,
                )
            windows.append(
                {
                    "vs_clean_kc": {
                        "admixture": d_adm,
                        "rms": d_rms,
                        "points": d_n,
                        "clean_failed": d_failed,
                    },
                    "cycles": abs(ths[-1]) / (2 * pi),
                    "from": "junction" if wi == 0 else f"bp z={expm1(a):.4e}",
                    "u_from": a,
                    "u_to": b,
                    "admixture": adm,
                    "rms": rms,
                    "points": npts,
                }
            )
        # the state carried across each break point K crossed
        carried = []
        for u in crossed:
            lo_s = K["states"].get(u - so)
            hi_s = K["states"].get(u + so)
            if lo_s is None or hi_s is None:
                carried.append({"u": u, "z": expm1(u), "read": False})
                continue
            rl = hy.reading(model, sector, k, u - so, *lo_s)
            rh = hy.reading(model, sector, k, u + so, *hi_s)
            carried.append(
                {
                    "u": u,
                    "z": expm1(u),
                    "read": True,
                    "dy": hi_s[0] - lo_s[0],
                    "dp": hi_s[1] - lo_s[1],
                    "dR": hi_s[2] - lo_s[2],
                    "alpha_jump": rh["alpha"] / rl["alpha"] - 1.0,
                    "alpha_lead_jump": hy.alpha_lead(model, sector, k, u + so)
                    / hy.alpha_lead(model, sector, k, u - so)
                    - 1.0,
                }
            )
        # the numerical check, at both numeric levels
        tcheck = {}
        for lev, lev_next, stop_nm in (
            ("prod", "tight", "num_stop"),
            ("tight", "tightest", "num_stop_tight"),
        ):
            nr = num[lev]
            rs = reads[stop_nm]
            if rs is None or kc_failed or K["status"] != "ok":
                tcheck[lev] = None
                continue
            zl = [(i, z) for i, z in enumerate(nr["z"]) if z_e6 <= z <= nr["z_stop"]]
            hp_pts = []
            for i, z in zl:
                t = log1p(z)
                rr = Jn.read(hy.stop_t(t, segsK) if t > t_j else t)
                hp_pts.append((z, rr["omega"], rs["R"] - rr["R"]))
            B, dT, vals = represent(
                model,
                sector,
                k,
                nr["z_stop"],
                nr["v"],
                nr["vp"],
                rs["omega"],
                rs["dln_omega_dz"],
                hp_pts,
            )

            def env_of(z, _m={z: e for (z, _, _), (_, e) in zip(hp_pts, vals)}):
                return _m[z]

            e_num, z_num, cnt = num_error(
                S["num"], sector, lev, lev_next, z_e6, nr["z_stop"], env_of
            )
            worst, zw = 0.0, None
            rows = []
            for (i, z), (z_, om, Rd), (vh, env) in zip(zl, hp_pts, vals):
                e = abs(vh - nr["val"][i]) / env
                rows.append((z, nr["val"][i], vh, env, om, Rd))
                if e > worst:
                    worst, zw = e, z
            pr = prod_rep[lev]
            tcheck[lev] = {
                "B": B,
                "delta": dT,
                "omega_s": rs["omega"],
                "dln_omega_dz_s": rs["dln_omega_dz"],
                "samples": len(zl),
                "worst": worst,
                "z_worst": zw,
                "num_error": e_num,
                "num_error_z": z_num,
                "num_error_samples": cnt,
                "ratio_to_num_error": worst / e_num if e_num > 0 else None,
                "production_worst": pr["worst"],
            }
            if lev == "prod" and (st == REF_SETTING or verbose_samples):
                sample_rows[hp.skey(st)] = {
                    "B": B,
                    "delta": dT,
                    "z_s": nr["z_stop"],
                    "v_s": nr["v"],
                    "vp_s": nr["vp"],
                    "omega_s": rs["omega"],
                    "dln_omega_dz_s": rs["dln_omega_dz"],
                    "rows": rows,
                    "production": pr["rows"],
                }
        out["settings"][hp.skey(st)] = {
            "kc": kr["summary"],
            "K": {
                "status": K["status"],
                "steps": Kcost["nsteps"],
                "steps_readings_run": K["nsteps"],
                "seg_steps": Kcost["seg_steps"],
                "nfev": Kcost["nfev"],
                "njev": Kcost["njev"],
                "q_evals": Kcost["q_evals"],
                "wall": Kwall,
                "cycles": cycles,
                "steps_per_cycle": (Kcost["nsteps"] / cycles) if cycles else None,
            },
            "reads": {
                nm: (
                    None
                    if r is None
                    else {
                        kk: r[kk]
                        for kk in (
                            "z",
                            "alpha",
                            "omega",
                            "p",
                            "dlnM",
                            "dlnM_scale",
                            "dln_omega_dz",
                            "R",
                            "failed",
                            "R_path_failed",
                        )
                    }
                )
                for nm, r in reads.items()
            },
            "windows": windows,
            "carried": carried,
            "tcheck": tcheck,
        }
    # LambdaCDM's independent check against L_x, on K_c below the junction at the reference setting
    out["lx_check"] = None
    if M["name"] == "LambdaCDM" and kc_res[REF_SETTING[:2]]["summary"]["failed"] == 0:
        out["lx_check"] = lx_check(M, S, sector, kc_res[REF_SETTING[:2]]["sol"], t_j)
    # the repair against production's present representation (prompt 17's quantities)
    out["repair"] = repair(M, S, sector, out, stop_z)
    out["samples"] = sample_rows
    return out


def repair(M, S, sector, c, stop_z):
    """R.delta - rho.delta from the stop, the matched M ratio and the dlnM difference."""
    model, k = M["model"], S["k"]
    rho_tab = S["rho"][sector][0]
    F = S["F"]
    v, vp = (F["T_stop"]["T"], F["T_stop"]["Tprime"]) if sector == "T" else (1.0, 0.0)
    om_p_s, _ = ep.Lz_omega_dlnM(model, sector, k, stop_z)
    dlo_p_s = ep.dln_omega(model, sector, k, stop_z)
    B_p, dT_p = p2.match(model, sector, stop_z, om_p_s, dlo_p_s, v, vp)
    out = {}
    for tol in hp.K_TOLS:
        sk = hp.skey((24, tol, tol))
        rd = c["settings"][sk]["reads"]
        st = rd["stop"]
        if st is None:
            out[str(tol)] = None
            continue
        B_k, dT_k = p2.match(
            model, sector, stop_z, st["omega"], st["dln_omega_dz"], v, vp
        )
        row = {}
        for nm in c["points"]:
            if not (nm.startswith("bp") or nm in ("stop", "z_eq", "z=0.1")):
                continue
            pk = rd[nm]
            if pk is None:
                row[nm] = None
                continue
            om_p, dlnM_p = ep.Lz_omega_dlnM(model, sector, k, pk["z"])
            rho_delta = float(rho_tab.delta(stop_z, pk["z"]))
            scale = abs(dlnM_p) if sector == "T" else pk["dlnM_scale"]
            row[nm] = {
                "z": pk["z"],
                "R_delta_minus_rho_delta": (st["R"] - pk["R"]) - rho_delta,
                "rho_delta": rho_delta,
                "M_ratio_matched": (B_k / B_p) * sqrt(om_p / pk["omega"]) - 1.0,
                "dlnM_diff": (pk["dlnM"] - dlnM_p) / scale,
                "failed": pk["failed"] or st["failed"],
                "R_failed": pk["R_path_failed"],
            }
        out[str(tol)] = {
            "points": row,
            "delta_theta_change": dT_k - dT_p,
            "B_ratio": B_k / B_p - 1.0,
        }
    return out


def production_representation(M, S, sector, prod_rho_tab):
    """Production's present representation, matched at each numeric level's stop."""
    model, k = M["model"], S["k"]
    num = S["num"][sector]
    z_e6 = S["F"]["z_e"]["e6"]
    res = {}
    for lev in ("prod", "tight"):
        nr = num[lev]
        zs = nr["z_stop"]
        om_s, _ = ep.Lz_omega_dlnM(model, sector, k, zs)
        dlo_s = ep.dln_omega(model, sector, k, zs)
        zl = [(i, z) for i, z in enumerate(nr["z"]) if z_e6 <= z <= zs]
        pts = []
        for i, z in zl:
            om, _ = ep.Lz_omega_dlnM(model, sector, k, z)
            pts.append((z, om, float(prod_rho_tab.delta(zs, z))))
        B, dT, vals = represent(
            model, sector, k, zs, nr["v"], nr["vp"], om_s, dlo_s, pts
        )
        worst, rows = 0.0, []
        for (i, z), (vp_, env) in zip(zl, vals):
            e = abs(vp_ - nr["val"][i]) / env
            worst = max(worst, e)
            rows.append((z, vp_, env))
        res[lev] = {"B": B, "delta": dT, "worst": worst, "rows": rows}
    return res


def clean_kc3(M, S, sector):
    """Prompt 17's K_c from z_e3, re-solved at its four settings; readings and jumps."""
    model, cosmo, so = M["model"], M["cosmo"], M["standoff"]
    k, F = S["k"], S["F"]
    z_e3 = F["z_e"]["e3"]
    t_e3 = log1p(z_e3)
    t_bot = log1p(M["z_bot"])
    segs, bps = p2.segments_for(model, cosmo, sector, k, M["z_bot"], z_e3, so)
    stop_z = F["T_stop"]["z"] if sector == "T" else F["G_stop"]["z"]
    pts = [("stop", log1p(stop_z), None)]
    for i, u in enumerate(S["bps"]):
        if t_bot < u < t_e3:
            pts.append((f"bp{i}", u - so, "lo"))
    z_eq = float(cosmo.z_matter_radiation_equality)
    if t_bot < log1p(z_eq) < t_e3:
        pts.append(("z_eq", log1p(z_eq), None))
    pts.append(("z=0.1", t_bot, None))
    out = {}
    for d, tc in KC3_SETTINGS:
        reps = REPS if d == 24 else 1
        (res, wall) = best_of(lambda: hy.solve_kc(model, sector, k, segs, tc, d), reps)
        ivs, att, qe, log_ = res
        sol = kc.Solution(ivs)
        reads = {}
        for nm, t, sd in pts:
            iv, y, p, R = sol.state(t, sd)
            r = hy.reading(model, sector, k, t, y, p, R, failed=iv.failed)
            lo, hi = min(t, log1p(stop_z)), max(t, log1p(stop_z))
            r["R_path_failed"] = any(
                v.failed and v.tb >= lo and v.ta <= hi for v in sol.ivs
            )
            reads[nm] = {
                kk: r[kk]
                for kk in (
                    "z",
                    "alpha",
                    "dlnM",
                    "dlnM_scale",
                    "R",
                    "failed",
                    "R_path_failed",
                )
            }
        jumps = {}
        for i, u in enumerate(S["bps"]):
            if not (t_bot < u < t_e3):
                continue
            ivl, yl, pl_, Rl = sol.state(u - so, "lo")
            ivh, yh, ph, Rh = sol.state(u + so, "hi")
            rl = hy.reading(model, sector, k, u - so, yl, pl_, Rl)
            rh = hy.reading(model, sector, k, u + so, yh, ph, Rh)
            jumps[f"bp{i}"] = {
                "u": u,
                "alpha_jump": rh["alpha"] / rl["alpha"] - 1.0,
                "alpha": rl["alpha"],
                "dy": yh - yl,
                "dp": ph - pl_,
                "failed": bool(ivl.failed or ivh.failed),
            }
        out[f"{d}:{tc:g}"] = {
            "intervals": len(ivs),
            "failed": sum(1 for v in ivs if v.failed),
            "max_cond_accepted": max(
                (v.cond for v in ivs if not v.failed), default=None
            ),
            "q_evals": qe,
            "wall": wall,
            "reads": reads,
            "jumps": jumps,
            "sol": sol,
        }
    return out


def lx_check(M, S, sector, cell_sol, t_j):
    """LambdaCDM only: K_c below the junction against L_x at x >= 1e3, as prompt 17 §2.3."""
    model = M["model"]
    k = S["k"]
    coord = p2.Coord(model, sector, k, M["z_bot"], M["z_hi"])
    t_bot = log1p(M["z_bot"])
    x_bot = coord.x(M["z_bot"])
    xs = [10.0**j for j in range(3, 20) if 10.0**j < x_bot]
    t_a = coord.t_of_x(p2.X_ANCHOR_CHECK)
    assert t_a < t_j
    _, ya, pa, Ra = cell_sol.state(t_a)
    rows = []
    for x in xs + ["z=0.1"]:
        t = t_bot if x == "z=0.1" else coord.t_of_x(x)
        z = expm1(t)
        _, y, p, R = cell_sol.state(t)
        om = sqrt(ep.leading(model, sector, k, z)) * float(np.exp(y))
        row = {
            "at": x if isinstance(x, str) else f"x={x:.0e}",
            "x": coord.x(z),
            "alpha_vs_Lx": om / ep.Lx_omega(model, sector, k, z) - 1.0,
        }
        if t < t_a:
            Lx = {dd: p2.L_x_phase(model, sector, k, t, t_a, dd) for dd in p2.GL_PER_T}
            row["R_vs_Lx_from_1e4"] = (Ra - R) - Lx[p2.GL_PER_T[1]]
            row["Lx_quadrature_16_vs_32"] = Lx[p2.GL_PER_T[1]] - Lx[p2.GL_PER_T[0]]
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------
# lines
# ------------------------------------------------------------------------------------------


def fmt(v, f=".2e"):
    return "—" if v is None else format(v, f)


def cell_lines(c):
    J = c["junction"]
    key = f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} n={J['n']}"
    out = [
        f"{key}: z_en={J['z_en']:.6e} x_en={J['x_en']:.4f} first bp below {fmt(J['first_bp_below_z'], '.4e')} "
        f"span {fmt(J['top_span'], '.2f')} moved(150) {J['moved']} moved(100) {J['moved_100']} -> z_j={J['z_j']:.6e} "
        f"x_j={J['x_j']:.4f} span after move {fmt(J['top_span_after_move'], '.2f')} | delta_j {c['delta_j']:.2e} "
        f"| K crosses {len(c['crossed_u'])} bp"
    ]
    for sk, v in c["settings"].items():
        kcs, K = v["kc"], v["K"]
        stt = kcs["strict"]
        rd = v["reads"]

        def g(nm, fld, f="+.6e"):
            r = rd.get(nm)
            return "—" if r is None else format(r[fld], f)

        adm = " ".join(
            f"[{w['from']}: {fmt(w['admixture'])} rms {fmt(w['rms'], '.1e')} n={w['points']} cyc {w['cycles']:.3g}; vs clean K_c {fmt(w['vs_clean_kc']['admixture'])} rms {fmt(w['vs_clean_kc']['rms'], '.1e')} n={w['vs_clean_kc']['points']}]"
            for w in v["windows"]
        )
        car = " ".join(
            f"[bp z={cc['z']:.4e}: dy {cc['dy']:+.1e} dp {cc['dp']:+.1e} dR {cc['dR']:+.1e} da {cc['alpha_jump']:+.3e} da_lead {cc['alpha_lead_jump']:+.3e}]"
            for cc in v["carried"]
            if cc["read"]
        )
        tc = v["tcheck"]
        tcs = " ".join(
            (
                f"[{lev}: worst {fmt(tc[lev]['worst'])} num-err {fmt(tc[lev]['num_error'])} prod-rep {fmt(tc[lev]['production_worst'])} n={tc[lev]['samples']}]"
                if tc.get(lev)
                else f"[{lev}: —]"
            )
            for lev in ("prod", "tight")
        )
        out.append(
            f"    {sk}: Kc {kcs['intervals']} iv ({kcs['attempts']} att, {kcs['failed']} failed) maxcond {fmt(stt['max_cond_accepted'], '.1e')} "
            f"strict {stt['holds']} (halved<30: {stt['halved_below_30']}) Q {kcs['q_evals']} | K {K['status']} steps {K['steps']} "
            f"cycles {fmt(K['cycles'], '.4g')} steps/cycle {fmt(K['steps_per_cycle'], '.4g')} Q {K['q_evals']}"
        )
        out.append(
            "        "
            + " | ".join(
                f"{nm}: a {g(nm, 'alpha', '.12e')} dlnM {g(nm, 'dlnM', '+.6e')} R {g(nm, 'R', '+.12e')}"
                for nm in c["points"]
            )
        )
        out.append(f"        admixture {adm} | carried {car or '—'} | T/G check {tcs}")
    return out


def sample_lines(c):
    out = []
    for sk, s in c["samples"].items():
        out.append(
            f"    samples {sk}: z_s={s['z_s']:.10e} v_s={s['v_s']:+.10e} vp_s={s['vp_s']:+.10e} omega_s={s['omega_s']:.12e} "
            f"dln_omega_dz_s={s['dln_omega_dz_s']:+.12e} B={s['B']:.12e} delta={s['delta']:+.12e}"
        )
        for (z, vn, vh, env, om, Rd), (zp, vpr, envp) in zip(
            s["rows"], s["production"]
        ):
            out.append(
                f"        z={z:.10e} num {vn:+.12e} hybrid {vh:+.12e} env {env:.6e} omega {om:.12e} Rdelta {Rd:+.12e} "
                f"(h-n)/env {(vh - vn) / env:+.3e} | production {vpr:+.12e} (p-n)/env {(vpr - vn) / envp:+.3e}"
            )
    return out


def strip_sol(kc3):
    return {k: {kk: vv for kk, vv in v.items() if kk != "sol"} for k, v in kc3.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--n", type=int)
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tag = "" if args.nshards == 1 else f"_shard{args.shard}of{args.nshards}"
    filtered = any(v is not None for v in (args.model, args.k, args.sector, args.n))
    t_start = time.perf_counter()
    lines, cells, per_k, samples = [], [], {}, {}
    for name in MODELS:
        if args.model is not None and args.model != name:
            continue
        M = p2.model_bundle(name)
        per_k[name] = {}
        for ik, k_inv in enumerate(p2.K_INV_MPC):
            if args.k is not None and abs(k_inv / args.k - 1.0) > 1e-3:
                continue
            # the shards take the (model, k) in turn, so each holds every part of the k range
            if (
                MODELS.index(name) * len(p2.K_INV_MPC) + ik
            ) % args.nshards != args.shard:
                continue
            S = k_setup(M, k_inv)
            S["F"]["k_inv"] = k_inv
            rec = {
                "facts": p2.facts_line(name, k_inv, S["F"]),
                "bps_u": S["bps"],
                "numeric": {
                    sec: {
                        lev: {
                            kk: vv
                            for kk, vv in r.items()
                            if kk not in ("z", "val", "der")
                        }
                        | {"samples": len(r["z"])}
                        for lev, r in S["num"][sec].items()
                    }
                    for sec in ("T", "G")
                },
                "production_rho_cost": {sec: S["rho"][sec][1] for sec in ("T", "G")},
                "kc3": {},
                "production_rep": {},
            }
            lines.append(rec["facts"])
            for sector in ("T", "G"):
                if args.sector is not None and args.sector != sector:
                    continue
                kc3 = clean_kc3(M, S, sector)
                prod_rep = production_representation(M, S, sector, S["rho"][sector][0])
                rec["kc3"][sector] = strip_sol(kc3)
                rec["production_rep"][sector] = {
                    lev: {kk: vv for kk, vv in r.items() if kk != "rows"}
                    for lev, r in prod_rep.items()
                }
                for n in NS:
                    if args.n is not None and args.n != n:
                        continue
                    c = run_cell(M, S, sector, n, kc3, prod_rep, args.samples)
                    ls = cell_lines(c)
                    if c.get("lx_check"):
                        ls.append(
                            "    check L_x (24:1e-11): "
                            + " | ".join(
                                f"{r['at']}: a {r['alpha_vs_Lx']:+.2e}"
                                + (
                                    f" R {r['R_vs_Lx_from_1e4']:+.2e} (q {r['Lx_quadrature_16_vs_32']:+.1e})"
                                    if "R_vs_Lx_from_1e4" in r
                                    else ""
                                )
                                for r in c["lx_check"]
                            )
                        )
                    if args.samples:
                        ls += sample_lines(c)
                    lines.extend(ls)
                    if filtered:
                        print("\n".join(ls), flush=True)
                    samples[f"{name} k={k_inv:.4e} {sector} n={n}"] = c.pop("samples")
                    cells.append(c)
            per_k[name][f"{k_inv:.6e}"] = rec
            if not filtered:
                print(
                    f"{name} k={k_inv:.4e} done, {time.perf_counter() - t_start:.1f} s",
                    flush=True,
                )
    if filtered:
        return
    wall = time.perf_counter() - t_start
    lines.append(f"wall time {wall:.1f} s")
    hp.write_json(
        f"p2_hybrid{tag}.json",
        {
            "shard": [args.shard, args.nshards],
            "settings": [hp.skey(s) for s in hp.SETTINGS],
            "variant_settings": [hp.skey(s) for s in hp.VARIANT_SETTINGS],
            "variant_ns": VARIANT_NS,
            "c_variant_settings": [hp.skey(s) for s in C_VARIANT_SETTINGS],
            "ns": NS,
            "lambda_j": LAMBDA_J,
            "lambda_alt": LAMBDA_ALT,
            "num_levels": NUM_LEVELS,
            "k_inv_Mpc": p2.K_INV_MPC,
            "per_k": per_k,
            "cells": cells,
            "wall_seconds": wall,
        },
        PROV,
    )
    hp.write_json(
        f"p2_samples{tag}.json",
        {"reference_setting": hp.skey(REF_SETTING), "samples": samples},
        PROV,
    )
    hp.write_text(f"p2_hybrid{tag}.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
