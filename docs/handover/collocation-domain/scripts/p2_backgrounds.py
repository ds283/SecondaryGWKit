"""
Prompt 17, Part 2 (§2.3): K_c on production's two backgrounds, LambdaCDM and QCD_Cosmology, at
production's 50 wavenumbers, both sectors, from z = 0.1 up to z_top = z_e3 and z_e2 (terms.md §1.2).

Both models are built without Ray or a store: compute_background's undecorated function and a
BackgroundModel populated through values_from_payload (test_background_tau._offline_model's route).
LambdaCDM is on its version-2 source grid; QCD_Cosmology(Planck2018, max_z=1e20) on the version-2
grid main.py builds for it, at its own anchor.

Per (model, k): the hand-over facts, T's numeric stop from numeric_with_phase_cut's undecorated
function, and G's stop estimated one cycle below z_e3. Per (model, k, sector, z_top): K_c at degrees
24 and 32 and both tolerances; the readings of terms.md §3.2 (self-convergence, the independent
check on LambdaCDM, the repair against production, the break-point jumps, the phase budget, the
cost). After the loop, for each model with break points: Q's continuity at the break point with
the largest alpha jump.

Run everything (writes out/p2_backgrounds.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p2_backgrounds.py
Re-run one cell (prints its lines, which carry no wall time; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p2_backgrounds.py \
        --model LambdaCDM --k 1e5 --sector T --ztop e3
"""

import argparse
import sys
import time
from math import atan2, exp, expm1, log, log1p, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import cd_common as cd  # noqa: E402
import kc_solver as kc  # noqa: E402
import ep_common as ep  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = cd.launch_provenance(
    SCRIPT, imports=("kc_solver.py", "ep_common.py", "s04_Kc.py")
)

K_INV_MPC = tuple(float(v) for v in np.logspace(np.log10(1e5), np.log10(3e8), 50))
MODELS = ("LambdaCDM", "QCD")
Z_TOPS = ("e3", "e2")
DEGREES = (24, 32)
REPS = 3
PROD_SECTOR = {"T": "Tk", "G": "Gk"}
GL_ORDER = 12
GL_PER_T = (16, 32)
X_ANCHOR_CHECK = 1.0e4
H_LIST = tuple(10.0 ** (-j) for j in range(2, 11))


# ------------------------------------------------------------------------------------------
# the models, the exit times, the numeric stop
# ------------------------------------------------------------------------------------------


def build_model(name):
    from ComputeTargets.BackgroundModel import BackgroundModel, compute_background
    from ComputeTargets.tests.wkb_reference import (
        PRODUCTION_Z_INIT_QCD,
        SOURCE_GRID_V2,
        source_grid_redshifts,
    )
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    if name == "LambdaCDM":
        cosmo = LambdaCDM(store_id=0, units=units, params=Planck2018())
        grid = source_grid_redshifts(SOURCE_GRID_V2, cosmology=cosmo)
    else:
        cosmo = QCD_Cosmology(store_id=0, units=units, params=Planck2018(), max_z=1e20)
        grid = source_grid_redshifts(
            SOURCE_GRID_V2, z_init=PRODUCTION_Z_INIT_QCD, cosmology=cosmo
        )
    payload = compute_background._function(cosmo, grid)
    values = BackgroundModel.values_from_payload(grid, payload)
    model = BackgroundModel(
        payload={
            "store_id": None,
            "data": payload["data"],
            "solver": None,
            "values": values,
            "tau_gauss_order": payload["tau_order"],
            "cs_tau_gauss_order": payload["cs_tau_order"],
            "friction_F_gauss_order": payload["friction_F_order"],
        },
        solver_labels={},
        cosmology=cosmo,
        z_sample=grid,
    )
    return model, cosmo, units, grid


class _Proxy:
    """Stands in for ModelProxy (which needs ray.put): .get() returns the model itself."""

    def __init__(self, model):
        self._m = model
        self.units = model.cosmology.units
        self.cosmology = model.cosmology
        self.store_id = None
        self.available = False

    def get(self):
        return self._m


def exit_times(cosmo, units, k_inv):
    from CosmologyConcepts import wavenumber, wavenumber_exit_time
    from CosmologyConcepts.wavenumber import (
        WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS,
        WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS,
        _solve_horizon_exit,
    )

    kw = wavenumber(store_id=1, k_inv_Mpc=k_inv, units=units)
    pl = {"store_id": 1, "compute_time": 0.0, "stepping": 0}
    pl["z_exit"] = _solve_horizon_exit(cosmo, kw, 0.0)
    for n in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS:
        pl[f"z_exit_subh_e{n}"] = _solve_horizon_exit(cosmo, kw, n)
    for n in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS:
        pl[f"z_exit_suph_e{n}"] = _solve_horizon_exit(cosmo, kw, -n)
    kx = wavenumber_exit_time(payload=pl, k=kw, cosmology=cosmo, atol=None, rtol=None)
    return kw, kx, pl


def numeric_T_stop(model, grid, kx):
    from ComputeTargets.TkNumericIntegration import RHS, TkNumericIntegration
    from ComputeTargets.WKB_Tk import Tk_omegaEff_sq
    from config.defaults import (
        DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_TK_NUMERIC_REL_TOLERANCE,
    )
    from Quadrature.integrators.numeric_with_phase_cut import numeric_with_phase_cut

    zs = grid.truncate(kx.z_exit_suph_e5, keep="lower").truncate(
        0.85 * kx.z_exit_subh_e6, keep="higher-include"
    )
    out = numeric_with_phase_cut._function(
        _Proxy(model),
        kx,
        zs.max,
        zs,
        initial_value=1.0,
        initial_deriv=0.0,
        RHS=RHS,
        omega_sq=Tk_omegaEff_sq,
        atol=DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        rtol=DEFAULT_TK_NUMERIC_REL_TOLERANCE,
        delta_logz=None,
        mode="stop",
        stop_search_window_z_begin=kx.z_exit_subh_e3,
        stop_search_window_z_end=kx.z_exit_subh_e6,
        task_label="p17",
        object_label="Tk(z)",
        warn_unresolved_osc=False,
        break_point_kind=TkNumericIntegration.BREAK_POINT_KIND,
    )
    return {
        "z": kx.z_exit - out["stop_deltaz_subh"],
        "T": float(out["stop_value"]),
        "Tprime": float(out["stop_deriv"]),
        "z_init_numeric": float(zs.max.z),
    }


class Coord:
    """x(z) for a sector from the model's own tables, and its inverse in t."""

    def __init__(self, model, sector, k, z_lo, z_hi):
        self.f = model.functions.cs_tau if sector == "T" else model.functions.tau
        self.k = k
        self.t_lo, self.t_hi = log1p(z_lo), log1p(z_hi)

    def x(self, z):
        return self.k * float(self.f(z))

    def t_of_x(self, x):
        g = lambda t: log(self.x(expm1(t))) - log(x)  # noqa: E731
        return brentq(g, self.t_lo, self.t_hi, xtol=1e-15, rtol=1e-15, maxiter=400)


# ------------------------------------------------------------------------------------------
# K_c on the domain, and the readings of one solve
# ------------------------------------------------------------------------------------------


def segments_for(model, cosmo, sector, k, z_bot, z_top, standoff):
    from ComputeTargets.BackgroundModel import _cosmology_break_points

    bps = [float(u) for u in _cosmology_break_points(cosmo, z_bot, z_top)]
    t_bot, t_top = log1p(z_bot), log1p(z_top)
    cuts = [t_bot]
    for u in bps:
        cuts += [u - standoff, u + standoff]
    cuts.append(t_top)
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    segs = []
    for ta, tb in zip(cuts[0::2], cuts[1::2]):
        x_big = k * float(xs(expm1(ta)))
        x_small = k * float(xs(expm1(tb)))
        segs.append((ta, tb, kc.n_decades(x_small, x_big), True))
    return segs, bps


def solve(model, sector, k, segs, tol, degree, reps=1):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        ivs, attempts, q_evals = kc.solve_segments(model, sector, k, segs, tol, degree)
        best = min(best, time.perf_counter() - t0)
    sol = kc.Solution(ivs)
    return sol, attempts, q_evals, best


def read_point(model, sector, k, sol, t, side=None):
    f = model.functions
    z = expm1(t)
    s = exp(t)
    iv, y, p, R = sol.state(t, side)
    A = ep.leading(model, sector, k, z)
    eps = f.epsilon(z)
    omega = sqrt(A) * float(np.exp(y))
    if sector == "T":
        dlnM = (
            -eps / (2.0 * s)
            + 1.5 * (1.0 + f.wPerturbations(z)) / s
            - 0.5 * (p - 1.0) / s
        )
    else:
        dlnM = -eps / (2.0 * s) - 0.5 * (p - 1.0) / s
    return {
        "z": z,
        "alpha": s * omega,
        "omega": omega,
        "p": p,
        "dalpha_dt": s * omega * p,
        "dlnM": dlnM,
        "dlnM_scale": abs(dlnM) if sector == "T" else eps / (2.0 * s),
        "dln_omega_dz": (p - 1.0) / s,
        "R": R,
        "failed": bool(iv.failed),
    }


def path_failed(sol, t1, t2):
    """True when an interval not accepted holds t1 or t2, or lies between them."""
    lo, hi = min(t1, t2), max(t1, t2)
    return any(iv.failed and iv.tb >= lo and iv.ta <= hi for iv in sol.ivs)


def solve_summary(sol, attempts, q_evals, wall, coord):
    ivs = sol.ivs
    failed = [iv for iv in ivs if iv.failed]
    return {
        "intervals": len(ivs),
        "attempts": attempts,
        "accepted": sum(1 for iv in ivs if iv.accepted),
        "failed_x": [(coord.x(expm1(iv.ta)), coord.x(expm1(iv.tb))) for iv in failed],
        "newton_per_interval": [iv.newton_steps for iv in ivs],
        "newton_total": int(sum(iv.newton_steps for iv in ivs)),
        "q_evaluations": q_evals,
        "wall_best": wall,
        "max_cond": max(iv.cond for iv in ivs),
        "gaps": len(sol.gaps),
    }


def per_interval(sol, coord):
    return [
        {
            "x_hi": coord.x(expm1(iv.ta)),
            "x_lo": coord.x(expm1(iv.tb)),
            "depth": iv.depth,
            "newton": iv.newton_steps,
            "accepted": iv.accepted,
            "cond": iv.cond,
            "trailing": iv.trailing,
            "two_phase": iv.two_phase,
            "two_min_alpha_L": iv.two_omega_L,
            "phase_bound": iv.phase_bound,
        }
        for iv in sol.ivs
    ]


# ------------------------------------------------------------------------------------------
# production's side (read-only)
# ------------------------------------------------------------------------------------------


def production_rho(model, k, z_nodes, sector):
    from ComputeTargets.phase_residual import (
        cached_phase_residual,
        clear_phase_residual_cache,
    )

    best = float("inf")
    tab = None
    for _ in range(REPS):
        clear_phase_residual_cache()
        t0 = time.perf_counter()
        tab, reused = cached_phase_residual(model, k, z_nodes, PROD_SECTOR[sector])
        best = min(best, time.perf_counter() - t0)
        assert not reused
    clear_phase_residual_cache()
    return tab, {
        "wall_best": best,
        "integrand_evaluations": int(tab.evaluations),
        "nodes": int(len(tab)),
    }


def production_omega_dlnM(model, sector, k, z):
    return ep.Lz_omega_dlnM(model, sector, k, z)


def production_dln_omega(model, sector, k, z):
    return ep.dln_omega(model, sector, k, z)


def match(model, sector, z, omega, dln_omega_dz, v, vp):
    """Production's matching formula (TkWKBIntegration.store / GkWKBIntegration.store)."""
    f = model.functions
    s = 1.0 + z
    eps = f.epsilon(z)
    so = sqrt(omega)
    raw_cos = so * v
    if sector == "T":
        cs2 = f.wPerturbations(z)
        raw_sin = (vp + (v / 2.0) * (dln_omega_dz + (eps - 3.0 * (1.0 + cs2)) / s)) / so
    else:
        raw_sin = (vp + (v / 2.0) * (dln_omega_dz + eps / s)) / so
    return sqrt(raw_cos * raw_cos + raw_sin * raw_sin), atan2(raw_cos, raw_sin)


def L_x_phase(model, sector, k, t_from, t_to, per_t):
    """int_{t_from}^{t_to} (1+z)(omega_Lx - sqrt(A)) dt, t_from < t_to, by Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(GL_ORDER)
    n = max(1, int(np.ceil((t_to - t_from) * per_t)))
    edges = np.linspace(t_from, t_to, n + 1)
    acc = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        for u, wg in zip(nodes, weights):
            t = mid + half * u
            z = expm1(t)
            A = ep.leading(model, sector, k, z)
            rest = ep.correction(model, sector, k, z) - 0.5 * ep.schwarzian_x_z_only(
                model, sector, z
            )
            om = sqrt(A + rest)
            acc += wg * half * exp(t) * rest / (om + sqrt(A))
    return acc


# ------------------------------------------------------------------------------------------
# one (model, k, sector, z_top) cell
# ------------------------------------------------------------------------------------------


def run_cell(M, k_inv, sector, ztop_label, facts, stop):
    model, cosmo, units, grid = M["model"], M["cosmo"], M["units"], M["grid"]
    k = k_inv / units.Mpc
    z_top = facts["z_e"][ztop_label]
    z_bot = M["z_bot"]
    coord = Coord(model, sector, k, z_bot, M["z_hi"])
    segs, bps = segments_for(model, cosmo, sector, k, z_bot, z_top, M["standoff"])
    t_bot, t_top = log1p(z_bot), log1p(z_top)
    t_stop = log1p(stop["z"])
    # the reading points
    pts = [("stop", t_stop, None)]
    for i, u in enumerate(bps):
        pts.append((f"bp{i}", u - M["standoff"], "lo"))
    z_eq = float(cosmo.z_matter_radiation_equality)
    if t_bot < log1p(z_eq) < t_top:
        pts.append(("z_eq", log1p(z_eq), None))
    pts.append(("z=0.1", t_bot, None))
    names = [p[0] for p in pts]
    # the solves
    sols = {}
    for degree in DEGREES:
        for tol in cd.TOLS:
            reps = REPS if degree == 24 else 1
            sol, att, qe, wall = solve(model, sector, k, segs, tol, degree, reps)
            reads = {n: read_point(model, sector, k, sol, t, sd) for n, t, sd in pts}
            for n, t, sd in pts:
                # R from the stop to this point uses every interval between them
                reads[n]["R_path_failed"] = path_failed(sol, t_stop, t)
            jumps = []
            for i, u in enumerate(bps):
                lo = read_point(model, sector, k, sol, u - M["standoff"], "lo")
                hi = read_point(model, sector, k, sol, u + M["standoff"], "hi")
                jumps.append(
                    {
                        "u": u,
                        "z": expm1(u),
                        "x": coord.x(expm1(u)),
                        "alpha_jump": hi["alpha"] / lo["alpha"] - 1.0,
                        "dalpha_jump": hi["dalpha_dt"] / lo["dalpha_dt"] - 1.0,
                        "in_domain": True,
                        "failed": lo["failed"] or hi["failed"],
                    }
                )
            budget = sum(
                iv.phase_bound for iv in sol.ivs if iv.tb > t_bot and iv.ta < t_stop
            )
            sols[(degree, tol)] = {
                "sol": sol,
                "summary": solve_summary(sol, att, qe, wall, coord),
                "reads": reads,
                "jumps": jumps,
                "budget": budget,
            }
    # self-convergence
    pairs = {
        "24:1e-10 vs 24:1e-11": ((24, 1e-10), (24, 1e-11)),
        "32:1e-11 vs 24:1e-11": ((32, 1e-11), (24, 1e-11)),
        "32:1e-10 vs 32:1e-11": ((32, 1e-10), (32, 1e-11)),
    }
    selfconv = {}
    for pn, (a, b) in pairs.items():
        ra, rb = sols[a]["reads"], sols[b]["reads"]
        row = {}
        for n in names:
            pa, pb = ra[n], rb[n]
            row[n] = {
                "alpha": pa["alpha"] / pb["alpha"] - 1.0,
                "dlnM": (pa["dlnM"] - pb["dlnM"]) / pb["dlnM_scale"],
                "R_from_stop": (ra["stop"]["R"] - pa["R"])
                - (rb["stop"]["R"] - pb["R"]),
                "failed": pa["failed"] or pb["failed"],
                "R_failed": pa["R_path_failed"] or pb["R_path_failed"],
            }
        selfconv[pn] = row
    # the repair against production, and the matched amplitude
    rho_tab, rho_cost = production_rho(model, k, M["z_nodes"], sector)
    repair = {}
    for tol in cd.TOLS:
        rd = sols[(24, tol)]["reads"]
        st = rd["stop"]
        om_p_s, _ = production_omega_dlnM(model, sector, k, stop["z"])
        dlo_p_s = production_dln_omega(model, sector, k, stop["z"])
        v, vp = (stop["T"], stop["Tprime"]) if sector == "T" else (1.0, 0.0)
        B_p, dT_p = match(model, sector, stop["z"], om_p_s, dlo_p_s, v, vp)
        B_k, dT_k = match(
            model, sector, stop["z"], st["omega"], st["dln_omega_dz"], v, vp
        )
        row = {}
        for n in names:
            pk = rd[n]
            om_p, dlnM_p = production_omega_dlnM(model, sector, k, pk["z"])
            rho_delta = float(rho_tab.delta(stop["z"], pk["z"]))
            R_delta = st["R"] - pk["R"]
            scale = abs(dlnM_p) if sector == "T" else pk["dlnM_scale"]
            row[n] = {
                "R_delta_minus_rho_delta": R_delta - rho_delta,
                "rho_delta": rho_delta,
                "M_ratio_matched": (B_k / B_p) * sqrt(om_p / pk["omega"]) - 1.0,
                "M_ratio_shape": sqrt(om_p / pk["omega"]) - 1.0,
                "dlnM_diff": (pk["dlnM"] - dlnM_p) / scale,
                "omega_rel": pk["omega"] / om_p - 1.0,
                "failed": pk["failed"] or st["failed"],
                "R_failed": pk["R_path_failed"],
            }
        repair[str(tol)] = {
            "points": row,
            "delta_theta_change": dT_k - dT_p,
            "B_ratio": B_k / B_p - 1.0,
            "stop_failed": st["failed"],
        }
    # LambdaCDM's independent check: L_x at x >= 1e3
    check = None
    if M["name"] == "LambdaCDM":
        sol = sols[(24, 1e-11)]["sol"]
        x_bot = coord.x(z_bot)
        xs = [10.0**j for j in range(3, 20) if 10.0**j < x_bot]
        rows = []
        t_a = coord.t_of_x(X_ANCHOR_CHECK)
        ra = read_point(model, sector, k, sol, t_a)
        for x in xs + ["z_eq", "z=0.1"]:
            if x == "z_eq":
                t = log1p(z_eq)
            elif x == "z=0.1":
                t = t_bot
            else:
                t = coord.t_of_x(x)
            if coord.x(expm1(t)) < 1.0e3:
                continue
            rk = read_point(model, sector, k, sol, t)
            z = expm1(t)
            om_x = ep.Lx_omega(model, sector, k, z)
            row = {
                "at": x if isinstance(x, str) else f"x={x:.0e}",
                "x": coord.x(z),
                "alpha_Kc_vs_Lx": rk["omega"] / om_x - 1.0,
            }
            if t < t_a:
                Lx = {d: L_x_phase(model, sector, k, t, t_a, d) for d in GL_PER_T}
                row["R_Kc_minus_Lx_from_1e4"] = (ra["R"] - rk["R"]) - Lx[GL_PER_T[1]]
                row["Lx_quadrature_16_vs_32"] = Lx[GL_PER_T[1]] - Lx[GL_PER_T[0]]
            rows.append(row)
        check = rows
    return {
        "model": M["name"],
        "k_inv_Mpc": k_inv,
        "sector": sector,
        "z_top": ztop_label,
        "z_top_value": z_top,
        "break_points_u": bps,
        "points": names,
        "solves": {
            f"{d}:{t:.0e}": {
                "summary": v["summary"],
                "reads": v["reads"],
                "jumps": v["jumps"],
                "budget": v["budget"],
                "per_interval": per_interval(v["sol"], coord) if d == 24 else None,
            }
            for (d, t), v in sols.items()
        },
        "selfconv": selfconv,
        "repair": repair,
        "production_rho_cost": rho_cost,
        "independent_check": check,
    }


def cell_lines(c):
    key = f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} z_top={c['z_top']}"
    out = []
    for sk, v in c["solves"].items():
        s = v["summary"]
        fx = (
            f"{len(s['failed_x'])} in x {min(b for a, b in s['failed_x']):.4g}..{max(a for a, b in s['failed_x']):.4g}"
            if s["failed_x"]
            else "none"
        )
        j = (
            " ".join(
                f"bp z={jj['z']:.4g}: "
                + (
                    "failed"
                    if jj["failed"]
                    else f"da {jj['alpha_jump']:+.2e} da' {jj['dalpha_jump']:+.2e}"
                )
                for jj in v["jumps"]
            )
            or "no break points"
        )
        out.append(
            f"{key} deg:tol={sk}: intervals {s['intervals']} ({s['attempts']} attempts, {s['accepted']} accepted, failed x {fx}) "
            f"newton {s['newton_total']} Q evals {s['q_evaluations']} maxcond {s['max_cond']:.2e} budget {v['budget']:.2e} | {j}"
        )
    for pn, row in c["selfconv"].items():
        out.append(
            f"    selfconv {pn}: "
            + " | ".join(
                f"{n}: "
                + (
                    "failed"
                    if r["failed"]
                    else f"a {r['alpha']:+.2e} M {r['dlnM']:+.2e}"
                )
                + (" R failed" if r["R_failed"] else f" R {r['R_from_stop']:+.2e}")
                for n, r in row.items()
            )
        )
    for tol, rp in c["repair"].items():
        out.append(
            f"    repair tol={float(tol):.0e}: "
            + (
                "stop's interval failed | "
                if rp["stop_failed"]
                else f"dTheta {rp['delta_theta_change']:+.3e} B {rp['B_ratio']:+.3e} | "
            )
            + " | ".join(
                f"{n}: "
                + (
                    "dR failed"
                    if r["R_failed"]
                    else f"dR {r['R_delta_minus_rho_delta']:+.3e}"
                )
                + (
                    " failed"
                    if r["failed"]
                    else f" M {r['M_ratio_matched']:+.3e} dlnM {r['dlnM_diff']:+.3e} w {r['omega_rel']:+.3e}"
                )
                for n, r in rp["points"].items()
            )
        )
    if c["independent_check"] is not None:
        out.append(
            "    check L_x: "
            + " | ".join(
                f"{r['at']}: a {r['alpha_Kc_vs_Lx']:+.2e}"
                + (
                    f" R {r['R_Kc_minus_Lx_from_1e4']:+.2e} (q {r['Lx_quadrature_16_vs_32']:+.1e})"
                    if "R_Kc_minus_Lx_from_1e4" in r
                    else ""
                )
                for r in c["independent_check"]
            )
        )
    return out


def facts_line(name, k_inv, f):
    return (
        f"{name} k={k_inv:.4e} facts: "
        + " ".join(
            f"z_e{n}={f['z_e'][f'e{n}']:.6e} (x_T {f['x_T'][f'e{n}']:.5g}, x_G {f['x_G'][f'e{n}']:.5g})"
            for n in (2, 3, 4, 6)
        )
        + f" | T stop z={f['T_stop']['z']:.6e} x_T={f['T_stop']['x_T']:.6g} x_G={f['T_stop']['x_G']:.6g} "
        f"wP={f['T_stop']['wP']:.10f} 1-3wP={f['T_stop']['1-3wP']:+.3e} wB={f['T_stop']['wB']:.10f} 1-3wB={f['T_stop']['1-3wB']:+.3e}"
        f" | G stop (est.) z={f['G_stop']['z']:.6e} x_G={f['G_stop']['x_G']:.6g} x_T={f['G_stop']['x_T']:.6g} "
        f"wB={f['G_stop']['wB']:.10f} 1-3wB={f['G_stop']['1-3wB']:+.3e}"
        + " | break points k/aH: "
        + (
            " ".join(f"z={b['z']:.4g}: {b['efolds_subh']:+.3f}" for b in f["bp_efolds"])
            or "none"
        )
    )


def model_bundle(name):
    from Quadrature.integrators.numeric_with_phase_cut import BREAK_POINT_STANDOFF

    model, cosmo, units, grid = build_model(name)
    z_nodes = np.array(grid.as_float_list(), dtype=float)
    return {
        "name": name,
        "model": model,
        "cosmo": cosmo,
        "units": units,
        "grid": grid,
        "z_nodes": z_nodes,
        "z_bot": float(z_nodes.min()),
        "z_hi": float(z_nodes.max()),
        "standoff": float(BREAK_POINT_STANDOFF),
    }


def k_facts(M, k_inv):
    from ComputeTargets.BackgroundModel import _cosmology_break_points

    model, cosmo, units = M["model"], M["cosmo"], M["units"]
    kw, kx, pl = exit_times(cosmo, units, k_inv)
    k = kw.k
    f = model.functions
    ze = {f"e{n}": pl[f"z_exit_subh_e{n}"] for n in (1, 2, 3, 4, 5, 6)}
    xT = {n: k * float(f.cs_tau(z)) for n, z in ze.items()}
    xG = {n: k * float(f.tau(z)) for n, z in ze.items()}
    st = numeric_T_stop(model, M["grid"], kx)
    zs = st["z"]
    cG = Coord(model, "G", k, M["z_bot"], M["z_hi"])
    zG = expm1(cG.t_of_x(xG["e3"] + 2.0 * pi))
    bp = []
    for u in _cosmology_break_points(cosmo, M["z_bot"], M["z_hi"]):
        z = expm1(float(u))
        bp.append(
            {"u": float(u), "z": z, "efolds_subh": log(k * (1.0 + z) / f.Hubble(z))}
        )
    return {
        "z_exit": pl["z_exit"],
        "z_e": ze,
        "z_suph_e5": pl["z_exit_suph_e5"],
        "x_T": xT,
        "x_G": xG,
        "T_stop": {
            "z": zs,
            "x_T": k * float(f.cs_tau(zs)),
            "x_G": k * float(f.tau(zs)),
            "T": st["T"],
            "Tprime": st["Tprime"],
            "z_init_numeric": st["z_init_numeric"],
            "wP": f.wPerturbations(zs),
            "1-3wP": 1.0 - 3.0 * f.wPerturbations(zs),
            "wB": f.wBackground(zs),
            "1-3wB": 1.0 - 3.0 * f.wBackground(zs),
        },
        "G_stop": {
            "z": zG,
            "x_G": k * float(f.tau(zG)),
            "x_T": k * float(f.cs_tau(zG)),
            "wB": f.wBackground(zG),
            "1-3wB": 1.0 - 3.0 * f.wBackground(zG),
            "wP": f.wPerturbations(zG),
            "1-3wP": 1.0 - 3.0 * f.wPerturbations(zG),
            "how": "estimated one cycle below z_e3: x_G = x_G(e3) + 2 pi",
        },
        "bp_efolds": bp,
    }


def q_continuity(M, k_inv, sector, u_b):
    """Production's leading and correction at u_b +- h: the jumps in value, first and second derivative."""
    model, units = M["model"], M["units"]
    k = k_inv / units.Mpc
    lead = ep._LEADING[sector]
    corr = ep._CORRECTION[sector]
    rows = []
    for h in H_LIST:
        row = {"h": h}
        for nm, fn in (("leading", lead), ("correction", corr)):

            def F(u):
                return fn(model, k, expm1(u))

            L1, L2, L3 = F(u_b - h), F(u_b - 2 * h), F(u_b - 3 * h)
            R1, R2, R3 = F(u_b + h), F(u_b + 2 * h), F(u_b + 3 * h)
            # one-sided extrapolations to u_b of the value, the slope and the curvature
            vL, vR = 2 * L1 - L2, 2 * R1 - R2
            dL, dR = (L1 - L2) / h, (R2 - R1) / h
            cL, cR = (L1 - 2 * L2 + L3) / h**2, (R1 - 2 * R2 + R3) / h**2
            sc = max(abs(vL), abs(vR))
            row[nm] = {
                "value_jump_rel": (vR - vL) / sc,
                "slope_jump_rel": (dR - dL) / sc,
                "curv_jump_rel": (cR - cL) / sc,
                "value": 0.5 * (vL + vR),
            }
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--ztop")
    args = ap.parse_args()
    filtered = any(v is not None for v in (args.model, args.k, args.sector, args.ztop))
    t_start = time.perf_counter()
    lines, results, facts_all, qcont = [], [], {}, {}
    for name in MODELS:
        if args.model is not None and args.model != name:
            continue
        M = model_bundle(name)
        lines.append(
            f"{name}: grid {len(M['z_nodes'])} nodes, z {M['z_bot']:.4g}..{M['z_hi']:.6g}; "
            f"z_eq = {float(M['cosmo'].z_matter_radiation_equality):.6g}; standoff {M['standoff']:.0e}"
        )
        if filtered:
            print(lines[-1], flush=True)
        facts_all[name] = {}
        worst = None
        for k_inv in K_INV_MPC:
            if args.k is not None and abs(k_inv / args.k - 1.0) > 1e-6:
                continue
            F = k_facts(M, k_inv)
            facts_all[name][f"{k_inv:.6e}"] = F
            lines.append(facts_line(name, k_inv, F))
            if filtered:
                print(lines[-1], flush=True)
            for sector in ("T", "G"):
                if args.sector is not None and args.sector != sector:
                    continue
                stop = F["T_stop"] if sector == "T" else F["G_stop"]
                for zt in Z_TOPS:
                    if args.ztop is not None and args.ztop != zt:
                        continue
                    c = run_cell(M, k_inv, sector, zt, F, stop)
                    ls = cell_lines(c)
                    lines.extend(ls)
                    if filtered:
                        print("\n".join(ls), flush=True)
                    results.append(c)
                    for sk in ("24:1e-10", "24:1e-11"):
                        for jj in c["solves"][sk]["jumps"]:
                            if jj["failed"]:
                                continue
                            a = abs(jj["alpha_jump"])
                            if worst is None or a > worst[0]:
                                worst = (a, k_inv, sector, jj["u"], zt, sk)
            if not filtered:
                print(
                    f"{name} k={k_inv:.4e} done, {time.perf_counter() - t_start:.1f} s",
                    flush=True,
                )
        if worst is not None:
            a, k_inv, sector, u_b, zt, sk = worst
            rows = q_continuity(M, k_inv, sector, u_b)
            qcont[name] = {
                "largest_alpha_jump": a,
                "k_inv_Mpc": k_inv,
                "sector": sector,
                "u": u_b,
                "z": expm1(u_b),
                "z_top": zt,
                "solve": sk,
                "rows": rows,
            }
            lines.append(
                f"{name} Q continuity at the largest alpha jump read from accepted intervals ({a:.3e}; k={k_inv:.4e}, {sector}, z={expm1(u_b):.6g}, "
                f"z_top={zt}, {sk}):"
            )
            for r in rows:
                lines.append(
                    f"    h={r['h']:.0e}: "
                    + " | ".join(
                        f"{nm}: value {r[nm]['value_jump_rel']:+.3e} slope {r[nm]['slope_jump_rel']:+.3e} curv {r[nm]['curv_jump_rel']:+.3e}"
                        for nm in ("leading", "correction")
                    )
                )
            if filtered:
                print("\n".join(lines[-(len(rows) + 1) :]), flush=True)
    if filtered:
        return
    # the cost, with wall times, apart from the cell lines
    lines.append("")
    lines.append(
        "cost (wall best of three; K_c at degree 24 against production's cached_phase_residual):"
    )
    for c in results:
        pr = c["production_rho_cost"]
        for sk in ("24:1e-10", "24:1e-11"):
            s = c["solves"][sk]["summary"]
            lines.append(
                f"  {c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} z_top={c['z_top']} {sk}: "
                f"K_c {s['wall_best'] * 1e3:.2f} ms, {s['q_evaluations']} Q evals; production rho "
                f"{pr['wall_best'] * 1e3:.2f} ms, {pr['integrand_evaluations']} evals, {pr['nodes']} nodes; "
                f"ratio wall {s['wall_best'] / pr['wall_best']:.3g} evals {s['q_evaluations'] / pr['integrand_evaluations']:.3g}"
            )
    wall = time.perf_counter() - t_start
    lines.append(f"wall time {wall:.1f} s")
    cd.write_json(
        "p2_backgrounds.json",
        {
            "k_inv_Mpc": K_INV_MPC,
            "tols": cd.TOLS,
            "degrees": DEGREES,
            "z_tops": Z_TOPS,
            "facts": facts_all,
            "q_continuity": qcont,
            "results": results,
            "wall_seconds": wall,
        },
        PROV,
    )
    cd.write_text("p2_backgrounds.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
