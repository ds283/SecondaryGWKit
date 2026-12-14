"""
Prompt 16, step 5 (§2.6): the four arms on production's own LambdaCDM background, which has no
exact reference.

The model is the one main.py builds, assembled without Ray or a store:
- LambdaCDM(Planck2018) on the version-2 source grid;
- compute_background's undecorated function;
- a BackgroundModel populated through the shared values_from_payload, as
  ComputeTargets/tests/test_background_tau.py's _offline_model does.

For k = 1e5 and 3e8 /Mpc, each sector, from x_prod (z = 0.1) down to x = 2, it runs:
- L_z: production's sqrt(Q_z);
- L_x: Q_z - {x,z}/2, with {x,z} from w'' and eps' only;
- K: from L_z's data, at both tolerances. L_x's start needs w''', which LambdaCDM does not supply;
- K_c at both tolerances.

It reports the pairwise differences in omega and in the phase. The phase is measured as the
residual beyond the leading primitive, accumulated from x_prod:
- for L_z and L_x, by Gauss-Legendre in t of (1+z)(omega - sqrt(A)), written without cancellation
  as (1+z) rest/(omega + sqrt(A)), at two panel densities;
- K's and K_c's own R.

Run:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s05_lcdm.py
"""

import json
import sys
import time
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import ep_common as ep  # noqa: E402
import s03_K  # noqa: E402
import s04_Kc  # noqa: E402

SCRIPT = Path(__file__).resolve()
TOLS = (1.0e-10, 1.0e-11)
K_INV_MPC = (1.0e5, 3.0e8)
READ_X = (1.0e7, 1.0e5, 1.0e4, 1.0e3, 400.0, 100.0, 19.0, 10.0, 5.0, 2.0)
#: Gauss-Legendre panels per unit t for the L arms' phase, and the check at twice that
GL_ORDER = 12
GL_PER_T = (16, 32)


def build_model():
    from ComputeTargets.BackgroundModel import BackgroundModel, compute_background
    from ComputeTargets.tests.wkb_reference import (
        PRODUCTION_Z_END,
        SOURCE_GRID_V2,
        source_grid_redshifts,
    )
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    cosmo = LambdaCDM(store_id=0, units=units, params=Planck2018())
    grid = source_grid_redshifts(SOURCE_GRID_V2, cosmology=cosmo)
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
    return model, units, PRODUCTION_Z_END, grid


class Coord:
    """x(z) = k cs_tau(z) (T) or k tau(z) (G) on the model's own tables, and its inverse."""

    def __init__(self, model, sector, k, z_lo, z_hi):
        self.f = model.functions.cs_tau if sector == "T" else model.functions.tau
        self.k = k
        self.t_lo, self.t_hi = log1p(z_lo), log1p(z_hi)

    def x(self, z):
        return self.k * float(self.f(z))

    def t_of_x(self, x):
        g = lambda t: log(self.x(expm1(t))) - log(x)  # noqa: E731
        return brentq(g, self.t_lo, self.t_hi, xtol=1e-15, rtol=1e-15, maxiter=400)


def L_rest(model, sector, k, z, arm):
    C = ep.correction(model, sector, k, z)
    if arm == "Lz":
        return C
    return C - 0.5 * ep.schwarzian_x_z_only(model, sector, z)


def L_omega(model, sector, k, z, arm):
    A = ep.leading(model, sector, k, z)
    W2 = A + L_rest(model, sector, k, z, arm)
    return sqrt(W2) if W2 > 0 else float("nan")


def L_phase(model, sector, k, t_points, t_top, arm, per_t):
    """R_L(t) = int_{t_top}^{t} (1+z) (omega_L - sqrt(A)) dt' (t descending from t_top)."""
    nodes, weights = np.polynomial.legendre.leggauss(GL_ORDER)
    out, acc, upper = [], 0.0, t_top
    for tp in t_points:
        n = max(1, int(np.ceil((upper - tp) * per_t)))
        edges = np.linspace(upper, tp, n + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for u, wg in zip(nodes, weights):
                t = mid + half * u
                z = expm1(t)
                A = ep.leading(model, sector, k, z)
                rest = L_rest(model, sector, k, z, arm)
                om = sqrt(A + rest)
                acc += wg * half * exp(t) * rest / (om + sqrt(A))
        out.append(acc)
        upper = tp
    return out


def K_run(model, sector, k, t_top, t_points, tol):
    sys_ = s03_K.KummerK(model, sector, k)
    z0 = expm1(t_top)
    y0, p0 = sys_.start(z0, "Lz")
    t0 = time.perf_counter()
    run = s03_K.integrate(sys_, t_top, [y0, p0, 0.0], t_points, tol, record_steps=False)
    wall = time.perf_counter() - t0
    oms, Rs = [], []
    for t, Y, _n in run["stops"]:
        om, _ = sys_.readings(t, Y)
        oms.append(om)
        Rs.append(float(Y[2]))
    return {
        "omega": oms,
        "R": Rs,
        "steps": run["nsteps"],
        "nfev": run["nfev"],
        "wall": wall,
        "status": run["status"],
    }


def Kc_run(model, sector, k, t_top, t_bot, t_points, x_top, tol, coord):
    n0 = int(np.ceil(np.log10(x_top) - 1e-12))
    t0 = time.perf_counter()
    ivs, attempts, q_evals = s04_Kc.solve_domain(
        model, sector, k, t_top, t_bot, n0, tol
    )
    wall = time.perf_counter() - t0
    R0 = 0.0
    for iv in ivs:
        P = iv.interp(iv.a * np.expm1(iv.y)).integ(lbnd=iv.ta)
        iv.R, iv.R0 = P, R0
        R0 = R0 + float(P(iv.tb))
        iv.Y = iv.interp(iv.y)
    # t increases downward in x; ivs sorted by ta ascending
    oms, Rs, failed = [], [], []
    for t in t_points:
        iv = next(v for v in ivs if v.ta - 1e-14 <= t <= v.tb + 1e-14)
        z = expm1(t)
        oms.append(sqrt(ep.leading(model, sector, k, z)) * exp(float(iv.Y(t))))
        Rs.append(iv.R0 + float(iv.R(t)))
        failed.append(bool(iv.failed))
    lowest = None
    for iv in ivs:
        if not iv.accepted:
            break
        lowest = coord.x(expm1(iv.tb))
    conds = [
        {
            "x_upper": coord.x(expm1(iv.ta)),
            "x_lower": coord.x(expm1(iv.tb)),
            "cond": iv.cond,
            "two_omega_L": iv.two_omega_L,
            "accepted": iv.accepted,
            "newton_steps": iv.newton_steps,
        }
        for iv in ivs
    ]
    bad = [c["x_upper"] for c in conds if (not c["accepted"]) or c["cond"] > 1e12]
    return {
        "omega": oms,
        "R": Rs,
        "interval_failed": failed,
        "intervals": len(ivs),
        "attempts": attempts,
        "q_evals": q_evals,
        "wall": wall,
        "x_lowest_accepted_run": lowest,
        "x_cond": max(bad) if bad else None,
        "per_interval": conds,
    }


def main():
    t_start = time.perf_counter()
    model, units, zend, grid = build_model()
    z_nodes = np.array(grid.as_float_list(), dtype=float)
    z_lo, z_hi = float(z_nodes.min()), float(z_nodes.max())
    results, lines = {}, []
    lines.append(
        f"LambdaCDM Planck2018, version-2 grid ({len(z_nodes)} nodes, z {z_lo:.4g}..{z_hi:.4g}), zend = {zend}"
    )
    for k_inv in K_INV_MPC:
        k = k_inv / units.Mpc
        for sector in ep.SECTORS:
            key = f"k={k_inv:.0e}/Mpc {sector}"
            coord = Coord(model, sector, k, zend, z_hi)
            t_top = log1p(zend)
            x_top = coord.x(zend)
            xs = [x for x in READ_X if x < x_top]
            t_points = [coord.t_of_x(x) for x in xs]
            t_bot = t_points[-1]
            # L arms
            om = {"Lz": [], "Lx": []}
            for t in t_points:
                z = expm1(t)
                for arm in om:
                    om[arm].append(L_omega(model, sector, k, z, arm))
            Rl = {
                arm: {
                    d: L_phase(model, sector, k, t_points, t_top, arm, d)
                    for d in GL_PER_T
                }
                for arm in ("Lz", "Lx")
            }
            K = {tol: K_run(model, sector, k, t_top, t_points, tol) for tol in TOLS}
            Kc = {
                tol: Kc_run(model, sector, k, t_top, t_bot, t_points, x_top, tol, coord)
                for tol in TOLS
            }
            ref_om = K[TOLS[1]]["omega"]
            ref_R = K[TOLS[1]]["R"]
            rows = []
            for i, x in enumerate(xs):
                row = {"x": x, "z": expm1(t_points[i])}
                row["omega_K_tight"] = ref_om[i]
                row["d_omega"] = {
                    "Lz-K": om["Lz"][i] / ref_om[i] - 1.0,
                    "Lx-K": om["Lx"][i] / ref_om[i] - 1.0,
                    "K(1e-10)-K(1e-11)": K[TOLS[0]]["omega"][i] / ref_om[i] - 1.0,
                    "Kc(1e-11)-K": Kc[TOLS[1]]["omega"][i] / ref_om[i] - 1.0,
                    "Kc(1e-10)-Kc(1e-11)": Kc[TOLS[0]]["omega"][i]
                    / Kc[TOLS[1]]["omega"][i]
                    - 1.0,
                    "Lz-Lx": om["Lz"][i] / om["Lx"][i] - 1.0,
                }
                row["d_phase"] = {
                    "Lz-K": Rl["Lz"][GL_PER_T[1]][i] - ref_R[i],
                    "Lx-K": Rl["Lx"][GL_PER_T[1]][i] - ref_R[i],
                    "K(1e-10)-K(1e-11)": K[TOLS[0]]["R"][i] - ref_R[i],
                    "Kc(1e-11)-K": Kc[TOLS[1]]["R"][i] - ref_R[i],
                    "Kc(1e-10)-Kc(1e-11)": Kc[TOLS[0]]["R"][i] - Kc[TOLS[1]]["R"][i],
                    "Lz-Lx": Rl["Lz"][GL_PER_T[1]][i] - Rl["Lx"][GL_PER_T[1]][i],
                }
                row["L_phase_quadrature_check"] = {
                    arm: Rl[arm][GL_PER_T[1]][i] - Rl[arm][GL_PER_T[0]][i]
                    for arm in ("Lz", "Lx")
                }
                row["Kc_interval_failed"] = Kc[TOLS[1]]["interval_failed"][i]
                rows.append(row)
            results[key] = {
                "x_top": x_top,
                "rows": rows,
                "K": {
                    str(t): {
                        kk: v for kk, v in K[t].items() if kk not in ("omega", "R")
                    }
                    for t in TOLS
                },
                "Kc": {
                    str(t): {
                        kk: v for kk, v in Kc[t].items() if kk not in ("omega", "R")
                    }
                    for t in TOLS
                },
            }
            lines.append(f"{key}: x_top = {x_top:.10e}")
            for t in TOLS:
                lines.append(
                    f"   K tol={t:.0e}: steps {K[t]['steps']} nfev {K[t]['nfev']} wall {K[t]['wall']:.3f} s status {K[t]['status']}"
                )
                xl = Kc[t]["x_lowest_accepted_run"]
                xc = Kc[t]["x_cond"]
                lines.append(
                    f"   Kc tol={t:.0e}: intervals {Kc[t]['intervals']} attempts {Kc[t]['attempts']} wall {Kc[t]['wall']:.3f} s "
                    f"accepted down to x = {'none' if xl is None else f'{xl:.4g}'}; x_cond = {'none' if xc is None else f'{xc:.4g}'}"
                )
            names = list(rows[0]["d_omega"].keys())
            lines.append("   omega, relative differences:")
            lines.append("   " + "x".rjust(10) + "".join(n.rjust(22) for n in names))
            for r in rows:
                lines.append(
                    "   "
                    + f"{r['x']:10.4g}"
                    + "".join(f"{r['d_omega'][n]:+22.3e}" for n in names)
                    + ("   (Kc interval failed)" if r["Kc_interval_failed"] else "")
                )
            lines.append("   phase from x_top, differences in radians:")
            lines.append("   " + "x".rjust(10) + "".join(n.rjust(22) for n in names))
            for r in rows:
                lines.append(
                    "   "
                    + f"{r['x']:10.4g}"
                    + "".join(f"{r['d_phase'][n]:+22.3e}" for n in names)
                    + (
                        f"   (L quadrature 16 vs 32 per unit t: Lz {r['L_phase_quadrature_check']['Lz']:+.1e},"
                        f" Lx {r['L_phase_quadrature_check']['Lx']:+.1e})"
                    )
                )
            print("\n".join(lines[-(2 * len(rows) + 9) :]), flush=True)
    lines.append(f"wall time {time.perf_counter() - t_start:.1f} s")
    shas = {
        "s03_K.py": ep.sha256_of(Path(s03_K.__file__)),
        "s04_Kc.py": ep.sha256_of(Path(s04_Kc.__file__)),
    }
    lines.insert(
        0,
        f"imports s03_K.py sha256 {shas['s03_K.py']}, s04_Kc.py sha256 {shas['s04_Kc.py']}",
    )
    ep.write_json(
        "s05_lcdm.json",
        {"imports_sha256": shas, "tols": TOLS, "results": results},
        SCRIPT,
    )
    ep.write_text("s05_lcdm.txt", lines, SCRIPT)
    print(lines[-1])


if __name__ == "__main__":
    main()
