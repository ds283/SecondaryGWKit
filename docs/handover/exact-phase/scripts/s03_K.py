"""
Prompt 16, step 3: the arm K, the exact non-oscillatory phase as an initial-value problem
(§2.3, §2.4 items 1-7), on the constant-w stand-ins. terms.md fixes its readings; it was written
before this script first ran.

Formulation (terms.md §1). In t = ln(1+z), with alpha = d theta/dt, alpha_lead = (1+z) sqrt(A),
A production's leading term and C_corr its correction (B + C), Kummer's equation
alpha^2 = Q_t - S[alpha]/2, Q_t = (1+z)^2 Q_z - 1/4, is written for y = ln(alpha/alpha_lead),
p = d ln alpha/dt:

    y' = p - (ln alpha_lead)'
    p' = -2 alpha_lead^2 expm1(2y) + 2 (1+z)^2 C_corr - 1/2 + p^2/2
    R' = alpha_lead expm1(y)                      (the phase beyond the leading primitive)

with (ln alpha_lead)' = 1 + (1+z) w'/(2w) - eps for T and 1 - eps for G. Solved by scipy's Radau
(implicit, L-stable, order 5) with the analytic Jacobian, rtol = atol = tol on (y, p, R).

Started at x_s from L_z's data (y = log1p(C/A)/2, p = 1 + (1+z) d ln omega/dz) and from L_x's
(y = log1p((C - {x,z}/2)/A)/2, p = 1 + (1+z) d ln omega_Lx/dz), for x_s in 1e2, 1e3, 1e4, 1e6,
x_prod, at tol = 1e-10 and 1e-11.

Run everything:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s03_K.py
Re-run one cell (prints its summary lines; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s03_K.py --sector T --w 2/9 --xs 1e6
"""

import argparse
import json
import sys
import time
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import Radau  # noqa: E402

import ep_common as ep  # noqa: E402

SCRIPT = Path(__file__).resolve()

#: terms.md §2
TOLS = (1.0e-10, 1.0e-11)

#: terms.md §3: the band is BAND_FACTOR x tol
BAND_FACTOR = 10.0

#: terms.md §4 reading 2: the admixture fit needs at least this many points
ADMIX_MIN_POINTS = 12

#: at most this many genuine step points enter the admixture fit (every j-th, in step order)
ADMIX_MAX_POINTS = 600

#: the cost run is timed best of three, unless one run takes longer than this (then once)
COST_SINGLE_RUN_SECONDS = 10.0

STARTS = ("Lz", "Lx")


class KummerK:
    """The right-hand side and Jacobian of terms.md §1's system, on a production-shaped model."""

    def __init__(self, model, sector, k):
        self.model = model
        self.sector = sector
        self.k = k
        self.nrhs = 0

    def rates(self, t):
        z = expm1(t)
        s = exp(t)
        f = self.model.functions
        A = ep.leading(self.model, self.sector, self.k, z)
        C = ep.correction(self.model, self.sector, self.k, z)
        eps = f.epsilon(z)
        if self.sector == "T":
            w = f.wPerturbations(z)
            w1 = f.d_wPerturbations_dz(z)
            rl1 = 1.0 + s * w1 / (2.0 * w) - eps
        else:
            rl1 = 1.0 - eps
        return s * sqrt(A), rl1, 2.0 * s * s * C - 0.5

    def rhs(self, t, Y):
        self.nrhs += 1
        y, p, _R = Y
        a, rl1, qr = self.rates(t)
        return np.array(
            [p - rl1, -2.0 * a * a * expm1(2.0 * y) + qr + 0.5 * p * p, a * expm1(y)]
        )

    def jac(self, t, Y):
        y, p, _R = Y
        a, _rl1, _qr = self.rates(t)
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [-4.0 * a * a * exp(2.0 * y), p, 0.0],
                [a * exp(y), 0.0, 0.0],
            ]
        )

    def start(self, z, which):
        """(y, p) from L_z's or L_x's data at z."""
        s = 1.0 + z
        A = ep.leading(self.model, self.sector, self.k, z)
        C = ep.correction(self.model, self.sector, self.k, z)
        if which == "Lz":
            y = 0.5 * log1p(C / A)
            p = 1.0 + s * ep.dln_omega(self.model, self.sector, self.k, z)
            return y, p
        S, dS = ep.schwarzian_x_z(self.model, self.sector, z)
        rest = C - 0.5 * S
        W2 = A + rest
        Q = ep.omega_sq(self.model, self.sector, self.k, z)
        dQ = 2.0 * Q * ep.dln_omega(self.model, self.sector, self.k, z)
        dlnW = (dQ - 0.5 * dS) / (2.0 * W2)
        return 0.5 * log1p(rest / A), 1.0 + s * dlnW

    def readings(self, t, Y):
        """omega (in z), d ln M/dz, at the state Y."""
        z = expm1(t)
        s = exp(t)
        y, p, _R = Y
        A = ep.leading(self.model, self.sector, self.k, z)
        f = self.model.functions
        eps = f.epsilon(z)
        if self.sector == "T":
            w = f.wPerturbations(z)
            dlnM = -eps / (2.0 * s) + 1.5 * (1.0 + w) / s - 0.5 * (p - 1.0) / s
        else:
            dlnM = -eps / (2.0 * s) - 0.5 * (p - 1.0) / s
        return sqrt(A) * exp(y), dlnM


def integrate(sys_, t0, Y0, t_stops, tol, record_steps=True):
    """
    Integrate from t0 through each of t_stops in turn (ascending t), restarting the stepper at each
    stop so that the state there is the solver's own, never interpolated. Returns the stop states,
    every accepted step (t, Y), and the counters.
    """
    t, Y = t0, np.array(Y0, dtype=float)
    stops, steps = [], []
    nsteps = nfev = njev = nlu = 0
    status = "ok"
    for tb in t_stops:
        if tb <= t:
            stops.append((t, Y.copy(), nsteps))
            continue
        solver = Radau(sys_.rhs, t, Y, tb, rtol=tol, atol=tol, jac=sys_.jac)
        while solver.status == "running":
            msg = solver.step()
            if solver.status == "failed":
                status = f"failed at t={solver.t:.6g}: {msg}"
                break
            nsteps += 1
            if record_steps:
                steps.append((solver.t, solver.y.copy(), nsteps))
        nfev += solver.nfev
        njev += solver.njev
        nlu += solver.nlu
        if status != "ok":
            break
        t, Y = solver.t, solver.y.copy()
        stops.append((t, Y.copy(), nsteps))
    return {
        "stops": stops,
        "steps": steps,
        "nsteps": nsteps,
        "nfev": nfev,
        "njev": njev,
        "nlu": nlu,
        "status": status,
    }


def t_of_x(sector, w, x):
    return log1p(ep.z_of_x(sector, w, x))


def admixture(ref, pts, x_s):
    """terms.md §4 reading 2 (a): least squares on the genuine points with e^3 <= x <= x_s."""
    sel = [
        (x, e, th) for (x, e, th) in pts if ep.HANDOVER_X_LO <= x <= x_s * (1 + 1e-12)
    ]
    if len(sel) < ADMIX_MIN_POINTS:
        return None, len(sel)
    xs = np.array([v[0] for v in sel])
    es = np.array([v[1] for v in sel])
    c2t = np.array([float(mp.cos(2 * v[2])) for v in sel])
    s2t = np.array([float(mp.sin(2 * v[2])) for v in sel])
    cols = [xs ** (-2.0 * j) for j in range(5)] + [c2t, s2t]
    M = np.stack(cols, axis=1)
    scale = np.max(np.abs(M), axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(M / scale, es, rcond=None)
    coef = coef / scale
    return float(np.hypot(coef[5], coef[6])), len(sel)


def run_cell(model, ref, sector, w, k, x_s, x_bottom, which, tol):
    sys_ = KummerK(model, sector, k)
    grid = ep.reading_grid(x_s)
    t_s = t_of_x(sector, w, x_s)
    z_s = expm1(t_s)
    y0, p0 = sys_.start(z_s, which)
    Y0 = [y0, p0, 0.0]
    r_s = ref.at_z(z_s)
    # the start data's error
    om0, dM0 = sys_.readings(t_s, Y0)
    delta_s = abs(ep.rel_err(om0, r_s["omega"]))

    # readings run: stop at every reading point
    t_stops = [t_of_x(sector, w, x) for x in grid if x < x_s]
    t0 = time.perf_counter()
    run = integrate(sys_, t_s, Y0, t_stops, tol)
    wall_read = time.perf_counter() - t0
    readings = []
    for (t, Y, n), x_nom in zip(
        [(t_s, np.array(Y0), 0)] + run["stops"], [x_s] + [x for x in grid if x < x_s]
    ):
        z = expm1(t)
        r = ref.at_z(z)
        om, dM = sys_.readings(t, Y)
        E = float(mp.mpf(Y[2]) - (r_s["rho"] - r["rho"]))
        readings.append(
            {
                "x_nominal": x_nom,
                "x": float(r["x"]),
                "e_omega": ep.rel_err(om, r["omega"]),
                "e_dlnM": ep.dlnM_err(dM, r),
                "E": E,
                "n_steps": n,
            }
        )
    # admixture over every genuine point of the readings run
    # (the window is selected in t, and at most ADMIX_MAX_POINTS of the genuine points are used,
    # every j-th in step order, so that the 40-digit reference is not evaluated at 1e5 steps)
    t_lo, t_hi = t_s, t_of_x(sector, w, ep.HANDOVER_X_LO)
    inwin = [st for st in run["steps"] if t_lo <= st[0] <= t_hi]
    stride = max(1, -(-len(inwin) // ADMIX_MAX_POINTS))
    pts = []
    for t, Y, _n in inwin[::stride]:
        z = expm1(t)
        r = ref.at_z(z)
        if not (ep.HANDOVER_X_LO <= float(r["x"]) <= x_s * (1 + 1e-12)):
            continue
        om, _ = sys_.readings(t, Y)
        pts.append((float(r["x"]), ep.rel_err(om, r["omega"]), r["x"] + r["rho"]))
    a, npts = admixture(ref, pts, x_s)
    npts_genuine = len(inwin)

    # cost run: no reading stops; to x_bottom (the residual table's span), then to x = 1
    cost = None
    best = float("inf")
    for _rep in range(3):
        if _rep > 0 and best > COST_SINGLE_RUN_SECONDS:
            break
        sc = KummerK(model, sector, k)
        tb1 = t_of_x(sector, w, x_bottom)
        tb2 = t_of_x(sector, w, 1.0)
        t0 = time.perf_counter()
        r1 = integrate(sc, t_s, Y0, [tb1], tol, record_steps=False)
        w1 = time.perf_counter() - t0
        r2 = (
            integrate(
                sc,
                r1["stops"][-1][0],
                r1["stops"][-1][1],
                [tb2],
                tol,
                record_steps=False,
            )
            if r1["status"] == "ok"
            else None
        )
        w2 = time.perf_counter() - t0
        if w2 < best:
            best = w2
            cost = {
                "to_x_bottom": {
                    "steps": r1["nsteps"],
                    "nfev": r1["nfev"],
                    "njev": r1["njev"],
                    "nlu": r1["nlu"],
                    "wall": w1,
                    "status": r1["status"],
                },
                "to_x_1": {
                    "steps": r1["nsteps"] + (r2["nsteps"] if r2 else 0),
                    "nfev": r1["nfev"] + (r2["nfev"] if r2 else 0),
                    "wall": w2,
                    "status": r2["status"] if r2 else r1["status"],
                },
            }
    r_end = ref.at_z(expm1(t_of_x(sector, w, 1.0)))
    cycles = float((r_s["x"] + r_s["rho"] - r_end["x"] - r_end["rho"]) / (2 * mp.pi))
    cost["cycles_x_s_to_1"] = cycles
    cost["steps_per_cycle"] = cost["to_x_1"]["steps"] / cycles

    # terms.md readings, per cell
    B = BAND_FACTOR * tol
    ho = [r for r in readings if 19.0 * (1 - 1e-9) <= r["x"] <= ep.HANDOVER_X_HI]
    ratios = []
    for r in ho:
        ratios.append(abs(r["e_omega"]) / B)
        ratios.append(abs(r["e_dlnM"]) / B)
        ratios.append(abs(r["E"]) / (B * max(1, r["n_steps"])))
    exact_ho = (
        bool(ho)
        and all(v <= 1.0 for v in ratios if v == v)
        and all(v == v for v in ratios)
    )
    below_1e7 = bool(ho) and all(
        max(abs(r["e_omega"]), abs(r["e_dlnM"]), abs(r["E"])) < 1e-7 for r in ho
    )
    # the floor
    mvals = [max(abs(r["e_omega"]), abs(r["e_dlnM"])) for r in readings]
    j0 = next((j for j, v in enumerate(mvals) if v <= B), None)
    if j0 is None:
        floor = x_s
        floor_note = "never within tolerance"
    else:
        bad = [
            readings[j]["x_nominal"]
            for j in range(j0 + 1, len(readings))
            if not (mvals[j] <= B)
        ]
        if run["status"] != "ok":
            bad.append(readings[-1]["x_nominal"])
        floor = max(bad) if bad else None
        floor_note = "none above x = 1" if floor is None else ""
    return {
        "x_s": x_s,
        "start": which,
        "tol": tol,
        "status": run["status"],
        "delta_s": delta_s,
        "admixture": a,
        "admixture_points": npts,
        "admixture_points_in_window": npts_genuine,
        "readings": readings,
        "readings_run": {
            "steps": run["nsteps"],
            "nfev": run["nfev"],
            "njev": run["njev"],
            "nlu": run["nlu"],
            "wall": wall_read,
        },
        "cost": cost,
        "exact_at_handover": exact_ho,
        "worst_ratio_at_handover": max(
            [v for v in ratios if v == v], default=float("nan")
        ),
        "handover_below_1e-7": below_1e7,
        "floor": floor,
        "floor_note": floor_note,
        "floor_in_window": floor is not None
        and ep.HANDOVER_X_LO <= floor <= ep.HANDOVER_X_HI,
    }


def cell_lines(key, c):
    out = []
    rd = {r["x_nominal"]: r for r in c["readings"]}
    cols = []
    for x in ep.READ_X:
        if x in rd:
            r = rd[x]
            cols.append(
                f"x={x:g}: w {r['e_omega']:+.3e} M {r['e_dlnM']:+.3e} E {r['E']:+.3e}"
            )
    a = "n/a" if c["admixture"] is None else f"{c['admixture']:.3e}"
    fl = c["floor_note"] if c["floor"] is None or c["floor_note"] else f"{c['floor']:g}"
    out.append(
        f"{key} start={c['start']} x_s={c['x_s']:.4g} tol={c['tol']:.0e}: status={c['status']} delta_s={c['delta_s']:.3e} "
        f"admixture={a} (n={c['admixture_points']}) steps={c['cost']['to_x_1']['steps']} cycles={c['cost']['cycles_x_s_to_1']:.4g} "
        f"steps/cycle={c['cost']['steps_per_cycle']:.4e} exact@handover={c['exact_at_handover']} worst/band={c['worst_ratio_at_handover']:.3g} "
        f"<1e-7={c['handover_below_1e-7']} floor={fl}"
    )
    out.append("    " + " | ".join(cols))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector")
    ap.add_argument("--w")
    ap.add_argument("--xs", type=float)
    args = ap.parse_args()
    s02 = json.loads((ep.OUT / "s02_control_and_Lx.json").read_text())
    s01 = json.loads((ep.OUT / "s01_references.json").read_text())
    xprod = s01["x_prod"]["k=1e+05/Mpc"]
    xprod = {"T": float(xprod["x_prod_T"]), "G": float(xprod["x_prod_G"])}
    filtered = args.sector is not None
    t_start = time.perf_counter()
    results, lines = {}, []
    for label, w in ep.W_CASES:
        if filtered and args.w != label:
            continue
        for sector in ep.SECTORS:
            if filtered and args.sector != sector:
                continue
            key = f"{sector} w={label}"
            model = ep.ConstWModel(w)
            k = ep.k_for(sector, w)
            ref = ep.Reference(sector, w)
            cost02 = s02["results"][key]["cost"]
            cells = []
            for xs_label, x_s in [
                ("1e+02", 1e2),
                ("1e+03", 1e3),
                ("1e+04", 1e4),
                ("1e+06", 1e6),
                ("x_prod", xprod[sector]),
            ]:
                if (
                    filtered
                    and args.xs is not None
                    and not (abs(x_s / args.xs - 1) < 1e-9)
                ):
                    continue
                x_bottom = cost02[xs_label]["production_residual"]["x_bottom"]
                for which in STARTS:
                    for tol in ep_tols():
                        c = run_cell(
                            model, ref, sector, w, k, x_s, x_bottom, which, tol
                        )
                        c["x_s_label"] = xs_label
                        c["residual_cost"] = cost02[xs_label]["production_residual"]
                        c["Lx_residual_cost"] = cost02[xs_label]["Lx_residual"]
                        c["ratio_wall_to_residual"] = (
                            c["cost"]["to_x_bottom"]["wall"]
                            / c["residual_cost"]["wall_seconds_best"]
                        )
                        c["ratio_evals_to_residual"] = (
                            c["cost"]["to_x_bottom"]["nfev"]
                            / c["residual_cost"]["integrand_evaluations"]
                        )
                        cells.append(c)
                        ls = cell_lines(key, c)
                        lines.extend(ls)
                        print("\n".join(ls), flush=True)
            results[key] = cells
    if filtered:
        return
    lines.append(f"wall time {time.perf_counter() - t_start:.1f} s")
    ep.write_json(
        "s03_K.json",
        {"tols": TOLS, "band_factor": BAND_FACTOR, "results": results},
        SCRIPT,
    )
    ep.write_text("s03_K.txt", lines, SCRIPT)
    print(lines[-1])


def ep_tols():
    return TOLS


if __name__ == "__main__":
    main()
