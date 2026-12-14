"""
Prompt 16, step 4: the arm K_c (§6), the exact non-oscillatory phase by Chebyshev collocation with
no boundary condition, on the constant-w stand-ins. terms.md fixes its readings; it was written
before this script first ran.

The equation (terms.md §1): Kummer's equation for alpha = d theta/dt in t = ln(1+z), written for
y = ln(alpha/alpha_lead), alpha_lead = (1+z) sqrt(A):

    F(y) = expm1(2y) - ((1+z)^2 C_corr - 1/4)/alpha_lead^2 + S[r]/(2 alpha_lead^2) = 0,
    r = ln alpha = ln alpha_lead + y,  S[r] = r'' - r'^2/2,

the derivatives of r taken spectrally on each interval. Before differentiating, the straight line
through ln alpha_lead at the interval's centre with production's slope there,
1 + (1+z) w'/(2w) - eps (T) or 1 - eps (G), is taken out and its derivative added back exactly.
At constant w ln alpha_lead is exactly that line, so no rounding of its size enters S.

Newton from y_0 = log1p(C/A)/2 (y_0 = -ln 2 where Q_z <= A/4) on Chebyshev-Lobatto nodes, degree
24, no boundary condition. The domain x_prod .. 1 starts as one interval per decade of x, uniform
in t. An interval not accepted is bisected, to at most 6 levels. The fixed-point variant runs on
the final intervals. At tol = 1e-10 and 1e-11.

Run everything:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s04_Kc.py
Re-run one cell (prints its summary lines; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s04_Kc.py --sector T --w 2/9
"""

import argparse
import json
import sys
import time
from math import ceil, exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as npcheb  # noqa: E402

import ep_common as ep  # noqa: E402

# A failed interval's Newton iterate may overflow; its values are reported as they come out
# (inf or nan), and the warnings are not printed.
np.seterr(all="ignore")

SCRIPT = Path(__file__).resolve()

TOLS = (1.0e-10, 1.0e-11)
BAND_FACTOR = 10.0
DEGREE = 24
MAX_DEPTH = 6
NEWTON_MAX = 30
FP_MAX = 500
FP_DIVERGE_RUN = 10
TRAILING = 3
COND_LIMIT = 1.0e12
ADMIX_MIN_POINTS = 12
ADMIX_MAX_POINTS = 600


def cheb_D(n):
    """Trefethen's Chebyshev differentiation matrix on the Lobatto nodes x_j = cos(pi j/n)."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.ones(n + 1)
    c[0] = c[-1] = 2.0
    c = c * (-1.0) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return x, D


XI, DXI = cheb_D(DEGREE)
D2XI = DXI @ DXI


def cheb_coeffs(values):
    """Chebyshev coefficients of the interpolant through values at XI (ordered as XI)."""
    n = len(values) - 1
    v = np.asarray(values, dtype=float)
    ext = np.concatenate([v, v[-2:0:-1]])
    F = np.real(np.fft.fft(ext)) / n
    a = F[: n + 1].copy()
    a[0] /= 2.0
    a[n] /= 2.0
    return a


class Interval:
    def __init__(self, model, sector, k, ta, tb, depth):
        self.ta, self.tb, self.depth = ta, tb, depth
        L = tb - ta
        self.L = L
        # XI runs 1 .. -1; map so that node 0 is tb (largest t, smallest x) and node n is ta
        self.t = ta + (XI + 1.0) * L / 2.0
        self.D1 = DXI * (2.0 / L)
        self.D2 = D2XI * (2.0 / L) ** 2
        f = model.functions
        a, Cq, rl = [], [], []
        for t in self.t:
            z = expm1(t)
            s = exp(t)
            A = ep.leading(model, sector, k, z)
            C = ep.correction(model, sector, k, z)
            a.append(s * sqrt(A))
            Cq.append(s * s * C - 0.25)
            rl.append(C / A)
        self.a = np.array(a)
        self.qr = np.array(Cq)
        self.c_over_a = np.array(rl)
        self.q_evals = DEGREE + 1
        # the straight line through ln alpha_lead at the centre, with production's slope there
        tc = 0.5 * (ta + tb)
        zc, sc = expm1(tc), exp(tc)
        if sector == "T":
            g = (
                1.0
                + sc * f.d_wPerturbations_dz(zc) / (2.0 * f.wPerturbations(zc))
                - f.epsilon(zc)
            )
        else:
            g = 1.0 - f.epsilon(zc)
        self.q_evals += 1
        ln_a = np.log(self.a)
        Ac = ep.leading(model, sector, k, zc)
        line = log(sc * sqrt(Ac)) + g * (self.t - tc)
        self.g = g
        self.rest = ln_a - line  # exactly zero at constant w, up to rounding

    def residual(self, y):
        u = self.rest + y
        r1 = self.g + self.D1 @ u
        r2 = self.D2 @ u
        S = r2 - 0.5 * r1 * r1
        a2 = self.a * self.a
        return np.expm1(2.0 * y) - self.qr / a2 + S / (2.0 * a2), r1

    def jacobian(self, y, r1):
        a2 = self.a * self.a
        return np.diag(2.0 * np.exp(2.0 * y)) + (self.D2 - r1[:, None] * self.D1) / (
            2.0 * a2[:, None]
        )

    def y0(self):
        y = np.empty_like(self.a)
        for i, ca in enumerate(self.c_over_a):
            y[i] = 0.5 * log1p(ca) if ca > -0.75 else -log(2.0)
        return y

    def newton(self, tol):
        y = self.y0()
        self.newton_steps = 0
        self.converged = False
        cond = None
        for it in range(NEWTON_MAX):
            F, r1 = self.residual(y)
            J = self.jacobian(y, r1)
            try:
                dy = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dy)):
                break
            y = y + dy
            self.newton_steps = it + 1
            F2, r1b = self.residual(y)
            if np.max(np.abs(dy)) <= tol and np.max(np.abs(F2)) <= tol:
                self.converged = True
                break
        F, r1 = self.residual(y)
        J = self.jacobian(y, r1)
        cond = float(np.linalg.cond(J))
        self.y = y
        self.r1 = r1
        self.cond = cond
        self.res = float(np.max(np.abs(F)))
        alpha = self.a * np.exp(y)
        ca = cheb_coeffs(alpha)
        self.trailing = float(np.max(np.abs(ca[-TRAILING:])) / np.max(np.abs(alpha)))
        self.accepted = bool(self.converged and self.trailing <= tol)
        self.alpha = alpha
        self.two_omega_L = float(2.0 * np.min(alpha) * self.L)
        return self.accepted

    def fixed_point(self, tol):
        y = self.y0()
        last = None
        grow = 0
        for it in range(1, FP_MAX + 1):
            u = self.rest + y
            r1 = self.g + self.D1 @ u
            S = self.D2 @ u - 0.5 * r1 * r1
            arg = (self.qr - 0.5 * S) / (self.a * self.a)
            if not np.all(np.isfinite(arg)) or np.any(arg <= -1.0):
                return {"iterations": it, "outcome": "domain"}
            yn = 0.5 * np.log1p(arg)
            d = float(np.max(np.abs(yn - y)))
            y = yn
            if d <= tol:
                return {
                    "iterations": it,
                    "outcome": "converged",
                    "max_diff_from_newton": float(np.max(np.abs(y - self.y))),
                }
            if last is not None and d > last:
                grow += 1
                if grow >= FP_DIVERGE_RUN:
                    return {
                        "iterations": it,
                        "outcome": "stalled (update grew 10 times running)",
                        "last_update": d,
                    }
            else:
                grow = 0
            last = d
        return {
            "iterations": FP_MAX,
            "outcome": "stalled (iteration limit)",
            "last_update": last,
        }

    def interp(self, values):
        """A Chebyshev interpolant of nodal values, as a numpy Chebyshev on [ta, tb]."""
        # nodes ordered as XI (descending xi); numpy's chebinterpolate is not used so that the
        # interpolant is the one through these nodes exactly
        coef = cheb_coeffs(values)
        return npcheb.Chebyshev(coef, domain=[self.ta, self.tb])


def solve_domain(model, sector, k, t_top, t_bot, n0, tol):
    """Initial partition of n0 intervals uniform in t; bisect what is not accepted."""
    edges = np.linspace(t_top, t_bot, n0 + 1)
    todo = [(float(a), float(b), 0) for a, b in zip(edges[:-1], edges[1:])]
    done = []
    attempts = 0
    q_evals = 0
    while todo:
        ta, tb, d = todo.pop(0)
        iv = Interval(model, sector, k, ta, tb, d)
        attempts += 1
        q_evals += iv.q_evals
        ok = iv.newton(tol)
        if ok or d >= MAX_DEPTH:
            iv.failed = not ok
            done.append(iv)
        else:
            tm = 0.5 * (ta + tb)
            todo[0:0] = [(ta, tm, d + 1), (tm, tb, d + 1)]
    done.sort(key=lambda v: v.ta)
    return done, attempts, q_evals


def run_cell(model, ref, sector, w, k, x_top, tol, cost02):
    t_top = log1p(ep.z_of_x(sector, w, x_top))
    t_bot = log1p(ep.z_of_x(sector, w, 1.0))
    n0 = int(ceil(np.log10(x_top) - 1e-12))
    # timed solve, best of three
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        ivs, attempts, q_evals = solve_domain(model, sector, k, t_top, t_bot, n0, tol)
        best = min(best, time.perf_counter() - t0)
    # the phase: R = int alpha_lead expm1(y) dt, spectrally per interval, joined continuously
    R0 = 0.0
    for iv in ivs:
        g = iv.a * np.expm1(iv.y)
        P = iv.interp(g).integ(lbnd=iv.ta)
        iv.R = P
        iv.R0 = R0
        R0 = R0 + float(P(iv.tb))
        iv.Y = iv.interp(iv.y)
        iv.P = iv.interp(iv.r1)
    # join mismatches: interval i's alpha at tb (node 0) against interval i+1's at ta (node n)
    joins = []
    for a_, b_ in zip(ivs[:-1], ivs[1:]):
        x_join = float(ep.x_of_z_mp(sector, w, expm1(a_.tb)))
        joins.append(
            {
                "x": x_join,
                "rel_mismatch": float(abs(a_.alpha[0] / b_.alpha[-1] - 1.0)),
                "both_accepted": bool(a_.accepted and b_.accepted),
            }
        )

    def locate(t):
        for iv in ivs:
            if iv.ta - 1e-14 <= t <= iv.tb + 1e-14:
                return iv
        return None

    def state_at(t):
        iv = locate(t)
        y = float(iv.Y(t))
        p = float(iv.P(t))
        R = iv.R0 + float(iv.R(t))
        return iv, y, p, R

    def readings_at(t):
        z = expm1(t)
        s = exp(t)
        iv, y, p, R = state_at(t)
        A = ep.leading(model, sector, k, z)
        f = model.functions
        eps = f.epsilon(z)
        if sector == "T":
            dlnM = (
                -eps / (2.0 * s)
                + 1.5 * (1.0 + f.wPerturbations(z)) / s
                - 0.5 * (p - 1.0) / s
            )
        else:
            dlnM = -eps / (2.0 * s) - 0.5 * (p - 1.0) / s
        return iv, sqrt(A) * float(np.exp(y)), dlnM, R

    z_top = expm1(t_top)
    r_top = ref.at_z(z_top)
    _, _, _, R_top = readings_at(t_top)
    grid = ep.reading_grid(x_top)
    readings = []
    for x in grid:
        t = t_top if x == x_top else log1p(ep.z_of_x(sector, w, x))
        z = expm1(t)
        r = ref.at_z(z)
        iv, om, dM, R = readings_at(t)
        E = float(mp.mpf(R - R_top) - (r_top["rho"] - r["rho"]))
        n_iv = sum(1 for v in ivs if v.ta < t)
        readings.append(
            {
                "x_nominal": x,
                "x": float(r["x"]),
                "e_omega": ep.rel_err(om, r["omega"]),
                "e_dlnM": ep.dlnM_err(dM, r),
                "E": E,
                "n_intervals": n_iv,
                "interval_failed": bool(iv.failed),
            }
        )
    # the 2 theta component, on every collocation node with e^3 <= x <= x_top (at most 600)
    nodes = [(iv, j) for iv in ivs for j in range(DEGREE + 1)]
    t_lo_win = log1p(ep.z_of_x(sector, w, ep.HANDOVER_X_LO))
    nodes = [(iv, j) for iv, j in nodes if iv.t[j] <= t_lo_win]
    stride = max(1, -(-len(nodes) // ADMIX_MAX_POINTS))
    pts = []
    for iv, j in nodes[::stride]:
        z = expm1(iv.t[j])
        r = ref.at_z(z)
        om = sqrt(ep.leading(model, sector, k, z)) * float(np.exp(iv.y[j]))
        pts.append((float(r["x"]), ep.rel_err(om, r["omega"]), r["x"] + r["rho"]))
    admix = None
    if len(pts) >= ADMIX_MIN_POINTS:
        xs = np.array([v[0] for v in pts])
        es = np.array([v[1] for v in pts])
        cols = [xs ** (-2.0 * j) for j in range(5)]
        cols += [
            np.array([float(mp.cos(2 * v[2])) for v in pts]),
            np.array([float(mp.sin(2 * v[2])) for v in pts]),
        ]
        M = np.stack(cols, axis=1)
        sc = np.max(np.abs(M), axis=0)
        sc[sc == 0] = 1.0
        coef, *_ = np.linalg.lstsq(M / sc, es, rcond=None)
        coef = coef / sc
        admix = float(np.hypot(coef[5], coef[6]))
    # intervals, conditioning, the fixed-point variant
    per_iv = []
    for iv in ivs:
        fp = iv.fixed_point(tol)
        per_iv.append(
            {
                "x_upper": float(ep.x_of_z_mp(sector, w, expm1(iv.ta))),
                "x_lower": float(ep.x_of_z_mp(sector, w, expm1(iv.tb))),
                "L_t": iv.L,
                "depth": iv.depth,
                "newton_steps": iv.newton_steps,
                "accepted": iv.accepted,
                "failed": iv.failed,
                "residual": iv.res,
                "trailing": iv.trailing,
                "cond": iv.cond,
                "two_omega_L": iv.two_omega_L,
                "fixed_point": fp,
            }
        )
    bad = [v["x_upper"] for v in per_iv if v["failed"] or v["cond"] > COND_LIMIT]
    x_cond = max(bad) if bad else None
    decades = np.log10(x_top)
    # readings of terms.md
    B = BAND_FACTOR * tol
    ho = [r for r in readings if 19.0 * (1 - 1e-9) <= r["x"] <= ep.HANDOVER_X_HI]
    ratios = []
    for r in ho:
        ratios += [
            abs(r["e_omega"]) / B,
            abs(r["e_dlnM"]) / B,
            abs(r["E"]) / (B * max(1, r["n_intervals"])),
        ]
    exact_ho = bool(ho) and all(v == v and v <= 1.0 for v in ratios)
    below = bool(ho) and all(
        max(abs(r["e_omega"]), abs(r["e_dlnM"]), abs(r["E"])) < 1e-7 for r in ho
    )
    mvals = [
        (
            max(abs(r["e_omega"]), abs(r["e_dlnM"]))
            if not r["interval_failed"]
            else float("inf")
        )
        for r in readings
    ]
    j0 = next((j for j, v in enumerate(mvals) if v <= B), None)
    if j0 is None:
        floor, note = x_top, "never within tolerance"
    else:
        badx = [
            readings[j]["x_nominal"]
            for j in range(j0 + 1, len(readings))
            if not (mvals[j] <= B)
        ]
        floor = max(badx) if badx else None
        note = "none above x = 1" if floor is None else ""
    res_cost = cost02["x_prod"]["production_residual"]
    return {
        "tol": tol,
        "x_top": x_top,
        "degree": DEGREE,
        "initial_intervals": n0,
        "intervals": len(ivs),
        "intervals_per_decade": len(ivs) / decades,
        "attempts": attempts,
        "q_evaluations": q_evals,
        "newton_steps_total": int(sum(v.newton_steps for v in ivs)),
        "newton_steps_per_interval": [v.newton_steps for v in ivs],
        "wall_seconds_best": best,
        "ratio_wall_to_residual": best / res_cost["wall_seconds_best"],
        "ratio_evals_to_residual": q_evals / res_cost["integrand_evaluations"],
        "residual_cost": res_cost,
        "joins": joins,
        "max_join_mismatch_accepted": max(
            (j["rel_mismatch"] for j in joins if j["both_accepted"]), default=0.0
        ),
        "intervals_accepted": sum(1 for v in ivs if v.accepted),
        "x_lowest_accepted_run": lowest_accepted(ivs, sector, w),
        "per_interval": per_iv,
        "x_cond": x_cond,
        "cond_floor_below_window": x_cond is None or x_cond < ep.HANDOVER_X_LO,
        "readings": readings,
        "admixture": admix,
        "admixture_points": len(pts),
        "exact_at_handover": exact_ho,
        "worst_ratio_at_handover": max(
            [v for v in ratios if v == v], default=float("nan")
        ),
        "handover_below_1e-7": below,
        "floor": floor,
        "floor_note": note,
        "floor_in_window": floor is not None
        and ep.HANDOVER_X_LO <= floor <= ep.HANDOVER_X_HI,
    }


def lowest_accepted(ivs, sector, w):
    """The smallest x reached by the run of accepted intervals that starts at x_top."""
    x = None
    for iv in ivs:
        if not iv.accepted:
            break
        x = float(ep.x_of_z_mp(sector, w, expm1(iv.tb)))
    return x


def cell_lines(key, c):
    rd = {r["x_nominal"]: r for r in c["readings"]}
    cols = [
        f"x={x:g}: w {rd[x]['e_omega']:+.3e} M {rd[x]['e_dlnM']:+.3e} E {rd[x]['E']:+.3e}"
        for x in ep.READ_X
        if x in rd
    ]
    fl = (
        c["floor_note"]
        if (c["floor"] is None or c["floor_note"])
        else f"{c['floor']:g}"
    )
    xc = "none" if c["x_cond"] is None else f"{c['x_cond']:.4g}"
    a = "n/a" if c["admixture"] is None else f"{c['admixture']:.3e}"
    fps = [v["fixed_point"] for v in c["per_interval"]]
    fp_conv = sum(1 for f in fps if f["outcome"] == "converged")
    out = [
        f"{key} tol={c['tol']:.0e}: intervals={c['intervals']} ({c['intervals_per_decade']:.3g}/decade, {c['attempts']} attempts) "
        f"accepted={c['intervals_accepted']} down to x={c['x_lowest_accepted_run']:.4g} "
        f"newton={c['newton_steps_total']} maxjoin(accepted)={c['max_join_mismatch_accepted']:.2e} x_cond={xc} condfloor<window={c['cond_floor_below_window']} "
        f"admixture={a} exact@handover={c['exact_at_handover']} worst/band={c['worst_ratio_at_handover']:.3g} <1e-7={c['handover_below_1e-7']} "
        f"floor={fl} fixed-point converged {fp_conv}/{len(fps)}",
        "    " + " | ".join(cols),
    ]
    for v in c["per_interval"]:
        fp = v["fixed_point"]
        out.append(
            f"      x {v['x_upper']:.4g}..{v['x_lower']:.4g} depth {v['depth']} newton {v['newton_steps']} acc {v['accepted']} "
            f"res {v['residual']:.1e} trail {v['trailing']:.1e} cond {v['cond']:.3e} 2wL {v['two_omega_L']:.4g} "
            f"fp {fp['outcome']} it {fp['iterations']}"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector")
    ap.add_argument("--w")
    args = ap.parse_args()
    filtered = args.sector is not None
    s01 = json.loads((ep.OUT / "s01_references.json").read_text())
    s02 = json.loads((ep.OUT / "s02_control_and_Lx.json").read_text())
    xp = s01["x_prod"]["k=1e+05/Mpc"]
    xprod = {"T": float(xp["x_prod_T"]), "G": float(xp["x_prod_G"])}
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
            cells = []
            for tol in TOLS:
                c = run_cell(
                    model,
                    ref,
                    sector,
                    w,
                    k,
                    xprod[sector],
                    tol,
                    s02["results"][key]["cost"],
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
        "s04_Kc.json",
        {
            "tols": TOLS,
            "band_factor": BAND_FACTOR,
            "degree": DEGREE,
            "max_depth": MAX_DEPTH,
            "results": results,
        },
        SCRIPT,
    )
    ep.write_text("s04_Kc.txt", lines, SCRIPT)
    print(lines[-1])


if __name__ == "__main__":
    main()
