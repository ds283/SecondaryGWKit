"""
Prompt 19, Part 2 (§2.4; terms.md §3.2): what R1's ripple costs a Levin integral.

For every Part 1 cell, at the reference setting, the model integral
I = int W(z) T_rep(z) dz, W = 1/[(1+z) dt], on the window [u_low + standoff, t_stop] in t:
- by ``AdaptiveLevin.adaptive_levin_sincos`` as production calls it for a QuadSourceIntegral
  (chebyshev_order 24, theta with theta_mod_2pi and theta_deriv, DEFAULT_QUADRATURE_ATOL / RTOL),
  with R1's phase and amplitude (K's state through quintic splines of its accepted step ends);
- the same with R2's (its upper K_c's own solution), where R2's upper K_c has no failed interval;
- the baseline: the representation below the point on a window of the same length in t directly
  below it, no declared point inside;
- the reference: the same callables by Gauss-Legendre on panels split at every pi of the phase,
  orders 16 and 24; its stated error is their difference.
Where the window holds a declared point inside it (a re-match there), the integral is also taken
with that point passed as a knot, as production passes declared breaks, and reported beside.

The cells are read from Part 1's census (out/p1_treatments_shard*of*.json): every cell with a point
in K's band. The harness reads the declaration (``p1_treatments.declared``); the solver functions
take the points as a list.

Run one of N shards (writes out/p2_levin_shard{i}of{N}.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p2_levin.py --shard i --nshards N
Re-run one cell (prints, writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p2_levin.py --k 2.1637e+08 --sector T --n 5

No Ray, no store, no lock.
"""

import argparse
import json
import sys
import time
from math import ceil, cos, expm1, log1p, pi, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

import bp_rep as br  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p1_treatments as p1  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(
    SCRIPT,
    imports=(
        "p1_treatments.py",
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

GL_ORDERS = (16, 24)
WORK_FACTOR = 2.0


# ------------------------------------------------------------------------------------------
# the state as a function of t
# ------------------------------------------------------------------------------------------


class KSplines:
    """Quintic interpolating splines in t of K's y, p and R through its accepted step ends."""

    def __init__(self, K):
        self.pieces = []
        for a, b in K["segments"]:
            pts = [(a,) + tuple(K["states"][a])]
            pts += [s for s in K["steps"] if a < s[0] <= b]
            ts = np.array([q[0] for q in pts])
            keep = np.concatenate(([True], np.diff(ts) > 0.0))
            ts = ts[keep]
            arr = np.array([q[1:] for q in pts])[keep]
            kk = min(5, len(ts) - 1)
            self.pieces.append(
                (a, b, [make_interp_spline(ts, arr[:, j], k=kk) for j in range(3)])
            )

    def state(self, t):
        for a, b, sp in self.pieces:
            if a - 1e-14 <= t <= b + 1e-14:
                return tuple(float(s(t)) for s in sp)
        raise ValueError(f"t={t!r} outside K's segments")


def state_fn(t_j, ksp, kc_sol, upper=None, t_up=None):
    def st(t):
        if upper is not None and t >= t_up - 1e-15:
            return upper.state(t)[1:]
        if ksp is not None and t > t_j:
            return ksp.state(t)
        return kc_sol.state(t)[1:]

    return st


# ------------------------------------------------------------------------------------------
# the integrand in production's form
# ------------------------------------------------------------------------------------------


class Integrand:
    """
    f_sin sin(theta) + f_cos cos(theta) on [ta, tb] in x = ln(1+z): theta = phi + delta - delta0
    of the piece holding t (phi zero at the piece's anchor), f_sin = A cos(delta0)/dt,
    f_cos = A sin(delta0)/dt, theta' = alpha. In a single piece this is the form of terms.md §3.2
    with theta = phi; across a re-match it is the same function written with one phase.
    """

    def __init__(self, rep, st, ta, tb):
        self.rep, self.st, self.ta, self.tb = rep, st, ta, tb
        self.dt = tb - ta
        self.delta0 = rep.piece_at(tb).delta
        self.n_f = 0
        self.n_theta = 0
        self._cache = {}

    def _eval(self, t):
        c = self._cache.get(t)
        if c is not None:
            return c
        z = expm1(t)
        pc = self.rep.piece_at(t)
        y, p, R = self.st(t)
        om, dlno, dlnM, H = self.rep.bg.local(z, y, p)
        A = pc.amp(z, om, H)
        th = pc.phase(z, R) + pc.delta - self.delta0
        c = (A, th, om * (1.0 + z))
        if len(self._cache) > 200000:
            self._cache.clear()
        self._cache[t] = c
        return c

    def f_sin(self, t):
        self.n_f += 1
        return self._eval(t)[0] * cos(self.delta0) / self.dt

    def f_cos(self, t):
        self.n_f += 1
        return self._eval(t)[0] * sin(self.delta0) / self.dt

    def theta(self, t):
        self.n_theta += 1
        return self._eval(t)[1]

    def theta_mod_2pi(self, t):
        return self._eval(t)[1] % (2.0 * pi)

    def theta_deriv(self, t):
        return self._eval(t)[2]

    def value(self, t):
        A, th, _ = self._eval(t)
        return A * sin(th + self.delta0) / self.dt


def reference(ig):
    """Gauss-Legendre on panels split at every pi of theta, orders 16 and 24."""
    th_a, th_b = ig.theta(ig.ta), ig.theta(ig.tb)
    span = abs(th_b - th_a)
    npan = max(1, int(ceil(span / pi)))
    nf = max(400, 40 * npan)
    tg = np.linspace(ig.ta, ig.tb, nf)
    thg = np.array([ig.theta(t) for t in tg])
    order = np.argsort(thg)
    targets = np.linspace(thg[0], thg[-1], npan + 1)
    edges = np.interp(targets, thg[order], tg[order])
    edges[0], edges[-1] = ig.ta, ig.tb
    edges = np.unique(edges)
    vals = []
    for n in GL_ORDERS:
        x, w = np.polynomial.legendre.leggauss(n)
        tot = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            m, h = 0.5 * (a + b), 0.5 * (b - a)
            tot += h * sum(wi * ig.value(m + h * xi) for xi, wi in zip(x, w))
        vals.append(tot)
    return {
        "value": vals[-1],
        "error": abs(vals[-1] - vals[0]),
        "panels": len(edges) - 1,
        "cycles": span / (2.0 * pi),
    }


def levin(ig, knots=None):
    from AdaptiveLevin import adaptive_levin_sincos
    from ComputeTargets.QuadSourceIntegral import CHEBYSHEV_ORDER, LEVIN_USE_THETA_DERIV
    from config.defaults import DEFAULT_QUADRATURE_ATOL, DEFAULT_QUADRATURE_RTOL

    theta = {"theta": ig.theta, "theta_mod_2pi": ig.theta_mod_2pi}
    if LEVIN_USE_THETA_DERIV:
        theta["theta_deriv"] = ig.theta_deriv
    ig.n_f = 0
    t0 = time.perf_counter()
    d = adaptive_levin_sincos(
        (ig.ta, ig.tb),
        [ig.f_sin, ig.f_cos],
        theta=theta,
        atol=DEFAULT_QUADRATURE_ATOL,
        rtol=DEFAULT_QUADRATURE_RTOL,
        chebyshev_order=CHEBYSHEV_ORDER,
        notify_label="p19 part 2",
        knots=knots,
    )
    wall = time.perf_counter() - t0
    return {
        "value": float(d["value"]),
        "abserr": float(d["abserr"]),
        "converged": bool(d.get("converged", True)),
        "num_regions": int(d["num_regions"]),
        "num_simple_regions": int(d.get("num_simple_regions", 0)),
        "evaluations": int(d["evaluations"]),
        "f_evals": ig.n_f,
        "wall": wall,
        "rtol": DEFAULT_QUADRATURE_RTOL,
        "atol": DEFAULT_QUADRATURE_ATOL,
    }


def integral(rep, st, ta, tb, knots=None):
    ig = Integrand(rep, st, ta, tb)
    ref = reference(ig)
    lv = levin(ig, knots)
    lv["error"] = abs(lv["value"] - ref["value"])
    lv["rel_error"] = lv["error"] / abs(ref["value"]) if ref["value"] != 0 else None
    lv["within"] = lv["error"] <= ref["error"] + lv["rtol"] * abs(ref["value"])
    return {"ref": ref, "levin": lv}


# ------------------------------------------------------------------------------------------
# one cell
# ------------------------------------------------------------------------------------------


def run_cell(M, S, sector, n, bps, disc):
    model, so = M["model"], M["standoff"]
    k = S["k"]
    F = S["F"]
    d, tc, tk = bc.REF_SETTING
    bg = br.Bg(model, sector, k)
    t_bot = log1p(M["z_bot"])
    J = p2h.junction(M, S, sector, n)
    t_j = J["t_j"]
    num = S["num"][sector]["prod"]
    t_stop = log1p(num["z_stop"])
    t_e6 = log1p(F["z_e"]["e6"])
    t_e2 = log1p(F["z_e"]["e2"])
    band = [u for u in bps if t_j < u < t_stop]
    u_low = min(band)
    inside = [u for u in bps if u_low < u < t_stop]
    segs, _ = p2h.own_segments(model, sector, k, t_bot, t_j, bps, so)
    ivs, _, _, _ = hy.solve_kc(model, sector, k, segs, tc, d)
    sol = kc.Solution(ivs)
    iv_j, y_j, p_j, R_j = sol.state(t_j)
    # R1
    K1 = hy.run_K(
        model,
        sector,
        k,
        t_j,
        y_j,
        p_j,
        R_j,
        t_e2,
        bps,
        so,
        tk,
        stops=[t_stop],
        restart="continuous",
    )
    src1 = br.Src(t_j, K1, sol)
    rep1 = br.Rep(bg, src1, num["z_stop"], num["v"], num["vp"], bps, so, t_e6)
    st1 = state_fn(t_j, KSplines(K1), sol)
    ta, tb = u_low + so, t_stop
    dt = tb - ta
    out = {
        "model": M["name"],
        "k_inv_Mpc": F["k_inv"],
        "sector": sector,
        "n": n,
        "u_low_z": expm1(u_low),
        "u_low_kind": "discontinuity" if u_low in disc else "kink",
        "window_t": [ta, tb],
        "inside_z": [expm1(u) for u in inside],
        "K_status": K1["status"],
    }
    out["R1"] = integral(rep1, st1, ta, tb)
    if inside:
        out["R1_knots"] = integral(rep1, st1, ta, tb, knots=sorted(inside))
    # the baseline, below the point, on R1's lower piece
    tb0 = u_low - so
    ta0 = tb0 - dt
    out["baseline_window_t"] = [ta0, tb0]
    out["baseline_points_inside"] = [expm1(u) for u in bps if ta0 < u < tb0]
    out["baseline"] = integral(rep1, st1, ta0, tb0)
    # R2
    sol_u, summ = br.solve_upper(model, sector, k, u_low + so, t_e2, bps, so, tc, d)
    out["R2_upper"] = {
        kk: summ[kk] for kk in ("intervals", "failed", "span_rad", "available")
    }
    out["R2_upper"]["strict"] = summ["strict"]["holds"]
    if summ["failed"] == 0:
        K2 = hy.run_K(
            model,
            sector,
            k,
            t_j,
            y_j,
            p_j,
            R_j,
            u_low - so,
            bps,
            so,
            tk,
            restart="continuous",
        )
        src2 = br.Src(t_j, K2, sol, upper=sol_u, t_up=u_low + so)
        rep2 = br.Rep(bg, src2, num["z_stop"], num["v"], num["vp"], bps, so, t_e6)
        st2 = state_fn(t_j, KSplines(K2), sol, upper=sol_u, t_up=u_low + so)
        out["R2"] = integral(rep2, st2, ta, tb)
        if inside:
            out["R2_knots"] = integral(rep2, st2, ta, tb, knots=sorted(inside))
    else:
        out["R2"] = None
    # the work ratios and the reading of terms.md §4 reading 3
    b = out["baseline"]["levin"]
    r1 = out["R1"]["levin"]
    out["R1_over_baseline"] = {
        "num_regions": r1["num_regions"] / b["num_regions"],
        "evaluations": r1["evaluations"] / max(1, b["evaluations"]),
        "f_evals": r1["f_evals"] / b["f_evals"],
    }
    out["costs_nothing"] = bool(
        r1["within"]
        and out["R1_over_baseline"]["num_regions"] <= WORK_FACTOR
        and out["R1_over_baseline"]["f_evals"] <= WORK_FACTOR
    )
    return out


def lines_of(c):
    def one(lab, r):
        if r is None:
            return f"{lab}: —"
        lv, ref = r["levin"], r["ref"]
        return (
            f"{lab}: ref {ref['value']:+.12e} (err {ref['error']:.1e}, {ref['cycles']:.2f} cycles) | Levin {lv['value']:+.12e} "
            f"|L-ref| {lv['error']:.2e} rel {lv['rel_error']:.2e} abserr {lv['abserr']:.1e} within {lv['within']} | "
            f"regions {lv['num_regions']} (simple {lv['num_simple_regions']}) solves {lv['evaluations']} f-evals {lv['f_evals']}"
        )

    key = f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} n={c['n']}"
    rt = c["R1_over_baseline"]
    ls = [
        f"{key}: u_low z={c['u_low_z']:.4e} ({c['u_low_kind']}), points inside the window {['%.4e' % z for z in c['inside_z']]}; "
        f"R1/baseline regions {rt['num_regions']:.2f} solves {rt['evaluations']:.2f} f-evals {rt['f_evals']:.2f}; costs nothing {c['costs_nothing']}; "
        f"R2 upper {c['R2_upper']}"
    ]
    ls.append("    " + one("R1", c["R1"]))
    if "R1_knots" in c:
        ls.append("    " + one("R1 knots", c["R1_knots"]))
    ls.append("    " + one("R2", c["R2"]))
    if "R2_knots" in c:
        ls.append("    " + one("R2 knots", c["R2_knots"]))
    ls.append("    " + one("baseline", c["baseline"]))
    return ls


def p1_cells():
    cells = set()
    files = sorted(bc.OUT.glob("p1_treatments_shard*of*.json"))
    if not files:
        raise SystemExit("Part 1's outputs are not there")
    for f in files:
        for cc in json.loads(f.read_text())["cells"]:
            cells.add((cc["k_inv_Mpc"], cc["sector"], cc["n"]))
    return sorted(cells)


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
    M = p2.model_bundle("QCD")
    if filtered:
        todo = [(args.k, args.sector, args.n)]
    else:
        todo = p1_cells()
    ks = sorted({c[0] for c in todo})
    lines, out = [], []
    for ik, k_inv in enumerate(p2.K_INV_MPC):
        if not any(abs(k_inv / kk - 1.0) < 1e-3 for kk in ks):
            continue
        if (
            ks.index(next(kk for kk in ks if abs(k_inv / kk - 1.0) < 1e-3))
            % (args.nshards)
            != args.shard
            and not filtered
        ):
            continue
        S = p2h.k_setup(M, k_inv)
        S["F"]["k_inv"] = k_inv
        bps, disc = p1.declared(M)
        assert bps == S["bps"]
        for kk, sector, n in todo:
            if abs(k_inv / kk - 1.0) > 1e-3:
                continue
            c = run_cell(M, S, sector, n, bps, disc)
            ls = lines_of(c)
            lines.extend(ls)
            out.append(c)
            print("\n".join(ls), flush=True)
    if filtered:
        return
    wall = time.perf_counter() - t_start
    lines.append(f"wall time {wall:.1f} s")
    bc.write_json(f"p2_levin{tag}.json", {"cells": out, "wall_seconds": wall}, PROV)
    bc.write_text(f"p2_levin{tag}.txt", lines, PROV)


if __name__ == "__main__":
    main()
