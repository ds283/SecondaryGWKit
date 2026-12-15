"""
Prompt 18: the hybrid phase. K_c (prompt 17's collocation solver, copied) from a junction t_j down
to the bottom of the domain, and K (prompt 16's Kummer initial-value problem, copied) from t_j up
to the top, started from K_c's (y, p, R) at t_j.

What is taken from the copies unchanged:
- ``from_17/kc_solver.py``: ``Interval``, ``solve_segments``, ``Solution``, ``n_decades``;
- ``from_16/s03_K.py``: ``KummerK`` (the right-hand side, the analytic Jacobian, the readings);
- ``from_16/ep_common.py``: production's split of Q_z.

What is new here (stated and classified in the log):
1. ``LoggingInterval`` subclasses ``kc_solver.Interval`` and only records each attempt (its depth,
   its leading phase span 2 int alpha_lead dt, acceptance and condition number) for the stricter
   test. ``solve_kc`` swaps it into ``kc_solver``'s namespace for the duration of one call of the
   copy's own ``solve_segments``, so the driver that partitions and bisects is the copy's, line for
   line.
2. ``run_K`` drives Radau segment by segment, as ``s03_K.integrate`` does (one fresh stepper per
   target, so that every state read is the solver's own and never interpolated), with two
   additions: at a break point it stops at u_b - standoff and restarts at u_b + standoff with the
   same state (y, p, R) (the prompt's rule; ``restart_state`` also holds the variant "c" of
   terms.md §4, which carries the sector's function and its derivative continuously instead), and
   it counts Q evaluations (every call of ``rates``, from the right-hand
   side and from the Jacobian). A run is stopped at ``STEP_CAP`` accepted steps and recorded as
   capped.
3. ``KummerKq``, the variant stated in terms.md: the same system in (y, q, R), q = p/(2 alpha_lead),
   so that Radau's tolerance on q is a tolerance on p scaled by 1/(2 alpha_lead).
4. ``fit_2theta``: the 2 theta component of y over a window, against a Chebyshev polynomial in t
   for the smooth part (terms.md §3).

No Ray, no store, no lock. Nothing here changes production.
"""

import sys
import time
from math import exp, expm1, hypot, log, log1p, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hp_common as hp  # noqa: E402,F401  (sets the paths to the copies)

import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as npcheb  # noqa: E402
from scipy.integrate import Radau  # noqa: E402

import ep_common as ep  # noqa: E402
import kc_solver as kc  # noqa: E402
import s03_K  # noqa: E402

#: a K run is stopped here and recorded as "capped" (terms.md §4)
STEP_CAP = 200_000

#: the stricter test (terms.md §1.3): accepted condition numbers, and halving below this span
STRICT_COND = 1.0e4
STRICT_SPAN = 30.0

#: the smooth part of the 2 theta self-fit (terms.md §3)
FIT_DEGREE = 20
FIT_MIN_POINTS = FIT_DEGREE + 1 + 2 + 10


# ------------------------------------------------------------------------------------------
# K_c below the junction
# ------------------------------------------------------------------------------------------


class LoggingInterval(kc.Interval):
    """kc_solver.Interval, unchanged, recording each attempt for the stricter test."""

    log = None

    def newton(self, tol):
        ok = super().newton(tol)
        if LoggingInterval.log is not None:
            LoggingInterval.log.append(
                {
                    "ta": self.ta,
                    "tb": self.tb,
                    "depth": self.depth,
                    "lead_span": float(2.0 * np.dot(self.W, self.a)),
                    "two_phase": self.two_phase,
                    "accepted": bool(ok),
                    "cond": self.cond,
                }
            )
        return ok


def solve_kc(model, sector, k, segs, tol, degree):
    """The copy's solve_segments, with each attempt logged. Returns (ivs, attempts, q_evals, log)."""
    original = kc.Interval
    LoggingInterval.log = []
    kc.Interval = LoggingInterval
    try:
        ivs, attempts, q_evals = kc.solve_segments(model, sector, k, segs, tol, degree)
    finally:
        kc.Interval = original
        log, LoggingInterval.log = LoggingInterval.log, None
    return ivs, attempts, q_evals, log


def strict_test(ivs, log):
    """Every accepted interval's cond <= 1e4; and whether any halved attempt spanned < 30 rad."""
    acc = [iv for iv in ivs if not iv.failed]
    max_cond = max((iv.cond for iv in acc), default=None)
    halved_short = [a for a in log if a["depth"] >= 1 and a["lead_span"] < STRICT_SPAN]
    return {
        "max_cond_accepted": max_cond,
        "cond_ok": max_cond is not None and max_cond <= STRICT_COND,
        "halved_below_30": len(halved_short),
        "min_halved_span": min((a["lead_span"] for a in halved_short), default=None),
        "holds": (max_cond is not None and max_cond <= STRICT_COND)
        and not halved_short,
    }


# ------------------------------------------------------------------------------------------
# K above the junction
# ------------------------------------------------------------------------------------------


class KummerKCount(s03_K.KummerK):
    """s03_K.KummerK, counting every Q evaluation (each call of rates)."""

    def __init__(self, model, sector, k):
        super().__init__(model, sector, k)
        self.nq = 0

    def rates(self, t):
        self.nq += 1
        return super().rates(t)


class KummerKq(KummerKCount):
    """The variant: (y, q, R) with q = p/(2 alpha_lead)."""

    def rhs(self, t, Y):
        self.nrhs += 1
        y, q, _R = Y
        a, rl1, qr = self.rates(t)
        return np.array(
            [
                2.0 * a * q - rl1,
                -a * expm1(2.0 * y) + qr / (2.0 * a) + a * q * q - q * rl1,
                a * expm1(y),
            ]
        )

    def jac(self, t, Y):
        y, q, _R = Y
        a, rl1, _qr = self.rates(t)
        return np.array(
            [
                [0.0, 2.0 * a, 0.0],
                [-2.0 * a * exp(2.0 * y), 2.0 * a * q - rl1, 0.0],
                [a * exp(y), 0.0, 0.0],
            ]
        )


def alpha_lead(model, sector, k, t):
    return exp(t) * sqrt(ep.leading(model, sector, k, expm1(t)))


def friction_t(model, sector, t):
    """
    The coefficient a_t of dv/dt in the sector's equation in t (from the numerical RHS in z,
    a_z, by a_t = (1+z) a_z - 1): T, eps - 3(1+wP) - 1; G, eps - 1.
    """
    f = model.functions
    z = expm1(t)
    if sector == "T":
        return f.epsilon(z) - 3.0 * (1.0 + f.wPerturbations(z)) - 1.0
    return f.epsilon(z) - 1.0


def restart_state(model, sector, k, u, standoff, y, p, R, rule):
    """
    The state K restarts from at u + standoff, given its state (y, p, R) at u - standoff.
    "same": the prompt's rule, the same (y, p, R).
    "continuous" (the variant "c" of terms.md §4): the value and derivative of the sector's
    function continuous, as the numerical integrations carry them. Then alpha is continuous, so
    y moves by ln(alpha_lead_lo/alpha_lead_hi), and p = d ln alpha/dt moves by -(a_t,hi - a_t,lo).
    """
    if rule == "same":
        return y, p, R
    lo, hi = u - standoff, u + standoff
    y_hi = y + log(alpha_lead(model, sector, k, lo) / alpha_lead(model, sector, k, hi))
    p_hi = p - (friction_t(model, sector, hi) - friction_t(model, sector, lo))
    return y_hi, p_hi, R


def k_segments(t0, t_top, bps, standoff):
    """[t0, u1 - so], [u1 + so, u2 - so], ..., [.., t_top]; and the break points crossed."""
    crossed = [u for u in sorted(bps) if t0 < u < t_top]
    edges = [t0]
    for u in crossed:
        edges += [u - standoff, u + standoff]
    edges.append(t_top)
    return list(zip(edges[0::2], edges[1::2])), crossed


def run_K(
    model,
    sector,
    k,
    t0,
    y0,
    p0,
    R0,
    t_top,
    bps,
    standoff,
    tol,
    stops=(),
    variant=None,
    record_steps=True,
    restart="same",
):
    """
    K from t0 up to t_top. Returns the state (y, p, R) at every stop and segment end (keyed by the
    exact t requested), the accepted steps (t, y, p, R) if recorded, the break points crossed with
    the state carried across each, and the counters.
    """
    sys_ = (KummerKq if variant == "q" else KummerKCount)(model, sector, k)
    segs, crossed = k_segments(t0, t_top, bps, standoff)

    def to_Y(tt, y, p, R):
        if variant == "q":
            return np.array([y, p / (2.0 * alpha_lead(model, sector, k, tt)), R])
        return np.array([y, p, R], dtype=float)

    def back(tt, YY):
        if variant == "q":
            aa = alpha_lead(model, sector, k, tt)
            return float(YY[0]), float(2.0 * aa * YY[1]), float(YY[2])
        return float(YY[0]), float(YY[1]), float(YY[2])

    Y = to_Y(t0, y0, p0, R0)
    raw_states, raw_steps = {t0: Y.copy()}, []
    nsteps = nfev = njev = nlu = 0
    status = "ok"
    t = t0
    seg_steps = []
    t_wall = time.perf_counter()
    for si, (a, b) in enumerate(segs):
        if si > 0:
            # u_b + standoff: restarted from the state at u_b - standoff, by the rule
            u = crossed[si - 1]
            Y = to_Y(
                a,
                *restart_state(model, sector, k, u, standoff, *back(t, Y), restart),
            )
            t = a
            raw_states[a] = Y.copy()
        n_at_start = nsteps
        targets = sorted(s for s in stops if a < s < b) + [b]
        for tb in targets:
            if tb <= t:
                raw_states[tb] = Y.copy()
                continue
            solver = Radau(sys_.rhs, t, Y, tb, rtol=tol, atol=tol, jac=sys_.jac)
            while solver.status == "running":
                msg = solver.step()
                if solver.status == "failed":
                    status = f"failed at t={solver.t:.10g}: {msg}"
                    break
                nsteps += 1
                if record_steps:
                    raw_steps.append((solver.t, solver.y.copy()))
                if nsteps >= STEP_CAP:
                    status = f"capped at {STEP_CAP} steps, t={solver.t:.10g}"
                    break
            nfev += solver.nfev
            njev += solver.njev
            nlu += solver.nlu
            if status != "ok":
                break
            t, Y = solver.t, solver.y.copy()
            raw_states[tb] = Y.copy()
        seg_steps.append(nsteps - n_at_start)
        if status != "ok":
            break
    wall = time.perf_counter() - t_wall
    q_evals = sys_.nq

    states = {tt: back(tt, YY) for tt, YY in raw_states.items()}
    steps = [(tt,) + back(tt, YY) for tt, YY in raw_steps]
    return {
        "status": status,
        "states": states,
        "steps": steps,
        "nsteps": nsteps,
        "seg_steps": seg_steps,
        "nfev": nfev,
        "njev": njev,
        "nlu": nlu,
        "q_evals": q_evals,
        "wall": wall,
        "segments": segs,
        "crossed": crossed,
        "restart": restart,
    }


# ------------------------------------------------------------------------------------------
# readings
# ------------------------------------------------------------------------------------------


def reading(model, sector, k, t, y, p, R, failed=False):
    """alpha, omega, d ln M/dz etc. from a state (y, p, R): p2_backgrounds.read_point's formulas."""
    f = model.functions
    z = expm1(t)
    s = exp(t)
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
        "t": t,
        "z": z,
        "y": y,
        "alpha": s * omega,
        "omega": omega,
        "p": p,
        "dalpha_dt": s * omega * p,
        "dlnM": dlnM,
        "dlnM_scale": abs(dlnM) if sector == "T" else eps / (2.0 * s),
        "dln_omega_dz": (p - 1.0) / s,
        "R": R,
        "failed": bool(failed),
    }


class Joined:
    """
    The joined solution: K's states above t_j (only at the t K was stopped at), K_c's Solution at
    and below t_j. R is continuous at t_j because K starts from K_c's R there.
    """

    def __init__(self, model, sector, k, t_j, kc_sol, K):
        self.model, self.sector, self.k = model, sector, k
        self.t_j = t_j
        self.kc_sol = kc_sol
        self.K = K

    def read(self, t, side=None):
        if t > self.t_j:
            st = self.K["states"].get(t)
            if st is None:
                raise KeyError(f"K was not stopped at t={t!r}")
            failed = self.K["status"] != "ok"
            return reading(self.model, self.sector, self.k, t, *st, failed=failed)
        iv, y, p, R = self.kc_sol.state(t, side)
        return reading(self.model, self.sector, self.k, t, y, p, R, failed=iv.failed)


def fit_2theta(ts, ys, thetas, degree=FIT_DEGREE, min_points=FIT_MIN_POINTS):
    """
    Least squares y(t) = sum_j c_j T_j(s(t)) + a cos 2 theta + b sin 2 theta over the window of
    the points, s mapping it to [-1, 1]. Returns (hypot(a, b), rms residual, points), or
    (None, None, points) when there are fewer than FIT_MIN_POINTS.
    """
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    th = np.asarray(thetas, dtype=float)
    n = len(ts)
    if n < min_points or not np.all(np.isfinite(ys)):
        return None, None, n
    lo, hi = float(np.min(ts)), float(np.max(ts))
    if hi <= lo:
        return None, None, n
    s = (2.0 * ts - (lo + hi)) / (hi - lo)
    cols = [npcheb.chebval(s, [0.0] * j + [1.0]) for j in range(degree + 1)]
    cols += [np.cos(2.0 * th), np.sin(2.0 * th)]
    M = np.stack(cols, axis=1)
    scale = np.max(np.abs(M), axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(M / scale, ys, rcond=None)
    resid = ys - (M / scale) @ coef
    coef = coef / scale
    return float(hypot(coef[-2], coef[-1])), float(np.sqrt(np.mean(resid**2))), n


def phase_of(model, sector, k, t, t_ref, R, R_ref):
    """theta(t) - theta(t_ref) = int alpha dt = k [xs(z_ref) - xs(z)] + R - R_ref."""
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    return k * (float(xs(expm1(t_ref))) - float(xs(expm1(t)))) + (R - R_ref)


def stop_t(t, segs):
    """A requested K stop, moved to the nearer segment end if it falls in a standoff gap."""
    for a, b in segs:
        if a <= t <= b:
            return t
    for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
        if b0 < t < a1:
            return b0 if t - b0 <= a1 - t else a1
    return t


def t_of_z(z):
    return log1p(z)
