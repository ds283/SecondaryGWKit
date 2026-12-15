"""
K: Kummer's equation as an initial-value problem (`handover` prompts 16-19; design
``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.1).

In y = ln(alpha/alpha_lead), p = d ln alpha/dt and R = int alpha_lead expm1(y) dt, with alpha =
d theta/dt and the problem's alpha_lead, Kummer's equation alpha^2 = Q_t - S[alpha]/2 is

    y' = p - (ln alpha_lead)'
    p' = -2 alpha_lead^2 expm1(2y) + 2 q_rest + p^2/2
    R' = alpha_lead expm1(y)

solved upward in t by scipy's Radau (implicit, L-stable, order 5) with the analytic Jacobian,
rtol = atol = tol on (y, p, R). A fresh stepper is started for each requested stop, so that every
returned state is the solver's own and never interpolated.

The arithmetic is ``docs/handover/hybrid-breakpoints/scripts/from_18/from_16/s03_K.py``'s
``KummerK.rhs`` and ``jac``, and ``hybrid.run_K`` with ``restart="continuous"``. Not ported: the
same-state restart (prompt 18 measured it making alpha jump), the (y, q, R) variant, and the
recording of every step except as an option for tests.
"""

from dataclasses import dataclass, field
from math import exp, expm1, log
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import Radau

from .problem import (
    CountingProblem,
    KummerSolveError,
    interior_points,
    segments_between,
)

#: A run is refused when its accepted steps reach this many (prompt 18's STEP_CAP). No run of
#: prompt 18 was capped; its most was 11,738 steps (G, QCD, reference setting, n = 5;
#: HYBRID-PHASE.md §8).
STEP_CAP = 200_000


class KummerSystem:
    """The right-hand side and analytic Jacobian of K in (y, p, R) (``s03_K.KummerK``)."""

    def __init__(self, problem):
        self.problem = problem

    def rhs(self, t, Y):
        y, p, _R = Y
        a = self.problem.alpha_lead(t)
        rl1 = self.problem.dln_alpha_lead(t)
        qr = 2.0 * self.problem.q_rest(t)
        return np.array(
            [p - rl1, -2.0 * a * a * expm1(2.0 * y) + qr + 0.5 * p * p, a * expm1(y)]
        )

    def jac(self, t, Y):
        y, p, _R = Y
        a = self.problem.alpha_lead(t)
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [-4.0 * a * a * exp(2.0 * y), p, 0.0],
                [a * exp(y), 0.0, 0.0],
            ]
        )


def restart_across(problem, u: float, standoff: float, y: float, p: float, R: float):
    """
    The state K restarts from at u + standoff, given its state (y, p, R) at u - standoff.

    Across a point the sector's function and its derivative are continuous (the numerical
    integrations carry them so), hence so is alpha = W/M^2, and y moves by
    ln(alpha_lead(u - standoff)/alpha_lead(u + standoff)); p = d ln alpha/dt moves by
    -(a_t(u + standoff) - a_t(u - standoff)), a_t the problem's ``friction``; R is unchanged.
    """
    # Why this rule, prompt 18's variant "c":
    # [18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution] (closed).
    # - Across a point T and T' are continuous, so alpha = W/M^2 is continuous and p jumps by
    #   -Delta a_t.
    # - Restarting with the same (y, p) makes alpha jump with alpha_lead. Prompt 18 measured the
    #   hybrid wrong by 1.7-4.1e-4 of the envelope against the numerical T on QCD that way
    #   (HYBRID-PHASE.md §5.3).
    lo, hi = u - standoff, u + standoff
    y_hi = y + log(problem.alpha_lead(lo) / problem.alpha_lead(hi))
    p_hi = p - (problem.friction(hi) - problem.friction(lo))
    return y_hi, p_hi, R


@dataclass
class KummerIVPResult:
    """
    K's run. ``states`` maps every requested stop, the start, each segment's ends and t_top, by
    the exact t, to (y, p, R). ``status`` is "ok", or says why the run stopped (``reason``, one of
    ``KummerSolveError``'s). ``crossed`` holds the points crossed, ``restarts`` the state carried
    across each ((u, state at u - standoff, state at u + standoff)), ``segments`` the spans
    integrated, ``problem_calls`` the problem's method calls by method, and ``steps`` every
    accepted step (t, y, p, R) if they were recorded.
    """

    status: str
    reason: Optional[str]
    states: Dict[float, Tuple[float, float, float]]
    segments: List[Tuple[float, float]]
    crossed: List[float]
    restarts: List[tuple]
    nsteps: int
    seg_steps: List[int]
    nfev: int
    njev: int
    nlu: int
    problem_calls: Dict[str, int]
    steps: List[Tuple[float, float, float, float]] = field(default_factory=list)

    @property
    def problem_calls_total(self) -> int:
        return sum(self.problem_calls.values())


def integrate_kummer(
    problem,
    t0: float,
    state0: Sequence[float],
    t_top: float,
    *,
    points: Sequence[float],
    standoff: float,
    tol: float,
    stops: Sequence[float] = (),
    refuse: bool = True,
    step_cap: int = STEP_CAP,
    record_steps: bool = False,
) -> KummerIVPResult:
    """
    K from (t0, state0 = (y, p, R)) up to t_top, crossing every point of ``points`` strictly
    inside (t0, t_top) by stopping at u - ``standoff`` and restarting at u + ``standoff``
    (``restart_across``). One call serves both a run from a junction and a short integration from
    a stored state.

    ``stops`` are the t at which states are wanted; each must lie in [t0, t_top] and outside every
    standoff gap. Raises ``KummerSolveError`` if Radau fails (``RADAU_FAILED``) or the accepted
    steps reach ``step_cap`` (``STEP_CAP``); with ``refuse=False`` it returns the result instead,
    its ``status`` and ``reason`` saying so, with the states reached before the stop.
    """
    t0 = float(t0)
    t_top = float(t_top)
    if not t_top >= t0:
        raise ValueError(
            f"integrate_kummer integrates upward: t_top {t_top!r} < t0 {t0!r}"
        )
    if t_top > t0:
        segs = segments_between(t0, t_top, points, standoff)
    else:
        segs = [(t0, t_top)]
    crossed = interior_points(t0, t_top, points)
    stops = sorted(float(s) for s in stops)
    for s in stops:
        if not any(a <= s <= b for a, b in segs):
            raise ValueError(
                f"integrate_kummer: stop t = {s!r} lies outside [t0, t_top] or inside a "
                f"standoff gap of the segments {segs!r}"
            )

    counting = CountingProblem(problem)
    system = KummerSystem(counting)
    Y = np.array(state0, dtype=float)
    if Y.shape != (3,):
        raise ValueError(f"integrate_kummer: state0 must be (y, p, R), got {state0!r}")
    raw_states = {t0: Y.copy()}
    raw_steps = []
    restarts = []
    nsteps = nfev = njev = nlu = 0
    status, reason = "ok", None
    t = t0
    seg_steps = []
    with np.errstate(all="ignore"):
        for si, (a, b) in enumerate(segs):
            if si > 0:
                u = crossed[si - 1]
                before = (float(Y[0]), float(Y[1]), float(Y[2]))
                after = restart_across(counting, u, standoff, *before)
                Y = np.array(after, dtype=float)
                restarts.append((u, before, after))
                t = a
                raw_states[a] = Y.copy()
            n_at_start = nsteps
            targets = [s for s in stops if a < s < b] + [b]
            for tb in targets:
                if tb <= t:
                    raw_states[tb] = Y.copy()
                    continue
                solver = Radau(system.rhs, t, Y, tb, rtol=tol, atol=tol, jac=system.jac)
                while solver.status == "running":
                    msg = solver.step()
                    if solver.status == "failed":
                        status = f"Radau failed at t={float(solver.t)!r}: {msg}"
                        reason = KummerSolveError.RADAU_FAILED
                        break
                    nsteps += 1
                    if record_steps:
                        raw_steps.append((solver.t, solver.y.copy()))
                    if nsteps >= step_cap:
                        status = f"capped at {step_cap} accepted steps, t={float(solver.t)!r}"
                        reason = KummerSolveError.STEP_CAP
                        break
                nfev += solver.nfev
                njev += solver.njev
                nlu += solver.nlu
                if reason is not None:
                    break
                t, Y = solver.t, solver.y.copy()
                raw_states[tb] = Y.copy()
            seg_steps.append(nsteps - n_at_start)
            if reason is not None:
                break

    def back(YY):
        return float(YY[0]), float(YY[1]), float(YY[2])

    result = KummerIVPResult(
        status=status,
        reason=reason,
        states={tt: back(YY) for tt, YY in raw_states.items()},
        segments=segs,
        crossed=crossed,
        restarts=restarts,
        nsteps=nsteps,
        seg_steps=seg_steps,
        nfev=nfev,
        njev=njev,
        nlu=nlu,
        problem_calls=dict(counting.calls),
        steps=[(tt,) + back(YY) for tt, YY in raw_steps],
    )
    if refuse and reason is not None:
        raise KummerSolveError(reason, f"K: {status}", result=result)
    return result
