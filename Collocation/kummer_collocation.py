"""
K_c: the non-oscillatory solution of Kummer's equation by Chebyshev collocation, with no boundary
condition (`handover` prompts 16-19; design ``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.1).

In y = ln(alpha/alpha_lead), with alpha = d theta/dt and the problem's alpha_lead, Kummer's
equation alpha^2 = Q_t - S[alpha]/2 reads

    F(y) = expm1(2y) - q_rest/alpha_lead^2 + S[r]/(2 alpha_lead^2) = 0,
    r = ln alpha = ln alpha_lead + y,   S[r] = r'' - r'^2/2,

with the derivatives of r taken spectrally on each interval. Before differentiating, the straight
line through ln alpha_lead at the interval's centre with slope (ln alpha_lead)' there is taken out,
and its slope added back exactly, so that no rounding of ln alpha_lead's size enters S.

Each interval is solved by undamped Newton (at most ``NEWTON_MAX`` steps) on its degree + 1
Lobatto nodes (``chebyshev.lobatto_matrices``; D^2 = D D), from the problem's ``y_guess``. It is
accepted when Newton converged and the trailing ``TRAILING`` Chebyshev coefficients of alpha are
within the tolerance, relative to max |alpha|. An interval that is not accepted is bisected, to
depth ``MAX_DEPTH``.

The partition is the caller's: a segment is (t_a, t_b, n0), split uniformly in t into n0
intervals. ``solve_collocation`` builds the segments from the caller's points and standoff
(``problem.segments_between``) and the caller's rule for n0; ``solve_segments`` takes them as
given. The joined solution, ``CollocationSolution``, evaluates y, p = d ln alpha/dt and
R(t) = int_{t_lo}^t alpha_lead expm1(y) dt anywhere in its domain, R continuous across joins and
across a standoff gap, which is bridged by the trapezoid of the two sides' integrands.

The arithmetic is ``docs/handover/hybrid-breakpoints/scripts/from_18/from_17/kc_solver.py``'s
(``Interval``, ``solve_segments``, ``Solution``) and ``hybrid.strict_test``, line for line, except
for the nodes and derivative matrix, which are this package's (``chebyshev.py``) and not the
harness's Trefethen ``cheb_D`` with its affine map.
"""

from dataclasses import dataclass
from math import log
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .chebyshev import cc_weights, chebyshev_coefficients, chebyshev_interpolant
from .chebyshev import lobatto_matrices
from .problem import CountingProblem, KummerSolveError, segments_between

#: Newton steps per interval at most; undamped (prompt 16's s04_Kc, kept by 17-19)
NEWTON_MAX = 30
#: acceptance reads this many trailing Chebyshev coefficients of alpha (prompt 16)
TRAILING = 3
#: an interval not accepted is bisected to at most this depth (prompt 16)
MAX_DEPTH = 6

#: The stricter test (`handover` prompt 18's terms.md §1.3), read from every solution: every
#: accepted condition number at most STRICT_COND, and no halved attempt (depth >= 1) spanning a
#: leading phase 2 int alpha_lead dt under STRICT_SPAN rad. Basis: HYBRID-PHASE.md §5.1, where it
#: held at every setting in every cell at n = 5 and 6, the largest accepted condition numbers being
#: 236 (T) and 107 (G) at n = 5; at n = 4 one QCD cell per sector exceeded it (1.19e4, 5.31e5).
STRICT_COND = 1.0e4
STRICT_SPAN = 30.0

#: Solution.locate's slack in t at an interval's ends, the harness's (kc_solver.Solution.locate).
#: It must stay below half a standoff gap, so that a t inside the gap is seen to be there.
LOCATE_SLACK = 1.0e-14


def interval_operators(t_a: float, t_b: float, degree: int):
    """
    The nodes t (descending: t[0] = t_b, t[-1] = t_a, both exact), D, D^2 = D D and the
    Clenshaw-Curtis weights on [t_a, t_b], at degree + 1 Lobatto nodes.
    """
    t, D1 = lobatto_matrices((t_a, t_b), degree + 1)
    D2 = D1 @ D1
    W = cc_weights((t_a, t_b), degree + 1)
    return t, D1, D2, W


@dataclass(frozen=True)
class AttemptRecord:
    """One attempt at one interval, as ``on_attempt`` receives it."""

    t_a: float
    t_b: float
    depth: int
    #: 2 int alpha_lead dt over the interval (Clenshaw-Curtis on the nodes), rad
    lead_span: float
    #: 2 int alpha dt over the interval, the phase actually crossed, rad
    phase_crossed: float
    accepted: bool
    #: the condition number of the final Newton Jacobian
    cond: float


@dataclass(frozen=True)
class StrictTest:
    """The stricter test's reading of one solution (``hybrid.strict_test``'s fields)."""

    max_cond_accepted: Optional[float]
    cond_ok: bool
    halved_below_span: int
    min_halved_span: Optional[float]
    holds: bool


class CollocationInterval:
    """One interval's collocation solve (``kc_solver.Interval``, with the package's operators)."""

    def __init__(self, problem, t_a: float, t_b: float, depth: int, degree: int):
        t, D1, D2, W = interval_operators(t_a, t_b, degree)
        self.degree = degree
        self.t_a, self.t_b, self.depth = t_a, t_b, depth
        self.L = t_b - t_a
        self.t = t
        self.D1 = D1
        self.D2 = D2
        self.W = W
        a, qr, y0 = [], [], []
        for tt in self.t:
            tt = float(tt)
            a.append(problem.alpha_lead(tt))
            qr.append(problem.q_rest(tt))
            y0.append(problem.y_guess(tt))
        self.a = np.array(a, dtype=float)
        self.qr = np.array(qr, dtype=float)
        self.y_start = np.array(y0, dtype=float)
        # the straight line through ln alpha_lead at the centre, with its slope there
        tc = 0.5 * (t_a + t_b)
        g = problem.dln_alpha_lead(tc)
        ln_a = np.log(self.a)
        line = log(problem.alpha_lead(tc)) + g * (self.t - tc)
        self.g = g
        self.rest = ln_a - line
        self.failed = None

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

    def newton(self, tol: float) -> bool:
        y = self.y_start.copy()
        self.newton_steps = 0
        self.converged = False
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
            F2, _r1b = self.residual(y)
            if np.max(np.abs(dy)) <= tol and np.max(np.abs(F2)) <= tol:
                self.converged = True
                break
        F, r1 = self.residual(y)
        J = self.jacobian(y, r1)
        self.cond = float(np.linalg.cond(J))
        self.y = y
        self.r1 = r1
        self.res = float(np.max(np.abs(F)))
        alpha = self.a * np.exp(y)
        ca = chebyshev_coefficients(alpha)
        self.trailing = float(np.max(np.abs(ca[-TRAILING:])) / np.max(np.abs(alpha)))
        self.accepted = bool(self.converged and self.trailing <= tol)
        self.alpha = alpha
        self.phase_crossed = float(2.0 * np.dot(self.W, alpha))
        self.lead_span = float(2.0 * np.dot(self.W, self.a))
        return self.accepted

    def finish(self):
        """Interpolants of y, d ln alpha/dt and R's integrand alpha_lead expm1(y)."""
        self.Y = chebyshev_interpolant(self.y, self.t_a, self.t_b)
        self.P = chebyshev_interpolant(self.r1, self.t_a, self.t_b)
        self.G = chebyshev_interpolant(self.a * np.expm1(self.y), self.t_a, self.t_b)
        self.Rint = self.G.integ(lbnd=self.t_a)
        self.R_span = float(self.Rint(self.t_b))


def strict_test(intervals, attempts) -> StrictTest:
    """The stricter test, read from a solve's final intervals and every attempt it made."""
    acc = [iv for iv in intervals if not iv.failed]
    max_cond = max((iv.cond for iv in acc), default=None)
    halved_short = [a for a in attempts if a.depth >= 1 and a.lead_span < STRICT_SPAN]
    cond_ok = max_cond is not None and max_cond <= STRICT_COND
    return StrictTest(
        max_cond_accepted=max_cond,
        cond_ok=cond_ok,
        halved_below_span=len(halved_short),
        min_halved_span=min((a.lead_span for a in halved_short), default=None),
        holds=cond_ok and not halved_short,
    )


class CollocationSolution:
    """
    The joined solution: y, p = d ln alpha/dt and R(t) = int_{t_lo}^t alpha_lead expm1(y) dt,
    R continuous across joins; a gap between adjacent intervals (a point's two standoffs) is
    bridged by the trapezoid of the two sides' integrands, and recorded in ``gaps``.

    Diagnostics: ``intervals`` (sorted by t_a), ``attempts`` (every attempt, in order),
    ``failed`` (the (t_a, t_b) of each interval kept at maximum depth without being accepted),
    ``strict`` (the stricter test), ``problem_calls`` (the problem's method calls, by method).
    """

    def __init__(
        self, intervals, attempts, problem_calls, degree, tol, max_depth, segments
    ):
        self.intervals = intervals
        self.attempts = attempts
        self.problem_calls = dict(problem_calls)
        self.degree = degree
        self.tol = tol
        self.max_depth = max_depth
        self.segments = list(segments)
        R0 = 0.0
        self.gaps = []
        prev = None
        for iv in intervals:
            iv.finish()
            if prev is not None:
                gap = iv.t_a - prev.t_b
                if gap > 0.0:
                    gi = 0.5 * gap * (float(prev.G(prev.t_b)) + float(iv.G(iv.t_a)))
                    R0 += gi
                    self.gaps.append((prev.t_b, iv.t_a, gi))
            iv.R0 = R0
            R0 += iv.R_span
            prev = iv
        self.failed = [(iv.t_a, iv.t_b) for iv in intervals if iv.failed]
        self.strict = strict_test(intervals, attempts)

    @property
    def domain(self) -> Tuple[float, float]:
        return self.intervals[0].t_a, self.intervals[-1].t_b

    @property
    def problem_calls_total(self) -> int:
        return sum(self.problem_calls.values())

    def locate(self, t: float, side: str = "lo") -> CollocationInterval:
        """
        The interval holding t. At a join, or inside a standoff gap, ``side`` "lo" picks the
        interval below and "hi" the one above.
        """
        if side not in ("lo", "hi"):
            raise ValueError(f"side must be 'lo' or 'hi', got {side!r}")
        lo, hi = self.domain
        if not (lo - LOCATE_SLACK <= t <= hi + LOCATE_SLACK):
            raise ValueError(
                f"t = {t!r} is outside the solution's domain [{lo!r}, {hi!r}]"
            )
        cands = [
            iv
            for iv in self.intervals
            if iv.t_a - LOCATE_SLACK <= t <= iv.t_b + LOCATE_SLACK
        ]
        if not cands:
            # t inside a standoff gap
            below = [iv for iv in self.intervals if iv.t_b < t]
            above = [iv for iv in self.intervals if iv.t_a > t]
            if side == "hi" and above:
                return above[0]
            if below:
                return below[-1]
            return above[0]
        if side == "hi":
            return cands[-1]
        return cands[0]

    def state(self, t: float, side: str = "lo") -> Tuple[float, float, float]:
        """(y, p, R) at t; in a gap, the chosen side's value at its end nearest t."""
        iv = self.locate(t, side)
        tt = min(max(t, iv.t_a), iv.t_b)
        return float(iv.Y(tt)), float(iv.P(tt)), iv.R0 + float(iv.Rint(tt))

    def y(self, t: float, side: str = "lo") -> float:
        return self.state(t, side)[0]

    def p(self, t: float, side: str = "lo") -> float:
        return self.state(t, side)[1]

    def R(self, t: float, side: str = "lo") -> float:
        return self.state(t, side)[2]


def _check_segments(segments) -> List[Tuple[float, float, int]]:
    out = []
    prev_b = None
    for seg in segments:
        t_a, t_b, n0 = seg
        t_a, t_b = float(t_a), float(t_b)
        if int(n0) != n0 or n0 < 1:
            raise ValueError(f"K_c segment {seg!r}: n0 must be a positive integer")
        if not t_b > t_a:
            raise ValueError(f"K_c segment {seg!r}: need t_a < t_b")
        if prev_b is not None and t_a < prev_b:
            raise ValueError(
                f"K_c segments must ascend without overlap: {seg!r} starts below {prev_b!r}"
            )
        prev_b = t_b
        out.append((t_a, t_b, int(n0)))
    if not out:
        raise ValueError("K_c: no segments")
    return out


def solve_segments(
    problem,
    segments: Sequence[Tuple[float, float, int]],
    *,
    degree: int,
    tol: float,
    max_depth: int = MAX_DEPTH,
    refuse: bool = True,
    on_attempt: Optional[Callable[[AttemptRecord], None]] = None,
) -> CollocationSolution:
    """
    K_c on the caller's segments, each (t_a, t_b, n0): split uniformly in t into n0 intervals,
    each solved, and bisected while not accepted, to ``max_depth``.

    Raises ``KummerSolveError`` if any interval is kept at maximum depth without being accepted
    (reason ``MAX_DEPTH``), or if the stricter test does not hold (``STRICT_TEST``). With
    ``refuse=False`` it returns the solution instead, its ``failed`` and ``strict`` saying so.
    ``on_attempt``, if given, receives an ``AttemptRecord`` for every attempt as it is made; the
    stricter test is read from the attempts the solver records itself, whether or not it is given.
    """
    # Why the solve can refuse:
    # [17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain].
    # - With no boundary condition, collocation picks out the non-oscillatory solution only on a
    #   segment that spans enough phase. At degree 24 prompt 17 found a floor only for a top
    #   interval with 2 omega L >= 30 (COLLOCATION-DOMAIN.md §2.3).
    # - Long top segments near the hand-over still failed, for a reason that was not established
    #   (spans of 75-1480 rad on QCD; the board entry).
    # - The stricter test refuses rather than warns: prompt 17's addendum found accepted solves
    #   that disagreed by 3.5e-4 rad where the condition numbers were 1.2e8 and 2.1e10
    #   (COLLOCATION-DOMAIN.md §10.1), which the acceptance test does not read.
    segs = _check_segments(segments)
    counting = CountingProblem(problem)
    done: List[CollocationInterval] = []
    attempts: List[AttemptRecord] = []
    # A Newton iterate on an interval that fails may overflow; its values are kept as they come
    # out (inf or nan) and the interval is not accepted. The warnings are silenced here only,
    # never in numpy's global state.
    with np.errstate(all="ignore"):
        for ta0, tb0, n0 in segs:
            edges = np.linspace(ta0, tb0, n0 + 1)
            todo = [(float(a), float(b), 0) for a, b in zip(edges[:-1], edges[1:])]
            while todo:
                ta, tb, d = todo.pop(0)
                iv = CollocationInterval(counting, ta, tb, d, degree)
                ok = iv.newton(tol)
                rec = AttemptRecord(
                    t_a=ta,
                    t_b=tb,
                    depth=d,
                    lead_span=iv.lead_span,
                    phase_crossed=iv.phase_crossed,
                    accepted=bool(ok),
                    cond=iv.cond,
                )
                attempts.append(rec)
                if on_attempt is not None:
                    on_attempt(rec)
                if ok or d >= max_depth:
                    iv.failed = not ok
                    done.append(iv)
                else:
                    tm = 0.5 * (ta + tb)
                    todo[0:0] = [(ta, tm, d + 1), (tm, tb, d + 1)]
        done.sort(key=lambda v: v.t_a)
        sol = CollocationSolution(
            done, attempts, counting.calls, degree, tol, max_depth, segs
        )
    if refuse:
        if sol.failed:
            ta, tb = sol.failed[0]
            raise KummerSolveError(
                KummerSolveError.MAX_DEPTH,
                f"K_c interval [{ta!r}, {tb!r}] kept at depth {max_depth} without being "
                f"accepted ({len(sol.failed)} such interval(s) of {len(done)})",
                result=sol,
            )
        if not sol.strict.holds:
            st = sol.strict
            short = [a for a in attempts if a.depth >= 1 and a.lead_span < STRICT_SPAN]
            where = (
                f"K_c on [{sol.domain[0]!r}, {sol.domain[1]!r}]: largest accepted condition "
                f"number {st.max_cond_accepted!r} (limit {STRICT_COND:g}); "
                f"{st.halved_below_span} halved attempt(s) spanning under {STRICT_SPAN:g} rad"
            )
            if short:
                a = min(short, key=lambda r: r.lead_span)
                where += (
                    f", the shortest {a.lead_span:.4g} rad on [{a.t_a!r}, {a.t_b!r}]"
                )
            raise KummerSolveError(KummerSolveError.STRICT_TEST, where, result=sol)
    return sol


def solve_collocation(
    problem,
    t_lo: float,
    t_hi: float,
    *,
    points: Sequence[float],
    standoff: float,
    intervals: Callable[[float, float], int],
    degree: int,
    tol: float,
    max_depth: int = MAX_DEPTH,
    refuse: bool = True,
    on_attempt: Optional[Callable[[AttemptRecord], None]] = None,
) -> CollocationSolution:
    """
    K_c on [t_lo, t_hi], cut at every point of ``points`` strictly inside it at u -+ ``standoff``
    (``segments_between``), each segment split into ``intervals(t_a, t_b)`` intervals uniform in
    t (the caller's rule; the adapter's is one per decade of the sector's x). Otherwise as
    ``solve_segments``.
    """
    segs = [
        (a, b, intervals(a, b))
        for a, b in segments_between(t_lo, t_hi, points, standoff)
    ]
    return solve_segments(
        problem,
        segs,
        degree=degree,
        tol=tol,
        max_depth=max_depth,
        refuse=refuse,
        on_attempt=on_attempt,
    )
