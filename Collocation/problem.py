"""
What both Kummer solvers share: the problem's interface, the refusal, the segments a list of
points cuts a span into, and the count of the problem's method calls.

The solvers know nothing about a cosmology. The variable is t, the problem is five functions of t,
the points are a list of floats in t and the standoff is a number, all the caller's. Nothing here
names a point or a standoff by value.
"""

from typing import Dict, List, Protocol, Sequence, Tuple, runtime_checkable


@runtime_checkable
class KummerProblem(Protocol):
    """
    A second-order equation in normal form in t, v'' + Q_t v = 0 for some function v of the
    sector, whose non-oscillatory phase rate alpha = d theta/dt solves Kummer's equation

        alpha^2 = Q_t - S[alpha]/2,    S[alpha] = (ln alpha)'' - ((ln alpha)')^2 / 2.

    The solvers write it for y = ln(alpha/alpha_lead), with alpha_lead a positive leading part of
    sqrt(Q_t) the caller chooses, so that y is small where alpha_lead is a good approximation.

    Each method takes a float t and returns a float:

    * ``alpha_lead(t)``: alpha_lead > 0.
    * ``dln_alpha_lead(t)``: (ln alpha_lead)', its derivative in t.
    * ``q_rest(t)``: Q_t - alpha_lead^2, the rest of the normal-form coefficient in t.
    * ``y_guess(t)``: the starting value of y at a collocation node for K_c's Newton iteration.
    * ``friction(t)``: a_t, the coefficient of dv/dt in the sector's own equation in t,
      v'' + a_t v' + ... = 0, before it is put in normal form. Used only to restart K at a point
      (``kummer_ivp``): where the sector's function and its derivative are continuous across a
      point, alpha is continuous and p = d ln alpha/dt jumps by -(a_t above - a_t below).
    """

    def alpha_lead(self, t: float) -> float: ...

    def dln_alpha_lead(self, t: float) -> float: ...

    def q_rest(self, t: float) -> float: ...

    def y_guess(self, t: float) -> float: ...

    def friction(self, t: float) -> float: ...


PROBLEM_METHODS = ("alpha_lead", "dln_alpha_lead", "q_rest", "y_guess", "friction")


class KummerSolveError(RuntimeError):
    """
    A solve that did not pass (`handover` design §2, P3: the object fails loudly). ``reason`` is
    one of ``REASONS``; the message names it and the interval or t at which it arose. ``result``,
    when set, is the solver's result with its diagnostics, as ``refuse=False`` would have
    returned it.
    """

    #: K_c: an interval kept at maximum depth without being accepted
    MAX_DEPTH = "interval not accepted at maximum depth"
    #: K_c: the stricter test did not hold
    STRICT_TEST = "stricter test does not hold"
    #: K: scipy's Radau stepper failed
    RADAU_FAILED = "Radau step failed"
    #: K: the cap on accepted steps was reached
    STEP_CAP = "step cap reached"

    REASONS = (MAX_DEPTH, STRICT_TEST, RADAU_FAILED, STEP_CAP)

    def __init__(self, reason: str, where: str, result=None):
        if reason not in self.REASONS:
            raise ValueError(f"KummerSolveError: unknown reason {reason!r}")
        self.reason = reason
        self.where = where
        self.result = result
        super().__init__(f"{reason}: {where}")


def interior_points(t_lo: float, t_hi: float, points: Sequence[float]) -> List[float]:
    """The points strictly inside (t_lo, t_hi), ascending."""
    return [float(u) for u in sorted(points) if t_lo < u < t_hi]


def segments_between(
    t_lo: float, t_hi: float, points: Sequence[float], standoff: float
) -> List[Tuple[float, float]]:
    """
    [t_lo, t_hi] cut at every point u strictly inside it, each cut at u - standoff and
    u + standoff: [(t_lo, u_1 - standoff), (u_1 + standoff, u_2 - standoff), ..., (.., t_hi)].
    With no point inside, [(t_lo, t_hi)]. The points and the standoff are the caller's.
    """
    if not t_hi > t_lo:
        raise ValueError(
            f"segments_between: need t_lo < t_hi, got [{t_lo!r}, {t_hi!r}]"
        )
    if not standoff >= 0.0:
        raise ValueError(f"segments_between: negative standoff {standoff!r}")
    inside = interior_points(t_lo, t_hi, points)
    edges = [float(t_lo)]
    for u in inside:
        edges += [u - standoff, u + standoff]
    edges.append(float(t_hi))
    segs = list(zip(edges[0::2], edges[1::2]))
    for a, b in segs:
        if not b > a:
            raise ValueError(
                f"segments_between: points {inside!r} with standoff {standoff!r} leave an "
                f"empty segment [{a!r}, {b!r}]"
            )
    return segs


class CountingProblem:
    """
    The caller's problem, with every method call counted (prompt 19's ``q_evals``, generalised to
    each of the five methods). The arithmetic is the problem's own: each call is passed through
    unchanged.
    """

    def __init__(self, problem):
        missing = [
            m for m in PROBLEM_METHODS if not callable(getattr(problem, m, None))
        ]
        if missing:
            raise TypeError(f"KummerProblem: missing method(s) {missing}")
        self._problem = problem
        self.calls: Dict[str, int] = {m: 0 for m in PROBLEM_METHODS}

    def alpha_lead(self, t):
        self.calls["alpha_lead"] += 1
        return self._problem.alpha_lead(t)

    def dln_alpha_lead(self, t):
        self.calls["dln_alpha_lead"] += 1
        return self._problem.dln_alpha_lead(t)

    def q_rest(self, t):
        self.calls["q_rest"] += 1
        return self._problem.q_rest(t)

    def y_guess(self, t):
        self.calls["y_guess"] += 1
        return self._problem.y_guess(t)

    def friction(self, t):
        self.calls["friction"] += 1
        return self._problem.friction(t)

    @property
    def total(self) -> int:
        return sum(self.calls.values())
