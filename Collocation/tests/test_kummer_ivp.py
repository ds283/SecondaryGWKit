"""
K (``Collocation/kummer_ivp.py``) on prompt 16's constant-w stand-in (``standin.py``), against its
exact solution; with a null break point (prompt 19's control C3); the restart rule on a problem that
steps at a point; and the refusals on the step cap and on a failed Radau step. No Ray, no store, no
project module.

Thresholds as in ``test_kummer_collocation.py``: the measured worst with a stated margin, scored
against the 40-digit ``mpmath`` solution (``standin.errors_mp``). K starts from scipy's exact state
(``standin.exact_state``), whose error is below K's own by two orders.
"""

import math
import unittest

import numpy as np

from Collocation.kummer_ivp import STEP_CAP, integrate_kummer, restart_across
from Collocation.problem import KummerSolveError
from Collocation.tests import standin as si

#: the standoff the tests' callers use (production's BREAK_POINT_STANDOFF, as C3 used it)
STANDOFF = 1.0e-12

#: The accuracy thresholds at the reference setting (tol 1e-11): the measured worst over the four
#: cells times 10, rounded up, for another platform's rounding (as for K_c). Measured worst against
#: scipy: y 1.36e-13 (T, w = 1/3), R 1.12e-13 rad (G, w = 2/9); against mpmath (2026-12-17):
#: y 1.31e-13 (T, w = 1/3), R 9.22e-14 rad (G, w = 2/9). K's own error, not the reference's.
K_Y_THRESHOLD = 2.0e-12
K_R_THRESHOLD = 2.0e-12

#: one machine epsilon
EPS = float(np.finfo(float).eps)


def run(problem, points=(), stops=None, **kw):
    t0, t_top = si.k_domain(problem)
    y0, p0 = si.exact_state(problem, t0)
    kw.setdefault("tol", si.REFERENCE_TOL)
    return integrate_kummer(
        problem,
        t0,
        (y0, p0, 0.0),
        t_top,
        points=list(points),
        standoff=STANDOFF,
        stops=si.k_stops(problem) if stops is None else stops,
        **kw,
    )


class TestAccuracy(unittest.TestCase):
    def test_k_against_the_exact_solution_at_the_reference_setting(self):
        """
        K from the exact (y, p) at x = e^5 up to x = e^2, tolerance 1e-11, for T and G at
        w = 1/3 and 2/9: y and R against the Bessel modulus phase at the 40 stops.
        """
        for sector, w in si.CELLS:
            P = si.ConstantW(sector, w)
            res = run(P)
            ts = sorted(res.states)
            ey, eR = si.errors_mp(
                P, ts, [res.states[t][0] for t in ts], [res.states[t][2] for t in ts]
            )
            with self.subTest(sector=sector, w=w):
                self.assertEqual(res.status, "ok")
                self.assertEqual(len(ts), si.K_STOPS + 1)
                self.assertLessEqual(ey, K_Y_THRESHOLD)
                self.assertLessEqual(eR, K_R_THRESHOLD)

    def test_states_are_keyed_by_the_exact_t_requested(self):
        P = si.ConstantW("G", 2.0 / 9.0)
        t0, t_top = si.k_domain(P)
        stops = si.k_stops(P)
        res = run(P, stops=stops)
        self.assertEqual(set(res.states), set(stops) | {t0, t_top})
        with self.assertRaises(ValueError):
            run(P, stops=[t_top + 0.1])
        u = 0.5 * (t0 + t_top)
        with self.assertRaises(ValueError):
            run(P, points=[u], stops=[u])  # inside the standoff gap


class TestNullBreakPoint(unittest.TestCase):
    """Q6, prompt 19's C3 for K: one synthetic point halfway in t, passed in the list."""

    def test_alpha_is_continuous_across_the_restart_and_the_point_costs_little(self):
        """
        alpha's jump across the restart, alpha_lead(u + s) e^{y_hi} / (alpha_lead(u - s) e^{y_lo})
        - 1, is at the rounding: measured worst 2.2e-16 (C3: 2.2e-16); asserted within 4 eps.

        With and without the point, y and R at the stops differ by at most 1.95e-12 and
        1.05e-12 rad (T, w = 1/3). That is the standoff's own size: the restart carries alpha
        across the gap unchanged, where the solution moves by 2 standoffs times d ln alpha/dt
        (-m = -1 here). Thresholds 10 times those, rounded up: 2e-11.
        """
        for sector, w in si.CELLS:
            P = si.ConstantW(sector, w)
            t0, t_top = si.k_domain(P)
            u = 0.5 * (t0 + t_top)
            stops = [t for t in si.k_stops(P) if abs(t - u) > STANDOFF]
            without = run(P, stops=stops)
            with_ = run(P, points=[u], stops=stops)
            ((u_, before, after),) = with_.restarts
            jump = (
                P.alpha_lead(u + STANDOFF)
                * math.exp(after[0])
                / (P.alpha_lead(u - STANDOFF) * math.exp(before[0]))
            )
            keys = stops + [t_top]
            d_y = max(abs(with_.states[t][0] - without.states[t][0]) for t in keys)
            d_R = max(abs(with_.states[t][2] - without.states[t][2]) for t in keys)
            with self.subTest(sector=sector, w=w):
                self.assertEqual(u_, u)
                self.assertEqual(with_.crossed, [u])
                self.assertLessEqual(abs(jump - 1.0), 4.0 * EPS)
                self.assertLessEqual(d_y, 2.0e-11)
                self.assertLessEqual(d_R, 2.0e-11)


class Stepped:
    """
    A problem whose alpha_lead and a_t step at a point u: the stand-in, with alpha_lead scaled by
    1 + DELTA and a_t moved by FRICTION_STEP above u.
    """

    # arbitrary steps, large enough that a rule ignoring either would fail by far more than eps
    DELTA = 5.27e-4
    FRICTION_STEP = 0.03

    def __init__(self, base, u):
        self.base = base
        self.u = u

    def alpha_lead(self, t):
        a = self.base.alpha_lead(t)
        return a * (1.0 + self.DELTA) if t > self.u else a

    def dln_alpha_lead(self, t):
        return self.base.dln_alpha_lead(t)

    def q_rest(self, t):
        return self.base.q_rest(t)

    def y_guess(self, t):
        return self.base.y_guess(t)

    def friction(self, t):
        f = self.base.friction(t)
        return f + self.FRICTION_STEP if t > self.u else f


class TestRestartRule(unittest.TestCase):
    def test_states_obey_the_restart_formulas(self):
        """
        At a point where alpha_lead and a_t step, the state at u + standoff is
        y_lo + ln(alpha_lead(u - s)/alpha_lead(u + s)), p_lo - [a_t(u + s) - a_t(u - s)], R_lo,
        exactly as formed; alpha_lead e^y is continuous to 4 eps.
        """
        base = si.ConstantW("T", 2.0 / 9.0)
        t0, t_top = si.k_domain(base)
        u = 0.5 * (t0 + t_top)
        P = Stepped(base, u)
        y0, p0 = si.exact_state(base, t0)
        res = integrate_kummer(
            P,
            t0,
            (y0, p0, 0.0),
            t_top,
            points=[u],
            standoff=STANDOFF,
            tol=si.REFERENCE_TOL,
        )
        lo, hi = u - STANDOFF, u + STANDOFF
        y_lo, p_lo, R_lo = res.states[lo]
        y_hi, p_hi, R_hi = res.states[hi]
        self.assertEqual(y_hi, y_lo + math.log(P.alpha_lead(lo) / P.alpha_lead(hi)))
        self.assertEqual(p_hi, p_lo - (P.friction(hi) - P.friction(lo)))
        self.assertEqual(R_hi, R_lo)
        self.assertEqual(
            (y_hi, p_hi, R_hi), restart_across(P, u, STANDOFF, y_lo, p_lo, R_lo)
        )
        # the step itself, plus alpha_lead's own change across the gap
        self.assertAlmostEqual(
            y_lo - y_hi,
            math.log1p(Stepped.DELTA)
            + math.log(base.alpha_lead(hi) / base.alpha_lead(lo)),
            delta=1e-15,
        )
        self.assertAlmostEqual(p_lo - p_hi, Stepped.FRICTION_STEP, delta=1e-15)
        jump = P.alpha_lead(hi) * math.exp(y_hi) / (P.alpha_lead(lo) * math.exp(y_lo))
        self.assertLessEqual(abs(jump - 1.0), 4.0 * EPS)


class Blowup:
    """
    A problem whose K solution blows up at t = T_BLOWUP, so that Radau's step size falls below the
    spacing of the floats and the stepper fails. With alpha_lead negligible and dln_alpha_lead and
    q_rest zero, p' = p^2/2, so from p(0) = 1, p = 2/(2 - t).
    """

    T_BLOWUP = 2.0

    def alpha_lead(self, t):
        return 1.0e-30

    def dln_alpha_lead(self, t):
        return 0.0

    def q_rest(self, t):
        return 0.0

    def y_guess(self, t):
        return 0.0

    def friction(self, t):
        return 0.0


class TestRefusals(unittest.TestCase):
    def test_the_step_cap_refuses(self):
        """The cap, lowered through the keyword (the constant stays STEP_CAP = 200,000)."""
        self.assertEqual(STEP_CAP, 200_000)
        P = si.ConstantW("T", 1.0 / 3.0)
        with self.assertRaises(KummerSolveError) as cm:
            run(P, step_cap=25)
        self.assertEqual(cm.exception.reason, KummerSolveError.STEP_CAP)
        self.assertIn("step cap reached", str(cm.exception))
        res = run(P, step_cap=25, refuse=False)
        self.assertEqual(res.reason, KummerSolveError.STEP_CAP)
        self.assertEqual(res.nsteps, 25)
        self.assertNotEqual(res.status, "ok")
        t0, t_top = si.k_domain(P)
        self.assertNotIn(t_top, res.states)
        self.assertEqual(cm.exception.result.nsteps, 25)

    def test_a_failed_radau_step_refuses(self):
        """
        Radau fails on a solution that blows up in finite time (``Blowup``, at t = 2); the run
        stops there and refuses (``[20-ks-radau-failure-refusal-has-no-test]``, closed).
        """
        P = Blowup()
        kw = dict(points=[], standoff=STANDOFF, tol=si.REFERENCE_TOL)
        with self.assertRaises(KummerSolveError) as cm:
            integrate_kummer(P, 0.0, (0.0, 1.0, 0.0), 3.0, **kw)
        self.assertEqual(cm.exception.reason, KummerSolveError.RADAU_FAILED)
        self.assertIn("Radau step failed", str(cm.exception))
        res = integrate_kummer(P, 0.0, (0.0, 1.0, 0.0), 3.0, refuse=False, **kw)
        self.assertEqual(res.reason, KummerSolveError.RADAU_FAILED)
        self.assertTrue(res.status.startswith("Radau failed at t="), res.status)
        t_failed = float(res.status.split("t=", 1)[1].split(":", 1)[0])
        self.assertAlmostEqual(t_failed, Blowup.T_BLOWUP, delta=1.0e-6)
        self.assertNotIn(3.0, res.states)
        self.assertEqual(cm.exception.result.status, res.status)

    def test_numpy_error_state_is_left_alone(self):
        before = np.geterr()
        run(si.ConstantW("G", 1.0 / 3.0))
        self.assertEqual(np.geterr(), before)


if __name__ == "__main__":
    unittest.main()
