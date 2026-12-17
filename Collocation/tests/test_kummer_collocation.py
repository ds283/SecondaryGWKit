"""
K_c (``Collocation/kummer_collocation.py``) on prompt 16's constant-w stand-in (``standin.py``),
against its exact solution; with a null break point (prompt 19's control C3); its refusals; and
``on_attempt``. No Ray, no store, no project module.

Every threshold is the worst error measured with a stated margin. The accuracy test scores against
the 40-digit ``mpmath`` solution (``standin.errors_mp``), not ``scipy.special``'s, whose own error
over the same points (up to 9e-14 in y, 1.5e-13 rad in R) is above K_c's: against it a regression
below about 1e-13 passed (`[20-the-collocation-tests-cannot-see-a-kc-regression-below-1e-13]`).
"""

import math
import unittest

import numpy as np

from Collocation.kummer_collocation import (
    MAX_DEPTH,
    STRICT_COND,
    STRICT_SPAN,
    AttemptRecord,
    solve_collocation,
    solve_segments,
    strict_test,
)
from Collocation.problem import KummerSolveError, segments_between
from Collocation.tests import standin as si

#: the standoff the tests' callers use: production's BREAK_POINT_STANDOFF, as prompt 19's C3
#: used it (a caller's choice, never the package's)
STANDOFF = 1.0e-12

#: The accuracy thresholds at the reference setting: the measured worst over the four cells, against
#: the mpmath solution, times 10, rounded up. The errors are at the rounding of the arithmetic,
#: which another platform's BLAS or libm moves by factors of a few; 10 absorbs that. Measured worst
#: (2026-12-17): y 4.69e-15 (T, w = 2/9), R 2.49e-15 rad (T, w = 2/9). Against scipy the same
#: solutions read y 9.44e-14 and R 1.48e-13 rad, and the thresholds were 1e-12 and 2e-12.
KC_Y_THRESHOLD = 5.0e-14
KC_R_THRESHOLD = 3.0e-14


def solve(problem, points=(), **kw):
    ta, tb = si.kc_domain(problem)
    kw.setdefault("degree", si.REFERENCE_DEGREE)
    kw.setdefault("tol", si.REFERENCE_TOL)
    return solve_collocation(
        problem,
        ta,
        tb,
        points=list(points),
        standoff=STANDOFF,
        intervals=si.per_decade(problem),
        **kw,
    )


def alpha(problem, sol, t, side="lo"):
    return problem.alpha_lead(t) * math.exp(sol.y(t, side))


class TestAccuracy(unittest.TestCase):
    def test_kc_against_the_exact_solution_at_the_reference_setting(self):
        """
        K_c over x = 1000 .. e^3 (one segment, one interval per decade of x), degree 24,
        tolerance 1e-11, for T and G at w = 1/3 and 2/9: y and R against the Bessel modulus
        phase at 401 points uniform in t.
        """
        for sector, w in si.CELLS:
            P = si.ConstantW(sector, w)
            sol = solve(P)
            ts = si.kc_sample_t(P)
            states = [sol.state(float(t)) for t in ts]
            ey, eR = si.errors_mp(P, ts, [s[0] for s in states], [s[2] for s in states])
            with self.subTest(sector=sector, w=w):
                self.assertEqual(sol.failed, [])
                self.assertTrue(sol.strict.holds)
                self.assertLessEqual(ey, KC_Y_THRESHOLD)
                self.assertLessEqual(eR, KC_R_THRESHOLD)


class TestNullBreakPoint(unittest.TestCase):
    """
    Q6, prompt 19's C3 for K_c: one synthetic point halfway in t across the domain, passed in the
    list, where nothing jumps. The solve is cut there at u -+ standoff into two separate solves.
    """

    def test_a_null_point_costs_nothing(self):
        """
        With and without the point, alpha, y and R agree away from the gap: measured worst
        9.9e-15 (alpha, relative), 9.9e-15 (y) and 3.5e-15 rad (R), all at T, w = 2/9.
        Thresholds 10 times those, rounded up.

        Across the gap, alpha moves by its own change over 2 standoffs: alpha_hi(u + standoff) /
        alpha_lo(u - standoff) - 1 equals the exact solution's to 1.44e-15 (G, w = 2/9;
        threshold 1.5e-14). At T, w = 2/9, C3's cell, it is -1.66e-12, inside C3's measured
        1.6-1.8e-12 "between two separate K_c solves" (HYBRID-BREAKPOINTS.md §3). That size is
        2 standoffs times d ln alpha/dt = -m = -5/6: alpha's own change, not a difference
        between the solves.
        """
        for sector, w in si.CELLS:
            P = si.ConstantW(sector, w)
            ta, tb = si.kc_domain(P)
            u = 0.5 * (ta + tb)
            without = solve(P)
            with_ = solve(P, points=[u])
            ts = [float(t) for t in si.kc_sample_t(P) if abs(t - u) > STANDOFF]
            d_alpha = max(
                abs(alpha(P, with_, t) / alpha(P, without, t) - 1.0) for t in ts
            )
            d_y = max(abs(with_.y(t) - without.y(t)) for t in ts)
            d_R = max(abs(with_.R(t) - without.R(t)) for t in ts)
            jump = alpha(P, with_, u + STANDOFF, "hi") / alpha(
                P, with_, u - STANDOFF, "lo"
            )
            exact = [
                P.alpha_lead(t) * math.exp(float(si.exact_y(P.nu, P.x(t))))
                for t in (u - STANDOFF, u + STANDOFF)
            ]
            with self.subTest(sector=sector, w=w):
                self.assertEqual(len(with_.segments), 2)
                self.assertEqual(len(with_.gaps), 1)
                self.assertLessEqual(d_alpha, 1.0e-13)
                self.assertLessEqual(d_y, 1.0e-13)
                self.assertLessEqual(d_R, 4.0e-14)
                self.assertLessEqual(
                    abs((jump - 1.0) - (exact[1] / exact[0] - 1.0)), 1.5e-14
                )
                if (sector, w) == ("T", 2.0 / 9.0):
                    self.assertTrue(1.6e-12 <= abs(jump - 1.0) <= 1.8e-12)

    def test_side_picks_the_interval_below_or_above(self):
        P = si.ConstantW("T", 2.0 / 9.0)
        ta, tb = si.kc_domain(P)
        u = 0.5 * (ta + tb)
        sol = solve(P, points=[u])
        lo_iv = sol.locate(u, "lo")
        hi_iv = sol.locate(u, "hi")
        self.assertEqual(lo_iv.t_b, u - STANDOFF)
        self.assertEqual(hi_iv.t_a, u + STANDOFF)
        with self.assertRaises(ValueError):
            sol.state(tb + 1.0)


class TestRefusals(unittest.TestCase):
    """Q7: each failure refuses by default, by name; refuse=False returns the diagnostics."""

    def test_an_interval_kept_at_maximum_depth_refuses(self):
        """
        A segment spanning 2(x_hi - x_lo) = 14 rad of leading phase (x = 12 .. 5, T, w = 2/9):
        under the 30 rad prompt 17 found collocation needs, and bisection cannot supply it, so
        every interval reaches depth 6 unaccepted.
        """
        P = si.ConstantW("T", 2.0 / 9.0)
        seg = [(P.t_of_x(12.0), P.t_of_x(5.0), 1)]
        with self.assertRaises(KummerSolveError) as cm:
            solve_segments(P, seg, degree=24, tol=1e-11)
        self.assertEqual(cm.exception.reason, KummerSolveError.MAX_DEPTH)
        self.assertIn("interval not accepted at maximum depth", str(cm.exception))
        self.assertIn(f"depth {MAX_DEPTH}", str(cm.exception))
        sol = solve_segments(P, seg, degree=24, tol=1e-11, refuse=False)
        self.assertEqual(len(sol.failed), 2**MAX_DEPTH)
        self.assertEqual(len(sol.attempts), 2 ** (MAX_DEPTH + 1) - 1)
        self.assertFalse(sol.strict.holds)
        self.assertIs(cm.exception.result.__class__, sol.__class__)

    def test_the_stricter_test_not_holding_refuses(self):
        """
        C3's R2 upper K_c, in kind: one interval spanning 53 rad (x = 34 .. e^2, T, w = 2/9) at
        degree 32 is accepted, with condition number 2.5e4 > 1e4. At degree 24 the same interval
        holds the test (3.97e3).
        """
        P = si.ConstantW("T", 2.0 / 9.0)
        seg = [(P.t_of_x(34.0), P.t_of_x(math.exp(2.0)), 1)]
        with self.assertRaises(KummerSolveError) as cm:
            solve_segments(P, seg, degree=32, tol=1e-11)
        self.assertEqual(cm.exception.reason, KummerSolveError.STRICT_TEST)
        self.assertIn("stricter test does not hold", str(cm.exception))
        sol = solve_segments(P, seg, degree=32, tol=1e-11, refuse=False)
        self.assertEqual(sol.failed, [])
        self.assertGreater(sol.strict.max_cond_accepted, STRICT_COND)
        self.assertFalse(sol.strict.cond_ok)
        self.assertFalse(sol.strict.holds)
        held = solve_segments(P, seg, degree=24, tol=1e-11)
        self.assertTrue(held.strict.holds)

    def test_the_stricter_test_reads_halved_attempts_below_the_span(self):
        """strict_test's other branch: an accepted halved attempt under STRICT_SPAN fails it."""

        class Iv:
            failed = False
            cond = 10.0

        def rec(depth, span):
            return AttemptRecord(0.0, 1.0, depth, span, span, True, 10.0)

        self.assertTrue(strict_test([Iv()], [rec(0, 10.0), rec(1, STRICT_SPAN)]).holds)
        st = strict_test([Iv()], [rec(0, 10.0), rec(1, 0.5 * STRICT_SPAN)])
        self.assertFalse(st.holds)
        self.assertTrue(st.cond_ok)
        self.assertEqual(st.halved_below_span, 1)
        self.assertEqual(st.min_halved_span, 0.5 * STRICT_SPAN)


class TestOnAttempt(unittest.TestCase):
    def test_called_once_per_attempt_and_the_test_is_the_same_without_it(self):
        for sector, w, seg_x, degree in (
            ("T", 2.0 / 9.0, (12.0, 5.0), 24),  # bisected to depth 6
            ("G", 1.0 / 3.0, (1000.0, math.exp(3.0)), 24),  # accepted
            ("T", 2.0 / 9.0, (34.0, math.exp(2.0)), 32),  # the stricter test fails
        ):
            P = si.ConstantW(sector, w)
            seg = [(P.t_of_x(seg_x[0]), P.t_of_x(seg_x[1]), 2)]
            seen = []
            a = solve_segments(
                P, seg, degree=degree, tol=1e-11, refuse=False, on_attempt=seen.append
            )
            b = solve_segments(P, seg, degree=degree, tol=1e-11, refuse=False)
            with self.subTest(sector=sector, w=w, seg_x=seg_x):
                self.assertEqual(seen, a.attempts)
                self.assertEqual(len(seen), len(b.attempts))
                self.assertEqual(a.strict, b.strict)
                self.assertTrue(all(isinstance(r, AttemptRecord) for r in seen))


class TestInterface(unittest.TestCase):
    def test_segments_between_cuts_at_every_interior_point(self):
        segs = segments_between(0.0, 10.0, [12.0, 5.0, -1.0, 2.0, 10.0], 0.25)
        self.assertEqual(segs, [(0.0, 1.75), (2.25, 4.75), (5.25, 10.0)])
        self.assertEqual(segments_between(0.0, 1.0, [], 0.1), [(0.0, 1.0)])
        with self.assertRaises(ValueError):
            segments_between(0.0, 1.0, [0.5], 0.6)

    def test_problem_calls_are_counted(self):
        """Every node calls alpha_lead, q_rest and y_guess once; each interval's centre calls
        alpha_lead and dln_alpha_lead once more."""
        P = si.ConstantW("G", 1.0 / 3.0)
        sol = solve(P)
        n_att = len(sol.attempts)
        N = si.REFERENCE_DEGREE + 1
        self.assertEqual(sol.problem_calls["q_rest"], N * n_att)
        self.assertEqual(sol.problem_calls["y_guess"], N * n_att)
        self.assertEqual(sol.problem_calls["alpha_lead"], (N + 1) * n_att)
        self.assertEqual(sol.problem_calls["dln_alpha_lead"], n_att)
        self.assertEqual(sol.problem_calls["friction"], 0)

    def test_numpy_error_state_is_left_alone(self):
        before = np.geterr()
        P = si.ConstantW("T", 2.0 / 9.0)
        solve_segments(
            P, [(P.t_of_x(12.0), P.t_of_x(5.0), 1)], degree=24, tol=1e-11, refuse=False
        )
        self.assertEqual(np.geterr(), before)


if __name__ == "__main__":
    unittest.main()
