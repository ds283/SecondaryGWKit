"""
The Chebyshev primitives (``Collocation/chebyshev.py``): differentiation, Clenshaw-Curtis weights,
coefficients and the interpolant's antiderivative, and the conventions the module docstring
states.
"""

import unittest

import numpy as np
from numpy.polynomial import chebyshev as npcheb

from Collocation import chebyshev as ch

EPS = float(np.finfo(float).eps)

#: the node counts tested: AdaptiveLevin's orders (16, 24 and their CC grids) and K_c's (25, 33)
NODE_COUNTS = (5, 8, 16, 24, 25, 33, 47)

#: spans tested: the reference interval, a unit span, and K_c-like spans in t far from 0
SPANS = ((-1.0, 1.0), (0.0, 1.0), (21.3, 21.9), (17.0, 27.5))


def offset(a, b):
    """1 + max(|a|, |b|)/(b - a): the nodes carry rounding of ulp(max |t|), which is this much
    of the span's own width; the errors below scale with it."""
    return 1.0 + max(abs(a), abs(b)) / (b - a)


def monomial_values(t, a, b, k):
    """s^k on [a, b], s = (2t - a - b)/(b - a) in [-1, 1], and its derivative in t."""
    s = (2.0 * t - a - b) / (b - a)
    d = k * s ** (k - 1) * 2.0 / (b - a) if k > 0 else np.zeros_like(t)
    return s**k, d


class TestDerivativeMatrix(unittest.TestCase):
    def test_D_differentiates_every_polynomial_of_degree_below_N(self):
        """
        D applied to s^k on the nodes, k = 0 .. N - 1, gives k s^(k-1) (2/(b - a)), to
        16 N^2 eps K of max(1, max |s^k'|), K = ``offset(a, b)``. D's entries grow as N^2, and the
        nodes' rounding enters at K times the span's width. Measured worst 1.39 N^2 eps K
        (N = 47, [0, 1], k = 0); the bound is a factor of 11.5 over it, for other platforms'
        rounding.
        """
        for N in NODE_COUNTS:
            for a, b in SPANS:
                t, D = ch.lobatto_matrices((a, b), N)
                for k in range(N):
                    v, dv = monomial_values(t, a, b, k)
                    scale = max(1.0, float(np.max(np.abs(dv))))
                    err = float(np.max(np.abs(D @ v - dv)))
                    with self.subTest(N=N, span=(a, b), k=k):
                        self.assertLessEqual(
                            err, 16.0 * N * N * EPS * scale * offset(a, b)
                        )

    def test_nodes_descend_and_end_nodes_are_the_span_ends(self):
        for N in NODE_COUNTS:
            for a, b in SPANS:
                t, _ = ch.lobatto_matrices((a, b), N)
                with self.subTest(N=N, span=(a, b)):
                    self.assertEqual(t[0], b)
                    self.assertEqual(t[-1], a)
                    self.assertTrue(np.all(np.diff(t) < 0.0))

    def test_cached_base_arrays_are_read_only(self):
        x, D = ch.lobatto_base(25)
        w = ch.cc_weights_base(25)
        for arr in (x, D, w):
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):
                arr[0] = 0.0
        # the scaled arrays are new, and writing to them leaves the base untouched
        t, Ds = ch.lobatto_matrices((0.0, 2.0), 25)
        t[1] = 7.0
        Ds[0, 0] = 7.0
        self.assertNotEqual(ch.lobatto_base(25)[0][1], 7.0)
        self.assertNotEqual(ch.lobatto_base(25)[1][0, 0], 7.0)


class TestClenshawCurtis(unittest.TestCase):
    def test_weights_integrate_every_polynomial_of_degree_below_N(self):
        """
        sum_j w_j s(t_j)^k equals int_a^b s^k dt = (b - a)/2 (1 - (-1)^(k+1))/(k + 1), to
        4 N eps K (b - a)/2. Measured worst 0.26 N eps K (N = 5, [21.3, 21.9], k = 1); the bound
        is a factor of 15 over it.
        """
        for N in NODE_COUNTS:
            for a, b in SPANS:
                t, _ = ch.lobatto_matrices((a, b), N)
                w = ch.cc_weights((a, b), N)
                for k in range(N):
                    v, _ = monomial_values(t, a, b, k)
                    exact = (b - a) / 2.0 * (1.0 - (-1.0) ** (k + 1)) / (k + 1)
                    with self.subTest(N=N, span=(a, b), k=k):
                        self.assertLessEqual(
                            abs(float(np.dot(w, v)) - exact),
                            4.0 * N * EPS * offset(a, b) * (b - a) / 2.0,
                        )


class TestCoefficientsAndInterpolant(unittest.TestCase):
    def test_coefficients_round_trip_through_Chebyshev(self):
        """
        Values of a known Chebyshev series on the descending nodes give back its coefficients,
        to 2 N eps K of the series' size sum |c_k|, and the numpy Chebyshev built from them
        reproduces the values at the nodes, to 20 N eps K. Measured worst 0.13 and 1.8 N eps K
        (N = 24 and 47, [21.3, 21.9]); the bounds are factors of 15 and 11 over them.
        """
        rng = np.random.default_rng(20)
        for N in NODE_COUNTS:
            for a, b in SPANS:
                coef = rng.uniform(-1.0, 1.0, N)
                t, _ = ch.lobatto_matrices((a, b), N)
                values = npcheb.Chebyshev(coef, domain=[a, b])(t)
                back = ch.chebyshev_coefficients(values)
                interp = ch.chebyshev_interpolant(values, a, b)
                scale = float(np.sum(np.abs(coef))) * N * EPS * offset(a, b)
                with self.subTest(N=N, span=(a, b)):
                    self.assertLessEqual(
                        float(np.max(np.abs(back - coef))), 2.0 * scale
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(interp(t) - values))), 20.0 * scale
                    )

    def test_antiderivative_matches_a_closed_form(self):
        """
        The interpolant of exp(c t) on [a, b] at N = 25 nodes, integrated from a, against
        (exp(c t) - exp(c a))/c at 50 points, with c (b - a) in {0.5, -1.7, 3}: to 20 eps K
        relative to the integral's size. At these c the interpolation error of exp at 25 nodes
        is far below the rounding. Measured worst 1.75 eps K ([21.3, 21.9], c (b - a) = 3); the
        bound is a factor of 11 over it.
        """
        for a, b in SPANS:
            for c_span in (0.5, -1.7, 3.0):
                c = c_span / (b - a)
                t, _ = ch.lobatto_matrices((a, b), 25)
                F = ch.chebyshev_interpolant(np.exp(c * t), a, b).integ(lbnd=a)
                ts = np.linspace(a, b, 50)
                exact = (np.exp(c * ts) - np.exp(c * a)) / c
                size = float(np.max(np.abs(exact)))
                with self.subTest(span=(a, b), c_span=c_span):
                    self.assertLessEqual(
                        float(np.max(np.abs(F(ts) - exact))),
                        20.0 * EPS * offset(a, b) * size,
                    )


if __name__ == "__main__":
    unittest.main()
