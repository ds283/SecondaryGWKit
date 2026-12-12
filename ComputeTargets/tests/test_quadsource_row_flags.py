"""
prompts/levin-phase-floor/09-row-bound-and-row-converged.md section 8.2 item 4: numeric_quad's report from scipy,
and the two stored values a QuadSourceIntegral row carries beside total_converged since 09 (gate G4, Q-B (c)):

  * numeric_quad_converged -- True iff no numeric_quad sub-interval's scipy quad returned a message;
  * total_within_request   -- total_abserr <= max(rtol * |total|, A_row), where A_row is (1 + z_response) times
                              the sum of the atol shares actually passed to the phase-group Levin calls and to
                              numeric_quad_integral, recorded in metadata["A_row"].

TestQuadReport runs Quadrature.simple_quadrature._quadrature_quad_impl on integrands of its own: its value and
abserr equal, by float.hex, those of scipy's quad called as production called it before 09 (without
full_output); an integrand that exhausts limit=100 is reported, and the IntegrationWarning is still emitted; a
smooth one is not.

The row tests run evaluate_QuadSource_integral itself on a stand-in row whose partition is given, not built:
build_partition, _check_bessel_order and analytic_integral are replaced in QuadSourceIntegral's namespace, and so
are build_phase_groups, _phase_group_knots and adaptive_levin_sincos, the last by a recorder that keeps the atol
each call was passed and returns the value and abserr the test sets. phase_group_Levin_integral and
numeric_quad_integral are production's; numeric_quad_integral's integrand is the stand-in Green's function times
a unit source over a unit Hubble rate, integrated by scipy's quad. Nothing is a value of the physics.

No Ray, no datastore.
"""

import importlib
import unittest
import warnings
from math import cos, exp, fsum, log
from types import SimpleNamespace
from unittest import mock

from scipy.integrate import IntegrationWarning, quad

from Quadrature.simple_quadrature import _quadrature_quad_impl

qsi = importlib.import_module("ComputeTargets.QuadSourceIntegral")


def _oscillatory(x):
    return cos(20000.0 * x)


def _smooth(x):
    return exp(-0.5 * x)


class TestQuadReport(unittest.TestCase):
    ATOL = 1e-14
    RTOL = 1e-12

    def _before(self, f, a, b):
        """What production's call returned before 09: scipy's quad without full_output."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            return quad(f, a=a, b=b, epsabs=self.ATOL, epsrel=self.RTOL, limit=100)

    def _impl(self, integrand, a, b):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _quadrature_quad_impl(integrand, a, b, self.ATOL, self.RTOL)
        return result, [w for w in caught if issubclass(w.category, IntegrationWarning)]

    def test_value_and_abserr_are_unchanged_by_the_report(self):
        for name, f, a, b in (
            ("oscillatory", _oscillatory, 0.0, 1.0),
            ("smooth", _smooth, 0.0, 3.0),
            ("reversed", _smooth, 3.0, 0.0),
        ):
            with self.subTest(integrand=name):
                value, abserr = self._before(f, a, b)
                result, _ = self._impl([f], a, b)
                self.assertEqual(result["value"].hex(), value.hex())
                self.assertEqual(result["abserr"].hex(), abserr.hex())

    def test_an_integrand_that_exhausts_the_limit_is_reported_and_warned(self):
        # what scipy itself says, so that the text is compared with scipy's own
        with warnings.catch_warnings(record=True) as scipy_caught:
            warnings.simplefilter("always")
            quad(_oscillatory, 0.0, 1.0, epsabs=self.ATOL, epsrel=self.RTOL, limit=100)
        (expected,) = [str(w.message) for w in scipy_caught]
        self.assertTrue(expected.startswith("The maximum number of subdivisions (100)"))

        result, caught = self._impl([_oscillatory], 0.0, 1.0)
        self.assertIs(result["quad_message_returned"], True)
        self.assertEqual(result["quad_message"], expected)
        self.assertEqual([str(w.message) for w in caught], [expected])

    def test_a_smooth_integrand_is_not_reported(self):
        result, caught = self._impl([_smooth], 0.0, 3.0)
        self.assertIs(result["quad_message_returned"], False)
        self.assertIsNone(result["quad_message"])
        self.assertEqual(caught, [])

    def test_several_integrands_are_reported_each(self):
        """As _three_bessel_quad calls it: a list per integrand, in order."""
        result, caught = self._impl([_smooth, _oscillatory], 0.0, 1.0)
        self.assertEqual(result["quad_message_returned"], [False, True])
        self.assertIsNone(result["quad_message"][0])
        self.assertTrue(
            result["quad_message"][1].startswith("The maximum number of subdivisions")
        )
        self.assertEqual(len(caught), 1)


# ---------------------------------------------------------------------------------------------
# a stand-in row


class _Wavenumber:
    def __init__(self, k, store_id):
        self.k = k
        self.k_inv_Mpc = k
        self.store_id = store_id


class _Exit:
    def __init__(self, k, store_id):
        self.k = _Wavenumber(k, store_id)


class _Z:
    def __init__(self, z):
        self.z = z


class _ModelFunctions:
    @staticmethod
    def tau(z):
        return 1.0 / (1.0 + z)

    @staticmethod
    def Hubble(z):
        return 1.0

    @staticmethod
    def wBackground(z):
        return 1.0 / 3.0


class _Model:
    functions = _ModelFunctions()


class _GkFunctions:
    phase = None

    def __init__(self, green, numeric_region):
        self._green = green
        self.numeric_region = numeric_region

    def numeric_Gk(self, x, z_is_log=False):
        return self._green(x)


class _GkPolicy:
    type = "numeric"
    quality = "stand-in"
    store_id = 5

    def __init__(self, functions):
        self.functions = functions


class _Source:
    crossover_z_q = None
    crossover_z_r = None
    store_id = 6

    def __init__(self):
        self.functions = SimpleNamespace(source=lambda x, z_is_log=True: 1.0)


class _Group:
    def __init__(self, n):
        self.label = f"g{n}"
        self.signs = (1, 1)
        self.f_sin = None
        self.f_cos = None

    def levin_theta(self, include_deriv=True):
        return None


class _Levin:
    """adaptive_levin_sincos's stand-in: keeps each call's atol, returns the value and abserr the test set for
    that call (by its index in call order), 0.0 and 0.0 otherwise, and converged."""

    def __init__(self, values=None):
        self.values = values or {}
        self.atols = []

    def __call__(self, x_span, fs, theta, atol, rtol, **kwargs):
        index = len(self.atols)
        self.atols.append(atol)
        value, abserr = self.values.get(index, (0.0, 0.0))
        return {
            "value": value,
            "abserr": abserr,
            "converged": True,
            "phase_limited": False,
            "num_regions": 1,
            "num_simple_regions": 0,
            "evaluations": 1,
            "elapsed": 0.0,
            "stationary_points": [],
            "num_window_pieces": 0,
            "num_guarded_regions": 0,
            "num_guard_at_depth_max": 0,
            "num_SVD_errors": 0,
            "num_order_changes": 0,
            "chebyshev_min_order": 24,
            "max_depth": 0,
        }


class _Row:
    """
    One stand-in row. `subintervals` is a list of (method, log_width, n_groups, green) from the top of the range
    down: method "quad" or "Levin"; n_groups the number of phase groups build_phase_groups returns for a Levin
    sub-interval; green the stand-in Green's function in log(1+z') on a quad sub-interval.
    """

    Z_RESPONSE = 1.0e6 - 1.0

    def __init__(self, subintervals, levin_values=None):
        self.levin = _Levin(levin_values)
        self.quad_atols = []
        u_bottom = log(1.0 + self.Z_RESPONSE)
        u_top = u_bottom + sum(lw for _, lw, _, _ in subintervals)
        self.z_top = exp(u_top) - 1.0
        self.items = []
        self.n_groups = []
        greens = []
        u = u_top
        for method, log_width, n_groups, green in subintervals:
            z_max = exp(u) - 1.0
            u -= log_width
            z_min = self.Z_RESPONSE if u <= u_bottom else exp(u) - 1.0
            self.items.append(
                {
                    "z_max": z_max,
                    "z_min": z_min,
                    "log_width": log_width,
                    "method": method,
                    "regime": (
                        (True, False, False) if method == "Levin" else (False,) * 3
                    ),
                    "Tq": None,
                    "Tr": None,
                }
            )
            if method == "Levin":
                self.n_groups.append(n_groups)
            else:
                greens.append((log(1.0 + z_min), green))

        def green(x):
            for x_min, g in greens:
                if x >= x_min:
                    return g(x)
            return greens[-1][1](x)

        greens.sort(key=lambda item: -item[0])
        self.gk = _GkPolicy(_GkFunctions(green, (self.z_top, self.Z_RESPONSE)))

    def run(self, atol, rtol):
        groups = iter(self.n_groups)

        def build_phase_groups(regime, **kwargs):
            return [_Group(n) for n in range(next(groups))]

        real_numeric_quad = qsi.numeric_quad_integral

        def numeric_quad_integral(*args, **kwargs):
            self.quad_atols.append(kwargs["atol"])
            return real_numeric_quad(*args, **kwargs)

        analytic = {
            "value": 0.0,
            "abserr": 0.0,
            "converged": True,
            "elapsed": 0.0,
            "metadata": {},
        }
        with mock.patch.object(
            qsi,
            "build_partition",
            lambda *args: {"subintervals": self.items, "metadata": {}},
        ), mock.patch.object(
            qsi, "_check_bessel_order", lambda *args: None
        ), mock.patch.object(
            qsi, "analytic_integral", lambda *args, **kwargs: analytic
        ), mock.patch.object(
            qsi, "build_phase_groups", build_phase_groups
        ), mock.patch.object(
            qsi, "_phase_group_knots", lambda *args: []
        ), mock.patch.object(
            qsi, "adaptive_levin_sincos", self.levin
        ), mock.patch.object(
            qsi, "numeric_quad_integral", numeric_quad_integral
        ), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            out = qsi.evaluate_QuadSource_integral(
                _Model(),
                _Exit(1.0, 1),
                _Exit(2.0, 2),
                _Exit(3.0, 3),
                _Source(),
                self.gk,
                _Z(self.Z_RESPONSE),
                _Z(self.z_top),
                0.0,
                {},
                {},
                None,
                None,
                None,
                None,
                atol=atol,
                rtol=rtol,
                Tk_functions_builder=lambda *args: SimpleNamespace(z_init=0.0),
            )
        self.warnings = [
            w for w in caught if issubclass(w.category, IntegrationWarning)
        ]
        return out

    @property
    def scale(self):
        return 1.0 + self.Z_RESPONSE

    @property
    def shares(self):
        """Every atol share passed, in call order within each kind."""
        return self.quad_atols + self.levin.atols


class TestNumericQuadConverged(unittest.TestCase):
    ATOL = 1e-30
    RTOL = 1e-12

    def test_false_when_one_subinterval_reports(self):
        row = _Row(
            [
                ("quad", 1.0, None, _smooth),
                ("quad", 1.0, None, _oscillatory),
                ("Levin", 1.0, 2, None),
            ]
        )
        out = row.run(self.ATOL, self.RTOL)
        self.assertIs(out["numeric_quad_converged"], False)
        records = out["metadata"]["numeric_quad"]["subintervals"]
        self.assertEqual(len(records), 2)
        self.assertIsNone(records[0]["quad_message"])
        self.assertTrue(
            records[1]["quad_message"].startswith("The maximum number of subdivisions")
        )
        # the warning is still emitted, once, with the text the record holds
        self.assertEqual(
            [str(w.message) for w in row.warnings], [records[1]["quad_message"]]
        )
        # total_converged is the Levin calls' AND, as before, and does not see it
        self.assertIs(out["total_converged"], True)

    def test_true_when_no_subinterval_reports(self):
        row = _Row(
            [
                ("quad", 1.0, None, _smooth),
                ("quad", 0.5, None, _smooth),
                ("Levin", 1.0, 2, None),
            ]
        )
        out = row.run(self.ATOL, self.RTOL)
        self.assertIs(out["numeric_quad_converged"], True)
        records = out["metadata"]["numeric_quad"]["subintervals"]
        self.assertEqual([r["quad_message"] for r in records], [None, None])
        self.assertEqual(row.warnings, [])

    def test_true_by_construction_with_no_numeric_quad_subinterval(self):
        row = _Row([("Levin", 1.0, 3, None), ("Levin", 0.5, 1, None)])
        out = row.run(self.ATOL, self.RTOL)
        self.assertIs(out["numeric_quad_converged"], True)
        self.assertEqual(out["metadata"]["numeric_quad"]["subintervals"], [])


class TestTotalWithinRequest(unittest.TestCase):
    ATOL = 1e-30
    RTOL = 1e-7

    def _check_A_row(self, row, out):
        """A_row is the shares as passed, summed, and scaled once by 1 + z_response."""
        expected = row.scale * fsum(row.shares)
        self.assertEqual(out["metadata"]["A_row"].hex(), expected.hex())
        return expected

    def test_A_row_is_summed_from_every_share_as_passed(self):
        row = _Row(
            [
                ("quad", 0.7, None, _smooth),
                ("Levin", 1.0, 3, None),
                ("quad", 0.4, None, _smooth),
                ("Levin", 0.9, 2, None),
            ]
        )
        out = row.run(self.ATOL, self.RTOL)
        self.assertEqual(len(row.quad_atols), 2)
        self.assertEqual(len(row.levin.atols), 5)
        A_row = self._check_A_row(row, out)
        # the shares are the row's atol, so in the integral's unscaled units; A_row is in the stored units
        self.assertAlmostEqual(A_row / row.scale, self.ATOL, delta=1e-12 * self.ATOL)

    def test_decided_by_A_row(self):
        """rtol |total| < total_abserr <= A_row, and total_abserr far above the unscaled sum of the shares."""
        subintervals = [("Levin", 1.0, 3, None), ("Levin", 0.5, 2, None)]
        probe = _Row(subintervals)
        probe.run(self.ATOL, self.RTOL)
        S = fsum(probe.shares)

        for factor, expected in ((0.5, True), (2.0, False)):
            with self.subTest(factor=factor):
                row = _Row(subintervals, {0: (1.0e-25, factor * S)})
                out = row.run(self.ATOL, self.RTOL)
                A_row = self._check_A_row(row, out)
                total_abserr = out["total_abserr"]
                self.assertLess(self.RTOL * abs(out["total"]), total_abserr)
                self.assertGreater(total_abserr, S)
                self.assertEqual(total_abserr <= A_row, expected)
                self.assertIs(out["total_within_request"], expected)

    def test_decided_by_rtol_total(self):
        """A_row < total_abserr <= rtol |total|, |total| taken whatever the sign of total."""
        subintervals = [("Levin", 1.0, 3, None), ("Levin", 0.5, 2, None)]
        for value, abserr, expected in (
            (1.0e-20, 1.0e-29, True),
            (-1.0e-20, 1.0e-29, True),
            (1.0e-20, 2.0e-27, False),
        ):
            with self.subTest(value=value, abserr=abserr):
                row = _Row(subintervals, {1: (value, abserr)})
                out = row.run(self.ATOL, self.RTOL)
                A_row = self._check_A_row(row, out)
                self.assertGreater(out["total_abserr"], A_row)
                self.assertIs(out["total_within_request"], expected)

    def test_at_the_boundary(self):
        """
        total_abserr equal to A_row to the last bit, with rtol |total| = 0, is within the request. The partition
        is one on which the shares as passed do not sum to atol in floating point, so that A_row is not
        (1 + z_response) * atol.
        """
        subintervals = [("Levin", 0.54, 4, None), ("Levin", 1.47, 7, None)]
        probe = _Row(subintervals)
        probe.run(self.ATOL, self.RTOL)
        S = fsum(probe.shares)
        self.assertNotEqual(
            (probe.scale * S).hex(),
            (probe.scale * self.ATOL).hex(),
            "the partition no longer separates A_row from (1 + z_response) * atol: choose another",
        )

        row = _Row(subintervals, {0: (0.0, S)})
        out = row.run(self.ATOL, self.RTOL)
        A_row = self._check_A_row(row, out)
        self.assertEqual(out["total"], 0.0)
        self.assertEqual(out["total_abserr"].hex(), A_row.hex())
        self.assertIs(out["total_within_request"], True)

        # one ulp above, it is not
        row = _Row(subintervals, {0: (0.0, S + S * 2.0**-52)})
        out = row.run(self.ATOL, self.RTOL)
        self.assertGreater(out["total_abserr"], out["metadata"]["A_row"])
        self.assertIs(out["total_within_request"], False)


if __name__ == "__main__":
    unittest.main()
