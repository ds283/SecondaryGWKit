"""
Tests for ``QCD_Consistent_EOS`` and ``tools/build_qcd_consistent_eos.py``
(``prompts/qcd-consistent-eos`` prompt 01), and for the exact derivatives (prompt 02a).

The equation of state is one fitted pressure function, so what is pinned here is what that is meant
to buy: ``d rho = T ds`` above 10 MeV, conservation of energy and entropy everywhere, no join, and a
``c_s^2`` that never exceeds 1/3. A few values of an independent calculation (Laine & Meyer,
arXiv:1503.04935) check the fit itself. The tool is tested on a synthetic table.

No Ray and no datastore is needed, and nor is the published table.
"""

import json
import tempfile
import unittest
from math import exp, expm1, log
from pathlib import Path
from unittest import mock

import numpy as np

from CosmologyModels.GenericEOS.GenericEOS import (
    BREAK_POINT_KINDS,
    GenericEOSBase,
)
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import (
    CONSTRUCTION_VERSION,
    DATA_FILE,
    QCD_Consistent_EOS,
    load_table,
)
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import Planck2018
from CosmologyModels.model_ids import (
    LAMBDACDM_IDENTIFIER,
    QCD_CONSISTENT_EOS_IDENTIFIER,
    QCD_EOS_IDENTIFIER,
)
from Units import Mpc_units
from tools import build_qcd_consistent_eos as tool

# Hottest temperature a cosmology with max_z = 1e20 asks for is about 8e6 GeV
T_HOT = 1.0e7

# Step in ln T of the five-point differences, and the largest disagreement allowed. Measured at this
# step over 6,001 temperatures: 7.7e-10 in the slope of g_s, 1.4e-11 in w and 6.0e-10 in c_s^2.
STEP = 1.0e-3
DIFFERENCE_ATOL = 5.0e-9

# Rounding of w and c_s^2 against their equilibrium forms above 10 MeV: measured 7e-16
ROUNDING = 1.0e-13

# Largest c_s^2 - 1/3 allowed. Measured 3.1e-6; without the row that fits the implied w it is 5e-4.
CS2_EXCESS = 5.0e-5

# wBackground against five-point differences of ln H, step 2e-3 in ln(1+z): measured 1.2e-8
W_HUBBLE_ATOL = 1.0e-6

# The slopes of c_s^2 and of d ln g_s/d ln T against five-point differences, at STEP
SLOPES_ATOL = 1.0e-7

# The five derivatives in z, times (1+z) to their order, against five-point differences of the function
# below each at step 1e-3 in ln(1+z). Rows: from z, to z, the largest difference allowed, and beside it
# the largest measured. Between 1e11 and 1e14 that is the slope of T(z)'s spline inside Hubble.
DERIVATIVES = (
    "d_lnH_dz",
    "d2_lnH_dz2",
    "d3_lnH_dz3",
    "d_wPerturbations_dz",
    "d2_wPerturbations_dz2",
)
DERIVATIVE_BANDS = (
    (1.0e-1, 1.0e4, 1.5e-10),  # 2.4e-11
    (1.0e4, 1.0e8, 6.0e-11),  # 1.1e-11
    (1.0e8, 1.0e11, 5.0e-10),  # 9.8e-11
    (1.0e11, 1.0e14, 1.0e-7),  # 1.8e-8
    (1.0e14, 1.0e19, 2.0e-9),  # 3.3e-10
)

# How well the standard knots follow the synthetic g_rho and g_s: measured 3.3e-4. Without h the
# errors are 0.09 and 0.14.
RECOVERY_RTOL = 1.0e-3

# (T in GeV, w) from Laine & Meyer's table, and how close the fit must come
LAINE_MEYER_W = (
    (1.0e-4, 0.31064, 5.0e-4),
    (1.6e-4, 0.29980, 5.0e-4),
    (2.0e-3, 0.33236, 5.0e-4),
    (50.0, 0.3211, 3.0e-3),
)


def _five_point(f, x, h):
    """first and second derivatives of f at x"""
    a, b, c, d, e = (f(x + n * h) for n in (-2, -1, 0, 1, 2))
    return (
        (a - 8.0 * b + 8.0 * d - e) / (12.0 * h),
        (-a + 16.0 * b - 30.0 * c + 16.0 * d - e) / (12.0 * h * h),
    )


class TestQCDConsistentEOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = Mpc_units()
        cls.eos = QCD_Consistent_EOS(cls.units)
        cls.document = json.loads(DATA_FILE.read_text())
        cls.T_cold = cls.document["T_cold_GeV"]
        cls.T_decoupled = cls.document["settings"]["T_decoupled_GeV"]

    def _at(self, name: str, T_in_GeV) -> np.ndarray:
        f = getattr(self.eos, name)
        return np.array([f(T * self.units.GeV) for T in np.atleast_1d(T_in_GeV)])

    def _ln_at(self, name: str):
        return lambda x: np.log(self._at(name, np.exp(x)))

    def _implied(self, T):
        """slope of g_s, w and c_s^2 from differences of G and Gs alone"""
        x = np.log(T)
        g1, g2 = _five_point(self._ln_at("G"), x, STEP)
        s1, s2 = _five_point(self._ln_at("Gs"), x, STEP)
        r, q = 4.0 + g1, 3.0 + s1
        w = r / q - 1.0
        return s1, w, w + (g2 * q - r * s2) / q**2 / r

    def test_identity(self):
        self.assertEqual(self.eos.type_id, QCD_CONSISTENT_EOS_IDENTIFIER)
        self.assertEqual(
            len(
                {
                    LAMBDACDM_IDENTIFIER,
                    QCD_EOS_IDENTIFIER,
                    QCD_CONSISTENT_EOS_IDENTIFIER,
                }
            ),
            3,
        )

    def test_equilibrium_above_10_MeV(self):
        """d rho = T ds: the base class's two formulas hold, though the class does not use them."""
        T = np.geomspace(self.T_decoupled, T_HOT, 4001)
        G, Gs, slope = (self._at(f, T) for f in ("G", "Gs", "dlnGs_dlnT"))
        w = 4.0 * Gs / (3.0 * G) - 1.0
        cs2 = 1.0 / (3.0 + slope)
        self.assertLess(np.abs(self._at("w", T) - w).max(), ROUNDING)
        self.assertLess(np.abs(self._at("cs2", T) - cs2).max(), ROUNDING)

    def test_conservation_of_energy_and_entropy(self):
        """w, c_s^2 and the slope of g_s are those that G and Gs imply, at every temperature."""
        T = np.geomspace(self.T_cold, T_HOT, 6001)
        for name, implied in zip(("dlnGs_dlnT", "w", "cs2"), self._implied(T)):
            error = np.abs(self._at(name, T) - implied)
            i = int(np.argmax(error))
            with self.subTest(name=name):
                self.assertLess(error[i], DIFFERENCE_ATOL, f"at T = {T[i]:.6g} GeV")

    def test_slopes_of_the_sound_speed(self):
        """Its two slopes, and the second slope of g_s, against differences, from below T_cold up."""
        x = np.linspace(log(0.5 * self.T_cold), log(T_HOT), 6001)
        GeV = self.units.GeV
        stated = np.array([self.eos.cs2_slopes(T * GeV) for T in np.exp(x)]).T
        by_name = lambda name: lambda v: self._at(name, np.exp(v))
        for name, value, implied in (
            ("first", stated[0], _five_point(by_name("cs2"), x, STEP)[0]),
            (
                "second",
                stated[1],
                _five_point(
                    lambda v: np.array(
                        [self.eos.cs2_slopes(T * GeV)[0] for T in np.exp(v)]
                    ),
                    x,
                    STEP,
                )[0],
            ),
            (
                "g_s, second",
                self._at("d2lnGs_dlnT2", np.exp(x)),
                _five_point(by_name("dlnGs_dlnT"), x, STEP)[0],
            ),
        ):
            error = np.abs(value - implied)
            i = int(np.argmax(error))
            with self.subTest(name=name):
                self.assertLess(error[i], SLOPES_ATOL, f"at T = {exp(x[i]):.6g} GeV")

    def test_base_class_formulas_fail_below_10_MeV(self):
        """Why w and cs2 are overridden: one temperature for everything is wrong here."""
        T = 1.6e-4
        self.assertAlmostEqual(self._at("w", T)[0], 0.300, delta=1.0e-3)

        base_w = GenericEOSBase.w(self.eos, T * self.units.GeV)
        self.assertAlmostEqual(base_w, 0.403, delta=1.0e-3)

        base_cs2 = GenericEOSBase.cs2(self.eos, T * self.units.GeV)
        self.assertAlmostEqual(self._at("cs2", T)[0] - base_cs2, 0.027, delta=1.0e-3)

    def test_exact_limits_when_cold(self):
        for T in (1.0e-13, 1.0e-6, self.T_cold * (1.0 - 1.0e-12)):
            with self.subTest(T=T):
                self.assertEqual(self._at("G", T)[0], self.document["G_cold"])
                self.assertEqual(self._at("Gs", T)[0], self.document["Gs_cold"])
                self.assertEqual(self._at("dlnGs_dlnT", T)[0], 0.0)
                self.assertEqual(self._at("w", T)[0], 1.0 / 3.0)
                self.assertEqual(self._at("cs2", T)[0], 1.0 / 3.0)

    def test_continuous_everywhere(self):
        """No step where g_rho and g_s stop being constant, at 10 MeV, or at any knot."""
        splines = ("pressure", "entropy")
        knots = np.unique(
            np.concatenate([self.document[name]["knots"] for name in splines])
        )
        inside = (knots >= log(self.T_cold)) & (
            knots < log(self.document["T_max_GeV"]) - 1.0e-6
        )
        T = np.append(np.exp(knots[inside]), self.T_decoupled)
        self.assertGreater(len(T), 90)

        # w and c_s^2 have slopes below 1 in ln T, and g_rho and g_s below 100, so a continuous
        # function moves by less than 1e-9 across this gap
        gap = 1.0e-12
        for name in ("G", "Gs", "w", "cs2"):
            step = np.abs(
                self._at(name, T * (1.0 + gap)) - self._at(name, T * (1.0 - gap))
            )
            i = int(np.argmax(step))
            with self.subTest(name=name):
                self.assertLess(step[i], 1.0e-9, f"at T = {T[i]:.6g} GeV")

    def test_sound_speed_is_bounded(self):
        T = np.geomspace(2.0e-13, T_HOT, 20001)
        cs2 = self._at("cs2", T)
        self.assertGreater(cs2.min(), 0.0)
        i = int(np.argmax(cs2))
        self.assertLess(cs2[i], 1.0 / 3.0 + CS2_EXCESS, f"at T = {T[i]:.6g} GeV")

    def test_against_an_independent_calculation(self):
        for T, expected, tolerance in LAINE_MEYER_W:
            with self.subTest(T=T):
                self.assertAlmostEqual(self._at("w", T)[0], expected, delta=tolerance)

    def test_raises_above_the_table(self):
        T_max = self.document["T_max_GeV"]
        self._at("G", T_max * (1.0 - 1.0e-12))
        for name in ("G", "Gs", "w", "cs2", "dlnGs_dlnT"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "above"):
                    self._at(name, 1.001 * T_max)

    def test_refuses_another_construction_and_a_missing_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            other = Path(scratch) / "other.json"
            other.write_text(
                json.dumps({**self.document, "construction": CONSTRUCTION_VERSION + 1})
            )
            with self.assertRaisesRegex(RuntimeError, "construction"):
                QCD_Consistent_EOS(self.units, data_file=other)
            with self.assertRaisesRegex(RuntimeError, "missing"):
                QCD_Consistent_EOS(self.units, data_file=Path(scratch) / "none.json")

    def test_the_file_is_read_once(self):
        with mock.patch.object(Path, "read_text", side_effect=AssertionError):
            QCD_Consistent_EOS(self.units)
        self.assertIs(load_table(DATA_FILE), load_table(DATA_FILE))


class TestInsideTheCosmology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cosmology = QCD_Consistent_Cosmology(
            store_id=0, units=Mpc_units(), params=Planck2018(), max_z=1.0e20
        )

    def test_no_break_points(self):
        for kind in BREAK_POINT_KINDS:
            with self.subTest(kind=kind):
                points = self.cosmology.integration_break_points(0.1, 1e19, kind=kind)
                self.assertEqual(len(points), 0)

    def test_background_w_is_the_one_its_own_hubble_rate_implies(self):
        """
        While radiation dominates, 3 (1 + w) = d ln H^2/d ln(1+z). Matter is a part in 3,000 at
        z = 1e7, and wBackground includes it.
        """
        u = np.linspace(log(1.0e7), log(1.0e19), 2001)
        ln_H2 = lambda v: np.array(
            [2.0 * log(self.cosmology.Hubble(exp(a) - 1.0)) for a in v]
        )
        implied = _five_point(ln_H2, u, 2.0e-3)[0] / 3.0 - 1.0
        stated = np.array([self.cosmology.wBackground(exp(a) - 1.0) for a in u])
        error = np.abs(stated - implied)
        i = int(np.argmax(error))
        self.assertLess(error[i], W_HUBBLE_ATOL, f"at z = {exp(u[i]):.4g}")

    def test_exact_derivatives(self):
        """Each of the five against differences of the function below it, from today to z = 1e19."""
        c = self.cosmology
        chains = (
            (lambda z: log(c.Hubble(z)), *(getattr(c, n) for n in DERIVATIVES[:3])),
            (c.wPerturbations, *(getattr(c, n) for n in DERIVATIVES[3:])),
        )
        names = iter(DERIVATIVES)
        for functions in chains:
            for order in range(1, len(functions)):
                name = next(names)
                below, stated = functions[order - 1], functions[order]
                for lower, upper, limit in DERIVATIVE_BANDS:
                    u = np.linspace(np.log1p(lower), np.log1p(upper), 501)
                    f = lambda v: np.array([below(expm1(a)) for a in v])
                    implied = np.exp((order - 1) * u) * _five_point(f, u, 1.0e-3)[0]
                    value = np.exp(order * u) * np.array([stated(expm1(a)) for a in u])
                    error = np.abs(value - implied)
                    i = int(np.argmax(error))
                    with self.subTest(name=name, band=(lower, upper)):
                        self.assertLess(error[i], limit, f"at z = {expm1(u[i]):.4g}")

    def test_only_this_cosmology_has_exact_derivatives(self):
        """
        They assume an equation of state that conserves energy. QCD_Cosmology's does not, and with them
        its stored values would move.
        """
        for cls in (LambdaCDM_GenericEOS, QCD_Cosmology):
            for name in DERIVATIVES:
                with self.subTest(cls=cls.__name__, name=name):
                    self.assertFalse(hasattr(cls, name))


def _smooth_step(u):
    """0 below u = 0, 1 above u = 1, and infinitely differentiable"""
    u = np.clip(u, 1.0e-2, 1.0 - 1.0e-2)
    return 1.0 / (1.0 + np.exp(1.0 / u - 1.0 / (1.0 - u)))


class TestBuildTool(unittest.TestCase):
    """The tool, on a file that is not the table and on a table made from known functions."""

    G_COLD, H_COLD = 3.4, 0.55
    # GeV; it puts the electrons' e^{-m/T} where the real table has it
    M_ELECTRON = 3.9e-4

    @classmethod
    def _truth(cls, x):
        """
        g_rho and g_s from a g_p that climbs with the electrons' e^{-m/T} and then in two smooth steps,
        and an h that grows with the electrons and is gone by 10 MeV. A curve that leaves its cold
        limit faster than e^{-m/T} is not a fair test: the knots are placed for the real table's.
        """
        steps = (
            (2.0e-2, 20.0, 60.0),
            (1.0, 1.0e4, 30.0),
        )

        def electrons(y):
            return np.exp(-cls.M_ELECTRON * np.exp(-y))

        def g_p(y):
            total = cls.G_COLD + 7.0 * electrons(y)
            for lower, upper, height in steps:
                total += height * _smooth_step((y - log(lower)) / log(upper / lower))
            return total

        lower, upper = log(1.0e-4), log(tool.T_DECOUPLED_GEV)
        h = cls.H_COLD * (1.0 - electrons(x))
        h = h * (1.0 - _smooth_step((x - lower) / (upper - lower)))
        slope = _five_point(g_p, x, 1.0e-3)[0]
        return g_p(x) + slope / 3.0, g_p(x) + slope / 4.0 + h

    @classmethod
    def _synthetic_table(cls):
        T = np.geomspace(2.0e-6, 1.0e17, 10000)
        g_rho, g_s = cls._truth(np.log(T))
        # the published table's rounding, which is also what makes its coldest rows equal
        g_rho, g_s = (np.array([float(f"{v:.7e}") for v in g]) for g in (g_rho, g_s))
        return tool.Table(T, g_rho, 1.0e-3 * g_rho, g_s, 1.0e-3 * g_s)

    def test_another_file_is_refused_before_it_is_parsed(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "standardmodel2018.dat"
            path.write_text("1.0 2.0 3.0 4.0 5.0\n")
            with mock.patch.object(
                tool.np, "loadtxt", side_effect=AssertionError("the file was parsed")
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    tool.read_table(path)

                output = Path(scratch) / "output.json"
                with mock.patch("sys.stderr"):
                    status = tool.main([str(path), "--output", str(output)])
                self.assertNotEqual(status, 0)
                self.assertFalse(output.exists())

    def test_a_known_equation_of_state_is_recovered(self):
        table = self._synthetic_table()
        result = tool.fit(table, *tool.standard_knots(table, 0.1))

        x = np.log(table.T[tool.last_cold_row(table) :])
        G, Gs = (g[0] for g in result.degrees_of_freedom(x))
        for name, fitted, true in zip(("g_rho", "g_s"), (G, Gs), self._truth(x)):
            with self.subTest(name=name):
                self.assertLess(np.abs(fitted / true - 1.0).max(), RECOVERY_RTOL)

    def test_the_widest_settled_spacing_is_chosen(self):
        limit = tool.DELTA_LIMIT
        ladder = [(0.05, 0.5 * limit, 1.0), (0.1, 0.9 * limit, 1.0), (0.2, limit, 1.0)]
        self.assertEqual(tool.choose_delta(ladder), 0.1)
        with self.assertRaises(RuntimeError):
            tool.choose_delta(ladder[2:])

    def test_the_committed_settings_are_the_tools(self):
        """A setting changed in the tool without a new fit would otherwise go unnoticed."""
        document = json.loads(DATA_FILE.read_text())
        settings = document["settings"]
        self.assertEqual(document["source"]["sha256"], tool.TABLE_SHA256)
        self.assertEqual(settings["degree"], tool.DEGREE)
        self.assertEqual(settings["mu"], tool.MU)
        self.assertEqual(settings["nu"], tool.NU)
        self.assertEqual(settings["T_decoupled_GeV"], tool.T_DECOUPLED_GEV)
        for name, bands in (
            ("pressure_bands", tool.PRESSURE_BANDS),
            ("entropy_bands", tool.ENTROPY_BANDS),
        ):
            self.assertEqual(settings[name], [list(band) for band in bands])


if __name__ == "__main__":
    unittest.main()
