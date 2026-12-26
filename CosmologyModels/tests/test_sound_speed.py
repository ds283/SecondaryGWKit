"""
Tests for the plasma's sound speed, ``c_s^2 = dp/drho = 1/(3 + d ln g_s/d ln T)``
(``prompts/perturbation-sound-speed`` prompt 01).

Until that prompt ``wPerturbations`` returned ``p/rho`` of the plasma, which equals ``dp/drho`` only
while ``g_*`` is constant (``[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]``). What is
pinned here: the analytic slope of ``g_s`` against differences of ``Gs`` itself, on each piece of the
fit and on each side of the join at 0.12 GeV; the limits, with no clamp below 2 MeV; that ``c_s^2`` is
not ``w``; and that the perturbations read it while the background does not.

No Ray and no datastore is needed.
"""

import unittest
from math import exp, log

import numpy as np

from CosmologyModels.GenericEOS.GenericEOS import GenericEOSBase
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
from CosmologyModels.LambdaCDM import Planck2018
from Units import Mpc_units

# step in ln T of the difference quotients. The five-point rule's truncation error is h^4 f'''''/30
# and its rounding error about 1e-16/h.
STEP = 1.0e-3

# Largest |analytic - five-point difference| over the probes: measured 1.4e-10, at 0.140 GeV.
SLOPE_ATOL = 1.0e-9

# The same for the one-sided rule at the join, whose truncation error is h^4 f'''''/5: measured
# 7.1e-11 below and 4.9e-10 above. The two sides' slopes differ by 1.7e-2.
ONE_SIDED_ATOL = 1.0e-8

# (z, wBackground(z)) on QCD_Cosmology with Planck2018, recorded at b0baf4f24, the commit before
# wPerturbations changed; T at each is in the comment
W_BACKGROUND_BEFORE = (
    ("0x1.999999999999ap-4", "-0x1.3fba4270d7104p-1"),  # 2.58e-13 GeV
    ("0x1.0411889c86be7p+22", "0x1.554e3c2e59b12p-2"),  # 1e-06 GeV
    ("0x1.b1d7cc9fadd9ep+28", "0x1.559371f03d323p-2"),  # 0.0001 GeV
    ("0x1.60157dfb9bac8p+32", "0x1.55940d41394b5p-2"),  # 0.000999 GeV
    ("0x1.30f681872a981p+38", "0x1.38d328c8d5d1ep-2"),  # 0.05 GeV
    ("0x1.8eccaeeb0cf66p+39", "0x1.282049a995edbp-2"),  # 0.119 GeV
    ("0x1.964a36e46ecabp+39", "0x1.2647e4c24a1ecp-2"),  # 0.121 GeV
    ("0x1.0123e89cab85dp+40", "0x1.1459f27954219p-2"),  # 0.143 GeV
    ("0x1.a3bd3fed32407p+40", "0x1.00721ef9599e3p-2"),  # 0.2 GeV
    ("0x1.41a4b07481fe0p+43", "0x1.424ffb1f02da9p-2"),  # 1 GeV
    ("0x1.1cdbc91adfcabp+50", "0x1.4ce322959494fp-2"),  # 99.9 GeV
)


class TestSoundSpeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = Mpc_units()
        cls.eos = QCD_EOS(cls.units)
        cls.cosmology = QCD_Cosmology(
            store_id=0, units=cls.units, params=Planck2018(), max_z=1e20
        )

    def _ln_gs(self, T_in_GeV: float) -> float:
        return log(self.eos.Gs(T_in_GeV * self.units.GeV))

    def _slope(self, T_in_GeV: float) -> float:
        return self.eos.dlnGs_dlnT(T_in_GeV * self.units.GeV)

    def _cs2(self, T_in_GeV: float) -> float:
        return self.eos.cs2(T_in_GeV * self.units.GeV)

    def test_an_equation_of_state_must_supply_its_slope(self):
        """A default slope of zero would silently give c_s^2 = 1/3."""

        class _NoSlope(GenericEOSBase):
            name = "no slope"
            type_id = -1

            def G(self, T: float) -> float:
                return 1.0

            def Gs(self, T: float) -> float:
                return 1.0

        with self.assertRaises(TypeError):
            _NoSlope(self.units)

    def test_slope_against_differences_of_gs(self):
        """The analytic slope is the slope of Gs, on both pieces of the fit."""
        reach = 2.0 * STEP
        probes = [
            T
            for T in np.geomspace(QCD_EOS.T_LO * exp(1.01 * reach), 1.0e4, 600)
            if abs(log(T / QCD_EOS.T_120_MEV)) > reach
        ]
        self.assertGreater(len(probes), 590)

        for T in probes:
            f = [self._ln_gs(T * exp(n * STEP)) for n in (-2, -1, 1, 2)]
            difference = (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * STEP)
            self.assertAlmostEqual(
                self._slope(T), difference, delta=SLOPE_ATOL, msg=f"T = {T:.6g} GeV"
            )

    def test_one_sided_slopes_at_the_join(self):
        """At 0.12 GeV each side has the slope of its own piece."""
        slopes = {}
        for side in (-1, 1):
            T0 = QCD_EOS.T_120_MEV * (1.0 + side * 1.0e-12)
            f = [self._ln_gs(T0 * exp(side * n * STEP)) for n in range(5)]
            one_sided = (
                side
                * (-25.0 * f[0] + 48.0 * f[1] - 36.0 * f[2] + 16.0 * f[3] - 3.0 * f[4])
                / (12.0 * STEP)
            )
            slopes[side] = self._slope(T0)
            with self.subTest(side=side):
                self.assertAlmostEqual(slopes[side], one_sided, delta=ONE_SIDED_ATOL)

        # the two pieces are far enough apart for the assertions above to tell them apart
        self.assertGreater(abs(slopes[1] - slopes[-1]), 1.0e6 * ONE_SIDED_ATOL)

    def test_radiation_value_where_gs_is_constant(self):
        """Exactly 1/3 below T_LO and above T_HI."""
        for T in (1e-13, 1e-6, 0.999 * QCD_EOS.T_LO, 1.001 * QCD_EOS.T_HI, 1e18):
            with self.subTest(T=T):
                self.assertEqual(self._cs2(T), 1.0 / 3.0)

    def test_no_plateau_below_2_MeV(self):
        """
        c_s^2 is not clamped at EOS_T_LO as w is: it follows g_s all the way down to T_LO, and is
        back at 1/3 there.
        """
        at_2_MeV = self._cs2(QCD_EOS.EOS_T_LO)
        T = np.geomspace(QCD_EOS.T_LO, 0.99 * QCD_EOS.EOS_T_LO, 200)
        cs2 = np.array([self._cs2(t) for t in T])

        # e+ e- annihilation, a dip to 0.270 at 0.13 MeV that the clamp on w hides
        self.assertAlmostEqual(cs2.min(), 0.2701, delta=1.0e-3)
        self.assertAlmostEqual(cs2[0], 1.0 / 3.0, delta=1.0e-12)
        self.assertEqual(np.count_nonzero(cs2 == at_2_MeV), 0)

        w = {self.eos.w(t * self.units.GeV) for t in T}
        self.assertEqual(len(w), 1, "w is no longer clamped, so this contrast is stale")

    def test_cs2_is_not_w_in_the_crossover(self):
        T = 0.143 * self.units.GeV
        self.assertAlmostEqual(self.eos.w(T) - self.eos.cs2(T), 0.0501, delta=1.0e-4)

    def test_perturbations_read_cs2(self):
        """wPerturbations is the plasma's c_s^2 with the matter weighting rho_r/(rho_r + rho_m)."""
        for z, _ in W_BACKGROUND_BEFORE:
            z = float.fromhex(z)
            rho = self.cosmology._rho_fluid(z)
            expected = (
                self.eos.cs2(rho["T"])
                * rho["radiation"]
                / (rho["matter"] + rho["radiation"])
            )
            with self.subTest(z=z):
                self.assertAlmostEqual(
                    self.cosmology.wPerturbations(z) / expected, 1.0, delta=1.0e-15
                )

    def test_background_is_bit_identical_to_before_the_switch(self):
        for z, w in W_BACKGROUND_BEFORE:
            with self.subTest(z=float.fromhex(z)):
                self.assertEqual(
                    self.cosmology.wBackground(float.fromhex(z)), float.fromhex(w)
                )


if __name__ == "__main__":
    unittest.main()
