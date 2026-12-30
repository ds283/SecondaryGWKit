"""
H, w and c_s^2 at an array of redshifts, on the three cosmologies (prompts/phase-arrays prompt 01,
tests T1 and T5): each entry has the bits of the scalar call at that redshift, and an array that
holds a redshift out of range raises what that redshift alone raises.

The comparison is exact on purpose. The Levin solver samples a callable with arrays only if two
points agree to the last bit, and falls back to a loop without a message if they do not.

No Ray and no datastore.
"""

import unittest
from math import exp, log

import numpy as np

from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import QCD_Consistent_Cosmology
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units import Mpc_units

FUNCTIONS = ("Hubble", "wBackground", "wPerturbations")


def one_by_one(f, x, **kwargs):
    return np.array([f(v, **kwargs) for v in x.tolist()])


def with_neighbours(x):
    """Each value, and the doubles next to it on both sides."""
    x = np.asarray(x, dtype=float)
    return np.concatenate([x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf)])


class ArrayArgumentsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        units = Mpc_units()
        cls.units = units
        cls.models = {
            "LambdaCDM": LambdaCDM(0, units, Planck2018()),
            "QCD_Cosmology": QCD_Cosmology(0, units, Planck2018()),
            "QCD_Consistent": QCD_Consistent_Cosmology(0, units, Planck2018()),
        }

    def assertSameBits(self, array, scalar, label):
        self.assertIsInstance(array, np.ndarray, label)
        self.assertEqual(array.shape, scalar.shape, label)
        differ = np.flatnonzero(array != scalar)
        self.assertEqual(differ.size, 0, f"{label}: {differ.size} of {array.size}")

    def assertSameError(self, f, x, offender):
        with self.assertRaises(Exception) as alone:
            f(offender)
        with self.assertRaises(type(alone.exception)) as together:
            f(x)
        self.assertEqual(str(together.exception), str(alone.exception))

    def test_the_background_functions(self):
        u = np.random.default_rng(1).uniform(0.0, 36.0, 1500)
        for name, model in self.models.items():
            z = np.expm1(u)
            if name != "LambdaCDM":
                breaks = model.integration_break_points(0.0, 1e16)
                z = np.concatenate([z, np.expm1(with_neighbours(breaks))])
            for function in FUNCTIONS:
                f = getattr(model, function)
                self.assertSameBits(f(z), one_by_one(f, z), f"{name}.{function}")

    def test_the_temperature_at_its_edges_and_in_its_clamped_strips(self):
        for name in ("QCD_Cosmology", "QCD_Consistent"):
            T = self.models[name]._T_z_spline
            bounds = np.array([T._min_log_z, T._max_log_z])
            rejects = [T._reject_below_log_z, T._reject_above_log_z]
            log_z = np.concatenate(
                [
                    with_neighbours(T.segment_edges),
                    with_neighbours(bounds),
                    np.linspace(rejects[0], bounds[0], 9),
                    np.linspace(bounds[1], rejects[1], 9),
                    np.linspace(bounds[0], bounds[1], 301),
                ]
            )
            self.assertSameBits(
                T(log_z, z_is_log=True), one_by_one(T, log_z, z_is_log=True), name
            )
            z = np.exp(log_z[(log_z > rejects[0]) & (log_z < rejects[1])]) - 1.0
            self.assertSameBits(T(z), one_by_one(T, z), name)
        # the case exists: one of the two cosmologies has segments
        self.assertGreater(
            len(self.models["QCD_Cosmology"]._T_z_spline.segment_edges), 0
        )

    def test_the_consistent_equation_of_state_on_its_knots(self):
        """At a knot the scalar path takes the interval above; the two intervals differ in the last bits."""
        eos = self.models["QCD_Consistent"]._eos
        GeV = self.units.GeV
        T = []
        for knot in eos._knots[:-1]:
            near = exp(knot) * (1.0 + np.arange(-40, 41) * 2.0**-53) * GeV
            T += [t for t in near.tolist() if log(t / GeV) == knot][:1]
        self.assertGreater(len(T), 5, "no temperature falls on a knot")
        cold = exp(eos._ln_T_cold) * GeV
        T = np.array(T + [0.5 * cold, cold, 2.0 * cold, eos._T_max_GeV * GeV])
        for function in ("G", "w", "cs2"):
            f = getattr(eos, function)
            self.assertSameBits(f(T), one_by_one(f, T), function)

    def test_out_of_range(self):
        for name in ("QCD_Cosmology", "QCD_Consistent"):
            T = self.models[name]._T_z_spline
            for offender in (
                exp(T._reject_below_log_z) * 0.99 - 1.0,
                exp(T._reject_above_log_z) * 1.01 - 1.0,
            ):
                self.assertSameError(T, np.array([1.0, offender, 1e3]), offender)

        eos = self.models["QCD_Consistent"]._eos
        hot = 1.5 * eos._T_max_GeV * self.units.GeV
        self.assertSameError(eos.G, np.array([self.units.GeV, hot]), hot)


if __name__ == "__main__":
    unittest.main()
