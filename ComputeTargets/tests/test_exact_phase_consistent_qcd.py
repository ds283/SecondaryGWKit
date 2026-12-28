"""
The exact phase on ``QCD_Consistent_Cosmology`` (``prompts/qcd-consistent-eos`` prompt 02, §1.2, and
prompt 02a).

This cosmology declares the depth of its own junction. With the degree-6 fit of construction 1, or
with the junction 5 e-folds inside, ``K_c`` refuses modes that production needs
([02-the-exact-phase-refuses-construction-1]), so what is pinned is that the pair is accepted. The
acceptance test is the solver's own: nothing here loosens it.

It also has exact derivatives of ``H`` and ``c_s^2``. With the slope of ``c_s^2`` splined through the
grid's nodes, T on the exact phase missed its own equation by 7.0e-8 of the envelope
([02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]).

No Ray and no datastore. The background is production's, on production's grid for this cosmology.
"""

import unittest
from math import expm1
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from ComputeTargets import exact_phase as ep
from ComputeTargets.BackgroundModel import compute_background
from ComputeTargets.TkWKBIntegration import Tk_WKB_payload
from ComputeTargets.tests import wkb_reference as W
from ComputeTargets.tests.test_background_tau import _offline_model
from CosmologyConcepts import wavenumber
from CosmologyConcepts.wavenumber import WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units import Mpc_units

UNITS = Mpc_units()

#: Positions in production's 50 k; 0 and 49 are the ends. With the junction at 5, T is refused at 11, 13
#: and 49. With the degree-6 fit it is refused at 0, 11 and 13
K_NUMBERS = (0, 11, 13, 49)

#: What BackgroundModel takes from a cosmology that has it, and splines otherwise
DERIVATIVES = (
    "d_lnH_dz",
    "d2_lnH_dz2",
    "d3_lnH_dz3",
    "d_wPerturbations_dz",
    "d2_wPerturbations_dz2",
)

#: T on the exact phase against its own equation, as a fraction of the envelope
EQUATION_ATOL = 1.0e-9


def _exit(cosmology, k_inv_Mpc):
    """What the exact phase reads of a ``wavenumber_exit_time``."""
    depths = {
        f"z_exit_subh_e{n}": W.horizon_exit_z(cosmology, k_inv_Mpc, n)
        for n in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS
    }
    k = wavenumber(store_id=1, k_inv_Mpc=k_inv_Mpc, units=UNITS)
    return SimpleNamespace(k=k, **depths)


class TestTheJunctionIsTheCosmologys(unittest.TestCase):
    def test_only_the_consistent_cosmology_declares_a_depth(self):
        for cosmology, depth in (
            (LambdaCDM, 5),
            (QCD_Cosmology, 5),
            (None, 5),
            (QCD_Consistent_Cosmology, 6),
        ):
            with self.subTest(cosmology=cosmology):
                settings = ep.exact_phase_settings(cosmology)
                self.assertEqual(settings["junction_efolds"], depth)
                # the depth is the only setting that depends on the cosmology
                self.assertEqual(
                    {**settings, "junction_efolds": 5}, ep.exact_phase_settings()
                )

    def test_the_cache_key_holds_it(self):
        """A model without a cosmology is keyed at the default, and each depth has its own key."""
        model = SimpleNamespace()
        bare = ep.exact_phase_cache_key(model, 1.0, "Tk", None)
        model.cosmology = SimpleNamespace(exact_phase_junction_efolds=5)
        self.assertEqual(ep.exact_phase_cache_key(model, 1.0, "Tk", None), bare)
        model.cosmology = SimpleNamespace(exact_phase_junction_efolds=6)
        self.assertNotEqual(ep.exact_phase_cache_key(model, 1.0, "Tk", None), bare)


class TestOnProductionsGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cosmology = QCD_Consistent_Cosmology(
            store_id=0, units=UNITS, params=Planck2018(), max_z=1.0e20
        )
        # main.py's anchor: 5 e-folds outside the horizon at the largest k
        z_init = W.horizon_exit_z(
            cls.cosmology,
            W.PRODUCTION_LARGEST_K_INV_MPC,
            -W.PRODUCTION_SUPERHORIZON_EFOLDS,
        )
        cls.grid = W.source_grid_redshifts(
            W.SOURCE_GRID_V2, z_init=z_init, cosmology=cls.cosmology
        )
        payload = compute_background._function(cls.cosmology, cls.grid)
        cls.model = _offline_model(cls.cosmology, cls.grid, payload)

    def test_the_exact_phase_accepts(self):
        for number in K_NUMBERS:
            k_inv_Mpc = float(W.PRODUCTION_K_GRID_INV_MPC[number])
            k_exit = _exit(self.cosmology, k_inv_Mpc)
            for sector in ("Tk", "Gk"):
                with self.subTest(number=number, k_inv_Mpc=k_inv_Mpc, sector=sector):
                    # raises KummerSolveError if either solver refuses
                    phase = ep.build_exact_phase(self.model, k_exit, sector, self.grid)
                    self.assertTrue(phase.passed)
                    self.assertAlmostEqual(
                        phase.junction.t_j,
                        float(np.log1p(k_exit.z_exit_subh_e6)),
                        delta=1.0e-9,
                    )

    def test_the_model_uses_the_cosmologys_derivatives(self):
        """BackgroundModel looks for them by name, so a renamed method would be splined in silence."""
        for name in DERIVATIVES:
            with self.subTest(name=name):
                exact = getattr(self.cosmology, name, None)
                self.assertEqual(getattr(self.model.functions, name), exact)
                for value in self.model.values:
                    self.assertEqual(getattr(value, name), exact(value.z.z))

    def test_T_meets_its_own_equation(self):
        """
        At the largest k, T from the exact phase against its equation integrated on from the same start,
        3.3 e-folds inside, to the junction, below which K is solved another way.
        """
        k_exit = _exit(self.cosmology, W.PRODUCTION_LARGEST_K_INV_MPC)
        k, F = k_exit.k.k, self.model.functions

        def rhs(N, y):
            # y is T and dT/dN, with N = -ln(1+z)
            z = expm1(-N)
            cs2, epsilon = F.wPerturbations(z), F.epsilon(z)
            mass = 3.0 * (1.0 + cs2) - 2.0 * epsilon
            mass += cs2 * (k * (1.0 + z) / F.Hubble(z)) ** 2
            return [y[1], -(4.0 - epsilon + 3.0 * cs2) * y[1] - mass * y[0]]

        z = np.array(self.grid.as_float_list())
        start = W.horizon_exit_z(self.cosmology, W.PRODUCTION_LARGEST_K_INV_MPC, 3.3)
        z = z[(z < start) & (z > k_exit.z_exit_subh_e6)]
        self.assertGreater(len(z), 100)
        direct = solve_ivp(
            rhs,
            (-np.log1p(z[0]), -np.log1p(z[-1])),
            (1.0, 0.0),
            method="DOP853",
            rtol=1.0e-11,
            atol=1.0e-14,
            t_eval=-np.log1p(z),
        )
        proxy = SimpleNamespace(
            get=lambda: self.model, units=UNITS, store_id=None, cosmology=self.cosmology
        )
        values = Tk_WKB_payload(proxy, k_exit, z[0], 1.0, 0.0, W.to_redshift_array(z))[
            "values"
        ]
        error = [abs(v["T_WKB"] - T) / v["M"] for v, T in zip(values, direct.y[0])]
        i = int(np.argmax(error))
        self.assertLess(error[i], EQUATION_ATOL, f"at z = {z[i]:.4g}")


if __name__ == "__main__":
    unittest.main()
