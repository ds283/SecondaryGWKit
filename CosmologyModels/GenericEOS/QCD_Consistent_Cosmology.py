from typing import List

from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import (
    LambdaCDM_GenericEOS,
    DEFAULT_MAX_TEMPERATURE_Z_REDSHIFT,
)
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS
from Units.base import UnitsLike


class QCD_Consistent_Cosmology(LambdaCDM_GenericEOS):

    # How many e-folds inside the horizon the exact phase of T and G joins its two solvers
    # (ComputeTargets/exact_phase.py), 6 here for its default of 5:
    # - at 5, K_c refuses T at 6 of production's 50 k. At the largest k the intervals it refuses lie
    #   just below z_e5, on the cold side of the QCD crossover, where c_s^2 varies fastest. At 6 it
    #   refuses none ([02-the-exact-phase-refuses-construction-1]);
    # - the default was fixed at 5 because the phase depends on the depth where a declared break
    #   point changes side. This cosmology declares none, so that reason does not reach it.
    # The user's decision (prompts/qcd-consistent-eos/README.md section 6 D9). Every T and G row
    # records the depth it was solved at, so changing this misses the rows solved at another.
    exact_phase_junction_efolds: int = 6

    def __init__(
        self,
        store_id: int,
        units: UnitsLike,
        params,
        max_z: float = DEFAULT_MAX_TEMPERATURE_Z_REDSHIFT,
    ):
        """
        QCD_Consistent_Cosmology is a convenience wrapper that builds a ParametrizedEOS cosmology
        using the QCD_Consistent_EOS equation of state, from its committed coefficients. It takes no
        other coefficient file, because the datastore key would not record one.
        :param store_id:
        :param units:
        :param params:
        """
        LambdaCDM_GenericEOS.__init__(
            self, store_id, QCD_Consistent_EOS(units), units, params, max_z=max_z
        )

    # The five derivatives below are exact, and BackgroundModel and main.py's source grid use them in
    # place of splines and differences of samples. A spline of d c_s^2/dz through the grid's nodes put T
    # off by 7.0e-8 of its envelope at k = 3e8/Mpc
    # ([02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]).
    #
    # They are here and not on LambdaCDM_GenericEOS because they are true only of a consistent equation
    # of state: they use rho' = 3 (1 + w) rho, which QCD_Cosmology's rho and w do not satisfy
    # ([00-the-g-rho-and-g-s-fits-disagree]). It would also inherit them, and its stored values would move.
    # A subclass whose w or c_s^2 is not its equation of state's own must not inherit them either.
    #
    # Primes in the two helpers are d/du with u = ln(1+z). Radiation, matter and Lambda are conserved
    # separately, and entropy conservation gives d ln T/du = 3/(3 + d ln g_s/d ln T).

    def _lnH_slopes(self, z: float, order: int) -> List[float]:
        """The first `order` derivatives of ln H in u = ln(1+z), for order 1 to 3."""
        fluid = self._rho_fluid(z)
        T, rho_r, rho_m = fluid["T"], fluid["radiation"], fluid["matter"]
        rho = rho_r + rho_m + fluid["lambda"]
        enthalpy = (1.0 + self._eos.w(T)) * rho_r  # rho + p of the radiation

        # rho'/rho, rho''/rho and rho'''/rho, from rho_r' = 3 (rho_r + p_r) and p_r' = c_s^2 rho_r'
        a = 3.0 * (enthalpy + rho_m) / rho
        slopes = [a / 2.0]
        if order > 1:
            c = 1.0 + self._eos.cs2(T)
            b = 9.0 * (c * enthalpy + rho_m) / rho
            slopes.append((b - a * a) / 2.0)
        if order > 2:
            dcs2_du = self._eos.cs2_slopes(T)[0] * self._dlnT_du(T)
            e = (27.0 * (c * c * enthalpy + rho_m) + 9.0 * dcs2_du * enthalpy) / rho
            slopes.append((e - 3.0 * a * b + 2.0 * a * a * a) / 2.0)
        return slopes

    def _wPerturbations_slopes(self, z: float, order: int) -> List[float]:
        """The first `order` derivatives of wPerturbations in u = ln(1+z), for order 1 or 2."""
        fluid = self._rho_fluid(z)
        T, rho_r, rho_m = fluid["T"], fluid["radiation"], fluid["matter"]
        w, cs2 = self._eos.w(T), self._eos.cs2(T)
        by_lnT, by_lnT_2 = self._eos.cs2_slopes(T)
        x1 = self._dlnT_du(T)
        c1 = by_lnT * x1

        # wPerturbations = c_s^2 R, and the weight R = rho_r/(rho_r + rho_m) has a slope of its own
        R = rho_r / (rho_r + rho_m)
        R1 = 3.0 * w * R * (1.0 - R)
        slopes = [c1 * R + cs2 * R1]
        if order > 1:
            # d^2 ln T/du^2, from d ln T/du = 3/(3 + d ln g_s/d ln T)
            x2 = -self._eos.d2lnGs_dlnT2(T) * x1 * x1 * x1 / 3.0
            c2 = by_lnT_2 * x1 * x1 + by_lnT * x2
            w1 = 3.0 * (1.0 + w) * (cs2 - w)
            R2 = 3.0 * w1 * R * (1.0 - R) + 3.0 * w * R1 * (1.0 - 2.0 * R)
            slopes.append(c2 * R + 2.0 * c1 * R1 + cs2 * R2)
        return slopes

    def _dlnT_du(self, T: float) -> float:
        return 3.0 / (3.0 + self._eos.dlnGs_dlnT(T))

    def d_lnH_dz(self, z: float) -> float:
        """
        Evaluate the logarithmic derivative d(ln H)/dz at the specified redshift z
        :param z: required redshift
        :return: value of d(ln H)/dz
        """
        (h1,) = self._lnH_slopes(z, 1)
        return h1 / (1.0 + z)

    def d2_lnH_dz2(self, z: float) -> float:
        """
        Evaluate the logarithmic derivative d^2(ln H)/dz^2 at the specified redshift z
        :param z: required redshift
        :return: value of d^2(ln H)/dz^2
        """
        h1, h2 = self._lnH_slopes(z, 2)
        return (h2 - h1) / (1.0 + z) ** 2

    def d3_lnH_dz3(self, z: float) -> float:
        """
        Evaluate the logarithmic derivative d^3(ln H)/dz^3 at the specified redshift z
        :param z: required redshift
        :return: value of d^3(ln H)/dz^3
        """
        h1, h2, h3 = self._lnH_slopes(z, 3)
        return (h3 - 3.0 * h2 + 2.0 * h1) / (1.0 + z) ** 3

    def d_wPerturbations_dz(self, z: float) -> float:
        """
        Evaluate the derivative d(wPerturbations)/dz at the specified redshift z
        :param z: required redshift
        :return: value of d(wPerturbations)/dz
        """
        (c1,) = self._wPerturbations_slopes(z, 1)
        return c1 / (1.0 + z)

    def d2_wPerturbations_dz2(self, z: float) -> float:
        """
        Evaluate the derivative d^2(wPerturbations)/dz^2 at the specified redshift z
        :param z: required redshift
        :return: value of d^2(wPerturbations)/dz^2
        """
        c1, c2 = self._wPerturbations_slopes(z, 2)
        return (c2 - c1) / (1.0 + z) ** 2
