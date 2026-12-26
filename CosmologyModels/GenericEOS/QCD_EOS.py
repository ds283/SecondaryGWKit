from math import exp, log, pow
from typing import Mapping, Tuple

from CosmologyModels.GenericEOS.GenericEOS import (
    GenericEOSBase,
    HIGH_T_GSTAR,
    LOW_T_G_S_STAR,
    LOW_T_GSTAR,
)
from CosmologyModels.model_ids import QCD_EOS_IDENTIFIER
from Units.base import UnitsLike

# Fitting functions for g and g_s from Appendix C of Saikawa & Shirai https://arxiv.org/pdf/1803.01038

# Fitting functions needed for g(T), taken from Table 1 (p.48) of 1803.01038 v2
a_coeffs = {
    0: 1.0,
    1: 1.11724,
    2: 3.12672e-1,
    3: -4.68049e-2,
    4: -2.65004e-2,
    5: -1.19760e-3,
    6: 1.82812e-4,
    7: 1.36436e-4,
    8: 8.55051e-5,
    9: 1.2284e-5,
    10: 3.82259e-7,
    11: -6.87035e-9,
}

b_coeffs = {
    0: 1.43382e-2,
    1: 1.37559e-2,
    2: 2.92108e-3,
    3: -5.38533e-4,
    4: -1.62496e-4,
    5: -2.87906e-5,
    6: -3.84278e-6,
    7: 2.78776e-6,
    8: 7.40342e-7,
    9: 1.1721e-7,
    10: 3.72499e-9,
    11: -6.74107e-11,
}

# Fitting functions needed for g_S(T), also taken from Table 1 (p.48) of 1803.01038 v2
c_coeffs = {
    0: 1.0,
    1: 6.07869e-1,
    2: -1.54485e-1,
    3: -2.24034e-1,
    4: -2.82147e-2,
    5: 2.9062e-2,
    6: 6.86778e-3,
    7: -1.00005e-3,
    8: -1.69104e-4,
    9: 1.06301e-5,
    10: 1.69528e-6,
    11: -9.33311e-8,
}

d_coeffs = {
    0: 7.07388e1,
    1: 9.18011e1,
    2: 3.31892e1,
    3: -1.39779,
    4: -1.52558,
    5: -1.97857e-2,
    6: -1.60146e-1,
    7: 8.22615e-5,
    8: 2.02651e-2,
    9: -1.82134e-5,
    10: 7.83943e-5,
    11: 7.13518e-5,
}

# Particle masses in GeV, needed fpr fitting function below 120 MeV
M_e = 511e-6  # 511 keV
M_mu = 0.1056
M_pi0 = 0.135
M_piplus = M_piminus = 0.140
M_1 = 0.5
M_2 = 0.77
M_3 = 1.2
M_4 = 2.0


def polynomial_sum(coeffs: Mapping[int, float], x: float) -> float:
    """Compute sum of polynomial terms"""
    return sum(c * pow(x, i) for i, c in coeffs.items())


def polynomial_slope(coeffs: Mapping[int, float], x: float) -> float:
    """Derivative of polynomial_sum with respect to x"""
    return sum(i * c * pow(x, i - 1) for i, c in coeffs.items() if i > 0)


# Fitting functions for energy density
def f_rho(x: float) -> float:
    """Low-temperature fitting function for fermion energy density"""
    return exp(-1.04855 * x) * (
        1.0 + 1.03757 * x + 0.508630 * (x * x) + 0.0893988 * (x * x * x)
    )


def b_rho(x: float) -> float:
    """Low-temperature fitting function for boson energy density"""
    return exp(-1.03149 * x) * (
        1.0 + 1.03317 * x + 0.398264 * (x * x) + 0.0648056 * (x * x * x)
    )


# Fitting functions for entropy density, exp(-r x) (1 + p1 x + p2 x^2 + p3 x^3), as (r, p1, p2, p3).
# Gs and dlnGs_dlnT both read these, and GS_LOW_* below, so that the value and its derivative cannot
# come from different numbers.
f_s_coeffs = (1.04190, 1.03400, 0.456426, 0.0595249)
b_s_coeffs = (1.03365, 1.03397, 0.342548, 0.0506182)


def exp_cubic(coeffs: Tuple[float, float, float, float], x: float) -> float:
    """exp(-r x) (1 + p1 x + p2 x^2 + p3 x^3)"""
    r, p1, p2, p3 = coeffs
    return exp(-r * x) * (1.0 + p1 * x + p2 * (x * x) + p3 * (x * x * x))


def exp_cubic_slope(coeffs: Tuple[float, float, float, float], x: float) -> float:
    """Derivative of exp_cubic with respect to x"""
    r, p1, p2, p3 = coeffs
    return exp(-r * x) * (
        (p1 + 2.0 * p2 * x + 3.0 * p3 * (x * x))
        - r * (1.0 + p1 * x + p2 * (x * x) + p3 * (x * x * x))
    )


def f_s(x: float) -> float:
    """Low-temperature fitting function for fermion entropy"""
    return exp_cubic(f_s_coeffs, x)


# S_fit = 1 + S_FIT_FERMION f_s
S_FIT_FERMION = 7.0 / 4.0


def S_fit(x: float) -> float:
    """Combined entropy fitting function"""
    return 1.0 + S_FIT_FERMION * f_s(x)


# Eq. (C.4) of 1803.01038 v2, g_S below 120 MeV:
#   GS_LOW_CONSTANT + GS_LOW_S_FIT S_fit(M_e/T) + sum of (coefficient) (function)(mass/T)
GS_LOW_CONSTANT = 2.008
GS_LOW_S_FIT = 1.923
GS_LOW_TERMS = (
    (3.442, M_e, f_s_coeffs),
    (3.468, M_mu, f_s_coeffs),
    (1.034, M_pi0, b_s_coeffs),
    (2.068, M_piplus, b_s_coeffs),
    (4.16, M_1, b_s_coeffs),
    (30.55, M_2, b_s_coeffs),
    (90.0, M_3, b_s_coeffs),
    (6209.0, M_4, b_s_coeffs),
)


class QCD_EOS(GenericEOSBase):

    # above T_HI (measured in GeV) we assume the asymptotic high temperature degrees of freedom
    T_HI = 1e16

    # boundary value (measured in GeV) from Saikawa & Shirai
    T_120_MEV = 0.12

    # below T_LO (measured in GeV) we assume the asymptotic low temperature degrees of freedom.
    # Saikawa & Shirai say that their parametrization is valid down to 10 keV = 1E-5 GeV, which
    # may well be true for G(T) and G_S(T) alone, but we will get the wrong equation of state
    # if we do this, because the neutrinos are already out of thermal equilibrium here.
    # We cut to the late-time asymptotic values at 600 keV, just before e+e- annihilation reheats
    # the photon temperature.
    T_LO = 1e-5
    EOS_T_LO = 2e-3

    def __init__(self, units: UnitsLike):
        GenericEOSBase.__init__(self, units)

    @property
    def name(self):
        return "QCD equation of state in Saikawa & Shirai parametrization (arXiv:1803.01038)"

    @property
    def type_id(self) -> int:
        # 0 is the unique ID for the LambdaCDM cosmology type
        return QCD_EOS_IDENTIFIER

    @property
    def break_temperatures_GeV(self) -> tuple:
        """
        Where this parametrization changes analytic form. G and Gs switch pieces at T_LO,
        T_120_MEV and T_HI and the pieces do not join continuously (H(z) jumps by 4.4e-4 at T_LO
        and 1.0e-4 at T_120_MEV on the production grid); w clamps its argument at EOS_T_LO, so it
        is continuous there but its slope is not. cs2 does not clamp, and is smooth at EOS_T_LO.
        Measured in docs/gktk-remedial/RESIDUAL-CONVERGENCE.md §2.
        """
        return (
            QCD_EOS.T_LO,
            QCD_EOS.EOS_T_LO,
            QCD_EOS.T_120_MEV,
            QCD_EOS.T_HI,
        )

    @property
    def discontinuity_temperatures_GeV(self) -> tuple:
        """
        Which of the four break temperatures are *jumps*: T_LO, T_120_MEV and T_HI, where G and Gs
        change analytic form and the pieces do not meet. EOS_T_LO is not one of them -- w clamps
        its argument there, so w is continuous and only its slope is not.

        Measured across each temperature at a relative separation of 1e-12 in T
        (prompts/GkTk-remedial, log 18; the numbers below are that measurement, not the prose of
        break_temperatures_GeV):

            T_LO       G +8.88e-4, Gs +2.28e-3, w 0 (clamped)  -> H(z) jumps 4.44e-4 at z=4.25e7
            EOS_T_LO   G 1.7e-14,  Gs 1.7e-14,  w 1.3e-15      -> continuous (a kink in w only)
            T_120_MEV  G +2.08e-4, Gs +3.74e-4, w +7.46e-4     -> H(z) jumps 1.04e-4 at z=8.64e11
            T_HI       G +1.45e-2, Gs +1.40e-2, w +2.34e-3     -> above the production redshift
                                                                  range, but a jump nonetheless

        At EOS_T_LO the differences scale linearly with the separation, which is what identifies
        them as rounding of a continuous function rather than a step.

        cs2, measured the same way (prompts/perturbation-sound-speed, log 01), steps by -4.61e-3
        relative at T_120_MEV and +1.15e-4 at T_HI, and is continuous at T_LO and EOS_T_LO, so it
        adds nothing to this set.
        """
        return (
            QCD_EOS.T_LO,
            QCD_EOS.T_120_MEV,
            QCD_EOS.T_HI,
        )

    # Complete effective degrees of freedom functions
    def G(self, T: float) -> float:
        """
        Compute effective number of bosonic degrees of freedom g(T) for the energy, at temperature T.
        T should be regarded as a dimensionful quantity, measured in the given UnitsLike system
        :param T: dimensionful temperature T
        :return: dimensionless number representing g(T)
        """

        T_in_GeV = T / self._units.GeV

        if T_in_GeV > QCD_EOS.T_HI:
            return HIGH_T_GSTAR  # Asymptotic high temperature limit
        elif QCD_EOS.T_120_MEV <= T_in_GeV <= QCD_EOS.T_HI:
            log_T_in_GeV = log(T_in_GeV)
            return polynomial_sum(a_coeffs, log_T_in_GeV) / polynomial_sum(
                b_coeffs, log_T_in_GeV
            )
        elif QCD_EOS.T_LO <= T_in_GeV <= QCD_EOS.T_120_MEV:
            # Eq. (C.3) of 1803.01038 v2
            return (
                2.030
                + 1.353 * pow(S_fit(M_e / T_in_GeV), 4.0 / 3.0)
                + 3.495 * f_rho(M_e / T_in_GeV)
                + 3.446 * f_rho(M_mu / T_in_GeV)
                + 1.05 * b_rho(M_pi0 / T_in_GeV)
                + 2.08 * b_rho(M_piplus / T_in_GeV)
                + 4.165 * b_rho(M_1 / T_in_GeV)
                + 30.55 * b_rho(M_2 / T_in_GeV)
                + 89.4 * b_rho(M_3 / T_in_GeV)
                + 8209.0 * b_rho(M_4 / T_in_GeV)
            )
        else:
            return LOW_T_GSTAR  # Low temperature limit

    def Gs(self, T: float) -> float:
        """
        Compute effective number of bosonic degrees of freedom g_S(T) for the entropy, at temperature T
        T should be regarded as a dimensionful quantity, measured in the given UnitsLike system
        :param T: dimensionful temperature T
        :return: dimensionless number representing g_S(T)
        """

        T_in_GeV = T / self._units.GeV

        if T_in_GeV > QCD_EOS.T_HI:
            return HIGH_T_GSTAR  # Asymptotic high temperature limit
        elif QCD_EOS.T_120_MEV <= T_in_GeV <= QCD_EOS.T_HI:
            log_T_in_GeV = log(T_in_GeV)
            return self.G(T) / (
                1.0
                + polynomial_sum(c_coeffs, log_T_in_GeV)
                / polynomial_sum(d_coeffs, log_T_in_GeV)
            )
        elif QCD_EOS.T_LO <= T_in_GeV <= QCD_EOS.T_120_MEV:
            # Eq. (C.4) of 1803.01038 v2
            g_s = GS_LOW_CONSTANT + GS_LOW_S_FIT * S_fit(M_e / T_in_GeV)
            # a plain loop: sum() of floats is compensated since Python 3.12, which could move g_s
            # by an ulp
            for coefficient, mass, coeffs in GS_LOW_TERMS:
                g_s += coefficient * exp_cubic(coeffs, mass / T_in_GeV)
            return g_s
        else:
            return LOW_T_G_S_STAR  # Low temperature limit

    def dlnGs_dlnT(self, T: float) -> float:
        """
        Compute d ln g_S / d ln T, the analytic derivative of the piece of the fit that Gs(T) uses at
        the same T. The comparisons are the same as in Gs, so value and derivative never come from
        different pieces. At T_120_MEV the pieces' slopes differ, and so c_s^2 steps there; a finite
        difference that straddles the join is wrong by far more than the step.

        Unlike w, this does not clamp T at EOS_T_LO. The formula c_s^2 = 1/(3 + d ln g_S/d ln T) is
        not right between T_LO and EOS_T_LO, where neutrinos and photons have separate temperatures,
        but it does return to exactly 1/3 below T_LO, where g_S is constant. Held at its value at
        EOS_T_LO, 0.3324, c_s^2 would never return to 1/3, and the sound phase k int c_s dz/H would
        drift without limit: at k = 10^6/Mpc it is off by -352 rad by z = 10^6, against a constant
        -31 rad without the clamp (prompts/perturbation-sound-speed, AUDIT.md section 9.4, and
        README.md section 7 D2).
        :param T: dimensionful temperature T
        :return: dimensionless slope
        """

        T_in_GeV = T / self._units.GeV

        if T_in_GeV > QCD_EOS.T_HI:
            return 0.0
        elif QCD_EOS.T_120_MEV <= T_in_GeV <= QCD_EOS.T_HI:
            # g_s = (a/b) / (1 + c/d), with a, b, c, d polynomials in log T
            x = log(T_in_GeV)
            a, b, c, d = (
                polynomial_sum(coeffs, x)
                for coeffs in (a_coeffs, b_coeffs, c_coeffs, d_coeffs)
            )
            da, db, dc, dd = (
                polynomial_slope(coeffs, x)
                for coeffs in (a_coeffs, b_coeffs, c_coeffs, d_coeffs)
            )
            return da / a - db / b - (dc * d - c * dd) / (d * (c + d))
        elif QCD_EOS.T_LO <= T_in_GeV <= QCD_EOS.T_120_MEV:
            # d/d ln T of f(m/T) is -(m/T) f'(m/T)
            x_e = M_e / T_in_GeV
            slope = (
                -GS_LOW_S_FIT * S_FIT_FERMION * x_e * exp_cubic_slope(f_s_coeffs, x_e)
            )
            for coefficient, mass, coeffs in GS_LOW_TERMS:
                x = mass / T_in_GeV
                slope -= coefficient * x * exp_cubic_slope(coeffs, x)
            return slope / self.Gs(T)
        else:
            return 0.0

    # override equation of state implementation
    def w(self, T: float) -> float:
        """
        Compute equation of state parameter w(T) as a function of temperature T.
        :return:
        """

        # below T_LO we have photons and neutrinos, each with
        #   P(T) = s(T) T - rho(T)
        # so we cannot write a single formula for w(T) = P(T)/rho(T) that is valid both above and below T_LO.
        # However, with our choices w(z) will just evaluate to 1/3 for all temperatures in this range.
        # To get a smooth result we evaluate the asymptotic value exactly at T_LO

        T_in_GeV = T / self._units.GeV

        if T_in_GeV <= QCD_EOS.EOS_T_LO:
            # Note: This formula is valid only in thermal equilibrium, where all species have the same temperature T.
            # It strictly IS NOT VALID after e+e- annihilation, when the neutrino and photon temperatures separate.
            T = QCD_EOS.EOS_T_LO * self._units.GeV

        G = self.G(T)
        Gs = self.Gs(T)
        return (4.0 * Gs) / (3.0 * G) - 1.0
