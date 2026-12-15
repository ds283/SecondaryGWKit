"""
The constant-w stand-in of `handover` prompt 16, written as a ``KummerProblem`` from closed forms,
and its exact solution from ``scipy.special``. It needs no project module: it is not prompt 16's
``ConstWModel``, which needs production's ``ModelFunctions``. The equivalence record
(``docs/handover/collocation-package/scripts/harness_equivalence.py``) checks it against
``ConstWModel`` through production's ``Tk|Gk_omegaEff_sq_leading`` and ``_correction``.

**The closed forms**, from ``ep_common.nu_from_code_Qz``'s docstring. At constant w,
eps = p = (3/2)(1 + w) and m = p - 1 = (1 + 3w)/2, with s = 1 + z = e^t:

* x = k c tau is proportional to s^-m. Here x(t) = X_AT_T0 e^{-m t}, X_AT_T0 the stand-in's x at
  t = 0 (prompt 16's ``X_AT_Z0``: 1e9 for T, 1e11 for G).
* Production's leading term is A = c^2 k^2/H^2 = m^2 x^2/s^2, so alpha_lead = s sqrt(A) = m x and
  (ln alpha_lead)' = d ln x/dt = -m.
* The correction is C = c_0/s^2 (B = 0, since w' = eps' = 0), with
      T: c_0 = (3/2)(1 + eps)(1 + w) - eps(3 + eps/2)/2 - (9/4)(1 + w)^2,
      G: c_0 = 3 eps/2 - eps^2/4 - 2,
  so Q_t - alpha_lead^2 = s^2 C - 1/4 = c_0 - 1/4, a constant.
* In x, Q_x = 1 - (nu^2 - 1/4)/x^2 with nu^2 = 1/4 - (c_0 - (1 - m^2)/4)/m^2. (Check: with
  {x, t} = -m^2/2 for x proportional to e^{-mt}, Q_t = x'^2 Q_x + {x, t}/2 = m^2 x^2 - m^2 nu^2,
  and -m^2 nu^2 = c_0 - 1/4.)
* The phase is the Bessel modulus phase, d vartheta/dx = alpha_x = 2/(pi x [J_nu^2 + Y_nu^2]),
  and alpha = d theta/dt = alpha_x |dx/dt| = alpha_x m x = alpha_x alpha_lead. So the exact
  y = ln(alpha/alpha_lead) = ln alpha_x, and the exact
  p = d ln alpha/dt = (d ln alpha_x/dx + 1/x)(-m x) = 2 m x (J J' + Y Y')/(J^2 + Y^2).
* R' = alpha_lead expm1(y) = m x (alpha_x - 1) = -d rho/dt, rho(x) = vartheta(x) - x. So
  R(t) - R(t_0) = rho(x(t_0)) - rho(x(t)).
* ``y_guess`` is prompt 16's start, y_0 = log1p(C/A)/2 = log1p(c_0/(m x)^2)/2, or -ln 2 where
  C/A <= -3/4.
* ``friction``, a_t = (1 + z) a_z - 1: T, eps - 3(1 + w) - 1; G, eps - 1 (``hybrid.friction_t``).
"""

from math import exp, log, log1p, pi

import numpy as np
from scipy import special

#: prompt 16's X_AT_Z0: x at z = 0, per sector
X_AT_T0 = {"T": 1.0e9, "G": 1.0e11}


def constants(sector: str, w: float):
    """(eps, m, c_0, nu) at constant w, as doubles."""
    eps = 1.5 * (1.0 + w)
    m = eps - 1.0
    if sector == "T":
        c0 = 1.5 * (1.0 + eps) * (1.0 + w) - eps * (3.0 + eps / 2.0) / 2.0
        c0 -= 2.25 * (1.0 + w) * (1.0 + w)
    elif sector == "G":
        c0 = 1.5 * eps - eps * eps / 4.0 - 2.0
    else:
        raise ValueError(sector)
    nu2 = 0.25 - (c0 - (1.0 - m * m) / 4.0) / (m * m)
    return eps, m, c0, float(np.sqrt(nu2))


class ConstantW:
    """The stand-in as a ``KummerProblem``: closed forms in t, no project module."""

    def __init__(self, sector: str, w: float):
        self.sector = sector
        self.w = float(w)
        self.eps, self.m, self.c0, self.nu = constants(sector, self.w)
        self.x0 = X_AT_T0[sector]

    def x(self, t):
        return self.x0 * np.exp(-self.m * t)

    def t_of_x(self, x):
        return log(self.x0 / x) / self.m

    def alpha_lead(self, t):
        return self.m * self.x0 * exp(-self.m * t)

    def dln_alpha_lead(self, t):
        return -self.m

    def q_rest(self, t):
        return self.c0 - 0.25

    def y_guess(self, t):
        ax = self.alpha_lead(t)
        ca = self.c0 / (ax * ax)
        return 0.5 * log1p(ca) if ca > -0.75 else -log(2.0)

    def friction(self, t):
        if self.sector == "T":
            return self.eps - 3.0 * (1.0 + self.w) - 1.0
        return self.eps - 1.0


def bessel_modulus(nu, x):
    """J, Y, J', Y' at x (arrays), from scipy.special."""
    x = np.asarray(x, dtype=float)
    return (
        special.jv(nu, x),
        special.yv(nu, x),
        special.jvp(nu, x),
        special.yvp(nu, x),
    )


def exact_y(nu, x):
    """y = ln alpha_x = ln(2/(pi x (J^2 + Y^2)))."""
    J, Y, _, _ = bessel_modulus(nu, x)
    x = np.asarray(x, dtype=float)
    return np.log(2.0 / (pi * x * (J * J + Y * Y)))


def exact_p(nu, m, x):
    """p = d ln alpha/dt = 2 m x (J J' + Y Y')/(J^2 + Y^2)."""
    J, Y, dJ, dY = bessel_modulus(nu, x)
    x = np.asarray(x, dtype=float)
    return 2.0 * m * x * (J * dJ + Y * dY) / (J * J + Y * Y)


def exact_rho(nu, x):
    """
    rho(x) = vartheta(x) - x, vartheta = atan2(J, -Y) + 2 pi n, with n fixed against Hankel's
    expansion rho ~ pi/4 - pi nu/2 + (mu - 1)/(8x) + ..., mu = 4 nu^2 (prompt 16's
    ``Reference.at_x``), valid for x >= 2.
    """
    J, Y, _, _ = bessel_modulus(nu, x)
    x = np.asarray(x, dtype=float)
    mu = 4.0 * nu * nu
    est = pi / 4.0 - pi * nu / 2.0 + (mu - 1.0) / (8.0 * x)
    est = est + (mu - 1.0) * (mu - 25.0) / (384.0 * x**3)
    raw = np.arctan2(J, -Y) - x
    n = np.rint((est - raw) / (2.0 * pi))
    return raw + 2.0 * pi * n


# ---------------------------------------------------------------------------------------------
# the accuracy cells, shared by the tests and the equivalence record
# ---------------------------------------------------------------------------------------------

#: the reference setting (design §1.1): K_c degree 24, both tolerances 1e-11
REFERENCE_DEGREE = 24
REFERENCE_TOL = 1.0e-11

#: T and G at w = 1/3 and 2/9 (prompt 20 §2.7)
CELLS = (("T", 1.0 / 3.0), ("T", 2.0 / 9.0), ("G", 1.0 / 3.0), ("G", 2.0 / 9.0))

#: K_c's domain, x from KC_X_HI down to KC_X_LO, one segment, one interval per decade of x (the
#: adapter's rule); read at KC_SAMPLES points uniform in t. scipy.special's own error over these
#: points is measured in the record (``harness_equivalence.py``, the reference's own error).
KC_X_HI = 1000.0
KC_X_LO = exp(3.0)
KC_SAMPLES = 401

#: K from the exact state at x = e^5 up to x = e^2, stopped at K_STOPS points uniform in t
K_X_START = exp(5.0)
K_X_TOP = exp(2.0)
K_STOPS = 40


def per_decade(problem):
    """The caller's rule for n0: one interval per decade of x (prompt 16's, the adapter's)."""

    def intervals(t_a, t_b):
        ratio = float(problem.x(t_a) / problem.x(t_b))
        return max(1, int(np.ceil(np.log10(ratio) - 1e-12)))

    return intervals


def kc_domain(problem):
    return problem.t_of_x(KC_X_HI), problem.t_of_x(KC_X_LO)


def k_domain(problem):
    return problem.t_of_x(K_X_START), problem.t_of_x(K_X_TOP)


def kc_sample_t(problem):
    ta, tb = kc_domain(problem)
    return np.linspace(ta, tb, KC_SAMPLES)


def k_stops(problem):
    t0, t_top = k_domain(problem)
    return [float(t) for t in np.linspace(t0, t_top, K_STOPS + 1)[1:-1]]


def exact_state(problem, t):
    """(y, p) of the exact solution at t."""
    x = float(problem.x(t))
    return float(exact_y(problem.nu, x)), float(exact_p(problem.nu, problem.m, x))


def errors(problem, ts, ys, Rs):
    """
    max |y - y_exact| and max |(R - R[0]) - (R_exact - R_exact[0])| over the points ts, R's
    exact difference being rho(x(ts[0])) - rho(x).
    """
    ts = np.asarray(ts, dtype=float)
    xs = problem.x(ts)
    ey = float(np.max(np.abs(np.asarray(ys) - exact_y(problem.nu, xs))))
    rho = exact_rho(problem.nu, xs)
    Rs = np.asarray(Rs, dtype=float)
    eR = float(np.max(np.abs((Rs - Rs[0]) - (rho[0] - rho))))
    return ey, eR
