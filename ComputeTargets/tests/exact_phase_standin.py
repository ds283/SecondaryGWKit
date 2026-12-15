"""
Stand-ins for ``ComputeTargets/tests/test_exact_phase.py`` (`handover` prompt 21 §2.9). No Ray, no
store.

* ``ConstWModel``: prompt 16's constant-w background (``ep_common.ConstWModel``, in
  ``docs/handover/hybrid-breakpoints/scripts/from_18/from_16/``), built on production's
  ``ModelFunctions`` with closed forms for every function and production's ``CumulativeTable``s for
  ``tau`` and ``cs_tau`` on its own grid, split at the cosmology's declared points as
  ``compute_background`` splits them. Unlike ``ep_common`` it attaches each table's absolute
  constant (the closed form at the grid's top node, by ``CumulativeTable.shifted``, as
  ``compute_background`` attaches ``tau_init``), so that the adapter's x = k c tau is absolute, as
  the junction rule needs it.
* ``NullPointCosmology``: declares points of the test's choosing through
  ``integration_break_points`` (``test_numeric_break_points._JumpCosmology``'s pattern). The
  background is smooth there: the points are null.
* ``StandinExit``: a ``wavenumber_exit_time`` stand-in, ``.k.k`` and ``.k.k_inv_Mpc``, and the
  exit redshifts ``z_exit_subh_e{n}`` from the closed form of k (1+z)/H = e^n.
* ``VaryingModel``: a background whose w and eps vary, for the coefficient tests only.

The exact solution at constant w is the Bessel-modulus phase (``Collocation/tests/standin.py``,
whose closed forms these share: x = X_AT_T0 e^{-m t}, alpha_lead = m x).
"""

from math import cos, exp, expm1, log, log1p, sin, sqrt

import numpy as np

from Collocation.tests import standin as cst
from ComputeTargets.BackgroundModel import (
    CS_TAU_GAUSS_ORDER,
    TAU_GAUSS_ORDER,
    BREAK_POINT_ALL,
    ModelFunctions,
    TablePrimitive,
    _cosmology_break_points,
)
from ComputeTargets.cumulative_table import CumulativeTable

#: the sectors, the harness's name to production's
SECT = {"T": "Tk", "G": "Gk"}

#: the grid spans x from X_GRID_BOTTOM (its lowest z, the domain's bottom) down to X_GRID_TOP
#: (above z_e2 for both sectors at the w used), with NODES_PER_DECADE nodes per decade of z
#: (wavenumber_exit_time.populate_z_sample's density, prompt 16's table_nodes)
X_GRID_BOTTOM = 1000.0
X_GRID_TOP = 1.0
NODES_PER_DECADE = 100


class NullPointCosmology:
    """Declares the redshifts ``z_points`` as break points, of every kind; nothing jumps there."""

    def __init__(self, z_points=()):
        self.z_points = [float(z) for z in z_points]

    def integration_break_points(self, z_lo, z_hi, kind=BREAK_POINT_ALL):
        inside = [log1p(z) for z in self.z_points if z_lo < z < z_hi]
        if not inside:
            return np.empty(0, dtype=float)
        return np.unique(np.asarray(inside, dtype=float))


class ConstWModel:
    """The constant-w stand-in (module docstring), for one sector's k."""

    def __init__(self, sector, w, z_points=(), declare=True, H0=1.0):
        self.sector = sector
        self.w = float(w)
        self.H0 = float(H0)
        self.p = 1.5 * (1.0 + self.w)
        self.m = self.p - 1.0
        self.c = sqrt(self.w) if sector == "T" else 1.0
        self.x0 = cst.X_AT_T0[sector]
        # the wavenumber that puts x(z = 0) at x0 (ep_common.k_for)
        self.k = self.x0 * self.H0 * self.m / self.c
        self.cosmology = NullPointCosmology(z_points) if declare else None
        w_, p_ = self.w, self.p
        self.z_nodes = self.grid()
        functions = ModelFunctions(
            Hubble=self.Hubble,
            epsilon=lambda z: p_,
            d_epsilon_dz=lambda z: 0.0,
            d2_epsilon_dz2=lambda z: 0.0,
            wBackground=lambda z: w_,
            wPerturbations=lambda z: w_,
            tau=None,
            T_photon=lambda z: 0.0,
            d_lnH_dz=lambda z: p_ / (1.0 + z),
            d2_lnH_dz2=lambda z: -p_ / (1.0 + z) ** 2,
            d3_lnH_dz3=lambda z: 2.0 * p_ / (1.0 + z) ** 3,
            d_wPerturbations_dz=lambda z: 0.0,
            d2_wPerturbations_dz2=lambda z: 0.0,
        )
        z = self.z_nodes
        breaks = _cosmology_break_points(self.cosmology, float(z[-1]), float(z[0]))
        top = float(z[0])
        tau = CumulativeTable(
            z, lambda zz: 1.0 / self.Hubble(zz), TAU_GAUSS_ORDER, break_points=breaks
        ).shifted(self.tau_exact(top))
        cs_tau = CumulativeTable(
            z,
            lambda zz: sqrt(w_) / self.Hubble(zz),
            CS_TAU_GAUSS_ORDER,
            break_points=breaks,
        ).shifted(sqrt(w_) * self.tau_exact(top))
        self.functions = functions._replace(
            tau=TablePrimitive(tau, "tau"), cs_tau=TablePrimitive(cs_tau, "cs_tau")
        )

    def Hubble(self, z):
        return self.H0 * (1.0 + z) ** self.p

    def tau_exact(self, z):
        return 1.0 / (self.H0 * self.m * (1.0 + z) ** self.m)

    # x <-> t, closed forms
    def x_of_t(self, t):
        return self.x0 * exp(-self.m * t)

    def t_of_x(self, x):
        return log(self.x0 / x) / self.m

    def z_of_x(self, x):
        return expm1(self.t_of_x(x))

    def grid(self):
        """Descending in z, from x = X_GRID_TOP down to x = X_GRID_BOTTOM, the bottom exact."""
        z_top = self.z_of_x(X_GRID_TOP)
        z_bot = self.z_of_x(X_GRID_BOTTOM)
        num = int(round(NODES_PER_DECADE * (np.log10(z_top) - np.log10(z_bot)) + 0.5))
        z = np.logspace(np.log10(z_top), np.log10(z_bot), num=num)
        z[0], z[-1] = z_top, z_bot
        return z

    # the exact solution (Collocation/tests/standin.py)
    def nu(self):
        return cst.constants(self.sector, self.w)[3]

    def exact_y(self, t):
        return float(cst.exact_y(self.nu(), self.x_of_t(t)))

    def exact_R(self, t, t_ref):
        """R(t) - R(t_ref) = rho(x(t_ref)) - rho(x(t))."""
        nu = self.nu()
        return float(cst.exact_rho(nu, self.x_of_t(t_ref))) - float(
            cst.exact_rho(nu, self.x_of_t(t))
        )


class _K:
    def __init__(self, k, k_inv_Mpc):
        self.k = float(k)
        self.k_inv_Mpc = k_inv_Mpc


class StandinExit:
    """``wavenumber_exit_time``'s duck type: ``.k.k``, ``.k.k_inv_Mpc``, ``.z_exit_subh_e{n}``."""

    def __init__(self, model: ConstWModel, k=None):
        k = model.k if k is None else float(k)
        self.k = _K(k, k)
        for n in range(1, 7):
            # k (1+z)/H = e^n with H = H0 s^p: s^m = k/(H0 e^n)
            s = (k / (model.H0 * exp(n))) ** (1.0 / model.m)
            setattr(self, f"z_exit_subh_e{n}", s - 1.0)


class VaryingModel:
    """
    A background in which eps and w vary (for the coefficient tests; no tables, no cosmology):
    ln H = H_SLOPE t + H_WIGGLE sin t and w = W0 - W_WIGGLE sin^2(t/2), in t = ln(1+z), with every
    derivative in z from the chain rule d/dz = (1/s) d/dt.
    """

    H_SLOPE, H_WIGGLE = 2.0, 0.1
    W0, W_WIGGLE = 1.0 / 3.0, 0.05

    def __init__(self):
        self.cosmology = None
        self.functions = ModelFunctions(
            Hubble=self.Hubble,
            epsilon=self.epsilon,
            d_epsilon_dz=self.d_epsilon_dz,
            d2_epsilon_dz2=lambda z: 0.0,
            wBackground=self.w,
            wPerturbations=self.w,
            tau=None,
            T_photon=lambda z: 0.0,
            d_lnH_dz=lambda z: self.epsilon(z) / (1.0 + z),
            d2_lnH_dz2=lambda z: 0.0,
            d3_lnH_dz3=lambda z: 0.0,
            d_wPerturbations_dz=self.d_w_dz,
            d2_wPerturbations_dz2=lambda z: 0.0,
        )

    def Hubble(self, z):
        t = log1p(z)
        return exp(self.H_SLOPE * t + self.H_WIGGLE * sin(t))

    def epsilon(self, z):
        return self.H_SLOPE + self.H_WIGGLE * cos(log1p(z))

    def d_epsilon_dz(self, z):
        return -self.H_WIGGLE * sin(log1p(z)) / (1.0 + z)

    def w(self, z):
        return self.W0 - self.W_WIGGLE * sin(0.5 * log1p(z)) ** 2

    def d_w_dz(self, z):
        t = log1p(z)
        return -self.W_WIGGLE * sin(0.5 * t) * cos(0.5 * t) / (1.0 + z)
