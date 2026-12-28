"""
Stand-ins for the transfer function on the exact phase (`handover` prompt 22 §2.9). No Ray, no store.

* ``with_friction(model)``: gives prompt 21's ``exact_phase_standin.ConstWModel`` the ``friction_F``
  table ``Tk_WKB_payload`` reads (the integrand ``-(3/2)(1 + w)/(1+z)`` on the model's own grid, as
  ``test_gk_wkb_phase._attach_tables_from_integrands`` attaches it), and ``z_sample``, the grid the
  adapter is solved on, as ``BackgroundModel`` carries it.
* ``JumpModel``: a background that is **discontinuous at declared points**: w (so c_s^2 and
  epsilon) and H both jump at each, built on ``ConstWModel``'s pattern (closed forms per branch,
  production's ``CumulativeTable`` for ``tau``, ``cs_tau`` and ``friction_F`` split at the points,
  each shifted to its absolute value at the top node) with ``_JumpCosmology``'s declaration
  (``NullPointCosmology``). Below the lowest point it is ``ConstWModel``'s background at ``W_BOTTOM``;
  each point is ``(x, w_above, H_jump)``: above it w is ``w_above`` and H is the branch below's times
  ``1 + H_jump`` there (``JUMPS``). Its reference is ``reference_T``: a tight numerical solve of T's equation
  (``TkNumericIntegration.RHS``, DOP853 at ``rtol`` 1e-13), split at each point with T and T'
  continuous. No closed form is used.
* ``Exit`` and ``Proxy``: a ``wavenumber_exit_time`` and a ``ModelProxy`` with the units
  ``check_units`` compares and the store id the adapter's cache and notes use.
* ``run_T``: ``TkWKBIntegration`` constructed as ``main.py`` constructs it, ``compute()``'s body
  (``Tk_WKB_payload``) and the shipped ``store()`` through a fake Ray; ``prepare_T`` stops short
  of ``store()``.
"""

import importlib
from math import expm1, log, log1p, sqrt
from unittest import mock

import numpy as np
from scipy.integrate import solve_ivp

from ComputeTargets.BackgroundModel import (
    CS_TAU_GAUSS_ORDER,
    FRICTION_F_GAUSS_ORDER,
    TAU_GAUSS_ORDER,
    ModelFunctions,
    TablePrimitive,
    _cosmology_break_points,
)
from ComputeTargets.TkNumericIntegration import RHS as T_RHS
from ComputeTargets.TkWKBIntegration import TkWKBIntegration
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.tests import exact_phase_standin as es
from CosmologyConcepts import redshift, redshift_array

#: the module, not the class the package re-exports under its name
TK_MODULE = importlib.import_module("ComputeTargets.TkWKBIntegration")

#: JumpModel's bottom branch, and its points as (x, w above the point, the jump in H there),
#: lowest z first. One point lies below the T junction (x(e5) ~ 84 at these w), where K_c solves
#: each side's own non-oscillatory solution: H jumps there by 2e-2, ten times QCD's largest
#: (1/2) dH/H (9.8e-4), so that an amplitude carried across unchanged is wrong by 1e-2. One lies
#: in K's band, where K crosses the point with alpha continuous and so carries a 2 theta ripple
#: above it ([19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]): H
#: jumps there by QCD's own dH/H at its 8.64e11 point, 1.377e-4, and w by 1e-3, so that the
#: ripple is of QCD's size
W_BOTTOM = 2.0 / 9.0
JUMPS = ((300.0, 0.25, 2.0e-2), (40.0, 0.251, 1.377e-4))


class _Units:
    """What ``check_units`` compares: one object, shared by the model proxy and the wavenumber."""


UNITS = _Units()


class Exit(es.StandinExit):
    """``StandinExit`` with the units, store id, cosmology and exit redshift production's read."""

    def __init__(self, model, k=None, store_id=1):
        super().__init__(model, k=k)
        self.k.units = UNITS
        self.k.store_id = store_id
        self.store_id = store_id
        # a WKB lookup asks it for the exact phase's junction depth
        self.cosmology = getattr(model, "cosmology", None)
        s = (self.k.k / model.H0) ** (1.0 / model.m)
        self.z_exit = s - 1.0


class Proxy:
    def __init__(self, model, store_id=None):
        self._model = model
        self.units = UNITS
        self.store_id = store_id

    def get(self):
        return self._model


class FakeRay:
    """The ``ray`` module inside ``TkWKBIntegration``: a "reference" is the payload itself, or a
    callable that computes it (so that a refusal is raised where ``ray.get`` would raise it).
    """

    @staticmethod
    def wait(refs, timeout=0):
        return list(refs), []

    @staticmethod
    def get(ref):
        return ref() if callable(ref) else ref


class Solver:
    def __init__(self, label):
        self.label = label
        self.store_id = 1


class Labels(dict):
    def __missing__(self, key):
        return Solver(key)


def _friction_integrand(model):
    """Minus dF/dz, as ``BackgroundModel._friction_integrand`` hands ``CumulativeTable``."""
    return lambda z: -1.5 * (1.0 + model.functions.wPerturbations(z)) / (1.0 + z)


def with_friction(model):
    """``model`` with a ``friction_F`` table and ``z_sample`` (module docstring)."""
    z = np.asarray(model.z_nodes, dtype=float)
    breaks = _cosmology_break_points(model.cosmology, float(z[-1]), float(z[0]))
    F = CumulativeTable(
        z,
        _friction_integrand(model),
        FRICTION_F_GAUSS_ORDER,
        break_points=breaks,
        label="friction_F",
    )
    model.functions = model.functions._replace(
        friction_F=TablePrimitive(F, "friction_F")
    )
    model.z_sample = z
    return model


def const_w_model(w, z_points=(), declare=True):
    return with_friction(es.ConstWModel("T", w, z_points=z_points, declare=declare))


class JumpModel:
    """The discontinuous background (module docstring), T sector."""

    sector = "T"

    def __init__(self, jumps=JUMPS, w_bottom=W_BOTTOM, sector="T"):
        # sector "G" (handover prompt 23) is the same background with G's wavenumber, x = k tau
        self.sector = sector
        base = es.ConstWModel(sector, w_bottom)
        self.H0, self.k, self.x0 = base.H0, base.k, base.x0
        self.m, self.p, self.c, self.w = base.m, base.p, base.c, base.w
        self.z_of_x = base.z_of_x
        self.z_nodes = base.z_nodes
        self.z_sample = self.z_nodes
        # the points, highest z first, and the branches from the bottom up: (w, p, A) with
        # H = A (1+z)^p, A chosen so that H jumps by 1 + H_jump at each point
        jumps = sorted(jumps, key=lambda j: -j[0])
        self.z_points = sorted((base.z_of_x(j[0]) for j in jumps), reverse=True)
        branches = [(w_bottom, 1.5 * (1.0 + w_bottom), self.H0)]
        for (x_J, w, H_jump), z_J in zip(jumps, sorted(self.z_points)):
            w0, p0, A0 = branches[-1]
            p = 1.5 * (1.0 + w)
            A = A0 * (1.0 + z_J) ** (p0 - p) * (1.0 + H_jump)
            branches.append((w, p, A))
        self.branches = branches
        self.cosmology = es.NullPointCosmology(self.z_points)
        functions = ModelFunctions(
            Hubble=self.Hubble,
            epsilon=lambda z: self.branch(z)[1],
            d_epsilon_dz=lambda z: 0.0,
            d2_epsilon_dz2=lambda z: 0.0,
            wBackground=lambda z: self.branch(z)[0],
            wPerturbations=lambda z: self.branch(z)[0],
            tau=None,
            T_photon=lambda z: 0.0,
            d_lnH_dz=lambda z: self.branch(z)[1] / (1.0 + z),
            d2_lnH_dz2=lambda z: -self.branch(z)[1] / (1.0 + z) ** 2,
            d3_lnH_dz3=lambda z: 2.0 * self.branch(z)[1] / (1.0 + z) ** 3,
            d_wPerturbations_dz=lambda z: 0.0,
            d2_wPerturbations_dz2=lambda z: 0.0,
        )
        z = self.z_nodes
        breaks = _cosmology_break_points(self.cosmology, float(z[-1]), float(z[0]))
        top = float(z[0])
        w_top, p_top, A_top = branches[-1]
        tau_top = 1.0 / (A_top * (p_top - 1.0) * (1.0 + top) ** (p_top - 1.0))
        tau = CumulativeTable(
            z, lambda zz: 1.0 / self.Hubble(zz), TAU_GAUSS_ORDER, break_points=breaks
        ).shifted(tau_top)
        cs_tau = CumulativeTable(
            z,
            lambda zz: sqrt(self.branch(zz)[0]) / self.Hubble(zz),
            CS_TAU_GAUSS_ORDER,
            break_points=breaks,
        ).shifted(sqrt(w_top) * tau_top)
        self.functions = functions._replace(
            tau=TablePrimitive(tau, "tau"), cs_tau=TablePrimitive(cs_tau, "cs_tau")
        )
        with_friction(self)

    def branch(self, z):
        """(w, p, A) at z: a point belongs to the branch below it (strictly above is above)."""
        i = sum(1 for z_J in self.z_points if z > z_J)
        return self.branches[i]

    def Hubble(self, z):
        w, p, A = self.branch(z)
        return A * (1.0 + z) ** p


def redshifts(zs):
    return redshift_array(
        [
            redshift(store_id=i + 1, z=float(z), is_source=True, is_response=True)
            for i, z in enumerate(zs)
        ]
    )


def samples_below(model, z_init, x_max=None):
    """The model's grid nodes at or below z_init (main.py's truncation), to x <= x_max."""
    zs = [float(z) for z in model.z_nodes if z <= z_init]
    if x_max is not None:
        z_lo = model.z_of_x(x_max)
        zs = [z for z in zs if z >= z_lo]
    return zs


def prepare_T(model, z_init, T_init, Tprime_init, zs, store_id=None, k=None):
    """
    A ``TkWKBIntegration`` constructed as ``main.py`` constructs it, with its compute reference
    set to a deferred ``Tk_WKB_payload`` call, and its exit time; ``store()`` not yet run. Run
    ``store()`` under ``mock.patch.object(TK_MODULE, "ray", FakeRay)``: a refusal is then raised
    from inside it, where ``ray.get`` raises it in production.
    """
    kx = Exit(model, k=k)
    obj = TkWKBIntegration(
        payload=None,
        solver_labels=Labels(),
        model=Proxy(model, store_id),
        k=kx,
        numeric_serial=1,
        z_init=z_init,
        T_init=T_init,
        Tprime_init=Tprime_init,
        z_sample=redshifts(zs),
    )
    proxy = obj._model_proxy
    obj._compute_ref = lambda: TK_MODULE.Tk_WKB_payload(
        proxy, kx, z_init, T_init, Tprime_init, obj._z_sample
    )
    return obj, kx


def run_T(model, z_init, T_init, Tprime_init, zs, store_id=None, k=None):
    """A stored ``TkWKBIntegration`` (module docstring) and its exit time."""
    obj, kx = prepare_T(model, z_init, T_init, Tprime_init, zs, store_id, k)
    with mock.patch.object(TK_MODULE, "ray", FakeRay):
        assert obj.store() is True
    return obj, kx


def reference_T(model, k, z_init, T_init, Tprime_init, z_eval, rtol=1.0e-13):
    """
    T and T' at ``z_eval`` (descending, all below ``z_init``) from a tight solve of T's equation,
    split at each of the model's points (``z_points``) with T and T' carried across unchanged.
    Each piece is integrated with the branch of the background it lies in, so that no step sees
    the discontinuity. Returns {z: (T, T')}.
    """
    sup = mock.Mock(notify_available=False)
    cuts = [z_init] + [z for z in getattr(model, "z_points", []) if z < z_init]
    cuts.append(min(z_eval))
    out = {}
    state = [T_init, Tprime_init]
    for i, (za, zb) in enumerate(zip(cuts[:-1], cuts[1:])):
        mid = 0.5 * (za + zb)
        branch_model = _BranchModel(model, mid)
        pts = [z for z in z_eval if zb <= z <= za]
        sol = solve_ivp(
            lambda z, y: T_RHS(z, y, branch_model, k, sup),
            (za, zb),
            state,
            method="DOP853",
            rtol=rtol,
            atol=1.0e-300,
            t_eval=sorted(set(pts + [zb]), reverse=True),
        )
        assert sol.success, sol.message
        for z, T, Tp in zip(sol.t, sol.y[0], sol.y[1]):
            if z in pts and z not in out:
                out[float(z)] = (float(T), float(Tp))
        state = [float(sol.y[0][-1]), float(sol.y[1][-1])]
    return out


class _BranchModel:
    """The model's background with one branch's closed forms everywhere (for the reference)."""

    def __init__(self, model, z_in_branch):
        branch = getattr(model, "branch", None)
        if branch is None:
            self.functions = model.functions
            return
        w, p, A = branch(z_in_branch)
        self.functions = model.functions._replace(
            Hubble=lambda z: A * (1.0 + z) ** p,
            epsilon=lambda z: p,
            wPerturbations=lambda z: w,
        )


def log_mid(za, zb):
    return expm1(0.5 * (log1p(za) + log1p(zb)))


def x_of(model, z):
    """x = k c_s tau(z), from the model's own table."""
    return model.k * sqrt(model.functions.wPerturbations(z)) * model.functions.tau(z)


__all__ = [
    "Exit",
    "FakeRay",
    "JumpModel",
    "Labels",
    "Proxy",
    "TK_MODULE",
    "const_w_model",
    "log_mid",
    "prepare_T",
    "redshifts",
    "reference_T",
    "run_T",
    "samples_below",
    "with_friction",
    "x_of",
]
