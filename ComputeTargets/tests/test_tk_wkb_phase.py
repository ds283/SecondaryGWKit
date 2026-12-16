"""
Tests for the transfer function on the exact phase (``handover`` prompt 22 §2.9):
``TkWKBIntegration``'s task body ``Tk_WKB_payload``, its shipped ``store()``, and
``TkSourceFunctions`` on what it stores.

**What changed, and why these tests were rewritten.** Until handover prompt 22 this module tested
the Liouville-Green path of ``prompts/GkTk-remedial`` prompt 07: ``theta_T = -[k cs_tau.delta +
rho_T.delta]`` from ``WKB_phase_function``'s ``Tk`` sector, the friction from ``friction_F``, and
``T`` scored in radiation against review §12.4's *floor of the Liouville-Green representation*.
Prompt 22 builds ``T`` on the exact non-oscillatory phase instead
(``ComputeTargets/exact_phase.py``; ``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2): piece 0 is
matched to ``(T_init, T'_init)`` with production's formula and the exact ``omega``, and the
representation is re-matched at every declared point below the anchor. There is no floor, so the
radiation control is a test against zero. The old classes went as follows:

- ``TestRadiationPhase`` (``theta_T`` and ``rho_T`` against the closed-form primitive): its
  subject, the ``rho`` path, is gone. ``TestPhiIsExact`` and ``TestConstantW``'s frequency test
  replace it.
- ``TestRadiationValue`` (review §12.4's floor, ``x_init^-3``): replaced by
  ``TestRadiationAgainstZero``.
- ``TestRealBackground`` (``cs_tau``, ``rho_T``, ``friction_F`` against prompt 01's references):
  ``rho_T`` is gone; the tables are still tested by ``test_background_cs_tau_friction``, and ``T``
  on the real backgrounds by the prompt's reproduction of Part 4 (``docs/handover/t-exact-phase``),
  which is a record, not a unit test.
- ``TestStoreAlgebra`` and ``TestPayloadAndAttributeContract``: rewritten on the exact phase.
- ``TestCost``: removed. A wall-clock assertion with a margin near one, it was this repository's
  one known flake (``test_wall_time_per_object``); the cost of the exact phase is the prompt's
  Q10 record.
- ``TestSourceHygiene``: rewritten (the producer calls the adapter, not ``WKB_phase_function``).

**The stand-ins** are ``tk_exact_phase_standin``'s: prompt 21's constant-``w`` background with a
``friction_F`` table, a background that jumps at declared points (``JumpModel``) with a tight
numerical reference, and ``run_T``, which drives the shipped ``store()`` through a fake Ray. No
Ray, no store.

**Thresholds** are the measured worst with a margin, at least ten times the reference's own
error; each one's basis is in a comment at the constant.
"""

import tempfile
import unittest
from math import cos, exp, expm1, fabs, log1p, sin, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mpmath
import numpy as np
import sqlalchemy as sqla

from Collocation import kummer_collocation as kcol
from Collocation import kummer_ivp as kivp
from Collocation.problem import KummerSolveError
from ComputeTargets import exact_phase as xp
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq
from ComputeTargets.analytic_Tk import compute_analytic_T, compute_analytic_Tprime
from ComputeTargets.primitive_phase import (
    PrimitivePhase,
    SegmentedPrimitivePhase,
    exact_leading_phase,
    reduce_exactly_mod_2pi,
)
from ComputeTargets.tests import tk_exact_phase_standin as ts
from ComputeTargets.tests.test_tk_source_functions import (
    FakeTkNumeric,
    FakeWavenumber,
)
from CosmologyConcepts import redshift
from LiouvilleGreen.constants import TWO_PI
from ComputeTargets import TkNumericIntegration
from ObjectFactories.TkWKBIntegration import sqla_TkWKBIntegration_factory
from StoreFixtures.real_store_fixtures import build_real_store, fill_required
from config.datastore import factories as _factories
from datastorekit.SQL.schema import build_schema
from Quadrature.integration_metadata import IntegrationData

TK = ts.TK_MODULE
REPO_ROOT = Path(__file__).parents[2]

#: every case starts T's representation at x = 15, inside main.py's hand-over window, and samples
#: the model's own grid nodes below it to x = 1000
X_INIT = 15.0
X_MAX = 1000.0

#: radiation and constant w: the stored T against the closed form, per unit envelope M, above and
#: below the junction. Measured 5.7e-14 above and 2.7e-13 below at w = 1/3, 6.2e-14 and 3.7e-13 at
#: w = 2/9. The closed form's own error, against mpmath's Bessel function at 40 digits, is 8.7e-14
#: (its x^-3 cancellation at x ~ 20), so the bar is ten times that; it is three times the worst.
CLOSED_FORM_TOL = 1.0e-12

#: the consumer's omega against the exact phase rate d theta/dz = (2/(pi x (J^2 + Y^2))) dx/dz,
#: weighted by x^2: the Liouville-Green closed form misses by c_2/x^2 at leading order, so it scores
#: 3.8e-3 (w = 1/3) and 5.5e-2 (w = 2/9) here, where the exact phase's measures 2.2e-6 and
#: 1.7e-6 (its spline of phi between samples, h^4). mpmath's rate is exact to 1e-30.
OMEGA_X2_TOL = 5.0e-6

#: the consumer's d ln M/dz at the log-midpoints of the stored samples against the exact one
#: (mpmath at 40 digits, exact to far below this), from x = 20 down. Measured 7.6e-12 with
#: (1+z) d ln M/dz splined (handover prompt 22's option (b)). A spline of d ln M/dz itself is
#: wrong by h^4/384 = 7.3e-10 at the interior midpoints (h = ln10/100; the median there) and by
#: 7.2e-9 in the bottom end interval: the mutation that reverts (b) scores 7.18e-9. The bar is 13
#: times the worst and 7 times below the interior error it guards against.
DLNM_MID_TOL = 1.0e-10

#: the jump model: stored T and T' (per envelope, and per envelope times omega) against the tight
#: reference at every sample. Measured 5.2e-12; the reference's own error is 1.55e-12 (rtol 1e-13
#: against 1e-14), so the bar is ten times that and six times the worst.
JUMP_TOL = 3.0e-11

#: T and T' on the two sides of a re-match, each formed by its own piece at the point: measured
#: 3.7e-16 and 1.4e-14 relative; they are the same numbers up to the rounding of two exactly
#: reduced phases and the matching formula's square roots.
CONTINUITY_TOL = 1.0e-13

#: the consumer between samples, per segment, against the reference. Below the K-band point
#: measured 3.8e-8 (T) and 8.4e-8 (T') -- the h^4 error of the per-piece splines of phi and M;
#: 5e-7 leaves a factor 6, and the reference is five orders below. Above it, the 2 theta ripple
#: K carries across a point in its band, with alpha continuous, is aliased by the consumer's
#: splines: [19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines], accepted
#: by the design (prompt 19 measured 2.4e-4 of envelope in QCD). The stand-in's K-band jump is
#: QCD's size, and it measures 1.4e-5 (T) and 2.1e-5 (T'); 1e-4 leaves a factor 5.
CONSUMER_TOL = 5.0e-7
CONSUMER_RIPPLE_TOL = 1.0e-4

#: a declared point where nothing jumps: the re-match must give B and delta back. Measured
#: |B_j/B_equiv - 1| <= 1.6e-12 and |wrap(delta_j - Theta_above)| <= 5.1e-13 rad, where B_equiv and
#: Theta_above are the piece above's, carried to the point; 1e-11 leaves a factor 6. T itself,
#: against the same model with nothing declared, carries that rounding through two points:
#: measured 4.8e-12 per envelope, against a bar of 3e-11 (each T alone is within 3.7e-13 of exact).
NULL_POINT_TOL = 1.0e-11
NULL_POINT_T_TOL = 3.0e-11

#: Theta rebuilt from the stored phi and the exact leading term against the stored, exactly
#: reduced Theta_j, in units of ulp(2 pi): one rounding of phi, one of c_j and one of the stored
#: remainder. Measured 1.00 ulp(2 pi) on one piece and on three. A phi formed as the float
#: difference of two numbers of size k x is wrong by an ulp of k x, ~1e-13 rad at x = 1000, a
#: hundred ulp(2 pi).
PHI_EXACT_ULPS = 4.0

ULP_TWO_PI = float(np.spacing(TWO_PI))


def _cyclic(a: float, b: float) -> float:
    d = (a - b) % TWO_PI
    return min(d, TWO_PI - d)


def _initial(model, w, z_init):
    tau = model.tau_exact(z_init)
    return (
        compute_analytic_T(model.k, w, tau),
        compute_analytic_Tprime(model.k, w, tau, model.Hubble(z_init)),
    )


def const_case(w, z_points=(), declare=True, store_id=None):
    """A stored T on ``const_w_model(w)``, from x = 15 to 1000, started on the exact solution."""
    m = ts.const_w_model(w, z_points=z_points, declare=declare)
    z_init = m.z_of_x(X_INIT)
    T0, Tp0 = _initial(m, w, z_init)
    zs = ts.samples_below(m, z_init, X_MAX)
    obj, kx = ts.run_T(m, z_init, T0, Tp0, zs, store_id=store_id)
    return SimpleNamespace(
        model=m, w=w, obj=obj, kx=kx, z_init=z_init, T0=T0, Tp0=Tp0, zs=zs
    )


def jump_case():
    """A stored T on ``JumpModel``, started on the top branch's exact solution at x = 15."""
    m = ts.JumpModel()
    w, p, A = m.branches[-1]

    def tau(z):
        return 1.0 / (A * (p - 1.0) * (1.0 + z) ** (p - 1.0))

    z_init = m.z_of_x(X_INIT)
    T0 = compute_analytic_T(m.k, w, tau(z_init))
    Tp0 = compute_analytic_Tprime(m.k, w, tau(z_init), m.Hubble(z_init))
    zs = ts.samples_below(m, z_init, 400.0)
    obj, kx = ts.run_T(m, z_init, T0, Tp0, zs)
    return SimpleNamespace(
        model=m, w=w, tau=tau, obj=obj, kx=kx, z_init=z_init, T0=T0, Tp0=Tp0, zs=zs
    )


def stored_Tprime(v):
    """T' from a stored value's own columns: M (d ln M/dz sin Theta + omega cos Theta)."""
    th = v.theta_mod_2pi
    return v.M * (v.dlnM_dz * sin(th) + v.omega * cos(th))


def piece_builder(p):
    """The task's own ``_PieceBuilder`` for a stored piece, to evaluate it at any z."""
    return TK._PieceBuilder(
        p.index,
        p.t_anchor,
        p.z_anchor,
        p.t_top,
        p.z_top,
        p.B,
        p.delta,
        p.c,
        p.R_anchor,
        p.H_anchor,
    )


class _NumericValue:
    def __init__(self, z, T, Tprime):
        self.z = z
        self.T = T
        self.Tprime = Tprime


def consumer(case, T_of_z, obj=None):
    """
    ``TkSourceFunctions`` on a stored case (or on ``obj``, the same row read back), with a numeric
    stand-in of the exact T at the grid nodes above ``z_init`` (where x > 2) and the first six
    below it -- the switch node, which the two rows share by redshift object, and the overlap --
    as production's rows hold them.
    """
    m, kx = case.model, case.kx
    obj = case.obj if obj is None else obj
    by_z = {z.z: z for z in obj.z_sample}
    above = [
        float(z) for z in m.z_nodes if z > case.z_init and ts.x_of(m, float(z)) > 2.0
    ]
    values = []
    for i, z in enumerate(above + case.zs[:6]):
        # the shared nodes are the WKB row's own redshift objects; the others get store ids of
        # their own, as distinct grid nodes have
        zz = by_z.get(z) or redshift(store_id=100000 + i, z=z)
        values.append(_NumericValue(zz, *T_of_z(z)))
    numeric = FakeTkNumeric(values, kx.z_exit, kx.z_exit - case.z_init)
    return TkSourceFunctions(m, FakeWavenumber(m.k, kx.z_exit), numeric, obj)


def exact_phase_of(case):
    phase, _ = xp.cached_exact_phase(case.model, case.kx, "Tk", case.model.z_sample)
    return phase


class _ClearsCache(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        xp.clear_exact_phase_cache()


# --------------------------------------------------------------------------------------------
# radiation, against zero
# --------------------------------------------------------------------------------------------


class TestRadiationAgainstZero(_ClearsCache):
    """
    At w = 1/3 the exact transfer function is ``T = 3 (sin x - x cos x)/x^3``. The test this
    replaces, ``TestRadiationValue``, scored the Liouville-Green T against review §12.4's floor,
    ``~x_init^-3``, because that representation is not exact in radiation. The exact phase has no
    floor: the stored T is the closed form to the rounding, above the junction (K) and below it
    (K_c).
    """

    @classmethod
    def setUpClass(cls):
        cls.case = const_case(1.0 / 3.0)

    def test_stored_T_is_the_closed_form(self):
        c = self.case
        t_j = exact_phase_of(c).junction.t_j
        worst = {"above": 0.0, "below": 0.0}
        for v in c.obj.values:
            x = c.model.k * c.model.c * c.model.tau_exact(v.z.z)
            T = 3.0 * (sin(x) - x * cos(x)) / x**3
            side = "above" if log1p(v.z.z) > t_j else "below"
            worst[side] = max(worst[side], fabs(v.T_WKB - T) / fabs(v.M))
        print(
            f"\n[radiation] stored T against 3(sin x - x cos x)/x^3, per envelope: above the "
            f"junction {worst['above']:.2e}, below {worst['below']:.2e} (bar {CLOSED_FORM_TOL:g})"
        )
        self.assertGreater(min(worst.values()), 0.0)
        for side, err in worst.items():
            self.assertLess(err, CLOSED_FORM_TOL, side)


# --------------------------------------------------------------------------------------------
# constant w != 1/3
# --------------------------------------------------------------------------------------------


class TestConstantW(_ClearsCache):
    """At w = 2/9 the exact T is ``compute_analytic_T``'s Bessel form, and the exact phase rate is
    ``2/(pi x (J_nu^2 + Y_nu^2)) dx/dz``: the consumer's omega has no ``c_2/x^2`` term.
    """

    W = 2.0 / 9.0

    @classmethod
    def setUpClass(cls):
        cls.case = const_case(cls.W)

    def test_stored_T_is_the_exact_solution(self):
        c = self.case
        t_j = exact_phase_of(c).junction.t_j
        worst = {"above": 0.0, "below": 0.0}
        for v in c.obj.values:
            T = compute_analytic_T(c.model.k, self.W, c.model.tau_exact(v.z.z))
            side = "above" if log1p(v.z.z) > t_j else "below"
            worst[side] = max(worst[side], fabs(v.T_WKB - T) / fabs(v.M))
        print(
            f"\n[w = 2/9] stored T against the exact solution, per envelope: above the junction "
            f"{worst['above']:.2e}, below {worst['below']:.2e} (bar {CLOSED_FORM_TOL:g})"
        )
        for side, err in worst.items():
            self.assertLess(err, CLOSED_FORM_TOL, side)

    def test_the_consumers_omega_is_the_exact_rate(self):
        c = self.case
        m = c.model
        f = consumer(
            c,
            lambda z: (
                compute_analytic_T(m.k, self.W, m.tau_exact(z)),
                compute_analytic_Tprime(m.k, self.W, m.tau_exact(z), m.Hubble(z)),
            ),
        )
        nu = 1.5 + (1.0 - 3.0 * self.W) / (1.0 + 3.0 * self.W)
        worst, worst_LG = 0.0, 0.0
        for x in np.geomspace(20.0, X_MAX, 41):
            z = m.z_of_x(float(x))
            with mpmath.workdps(40):
                xm = mpmath.mpf(float(x))
                m2 = mpmath.besselj(nu, xm) ** 2 + mpmath.bessely(nu, xm) ** 2
                rate = float(2 / (mpmath.pi * xm * m2))
            exact = rate * m.k * m.c / m.Hubble(z)
            worst = max(worst, fabs(f.omega(z) / exact - 1.0) * x * x)
            LG = sqrt(Tk_omegaEff_sq(m, m.k, z))
            worst_LG = max(worst_LG, fabs(LG / exact - 1.0) * x * x)
        print(
            f"\n[w = 2/9] consumer omega against the exact rate, x^2-weighted: {worst:.2e} "
            f"(bar {OMEGA_X2_TOL:g}); the Liouville-Green closed form {worst_LG:.2e}"
        )
        self.assertLess(worst, OMEGA_X2_TOL)
        # the control: the closed form this replaced fails the same bar by orders
        self.assertGreater(worst_LG, 100.0 * OMEGA_X2_TOL)

    def test_the_consumers_dlnM_dz_between_samples(self):
        """The consumer's d ln M/dz at the log-midpoints of the stored samples, against the exact
        one (prompt 16's Bessel-modulus formula, ``q5_controls.Reference``). It is splined as
        (1+z) d ln M/dz, nearly constant, and divided by 1+z; a spline of d ln M/dz itself, which
        goes like e^-u, is wrong by h^4/384 at a midpoint (7.3e-10 here), which Q5's fit read as
        c_2 ~ -6e-5 at w = 1/5 and 1/9 (handover prompt 22's Q5 stop, the user's option (b)).
        """
        c = self.case
        m = c.model
        f = consumer(
            c,
            lambda z: (
                compute_analytic_T(m.k, self.W, m.tau_exact(z)),
                compute_analytic_Tprime(m.k, self.W, m.tau_exact(z), m.Hubble(z)),
            ),
        )
        nu = 1.5 + (1.0 - 3.0 * self.W) / (1.0 + 3.0 * self.W)
        # from x = 20 down, as the omega test reads: the first intervals below the switch node,
        # x = 15-18, carry the not-a-knot spline's end error, up to 1.3e-10 at x = 15.4
        z_top = min(f.crossover_z, m.z_of_x(20.0))
        zs = sorted(z for z in c.zs if z <= z_top)
        worst = 0.0
        for za, zb in zip(zs, zs[1:]):
            z = ts.log_mid(za, zb)
            with mpmath.workdps(40):
                s = 1 + mpmath.mpf(z)
                x = mpmath.mpf(m.k) * m.c / (mpmath.mpf(m.H0) * m.m * s**m.m)
                J, Y = mpmath.besselj(nu, x), mpmath.bessely(nu, x)
                dJ, dY = mpmath.besselj(nu, x, 1), mpmath.bessely(nu, x, 1)
                N = J * J + Y * Y
                dxdz = m.m * x / s
                dln_omega = (1 / x + 2 * (J * dJ + Y * dY) / N) * dxdz - (m.m + 1) / s
                exact = -m.p / (2 * s) + 1.5 * (1 + m.w) / s - dln_omega / 2
                worst = max(worst, fabs(float(mpmath.mpf(f.dlnM_dz(z)) / exact - 1)))
        print(
            f"\n[w = 2/9] consumer d ln M/dz against the exact one at {len(zs) - 1} "
            f"log-midpoints: {worst:.2e} (bar {DLNM_MID_TOL:g})"
        )
        self.assertLess(worst, DLNM_MID_TOL)

    def test_one_piece_is_one_primitive_phase(self):
        """With no declared point the consumer's phase is not wrapped: it is the order-3
        ``PrimitivePhase`` of the stored phi, as before prompt 22, read for read."""
        c = self.case
        m = c.model
        f = consumer(
            c,
            lambda z: (
                compute_analytic_T(m.k, self.W, m.tau_exact(z)),
                compute_analytic_Tprime(m.k, self.W, m.tau_exact(z), m.Hubble(z)),
            ),
        )
        self.assertIsInstance(f.phase, PrimitivePhase)
        self.assertNotIsInstance(f.phase, SegmentedPrimitivePhase)
        self.assertEqual(f.phase.spline_order, 3)
        values = sorted(c.obj.values, key=lambda v: v.z.z)
        direct = PrimitivePhase(
            m.k,
            m.functions.cs_tau,
            c.z_init,
            [v.z.z for v in values],
            [v.theta_residual for v in values],
            sign=+1,
            model_functions=m.functions,
            rate=f.phase._rate,
            exact_remainder=True,
        )
        for z in [ts.log_mid(a, b) for a, b in zip(c.zs, c.zs[1:])][::5]:
            for name in ("raw_theta", "theta_mod_2pi", "theta_deriv", "phi"):
                self.assertEqual(
                    float.hex(getattr(f.phase, name)(z)),
                    float.hex(getattr(direct, name)(z)),
                    (name, z),
                )


# --------------------------------------------------------------------------------------------
# the re-match, on a background that jumps
# --------------------------------------------------------------------------------------------


class TestReMatchOnTheJumpModel(_ClearsCache):
    """
    ``JumpModel`` jumps in H and w at two declared points: one in K's band, of QCD's size, and one
    below the junction, ten times QCD's largest, where K_c's own solutions make alpha jump. The
    representation must be re-matched at each, so that T and T' are continuous and right on both
    sides; carried across unchanged it would be wrong by (1/2) dH/H (9.4e-3 here).
    """

    @classmethod
    def setUpClass(cls):
        cls.case = c = jump_case()
        m = c.model
        cls.phase = exact_phase_of(c)
        z_eval = sorted(set(c.zs) | set(m.z_points), reverse=True)
        z_eval = [z for z in z_eval if z < c.z_init]
        cls.ref = ts.reference_T(m, m.k, c.z_init, c.T0, c.Tp0, z_eval)
        cls.mids = [ts.log_mid(a, b) for a, b in zip(c.zs, c.zs[1:])]
        cls.ref_mid = ts.reference_T(
            m, m.k, c.z_init, c.T0, c.Tp0, sorted(cls.mids, reverse=True)
        )

    def _side(self, piece, reading, z_b):
        """T, T', the envelope and omega of ``piece`` at the point ``z_b``, from its reading on
        one side, as the task forms the piece above's."""
        m = self.case.model
        f = m.functions
        om, _, dlnM = TK._converted(m, reading, z_b)
        pb = piece_builder(piece)
        _, th = reduce_exactly_mod_2pi(pb.theta_exact(m.k, f.cs_tau, z_b, reading.R))
        a = pb.amplitude(m, z_b, om, f.Hubble(reading.z))
        T = a * sin(th)
        return T, T * dlnM + a * om * cos(th), a, om

    def test_a_piece_per_declared_point(self):
        c = self.case
        pieces = c.obj.pieces
        self.assertEqual(len(pieces), 1 + len(c.model.z_points))
        self.assertEqual(pieces[0].z_anchor, c.z_init)
        for piece, z_point in zip(pieces[1:], c.model.z_points):
            self.assertEqual(piece.t_anchor, log1p(z_point))
            self.assertEqual(piece.z_anchor, expm1(log1p(z_point)))
        # each value is its own piece's: in (t_bottom, t_top], the lowest piece's bottom being
        # the lowest sample itself
        for v in c.obj.values:
            p = pieces[v.piece_index]
            u = log1p(v.z.z)
            last = v.piece_index == len(pieces) - 1
            self.assertTrue(
                (p.t_bottom <= u if last else p.t_bottom < u) and u <= p.t_top, v.z.z
            )

    def test_T_and_Tprime_are_continuous_and_right_on_both_sides(self):
        c = self.case
        sigma = self.phase.standoff
        worst_T, worst_Tp, worst_ref = 0.0, 0.0, 0.0
        for above, below in zip(c.obj.pieces[:-1], c.obj.pieces[1:]):
            u = above.t_bottom
            z_b = expm1(u)
            T_hi, Tp_hi, a_hi, om_hi = self._side(
                above, self.phase.read_t(u + sigma, "hi"), z_b
            )
            T_lo, Tp_lo, a_lo, om_lo = self._side(
                below, self.phase.read_t(u - sigma, "lo"), z_b
            )
            env = fabs(a_hi)
            worst_T = max(worst_T, fabs(T_hi - T_lo) / env)
            worst_Tp = max(worst_Tp, fabs(Tp_hi - Tp_lo) / (env * om_hi))
            # each side against the reference at the point
            z_ref = min(self.ref, key=lambda z: fabs(z - z_b))
            self.assertLess(fabs(z_ref / z_b - 1.0), 1.0e-14)
            T_ref, Tp_ref = self.ref[z_ref]
            for T, Tp, a, om in (
                (T_hi, Tp_hi, a_hi, om_hi),
                (T_lo, Tp_lo, a_lo, om_lo),
            ):
                worst_ref = max(
                    worst_ref,
                    fabs(T - T_ref) / fabs(a),
                    fabs(Tp - Tp_ref) / fabs(a * om),
                )
        print(
            f"\n[re-match] at the {len(c.obj.pieces) - 1} points: |T_hi - T_lo|/env "
            f"{worst_T:.2e}, |T'_hi - T'_lo|/(env omega) {worst_Tp:.2e} (bar "
            f"{CONTINUITY_TOL:g}); each side against the reference {worst_ref:.2e} (bar "
            f"{JUMP_TOL:g})"
        )
        self.assertLess(worst_T, CONTINUITY_TOL)
        self.assertLess(worst_Tp, CONTINUITY_TOL)
        self.assertLess(worst_ref, JUMP_TOL)

    def test_stored_T_against_the_reference(self):
        c = self.case
        m = c.model
        p0 = piece_builder(c.obj.pieces[0])
        worst, worst_carried = 0.0, 0.0
        for v in c.obj.values:
            T, Tp = self.ref[v.z.z]
            worst = max(
                worst,
                fabs(v.T_WKB - T) / fabs(v.M),
                fabs(stored_Tprime(v) - Tp) / fabs(v.M * v.omega),
            )
            # the control: piece 0 carried across every point, as with no re-match
            r = self.phase.read(v.z.z)
            M0 = p0.amplitude(m, v.z.z, r.omega, m.Hubble(v.z.z))
            _, th0 = reduce_exactly_mod_2pi(
                p0.theta_exact(m.k, m.functions.cs_tau, v.z.z, r.R)
            )
            worst_carried = max(worst_carried, fabs(M0 * sin(th0) - T) / fabs(v.M))
        print(
            f"\n[re-match] stored T and T' against the reference: {worst:.2e} (bar "
            f"{JUMP_TOL:g}); piece 0 carried across the points instead {worst_carried:.2e}"
        )
        self.assertLess(worst, JUMP_TOL)
        self.assertGreater(worst_carried, 1.0e5 * JUMP_TOL)

    def test_the_consumer_across_the_points(self):
        c = self.case
        m = c.model
        f = consumer(
            c,
            lambda z: (
                compute_analytic_T(m.k, c.w, c.tau(z)),
                compute_analytic_Tprime(m.k, c.w, c.tau(z), m.Hubble(z)),
            ),
        )
        edges = sorted(log1p(z) for z in m.z_points)
        self.assertEqual(f.break_points, tuple(edges))
        self.assertIsInstance(f.phase, SegmentedPrimitivePhase)
        k_band_point = max(edges)
        worst = {}
        for z in self.mids:
            if z > f.crossover_z:
                continue
            T, Tp = self.ref_mid[z]
            env = fabs(f.M(z))
            key = "above" if log1p(z) > k_band_point else "below"
            e = max(
                fabs(f.T_WKB(z) - T) / env,
                fabs(f.dT_WKB_dz(z) - Tp) / (env * f.omega(z)),
            )
            worst[key] = max(worst.get(key, 0.0), e)
        # at a point: each side is its own piece's, and a read without a side is refused
        for u in edges:
            z_b = expm1(u)
            T_ref, _ = self.ref[min(self.ref, key=lambda z: fabs(z - z_b))]
            for side in ("hi", "lo"):
                self.assertLess(
                    fabs(f.T_WKB(z_b, side=side) - T_ref) / fabs(f.M(z_b, side=side)),
                    CONSUMER_RIPPLE_TOL,
                )
            with self.assertRaisesRegex(ValueError, "side"):
                f.T_WKB(z_b)
        print(
            f"\n[re-match] consumer between samples against the reference: below the K-band "
            f"point {worst['below']:.2e} (bar {CONSUMER_TOL:g}); above it {worst['above']:.2e} "
            f"(bar {CONSUMER_RIPPLE_TOL:g}, the accepted ripple)"
        )
        self.assertLess(worst["below"], CONSUMER_TOL)
        self.assertLess(worst["above"], CONSUMER_RIPPLE_TOL)


# --------------------------------------------------------------------------------------------
# the re-match where nothing jumps
# --------------------------------------------------------------------------------------------


class TestNullPoints(_ClearsCache):
    """A declared point where the background is continuous: the re-match gives back the piece
    above's B and delta, carried to the point, to the rounding; and T is unchanged."""

    W = 2.0 / 9.0

    def test_B_and_delta_are_unchanged(self):
        base = ts.const_w_model(self.W)
        z_points = [base.z_of_x(40.0), base.z_of_x(300.0)]
        c = const_case(self.W, z_points=z_points)
        plain = const_case(self.W)
        m = c.model
        phase = exact_phase_of(c)
        self.assertEqual(len(c.obj.pieces), 3)
        worst_B, worst_d = 0.0, 0.0
        for a, b in zip(c.obj.pieces[:-1], c.obj.pieces[1:]):
            z_b = b.z_anchor
            B_equiv = (
                a.B
                * sqrt(a.H_anchor / m.Hubble(z_b))
                * exp(m.functions.friction_F.delta(a.z_anchor, z_b))
            )
            R = phase.read_t(b.t_anchor - phase.standoff, "lo").R
            _, theta_above = reduce_exactly_mod_2pi(
                piece_builder(a).theta_exact(m.k, m.functions.cs_tau, z_b, R)
            )
            worst_B = max(worst_B, fabs(b.B / B_equiv - 1.0))
            worst_d = max(worst_d, _cyclic(b.delta, theta_above))
        worst_T = max(
            fabs(v.T_WKB - w.T_WKB) / fabs(w.M)
            for v, w in zip(c.obj.values, plain.obj.values)
        )
        print(
            f"\n[null points] |B_j/B_equiv - 1| {worst_B:.2e}, |wrap(delta_j - Theta_above)| "
            f"{worst_d:.2e} rad (bar {NULL_POINT_TOL:g}); T against the same model with no "
            f"point declared {worst_T:.2e} (bar {NULL_POINT_T_TOL:g})"
        )
        self.assertLess(worst_B, NULL_POINT_TOL)
        self.assertLess(worst_d, NULL_POINT_TOL)
        self.assertLess(worst_T, NULL_POINT_T_TOL)


# --------------------------------------------------------------------------------------------
# phi is formed exactly
# --------------------------------------------------------------------------------------------


class TestPhiIsExact(_ClearsCache):
    """
    ``Theta`` rebuilt from the stored ``phi`` and the exact leading term,
    ``-k cs_tau.delta(z_init, z) + phi``, reduced exactly, is the stored ``Theta_j`` that
    ``exact_leading_phase`` formed, to three roundings: ``phi`` is ``c_j + delta_j - R_a + R``
    formed from small terms, never the float difference of two numbers of size ``k x``
    (``[02-consumer-phi-below-the-storage-granularity]``).
    """

    def _worst(self, case):
        m = case.model
        worst = 0.0
        for v in case.obj.values:
            theta = exact_leading_phase(
                m.k,
                m.functions.cs_tau,
                case.z_init,
                v.z.z,
                sign=-1,
                small_terms=(v.theta_residual,),
            )
            _, rebuilt = reduce_exactly_mod_2pi(theta)
            worst = max(worst, _cyclic(rebuilt, v.theta_mod_2pi) / ULP_TWO_PI)
        return worst

    def test_on_one_piece_and_on_three(self):
        one = self._worst(const_case(2.0 / 9.0))
        three = self._worst(jump_case())
        print(
            f"\n[phi exact] Theta from phi and the exact leading term against the stored "
            f"Theta_j: one piece {one:.2f}, three pieces {three:.2f} ulp(2pi) (bar "
            f"{PHI_EXACT_ULPS:g})"
        )
        self.assertLessEqual(one, PHI_EXACT_ULPS)
        self.assertLessEqual(three, PHI_EXACT_ULPS)


# --------------------------------------------------------------------------------------------
# the matching formula and what store() records
# --------------------------------------------------------------------------------------------


class TestStoreAlgebra(_ClearsCache):
    """
    Piece 0's ``(B, delta)`` is production's matching formula with the exact omega:
    ``delta = atan2(raw_cos, raw_sin)`` makes ``sgn(B sin delta) = sgn(T_init)``, so ``B > 0``
    reproduces the initial data (review §8.1). ``store()`` records piece 0's B as ``sin_coeff``,
    and ``cos_coeff = 0``.
    """

    W = 2.0 / 9.0

    @classmethod
    def setUpClass(cls):
        cls.case = const_case(cls.W)

    def test_the_initial_data_are_reproduced(self):
        c = self.case
        m = c.model
        r = exact_phase_of(c).read(c.z_init)
        rng = np.random.default_rng(20261215)
        cases = [(c.T0, c.Tp0), (-c.T0, -c.Tp0), (0.0, c.Tp0), (c.T0, 0.0)] + [
            (c.T0 * float(rng.uniform(-10, 10)), c.Tp0 * float(rng.uniform(-10, 10)))
            for _ in range(40)
        ]
        s = 1.0 + c.z_init
        dlnM = (
            -m.functions.epsilon(c.z_init) / (2.0 * s)
            - 0.5 * r.dln_omega_dz
            + 1.5 * (1.0 + m.functions.wPerturbations(c.z_init)) / s
        )
        worst = 0.0
        for T, Tp in cases:
            B, delta = TK._match(m, c.z_init, r.omega, r.dln_omega_dz, T, Tp)
            self.assertGreater(B, 0.0)
            M = B / sqrt(r.omega)
            T_back = M * sin(delta)
            Tp_back = M * (dlnM * sin(delta) + r.omega * cos(delta))
            worst = max(worst, fabs(T_back - T) / M, fabs(Tp_back - Tp) / (M * r.omega))
        print(f"\n[store algebra] (T, T') reproduced at z_init to {worst:.2e}")
        self.assertLess(worst, 1.0e-14)

    def test_store_records_sin_coeff_and_the_pieces(self):
        c = self.case
        p0 = c.obj.pieces[0]
        self.assertEqual(c.obj.cos_coeff, 0.0)
        self.assertEqual(c.obj.sin_coeff, p0.B)
        self.assertGreater(c.obj.sin_coeff, 0.0)
        for v in c.obj.values:
            self.assertEqual(v.sin_coeff, p0.B)
            self.assertEqual(v.cos_coeff, 0.0)
            self.assertEqual(v.piece_index, 0)


class TestPayloadAndAttributeContract(_ClearsCache):
    @classmethod
    def setUpClass(cls):
        cls.case = jump_case()

    def _assert_empty(self, data):
        self.assertIsInstance(data, IntegrationData)
        for field in data._fields:
            self.assertIsNone(getattr(data, field), msg=field)

    def test_the_settings_are_the_adapters(self):
        self.assertEqual(self.case.obj.exact_phase_settings, xp.exact_phase_settings())

    def test_stage_and_friction_data(self):
        obj = self.case.obj
        self._assert_empty(obj.friction_data)
        self.assertEqual(obj.stage_2_data.compute_steps, len(self.case.zs))
        self.assertGreater(obj.stage_1_data.compute_steps, 0)
        self.assertEqual(obj.phase_solver.label, TK.TK_PHASE_SOLVER_LABEL)
        self.assertEqual(obj.friction_solver.label, TK.TK_PHASE_SOLVER_LABEL)

    def test_values_carry_the_friction_from_the_table(self):
        c = self.case
        F = c.model.functions.friction_F
        for v in c.obj.values:
            self.assertEqual(v.friction, F.delta(c.z_init, v.z.z))

    def test_the_remainder_is_in_range_and_the_values_are_complete(self):
        for v in self.case.obj.values:
            self.assertGreater(v.theta_mod_2pi, -TWO_PI)
            self.assertLessEqual(v.theta_mod_2pi, 0.0)
            for name in ("M", "dlnM_dz", "omega", "theta_residual", "piece_index"):
                self.assertIsNotNone(getattr(v, name), name)
            self.assertGreater(v.omega, 0.0)

    def test_the_pieces_carry_their_end_samples(self):
        pieces = self.case.obj.pieces
        for above, below in zip(pieces[:-1], pieces[1:]):
            self.assertIsNotNone(above.bottom_end)
            self.assertIsNotNone(below.top_end)
            self.assertLess(below.top_end["t"], above.t_bottom)
            self.assertGreater(above.bottom_end["t"], above.t_bottom)
            for end in (above.bottom_end, below.top_end):
                self.assertEqual(set(end), {"t", "M", "dlnM_dz", "phi", "omega"})
        self.assertIsNone(pieces[0].top_end)
        self.assertIsNone(pieces[-1].bottom_end)

    def test_the_friction_data_columns_are_nullable(self):
        columns = {
            column.name: column
            for column in sqla_TkWKBIntegration_factory.register()["columns"]
        }
        names = [
            name
            for name in columns
            if name.startswith("friction_") and not name.endswith("_solver_serial")
        ]
        self.assertGreater(len(names), 0)
        for name in names:
            self.assertTrue(columns[name].nullable, name)


# --------------------------------------------------------------------------------------------
# the store round trip (Q9)
# --------------------------------------------------------------------------------------------


class TestStoreRoundTrip(_ClearsCache):
    """
    A T on the jump model, pieces and end samples included, written through the factory's
    ``store()`` into a real store's shard (``StoreFixtures.real_store_fixtures``) and read back by
    ``build()``, gives a ``TkSourceFunctions`` identical in ``float.hex`` to the one built from the
    object in memory. A lookup at other adapter settings misses: they are the key.
    """

    FIELDS = (
        "theta_mod_2pi",
        "theta_residual",
        "M",
        "dlnM_dz",
        "omega",
        "T_WKB",
        "friction",
        "H_ratio",
    )
    PIECE_FIELDS = (
        "t_top",
        "z_top",
        "t_bottom",
        "z_bottom",
        "t_anchor",
        "z_anchor",
        "B",
        "delta",
        "c",
        "R_anchor",
        "H_anchor",
    )

    @classmethod
    def setUpClass(cls):
        m = ts.JumpModel()
        w, p, A = m.branches[-1]

        def tau(z):
            return 1.0 / (A * (p - 1.0) * (1.0 + z) ** (p - 1.0))

        kx = ts.Exit(m)
        # z_init as main.py derives it from the parent's stop point, so that the factory's
        # parent check holds bit for bit
        stop_dz = kx.z_exit - m.z_of_x(X_INIT)
        z_init = kx.z_exit - stop_dz
        T0 = compute_analytic_T(m.k, w, tau(z_init))
        Tp0 = compute_analytic_Tprime(m.k, w, tau(z_init), m.Hubble(z_init))
        zs = ts.samples_below(m, z_init, 400.0)
        cls.case = SimpleNamespace(
            model=m, w=w, tau=tau, kx=kx, z_init=z_init, T0=T0, Tp0=Tp0, zs=zs
        )
        cls.stop_dz = stop_dz

    def _rows(self):
        c = self.case
        replicated = {
            "version": [{"serial": 1, "label": "p22-round-trip"}],
            "redshift": [
                {"serial": i + 1, "z": z, "source": True, "response": True}
                for i, z in enumerate(c.zs)
            ],
            "IntegrationSolver": [
                {"serial": 1, "label": TK.TK_PHASE_SOLVER_LABEL, "stepping": 0}
            ],
            "wavenumber": [
                {
                    "serial": 1,
                    "k_inv_Mpc": c.kx.k.k_inv_Mpc,
                    "source": True,
                    "response": True,
                }
            ],
            "wavenumber_exit_time": [
                {"serial": c.kx.store_id, "wavenumber_serial": 1, "z_exit": c.kx.z_exit}
            ],
        }
        sharded = {
            0: {
                "TkNumericIntegration": [
                    {
                        "serial": 1,
                        "version": 1,
                        "label": "tknum",
                        "wavenumber_exit_serial": c.kx.store_id,
                        "model_serial": 1,
                        "break_point_kind": TkNumericIntegration.BREAK_POINT_KIND,
                        "solver_serial": 1,
                        "stop_deltaz_subh": self.stop_dz,
                        "stop_T": c.T0,
                        "stop_Tprime": c.Tp0,
                        "validated": True,
                    }
                ]
            }
        }
        return fill_required(replicated), {0: fill_required(sharded[0])}

    def _open(self, path):
        metadata = sqla.MetaData()
        built = build_schema(metadata, _factories)
        engine = sqla.create_engine(f"sqlite:///{path}", future=True)

        def inserter(name):
            def insert(conn, data):
                row = dict(data)
                record = built.records[name]
                if record.get("use_timestamp", False):
                    row.setdefault("timestamp", None)
                if record.get("use_version", False):
                    row.setdefault("version", 1)
                return conn.execute(sqla.insert(built.tables[name]), row).lastrowid

            return insert

        inserters = {name: inserter(name) for name in built.tables}
        return engine, built.tables, inserters

    def _build(self, conn, tables, inserters):
        c = self.case
        F = sqla_TkWKBIntegration_factory
        payload = {
            "solver_labels": ts.Labels(),
            "model": ts.Proxy(c.model, store_id=1),
            "k": c.kx,
            "z_sample": ts.redshifts(c.zs),
            "tags": [],
            "numeric_serial": 1,
            "z_init": c.z_init,
            "T_init": c.T0,
            "Tprime_init": c.Tp0,
        }
        table = tables["TkWKBIntegration"]
        return F.build(
            payload, conn, table, inserters["TkWKBIntegration"], tables, inserters
        )

    def test_a_round_trip_is_identical_and_other_settings_miss(self):
        c = self.case
        F = sqla_TkWKBIntegration_factory
        replicated, sharded = self._rows()
        with tempfile.TemporaryDirectory() as directory:
            store = build_real_store(
                Path(directory), replicated=replicated, sharded=sharded
            )
            path = store.shard_files[0]

            engine, tables, inserters = self._open(path)
            try:
                with engine.begin() as conn:
                    obj = self._build(conn, tables, inserters)
                    self.assertFalse(obj.available)
                    proxy = obj._model_proxy
                    obj._compute_ref = lambda: TK.Tk_WKB_payload(
                        proxy, c.kx, c.z_init, c.T0, c.Tp0, obj._z_sample
                    )
                    with mock.patch.object(TK, "ray", ts.FakeRay):
                        self.assertIs(obj.store(), True)
                    table = tables["TkWKBIntegration"]
                    F.store(
                        obj,
                        conn,
                        table,
                        inserters["TkWKBIntegration"],
                        tables,
                        inserters,
                    )
                    F.validate(obj, conn, table, tables)
            finally:
                engine.dispose()

            # a fresh engine on the file: what was written, read back
            engine, tables, inserters = self._open(path)
            try:
                with engine.begin() as conn:
                    back = self._build(conn, tables, inserters)
                    with mock.patch.object(xp, "KC_DEGREE", xp.KC_DEGREE + 1):
                        other = self._build(conn, tables, inserters)
            finally:
                engine.dispose()

        self.assertTrue(back.available)
        self.assertFalse(other.available)
        self.assertGreater(len(obj.pieces), 1)

        mismatches = []

        def same(label, a, b):
            if float.hex(float(a)) != float.hex(float(b)):
                mismatches.append(label)

        readings = 0
        by_z = {v.z.z: v for v in back.values}
        self.assertEqual(len(by_z), len(obj.values))
        for v in obj.values:
            w = by_z[v.z.z]
            self.assertEqual(
                (v.theta_div_2pi, v.piece_index), (w.theta_div_2pi, w.piece_index)
            )
            for name in self.FIELDS:
                same(f"value {name} at z={v.z.z!r}", getattr(v, name), getattr(w, name))
                readings += 1
        self.assertEqual(len(obj.pieces), len(back.pieces))
        for p, q in zip(obj.pieces, back.pieces):
            self.assertEqual(p.index, q.index)
            for name in self.PIECE_FIELDS:
                same(f"piece {p.index} {name}", getattr(p, name), getattr(q, name))
                readings += 1
            for end in ("top_end", "bottom_end"):
                a, b = getattr(p, end), getattr(q, end)
                self.assertEqual(a is None, b is None)
                if a is not None:
                    self.assertEqual(set(a), set(b))
                    for key in a:
                        same(f"piece {p.index} {end} {key}", a[key], b[key])
                        readings += 1

        def T_of_z(z):
            return (
                compute_analytic_T(c.model.k, c.w, c.tau(z)),
                compute_analytic_Tprime(c.model.k, c.w, c.tau(z), c.model.Hubble(z)),
            )

        case = SimpleNamespace(**vars(c), obj=obj)
        f_mem = consumer(case, T_of_z)
        f_back = consumer(case, T_of_z, obj=back)
        zs = [z for z in c.zs if z <= f_mem.crossover_z]
        points = zs + [ts.log_mid(a, b) for a, b in zip(zs, zs[1:])]
        for z in points:
            for name in ("T_WKB", "dT_WKB_dz", "M", "dlnM_dz", "omega"):
                same(
                    f"{name}({z!r})", getattr(f_mem, name)(z), getattr(f_back, name)(z)
                )
                readings += 1
            same(
                f"theta_mod_2pi({z!r})",
                f_mem.phase.theta_mod_2pi(z),
                f_back.phase.theta_mod_2pi(z),
            )
            readings += 1
        print(
            f"\n[round trip] {len(obj.values)} values, {len(obj.pieces)} pieces through a real "
            f"store's shard: {readings} float.hex readings, {len(mismatches)} differ; a lookup "
            f"at another K_c degree misses"
        )
        self.assertEqual(mismatches, [])


# --------------------------------------------------------------------------------------------
# refusals (Q8)
# --------------------------------------------------------------------------------------------


class TestRefusals(unittest.TestCase):
    """Each of the adapter's refusals reaches the caller through ``store()``, with the note naming
    the store id, k and the sector, and nothing is stored or cached (design §2, P3)."""

    def setUp(self):
        xp.clear_exact_phase_cache()
        self.model = ts.const_w_model(2.0 / 9.0)
        self.z_init = self.model.z_of_x(X_INIT)
        T0, Tp0 = _initial(self.model, 2.0 / 9.0, self.z_init)
        zs = ts.samples_below(self.model, self.z_init, 100.0)
        self.obj, self.kx = ts.prepare_T(
            self.model, self.z_init, T0, Tp0, zs, store_id=11
        )

    def tearDown(self):
        xp.clear_exact_phase_cache()

    def refuses(self, reason):
        with mock.patch.object(TK, "ray", ts.FakeRay):
            with self.assertRaises(KummerSolveError) as cm:
                self.obj.store()
        e = cm.exception
        self.assertEqual(e.reason, reason)
        notes = " ".join(getattr(e, "__notes__", []))
        self.assertIn(f"k = {self.kx.k.k_inv_Mpc:.8g}/Mpc", notes)
        self.assertIn("sector Tk", notes)
        self.assertIn("store id 11", notes)
        self.assertEqual(xp.exact_phase_cache_size(), 0)
        for name in ("values", "pieces", "exact_phase_settings"):
            with self.assertRaises(RuntimeError, msg=name):
                getattr(self.obj, name)

    def test_max_depth(self):
        with mock.patch.object(xp, "KC_TOL", 1.0e-30):
            self.refuses(KummerSolveError.MAX_DEPTH)

    def test_strict_test(self):
        with mock.patch.object(kcol, "STRICT_COND", 1.0):
            self.refuses(KummerSolveError.STRICT_TEST)

    def test_step_cap(self):
        with mock.patch.dict(kivp.integrate_kummer.__kwdefaults__, {"step_cap": 3}):
            self.refuses(KummerSolveError.STEP_CAP)

    def test_radau_failed(self):
        # as the adapter's own test: q_rest not finite above a t in K's band
        t_j = log1p(self.kx.z_exit_subh_e5)
        t_bad = t_j + 0.25 * (log1p(self.kx.z_exit_subh_e2) - t_j)
        original = xp.SectorProblem.q_rest

        def q_rest(problem, t):
            return float("nan") if t > t_bad else original(problem, t)

        with mock.patch.object(xp.SectorProblem, "q_rest", q_rest):
            self.refuses(KummerSolveError.RADAU_FAILED)


# --------------------------------------------------------------------------------------------
# the pieces follow the cosmology's declaration
# --------------------------------------------------------------------------------------------


class TestDeclarationDriven(_ClearsCache):
    W = 2.0 / 9.0

    def test_no_declaration_gives_one_piece(self):
        base = ts.const_w_model(self.W)
        c = const_case(self.W, z_points=[base.z_of_x(40.0)], declare=False)
        self.assertEqual(len(c.obj.pieces), 1)
        self.assertTrue(all(v.piece_index == 0 for v in c.obj.values))

    def test_changing_the_declaration_changes_the_pieces(self):
        base = ts.const_w_model(self.W)
        one = [base.z_of_x(40.0)]
        two = [base.z_of_x(40.0), base.z_of_x(300.0)]
        for z_points in (one, two):
            c = const_case(self.W, z_points=z_points)
            self.assertEqual(
                [p.t_anchor for p in c.obj.pieces[1:]],
                sorted((log1p(z) for z in z_points), reverse=True),
            )
        # a point above the anchor or below the lowest sample makes no piece
        outside = [base.z_of_x(5.0), base.z_of_x(5000.0)]
        c = const_case(self.W, z_points=outside)
        self.assertEqual(len(c.obj.pieces), 1)


# --------------------------------------------------------------------------------------------
# source hygiene
# --------------------------------------------------------------------------------------------


class TestSourceHygiene(unittest.TestCase):
    """The producer reads the exact phase; the residual table, the friction ODE, the sign fix and
    the rebase are gone from it (the last three since prompt 07 of ``prompts/GkTk-remedial``).
    """

    def test_tk_wkb_integration_greps(self):
        source = (REPO_ROOT / "ComputeTargets/TkWKBIntegration.py").read_text()
        for pattern in (
            "WKB_phase_function(",
            "cached_phase_residual(",
            ".rho_gauss_order",
            "friction=True",
            "friction_RHS",
            "sgn_sin_deltaTheta",
            "shift_theta_sample",
            "FRICTION_INDEX",
            "RHS_timer",
            "NumericIntegrationSupervisor",
        ):
            self.assertNotIn(pattern, source, msg=pattern)
        self.assertIn("cached_exact_phase(", source)
        self.assertIn("reduce_exactly_mod_2pi", source)
        self.assertIn("exact_leading_phase", source)

    def test_the_retired_ode_lives_in_the_test_that_retires_it(self):
        source = (
            REPO_ROOT / "ComputeTargets/tests/test_background_cs_tau_friction.py"
        ).read_text()
        self.assertIn("def _friction_RHS(", source)
        self.assertIn("_FRICTION_INDEX", source)


# --------------------------------------------------------------------------------------------
# the sample checks
# --------------------------------------------------------------------------------------------


class TestASampleNearReEntryIsAValueError(unittest.TestCase):
    """A sample within three e-folds of re-entry is refused with ``ValueError`` naming k. The
    message once formatted the ``wavenumber`` object itself, which has no ``__format__``, so the
    refusal arrived as ``TypeError`` (prompt 23's ``g-exact-phase/issues.md`` item 4).
    """

    def test_the_refusal(self):
        m = ts.const_w_model(2.0 / 9.0)
        kx = ts.Exit(m)
        z_init = m.z_of_x(X_INIT)
        T0, Tp0 = _initial(m, 2.0 / 9.0, z_init)
        z_bad = 2.0 * kx.z_exit_subh_e3 + 1.0
        with self.assertRaises(ValueError) as cm:
            ts.prepare_T(m, z_init, T0, Tp0, [z_bad])
        self.assertIn(f"k={kx.k.k_inv_Mpc:.5g}/Mpc", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
