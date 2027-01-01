"""
Tests for the Green's function on the exact phase (``handover`` prompt 23 §2.9):
``GkWKBIntegration``'s task body ``Gk_WKB_payload``, its shipped ``store()``, and
``GkSourcePolicyData``'s functions on what it stores.

**What changed, and why these tests were rewritten.** Until handover prompt 23 this module tested
the residual path of ``prompts/GkTk-remedial`` prompt 06: ``theta = -[k tau.delta + rho.delta]``
from ``WKB_phase_function`` and the per-k residual table ``rho``. Prompt 23 builds G on the exact
non-oscillatory phase instead (``ComputeTargets/exact_phase.py``;
``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2), as prompt 22 built T: piece 0 matched to
``(G_init, G'_init)`` with production's formula and the exact omega, and a re-match at every
declared point below the anchor. The old classes went as follows:

- ``TestRadiationControl`` (``rho_G = 0`` and the table's phase at 1e7 and 1e9 rad): the table is
  gone; ``TestRadiationAgainstZero`` replaces it, against the exact G.
- ``TestRealBackground`` (the residual phase against prompt 01's references): its subject, rho, is
  gone. G on the real backgrounds is the prompt's reproduction of Part 4
  (``docs/handover/g-exact-phase``), a record.
- ``TestOffGridAnchor``: an off-node anchor is every seeded case here (``z_init`` is the numeric
  stop, never a node); its ``residual_node_range`` half moved with that function to
  ``test_source_grid_density``.
- ``TestStoreAlgebra``: rewritten on ``_match``, with the exact omega.
- ``TestCrossObjectConsistency`` (cycle counts of the rho phase across sources): rewritten as
  ``TestTheConsumerInZSource``, which scores the consumer built across sources by production's
  own assembly and ``GkSourcePolicyData`` (and, until the cycle-count rectifier was removed after
  handover prompt 23, its unwrap against the rectifier).
- ``TestPayloadContract``: rewritten on the exact phase (the ``Tk`` refusal and the
  ``initial_data_only`` case belonged to ``WKB_phase_function``).
- ``TestCost``: removed. A wall-clock assertion with a margin near one; the cost is the prompt's
  Q10 record.
- ``TestApplyPhaseOffset``: removed here; ``apply_phase_offset`` is no longer called by a
  producer, and ``test_gk_source_primitive_phase`` still exercises it.
- ``TestSourceHygiene``: rewritten, with ``TestRhoIsGone`` (Q11).

**The stand-ins** are ``gk_exact_phase_standin``'s: prompt 21's constant-w background in the G
sector, prompt 22's discontinuous ``JumpModel`` with G's wavenumber and a tight numerical
reference (``reference_G``: DOP853 at ``rtol`` 1e-13, split at each point with G and G'
continuous), and ``run_G``/``g_functions``, which drive the shipped ``store()`` and production's
consumer. No Ray, no store.

**Thresholds** are the measured worst with a margin, at least ten times the reference's own
error; each one's basis is in a comment at the constant.
"""

import ast
import contextlib
import io
import unittest
from math import cos, fabs, log1p, sin, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mpmath
import numpy as np
from scipy.interpolate import make_interp_spline

from Collocation import kummer_collocation as kcol
from Collocation import kummer_ivp as kivp
from Collocation.problem import KummerSolveError
from ComputeTargets import exact_phase as xp
from ComputeTargets.BackgroundModel import (
    CS_TAU_GAUSS_ORDER,
    FRICTION_F_GAUSS_ORDER,
    TAU_GAUSS_ORDER,
    TablePrimitive,
    _cosmology_break_points,
    _cs_over_Hubble,
    _friction_integrand,
)
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.analytic_Tk import compute_analytic_T, compute_analytic_Tprime
from ComputeTargets.exact_phase_solver import EXACT_PHASE_SOLVER_LABEL
from ComputeTargets.primitive_phase import exact_leading_phase, reduce_exactly_mod_2pi
from ComputeTargets.tests import gk_exact_phase_standin as gs
from ComputeTargets.tests import tk_exact_phase_standin as ts
from ComputeTargets.tests.wkb_reference import (
    LambdaCDMModel,
    QCDModel,
    RadiationModel,
)
from ComputeTargets.tests.test_tk_source_functions import (
    FakeTkNumeric,
    FakeWavenumber,
)
from CosmologyConcepts import redshift
from LiouvilleGreen.constants import TWO_PI
from Quadrature.integration_metadata import IntegrationData

GK = gs.GK_MODULE
TK = ts.TK_MODULE
REPO_ROOT = Path(__file__).parents[2]

#: pure-WKB sources start where main.py starts them, below sqrt(z_e3 z_e4): x >= 25 is below it
#: on every stand-in here (x(e3) is 20 at w = 1/3, 24 at w = 2/9); seeded objects start at the
#: numeric stop, just below z_e3, from a source above it at X_SEEDED_SOURCE
X_PURE = 40.0
X_SEEDED_SOURCE = 10.0
X_SEEDED_INIT = 26.0
X_MAX = 1000.0

#: radiation and constant w: stored G against the exact constant-w G (analytic_Gk, scipy's
#: Bessel functions), per unit amplitude, above and below the junction, seeded and pure WKB.
#: Measured 2.5e-14 above and 2.3e-13 below at w = 1/3 (pure WKB; seeded 3.3e-14 and 2.5e-13),
#: and 3.2e-13 (pure WKB) and 2.9e-13 (seeded) at w = 2/9. The closed form's own error is that of scipy's jv/yv products, ~1e-13 at these x
#: (prompt 22 measured 8.7e-14 for T's); the bar is ten times that.
CLOSED_FORM_TOL = 1.0e-12

#: the consumer's phase rate in z_source against the exact one, weighted by x_s^2: at fixed
#: z_response the exact G is M(x_R) M(x_s) sin(phi(x_R) - phi(x_s)) up to smooth factors, so its
#: phase rate is the Bessel modulus's, |d phi/dz_s| = 2/(pi x_s (J^2 + Y^2)) |dx_s/dz_s|
#: (mpmath, 40 digits, exact to far below this). The Liouville-Green closed form misses by
#: c_2/x^2 at leading order, O(0.1) here; the exact phase's consumer carries only its phi
#: spline's h^4 error: measured 2.9e-9 (at x_s = 562); the bar is ten times that.
RATE_X2_TOL = 3.0e-8

#: the jump model: stored G per unit amplitude against the tight reference at every sample.
#: Measured 4.3e-12. The reference's own error is ~1.5e-12 (rtol 1e-13 against 1e-14, prompt 22's
#: measurement on the same model), so the bar is twenty times that.
JUMP_TOL = 3.0e-11

#: G and G' on the two sides of a re-match, each formed by its own piece at the point: the same
#: numbers up to two exactly reduced phases and the matching formula's square roots (T: 3.7e-16
#: and 1.4e-14 relative, prompt 22). Measured for G: 2.3e-16 and 1.9e-14.
CONTINUITY_TOL = 1.0e-13

#: a declared point where nothing jumps: the re-match gives back B and delta, and G is unchanged
#: (prompt 22's bars for T, whose measured worst was 1.6e-12, 5.1e-13 rad and 4.8e-12). Measured
#: for G: 9.6e-13, 8.3e-13 rad and 3.2e-12.
NULL_POINT_TOL = 1.0e-11
NULL_POINT_G_TOL = 3.0e-11

#: Theta rebuilt from the stored phi and the exact leading term against the stored Theta_j, in
#: ulp(2pi): one rounding of phi, one of c_j, one of the stored remainder. A phi formed as the
#: float difference of two numbers of size k tau is wrong by ~ulp(k tau), ~1e-13 rad at
#: x = 1000, a hundred ulp(2pi). Measured 1.00 on one piece and on three.
PHI_EXACT_ULPS = 4.0

#: the consumer in z_source on the jump model, per unit amplitude, at the log-midpoints between
#: sources. Where no declared point lies between z_response and the source, the consumer's splines
#: of ln A and phi are smooth, and carry their h^4 error. Where one does, each source's amplitude
#: and phase at z_response carry the 2 Theta(u) ripple of the re-match, which splines in z_source
#: alias ([19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]); the
#: stand-in's lower point jumps H by 2e-2, ten times QCD's largest (1/2) dH/H, so its ripple is
#: ten times QCD's. The splines are not split at the points (Q4), so the ripple also reaches the
#: one-piece sources beside a point, decaying by 2 - sqrt(3) per interval in z_source: it falls
#: below the splines' own error CONSUMER_FAR_INTERVALS intervals away. Measured on the scored
#: intervals: 1.95e-11 far from a point (bar ten times that), 1.81e-2 at or near one (bar 2.8
#: times: the ripple is the jump's, accepted by the design).
CONSUMER_SMOOTH_TOL = 2.0e-10
CONSUMER_RIPPLE_TOL = 5.0e-2
CONSUMER_FAR_INTERVALS = 15

#: the logarithm's spline (Q12 in miniature): on ConstWModel at w = 2/9 each amplitude is near a
#: power of 1 + z, and the consumer splines its logarithm. G's amplitude in z_source and T's M in
#: z, read by their consumers at the samples' log-midpoints, against the producer's own exact
#: amplitude there; the amplitude's own spline is scored beside it and must fail the bar (it
#: carries h^4 p^4/384 relative). Measured: G 5.8e-13 with ln A, 1.0e-8 with A; T 1.7e-11 with
#: ln M, 1.05e-8 with M. The bar is 58 times the worst logarithm's and ten times below each
#: amplitude's own.
LOG_SPLINE_TOL = 1.0e-9

ULP_TWO_PI = float(np.spacing(TWO_PI))


# --------------------------------------------------------------------------------------------
# background stand-ins with tables, which modules outside this one import
# --------------------------------------------------------------------------------------------

#: Carried over unchanged from the residual path's tests (handover prompt 23 rewrote the rest of
#: this module). The harness copies of prompts 16-19 import ``_attach_tables_from_integrands``
#: (``docs/handover/*/ep_common.py``), and ``docs/qcd-background-audit`` imports the two real
#: models; none of them depends on the retired residual path.
RADIATION_H0 = 1.0


def _attach_tables_from_integrands(model, z_nodes, inverse_Hubble, cs_over_H, friction):
    """Give a stand-in the three ``TablePrimitive`` accessors, built from their integrands on
    ``z_nodes`` exactly as ``compute_background`` builds them (order 4, the cosmology's break
    points)."""
    cosmology = model.cosmology
    z_nodes = np.asarray(z_nodes, dtype=float)
    break_points = (
        _cosmology_break_points(cosmology, float(z_nodes[-1]), float(z_nodes[0]))
        if cosmology is not None
        else np.empty(0)
    )
    tau = CumulativeTable(
        z_nodes, inverse_Hubble, TAU_GAUSS_ORDER, break_points=break_points, label="tau"
    )
    cs_tau = CumulativeTable(
        z_nodes,
        cs_over_H,
        CS_TAU_GAUSS_ORDER,
        break_points=break_points,
        label="cs_tau",
    )
    friction_F = CumulativeTable(
        z_nodes,
        friction,
        FRICTION_F_GAUSS_ORDER,
        break_points=break_points,
        label="friction_F",
    )
    model.functions = model.functions._replace(
        tau=TablePrimitive(tau, "tau"),
        cs_tau=TablePrimitive(cs_tau, "cs_tau"),
        friction_F=TablePrimitive(friction_F, "friction_F"),
    )
    return model


def radiation_model_with_tables(z_nodes, H0: float = RADIATION_H0) -> RadiationModel:
    """``RadiationModel`` with its tables built from ``f = 1/H`` on ``z_nodes``."""
    model = RadiationModel(H0)
    return _attach_tables_from_integrands(
        model,
        z_nodes,
        lambda z: 1.0 / model.Hubble(z),
        lambda z: 1.0 / (sqrt(3.0) * model.Hubble(z)),
        # minus the derivative of F, as _friction_integrand hands CumulativeTable:
        # dF/dz = (3/2)(1 + 1/3)/(1+z) = 2/(1+z)
        lambda z: -2.0 / (1.0 + z),
    )


def lambdacdm_model_with_tables(z_nodes) -> LambdaCDMModel:
    model = LambdaCDMModel()
    c = model.cosmology
    return _attach_tables_from_integrands(
        model,
        z_nodes,
        lambda z: 1.0 / c.Hubble(z),
        _cs_over_Hubble(c),
        _friction_integrand(c),
    )


def qcd_model_with_tables(grid) -> QCDModel:
    """``QCDModel`` with its tables reconstructed from the ``compute_background`` payload's
    persisted limbs, as ``BackgroundModel._build_*_primitive`` does (no quadrature)."""
    model = QCDModel(grid)
    c = model.cosmology
    payload = model.background_payload
    z_nodes = np.array(grid.as_float_list(), dtype=float)
    break_points = _cosmology_break_points(c, float(z_nodes[-1]), float(z_nodes[0]))

    tau = CumulativeTable(
        z_nodes,
        lambda z: 1.0 / c.Hubble(z),
        TAU_GAUSS_ORDER,
        hi=payload["tau_hi_sample"],
        lo=payload["tau_lo_sample"],
        break_points=break_points,
        label="tau",
    )
    cs_tau = CumulativeTable(
        z_nodes,
        _cs_over_Hubble(c),
        CS_TAU_GAUSS_ORDER,
        hi=payload["cs_tau_hi_sample"],
        lo=payload["cs_tau_lo_sample"],
        break_points=break_points,
        label="cs_tau",
    )
    friction_F = CumulativeTable(
        z_nodes,
        _friction_integrand(c),
        FRICTION_F_GAUSS_ORDER,
        hi=payload["friction_F_sample"],
        lo=[0.0] * len(z_nodes),
        break_points=break_points,
        label="friction_F",
    )
    model.functions = model.functions._replace(
        tau=TablePrimitive(tau, "tau"),
        cs_tau=TablePrimitive(cs_tau, "cs_tau"),
        friction_F=TablePrimitive(friction_F, "friction_F"),
    )
    return model


def _cyclic(a: float, b: float) -> float:
    d = (a - b) % TWO_PI
    return min(d, TWO_PI - d)


def _nodes(m, x_lo, x_hi):
    return [float(z) for z in m.z_nodes if x_lo <= gs.x_of(m, float(z)) <= x_hi]


def _below(m, z_top, x_max=X_MAX):
    return [z for z in _nodes(m, 0.0, x_max) if z < z_top]


def pure_case(m, x_source=X_PURE, x_max=X_MAX):
    z_s = m.z_of_x(x_source)
    zs = _below(m, z_s, x_max)
    obj, kx = gs.run_G(m, z_s, zs)
    return SimpleNamespace(model=m, obj=obj, kx=kx, z_source=z_s, z_init=z_s, zs=zs)


def seeded_case(m, x_source=X_SEEDED_SOURCE, x_init=X_SEEDED_INIT, x_max=X_MAX):
    """Seeded from the exact G at the stop (constant-w models only)."""
    z_s = m.z_of_x(x_source)
    z_init = m.z_of_x(x_init)
    G0, Gp0 = gs.exact_G(m, z_init, z_s)
    zs = _below(m, z_init, x_max)
    obj, kx = gs.run_G(m, z_s, zs, z_init=z_init, G_init=G0, Gprime_init=Gp0)
    return SimpleNamespace(
        model=m, obj=obj, kx=kx, z_source=z_s, z_init=z_init, zs=zs, G0=G0, Gp0=Gp0
    )


def exact_phase_of(case):
    phase, _ = xp.cached_exact_phase(case.model, case.kx, "Gk", case.model.z_sample)
    return phase


def piece_builder(p):
    return GK._GkPieceBuilder(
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


def _closed_form_scores(w):
    out = {}
    for label, case in (
        ("pure", pure_case(gs.const_w_model(w))),
        ("seeded", seeded_case(gs.const_w_model(w))),
    ):
        t_j = exact_phase_of(case).junction.t_j
        above, below = 0.0, 0.0
        for v in case.obj.values:
            G, _ = gs.exact_G(case.model, v.z.z, case.z_source)
            e = fabs(v.G_WKB - G) / v.amplitude
            if log1p(v.z.z) > t_j:
                above = max(above, e)
            else:
                below = max(below, e)
        out[label] = (above, below)
        xp.clear_exact_phase_cache()
    return out


class _ClearsCache(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        xp.clear_exact_phase_cache()


# --------------------------------------------------------------------------------------------
# radiation, against zero; constant w, against the exact G
# --------------------------------------------------------------------------------------------


class TestRadiationAgainstZero(_ClearsCache):
    """
    At w = 1/3 the exact G is the closed form, and the exact phase has no floor: the stored G, pure
    WKB and seeded, is the closed form to the rounding, above the junction (K) and below it (K_c).
    """

    def test_stored_G_is_the_closed_form(self):
        s = _closed_form_scores(1.0 / 3.0)
        print(
            f"\n[radiation] stored G against the closed form, per amplitude: pure WKB "
            f"{s['pure'][0]:.2e} above the junction, {s['pure'][1]:.2e} below; seeded "
            f"{s['seeded'][0]:.2e}, {s['seeded'][1]:.2e} (bar {CLOSED_FORM_TOL:g})"
        )
        for above, below in s.values():
            self.assertGreater(above, 0.0)
            self.assertGreater(below, 0.0)
            self.assertLess(above, CLOSED_FORM_TOL)
            self.assertLess(below, CLOSED_FORM_TOL)


class TestConstantW(_ClearsCache):
    W = 2.0 / 9.0

    def test_stored_G_is_the_exact_solution(self):
        s = _closed_form_scores(self.W)
        print(
            f"\n[constant w = 2/9] stored G against the exact G, per amplitude: pure WKB "
            f"{max(s['pure']):.2e}, seeded {max(s['seeded']):.2e} (bar {CLOSED_FORM_TOL:g})"
        )
        for pair in s.values():
            self.assertLess(max(pair), CLOSED_FORM_TOL)

    def test_the_consumers_phase_rate_is_the_exact_rate(self):
        """Q5 in miniature: the consumer's d theta/dz_source against the Bessel modulus's rate,
        weighted by x_s^2, with no c_2/x^2 term."""
        m = gs.const_w_model(self.W)
        nodes = _nodes(m, 25.0, X_MAX)
        z_R = nodes[-1]
        sources = [z for z in nodes if gs.x_of(m, z) <= 600.0]
        objs = [gs.run_G(m, z_s, [z_R])[0] for z_s in sources]
        fns, _ = gs.g_functions(m, objs, z_R)
        nu = 0.5 + (1.0 - 3.0 * self.W) / (1.0 + 3.0 * self.W)
        mpmath.mp.dps = 40
        worst, at = 0.0, None
        srt = sorted(sources)
        points = srt[3:-3] + [gs.log_mid(a, b) for a, b in zip(srt[3:-4], srt[4:-3])]
        for z in points:
            x = m.k * m.tau_exact(z)
            J = mpmath.besselj(nu, x)
            Y = mpmath.bessely(nu, x)
            rate = float(2.0 / (mpmath.pi * x * (J * J + Y * Y))) * m.k / m.Hubble(z)
            e = fabs(fabs(fns.phase.theta_deriv(z)) / rate - 1.0) * x * x
            if e > worst:
                worst, at = e, x
        print(
            f"\n[phase rate in z_source, w = 2/9] |theta_deriv/exact - 1| x_s^2 worst "
            f"{worst:.2e} at x_s = {at:.4g} (bar {RATE_X2_TOL:g})"
        )
        self.assertLess(worst, RATE_X2_TOL)
        xp.clear_exact_phase_cache()


# --------------------------------------------------------------------------------------------
# the re-match, on the jump model and at null points
# --------------------------------------------------------------------------------------------


class TestReMatchOnTheJumpModel(_ClearsCache):
    """
    ``JumpModel`` with G's wavenumber: w, epsilon and H jump at two declared points, one below
    G's junction (H by 2e-2) and one in K's band (QCD's own dH/H). G is re-matched at each.
    """

    @classmethod
    def setUpClass(cls):
        cls.case = pure_case(gs.jump_model(), x_source=30.0, x_max=400.0)

    def test_a_piece_per_declared_point(self):
        c = self.case
        self.assertEqual(len(c.obj.pieces), 3)
        self.assertEqual(
            [p.z_anchor for p in c.obj.pieces[1:]],
            [z for z in c.model.z_points if z < c.z_init],
        )
        self.assertEqual(sorted({v.piece_index for v in c.obj.values}), [0, 1, 2])

    def test_G_and_Gprime_are_continuous_at_each_point(self):
        c = self.case
        m = c.model
        phase = exact_phase_of(c)
        worst_G, worst_Gp = 0.0, 0.0
        for above, below in zip(c.obj.pieces[:-1], c.obj.pieces[1:]):
            z_b = below.z_anchor
            # the producer reads the piece above's state at u + sigma and the lower side's at
            # u - sigma, both converted at the point
            r_hi = phase.read_t(below.t_anchor + phase.standoff, "hi")
            r_lo = phase.read_t(below.t_anchor - phase.standoff, "lo")
            om_hi, _, dlnM_hi = GK._converted(m, r_hi, z_b)
            om_lo, _, dlnM_lo = GK._converted(m, r_lo, z_b)
            pa, pb = piece_builder(above), piece_builder(below)
            _, th_a = reduce_exactly_mod_2pi(
                pa.theta_exact(m.k, m.functions.tau, z_b, r_hi.R)
            )
            _, th_b = reduce_exactly_mod_2pi(
                pb.theta_exact(m.k, m.functions.tau, z_b, r_lo.R)
            )
            A_a = pa.amplitude(m, z_b, om_hi, m.Hubble(r_hi.z))
            A_b = pb.amplitude(m, z_b, om_lo, m.Hubble(r_lo.z))
            G_a, G_b = A_a * sin(th_a), A_b * sin(th_b)
            Gp_a = A_a * (dlnM_hi * sin(th_a) + om_hi * cos(th_a))
            Gp_b = A_b * (dlnM_lo * sin(th_b) + om_lo * cos(th_b))
            worst_G = max(worst_G, fabs(G_a - G_b) / A_a)
            worst_Gp = max(worst_Gp, fabs(Gp_a - Gp_b) / (A_a * om_hi))
        print(
            f"\n[re-match, G] |G_above - G_below|/A {worst_G:.2e}, |G'_above - G'_below|/(A "
            f"omega) {worst_Gp:.2e} (bar {CONTINUITY_TOL:g})"
        )
        self.assertLess(worst_G, CONTINUITY_TOL)
        self.assertLess(worst_Gp, CONTINUITY_TOL)

    def test_stored_G_against_the_reference(self):
        c = self.case
        ref = gs.reference_G(c.model, c.model.k, c.z_init, 0.0, 1.0, c.zs)
        worst = max(fabs(v.G_WKB - ref[v.z.z][0]) / v.amplitude for v in c.obj.values)
        print(
            f"\n[jump model, G] stored G against the tight reference, per amplitude "
            f"{worst:.2e} (bar {JUMP_TOL:g})"
        )
        self.assertLess(worst, JUMP_TOL)


class TestNullPoints(_ClearsCache):
    """A declared point where the background is continuous: the re-match gives back the piece
    above's B and delta, carried to the point, to the rounding; and G is unchanged."""

    W = 2.0 / 9.0

    def test_B_and_delta_are_unchanged(self):
        base = gs.const_w_model(self.W)
        z_points = [base.z_of_x(60.0), base.z_of_x(300.0)]
        plain = pure_case(gs.const_w_model(self.W))
        xp.clear_exact_phase_cache()
        c = pure_case(gs.const_w_model(self.W, z_points=z_points))
        m = c.model
        phase = exact_phase_of(c)
        self.assertEqual(len(c.obj.pieces), 3)
        worst_B, worst_d = 0.0, 0.0
        for a, b in zip(c.obj.pieces[:-1], c.obj.pieces[1:]):
            z_b = b.z_anchor
            B_equiv = a.B * sqrt(a.H_anchor / m.Hubble(z_b))
            R = phase.read_t(b.t_anchor - phase.standoff, "lo").R
            _, theta_above = reduce_exactly_mod_2pi(
                piece_builder(a).theta_exact(m.k, m.functions.tau, z_b, R)
            )
            worst_B = max(worst_B, fabs(b.B / B_equiv - 1.0))
            worst_d = max(worst_d, _cyclic(b.delta, theta_above))
        worst_G = max(
            fabs(v.G_WKB - w.G_WKB) / w.amplitude
            for v, w in zip(c.obj.values, plain.obj.values)
        )
        print(
            f"\n[null points, G] |B_j/B_equiv - 1| {worst_B:.2e}, |wrap(delta_j - "
            f"Theta_above)| {worst_d:.2e} rad (bar {NULL_POINT_TOL:g}); G against the same "
            f"model with no point declared {worst_G:.2e} (bar {NULL_POINT_G_TOL:g})"
        )
        self.assertLess(worst_B, NULL_POINT_TOL)
        self.assertLess(worst_d, NULL_POINT_TOL)
        self.assertLess(worst_G, NULL_POINT_G_TOL)


# --------------------------------------------------------------------------------------------
# phi is formed exactly
# --------------------------------------------------------------------------------------------


class TestPhiIsExact(_ClearsCache):
    """
    ``Theta`` rebuilt from the stored ``phi`` and the exact leading term,
    ``-k tau.delta(z_init, z) + phi``, reduced exactly, is the stored ``Theta_j`` to three
    roundings: ``phi = c_j + delta_j - R_a + R`` is formed from small terms, never as the float
    difference of two numbers of size ``k tau`` ([02-consumer-phi-below-the-storage-granularity]).
    """

    def _worst(self, case):
        m = case.model
        worst = 0.0
        for v in case.obj.values:
            theta = exact_leading_phase(
                m.k,
                m.functions.tau,
                case.z_init,
                v.z.z,
                sign=-1,
                small_terms=(v.theta_residual,),
            )
            _, rebuilt = reduce_exactly_mod_2pi(theta)
            worst = max(worst, _cyclic(rebuilt, v.theta_mod_2pi) / ULP_TWO_PI)
        return worst

    def test_on_one_piece_and_on_three(self):
        one = self._worst(seeded_case(gs.const_w_model(2.0 / 9.0)))
        three = self._worst(pure_case(gs.jump_model(), x_source=30.0, x_max=400.0))
        print(
            f"\n[phi exact, G] Theta from phi and the exact leading term against the stored "
            f"Theta_j: one piece {one:.2f}, three pieces {three:.2f} ulp(2pi) (bar "
            f"{PHI_EXACT_ULPS:g})"
        )
        self.assertLessEqual(one, PHI_EXACT_ULPS)
        self.assertLessEqual(three, PHI_EXACT_ULPS)


# --------------------------------------------------------------------------------------------
# the consumer in z_source (Q4: unsplit)
# --------------------------------------------------------------------------------------------


class TestTheConsumerInZSource(_ClearsCache):
    """
    ``GkSourcePolicyData``'s functions built across pure-WKB sources at one response redshift on
    the jump model, by production's own assembly: one spline of ln A and one phase across the
    whole WKB region, as Q4 decided. Scored at the log-midpoints between sources against the tight
    reference for a source there; the build prints no warning.
    """

    @classmethod
    def setUpClass(cls):
        m = gs.jump_model()
        nodes = _nodes(m, 25.0, 700.0)
        z_R = nodes[-1]
        sources = [z for z in nodes if gs.x_of(m, z) <= 450.0]
        objs = [gs.run_G(m, z_s, [z_R])[0] for z_s in sources]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fns, source = gs.g_functions(m, objs, z_R)
        cls.m, cls.z_R, cls.sources, cls.fns, cls.source = m, z_R, sources, fns, source
        cls.warnings = buf.getvalue()

    def test_the_break_points_are_the_declared_points_in_the_wkb_region(self):
        self.assertEqual(
            self.fns.break_points, tuple(sorted(log1p(z) for z in self.m.z_points))
        )

    def test_the_build_is_silent_and_spans_three_pieces(self):
        self.assertNotIn("WARNING", self.warnings)
        pieces = sorted({v.WKB.piece_index for v in self.source.values})
        self.assertEqual(pieces, [0, 1, 2])

    def test_against_the_reference_between_sources(self):
        m, z_R = self.m, self.z_R
        srt = sorted(self.sources)
        intervals = list(zip(srt[:-1], srt[1:]))
        # the intervals in z_source that hold a declared point
        holding = [
            i
            for i, (a, b) in enumerate(intervals)
            if any(a < u < b for u in m.z_points)
        ]
        smooth, ripple = 0.0, 0.0
        for i, (a, b) in enumerate(intervals):
            near = min(abs(i - j) for j in holding)
            # every interval within CONSUMER_FAR_INTERVALS of a point, every fourth beyond (a
            # reference is one tight solve per source: this keeps the module inside its budget)
            if near > CONSUMER_FAR_INTERVALS and i % 4 != 0:
                continue
            z = gs.log_mid(a, b)
            G = gs.reference_G(m, m.k, z, 0.0, 1.0, [z_R])[z_R][0]
            e = fabs(self.fns.WKB_Gk(z) - G) / self.fns.sin_amplitude(z)
            # smooth: no declared point between z_R and the source (its object is one piece),
            # and far enough from every point in z_source that the unsplit splines' response
            # to the re-matched sources' ripple, which decays by 2 - sqrt(3) per interval, has
            # fallen below the splines' own h^4 error
            far = near >= CONSUMER_FAR_INTERVALS
            if far and not any(z_R < u < z for u in m.z_points):
                smooth = max(smooth, e)
            else:
                ripple = max(ripple, e)
        print(
            f"\n[consumer in z_source, jump model] per amplitude at the log-midpoints: one-piece "
            f"sources {CONSUMER_FAR_INTERVALS} or more intervals from a point {smooth:.2e} (bar "
            f"{CONSUMER_SMOOTH_TOL:g}); re-matched sources and their neighbours {ripple:.2e} "
            f"(bar {CONSUMER_RIPPLE_TOL:g}, the aliased 2 Theta ripple of a jump ten times QCD's)"
        )
        self.assertLess(smooth, CONSUMER_SMOOTH_TOL)
        self.assertLess(ripple, CONSUMER_RIPPLE_TOL)


# --------------------------------------------------------------------------------------------
# the logarithm's spline (Q12 in miniature)
# --------------------------------------------------------------------------------------------


class TestTheLogarithmsSpline(_ClearsCache):
    """
    Each amplitude is near ``e^{pu}``: its own cubic spline is wrong by ``h^4 p^4/384`` relative at
    mid-interval and its logarithm's is not
    ([22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]). On ConstWModel at w = 2/9,
    G's amplitude from ``GkSourcePolicyData`` in z_source and T's M from ``TkSourceFunctions`` in z,
    at the samples' log-midpoints, against the producer's exact amplitude there; the amplitude's
    own spline, scored the same way, fails the bar.
    """

    W = 2.0 / 9.0

    def test_G_amplitude(self):
        m = gs.const_w_model(self.W)
        nodes = _nodes(m, 25.0, X_MAX)
        z_R = nodes[-1]
        sources = sorted(z for z in nodes if gs.x_of(m, z) <= 600.0)
        objs = [gs.run_G(m, z_s, [z_R])[0] for z_s in sources]
        fns, _ = gs.g_functions(m, objs, z_R)
        amp = [o.values[0].amplitude for o in sorted(objs, key=lambda o: o.z_source.z)]
        own = make_interp_spline([log1p(z) for z in sources], amp)
        worst_log, worst_own = 0.0, 0.0
        for a, b in list(zip(sources[:-1], sources[1:]))[2:-2]:
            z = gs.log_mid(a, b)
            exact = gs.run_G(m, z, [z_R])[0].values[0].amplitude
            worst_log = max(worst_log, fabs(fns.sin_amplitude(z) / exact - 1.0))
            worst_own = max(worst_own, fabs(float(own(log1p(z))) / exact - 1.0))
        print(
            f"\n[log spline, G amplitude in z_source] ln A spline {worst_log:.2e}, A's own "
            f"spline {worst_own:.2e} (bar {LOG_SPLINE_TOL:g})"
        )
        self.assertLess(worst_log, LOG_SPLINE_TOL)
        self.assertGreater(worst_own, LOG_SPLINE_TOL)
        xp.clear_exact_phase_cache()

    def test_T_amplitude(self):
        m = ts.const_w_model(self.W)
        z_init = m.z_of_x(15.0)
        tau = m.tau_exact
        T0 = compute_analytic_T(m.k, self.W, tau(z_init))
        Tp0 = compute_analytic_Tprime(m.k, self.W, tau(z_init), m.Hubble(z_init))
        zs = ts.samples_below(m, z_init, X_MAX)
        obj, kx = ts.run_T(m, z_init, T0, Tp0, zs)

        class _Num:
            def __init__(self, z, T, Tp):
                self.z, self.T, self.Tprime = z, T, Tp

        by_z = {z.z: z for z in obj.z_sample}
        above = [
            float(z) for z in m.z_nodes if z > z_init and ts.x_of(m, float(z)) > 2.0
        ]
        values = []
        for i, z in enumerate(above + zs[:6]):
            zz = by_z.get(z) or redshift(store_id=100000 + i, z=z)
            values.append(
                _Num(
                    zz,
                    compute_analytic_T(m.k, self.W, tau(z)),
                    compute_analytic_Tprime(m.k, self.W, tau(z), m.Hubble(z)),
                )
            )
        numeric = FakeTkNumeric(values, kx.z_exit, kx.z_exit - z_init)
        fns = TkSourceFunctions(m, FakeWavenumber(m.k, kx.z_exit), numeric, obj)
        phase, _ = xp.cached_exact_phase(m, kx, "Tk", m.z_sample)
        p0 = obj.pieces[0]
        pb = TK._PieceBuilder(
            p0.index,
            p0.t_anchor,
            p0.z_anchor,
            p0.t_top,
            p0.z_top,
            p0.B,
            p0.delta,
            p0.c,
            p0.R_anchor,
            p0.H_anchor,
        )
        M_of = {v.z.z: v.M for v in obj.values}
        wkb = sorted(z for z in zs if z <= fns.crossover_z)
        own = make_interp_spline([log1p(z) for z in wkb], [M_of[z] for z in wkb])
        worst_log, worst_own = 0.0, 0.0
        for a, b in list(zip(wkb[:-1], wkb[1:]))[2:-2]:
            z = ts.log_mid(a, b)
            r = phase.read(z)
            exact = pb.amplitude(m, z, r.omega, m.Hubble(z))
            worst_log = max(worst_log, fabs(fns.M(z) / exact - 1.0))
            worst_own = max(worst_own, fabs(float(own(log1p(z))) / exact - 1.0))
        print(
            f"\n[log spline, T's M in z] ln M spline {worst_log:.2e}, M's own spline "
            f"{worst_own:.2e} (bar {LOG_SPLINE_TOL:g})"
        )
        self.assertLess(worst_log, LOG_SPLINE_TOL)
        self.assertGreater(worst_own, LOG_SPLINE_TOL)
        xp.clear_exact_phase_cache()


# --------------------------------------------------------------------------------------------
# the matching formula and what store() records
# --------------------------------------------------------------------------------------------


class TestStoreAlgebra(_ClearsCache):
    """
    Piece 0's ``(B, delta)`` is production's matching formula with the exact omega:
    ``delta = atan2(raw_cos, raw_sin)`` makes ``sgn(B sin delta) = sgn(G_init)``, so ``B > 0``
    reproduces the initial data (review §8.1), including ``G_init = 0`` (pure WKB) and
    ``G_init < 0``. ``store()`` records piece 0's B as ``sin_coeff`` and ``cos_coeff = 0``.
    """

    W = 2.0 / 9.0

    @classmethod
    def setUpClass(cls):
        cls.case = seeded_case(gs.const_w_model(cls.W))

    def test_the_initial_data_are_reproduced(self):
        c = self.case
        m = c.model
        r = exact_phase_of(c).read(c.z_init)
        rng = np.random.default_rng(20261216)
        cases = [(c.G0, c.Gp0), (-c.G0, -c.Gp0), (0.0, 1.0), (c.G0, 0.0)] + [
            (c.G0 * float(rng.uniform(-10, 10)), c.Gp0 * float(rng.uniform(-10, 10)))
            for _ in range(40)
        ]
        s = 1.0 + c.z_init
        dlnM = -m.functions.epsilon(c.z_init) / (2.0 * s) - 0.5 * r.dln_omega_dz
        worst = 0.0
        for G, Gp in cases:
            B, delta = GK._match(m, c.z_init, r.omega, r.dln_omega_dz, G, Gp)
            self.assertGreater(B, 0.0)
            A = B / sqrt(r.omega)
            G_back = A * sin(delta)
            Gp_back = A * (dlnM * sin(delta) + r.omega * cos(delta))
            worst = max(worst, fabs(G_back - G) / A, fabs(Gp_back - Gp) / (A * r.omega))
        print(f"\n[store algebra, G] (G, G') reproduced at z_init to {worst:.2e}")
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
            self.assertGreater(v.amplitude, 0.0)
            self.assertEqual(v.G_WKB, v.amplitude * sin(v.theta_mod_2pi))


class TestPayloadAndAttributeContract(_ClearsCache):
    @classmethod
    def setUpClass(cls):
        cls.case = pure_case(gs.jump_model(), x_source=30.0, x_max=400.0)

    def test_the_settings_are_the_adapters(self):
        self.assertEqual(self.case.obj.exact_phase_settings, xp.exact_phase_settings())

    def test_stage_data_and_the_solver_label(self):
        obj = self.case.obj
        self.assertIsInstance(obj.stage_1_data, IntegrationData)
        self.assertEqual(obj.stage_2_data.compute_steps, len(self.case.zs))
        self.assertGreater(obj.stage_1_data.compute_steps, 0)
        self.assertEqual(obj._solver.label, EXACT_PHASE_SOLVER_LABEL)

    def test_the_remainder_is_in_range_and_the_values_are_complete(self):
        for v in self.case.obj.values:
            self.assertGreater(v.theta_mod_2pi, -TWO_PI)
            self.assertLessEqual(v.theta_mod_2pi, 0.0)
            for name in ("amplitude", "omega", "theta_residual", "piece_index"):
                self.assertIsNotNone(getattr(v, name), name)
            self.assertGreater(v.omega, 0.0)
            self.assertGreater(v.amplitude, 0.0)

    def test_the_pieces_tile_the_samples(self):
        pieces = self.case.obj.pieces
        self.assertEqual([p.index for p in pieces], list(range(len(pieces))))
        for above, below in zip(pieces[:-1], pieces[1:]):
            self.assertEqual(above.t_bottom, below.t_top)
            self.assertEqual(below.t_anchor, below.t_top)
        self.assertEqual(pieces[0].c, 0.0)
        for v in self.case.obj.values:
            p = pieces[v.piece_index]
            self.assertTrue(p.t_bottom <= log1p(v.z.z) <= p.t_top)


# --------------------------------------------------------------------------------------------
# refusals (Q8)
# --------------------------------------------------------------------------------------------


class TestRefusals(unittest.TestCase):
    """Each of the adapter's refusals reaches the caller through ``store()`` -- for a seeded and
    for a pure-WKB object -- with the note naming the store id, k and the sector, and nothing is
    stored or cached (design §2, P3)."""

    def setUp(self):
        xp.clear_exact_phase_cache()
        self.model = gs.const_w_model(2.0 / 9.0)

    def tearDown(self):
        xp.clear_exact_phase_cache()

    def _objects(self):
        m = self.model
        z_s = m.z_of_x(X_PURE)
        pure = gs.prepare_G(m, z_s, _below(m, z_s, 100.0), store_id=11)
        z_src = m.z_of_x(X_SEEDED_SOURCE)
        z_init = m.z_of_x(X_SEEDED_INIT)
        G0, Gp0 = gs.exact_G(m, z_init, z_src)
        seeded = gs.prepare_G(
            m,
            z_src,
            _below(m, z_init, 100.0),
            z_init=z_init,
            G_init=G0,
            Gprime_init=Gp0,
            store_id=11,
        )
        return (("pure WKB", pure), ("seeded", seeded))

    def refuses(self, reason):
        for label, (obj, kx) in self._objects():
            with self.subTest(label):
                xp.clear_exact_phase_cache()
                with mock.patch.object(GK, "ray", gs.FakeRay):
                    with self.assertRaises(KummerSolveError) as cm:
                        obj.store()
                e = cm.exception
                self.assertEqual(e.reason, reason)
                notes = " ".join(getattr(e, "__notes__", []))
                self.assertIn(f"k = {kx.k.k_inv_Mpc:.8g}/Mpc", notes)
                self.assertIn("sector Gk", notes)
                self.assertIn("store id 11", notes)
                self.assertEqual(xp.exact_phase_cache_size(), 0)
                for name in ("values", "pieces", "exact_phase_settings"):
                    with self.assertRaises(RuntimeError, msg=name):
                        getattr(obj, name)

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
        kx = gs.Exit(self.model)
        t_j = log1p(kx.z_exit_subh_e5)
        t_bad = t_j + 0.25 * (log1p(kx.z_exit_subh_e2) - t_j)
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
        base = gs.const_w_model(self.W)
        c = pure_case(
            gs.const_w_model(self.W, z_points=[base.z_of_x(60.0)], declare=False)
        )
        self.assertEqual(len(c.obj.pieces), 1)
        self.assertTrue(all(v.piece_index == 0 for v in c.obj.values))

    def test_changing_the_declaration_changes_the_pieces(self):
        base = gs.const_w_model(self.W)
        one = [base.z_of_x(60.0)]
        two = [base.z_of_x(60.0), base.z_of_x(300.0)]
        for z_points in (one, two):
            xp.clear_exact_phase_cache()
            c = pure_case(gs.const_w_model(self.W, z_points=z_points))
            self.assertEqual(
                [p.t_anchor for p in c.obj.pieces[1:]],
                sorted((log1p(z) for z in z_points), reverse=True),
            )
        # a point above the anchor or below the lowest sample makes no piece
        xp.clear_exact_phase_cache()
        outside = [base.z_of_x(20.0), base.z_of_x(5000.0)]
        c = pure_case(gs.const_w_model(self.W, z_points=outside))
        self.assertEqual(len(c.obj.pieces), 1)


# --------------------------------------------------------------------------------------------
# rho is gone (Q11), and the producer's source
# --------------------------------------------------------------------------------------------

#: the retired modules, and names that only they defined
RETIRED_MODULES = (
    "ComputeTargets.phase_residual",
    "Quadrature.integrators.WKB_phase_function",
)
RETIRED_NAMES = (
    "cached_phase_residual",
    "clear_phase_residual_cache",
    "build_phase_residual",
    "RHO_GAUSS_ORDER",
    "RHO_ADAPTIVE_FALLBACK_REQUIRED",
    "WKB_phase_function",
    "rho_gauss_order",
)


def _retired_uses(tree, rel):
    found = []
    for node in ast.walk(tree):
        hit = []
        if isinstance(node, ast.Import):
            hit = [a.name for a in node.names if a.name in RETIRED_MODULES]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in RETIRED_MODULES:
                hit.append(mod)
            hit += [
                a.name
                for a in node.names
                if a.name in RETIRED_NAMES or f"{mod}.{a.name}" in RETIRED_MODULES
            ]
        elif isinstance(node, ast.Attribute) and node.attr in RETIRED_NAMES:
            hit = [node.attr]
        elif isinstance(node, ast.Name) and node.id in RETIRED_NAMES:
            hit = [node.id]
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in RETIRED_MODULES
        ):
            # importlib.import_module("ComputeTargets.phase_residual")
            hit = [node.args[0].value]
        if hit:
            found.append(f"{rel}:{node.lineno} {hit}")
    return found


class TestRhoIsGone(unittest.TestCase):
    """
    Q11. No module outside ``docs/``, ``prompts/``, ``var/`` and ``.claude/`` (which holds other
    worktrees of this repository, with their own ``docs/``) imports the retired modules or uses
    a name only they defined, as code (an import, an attribute, a name, or a module path handed to
    ``importlib``; prose in docstrings and comments is not code); the two modules are gone; and
    both sectors record the exact phase's solver label.
    """

    def test_no_module_imports_or_names_the_retired_path(self):
        offenders = []
        scanned = 0
        for path in sorted(REPO_ROOT.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT)
            if rel.parts[0] in (".claude", "docs", "prompts", "var", "venv"):
                continue
            scanned += 1
            offenders += _retired_uses(ast.parse(path.read_text()), rel)
        print(
            f"\n[Q11] {scanned} modules scanned, {len(offenders)} use the retired path"
        )
        self.assertGreater(scanned, 100)
        self.assertEqual(offenders, [])

    def test_the_scan_sees_a_use(self):
        # the scan itself, on code that does use the retired path
        tree = ast.parse(
            "from ComputeTargets.phase_residual import cached_phase_residual\n"
            "import Quadrature.integrators.WKB_phase_function\n"
            "x = obj.rho_gauss_order\n"
            "importlib.import_module('ComputeTargets.phase_residual')\n"
        )
        self.assertEqual(len(_retired_uses(tree, "probe")), 4)

    def test_the_modules_are_gone(self):
        self.assertFalse((REPO_ROOT / "ComputeTargets/phase_residual.py").exists())
        self.assertFalse(
            (REPO_ROOT / "Quadrature/integrators/WKB_phase_function.py").exists()
        )

    def test_both_sectors_record_the_exact_phase_label(self):
        self.assertEqual(
            GK.GkWKBIntegration.PHASE_SOLVER_LABEL, EXACT_PHASE_SOLVER_LABEL
        )
        self.assertEqual(TK.TK_PHASE_SOLVER_LABEL, EXACT_PHASE_SOLVER_LABEL)
        self.assertIn("EXACT_PHASE_SOLVER_LABEL", GK.Gk_WKB_payload.__code__.co_names)

    def test_main_registers_the_exact_phase_label(self):
        """Carried over from the residual path's ``TestSourceHygiene``: ``main.py`` registers the
        label G's objects record, now the exact phase's."""
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("GkWKBIntegration.PHASE_SOLVER_LABEL_BASE", source)
        self.assertIn("GkWKBIntegration.PHASE_SOLVER_STEPPING", source)
        self.assertRegex(source, r"GkWKBIntegration\.PHASE_SOLVER_LABEL\s*:")
        self.assertEqual(
            GK.GkWKBIntegration.PHASE_SOLVER_LABEL_BASE,
            EXACT_PHASE_SOLVER_LABEL.rsplit("-stepping", 1)[0],
        )

    def test_the_transfer_functions_task_reads_the_exact_phase(self):
        """Carried over from ``TestSourceHygiene`` (prompt 22's rewrite)."""
        source = (REPO_ROOT / "ComputeTargets/TkWKBIntegration.py").read_text()
        self.assertIn("cached_exact_phase(", source)
        self.assertNotIn("WKB_phase_function", source)
        self.assertNotIn("friction=True", source)

    def test_the_producer_reads_the_exact_phase(self):
        source = (REPO_ROOT / "ComputeTargets/GkWKBIntegration.py").read_text()
        for pattern in (
            "sgn_sin_deltaTheta",
            "shift_theta_sample",
            "apply_phase_offset",
        ):
            self.assertNotIn(pattern, source, msg=pattern)
        self.assertIn("cached_exact_phase(", source)
        self.assertIn("reduce_exactly_mod_2pi", source)
        self.assertIn("exact_leading_phase", source)


# --------------------------------------------------------------------------------------------
# the sample checks
# --------------------------------------------------------------------------------------------


class TestASampleNearReEntryIsAValueError(unittest.TestCase):
    """A sample within three e-folds of re-entry is refused with ``ValueError`` naming k. The
    message once formatted the ``wavenumber`` object itself, which has no ``__format__``, so the
    refusal arrived as ``TypeError`` (prompt 23's ``g-exact-phase/issues.md`` item 4).
    """

    def test_the_refusal(self):
        m = gs.const_w_model(2.0 / 9.0)
        kx = gs.Exit(m)
        z_bad = 2.0 * kx.z_exit_subh_e3 + 1.0
        with self.assertRaises(ValueError) as cm:
            gs.prepare_G(m, m.z_of_x(X_PURE), [z_bad])
        self.assertIn(f"k={kx.k.k_inv_Mpc:.5g}/Mpc", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
