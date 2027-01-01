"""
Tests for ComputeTargets/QuadSourceIntegral.py after prompts/source-remediation prompt 08: the
partition of the source time integral at the hand-over redshifts of G, T_q and T_r, ordinary
quadrature on the all-smooth sub-interval and one adaptive_levin_sincos call per phase group of
ComputeTargets.phase_groups everywhere else.

Offline: no Ray runtime, no datastore. Everything is built on the exact constant-w background of
ComputeTargets/tests/test_tk_source_functions.py, in two flavours:

  * "exact" -- the transfer functions are ExactTk stand-ins (test_phase_groups) injected through
    evaluate_QuadSource_integral's Tk_functions_builder hook, the Green's function is ExactGk and
    the source spline is replaced by the exact f. Every ingredient is then exact to rounding and
    the comparison against the oracles tests the partition and the integrator alone.
  * "realistic" -- every ingredient built by production's own constructor from stand-ins for its
    stored samples (since prompts/handover prompt 13, which made it so):
      - the transfer functions are TkSourceFunctions with no keyword (exact_remainder on, as
        production since levin-phase-floor 05a), on a table cs_tau (_TableCsTauFixture's). Since
        handover prompt 25 their Liouville-Green rows are production's producer's,
        TkWKBIntegration on the exact phase, matched at z_init to the fixture's numeric sample
        there (realistic_producers; until then, the fixture's own exact Bessel samples);
      - the seam is production's: the Liouville-Green samples begin at the largest grid node
        below z_init (drop_first_WKB_sample=True) and the numeric samples continue past it;
      - the Green's function: since handover prompt 25, wherever production's producer can give
        a WKB G at z_resp (realistic_producers.producer_can_drive_G: every cell but T-first at
        x_resp = 30 and 100), its GkWKBIntegration rows per source and GkSourcePolicyData's
        functions on them (ProducerGk); otherwise its phase is built by
        GkSourcePolicyData._build_phase itself, a PrimitivePhase on a CumulativeTable of 1/H
        anchored at z_resp, on bessel_phase samples (BesselPhaseGk);
      - f is a spline through exact samples on the production grid, as QuadSource stores it.
    What is still **not** production's: the numeric T samples are exact; G's numeric branch is
    compute_analytic_G, and where BesselPhaseGk stands its amplitude is bessel_phase's modulus;
    every grid is the uniform 100-per-decade grid, not production's curvature-criterion grid; f
    is splined from exact samples, not from samples of the stored T; and the hand-over sits at
    the fixture's fixed depth (3.5 e-folds inside the horizon, x_T ~ 19, and G's seeded rows
    there too), not where find_phase_extremum puts it.
    This carries the representation floors logs 05, 06 and 07 measured, and is the accuracy
    production can expect up to those differences.

The code's own oracle is the constant-w source integral (spec 04 R14, audit QI-1), which
`Case.constant_w` computes as a ConstantWSourceIntegral's task does; a second, independent oracle is
scipy.quad of the exact integrand on a short range.
"""

import importlib
import importlib.util
import inspect
import subprocess
import tempfile
import unittest
from math import log, log1p, exp, sqrt, inf
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sqlalchemy as sqla
from scipy.integrate import quad
from scipy.interpolate import make_interp_spline

from ComputeTargets.BackgroundModel import TablePrimitive
from ComputeTargets.ConstantWSourceIntegral import (
    BESSEL_ORDER_CHECK_TOL,
    analytic_integral,
    evaluate_constant_w_source_integral,
)
from ComputeTargets.GkSourcePolicyData import GK_PHASE_SIGN, GkSourceFunctions
from ComputeTargets.QuadSource import QuadSourceFunctions, source_function
from ComputeTargets.QuadSourceIntegral import (
    QuadSourceIntegral,
    evaluate_QuadSource_integral,
    phase_group_Levin_integral,
    build_partition,
    _check_region_covers,
    numeric_quad_integral,
    LEVIN_USE_THETA_DERIV,
    MIN_SUBINTERVAL_LOG_WIDTH,
)
from ComputeTargets.handover import HANDOVER_OVERLAP_NODES
from ComputeTargets.analytic_Gk import compute_analytic_G
from ComputeTargets.analytic_Tk import compute_analytic_T, compute_analytic_Tprime
from ComputeTargets.phase_groups import (
    build_phase_groups,
    evaluate_sum,
    evaluate_envelope,
)
from ComputeTargets.primitive_phase import PrimitivePhase
from ComputeTargets.spline_wrappers import ZSplineWrapper
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
from ComputeTargets.TkWKBIntegration import TkWKBIntegration
from config.defaults import DEFAULT_FLOAT_PRECISION
import ComputeTargets.tests.test_tk_source_functions as tk_fixtures
from ComputeTargets.tests import kohri_terada as KT
from ComputeTargets.tests.test_tk_source_functions import (
    Fixture,
    FakeModel,
    log_grid,
    DECIDED_OVERLAP_NODES,
    PRODUCTION_SAMPLES_PER_LOG10Z,
)
from ComputeTargets.tests.test_phase_groups import ExactTk, ExactGk, BesselPhaseGk
from ComputeTargets.tests.test_g_phase_reanchor import _TableCsTauFixture
from ComputeTargets.tests.realistic_producers import (
    ProducerGk,
    produce_T,
    producer_can_drive_G,
)
from LiouvilleGreen.bessel_phase import bessel_phase

# the two values of b the prompt asks for; w = (1 - b) / (3 (1 + b))
B_VALUES = (0.0, 0.2)

# the pre-commit QuadSourceIntegral.py, for the old-regime regression (prompt 08 section 7 item 5)
PRE_COMMIT_SHA = "39ed7fc"

REPO_ROOT = Path(__file__).resolve().parents[2]

# the module itself, for the tolerance spies. `ComputeTargets.QuadSourceIntegral` as an attribute
# of the package is the *class* (ComputeTargets/__init__.py re-exports it), so the module has to
# be fetched explicitly.
qsi_module = importlib.import_module("ComputeTargets.QuadSourceIntegral")

# the module that holds analytic_integral and the three-Bessel calls since
# prompts/constant-w-integral prompt 01: a spy on them has to be put there, because one on
# qsi_module no longer reaches them
cwi_module = importlib.import_module("ComputeTargets.ConstantWSourceIntegral")


def w_of_b(b: float) -> float:
    return (1.0 - b) / (3.0 * (1.0 + b))


def z_at_tau(model: FakeModel, tau: float) -> float:
    """Invert FakeModel.tau: a0 eta = 1 / (H0 (p-1) (1+z)^(p-1))."""
    p = model.p
    return (1.0 / (model.H0 * (p - 1.0) * tau)) ** (1.0 / (p - 1.0)) - 1.0


# =============================================================================================
# stand-ins shaped like the objects evaluate_QuadSource_integral touches
# =============================================================================================


class FakeWavenumber:
    """wavenumber: .k is k/a0, float() likewise; k_inv_Mpc/store_id feed log labels."""

    def __init__(self, k: float, store_id: int):
        self.k = k
        self.k_inv_Mpc = k
        self.store_id = store_id

    def __float__(self):
        return float(self.k)


class FakeExitTime:
    """wavenumber_exit_time: .k is the wavenumber, .z_exit horizon crossing."""

    def __init__(self, k: float, store_id: int, z_exit: float):
        self.k = FakeWavenumber(k, store_id)
        self.store_id = store_id
        self.z_exit = z_exit


class FakeZ:
    def __init__(self, z: float, store_id: int = 0):
        self.z = z
        self.store_id = store_id


class FakeZSample:
    """redshift_array as the integral reads it: .max, .min, len()."""

    def __init__(self, z_values):
        self._z = sorted(z_values, reverse=True)
        self.max = FakeZ(self._z[0])
        self.min = FakeZ(self._z[-1])

    def __len__(self):
        return len(self._z)

    def __iter__(self):
        return (FakeZ(z) for z in self._z)


class FakeQuadSource:
    """
    QuadSource after prompt 06: `functions` is a spline of f valid on numeric_region =
    (z_max, z_min) -- here a spline through exact samples on the production grid, or the exact
    f itself (exact=True) -- and the two hand-over redshifts are exposed.
    """

    store_id = 11

    def __init__(
        self,
        q: FakeWavenumber,
        r: FakeWavenumber,
        z_grid,
        f_exact,
        crossover_z_q,
        crossover_z_r,
        exact: bool = False,
    ):
        self.q = q
        self.r = r
        self.z_sample = FakeZSample(z_grid)
        z_max, z_min = self.z_sample.max.z, self.z_sample.min.z
        self.numeric_region = (z_max, z_min)
        self.crossover_z_q = crossover_z_q
        self.crossover_z_r = crossover_z_r

        if exact:

            def source(x, z_is_log=False):
                z = exp(x) - 1.0 if z_is_log else x
                return f_exact(z)

        else:
            log_x = sorted(log(1.0 + z) for z in z_grid)
            y = [f_exact(exp(u) - 1.0) for u in log_x]
            source = ZSplineWrapper(
                make_interp_spline(log_x, y),
                "quadratic source",
                z_max,
                z_min,
                log_z=True,
            )

        self.functions = QuadSourceFunctions(
            source=source, numeric_region=self.numeric_region
        )


class FakeGkPolicy:
    """GkSourcePolicyData as the integral reads it: type, crossover_z, Levin_z, functions."""

    store_id = 5
    quality = "complete"

    def __init__(
        self, gk, type_: str, crossover_z, numeric_region, WKB_region, break_points=()
    ):
        self.type = type_
        self.crossover_z = crossover_z
        self.Levin_z = None
        self.functions = GkSourceFunctions(
            numeric_region=numeric_region,
            WKB_region=WKB_region,
            numeric_Gk=gk.numeric_Gk if numeric_region is not None else None,
            WKB_Gk=None,
            phase=gk.phase if WKB_region is not None else None,
            sin_amplitude=gk.sin_amplitude if WKB_region is not None else None,
            type=type_,
            quality=self.quality,
            crossover_z=crossover_z,
            break_points=break_points,
        )


class ExactTkFunctions(ExactTk):
    """
    ExactTk (exact amplitude-phase decomposition of the analytic T, valid at every z) with the
    region bookkeeping TkSourceFunctions exposes, so that it can be injected through
    evaluate_QuadSource_integral's Tk_functions_builder. Its regions never bind. It has no
    sampled seam, so its z_init and switch node coincide and its continuity record is empty.
    """

    def __init__(self, k, w, model, crossover_z):
        super().__init__(k, w, model)
        self.crossover_z = crossover_z
        self.z_init = crossover_z
        self.handover_continuity = []
        self.numeric_region = (inf, crossover_z)
        self.WKB_region = (crossover_z, 0.0)


def exact_Tk_inputs(fixture: Fixture):
    """
    The (Tk_numeric, Tk_WKB) stand-ins prompt 05's Fixture.exact_functions() feeds to
    TkSourceFunctions, captured instead of consumed.
    """
    captured = {}

    def capture(model, k, Tk_numeric, Tk_WKB, exact_remainder=True):
        captured["inputs"] = (Tk_numeric, Tk_WKB)
        return None

    with patch.object(tk_fixtures, "TkSourceFunctions", capture):
        fixture.exact_functions()
    return captured["inputs"]


# =============================================================================================
# the (k, q, r) shapes of prompt 08 section 7
# =============================================================================================


class Shape:
    """
    One (k, q, r) configuration. G_cross_x is the value of x_G = k a0 eta at which the
    Green's-function policy hands over from numeric to Liouville-Green (type "mixed").
    """

    def __init__(self, name, k, q, r, G_cross_x):
        self.name = name
        self.k = k
        self.q = q
        self.r = r
        self.G_cross_x = G_cross_x


SHAPES = [
    # all three hand-overs within ~0.3 e-folds of each other
    Shape("together", k=1.1e4, q=1.0e4, r=1.2e4, G_cross_x=33.0),
    # q ~ r >> k: both T oscillate while G is still numeric, then G hands over too
    Shape("T-first", k=1.0e3, q=1.0e4, r=1.2e4, G_cross_x=4.0),
    # q << k ~ r: T_q stays numeric down to the response redshift
    Shape("q-smooth", k=1.0e4, q=1.0e2, r=1.1e4, G_cross_x=4.0),
]

# x_r = r c_s a0 eta at the response redshift, from "every factor oscillatory over most of the
# range" (the LG fixtures end at x = 1e3) to "hand-overs inside the range" (T hands over at
# x ~ 19, so x_r = 30 puts T_r's hand-over just above z_response)
X_RESP_VALUES = (980.0, 100.0, 30.0)


class Case:
    """
    Everything one integral needs, for one b, one shape and one response redshift, in either
    flavour. `run()` calls evaluate_QuadSource_integral directly.
    """

    _fixtures = {}
    _production_fixtures = {}

    @classmethod
    def fixture(cls, w, k):
        key = (w, k)
        if key not in cls._fixtures:
            cls._fixtures[key] = Fixture(w, k=k)
        return cls._fixtures[key]

    @classmethod
    def production_fixture(cls, fixture: Fixture) -> _TableCsTauFixture:
        """
        The realistic flavour's transfer-function fixture for the seeded `fixture`: the same
        constructor arguments (so the same grids, z_init and samples), as a `_TableCsTauFixture`
        (a table `cs_tau`, covering z_init with z_init off a node) with
        `drop_first_WKB_sample=True` (production's seam: the Liouville-Green samples begin at the
        largest grid node below z_init). Cached on those arguments.
        """
        parameters = dict(fixture.parameters, drop_first_WKB_sample=True)
        key = tuple(sorted(parameters.items()))
        if key not in cls._production_fixtures:
            cls._production_fixtures[key] = _TableCsTauFixture(**parameters)
        return cls._production_fixtures[key]

    @classmethod
    def produced_T(cls, production_fixture: _TableCsTauFixture):
        """
        Production's stored TkWKBIntegration for a production fixture (handover prompt 25,
        realistic_producers.produce_T). Built afresh for each Case (about 0.1 s), not cached:
        TestHandOverSeam truncates a Case's row in place, and a shared row would carry that
        into every later Case.
        """
        return produce_T(production_fixture)

    def __init__(
        self,
        b: float,
        shape: Shape,
        x_resp: float,
        exact: bool,
        G_type: str = "mixed",
        z_source_max: float = None,
    ):
        self.b = b
        self.w = w = w_of_b(b)
        self.shape = shape
        self.exact = exact
        self.x_resp = x_resp
        self.model = FakeModel(w)
        model = self.model

        self.k = FakeExitTime(shape.k, 1, None)
        self.q = FakeExitTime(shape.q, 2, None)
        self.r = FakeExitTime(shape.r, 3, None)

        self.Fq = self.fixture(w, shape.q)
        self.Fr = self.fixture(w, shape.r)
        self.q.z_exit = self.Fq.z_exit
        self.r.z_exit = self.Fr.z_exit

        # response redshift from x_r; the r fixture's LG region must reach it
        cs = sqrt(w)
        self.z_resp = z_at_tau(model, x_resp / (shape.r * cs))
        assert self.z_resp >= self.Fr.z_WKB[-1] * (1.0 - 1e-12), (
            self.z_resp,
            self.Fr.z_WKB[-1],
        )

        # top of the range: 5 e-folds super-horizon for the larger source wavenumber (the
        # numeric fixtures start there; above it T = 1 exactly)
        if z_source_max is None:
            z_source_max = max(self.Fq.z_numeric[0], self.Fr.z_numeric[0])
        self.z_source_max = z_source_max

        # Green's function hand-over
        self.G_crossover_z = z_at_tau(model, shape.G_cross_x / shape.k)
        self.G_type = G_type

        # transfer-function inputs and the builder that turns them into two-region functions
        if exact:
            self.Tq_inputs = exact_Tk_inputs(self.Fq)
            self.Tr_inputs = exact_Tk_inputs(self.Fr)
            exact_functions = {
                float(shape.q): ExactTkFunctions(
                    shape.q, w, model, self.Fq.crossover_z
                ),
                float(shape.r): ExactTkFunctions(
                    shape.r, w, model, self.Fr.crossover_z
                ),
            }
            self.Tk_builder = lambda model, k, Tn, Tw: exact_functions[float(k)]
        else:
            # Production's construction: TkSourceFunctions with no keyword (exact_remainder on,
            # levin-phase-floor 05a) on production's seam (Case.production_fixture). Since
            # handover prompt 25 the Liouville-Green row is production's producer's,
            # TkWKBIntegration matched at z_init to the fixture's numeric sample there and run
            # on the fixture's background with production's tables (realistic_producers), and
            # it is read against that background, as production reads a row against its own
            # store's model. A row of the fixture's own (a test may put one in, as
            # TestHandOverSeam does) is read against exact_envelope_model(), whose friction_F is
            # the exact envelope's the row's `friction` samples are backed out from
            # (TkSourceFunctions refuses any other), built when first asked for.
            self.Pq = self.production_fixture(self.Fq)
            self.Pr = self.production_fixture(self.Fr)
            self.Tq_inputs = (self.Pq.Tk_numeric, self.produced_T(self.Pq))
            self.Tr_inputs = (self.Pr.Tk_numeric, self.produced_T(self.Pr))
            production = {float(shape.q): self.Pq, float(shape.r): self.Pr}
            envelope_models = {}

            def background(k, Tw):
                if isinstance(Tw, TkWKBIntegration):
                    return Tw.model_proxy.get()
                if float(k) not in envelope_models:
                    envelope_models[float(k)] = production[
                        float(k)
                    ].exact_envelope_model()
                return envelope_models[float(k)]

            self.Tk_builder = lambda model, k, Tn, Tw: tk_fixtures.TkSourceFunctions(
                background(k, Tw), k, Tn, Tw
            )

        # source: the exact f, splined on the production grid over the both-numeric region.
        # Production's shape since prompts/handover prompt 12: QuadSource stores the source down
        # to the earlier factor's switch node -- at most one grid step below the earlier z_init
        # -- and HANDOVER_OVERLAP_NODES nodes further, so the grid continues that many steps
        # plus one past z_floor at its own spacing.
        z_floor = max(self.Fq.crossover_z, self.Fr.crossover_z)
        z_grid = log_grid(
            1.0 + z_source_max, 1.0 + z_floor, PRODUCTION_SAMPLES_PER_LOG10Z
        )
        step = log(1.0 + z_grid[-2]) - log(1.0 + z_grid[-1])
        z_grid = z_grid + [
            exp(log(1.0 + z_floor) - j * step) - 1.0
            for j in range(1, HANDOVER_OVERLAP_NODES + 2)
        ]
        self.source = FakeQuadSource(
            self.q.k,
            self.r.k,
            z_grid,
            self.f_exact,
            self.Fq.crossover_z,
            self.Fr.crossover_z,
            exact=exact,
        )

        # Green's function
        if exact:
            gk = ExactGk(shape.k, w, self.z_resp, model)
        else:
            # Since handover prompt 25, production's producer and its consumer's functions on
            # this grid's sources (ProducerGk), wherever the producer can give a WKB G at z_resp;
            # otherwise production's phase construction, GkSourcePolicyData._build_phase, on
            # bessel_phase samples (BesselPhaseGk). Either way the grid's end node is set exactly
            # to z_resp (BesselPhaseGk's docstring).
            top = z_source_max if G_type == "WKB" else self.G_crossover_z
            grid = log_grid(1.0 + top, 1.0 + self.z_resp, PRODUCTION_SAMPLES_PER_LOG10Z)
            if producer_can_drive_G(shape.k, w, self.z_resp, model.H0):
                gk = ProducerGk(shape.k, w, self.z_resp, model, grid, z_source_max)
            else:
                gk = BesselPhaseGk(shape.k, w, self.z_resp, model, grid)
        self.gk = gk
        whole = (z_source_max, self.z_resp)
        if G_type == "numeric":
            self.GkPolicy = FakeGkPolicy(gk, "numeric", None, whole, None)
        elif G_type == "WKB":
            self.GkPolicy = FakeGkPolicy(gk, "WKB", None, None, whole)
        else:
            self.GkPolicy = FakeGkPolicy(gk, "mixed", self.G_crossover_z, whole, whole)

        self._bessel = None

    # --- exact ingredients -----------------------------------------------------------------

    def f_exact(self, z: float) -> float:
        tau = self.model.tau(z)
        H = self.model.Hubble(z)
        return source_function(
            compute_analytic_T(self.shape.q, self.w, tau),
            compute_analytic_T(self.shape.r, self.w, tau),
            compute_analytic_Tprime(self.shape.q, self.w, tau, H),
            compute_analytic_Tprime(self.shape.r, self.w, tau, H),
            z,
            self.w,
        )["source"]

    def integrand_exact(self, log_z: float) -> float:
        """G f / H^2 at log(1+z'), from scipy's Bessel functions only."""
        z = exp(log_z) - 1.0
        H = self.model.Hubble(z)
        G = compute_analytic_G(
            self.shape.k, self.w, self.model.tau(z), self.model.tau(self.z_resp), H
        )
        return G * self.f_exact(z) / (H * H)

    def bessel_phase_data(self):
        """bessel_phase splines for nu = 1/2 + b and 5/2 + b, as main.py builds them."""
        if self._bessel is None:
            eta_resp = self.model.tau(self.z_resp)
            cs = sqrt(self.w)
            x_max = 1.1 * max(
                self.shape.k * eta_resp,
                self.shape.q * cs * eta_resp,
                self.shape.r * cs * eta_resp,
            )
            self._bessel = (
                bessel_phase(0.5 + self.b, x_max, atol=1e-25, rtol=5e-14),
                bessel_phase(2.5 + self.b, x_max, atol=1e-25, rtol=5e-14),
            )
        return self._bessel

    # --- running the integral ----------------------------------------------------------------

    def partition(self):
        Tq_f = self.Tk_builder(self.model, self.q.k, *self.Tq_inputs)
        Tr_f = self.Tk_builder(self.model, self.r.k, *self.Tr_inputs)
        return build_partition(
            self.GkPolicy, Tq_f, Tr_f, self.source, self.z_resp, self.z_source_max
        )

    def run(self, atol=1e-25, rtol=1e-8):
        return evaluate_QuadSource_integral(
            self.model,
            self.k,
            self.q,
            self.r,
            self.source,
            self.GkPolicy,
            FakeZ(self.z_resp),
            FakeZ(self.z_source_max),
            self.Tq_inputs[0],
            self.Tq_inputs[1],
            self.Tr_inputs[0],
            self.Tr_inputs[1],
            atol=atol,
            rtol=rtol,
            Tk_functions_builder=self.Tk_builder,
        )

    def constant_w(self, atol=1e-25, rtol=1e-8):
        """
        The constant-w source integral of this case, which `total` is compared with: what a
        ConstantWSourceIntegral's task returns, the check on the Bessel order included.
        """
        B05, B25 = self.bessel_phase_data()
        return evaluate_constant_w_source_integral(
            self.model,
            self.k.k,
            self.q.k,
            self.r.k,
            FakeZ(self.z_resp),
            FakeZ(self.z_source_max),
            self.b,
            B05,
            B25,
            atol=atol,
            rtol=rtol,
        )

    def label(self):
        return f"b={self.b:g} {self.shape.name} x_resp={self.shape.r * sqrt(self.w) * self.model.tau(self.z_resp):.0f} {'exact' if self.exact else 'realistic'}"


def exact_with_the_geometry_of(case: Case) -> Case:
    """
    The exact-ingredient Case of a realistic `case` (same b, shape, x_resp, G type and range),
    with its ExactTkFunctions breaking where the realistic T do -- at production's switch nodes,
    `case.Pq.z_switch` and `case.Pr.z_switch`, one grid step below z_init -- instead of at
    z_init, so that the two runs share one partition (prompts/handover prompt 13, on the user's
    ruling at its Part A stop). Everything else is `Case(exact=True)`'s.
    """
    exact = Case(
        case.b,
        case.shape,
        case.x_resp,
        exact=True,
        G_type=case.G_type,
        z_source_max=case.z_source_max,
    )
    functions = {
        float(case.shape.q): ExactTkFunctions(
            case.shape.q, exact.w, exact.model, case.Pq.z_switch
        ),
        float(case.shape.r): ExactTkFunctions(
            case.shape.r, exact.w, exact.model, case.Pr.z_switch
        ),
    }
    # as on TkSourceFunctions since prompts/handover prompt 12: crossover_z (the break) is the
    # switch node, z_init (which evaluate_QuadSource_integral checks against the QuadSource's
    # record) stays the initialisation redshift
    functions[float(case.shape.q)].z_init = case.Pq.crossover_z
    functions[float(case.shape.r)].z_init = case.Pr.crossover_z
    exact.Tk_builder = lambda model, k, Tn, Tw: functions[float(k)]
    return exact


def regimes_of(result: dict):
    return [
        tuple(item["regime"])
        for item in result["metadata"]["partition"]["subintervals"]
    ]


def regime_row(regime) -> str:
    """The README section 6 row a regime belongs to."""
    G, q, r = regime
    n = G + q + r
    if n == 0:
        return "none"
    if n == 3:
        return "all three"
    if n == 2:
        return "G and one T" if G else "Tq and Tr, G smooth"
    return "G only" if G else "one T only"


ALL_ROWS = {"G only", "one T only", "G and one T", "Tq and Tr, G smooth", "all three"}


# =============================================================================================
# acceptance oracle 1: total vs the constant-w value (spec 04 R14, the code's own oracle)
# =============================================================================================


class TestAnalyticOracle(unittest.TestCase):
    """
    total vs the constant-w value for b in {0, 0.2}, the three (k, q, r) shapes and three response
    redshifts per shape.

    Exact flavour: every ingredient is exact to rounding, so the residual is the integrator's
    plus the constant-w value's own (audit QI-1: 1e-8 to 1e-6). Threshold 1e-5 as the prompt asks.

    Realistic flavour: the residual is the representation floors recorded on the board --
    4.5e-4 of the local envelope for the QuadSource spline of f at the hand-over
    ([06-source-spline-residual-vs-handover]), 7e-6 (b=0) to 1.4e-4 (b=0.25) for the LG closed
    forms just below it ([07-lg-derivative-truncation-at-handover]), 6e-6 for the re-splined
    phase -- and, because numeric_quad and WKB_Levin cancel (by up to 5x in these cases), the
    error of `total` is that floor times |numeric_quad / total|. So the realistic assertions
    are on the two parts separately, each against the exact-ingredient run of the same case and
    normalised by scale = max(|numeric_quad|, |WKB_Levin|, |constant-w|): the smooth part to
    1e-3 (prompt 06's 4.5e-4 with 2x headroom), the Levin part to 5e-4 (log 07's number), and
    total - constant-w to 1.5e-3 of the same scale. This is NOT the prompt's 1e-5; see
    logs/08-qsi-phase-group-integration.md deviation 1 for the arithmetic.

    The two parts are compared like for like only if both runs share one partition. Since
    prompts/handover prompt 13 the realistic T break at production's switch node, one grid step
    below z_init, so the exact-ingredient comparator is `exact_with_the_geometry_of(case)`: its
    ExactTkFunctions break at the same switch nodes (the user's ruling at that prompt's Part A
    stop, 2026-10-27). Against a comparator breaking at z_init the parts differ by 1e-2 to 1e-1
    of scale, the integral of one grid step moved from one part to the other, while the total
    does not.
    """

    EXACT_THRESHOLD = 1.0e-5
    REALISTIC_SMOOTH_THRESHOLD = 1.0e-3
    REALISTIC_LEVIN_THRESHOLD = 5.0e-4
    REALISTIC_TOTAL_THRESHOLD = 1.5e-3

    seen_regimes = set()

    def test_exact_ingredients(self):
        rows = []
        worst = 0.0
        for b in B_VALUES:
            for shape in SHAPES:
                for x_resp in X_RESP_VALUES:
                    case = Case(b, shape, x_resp, exact=True)
                    out = case.run()
                    A = case.constant_w()["value"]
                    rel = abs(out["total"] - A) / abs(A)
                    worst = max(worst, rel)
                    regimes = regimes_of(out)
                    type(self).seen_regimes.update(regime_row(r) for r in regimes)
                    rows.append(
                        f"  {case.label():<36s} total={out['total']:+.10e} analytic={A:+.10e} rel={rel:.3e} "
                        f"regimes={[''.join(n for n, f in zip('Gqr', r) if f) or '-' for r in regimes]} "
                        f"Levin abserr/|total|={out['metadata']['WKB_Levin']['abserr'] / abs(out['total']):.1e} "
                        f"converged={out['metadata']['WKB_Levin']['converged']} "
                        f"solves={out['WKB_Levin_data'].evaluations if out['WKB_Levin_data'] else 0}"
                    )
                    with self.subTest(case=case.label()):
                        self.assertLess(rel, self.EXACT_THRESHOLD)
        print(f"\n[oracle 1, exact] total vs constant-w, worst {worst:.3e}:")
        print("\n".join(rows))

    def test_realistic_fixtures(self):
        rows = []
        worst = {"total": 0.0, "smooth": 0.0, "Levin": 0.0, "total/analytic": 0.0}
        for b in B_VALUES:
            for shape in SHAPES:
                for x_resp in X_RESP_VALUES:
                    case = Case(b, shape, x_resp, exact=False)
                    exact = exact_with_the_geometry_of(case).run()
                    out = case.run()
                    A = case.constant_w()["value"]
                    scale = max(
                        abs(exact["numeric_quad"]), abs(exact["WKB_Levin"]), abs(A)
                    )
                    smooth = abs(out["numeric_quad"] - exact["numeric_quad"]) / scale
                    Levin = abs(out["WKB_Levin"] - exact["WKB_Levin"]) / scale
                    total = abs(out["total"] - A) / scale
                    rel = abs(out["total"] - A) / abs(A)
                    worst["smooth"] = max(worst["smooth"], smooth)
                    worst["Levin"] = max(worst["Levin"], Levin)
                    worst["total"] = max(worst["total"], total)
                    worst["total/analytic"] = max(worst["total/analytic"], rel)
                    rows.append(
                        f"  {case.label():<40s} rel(total, analytic)={rel:.3e} |numeric_quad/total|={abs(exact['numeric_quad'] / A):.1f} "
                        f"/scale: smooth-part dev={smooth:.3e} Levin-part dev={Levin:.3e} total dev={total:.3e} "
                        f"solves={out['WKB_Levin_data'].evaluations if out['WKB_Levin_data'] else 0} t={out['compute_time']:.2f}s"
                    )
                    with self.subTest(case=case.label()):
                        self.assertLess(smooth, self.REALISTIC_SMOOTH_THRESHOLD)
                        self.assertLess(Levin, self.REALISTIC_LEVIN_THRESHOLD)
                        self.assertLess(total, self.REALISTIC_TOTAL_THRESHOLD)
        print(
            f"\n[oracle 1, realistic] worst: total vs constant-w {worst['total/analytic']:.3e} relative; "
            f"normalised by scale: smooth part {worst['smooth']:.3e}, Levin part {worst['Levin']:.3e}, total {worst['total']:.3e}"
        )
        print("\n".join(rows))


# =============================================================================================
# acceptance oracle 2: total vs scipy.quad of the exact integrand on a short range
# =============================================================================================


class TestDirectQuadOracle(unittest.TestCase):
    """
    On a short range straddling every hand-over (x_r from ~4 to 60, so quad converges), total
    with exact ingredients must agree with (1 + z_resp) * quad(G_exact f_exact / H^2) in
    log(1+z') to 1e-8. This isolates the partition and the Levin integration from the analytic
    branch's own bessel_phase splines.
    """

    THRESHOLD = 1.0e-8

    def test_short_range(self):
        for b in B_VALUES:
            for shape in SHAPES:
                case = Case(b, shape, 60.0, exact=True)
                cs = sqrt(case.w)
                z_top = z_at_tau(case.model, 4.0 / (shape.r * cs))
                case = Case(b, shape, 60.0, exact=True, z_source_max=z_top)
                out = case.run(rtol=1e-10)
                ref, err = quad(
                    case.integrand_exact,
                    log(1.0 + case.z_resp),
                    log(1.0 + case.z_source_max),
                    limit=2000,
                    epsabs=0.0,
                    epsrel=1e-12,
                )
                ref *= 1.0 + case.z_resp
                rel = abs(out["total"] - ref) / abs(ref)
                regimes = regimes_of(out)
                print(
                    f"\n[oracle 2] {case.label()}: total={out['total']:+.12e} quad={ref:+.12e} rel={rel:.3e} "
                    f"(quad err {err * (1 + case.z_resp) / abs(ref):.1e}) regimes={[''.join(n for n, f in zip('Gqr', r) if f) or '-' for r in regimes]}"
                )
                with self.subTest(case=case.label()):
                    self.assertLess(rel, self.THRESHOLD)
                    # every shape straddles at least one hand-over on this range
                    self.assertGreaterEqual(len(regimes), 2)


# =============================================================================================
# regime coverage, partition structure, GkSourcePolicyData types
# =============================================================================================


class TestPartition(unittest.TestCase):
    def test_every_row_of_the_phase_group_table_is_reached(self):
        """
        Across the acceptance cases every README section 6 row with n >= 1 occurs, including
        "T_q and T_r oscillatory, G smooth". Checked from build_partition (no integration).
        """
        seen = set()
        for b in B_VALUES:
            for shape in SHAPES:
                for x_resp in X_RESP_VALUES:
                    partition = Case(b, shape, x_resp, exact=True).partition()
                    for item in partition["metadata"]["subintervals"]:
                        seen.add(regime_row(tuple(item["regime"])))
        print(f"\n[partition] rows reached: {sorted(seen)}")
        self.assertTrue(ALL_ROWS <= seen, ALL_ROWS - seen)

    def test_subintervals_are_contiguous_descending_and_monotone_in_regime(self):
        for shape in SHAPES:
            case = Case(0.0, shape, 100.0, exact=True)
            partition = case.partition()
            items = partition["metadata"]["subintervals"]
            self.assertAlmostEqual(items[0]["z_max"], case.z_source_max, delta=1e-9)
            self.assertAlmostEqual(items[-1]["z_min"], case.z_resp, delta=1e-9)
            for a, b_ in zip(items[:-1], items[1:]):
                self.assertAlmostEqual(a["z_min"], b_["z_max"], delta=1e-9)
                # once a factor is oscillatory it stays oscillatory as z' descends
                for fa, fb in zip(a["regime"], b_["regime"]):
                    self.assertTrue(fb or not fa)
            self.assertEqual(items[0]["regime"], [False, False, False])
            self.assertEqual(items[0]["method"], "quad")
            self.assertTrue(all(i["method"] == "Levin" for i in items[1:]))
            breakpoints = {bp["factor"] for bp in partition["metadata"]["breakpoints"]}
            self.assertEqual(breakpoints, {"G", "Tq", "Tr"})

    def test_GkSourcePolicyData_types(self):
        """
        type "numeric": G smooth everywhere, so the T-driven rows are the only ones; type "WKB":
        G oscillatory everywhere, so the first sub-interval is already a Levin one.
        """
        shape = SHAPES[1]
        numeric = Case(0.0, shape, 100.0, exact=True, G_type="numeric").partition()
        self.assertTrue(
            all(not item["regime"][0] for item in numeric["metadata"]["subintervals"])
        )
        self.assertEqual(
            [tuple(i["regime"]) for i in numeric["metadata"]["subintervals"]],
            [(False, False, False), (False, False, True), (False, True, True)],
        )
        WKB = Case(0.0, shape, 100.0, exact=True, G_type="WKB").partition()
        self.assertTrue(
            all(item["regime"][0] for item in WKB["metadata"]["subintervals"])
        )
        self.assertEqual(WKB["metadata"]["subintervals"][0]["method"], "Levin")
        # and both integrate against the oracle
        for G_type in ("numeric", "WKB"):
            case = Case(0.0, shape, 100.0, exact=True, G_type=G_type)
            out = case.run()
            A = case.constant_w()["value"]
            rel = abs(out["total"] - A) / abs(A)
            print(f"\n[G type {G_type}] {case.label()}: rel vs constant-w {rel:.3e}")
            self.assertLess(rel, TestAnalyticOracle.EXACT_THRESHOLD)
            if G_type == "numeric":
                self.assertEqual(out["metadata"]["partition"]["G_type"], "numeric")

    def test_equal_wavenumbers(self):
        """q = r: the two T breakpoints coincide and are merged; the q-r group has zero phase."""
        shape = Shape("q=r", k=1.1e4, q=1.0e4, r=1.0e4, G_cross_x=33.0)
        case = Case(0.0, shape, 100.0, exact=True)
        out = case.run()
        regimes = regimes_of(out)
        self.assertEqual(
            regimes, [(False, False, False), (True, False, False), (True, True, True)]
        )
        A = case.constant_w()["value"]
        rel = abs(out["total"] - A) / abs(A)
        print(f"\n[q = r] rel vs constant-w {rel:.3e}")
        self.assertLess(rel, TestAnalyticOracle.EXACT_THRESHOLD)

    def test_outputs_are_populated_as_specified(self):
        case = Case(0.0, SHAPES[0], 100.0, exact=True)
        out = case.run()
        # WKB_quad / WKB_quad_data are gone from the payload as well as the schema
        # (`[09-WKB_quad-columns-are-vestigial]`, closed 2026-09-10)
        self.assertNotIn("WKB_quad", out)
        self.assertNotIn("WKB_quad_data", out)
        self.assertAlmostEqual(
            out["total"], out["numeric_quad"] + out["WKB_Levin"], delta=0.0
        )
        self.assertIsNotNone(out["numeric_quad_data"])
        Levin = out["WKB_Levin_data"]
        subs = out["metadata"]["WKB_Levin"]["subintervals"]
        self.assertEqual(
            Levin.evaluations, sum(g["evaluations"] for s in subs for g in s["groups"])
        )
        self.assertEqual(
            Levin.num_regions, sum(g["regions"] for s in subs for g in s["groups"])
        )
        self.assertAlmostEqual(
            out["WKB_Levin"],
            sum(s["value"] for s in subs),
            delta=1e-12 * abs(out["WKB_Levin"]),
        )
        self.assertAlmostEqual(
            out["metadata"]["WKB_Levin"]["abserr"],
            sum(g["abserr"] for s in subs for g in s["groups"]),
            delta=1e-12 * out["metadata"]["WKB_Levin"]["abserr"],
        )
        self.assertEqual(
            out["metadata"]["WKB_Levin"]["theta_deriv_supplied"], LEVIN_USE_THETA_DERIV
        )
        self.assertIn("partition", out["metadata"])
        self.assertIn("abserr", out["metadata"]["numeric_quad"])
        self.assertIsNone(out["metadata"]["partition"]["Levin_z_unused"])


# =============================================================================================
# seams
# =============================================================================================


class TestSeams(unittest.TestCase):
    def test_artificial_split_of_a_subinterval(self):
        """
        Splitting a Levin sub-interval at an interior point: the two halves sum to the unsplit
        value to 1e-10 (exact ingredients, all-oscillatory regime).
        """
        for b in B_VALUES:
            case = Case(b, SHAPES[0], 980.0, exact=True)
            Tq_f = case.Tk_builder(case.model, case.q.k, *case.Tq_inputs)
            Tr_f = case.Tk_builder(case.model, case.r.k, *case.Tr_inputs)
            cs = sqrt(case.w)
            z_hi = z_at_tau(case.model, 40.0 / (case.shape.r * cs))
            z_lo = case.z_resp
            z_mid = exp(0.5 * (log(1.0 + z_hi) + log(1.0 + z_lo))) - 1.0

            def piece(a, c):
                return phase_group_Levin_integral(
                    case.model,
                    case.k.k,
                    case.q.k,
                    case.r.k,
                    (True, True, True),
                    case.GkPolicy.functions,
                    Tq_f,
                    Tr_f,
                    FakeZ(case.z_resp),
                    max_z=a,
                    min_z=c,
                    atol=1e-25,
                    rtol=1e-10,
                )["value"]

            whole = piece(z_hi, z_lo)
            split = piece(z_hi, z_mid) + piece(z_mid, z_lo)
            rel = abs(whole - split) / abs(whole)
            print(
                f"\n[split] b={b:g}: whole={whole:+.12e} split={split:+.12e} rel={rel:.3e}"
            )
            with self.subTest(b=b):
                self.assertLess(rel, 1.0e-10)

    def test_integrand_continuity_at_the_hand_over(self):
        """
        Just above T_r's hand-over the integrand is G f_spline / H^2 with f from the QuadSource
        spline; just below it is the phase-group sum with T_r in its LG form. On the realistic
        fixtures the two agree to the seam accuracy log 07 measured (~1e-3 of the envelope at
        the hand-over, threshold 2e-3); on exact ingredients to rounding.
        """
        for exact in (True, False):
            for b in B_VALUES:
                # shape "T-first": G hands over below both T, so the regime just below T_r's
                # hand-over is (G smooth, T_q smooth, T_r oscillatory) for both b
                case = Case(b, SHAPES[1], 100.0, exact=exact)
                Tq_f = case.Tk_builder(case.model, case.q.k, *case.Tq_inputs)
                Tr_f = case.Tk_builder(case.model, case.r.k, *case.Tr_inputs)
                z_cross = Tr_f.crossover_z
                # the region just below: G smooth (G hands over lower in this shape), T_q smooth
                partition = case.partition()["metadata"]["subintervals"]
                below = next(
                    item
                    for item in partition
                    if abs(item["z_max"] - z_cross) < 1e-9 * (1.0 + z_cross)
                )
                self.assertEqual(below["regime"], [False, False, True])
                groups = build_phase_groups(
                    (False, False, True),
                    Gk=case.GkPolicy.functions.numeric_Gk,
                    Tq=Tq_f,
                    Tr=Tr_f,
                    model_functions=case.model.functions,
                    w_background=case.model.functions.wBackground,
                )
                # both representations are evaluated AT the hand-over (a node of the source spline
                # -- its last before prompts/handover prompt 12 added the overlap below it -- and
                # the LG region's first sample), so the difference is the seam alone
                log_c = log(1.0 + z_cross)
                H_c = case.model.Hubble(z_cross)
                smooth = (
                    case.GkPolicy.functions.numeric_Gk(log_c, z_is_log=True)
                    * case.source.functions.source(log_c, z_is_log=True)
                    / (H_c * H_c)
                )
                osc = evaluate_sum(groups, log_c)
                scale = max(abs(smooth), evaluate_envelope(groups, log_c))
                rel = abs(smooth - osc) / scale
                print(
                    f"\n[hand-over seam, {'exact' if exact else 'realistic'}, b={b:g}] smooth side {smooth:+.6e}, LG side {osc:+.6e}, |diff|/envelope {rel:.3e}"
                )
                with self.subTest(exact=exact, b=b):
                    self.assertLess(rel, 1.0e-9 if exact else 2.0e-3)


# =============================================================================================
# the realistic flavour is production's construction (prompts/handover prompt 13, B2, Part A)
# =============================================================================================


class TestRealisticFlavourIsProductions(unittest.TestCase):
    """
    prompts/handover prompt 13 §1.4 tests (a)-(c). `Case(exact=False)` builds G's phase with
    `GkSourcePolicyData._build_phase`, each T with `TkSourceFunctions` and no keyword on a table
    `cs_tau`, and the seam as production has it; the two fixture defects A4 found are fixed.
    """

    def test_a_construction(self):
        """
        (a) On one cheap realistic Case, the objects the integral reads (G's from the policy's
        GkSourceFunctions, each T's from build_partition): G's phase is a PrimitivePhase with exact_remainder on, on a TablePrimitive; each T's phase is
        a PrimitivePhase on a TablePrimitive with exact_remainder on; and each T's
        Liouville-Green region starts strictly below its z_init (production's seam).
        """
        case = Case(0.0, SHAPES[0], 100.0, exact=False)
        partition = case.partition()
        # build_partition and evaluate_QuadSource_integral read G from GkPolicy.functions
        G = case.GkPolicy.functions.phase
        self.assertIsInstance(G, PrimitivePhase)
        self.assertIsInstance(G._leading, TablePrimitive)
        self.assertTrue(G.exact_remainder)
        self.assertEqual(G.sign, GK_PHASE_SIGN)
        self.assertEqual(G.z_anchor, case.z_resp)
        lines = [
            f"G: {type(G).__name__} on {type(G._leading).__name__}, exact_remainder "
            f"{G.exact_remainder}, anchored at z_resp={G.z_anchor!r}"
        ]
        for label, F in (("Tq", case.Pq), ("Tr", case.Pr)):
            T = partition["subintervals"][0][label]
            with self.subTest(factor=label):
                self.assertIsInstance(T, TkSourceFunctions)
                self.assertIsInstance(T.phase, PrimitivePhase)
                self.assertIsInstance(T.phase._leading, TablePrimitive)
                self.assertTrue(T.phase.exact_remainder)
                self.assertEqual(T.z_init, F.crossover_z)
                self.assertLess(T.WKB_region[0], T.z_init)
                self.assertEqual(T.WKB_region[0], F.z_switch)
            lines.append(
                f"{label}: {type(T.phase).__name__} on {type(T.phase._leading).__name__}, "
                f"exact_remainder {T.phase.exact_remainder}; WKB_region[0]="
                f"{float(T.WKB_region[0])!r} < z_init={float(T.z_init)!r}"
            )
        print("\n[13 test (a)] " + "; ".join(lines))

    def test_b_table_cs_tau_fixture_covers_z_init(self):
        """
        (b) _TableCsTauFixture on production's seam at a configuration A4 recorded raising:
        A2's ladder at x_resp = 1e4, shape "together", both factors (docs/handover/a4/issues.md
        item 1; realistic_large_x.py's scaled_shape and fixture_x_max, written out). It builds T
        -- the constructor anchors T's phase at z_init, which is what raised -- the table
        evaluates at z_init, z_init is not one of its nodes, and the numeric T evaluates there.
        Above the switch node the Liouville-Green accessors are not defined, as in production.
        """
        w = w_of_b(0.0)
        x_resp = 1.0e4
        base = next(s for s in SHAPES if s.name == "together")
        lam = x_resp / 980.0
        q, r = lam * base.q, lam * base.r
        lines = []
        for label, kk in (("Tq", q), ("Tr", r)):
            with self.subTest(factor=label):
                F = _TableCsTauFixture(
                    w,
                    k=kk,
                    x_max=max(1.0e3, 1.05 * x_resp * kk / r),
                    drop_first_WKB_sample=True,
                )
                z_init = float(F.crossover_z)
                T = tk_fixtures.TkSourceFunctions(
                    F.exact_envelope_model(), F.k_object, *exact_Tk_inputs(F)
                )
                cs_tau = T.phase._leading
                self.assertIsInstance(cs_tau, TablePrimitive)
                self.assertTrue(T.phase.exact_remainder)
                self.assertEqual(T.phase.z_anchor, z_init)
                self.assertLess(F.z_switch, z_init)
                nodes = cs_tau.table.z_nodes
                self.assertGreater(nodes[0], z_init)
                self.assertLess(nodes[-1], z_init)
                self.assertNotIn(z_init, set(float(z) for z in nodes))
                self.assertIsNone(cs_tau.table.node_index(z_init))
                j, p_R = cs_tau.end_partial(z_init)
                self.assertNotEqual(p_R, 0.0)
                # tau_s(z_switch) - tau_s(z_init): conformal time falls as z rises
                span = cs_tau.delta(z_init, F.z_switch)
                self.assertTrue(np.isfinite(span) and span > 0.0)
                self.assertTrue(np.isfinite(T.T(z_init)))
                self.assertTrue(np.isfinite(T.phase.theta_mod_2pi(F.z_switch)))
                lines.append(
                    f"{label} k={kk:.6g}: z_init={z_init!r} off the table's nodes (nearest "
                    f"node {j}, p_R={p_R:.4e}), table {len(nodes)} nodes from "
                    f"{nodes[0]:.6g} to {nodes[-1]:.6g}; switch node {float(F.z_switch)!r}"
                )
        print("\n[13 test (b)] together, x_resp = 1e4: " + "; ".join(lines))

    def test_c_no_zero_width_interval_at_the_anchor(self):
        """
        (c) The realistic G construction on a grid whose last node is one ulp below z_resp
        (what log_grid's round trip gives at most rungs: docs/handover/a4/issues.md item 2) builds
        a tau table whose nodes are distinct in log(1+z), with z_resp its bottom node, and its
        phase evaluates at log(1 + z_resp) and one ulp below it, as phase_group_Levin_integral
        and the Levin driver form them.
        """
        b = 0.0
        w = w_of_b(b)
        model = FakeModel(w)
        shape = SHAPES[0]
        z_resp = z_at_tau(model, 980.0 / (shape.r * sqrt(w)))
        G_crossover_z = z_at_tau(model, shape.G_cross_x / shape.k)
        grid = [
            float(z)
            for z in log_grid(
                1.0 + G_crossover_z, 1.0 + z_resp, PRODUCTION_SAMPLES_PER_LOG10Z
            )
        ]
        grid[-1] = float(np.nextafter(z_resp, -np.inf))
        self.assertEqual(log(1.0 + grid[-1]), log(1.0 + z_resp))
        gk = BesselPhaseGk(shape.k, w, z_resp, model, grid)
        a = log(1.0 + z_resp)
        below = float(np.nextafter(a, -np.inf))
        for u in (a, below):
            with self.subTest(u=u):
                self.assertTrue(np.isfinite(gk.phase.theta_mod_2pi(u, x_is_log=True)))
                self.assertTrue(np.isfinite(gk.phase.raw_theta(u, x_is_log=True)))
                self.assertTrue(
                    np.isfinite(
                        gk.phase.theta_deriv(u, x_is_log=True, log_derivative=True)
                    )
                )
        u_nodes = [log1p(z) for z in gk.tau.table.z_nodes]
        self.assertTrue(all(a > c for a, c in zip(u_nodes[:-1], u_nodes[1:])))
        self.assertEqual(float(gk.tau.table.z_nodes[-1]), z_resp)
        print(
            f"\n[13 test (c)] grid's last node {grid[-1]!r} = z_resp - 1 ulp, z_resp={z_resp!r}; "
            f"table bottom interval {u_nodes[-2] - u_nodes[-1]:.4e} in log(1+z); "
            f"theta_mod_2pi one ulp below log(1+z_resp): "
            f"{gk.phase.theta_mod_2pi(below, x_is_log=True)!r}"
        )


# =============================================================================================
# the hand-over seam in production's shape: no gap, no clamp (prompts/handover prompt 12, B1)
# =============================================================================================


def production_seam_inputs(w: float, k: float, x_max: float = 1.0e3):
    """
    The (Tk_numeric, Tk_WKB) of a production-shaped Fixture: the Liouville-Green row starts at
    the largest grid node below z_init (`drop_first_WKB_sample=True`), and the numeric samples
    continue past z_init (Fixture's default since prompt 12).
    """
    return exact_Tk_inputs(Fixture(w, k=k, x_max=x_max, drop_first_WKB_sample=True))


class _ShortenedLG:
    """A TkSourceFunctions whose Liouville-Green region is declared to start at `z_top`."""

    def __init__(self, functions, z_top: float):
        self._functions = functions
        self.WKB_region = (z_top, functions.WKB_region[1])

    def __getattr__(self, name):
        return getattr(self._functions, name)


class TestHandOverSeam(unittest.TestCase):
    """
    Before prompts/handover prompt 12 the partition broke each T at z_init, the Liouville-Green
    row's first sample sat up to one grid step below it (production's shape, which
    Fixture(drop_first_WKB_sample=True) reproduces) and the numeric spline stopped at it, so no
    accessor was evaluable in between and the integral clamped across the gap -- 5.1e-3 of the
    total for a one-step gap (board issue [08-handover-clamp-error]). The break is now the switch
    node, both representations cover their sub-intervals, and a shortfall raises.
    """

    def test_f_partition_records_no_gap_and_a_shortened_representation_raises(self):
        """
        prompts/handover prompt 12 (B1), section 4.2 test (f). build_partition on production-
        shaped fixtures: breakpoints at the switch nodes, every representation covering its
        sub-interval, no gap recorded anywhere, and the hand-over record in its place. A
        representation shortened by one node raises, naming the factor, the sub-interval and the
        region.
        """
        b = 0.0
        w = w_of_b(b)
        shape = SHAPES[0]
        case = Case(b, shape, 100.0, exact=False)
        case.Tq_inputs = production_seam_inputs(w, shape.q)
        case.Tr_inputs = production_seam_inputs(w, shape.r)
        Fq = Fixture(w, k=shape.q, drop_first_WKB_sample=True)
        Fr = Fixture(w, k=shape.r, drop_first_WKB_sample=True)

        partition = case.partition()
        metadata = partition["metadata"]

        # no gap anywhere: the clamp's records are gone ...
        self.assertNotIn("max_clamp_gap_log1pz", metadata)
        for record in metadata["subintervals"]:
            self.assertNotIn("clamp_gaps_log1pz", record)
        for item in partition["subintervals"]:
            self.assertNotIn("gaps", item)

        # ... the hand-over record is in their place ...
        breakpoints = {bp["factor"]: bp["z"] for bp in metadata["breakpoints"]}
        for label, F in (("Tq", Fq), ("Tr", Fr)):
            record = metadata["handover"][label]
            self.assertEqual(record["z_init"], F.crossover_z)
            self.assertEqual(record["z_switch"], F.z_switch)
            self.assertLess(record["z_switch"], record["z_init"])
            self.assertEqual(breakpoints[label], F.z_switch)
            self.assertEqual(
                [r["z"] for r in record["handover_continuity"]],
                F.z_numeric_below[: DECIDED_OVERLAP_NODES + 1],
            )

        # ... and every representation covers its sub-interval, measured in log(1+z')
        worst = 0.0
        source_max, source_min = case.source.numeric_region
        for item in partition["subintervals"]:
            log_hi = log(1.0 + item["z_max"])
            log_lo = log(1.0 + item["z_min"])
            for label, osc in zip(("Tq", "Tr"), item["regime"][1:]):
                functions = item[label]
                if osc:
                    gap = log_hi - log(1.0 + functions.WKB_region[0])
                else:
                    gap = log(1.0 + functions.numeric_region[1]) - log_lo
                worst = max(worst, gap)
            if item["method"] == "quad":
                worst = max(worst, log(1.0 + source_min) - log_lo)
        print(
            f"\n[B1 partition] {len(partition['subintervals'])} sub-intervals; largest "
            f"shortfall of any representation {worst:.3e} in log(1+z') (MIN_SUBINTERVAL_LOG_WIDTH "
            f"{MIN_SUBINTERVAL_LOG_WIDTH:.1e}); switch nodes Tq {Fq.z_switch:.10g} < z_init "
            f"{Fq.crossover_z:.10g}, Tr {Fr.z_switch:.10g} < z_init {Fr.crossover_z:.10g}"
        )
        self.assertLessEqual(worst, MIN_SUBINTERVAL_LOG_WIDTH)

        Tq_f = partition["subintervals"][0]["Tq"]
        Tr_f = partition["subintervals"][0]["Tr"]

        # the source spline shortened by one node: it ends at the node just above the earlier
        # switch node, which it then no longer reaches
        earlier_switch = max(Fq.z_switch, Fr.z_switch)
        grid = [z.z for z in case.source.z_sample]
        shortened = FakeQuadSource(
            case.q.k,
            case.r.k,
            [z for z in grid if z > earlier_switch],
            case.f_exact,
            case.source.crossover_z_q,
            case.source.crossover_z_r,
        )
        with self.assertRaises(RuntimeError) as ctx:
            build_partition(
                case.GkPolicy, Tq_f, Tr_f, shortened, case.z_resp, case.z_source_max
            )
        message = str(ctx.exception)
        print(f"[B1 partition] source spline one node short: {message}")
        self.assertIn("QuadSource spline of f", message)
        self.assertIn("sub-interval bottom", message)

        # Tr's Liouville-Green representation shortened by one node: it starts at the stored
        # sample below the switch node
        with self.assertRaises(RuntimeError) as ctx:
            build_partition(
                case.GkPolicy,
                Tq_f,
                _ShortenedLG(Tr_f, Fr.z_WKB[1]),
                case.source,
                case.z_resp,
                case.z_source_max,
            )
        message = str(ctx.exception)
        print(f"[B1 partition] Tr's LG region one node short: {message}")
        self.assertIn("Liouville-Green representation of Tr", message)
        self.assertIn("sub-interval top", message)
        self.assertIn(f"{Fr.z_WKB[1]:.5g}", message)

    # docs/handover/REALISTIC-LARGE-X.md Table 2 (A2, measured on the pre-B1 tree c414451 plus
    # the script): shape T-first, x_resp = 980, b = 0, N + 9/8 of the realistic cells against
    # Kohri & Terada eq. (22) and the head at 50 digits, with each cell's own declared error.
    A2_T_FIRST_980_CLOSED = +3.387e-04  # seam closed; declared error 9.2e-09
    A2_T_FIRST_980_OPEN = -3.574e-03  # seam open (clamped); declared error 9.1e-09
    # Table 3: the clamp term on realistic ingredients, open - closed
    A2_T_FIRST_980_CLAMP_TERM = -3.913e-03

    def test_g_production_seam_reproduces_the_representation_term_not_the_clamp(self):
        """
        prompts/handover prompt 12 (B1), section 4.2 test (g). End to end on the realistic
        fixture with the seam as production has it -- both Liouville-Green rows starting at the
        largest grid node below z_init, both numeric rows running past it -- `total` against the
        exact reference, as N + 9/8 = KT_NORM total / predicted + 9/8.

        The configuration is A2's (docs/handover/realistic_large_x.py, run_cell at lam = 1):
        shape T-first at x_resp = 980, b = 0, the fixtures' x_max from its fixture_x_max rule and
        its tolerances (1e-45, 1e-12). T-first because both transfer functions hand over inside
        the range there (A2 recorded a gap for both), and it is the cheaper of the two shapes
        for which that holds.

        What it must reproduce is A2's representation term, not its clamp term. Before B1 the
        same production-shaped seam was clamped and gave A2's "open" cell, -3.574e-3, a clamp
        term of -3.913e-3; with the seam closed by construction A2 measured +3.387e-4, the
        representation floor of the realistic flavour. B1 is not the closed cell bit for bit:
        it switches one grid node lower and moves the numeric T and source splines' end
        intervals off the seam, and docs/handover/HANDOVER-B1.md attributes the difference. So
        the tolerance is the representation term's own size, |A2 closed| = 3.387e-4: B1 must
        sit no further from the reference than the closed cell did, which puts it more than
        ten times closer to the reference than the clamped cell.

        The references' own errors are far below that tolerance and do not enter it (README
        section 5 rule 8): eq. (22) in double precision is good to its returned total_error
        (1.7e-14 of total here; asserted below 1e-3 of the tolerance), and A2's closed cell
        carries a declared error of 9.2e-9.
        """
        b = 0.0
        w = w_of_b(b)
        shape = next(s for s in SHAPES if s.name == "T-first")
        x_resp = 980.0
        x_max = {
            kk: max(1.0e3, 1.05 * x_resp * kk / shape.r) for kk in (shape.q, shape.r)
        }

        saved = dict(Case._fixtures)
        try:
            for kk in (shape.q, shape.r):
                Case._fixtures[(w, kk)] = Fixture(w, k=kk, x_max=x_max[kk])
            case = Case(b, shape, x_resp, exact=False)
        finally:
            Case._fixtures.clear()
            Case._fixtures.update(saved)

        case.Tq_inputs = production_seam_inputs(w, shape.q, x_max[shape.q])
        case.Tr_inputs = production_seam_inputs(w, shape.r, x_max[shape.r])
        out = case.run(atol=1.0e-45, rtol=1.0e-12)

        tau = case.model.functions.tau
        reference = KT.total_from_I_RD(
            shape.k, shape.q, shape.r, tau(case.z_resp), tau(case.z_source_max)
        )
        N_plus = KT.KT_NORM * out["total"] / reference["total"] - KT.KT_NORM
        reference_error = reference["total_error"] / abs(reference["total"])
        handover = out["metadata"]["partition"]["handover"]

        tolerance = abs(self.A2_T_FIRST_980_CLOSED)
        print(
            f"\n[B1 end to end, T-first, x_resp = 980, production seam] N + 9/8 = {N_plus:+.4e} "
            f"(eq. (22) reference error {reference_error:.1e}); A2 closed "
            f"{self.A2_T_FIRST_980_CLOSED:+.3e}, A2 open {self.A2_T_FIRST_980_OPEN:+.3e}; "
            f"switch nodes Tq {handover['Tq']['z_switch']:.8g} (z_init "
            f"{handover['Tq']['z_init']:.8g}), Tr {handover['Tr']['z_switch']:.8g} (z_init "
            f"{handover['Tr']['z_init']:.8g})"
        )

        # the seam is production's: both factors switch below z_init, and nothing was clamped
        for label in ("Tq", "Tr"):
            self.assertLess(handover[label]["z_switch"], handover[label]["z_init"])
        self.assertNotIn("max_clamp_gap_log1pz", out["metadata"]["partition"])

        self.assertLess(reference_error, 1.0e-3 * tolerance)
        self.assertLess(abs(N_plus), tolerance)
        # ... and so it is not the clamped cell
        self.assertGreater(
            abs(N_plus - self.A2_T_FIRST_980_OPEN),
            0.5 * abs(self.A2_T_FIRST_980_CLAMP_TERM),
        )

    def test_LG_row_that_skips_the_switch_node_raises(self):
        """
        A Liouville-Green row whose first sample is not the largest grid node below z_init has
        skipped the switch node. Before prompt 12 this was a gap of several grid steps, beyond
        the clamp's tolerance; there is no tolerance now, and TkSourceFunctions refuses it.
        """
        b = 0.0
        shape = SHAPES[0]
        case = Case(b, shape, 100.0, exact=False)
        Tk_numeric, Tk_WKB = case.Tr_inputs
        # drop one WKB sample: the row starts at the switch node (production's seam), so its
        # first sample is then the node below it, two grid steps below z_init and still among
        # the numeric samples. (Dropping more than NUMERIC_NODES_BELOW_INIT - 1 runs past the
        # stored numeric nodes, and TkSourceFunctions refuses earlier, with "is not among the
        # stored numeric samples"; prompts/handover prompt 13 moved this test from five to one,
        # on the user's ruling at its Part A stop.)
        Tk_WKB._values = Tk_WKB.values[1:]
        with self.assertRaises(RuntimeError) as ctx:
            case.run()
        self.assertIn(
            "largest numeric grid node strictly below z_init", str(ctx.exception)
        )

    def test_response_below_the_LG_samples_raises(self):
        shape = SHAPES[0]
        case = Case(0.0, shape, 100.0, exact=False)
        Tk_numeric, Tk_WKB = case.Tr_inputs
        # keep only the first 60 LG samples (x_r up to ~76, above the response at x_r = 100)
        Tk_WKB._values = Tk_WKB.values[:60]
        with self.assertRaises(RuntimeError) as ctx:
            case.run()
        self.assertIn(
            "lies below the lowest Liouville-Green sample", str(ctx.exception)
        )


# =============================================================================================
# old-regime regression
# =============================================================================================


def load_pre_commit_module():
    """
    The pre-commit ComputeTargets/QuadSourceIntegral.py (PRE_COMMIT_SHA), loaded as a module
    from `git show`. Returns None if git or the object is unavailable.
    """
    try:
        text = subprocess.run(
            ["git", "show", f"{PRE_COMMIT_SHA}:ComputeTargets/QuadSourceIntegral.py"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    # the package replaced SGK's layer in dk-and-rpk-migration 04, and Datastore/__init__.py is
    # now empty (U3), so the old file's one layer import is pointed at the package
    old_import = "from Datastore import DatastoreObject\n"
    if text.count(old_import) != 1:
        raise AssertionError(
            f"expected one {old_import.strip()!r} in the pre-commit file, "
            f"found {text.count(old_import)}"
        )
    text = text.replace(old_import, "from datastorekit import DatastoreObject\n")
    with tempfile.NamedTemporaryFile("w", suffix="_old_qsi.py", delete=False) as fh:
        fh.write(text)
        path = fh.name
    spec = importlib.util.spec_from_file_location("old_QuadSourceIntegral", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestOldRegimeRegression(unittest.TestCase):
    """
    With both T super-horizon throughout (T = 1, dT/dz = 0 exactly, f = alpha), the pre-commit
    numeric_quad_integral + WKB_Levin_integral (the "G only" Levin row, the only one the old code
    implemented) and the new total agree to 1e-10. The old functions are run from the pre-commit
    file at PRE_COMMIT_SHA.
    """

    def test_G_only_case_reproduces_the_pre_commit_total(self):
        old = load_pre_commit_module()
        if old is None:
            self.skipTest("pre-commit QuadSourceIntegral.py not available from git")

        b = 0.0
        w = w_of_b(b)
        model = FakeModel(w)
        # q = r = 1e4 five to six e-folds super-horizon; k = 1e8 so that G turns over ~7 cycles
        Fq = Case.fixture(w, 1.0e4)
        z_top = exp(log(1.0 + Fq.z_numeric[0]) + 1.0) - 1.0
        z_resp = Fq.z_numeric[0] * 1.0001
        k_G = 1.0e8
        shape = Shape("regression", k=k_G, q=1.0e4, r=1.0e4, G_cross_x=1.0)
        # TkSourceFunctions (exact=False) return T = 1, dT/dz = 0 exactly above their grids, so
        # that f = alpha exactly on both sides of the comparison; G is exact
        case = Case(b, shape, 980.0, exact=False, z_source_max=z_top)
        # override the response redshift and the Green's function accordingly
        case.z_resp = z_resp
        case.G_crossover_z = z_at_tau(model, 40.0 / k_G)
        gk = ExactGk(k_G, w, z_resp, model)
        whole = (z_top, z_resp)
        case.GkPolicy = FakeGkPolicy(gk, "mixed", case.G_crossover_z, whole, whole)
        alpha = source_function(1.0, 1.0, 0.0, 0.0, 0.0, w)["source"]

        class ConstantSource(FakeQuadSource):
            def __init__(self):
                self.q = case.q.k
                self.r = case.r.k
                self.z_sample = FakeZSample(log_grid(1.0 + z_top, 1.0 + z_resp, 100))
                self.numeric_region = (z_top, z_resp)
                self.crossover_z_q = None
                self.crossover_z_r = None
                self.functions = QuadSourceFunctions(
                    source=lambda x, z_is_log=False: alpha,
                    numeric_region=self.numeric_region,
                )

        case.source = ConstantSource()
        # the T fixtures' crossovers lie far below z_resp, so both T are smooth (T = 1) throughout
        new = case.run(rtol=1e-10)
        self.assertEqual(regimes_of(new), [(False, False, False), (True, False, False)])

        z_cross = case.G_crossover_z
        old_numeric = old.numeric_quad_integral(
            model,
            case.k.k,
            case.q.k,
            case.r.k,
            case.source,
            case.GkPolicy,
            FakeZ(z_resp),
            max_z=z_top,
            min_z=z_cross,
            atol=1e-25,
            rtol=1e-10,
        )
        old_Levin = old.WKB_Levin_integral(
            model,
            case.k.k,
            case.q.k,
            case.r.k,
            case.source,
            case.GkPolicy,
            FakeZ(z_resp),
            max_z=z_cross,
            min_z=z_resp,
            atol=1e-25,
            rtol=1e-10,
        )
        old_total = old_numeric["value"] + old_Levin["value"]
        rel = abs(new["total"] - old_total) / abs(old_total)
        theta_span = abs(
            gk.phase.raw_theta(log(1.0 + z_cross), x_is_log=True)
            - gk.phase.raw_theta(log(1.0 + z_resp), x_is_log=True)
        )
        print(
            f"\n[old-regime regression] theta_G span {theta_span / (2 * np.pi):.1f} cycles; "
            f"old total {old_total:+.12e} (numeric {old_numeric['value']:+.6e}, Levin {old_Levin['value']:+.6e}), "
            f"new total {new['total']:+.12e} (numeric {new['numeric_quad']:+.6e}, Levin {new['WKB_Levin']:+.6e}); rel {rel:.3e}"
        )
        self.assertLess(rel, 1.0e-10)
        self.assertLess(
            abs(new["numeric_quad"] - old_numeric["value"]) / abs(old_numeric["value"]),
            1.0e-12,
        )


# =============================================================================================
# compute() payload check
# =============================================================================================


class TestComputePayload(unittest.TestCase):
    def test_missing_transfer_function_keys_raise_RuntimeError_naming_them(self):
        class Tol:
            tol = 1e-8

        class Policy:
            store_id = 9

        qsi = QuadSourceIntegral(
            None,
            model=None,
            policy=Policy(),
            quad_policy=Policy(),
            z_response=FakeZ(10.0),
            z_source_max=FakeZ(1e5),
            k=FakeExitTime(1.0, 1, None),
            q=FakeExitTime(1.0, 2, None),
            r=FakeExitTime(1.0, 3, None),
            atol=Tol(),
            rtol=Tol(),
            source_serial=4,
            data_serial=5,
            Tq_numeric_serial=6,
            Tq_WKB_serial=7,
            Tr_numeric_serial=8,
            Tr_WKB_serial=9,
        )
        payload = {
            "source": None,
            "GkPolicy": None,
        }
        with self.assertRaises(RuntimeError) as ctx:
            qsi.compute(payload)
        message = str(ctx.exception)
        for key in ("Tq_numeric", "Tq_WKB", "Tr_numeric", "Tr_WKB"):
            self.assertIn(key, message)
        self.assertNotIsInstance(ctx.exception, KeyError)


# =============================================================================================
# prompt 09: error bound, tolerance plumbing, region guards, schema
# =============================================================================================


class TestErrorBound(unittest.TestCase):
    """
    B8/QI-11. `total_abserr` is the linear sum of every sub-interval's absolute error estimate
    (scipy's on the all-smooth sub-intervals, the Levin driver's on the rest), already scaled by
    (1 + z_response). It is a bound on the *quadrature* error and on nothing else: the error of
    the ingredients -- the QuadSource spline of f, the Liouville-Green closed forms, the
    re-splined phases, the hand-over clamp -- is not visible to either integrator, and neither
    is the constant-w value's own phase/modulus-spline floor. So `total_abserr` does not bound
    |total - constant-w|; the ratio is reported here and is ~1e0-1e4 (see the log). What is
    asserted instead is what the number claims: re-running the same integral at a much tighter
    rtol moves `total` by less than the two runs' bounds allow.
    """

    QUADRATURE_BOUND_FRACTION = 1.0e-5

    def test_abserr_is_positive_sums_the_parts_and_is_small(self):
        rows = []
        worst_ratio = {"exact": 0.0, "realistic": 0.0}
        worst_fraction = 0.0
        not_converged = []
        for exact in (True, False):
            for b in B_VALUES:
                for shape in SHAPES:
                    for x_resp in X_RESP_VALUES:
                        case = Case(b, shape, x_resp, exact=exact)
                        out = case.run()
                        err = out["total_abserr"]
                        parts = (
                            out["metadata"]["numeric_quad"]["abserr"]
                            + out["metadata"]["WKB_Levin"]["abserr"]
                        )
                        dev = abs(out["total"] - case.constant_w()["value"])
                        ratio = dev / err
                        fraction = err / abs(out["total"])
                        key = "exact" if exact else "realistic"
                        worst_ratio[key] = max(worst_ratio[key], ratio)
                        worst_fraction = max(worst_fraction, fraction)
                        if not out["total_converged"]:
                            not_converged.append(case.label())
                        rows.append(
                            f"  {case.label():<40s} abserr={err:.3e} (quad {out['metadata']['numeric_quad']['abserr']:.2e} "
                            f"+ Levin {out['metadata']['WKB_Levin']['abserr']:.2e}) = {fraction:.2e} of |total|; "
                            f"|total-analytic|/abserr={ratio:.3e} converged={out['total_converged']} "
                            f"phase_limited={out['total_phase_limited']}"
                        )
                        with self.subTest(case=case.label()):
                            self.assertGreater(err, 0.0)
                            self.assertAlmostEqual(err, parts, delta=1e-15 * parts)
                            # the quadrature bound is a small fraction of the value: if it were
                            # not, the integrator would be telling us it had failed
                            self.assertLess(fraction, self.QUADRATURE_BOUND_FRACTION)
                            self.assertIsInstance(out["total_converged"], bool)
                            self.assertIsInstance(out["total_phase_limited"], bool)
        print(
            f"\n[error bound] total_abserr: worst |total-analytic|/abserr {worst_ratio['exact']:.3e} (exact), "
            f"{worst_ratio['realistic']:.3e} (realistic); worst abserr/|total| {worst_fraction:.3e}; "
            f"{len(not_converged)} of 36 cases report total_converged=False:"
        )
        print("\n".join(rows))

    def test_abserr_bounds_the_quadrature_error(self):
        """
        The meaning of the bound: |total(rtol=1e-8) - total(rtol=1e-11)| must be within the sum
        of the two runs' reported bounds. Exact ingredients, so that only the integrators move.
        """
        rows = []
        worst = 0.0
        for b in B_VALUES:
            for shape in SHAPES:
                for x_resp in X_RESP_VALUES:
                    case = Case(b, shape, x_resp, exact=True)
                    loose = case.run(rtol=1e-8)
                    tight = case.run(rtol=1e-11)
                    dev = abs(loose["total"] - tight["total"])
                    bound = loose["total_abserr"] + tight["total_abserr"]
                    worst = max(worst, dev / bound)
                    rows.append(
                        f"  {case.label():<36s} |Delta total|={dev:.3e} bound={bound:.3e} ratio={dev / bound:.3e}"
                    )
                    with self.subTest(case=case.label()):
                        self.assertLessEqual(dev, bound)
        print(f"\n[error bound] rtol 1e-8 vs 1e-11, worst ratio {worst:.3e}:")
        print("\n".join(rows))


class TestTolerancePlumbing(unittest.TestCase):
    """B5/QI-8 and B6/QI-9: every tolerance the analytic branch uses is the caller's."""

    ATOL = 3.25e-23
    RTOL = 7.5e-9

    def _call(self, case):
        B05, B25 = case.bessel_phase_data()
        return analytic_integral(
            case.model,
            case.k.k,
            case.q.k,
            case.r.k,
            FakeZ(case.z_resp),
            max_z=FakeZ(case.z_source_max),
            min_z=FakeZ(case.z_resp),
            b=case.b,
            Bessel_0pt5=B05,
            Bessel_2pt5=B25,
            rtol=self.RTOL,
            atol=self.ATOL,
        )

    def test_analytic_integral_forwards_its_tolerances(self):
        case = Case(0.0, SHAPES[0], 100.0, exact=True)
        seen = []
        real = cwi_module._three_bessel_integrals

        def spy(*args, **kwargs):
            seen.append((kwargs["nu_type"], kwargs["atol"], kwargs["rtol"]))
            return real(*args, **kwargs)

        with patch.object(cwi_module, "_three_bessel_integrals", spy):
            self._call(case)

        print(f"\n[tolerances] _three_bessel_integrals saw {seen}")
        self.assertEqual(len(seen), 2)
        self.assertEqual({nu for nu, _, _ in seen}, {"0pt5", "2pt5"})
        for nu_type, atol, rtol in seen:
            with self.subTest(nu_type=nu_type):
                self.assertEqual(atol, self.ATOL)
                self.assertEqual(rtol, self.RTOL)

    def test_every_analytic_Levin_call_uses_the_same_tolerances(self):
        """
        The Y3 call used to pass the module constants LEVIN_ABSERR / LEVIN_RELERR while its
        seven siblings passed the caller's, making the four cancelling phase groups' error bars
        non-uniform. All eight now agree, and the constants are gone.
        """
        for module in (qsi_module, cwi_module):
            self.assertFalse(hasattr(module, "LEVIN_ABSERR"))
            self.assertFalse(hasattr(module, "LEVIN_RELERR"))

        case = Case(0.0, SHAPES[0], 100.0, exact=True)
        seen = []
        real = cwi_module.adaptive_levin_sincos

        def spy(*args, **kwargs):
            seen.append((kwargs["notify_label"], kwargs["atol"], kwargs["rtol"]))
            return real(*args, **kwargs)

        with patch.object(cwi_module, "adaptive_levin_sincos", spy):
            self._call(case)

        labels = sorted(label for label, _, _ in seen)
        print(f"\n[tolerances] analytic Levin calls: {labels}")
        # both three-Bessel calls take the Levin branch on this case, so all eight groups of
        # each are exercised
        self.assertEqual(len(seen), 16)
        self.assertTrue(any(label.endswith("Y3") for label, _, _ in seen))
        self.assertEqual(
            {(atol, rtol) for _, atol, rtol in seen}, {(self.ATOL, self.RTOL)}
        )


# =============================================================================================
# the three-Bessel phase groups of _three_bessel_Levin (prompts/qsi-phase-groups prompt 01)
#
# The reference below is 60-digit mpmath evaluated at the *exact* products m_i eta, not at the
# doubles fl(m_i eta), and that distinction is what makes the measurement mean anything. The true
# group phase is
#
#     Theta(eta) = sum_i e_i theta_i(m_i . eta) = K eta + C + sum_i e_i r_i(m_i . eta),
#
# and a route that forms fl(m_i eta) for each leading term commits an error ~eps m_i eta with unit
# sensitivity, because theta' -> 1. A reference taken at fl(m_i eta) would hide exactly the error
# the restructure removes.
#
# Both helpers rely on |r| <= pi, which holds at the orders this call site uses (nu = 1/2 + b and
# 5/2 + b, so r(x_0) <= 1.18 rad); the principal argument *is* the tail-continuous residual there.
# Do not raise the orders without re-checking that -- the same standing note as
# LiouvilleGreen/tests/test_three_bessel.py's phase-group block, which these helpers mirror.
# =============================================================================================

EPS = float(np.finfo(np.float64).eps)

PHASE_GROUP_DPS = 60

#: b = 0, so c_s = sqrt(1/3) and the orders are nu = 1/2 (the Green's function) and nu = 5/2 (both
#: transfer functions, as the "2pt5" call of _three_bessel_integrals uses them).
PHASE_GROUP_B = 0.0
PHASE_GROUP_ORDERS = (0.5, 2.5, 2.5)

#: The (+, -, -) group -- "group4" in _three_bessel_Levin -- whose K = k - q c_s - r c_s is the one
#: that can cancel. The other three carry a K of order max(k, q c_s, r c_s) and are the "generic"
#: case by construction.
PHASE_GROUP_SIGNS = (1.0, -1.0, -1.0)

#: The top of the sampling range in the Bessel argument. main.py builds these splines out to
#: x ~ 1e9 in production (see _check_bessel_order's abscissa comment), so that is where the
#: measurement is taken rather than at the 1e12 of the sibling module's own tests.
PHASE_GROUP_X_MAX = 1.0e9


def _phase_group_coefficients():
    """
    ``(label -> (k, q c_s, r c_s))`` for the two cases prompt 01 asks for, in the coefficient
    triple _three_bessel_Levin itself forms.

    The near-resonant triple is built by *choosing k to be the double* ``fl(q c_s + r c_s)``, which
    is how a resonance actually arises here: q c_s and r c_s are already rounded products, so the
    residual K = fl(a + b) - a - b is the rounding of their sum and nothing better is available.
    For these two coefficients that sum happens to be exactly representable, so K comes out exactly
    0.0 and the test asserts it; for a general pair it would be ~ulp(a + b), i.e. |K| / max ~ 1e-16,
    and the measurement below is insensitive to which of the two it is.
    """
    cs = sqrt((1.0 - PHASE_GROUP_B) / (1.0 + PHASE_GROUP_B) / 3.0)

    q_coeff = 1.0e4 * cs
    r_coeff = 1.2e4 * cs
    return {
        "near-resonant": (q_coeff + r_coeff, q_coeff, r_coeff),
        "generic": (1.0e4, q_coeff, r_coeff),
    }


def _phase_group_reference(coefficients, eta, as_mpf=False):
    """
    ``(Theta(eta), dTheta/dlog eta)`` as doubles, from 60-digit mpmath at the exact products.

    With ``as_mpf`` they are returned as mpmath numbers instead: a bounded angle
    (``theta_mod_2pi``) must be scored against the unrounded phase reduced modulo 2 pi in mpmath,
    since a double holding a phase of size |K| eta is itself rounded by up to half an ulp of it.

    ``theta = y + c_nu + r`` with ``r`` the principal value of ``atan2(J, -Y) - (y + c_nu)``;
    ``theta' = (2/pi)/(y (J^2 + Y^2))`` is the exact Wronskian oracle, and
    ``dTheta/dlog eta = sum_i e_i (m_i eta) theta_i'(m_i eta)``. At 60 digits the cancellation of
    the leading terms costs a dozen digits out of sixty, so the reference does not have to be
    clever in the way the object under test does.
    """
    import mpmath

    with mpmath.workdps(PHASE_GROUP_DPS):
        eta_mp = mpmath.mpf(float(eta))
        theta = mpmath.mpf(0)
        theta_log_deriv = mpmath.mpf(0)

        for nu, coefficient, sign in zip(
            PHASE_GROUP_ORDERS, coefficients, PHASE_GROUP_SIGNS
        ):
            y = mpmath.mpf(float(coefficient)) * eta_mp
            J = mpmath.besselj(nu, y, maxterms=10**7, maxprec=10**6)
            Y = mpmath.bessely(nu, y, maxterms=10**7, maxprec=10**6)

            c_nu = mpmath.pi / 4 - mpmath.pi * mpmath.mpf(nu) / 2
            residual = mpmath.atan2(J, -Y) - (y + c_nu)
            residual = residual - 2 * mpmath.pi * mpmath.floor(
                residual / (2 * mpmath.pi)
            )
            if residual > mpmath.pi:
                residual = residual - 2 * mpmath.pi

            theta = theta + sign * (y + c_nu + residual)
            theta_log_deriv = theta_log_deriv + sign * (2 / mpmath.pi) / (J * J + Y * Y)

        if as_mpf:
            return theta, theta_log_deriv
        return float(theta), float(theta_log_deriv)


def _legacy_qsi_group(phases, coefficients):
    """
    The route prompt 01 replaced, kept here verbatim in form so the improvement is re-measured on
    every run rather than quoted from a log: the group phase as a signed sum of three independently
    reconstructed ``raw_theta`` values, and its bounded angle as a signed sum of three bounded
    angles. These are ``phase4`` / ``phase4_mod_2pi`` of _three_bessel_Levin as they stood before
    that prompt.

    ``theta_deriv`` has no pre-prompt counterpart at all -- the eight calls supplied none, so the
    Levin driver spectrally differentiated the raw phase above. The legacy derivative returned here
    is the signed sum of the three constituents' own log-derivatives, i.e. the best the old route
    could have done had it supplied one, and it therefore *flatters* what was actually shipped.
    """
    (phase_Gk, phase_Tk_q, phase_Tk_r) = phases
    (c1, c2, c3) = coefficients
    (_, e_q, e_r) = PHASE_GROUP_SIGNS

    def theta(log_eta):
        eta = np.exp(log_eta)
        return (
            phase_Gk.raw_theta(c1 * eta)
            + e_q * phase_Tk_q.raw_theta(c2 * eta)
            + e_r * phase_Tk_r.raw_theta(c3 * eta)
        )

    def theta_mod_2pi(log_eta):
        eta = np.exp(log_eta)
        return (
            phase_Gk.theta_mod_2pi(c1 * eta)
            + e_q * phase_Tk_q.theta_mod_2pi(c2 * eta)
            + e_r * phase_Tk_r.theta_mod_2pi(c3 * eta)
        )

    def theta_deriv(log_eta):
        eta = np.exp(log_eta)
        return (
            phase_Gk.theta_deriv(c1 * eta, log_derivative=True)
            + e_q * phase_Tk_q.theta_deriv(c2 * eta, log_derivative=True)
            + e_r * phase_Tk_r.theta_deriv(c3 * eta, log_derivative=True)
        )

    return theta, theta_mod_2pi, theta_deriv


class TestThreeBesselPhaseGroups(unittest.TestCase):
    """
    _three_bessel_Levin's phase assembly (prompts/qsi-phase-groups prompt 01).

    Its eight adaptive_levin_sincos calls used to build each group twice over by summation -- once
    from three raw_theta values, once from three theta_mod_2pi values -- and supplied neither a
    theta_deriv nor a theta_abserr. They now pass LiouvilleGreen.three_bessel_integrals'
    BesselPhaseGroup, which holds the group as K eta + C + R(eta).
    """

    def _build(self, coefficients):
        """
        The three phase objects as _three_bessel_Levin holds them -- one for the Green's function
        and *one shared object* for both transfer factors, evaluated at two different coefficients
        -- and the sampling grid in eta.
        """
        eta_max = PHASE_GROUP_X_MAX / max(coefficients)

        phase_Gk = bessel_phase(PHASE_GROUP_ORDERS[0], 1.1 * coefficients[0] * eta_max)[
            "phase"
        ]
        phase_Tk = bessel_phase(
            PHASE_GROUP_ORDERS[1], 1.1 * max(coefficients[1], coefficients[2]) * eta_max
        )["phase"]
        phases = (phase_Gk, phase_Tk, phase_Tk)

        # every factor must be inside its own domain, i.e. eta >= min_x_i / m_i
        eta_lo = max(
            phase.min_x / coefficient
            for phase, coefficient in zip(phases, coefficients)
        )
        grid = np.logspace(np.log10(1.0001 * eta_lo), np.log10(eta_max), 31)
        return phases, grid

    # -- the four keys -------------------------------------------------------------------------

    def test_every_analytic_Levin_call_supplies_all_four_phase_keys(self):
        """
        The test that would have caught the gap. Mirrors
        TestTolerancePlumbing.test_every_analytic_Levin_call_uses_the_same_tolerances: the same
        spy captures all sixteen calls (eight groups x two nu_types) of one analytic_integral.

        "theta" stays in the dict, and once "theta_mod_2pi" and "theta_deriv" are both present the
        driver uses it only for routing, through differences, never for a value (prompts/
        levin-phase-floor/07a, sections 1.1 and 10) -- it is not optional, and
        _Basis_SinCos.__init__ raises without it.
        """
        case = Case(0.0, SHAPES[0], 100.0, exact=True)
        B05, B25 = case.bessel_phase_data()

        seen = []
        real = cwi_module.adaptive_levin_sincos

        def spy(*args, **kwargs):
            seen.append((kwargs["notify_label"], frozenset(kwargs["theta"].keys())))
            return real(*args, **kwargs)

        with patch.object(cwi_module, "adaptive_levin_sincos", spy):
            analytic_integral(
                case.model,
                case.k.k,
                case.q.k,
                case.r.k,
                FakeZ(case.z_resp),
                max_z=FakeZ(case.z_source_max),
                min_z=FakeZ(case.z_resp),
                b=case.b,
                Bessel_0pt5=B05,
                Bessel_2pt5=B25,
                rtol=1.0e-8,
                atol=1.0e-25,
            )

        expected = frozenset({"theta", "theta_mod_2pi", "theta_deriv", "theta_abserr"})
        print(
            f"\n[phase keys] {len(seen)} analytic Levin calls, key sets "
            f"{sorted({tuple(sorted(keys)) for _, keys in seen})}"
        )
        self.assertEqual(len(seen), 16)
        for label, keys in seen:
            with self.subTest(call=label):
                self.assertEqual(keys, expected)

    # -- the improvement, measured -------------------------------------------------------------

    def test_the_group_phase_and_derivative_beat_the_summed_route_at_resonance(self):
        """
        |delta Theta| and |delta dTheta/dlog eta| for the new and old assemblies, against 60-digit
        mpmath at the exact products, for a near-resonant and a generic group.

        The derivative is scored against max(k, q c_s, r c_s) eta and **never** against the group's
        own derivative, which passes through zero near resonance: a relative-error assertion on it
        would be a bug in the test even where it happened to pass. See
        test_the_group_derivative_has_no_relative_scale_at_resonance.

        Two questions are asserted separately (prompts/levin-phase-floor/06h, deviation 10, on the
        user's ruling). (1) Whether the restructure beats the summed route is measured on the raw
        single-double phase ``theta``, the one thing the summed route has; ``theta`` still rounds
        K eta into one double, and when "theta_mod_2pi" and "theta_deriv" are supplied the Levin
        driver uses it only for routing, through differences, never for a value (prompts/
        levin-phase-floor/07a, sections 1.1 and 10), so its bound keeps that one rounding
        (theta_abserr plus 2 eps |K| eta). (2) Whether theta_abserr is an honest declaration is tested on
        ``theta_mod_2pi``, the phase it declares: |theta_mod_2pi - Theta| <= theta_abserr alone at
        every point, as angles modulo 2 pi. Since 06h, ``sin_cos`` carries the rounding of K eta
        exactly.

        On the raw value, the generic group carries no cancellation for the restructure to
        preserve, and what it is asserted against is the floor model rather than a gain: each
        route's single double is at one rounding of its own leading scale.
        prompts/transfer-remedial's [07-generic-K-product-rounding] measured 1.5e-5 rad for
        *both* routes at K = 0.1, x = 1e12, where K/max = 0.048; at this
        call site's K/max = 0.27 the two floors differ by max/|K| rather than coinciding, so the
        ratio is ~16 in the phase and 1.00 in the derivative. Neither number is the cancellation
        gain, which is three to four orders larger.
        """
        cases = _phase_group_coefficients()
        for label, coefficients in cases.items():
            with self.subTest(case=label):
                phases, grid = self._build(coefficients)
                group = cwi_module.BesselPhaseGroup(
                    phases, coefficients, PHASE_GROUP_SIGNS
                )
                legacy_theta, _, legacy_deriv = _legacy_qsi_group(phases, coefficients)
                scale_coefficient = max(coefficients)

                if label == "near-resonant":
                    # k was chosen as fl(q c_s + r c_s), and for these two coefficients that sum
                    # is exactly representable
                    self.assertEqual(group.K, 0.0)

                worst = {
                    key: 0.0
                    for key in ("theta_new", "theta_old", "deriv_new", "deriv_old")
                }
                at = dict(worst)
                worst_scaled_new = worst_scaled_old = 0.0
                worst_over_bound = worst_mod_over_declared = 0.0

                import mpmath

                for eta in grid:
                    log_eta = float(np.log(eta))
                    eta_used = float(np.exp(log_eta))
                    reference_mp, reference_deriv_mp = _phase_group_reference(
                        coefficients, eta_used, as_mpf=True
                    )
                    reference = float(reference_mp)
                    reference_deriv = float(reference_deriv_mp)
                    scale = scale_coefficient * eta_used

                    errors = {
                        "theta_new": abs(group.theta(log_eta) - reference),
                        "theta_old": abs(legacy_theta(log_eta) - reference),
                        "deriv_new": abs(group.theta_deriv(log_eta) - reference_deriv),
                        "deriv_old": abs(legacy_deriv(log_eta) - reference_deriv),
                    }
                    for key, value in errors.items():
                        if value > worst[key]:
                            worst[key], at[key] = value, eta_used

                    worst_scaled_new = max(
                        worst_scaled_new, errors["deriv_new"] / scale
                    )
                    worst_scaled_old = max(
                        worst_scaled_old, errors["deriv_old"] / scale
                    )

                    # (1) the raw single-double theta: the group's declaration plus the one rounding
                    # of K eta that a phase held in one double carries. Not the phase the driver
                    # integrates.
                    bound = (
                        group.theta_abserr(log_eta)
                        + 2.0 * EPS * abs(group.K) * eta_used
                    )
                    self.assertLessEqual(
                        errors["theta_new"],
                        bound,
                        msg=(
                            f"{label}: |delta Theta| = {errors['theta_new']:.6e} at "
                            f"eta = {eta_used:.6e} exceeds the declared "
                            f"{group.theta_abserr(log_eta):.6e} plus the eps |K| eta product "
                            f"floor (bound {bound:.6e})"
                        ),
                    )
                    worst_over_bound = max(
                        worst_over_bound, errors["theta_new"] / bound
                    )

                    # (2) the declaration, on the phase it declares: theta_mod_2pi against the
                    # unrounded reference modulo 2 pi, theta_abserr alone. The reference is at
                    # eta_used = fl(exp(log_eta)), the abscissa the group evaluates at, so the
                    # declaration's abscissa term (eps_exp |dTheta/dlog eta|, the rounding of exp)
                    # is slack here, and what is tested is the constituents' declarations and
                    # phi_eval; LiouvilleGreen/tests/test_group_phase_rounding.py scores the
                    # abscissa term against the exact e^u.
                    declared = group.theta_abserr(log_eta)
                    with mpmath.workdps(PHASE_GROUP_DPS):
                        difference = (
                            mpmath.mpf(group.theta_mod_2pi(log_eta)) - reference_mp
                        )
                        mod_error = abs(
                            float(
                                difference
                                - 2
                                * mpmath.pi
                                * mpmath.nint(difference / (2 * mpmath.pi))
                            )
                        )
                    self.assertLessEqual(
                        mod_error,
                        declared,
                        msg=(
                            f"{label}: |theta_mod_2pi - Theta| = {mod_error:.6e} at eta = "
                            f"{eta_used:.6e} exceeds theta_abserr {declared:.6e}"
                        ),
                    )
                    worst_mod_over_declared = max(
                        worst_mod_over_declared, mod_error / declared
                    )

                print(
                    f"\n@@ QSI group ({label}): K={group.K!r}, |K|/max={abs(group.K) / scale_coefficient:.3e}\n"
                    f"   |delta Theta|              new {worst['theta_new']:.4e} (eta={at['theta_new']:.5g}), "
                    f"old {worst['theta_old']:.4e} (eta={at['theta_old']:.5g}), "
                    f"ratio old/new {worst['theta_old'] / worst['theta_new']:.4g}; "
                    f"worst error/declared-bound {worst_over_bound:.4g}; theta_mod_2pi worst "
                    f"error/theta_abserr {worst_mod_over_declared:.4g}\n"
                    f"   |delta dTheta/dlog eta|    new {worst['deriv_new']:.4e} (eta={at['deriv_new']:.5g}), "
                    f"old {worst['deriv_old']:.4e} (eta={at['deriv_old']:.5g}), "
                    f"ratio old/new {worst['deriv_old'] / worst['deriv_new']:.4g}\n"
                    f"   scaled by max(k,q cs,r cs) eta: new {worst_scaled_new:.4e}, old {worst_scaled_old:.4e}"
                )

                # the acceptance metric for the derivative is the scaled one (never a ratio
                # against the group's own derivative)
                self.assertLess(worst_scaled_new, 1.0e-11)

                if label == "generic":
                    # There is no cancellation to preserve here, so what is asserted on the raw
                    # single-double theta is the floor *model*, not a gain (theta_mod_2pi does not
                    # carry this floor since 06h): each route is at one rounding of its own scale,
                    # eps |K| eta for the group and eps max(m_i) eta for the sum of raw phases, and
                    # the measured ratio is therefore just max / |K| = 3.7 times the three-term
                    # summation. Measured it is ~16 in the phase and 1.00 in the derivative. That
                    # is not the cancellation gain the resonant case shows and must not be read as
                    # one -- see prompts/transfer-remedial [07-generic-K-product-rounding], whose
                    # K/max = 0.048 case measured 1.00 for both.
                    eta_max = PHASE_GROUP_X_MAX / scale_coefficient
                    self.assertLessEqual(
                        worst["theta_new"], 4.0 * EPS * abs(group.K) * eta_max
                    )
                else:
                    self.assertLess(worst["theta_new"], 1.0e-9)
                    self.assertGreater(worst["theta_old"], 1.0e-9)
                    # measured 3.7e4 and 2.4e3; asserted an order below each, because the new
                    # route's worst point is the interpolation floor at the *bottom* of the grid
                    # and does not scale with eta_max the way the old route's does
                    self.assertLess(worst["theta_new"], worst["theta_old"] / 1.0e3)
                    self.assertLess(worst["deriv_new"], worst["deriv_old"] / 1.0e2)

    def test_the_group_derivative_has_no_relative_scale_at_resonance(self):
        """
        The trap the scaled metric above exists to avoid, stated as a measurement.

        At a near-resonant K the group log-derivative K eta + sum_i e_i dr_i/dlog eta is O(1) or
        smaller while the constituent scale max(k, q c_s, r c_s) eta is ~1e9, so |delta| / |dTheta|
        is not a metric: it is undefined at exact resonance and meaningless just short of it. The
        old route gets that small number wrong by order 100 % of itself, which is invisible in any
        relative measure and is exactly what Levin's location of stationary points consumes: the
        sign of theta' places the windows and decides how a region's phase variation is measured
        (since prompts/levin-phase-floor/07a the C2 gate's phase_span is read from the raw phase).
        """
        coefficients = _phase_group_coefficients()["near-resonant"]
        phases, grid = self._build(coefficients)
        group = cwi_module.BesselPhaseGroup(phases, coefficients, PHASE_GROUP_SIGNS)
        _, _, legacy_deriv = _legacy_qsi_group(phases, coefficients)

        top = float(np.log(grid[-1]))
        eta_top = float(np.exp(top))
        _, reference_deriv = _phase_group_reference(coefficients, eta_top)

        new_error = abs(group.theta_deriv(top) - reference_deriv)
        old_error = abs(legacy_deriv(top) - reference_deriv)
        constituent_scale = max(coefficients) * eta_top

        print(
            f"\n@@ QSI group derivative at resonance, eta={eta_top:.5g}: "
            f"dTheta/dlog eta = {reference_deriv:.6e} against a constituent scale of "
            f"{constituent_scale:.3e}\n"
            f"   relative error (the metric this test refuses to use): "
            f"new {new_error / abs(reference_deriv):.3e}, old {old_error / abs(reference_deriv):.3e}"
        )

        self.assertLess(abs(group.theta_deriv(top)), 1.0e3)
        self.assertLess(abs(reference_deriv) / constituent_scale, 1.0e-5)
        self.assertLess(new_error, old_error)

    # -- the declaration reaches the caller ----------------------------------------------------

    def test_declaring_theta_abserr_enlarges_the_reported_abserr(self):
        """
        levin_quadrature.py:2360: a declared theta_abserr exists "so the caller sees an honest
        number instead of an artificially small one". So the reported abserr must be allowed to
        *rise*; a test expecting it to shrink would be expecting the wrong thing.

        Every one of the sixteen analytic Levin calls is run twice here -- once as the module now
        calls it, once with "theta_abserr" removed from the same dict and nothing else changed --
        and the two reported abserrs are compared. The four-key result is the one returned, so the
        integral itself is unaffected.
        """
        case = Case(0.0, SHAPES[0], 100.0, exact=True)
        B05, B25 = case.bessel_phase_data()

        rows = []
        real = cwi_module.adaptive_levin_sincos

        def spy(*args, **kwargs):
            declared = real(*args, **kwargs)

            stripped = dict(kwargs)
            stripped["theta"] = {
                key: value
                for key, value in kwargs["theta"].items()
                if key != "theta_abserr"
            }
            silent = real(*args, **stripped)

            rows.append((kwargs["notify_label"], silent["abserr"], declared["abserr"]))
            return declared

        with patch.object(cwi_module, "adaptive_levin_sincos", spy):
            analytic_integral(
                case.model,
                case.k.k,
                case.q.k,
                case.r.k,
                FakeZ(case.z_resp),
                max_z=FakeZ(case.z_source_max),
                min_z=FakeZ(case.z_resp),
                b=case.b,
                Bessel_0pt5=B05,
                Bessel_2pt5=B25,
                rtol=1.0e-8,
                atol=1.0e-25,
            )

        print("\n[declared phase error] reported abserr without / with theta_abserr:")
        for label, silent, declared in rows:
            ratio = declared / silent if silent > 0.0 else float("inf")
            print(f"   {label:<12s} {silent:.6e} -> {declared:.6e}  (x{ratio:.4g})")

        self.assertEqual(len(rows), 16)
        self.assertTrue(
            any(declared > silent for _, silent, declared in rows),
            "declaring theta_abserr left every reported abserr unchanged or smaller",
        )


class TestBesselOrderGuard(unittest.TestCase):
    """
    B7/QI-1: the Levin branch of the analytic oracle uses the caller's bessel_phase splines
    while _three_bessel_quad recomputes jv(nu + b, .); they agree only if both were built at the
    same b. The guard checks the order numerically, by reconstruction rather than by reading the
    phase object's declared "nu" (see _check_bessel_order's docstring).
    """

    def test_splines_built_at_the_wrong_b_are_rejected(self):
        # b = 0 splines, claimed as b = 0.2 (the case itself is a b = 0.2 configuration)
        case = Case(0.2, SHAPES[0], 100.0, exact=True)
        wrong = Case(0.0, SHAPES[0], 100.0, exact=True).bessel_phase_data()
        case._bessel = wrong
        with self.assertRaises(RuntimeError) as ctx:
            case.constant_w()
        message = str(ctx.exception)
        print(f"\n[b guard] {message[:220]}")
        self.assertIn("Bessel", message)
        self.assertIn("order", message)

    def test_correctly_built_splines_are_accepted(self):
        # the same configuration with its own splines runs (every comparison with it relies on this)
        case = Case(0.2, SHAPES[0], 100.0, exact=True)
        self.assertNotEqual(case.constant_w()["value"], 0.0)
        self.assertGreater(BESSEL_ORDER_CHECK_TOL, 0.0)


# --- lightweight stand-ins for the region guards (no bessel_phase, no integration) -----------


class _MinimalGk:
    """Only numeric_Gk is read for a type "numeric" policy."""

    @staticmethod
    def numeric_Gk(x, z_is_log=False):
        return 1.0


class _MinimalTk:
    """
    The region bookkeeping build_partition reads; no accessor is called. `crossover_z` is a
    float in production (TkSourceFunctions.crossover_z, the switch node), so a factor that is
    smooth over the whole range is given a hand-over at the bottom of it. It has no sampled
    seam: z_init is the switch node and the continuity record is empty.
    """

    def __init__(self, crossover_z: float):
        self.crossover_z = crossover_z
        self.z_init = crossover_z
        self.handover_continuity = []
        self.numeric_region = (inf, crossover_z)
        self.WKB_region = (crossover_z, 0.0)
        self.phase = None


class _MinimalSource:
    store_id = 77

    def __init__(self, z_max, z_min):
        self.z_sample = FakeZSample(log_grid(1.0 + z_max, 1.0 + z_min, 100))
        self.numeric_region = (z_max, z_min)
        self.crossover_z_q = None
        self.crossover_z_r = None


class TestRegionGuards(unittest.TestCase):
    """
    B11/QI-4. The region-nonempty test is a width in the integration variable log(1+z'),
    MIN_SUBINTERVAL_LOG_WIDTH, not a ratio in z: it means the same thing everywhere in the range
    and it does not divide by zero at z_response = 0. A hand-over that falls inside that width is
    merged into the sub-interval above it and recorded in metadata["partition"]["skipped"].
    """

    def _partition(self, z_top, z_bottom, crossover_q, crossover_r):
        policy = FakeGkPolicy(_MinimalGk(), "numeric", None, (z_top, z_bottom), None)
        return build_partition(
            policy,
            _MinimalTk(crossover_q),
            _MinimalTk(crossover_r),
            _MinimalSource(z_top, z_bottom),
            z_bottom,
            z_top,
        )

    def test_narrow_subinterval_is_skipped_and_recorded(self):
        z_top, z_bottom = 1.0e5, 10.0
        z_q = 1.0e3
        # a hand-over 0.4 * MIN_SUBINTERVAL_LOG_WIDTH below the one above it: too narrow to
        # integrate, so it is merged and recorded rather than dropped
        z_r = exp(log(1.0 + z_q) - 0.4 * MIN_SUBINTERVAL_LOG_WIDTH) - 1.0
        partition = self._partition(z_top, z_bottom, z_q, z_r)
        metadata = partition["metadata"]
        skipped = metadata["skipped"]
        print(
            f"\n[B11] hand-overs z={z_q:.10g} and z={z_r:.10g} "
            f"(separation {log(1.0 + z_q) - log(1.0 + z_r):.3e} in log(1+z), "
            f"MIN_SUBINTERVAL_LOG_WIDTH={MIN_SUBINTERVAL_LOG_WIDTH:.1e}): "
            f"{len(metadata['subintervals'])} sub-intervals, skipped={skipped}"
        )
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["factor"], "Tr")
        self.assertLess(skipped[0]["log_width"], MIN_SUBINTERVAL_LOG_WIDTH)
        self.assertEqual(
            metadata["min_subinterval_log_width"], MIN_SUBINTERVAL_LOG_WIDTH
        )
        # two sub-intervals, not three: both transfer functions turn oscillatory at the merged
        # breakpoint
        regimes = [tuple(item["regime"]) for item in metadata["subintervals"]]
        self.assertEqual(regimes, [(False, False, False), (False, True, True)])

    def test_well_separated_hand_overs_are_not_skipped(self):
        partition = self._partition(1.0e5, 10.0, 1.0e3, 5.0e2)
        metadata = partition["metadata"]
        self.assertEqual(metadata["skipped"], [])
        self.assertEqual(len(metadata["subintervals"]), 3)

    def test_hand_over_within_the_width_of_the_response_redshift_is_not_a_breakpoint(
        self,
    ):
        """
        A hand-over closer than MIN_SUBINTERVAL_LOG_WIDTH to z_response would open a degenerate
        region at the bottom of the range. It is classified as "never oscillatory here" and
        recorded with inside_range False, and the last sub-interval ends exactly at z_response.
        """
        z_bottom = 10.0
        z_r = exp(log(1.0 + z_bottom) + 0.4 * MIN_SUBINTERVAL_LOG_WIDTH) - 1.0
        partition = self._partition(1.0e5, z_bottom, 1.0e3, z_r)
        metadata = partition["metadata"]
        self.assertEqual(metadata["skipped"], [])
        record = {bp["factor"]: bp["inside_range"] for bp in metadata["breakpoints"]}
        self.assertFalse(record["Tr"])
        self.assertTrue(record["Tq"])
        self.assertEqual(len(metadata["subintervals"]), 2)
        self.assertAlmostEqual(
            metadata["subintervals"][-1]["z_min"], z_bottom, delta=1e-12
        )
        self.assertFalse(metadata["subintervals"][-1]["regime"][2])

    def test_z_response_zero_does_not_raise(self):
        """
        The retired guard divided get_z(max_z) by get_z(min_z); at z_response = 0 that is a
        division by zero (unreachable at DEFAULT_ZEND = 0.1, but only by accident).
        """
        partition = self._partition(1.0e5, 0.0, 0.0, 0.0)
        metadata = partition["metadata"]
        print(
            f"\n[B11] z_response = 0: {len(metadata['subintervals'])} sub-interval(s), "
            f"method {metadata['subintervals'][0]['method']}"
        )
        self.assertEqual(len(metadata["subintervals"]), 1)
        self.assertEqual(metadata["subintervals"][0]["method"], "quad")
        self.assertEqual(metadata["subintervals"][0]["z_min"], 0.0)

    def test_coincident_hand_overs_of_equal_wavenumbers_are_recorded(self):
        """q = r: the two transfer functions hand over at exactly the same redshift."""
        shape = Shape("q=r", k=1.1e4, q=1.0e4, r=1.0e4, G_cross_x=33.0)
        partition = Case(0.0, shape, 100.0, exact=True).partition()
        skipped = partition["metadata"]["skipped"]
        print(f"\n[B11] q = r: skipped={skipped}")
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["log_width"], 0.0)


class _SegmentedTk(_MinimalTk):
    """
    ``_MinimalTk`` with declared points (handover prompt 22): ``break_points`` in log(1+z), as
    ``TkSourceFunctions`` reports them, and ``segment_for``, which records each oscillatory
    sub-interval it is asked for and refuses one that holds a point, as the real one does.
    """

    def __init__(self, crossover_z: float, points_z=()):
        super().__init__(crossover_z)
        self.break_points = tuple(sorted(log(1.0 + z) for z in points_z))
        self.requests = []

    def segment_for(self, log_z_max: float, log_z_min: float):
        for u in self.break_points:
            if log_z_min < u < log_z_max:
                raise RuntimeError(f"a sub-interval holds the declared point {u!r}")
        self.requests.append((log_z_max, log_z_min))
        return ("segment", log_z_max, log_z_min)


class TestTransferFunctionPointsAreEdges(unittest.TestCase):
    """
    Q7 of handover prompt 22. T is re-matched at every declared point, so its phi jumps there and
    ``adaptive_levin_sincos``, which assumes a smooth phase on its span, must not be handed a
    sub-interval across one: every point inside a transfer function's oscillatory range is a
    partition edge, and each oscillatory sub-interval is given the one segment that holds it. A
    point outside every oscillatory range -- above the hand-over, or below the response redshift
    -- adds nothing.
    """

    Z_TOP, Z_BOTTOM = 1.0e5, 10.0
    CROSSOVER_Q, CROSSOVER_R = 1.0e3, 2.0e2

    def _partition(self, Tq, Tr):
        policy = FakeGkPolicy(
            _MinimalGk(), "numeric", None, (self.Z_TOP, self.Z_BOTTOM), None
        )
        return build_partition(
            policy,
            Tq,
            Tr,
            _MinimalSource(self.Z_TOP, self.Z_BOTTOM),
            self.Z_BOTTOM,
            self.Z_TOP,
        )

    def test_a_point_inside_the_oscillatory_range_is_an_edge(self):
        # one point in Tq's oscillatory range; one above its hand-over, one below z_response
        Tq = _SegmentedTk(self.CROSSOVER_Q, (500.0, 2.0e3, 5.0))
        Tr = _SegmentedTk(self.CROSSOVER_R, (50.0,))
        partition = self._partition(Tq, Tr)
        u_q = log(1.0 + 500.0)
        u_r = log(1.0 + 50.0)

        recorded = partition["metadata"]["declared_points"]
        self.assertEqual([r["factor"] for r in recorded], ["Tq", "Tr"])

        # the points are edges: a sub-interval ends at each and the next begins there
        for T, u in ((Tq, u_q), (Tr, u_r)):
            self.assertIn(u, [hi for hi, _ in T.requests])
            self.assertIn(u, [lo for _, lo in T.requests])
            for hi, lo in T.requests:
                for v in T.break_points:
                    self.assertFalse(lo < v < hi, (lo, v, hi))
        # every oscillatory sub-interval of Tq holds its own segment
        for item in partition["subintervals"]:
            if item["regime"][1]:
                self.assertEqual(item["Tq"][0], "segment")
            else:
                self.assertIs(item["Tq"], Tq)

        # the points outside Tq's oscillatory range made no edge: the partition is the same as
        # with only the one inside declared
        only_inside = self._partition(
            _SegmentedTk(self.CROSSOVER_Q, (500.0,)),
            _SegmentedTk(self.CROSSOVER_R, (50.0,)),
        )
        widths = [r["log_width"] for r in partition["subintervals"]]
        self.assertEqual(widths, [r["log_width"] for r in only_inside["subintervals"]])
        # and with none declared there are two edges fewer
        none = self._partition(
            _SegmentedTk(self.CROSSOVER_Q), _SegmentedTk(self.CROSSOVER_R)
        )
        self.assertEqual(
            len(partition["metadata"]["subintervals"]),
            len(none["metadata"]["subintervals"]) + 2,
        )
        self.assertEqual(none["metadata"]["declared_points"], [])


class _OscillatoryGk(_MinimalGk):
    """A Green's function with a WKB representation; build_partition only checks it exists."""

    phase = "the phase"

    @staticmethod
    def sin_amplitude(x, z_is_log=False):
        return 1.0


class TestGreensFunctionPointsAreEdges(unittest.TestCase):
    """
    Q7 of handover prompt 23. G's phase in z_source is not smooth at a declared point, so every
    declared point inside G's oscillatory range -- below its crossover -- is a partition edge,
    beside T's; one above the crossover, or below the response redshift, adds nothing. The
    points are ``GkSourceFunctions.break_points``, which come from the cosmology's declaration.
    """

    Z_TOP, Z_BOTTOM = 1.0e5, 10.0
    CROSSOVER_G = 3.0e3
    # the transfer functions are smooth over the whole range, so only G can add an edge
    CROSSOVER_T = Z_BOTTOM

    def _partition(self, points_z):
        policy = FakeGkPolicy(
            _OscillatoryGk(),
            "mixed",
            self.CROSSOVER_G,
            (self.Z_TOP, self.CROSSOVER_G),
            (self.CROSSOVER_G, self.Z_BOTTOM),
            break_points=tuple(sorted(log(1.0 + z) for z in points_z)),
        )
        return build_partition(
            policy,
            _SegmentedTk(self.CROSSOVER_T),
            _SegmentedTk(self.CROSSOVER_T),
            _MinimalSource(self.Z_TOP, self.Z_BOTTOM),
            self.Z_BOTTOM,
            self.Z_TOP,
        )

    def test_a_point_inside_gs_oscillatory_range_is_an_edge(self):
        # one point below G's crossover; one above it and one below z_response add nothing
        partition = self._partition((500.0, 2.0e4, 5.0))
        u = log(1.0 + 500.0)

        recorded = partition["metadata"]["declared_points"]
        print(f"\n[Q7, G] declared points made edges: {recorded}")
        self.assertEqual(recorded, [{"factor": "G", "z": exp(u) - 1.0}])

        # a sub-interval ends at the point and the next begins there; none straddles it
        spans = [
            (log(1.0 + r["z_max"]), log(1.0 + r["z_min"]))
            for r in partition["metadata"]["subintervals"]
        ]
        self.assertTrue(any(abs(lo - u) < 1e-12 for _, lo in spans), spans)
        self.assertTrue(any(abs(hi - u) < 1e-12 for hi, _ in spans), spans)
        for hi, lo in spans:
            self.assertFalse(lo + 1e-12 < u < hi - 1e-12, (lo, u, hi))

        # the points outside made no edge: one edge more than with none declared, and the same
        # partition as with only the one inside
        none = self._partition(())
        only_inside = self._partition((500.0,))
        self.assertEqual(
            len(partition["metadata"]["subintervals"]),
            len(none["metadata"]["subintervals"]) + 1,
        )
        self.assertEqual(
            [r["log_width"] for r in partition["subintervals"]],
            [r["log_width"] for r in only_inside["subintervals"]],
        )
        self.assertEqual(none["metadata"]["declared_points"], [])


class TestRegionCoverageTolerance(unittest.TestCase):
    """
    Prompt 13. `_check_region_covers` compares in log(1+z), the variable build_partition actually
    carries its edges in, with MIN_SUBINTERVAL_LOG_WIDTH as the tolerance -- the shape the Tq/Tr
    branch of build_partition already used. It used to compare z = exp(log_z) - 1 against the
    region boundary with an absolute tolerance of DEFAULT_FLOAT_PRECISION = 1e-7; at z ~ 5e14 one
    ulp of 1+z is ~0.06, so the sign of the round-trip rounding alone decided whether the guard
    fired, and 1372 of 3185 production work items raised
    (docs/source-remediation-verification.md section 5.1).

    These two redshifts are the shape the live run hit: z_bottom round-trips *downward* by 1.19
    and z_top round-trips *upward* by 1.13, so both ends of the retired comparison are exercised.
    """

    # z_source_max and z_response of a production-shaped sub-interval at the top of the grid
    Z_TOP = 6.8e14
    Z_BOTTOM = 4.8682e14

    def _partition(self, region_min_z=None, region_max_z=None):
        """
        One all-smooth sub-interval spanning [Z_BOTTOM, Z_TOP], with the Green's function's
        numeric region defaulting to exactly the range -- which is what production hands it,
        because that region always ends exactly at z_response.
        """
        z_top, z_bottom = self.Z_TOP, self.Z_BOTTOM
        policy = FakeGkPolicy(
            _MinimalGk(),
            "numeric",
            None,
            (
                z_top if region_max_z is None else region_max_z,
                z_bottom if region_min_z is None else region_min_z,
            ),
            None,
        )
        return build_partition(
            policy,
            _MinimalTk(z_bottom),
            _MinimalTk(z_bottom),
            _MinimalSource(z_top, z_bottom),
            z_bottom,
            z_top,
        )

    def test_region_ending_exactly_at_z_response_does_not_raise(self):
        z_top, z_bottom = self.Z_TOP, self.Z_BOTTOM
        rt_top = exp(log(1.0 + z_top)) - 1.0
        rt_bottom = exp(log(1.0 + z_bottom)) - 1.0
        print(
            f"\n[13] log/exp round trip at the sub-interval ends: "
            f"z_top {z_top:.6g} -> {rt_top:.6g} ({rt_top - z_top:+.4g}), "
            f"z_bottom {z_bottom:.6g} -> {rt_bottom:.6g} ({rt_bottom - z_bottom:+.4g}); "
            f"the retired absolute tolerance was {DEFAULT_FLOAT_PRECISION:.1e} in z"
        )
        # both ends move by ~1e7 times the retired tolerance, in opposite directions
        self.assertGreater(rt_top - z_top, DEFAULT_FLOAT_PRECISION)
        self.assertLess(rt_bottom - z_bottom, -DEFAULT_FLOAT_PRECISION)

        partition = self._partition()
        subintervals = partition["metadata"]["subintervals"]
        self.assertEqual(len(subintervals), 1)
        self.assertEqual(subintervals[0]["method"], "quad")

    def test_a_region_short_of_the_subinterval_still_raises(self):
        """
        A fix that merely stops the guard complaining is not the fix. A region whose bottom sits
        several source-grid steps above z_response must still raise, naming both the region and
        the sub-interval.
        """
        z_top, z_bottom = self.Z_TOP, self.Z_BOTTOM
        source = _MinimalSource(z_top, z_bottom)
        step = (log(1.0 + z_top) - log(1.0 + z_bottom)) / (len(source.z_sample) - 1)
        short_by = 5.0 * step
        region_min_z = exp(log(1.0 + z_bottom) + short_by) - 1.0
        print(
            f"\n[13] region bottom raised {short_by:.4g} in log(1+z) "
            f"(5 source-grid steps of {step:.4g}) to z={region_min_z:.6g}, "
            f"against a sub-interval bottom of z={z_bottom:.6g}"
        )
        with self.assertRaises(RuntimeError) as ctx:
            self._partition(region_min_z=region_min_z)
        message = str(ctx.exception)
        print(f"[13] raised: {message}")
        self.assertIn("Gk numeric", message)
        self.assertIn(f"{region_min_z:.5g}", message)
        self.assertIn(f"{z_bottom:.5g}", message)

        # ... and the same, several grid steps the other way at the top
        region_max_z = exp(log(1.0 + z_top) - short_by) - 1.0
        with self.assertRaises(RuntimeError) as ctx:
            self._partition(region_max_z=region_max_z)
        message = str(ctx.exception)
        self.assertIn("sub-interval top", message)
        self.assertIn(f"{region_max_z:.5g}", message)

    def test_round_trip_reproduction_selects_nothing_the_log_comparison_rejects(self):
        """
        The pure-arithmetic reproduction of verification document section 5.1
        (`exp(log(1+z)) - 1 < z - 1e-7`, and its upward counterpart) over a production-shaped
        grid: every redshift it selects must now be accepted by _check_region_covers when the
        region ends exactly there, which is what the Green's-function region always does.
        """
        # the grid the pipeline actually builds -- logspace in z, not in log(1+z), as
        # wavenumber_exit_time.populate_z_sample does -- over run A's own endpoints
        z_init, z_end = 6.8788e14, 1.0e7
        n = int(
            round(
                PRODUCTION_SAMPLES_PER_LOG10Z * (np.log10(z_init) - np.log10(z_end))
                + 0.5
            )
        )
        grid = list(np.logspace(np.log10(z_init), np.log10(z_end), num=n))
        down = [
            z for z in grid if exp(log(1.0 + z)) - 1.0 < z - DEFAULT_FLOAT_PRECISION
        ]
        up = [z for z in grid if exp(log(1.0 + z)) - 1.0 > z + DEFAULT_FLOAT_PRECISION]
        print(
            f"\n[13] {len(grid)} redshifts at {PRODUCTION_SAMPLES_PER_LOG10Z} per log10(z) "
            f"over z in [1e7, 6.8788e14]: the retired comparison selected "
            f"{len(down)} downward ({100.0 * len(down) / len(grid):.0f} %) and "
            f"{len(up)} upward ({100.0 * len(up) / len(grid):.0f} %)"
        )
        self.assertGreater(len(down), 0)
        self.assertGreater(len(up), 0)

        for z in grid:
            log_z = log(1.0 + z)
            round_trip = exp(log_z) - 1.0
            # a region ending exactly at this redshift, checked against a sub-interval whose end
            # is the same redshift in log(1+z) -- the production case
            _check_region_covers("test", (z, z), log_z, log_z, round_trip, round_trip)

    def test_the_quadrature_helper_makes_the_same_comparison(self):
        """
        `numeric_quad_integral` re-checks the same "Gk numeric" region over the same sub-interval,
        and it received min_z/max_z as exp(log_z) - 1 too. build_partition raised first and masked
        it: once the guard above was corrected, 771 of the 3185 production work items raised here
        instead. It must accept a region ending exactly at the sub-interval bottom, and must still
        reject one that falls short.
        """
        z_top, z_bottom = self.Z_TOP, self.Z_BOTTOM
        log_top, log_bottom = log(1.0 + z_top), log(1.0 + z_bottom)
        # exactly the round-tripped ends evaluate_QuadSource_integral hands on as limits
        z_hi, z_lo = exp(log_top) - 1.0, exp(log_bottom) - 1.0

        model = FakeModel(1.0 / 3.0)
        k = FakeWavenumber(1.0e6, 1)

        def run(region):
            return numeric_quad_integral(
                model,
                k,
                k,
                k,
                None,
                FakeGkPolicy(_MinimalGk(), "numeric", None, region, None),
                z_bottom,
                max_z=z_hi,
                min_z=z_lo,
                atol=1.0e-25,
                rtol=1.0e-10,
                source_f=lambda x, z_is_log=False: 1.0,
            )

        payload = run((z_top, z_bottom))
        print(
            f"\n[13] numeric_quad_integral over the round-tripped limits "
            f"({z_hi:.6g}, {z_lo:.6g}) against a region ({z_top:.6g}, {z_bottom:.6g}): "
            f"value={payload['value']:.6g}"
        )
        self.assertTrue(np.isfinite(payload["value"]))

        step = (log_top - log_bottom) / 15.0
        short = exp(log_bottom + 5.0 * step) - 1.0
        with self.assertRaises(RuntimeError) as ctx:
            run((z_top, short))
        message = str(ctx.exception)
        print(f"[13] raised: {message}")
        self.assertIn("min_z", message)
        self.assertIn(f"{short:.5g}", message)


class TestPersistedSchema(unittest.TestCase):
    """
    The error bound's columns, `total_abserr`, `total_converged` and `total_phase_limited`. Checked
    against the factory's own table definition -- no datastore, no Ray, no ShardedPool.
    """

    def _table(self):
        from ObjectFactories.QuadSourceIntegral import (
            sqla_QuadSourceIntegral_factory,
        )

        columns = sqla_QuadSourceIntegral_factory.register()["columns"]
        return sqla.Table("QuadSourceIntegral", sqla.MetaData(), *columns)

    def test_new_columns_exist_with_the_intended_types(self):
        table = self._table()
        expected = {
            "total_abserr": (sqla.Float, True),
            "total_converged": (sqla.Boolean, True),
            "total_phase_limited": (sqla.Boolean, True),
        }
        print(
            "\n[schema] "
            + ", ".join(
                f"{name}: {table.c[name].type} nullable={table.c[name].nullable}"
                for name in expected
            )
        )
        for name, (type_, nullable) in expected.items():
            with self.subTest(column=name):
                self.assertIn(name, table.c)
                self.assertIsInstance(table.c[name].type, type_)
                self.assertEqual(table.c[name].nullable, nullable)

    def test_WKB_quad_columns_are_gone(self):
        """
        Board issue `[09-WKB_quad-columns-are-vestigial]`, closed 2026-09-10. WKB_quad and its
        six timing siblings were identically 0.0/None from prompt 08 onwards, and were kept only
        because extract_QuadSourceIntegral_data.py read obj.WKB_quad. That reader has been
        removed, so the columns are gone from the schema; the object no longer carries a
        WKB_quad property or a WKB_quad_data record either.
        """
        table = self._table()
        for name in (
            "WKB_quad",
            "WKB_quad_compute_time",
            "WKB_quad_compute_steps",
            "WKB_quad_RHS_evaluations",
            "WKB_quad_mean_RHS_time",
            "WKB_quad_max_RHS_time",
            "WKB_quad_min_RHS_time",
        ):
            with self.subTest(column=name):
                self.assertNotIn(name, table.c)

        # the sibling columns that describe the surviving integrators must not have been caught
        # by the same sweep
        for name in (
            "numeric_quad",
            "numeric_quad_compute_time",
            "numeric_quad_min_RHS_time",
            "WKB_Levin",
            "WKB_Levin_num_regions",
        ):
            with self.subTest(kept=name):
                self.assertIn(name, table.c)

        self.assertFalse(hasattr(QuadSourceIntegral, "WKB_quad"))
        self.assertFalse(hasattr(QuadSourceIntegral, "WKB_quad_data"))

    def test_object_round_trips_the_new_fields(self):
        """
        What the factory's build()/read_batch() do: hand the row's columns to the constructor as
        a payload, and read them back off the properties.
        """

        class Tol:
            tol = 1e-8
            store_id = 1

        class Policy:
            store_id = 9

        payload = {
            "store_id": 4321,
            "total": 1.5e-10,
            "total_abserr": 2.5e-18,
            "total_converged": True,
            "numeric_quad_converged": True,
            "total_within_request": True,
            "total_phase_limited": False,
            "numeric_quad": 1.0e-10,
            "WKB_quad": 0.0,
            "WKB_Levin": 0.5e-10,
            "eta_source_max": 1.0,
            "eta_response": 2.0,
            "numeric_quad_data": None,
            "WKB_quad_data": None,
            "WKB_Levin_data": None,
            "WKB_phase_spline_chunks": 3,
            "compute_time": 0.5,
            "source_serial": 7,
            "data_serial": 8,
            "Tq_numeric_serial": 9,
            "Tq_WKB_serial": 10,
            "Tr_numeric_serial": 11,
            "Tr_WKB_serial": 12,
            "metadata": {},
        }
        common = dict(
            model=None,
            policy=Policy(),
            quad_policy=Policy(),
            z_response=FakeZ(10.0),
            z_source_max=FakeZ(1e5),
            k=FakeExitTime(1.0, 1, None),
            q=FakeExitTime(1.0, 2, None),
            r=FakeExitTime(1.0, 3, None),
            atol=Tol(),
            rtol=Tol(),
            source_serial=7,
            data_serial=8,
            Tq_numeric_serial=9,
            Tq_WKB_serial=10,
            Tr_numeric_serial=11,
            Tr_WKB_serial=12,
        )
        obj = QuadSourceIntegral(payload, **common)
        self.assertEqual(obj.total_abserr, 2.5e-18)
        self.assertIs(obj.total_converged, True)
        self.assertIs(obj.total_phase_limited, False)

        # query-only object: the new fields default to None like every other value
        empty = QuadSourceIntegral(None, **common)
        for name in ("_total_abserr", "_total_converged", "_total_phase_limited"):
            self.assertIsNone(getattr(empty, name))
        with self.assertRaises(RuntimeError):
            empty.total_abserr


class TestTheConstantWIntegralIsNotInTheRow(unittest.TestCase):
    """
    prompts/constant-w-integral prompt 02, R1. The constant-w source integral is an object of its
    own, ConstantWSourceIntegral. A QuadSourceIntegral neither computes nor holds it, and so depends
    on no b and no Bessel phase.
    """

    NAMES = ("b", "analytic_rad", "analytic_compute_time")

    def test_the_table_has_no_column_for_it(self):
        factory = importlib.import_module(
            "ObjectFactories.QuadSourceIntegral"
        ).sqla_QuadSourceIntegral_factory
        columns = {column.name for column in factory.register()["columns"]}
        self.assertEqual(columns & set(self.NAMES), set())
        self.assertEqual(set(factory.VOLATILE_COLUMNS) - columns, set())

    def test_the_class_has_no_property_for_it(self):
        for name in self.NAMES:
            with self.subTest(name=name):
                self.assertFalse(hasattr(QuadSourceIntegral, name))

    def test_the_calculation_returns_nothing_of_it(self):
        out = Case(0.0, SHAPES[0], X_RESP_VALUES[0], exact=True).run()
        self.assertEqual(set(out) & set(self.NAMES), set())
        self.assertNotIn("analytic", out["metadata"])

    def test_nothing_takes_a_b_or_a_bessel_phase(self):
        taken = {
            "the calculation": inspect.signature(
                evaluate_QuadSource_integral
            ).parameters,
            "the Ray task": inspect.signature(
                qsi_module.compute_QuadSource_integral._function
            ).parameters,
            "the payload": QuadSourceIntegral.REQUIRED_PAYLOAD_KEYS,
        }
        for where, names in taken.items():
            with self.subTest(where=where):
                self.assertIn("source", names)
                self.assertEqual(
                    [n for n in names if n == "b" or "bessel" in n.lower()], []
                )


if __name__ == "__main__":
    unittest.main()
