"""
Production's producers in the realistic fixture of ``test_quadsource_integral`` (``handover``
prompt 25, Part A). No Ray, no store.

Until prompt 25 the realistic ``Case``'s Liouville-Green rows were written by the fixture itself
(``_TableCsTauFixture.exact_functions``: exact Bessel samples, and since prompt 22 the exact ``M``,
``dlnM_dz`` and ``omega``). They are now **production's producers' rows**:

* **T:** ``TkWKBIntegration``, constructed as ``main.py`` constructs it, its task body
  ``Tk_WKB_payload`` and its shipped ``store()`` driven through a fake Ray
  (``tk_exact_phase_standin.run_T``), matched at the fixture's ``z_init`` to the fixture's own
  numeric sample there, as production matches it to ``TkNumericIntegration``'s stop values, and
  sampled on the fixture's Liouville-Green grid (``z_WKB``: production's seam, the first sample one
  grid step below ``z_init``). ``TkSourceFunctions`` is then built on that object, read against
  the background it was produced on, as production reads a row against its own store's model.
* **G,** where production's producer can give it (``producer_can_drive_G``):
  ``GkWKBIntegration`` per source redshift of the fixture's G grid, sampled at the response
  redshift (``gk_exact_phase_standin.run_G``), and ``GkSourcePolicyData``'s functions built on
  them by production's own assembly (``gk_exact_phase_standin.g_functions``).

**The background** (prompt 25 §1.1, the first route): ``Case``'s ``FakeModel`` cannot drive either
producer as it stands. The exact phase's solve needs ``model.z_sample`` (its domain is the grid's
range), and ``exact_leading_phase`` needs the leading primitive's node limbs
(``delta_parts``, ``node_limbs``), which ``FakeModel``'s closed-form ``cs_tau`` and ``tau``
(``ClosedFormPrimitive``, a method) do not have; there is no fallback. So each producer runs on a
``FakeModel`` of the case's own ``w`` and ``H0`` -- the same closed forms for ``H``, ``epsilon``,
``c_s^2`` and ``tau``, called through the same code -- given production's tables:

* T (``TkProducerBackground``): ``cs_tau`` is the very table ``_TableCsTauFixture`` has given the
  realistic T since prompt 13 (its nodes, the fixture's numeric and Liouville-Green grids without
  ``z_init``, so that ``z_init`` is off a node); ``friction_F`` a ``CumulativeTable`` of
  ``(3/2)(1 + w)/(1+z)`` on the same nodes (``tk_exact_phase_standin.with_friction``, the
  stand-ins' construction of production's table); ``z_sample`` those nodes.
* G (``GkProducerBackground``): ``tau`` a ``CumulativeTable`` of ``1/H`` on the fixture's G grid
  (``response_anchored_grid``: the response redshift is a node), continued at the same spacing up
  to the top of the source range and down to ``x_G = max(1e3, 10 x_G(z_resp))``. The extension
  below is the exact phase's domain: in production the background grid runs to ``z ~ 0.1``, far
  below every response, and a domain ending at the response leaves ``K_c`` an interval too short to
  solve (measured: a ``KummerSolveError`` at ``T-first``, ``x_resp = 980``).

**What is not production's.** The numeric T samples are exact (``Fixture``'s); every grid is the
uniform 100-per-decade one; T's hand-over is at the fixture's depth (3.5 e-folds inside the
horizon), not at ``find_phase_extremum``'s; G's numeric branch is ``compute_analytic_G``; and G's
seeded objects start at a fixed ``G_SEED_EFOLDS_SUBH`` with the exact G there, where production
starts each at its own ``GkNumericIntegration``'s phase extremum in ``[z_e3, z_e6]``.
"""

from math import exp, log1p, sqrt
from typing import List

import numpy as np

from ComputeTargets.BackgroundModel import TAU_GAUSS_ORDER, TablePrimitive
from ComputeTargets.analytic_Gk import compute_analytic_G, compute_analytic_Gprime
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.tests import gk_exact_phase_standin as gs
from ComputeTargets.tests import tk_exact_phase_standin as ts
from ComputeTargets.tests.test_phase_groups import response_anchored_grid
from ComputeTargets.tests.test_tk_source_functions import FakeModel
from config.defaults import DEFAULT_FLOAT_PRECISION

#: G's seeded objects start this many e-folds inside the horizon, k (1+z)/H = e^n: the depth at
#: which the realistic T hands over (``Fixture``'s ``efolds_subh``), so that both factors of the
#: fixture hand over at one depth. Sources above it are seeded there with the exact G and G';
#: sources at or below it are pure WKB, starting at the source with G = 0, G' = 1. main.py splits
#: at sqrt(z_e3 z_e4) and seeds at each numeric row's phase extremum in [z_e3, z_e6]
#: (``Gk_WKB_numeric_parent``); a fixed depth is the fixture's analogue, as T's is.
G_SEED_EFOLDS_SUBH = 3.5

#: the G background's grid continues below the response redshift to x_G = k tau of at least
#: this, and of at least G_GRID_BOTTOM_FACTOR x_G(z_resp): the exact phase's domain is the grid's
#: range, and K_c below its junction (z_e5) needs a span to solve on
G_GRID_BOTTOM_X = 1.0e3
G_GRID_BOTTOM_FACTOR = 10.0


# ---------------------------------------------------------------------------------------------
# T
# ---------------------------------------------------------------------------------------------


class TkProducerBackground(FakeModel):
    """
    The background T's producer runs on, for one ``_TableCsTauFixture`` (module docstring):
    ``FakeModel(w, H0)`` with ``cs_tau`` the fixture's own table, ``friction_F`` production's table
    of the friction integrand on the same nodes, and ``z_sample`` those nodes. ``m = p - 1`` is
    what the stand-ins' exit time reads.
    """

    def __init__(self, fixture):
        super().__init__(fixture.w, fixture.model.H0)
        self.m = self.p - 1.0
        self.cosmology = None
        self.z_nodes = np.asarray(fixture.cs_tau_nodes(), dtype=float)
        # the table the realistic T has been read against since prompt 13, unchanged
        cs_tau = fixture.exact_envelope_model().functions.cs_tau
        self.functions = self.functions._replace(cs_tau=cs_tau)
        ts.with_friction(self)


def produce_T(fixture, background=None):
    """
    The stored ``TkWKBIntegration`` for one ``_TableCsTauFixture`` on production's seam: matched at
    ``fixture.crossover_z`` (``z_init``) to the fixture's numeric sample there (``T_init``,
    ``Tprime_init``, the stop values production carries from its numeric row), sampled on
    ``fixture.z_WKB``. ``background`` defaults to ``TkProducerBackground(fixture)``; the object
    reads its background back through ``model_proxy``.
    """
    model = TkProducerBackground(fixture) if background is None else background
    z_init = fixture.crossover_z
    stop = next(v for v in fixture.Tk_numeric.values if v.z.z == z_init)
    obj, _ = ts.run_T(model, z_init, stop.T, stop.Tprime, fixture.z_WKB, k=fixture.k)
    return obj


# ---------------------------------------------------------------------------------------------
# G
# ---------------------------------------------------------------------------------------------


class GkProducerBackground(FakeModel):
    """
    The background G's producer runs on (module docstring): ``FakeModel(w, H0)`` with ``tau`` a
    ``CumulativeTable`` of ``1/H`` on ``nodes`` (descending), shifted to the closed form at the top
    node, and ``z_sample`` those nodes. ``k``, ``w``, ``m`` and ``tau_exact`` are what the stand-ins'
    exit time and ``gk_exact_phase_standin.exact_G`` read.
    """

    def __init__(self, w, k, nodes, H0=1.0):
        super().__init__(w, H0)
        self.m = self.p - 1.0
        self.k = float(k)
        self.cosmology = None
        self.z_nodes = np.asarray(nodes, dtype=float)
        self.z_sample = self.z_nodes
        table = CumulativeTable(
            list(self.z_nodes),
            lambda z: 1.0 / self.Hubble(z),
            TAU_GAUSS_ORDER,
            label="tau",
        ).shifted(self.tau_exact(float(self.z_nodes[0])))
        self.functions = self.functions._replace(tau=TablePrimitive(table, "tau"))

    def tau_exact(self, z):
        return FakeModel.tau(self, z)


def G_seed_z(model) -> float:
    """z at G_SEED_EFOLDS_SUBH e-folds inside the horizon: k (1+z)/H = e^n, H = H0 (1+z)^p."""
    return (model.k / (model.H0 * exp(G_SEED_EFOLDS_SUBH))) ** (1.0 / model.m) - 1.0


def producer_can_drive_G(k, w, z_resp, H0=1.0) -> bool:
    """
    Whether production's G producer can give a WKB sample at ``z_resp`` for every source of the
    fixture's G grid: ``GkWKBIntegration`` refuses a sample less than three e-folds inside the
    horizon (its ``z_exit_subh_e3`` check, with its tolerance), and a seeded object a sample above
    its anchor, ``G_seed_z``. In the fixture's cells it fails only for ``T-first`` at
    ``x_resp`` = 30 and 100, where ``x_G(z_resp)`` is 4.3 and 14.4 (b = 0) or 5.3 and 17.7
    (b = 0.2): there production builds no WKB G, and the fixture keeps ``BesselPhaseGk``.
    """
    model = FakeModel(w, H0)
    model.m = model.p - 1.0
    model.k = float(k)
    kx = gs.Exit(model, k=k)
    return z_resp <= kx.z_exit_subh_e3 - DEFAULT_FLOAT_PRECISION and z_resp <= G_seed_z(
        model
    )


def _continued(z_from: float, step: float, until, direction: int) -> List[float]:
    """Nodes from ``z_from`` at ``step`` in log(1+z), up (+1) or down (-1), up to and including
    the first that reaches ``until``."""
    out = []
    j = 1
    while True:
        z = exp(log1p(z_from) + direction * j * step) - 1.0
        out.append(z)
        if (direction > 0 and z >= until) or (direction < 0 and z <= until):
            return out
        j += 1


class ProducerGk:
    """
    The realistic G from production's producer (module docstring), shaped like
    ``test_phase_groups.BesselPhaseGk``: ``phase`` and ``sin_amplitude`` are
    ``GkSourcePolicyData``'s functions on ``GkWKBIntegration`` rows, one per source of the
    response-anchored ``z_grid`` (BesselPhaseGk's samples), read at ``z_resp``; ``numeric_Gk`` is
    ``compute_analytic_G``, as BesselPhaseGk's. ``objects`` holds the stored rows, ``model`` their
    background, ``z_seed`` the seeded objects' anchor.
    """

    def __init__(self, k, w, z_resp, model: FakeModel, z_grid, z_top):
        self.k = float(k)
        self.w = w
        self.fake_model = model
        self.z_resp = float(z_resp)
        self.tau_resp = model.tau(self.z_resp)

        sources, table_nodes = response_anchored_grid(z_grid, z_resp)
        step = log1p(sources[0]) - log1p(sources[1])
        x_resp = self.k * model.tau(self.z_resp)
        x_bottom = max(G_GRID_BOTTOM_X, G_GRID_BOTTOM_FACTOR * x_resp)
        # x = k tau = k / (H0 (p - 1) (1+z)^(p - 1))
        z_bottom = (self.k / (model.H0 * (model.p - 1.0) * x_bottom)) ** (
            1.0 / (model.p - 1.0)
        ) - 1.0
        above = _continued(sources[0], step, z_top, +1) if sources[0] < z_top else []
        below = _continued(self.z_resp, step, z_bottom, -1)
        nodes = sorted(set(above) | set(table_nodes) | set(below), reverse=True)

        self.model = GkProducerBackground(w, k, nodes, model.H0)
        self.kx = gs.Exit(self.model, k=k)
        self.z_seed = G_seed_z(self.model)
        tau_seed = self.model.tau_exact(self.z_seed)
        H_seed = self.model.Hubble(self.z_seed)

        objects = []
        for z_s in sources:
            if z_s > self.z_seed:
                tau_s, H_s = self.model.tau_exact(z_s), self.model.Hubble(z_s)
                obj, _ = gs.run_G(
                    self.model,
                    z_s,
                    [self.z_resp],
                    z_init=self.z_seed,
                    G_init=compute_analytic_G(self.k, w, tau_s, tau_seed, H_s),
                    Gprime_init=compute_analytic_Gprime(
                        self.k, w, tau_s, tau_seed, H_s, H_seed
                    ),
                    k=self.k,
                )
            else:
                obj, _ = gs.run_G(self.model, z_s, [self.z_resp], k=self.k)
            objects.append(obj)
        self.objects = objects

        functions, _ = gs.g_functions(self.model, objects, self.z_resp, kx=self.kx)
        self.functions = functions
        self.phase = functions.phase
        self.sin_amplitude = functions.sin_amplitude
        self.WKB_region = functions.WKB_region
        self.tau = self.model.functions.tau

    def numeric_Gk(self, x, z_is_log=False):
        z = exp(x) - 1.0 if z_is_log else x
        return compute_analytic_G(
            self.k,
            self.w,
            self.fake_model.tau(z),
            self.tau_resp,
            self.fake_model.Hubble(z),
        )


__all__ = [
    "G_GRID_BOTTOM_FACTOR",
    "G_GRID_BOTTOM_X",
    "G_SEED_EFOLDS_SUBH",
    "GkProducerBackground",
    "ProducerGk",
    "TkProducerBackground",
    "G_seed_z",
    "produce_T",
    "producer_can_drive_G",
]
