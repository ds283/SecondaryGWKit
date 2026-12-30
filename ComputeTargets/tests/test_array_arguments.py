"""
The phases and amplitudes QuadSourceIntegral hands the Levin solver, at an array of abscissae
(prompts/phase-arrays prompt 01, tests T2 to T5 and T7).

Three things are tested. Each entry of an array call has the bits of the scalar call there. The
solver does use arrays: it falls back to a loop without a message, so a callable that stops accepting
them would cost four times the run time and change nothing else. And an array that holds a point out of
range raises what that point alone raises.

The phase groups are those of test_quadsource_knots.py's realistic Case, with production's spline
wrappers for G's amplitude and its smooth part. The tables and phases are also tested on the two QCD
backgrounds, whose tables have break points on one and none on the other.

No Ray and no datastore.
"""

import unittest
from collections import Counter
from functools import lru_cache
from math import log
from unittest import mock

import numpy as np
from scipy.interpolate import make_interp_spline

from AdaptiveLevin.levin_quadrature import _detect_vectorized, adaptive_levin_sincos
from ComputeTargets.BackgroundModel import (
    TablePrimitive,
    _cs_over_Hubble,
    _sound_speed_sq,
)
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.GkSourcePolicyData import _ExpSplineWrapper
from ComputeTargets.phase_groups import _signed_sum
from ComputeTargets.primitive_phase import PrimitivePhase
from ComputeTargets.spline_wrappers import ZSplineWrapper
from ComputeTargets.TkSourceFunctions import _sound_horizon_rate
from ComputeTargets.tests.test_quadsource_integral import SHAPES, Case, FakeZ
from ComputeTargets.tests.test_quadsource_knots import QSI, Recorder, friction_table
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import QCD_Consistent_Cosmology
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import Planck2018
from Units import Mpc_units

PHASE = ("theta", "theta_mod_2pi", "theta_deriv")


def one_by_one(f, x, *args, **kwargs):
    return np.array([f(v, *args, **kwargs) for v in x.tolist()])


class SameBits(unittest.TestCase):
    def assertSameBits(self, array, scalar, label):
        self.assertIsInstance(array, np.ndarray, label)
        self.assertEqual(array.shape, scalar.shape, label)
        differ = np.flatnonzero(array != scalar)
        self.assertEqual(differ.size, 0, f"{label}: {differ.size} of {array.size}")

    def assertSameError(self, f, x, offender):
        with self.assertRaises(Exception) as alone:
            f(offender)
        with self.assertRaises(type(alone.exception)) as together:
            f(x)
        self.assertEqual(str(together.exception), str(alone.exception))


@lru_cache(maxsize=None)
def cosmologies():
    units = Mpc_units()
    return {
        "QCD_Cosmology": QCD_Cosmology(0, units, Planck2018()),
        "QCD_Consistent": QCD_Consistent_Cosmology(0, units, Planck2018()),
    }


@lru_cache(maxsize=None)
def tables(name):
    """The two cumulative tables of a cosmology, 1/H and c_s/H, with its declared breaks."""
    cosmology = cosmologies()[name]
    z = np.geomspace(1e14, 1e7, 700)
    breaks = cosmology.integration_break_points(1e7, 1e14)
    return {
        "tau": CumulativeTable(
            z, lambda x: 1.0 / cosmology.Hubble(x), 4, break_points=breaks, label="tau"
        ),
        "cs_tau": CumulativeTable(
            z, _cs_over_Hubble(cosmology), 4, break_points=breaks, label="cs_tau"
        ),
    }


def redshifts_of(table):
    """Nodes, points between them, both sides of each break in its panel, and a little beyond each end."""
    nodes = table.z_nodes
    u = np.random.default_rng(4).uniform(log(nodes[-1]), log(nodes[0]), 400)
    beyond = [nodes[0] * (1.0 + 1e-3), nodes[-1] * (1.0 - 1e-3)]
    around = [
        np.expm1(b + s) for b in table._breaks_list for s in np.linspace(-0.02, 0.02, 9)
    ]
    return np.concatenate([nodes[::50], nodes[[0, -1]], np.exp(u), beyond, around])


class TestCumulativeTable(SameBits):
    def test_the_two_array_methods(self):
        broken_panels = 0
        for name in cosmologies():
            for label, table in tables(name).items():
                z = redshifts_of(table)
                scalar = [table.end_partial(v) for v in z.tolist()]
                used = table.total_evaluations
                j, p = table.end_partial(z)
                used = table.total_evaluations - used
                self.assertSameBits(j, np.array([s[0] for s in scalar]), label)
                self.assertSameBits(p, np.array([s[1] for s in scalar]), label)
                self.assertGreater(used, 0)
                for anchor in (float(table.z_nodes[300]), 3.3e9):
                    self.assertSameBits(
                        table.delta(z, anchor),
                        one_by_one(table.delta, z, anchor),
                        label,
                    )
                nodes = np.log1p(table.z_nodes[j])
                lo, hi = np.minimum(np.log1p(z), nodes), np.maximum(np.log1p(z), nodes)
                broken_panels += sum(
                    int(((lo < b) & (b < hi)).sum()) for b in table._breaks_list
                )
        self.assertGreater(broken_panels, 0, "no panel held a break point")

    def test_nodes_alone_call_no_integrand(self):
        table = tables("QCD_Consistent")["tau"]
        before = table.total_evaluations
        j, p = table.end_partial(table.z_nodes[5:9])
        self.assertEqual(j.tolist(), [5, 6, 7, 8])
        self.assertEqual(p.tolist(), [0.0] * 4)
        self.assertEqual(table.total_evaluations, before)

    def test_refusals(self):
        table = tables("QCD_Consistent")["tau"]
        z = table.z_nodes
        for offender in (float(z[0]) * 1.5, float(z[-1]) / 1.5):
            self.assertSameError(
                table.end_partial, np.array([2.3e9, offender]), offender
            )
        bare = CumulativeTable(z, None, 4, hi=table.hi, lo=table.lo)
        self.assertSameError(bare.end_partial, np.array([z[3], 2.3e9]), 2.3e9)


class TestPrimitivePhase(SameBits):
    def phases(self):
        for name, cosmology in cosmologies().items():
            for label, table in tables(name).items():
                z = table.z_nodes[20:400]
                u = np.log1p(z)
                rate = (
                    None
                    if label == "tau"
                    else _sound_horizon_rate(cosmology)  # reads Hubble, wPerturbations
                )
                for exact in (False, True):
                    yield f"{name} {label} exact {exact}", PrimitivePhase(
                        3.0e8,
                        TablePrimitive(table, label),
                        float(z[0]),
                        z,
                        0.3 * np.sin(u),
                        sign=+1,
                        model_functions=cosmology,
                        label=label,
                        rate=rate,
                        exact_remainder=exact,
                    )

    def test_every_method(self):
        for label, phase in self.phases():
            lo, hi = phase.min_log_x, phase.max_log_x
            u = np.concatenate(
                [
                    np.random.default_rng(5).uniform(lo, hi, 200),
                    [lo, hi, lo - 1e-9, hi + 1e-9],
                    phase._u_points[::40],
                ]
            )
            for is_log, x in ((True, u), (False, np.expm1(u))):
                for name in ("raw_theta", "theta_mod_2pi", "theta_deriv", "phi_deriv"):
                    f = getattr(phase, name)
                    self.assertSameBits(
                        f(x, x_is_log=is_log),
                        one_by_one(f, x, x_is_log=is_log),
                        f"{label} {name}",
                    )
                self.assertSameBits(
                    phase.theta_deriv(x, x_is_log=is_log, log_derivative=True),
                    one_by_one(
                        phase.theta_deriv, x, x_is_log=is_log, log_derivative=True
                    ),
                    label,
                )

    def test_refusals(self):
        _, phase = next(self.phases())
        inside = 0.5 * (phase.min_log_x + phase.max_log_x)
        for offender in (phase.min_log_x * 0.9, phase.max_log_x * 1.1):
            for f in (phase.raw_theta, phase.theta_mod_2pi, phase.phi_deriv):
                self.assertSameError(
                    lambda x: f(x, x_is_log=True),
                    np.array([inside, offender]),
                    offender,
                )


class TestSplineWrappers(SameBits):
    def wrappers(self):
        z = np.geomspace(1e3, 1e6, 60)
        u = np.log(1.0 + z)
        for log_z in (True, False):
            spline = make_interp_spline(u if log_z else z, np.cos(u))
            for deriv in (False, True):
                yield ZSplineWrapper(
                    spline, "test", z[-1], z[0], log_z=log_z, deriv=deriv
                )
        spline = make_interp_spline(u, np.cos(u))
        yield _ExpSplineWrapper(spline, "test", z[-1], z[0])

    def test_values_and_clamped_strips(self):
        lo, hi = log(1.0 + 1e3), log(1.0 + 1e6)
        u = np.concatenate(
            [np.linspace(lo, hi, 200), np.linspace(0.995 * lo, lo, 7), [hi, 1.005 * hi]]
        )
        for n, wrapper in enumerate(self.wrappers()):
            for is_log, x in ((True, u), (False, np.exp(u) - 1.0)):
                self.assertSameBits(
                    wrapper(x, z_is_log=is_log),
                    one_by_one(wrapper, x, z_is_log=is_log),
                    f"wrapper {n}, z_is_log {is_log}",
                )

    def test_refusals(self):
        for wrapper in self.wrappers():
            for offender in (5e2, 2e6):
                self.assertSameError(wrapper, np.array([1e4, offender]), offender)


class TestRefusals(SameBits):
    def test_a_sound_speed_that_is_not_positive(self):
        class Model:
            def wPerturbations(self, z):
                return 1.0 - z / 100.0

            def Hubble(self, z):
                return 1.0 + z

        model = Model()
        z = np.array([1.0, 200.0, 300.0])
        self.assertSameError(lambda x: _sound_speed_sq(model, x), z, 200.0)
        self.assertSameError(_sound_horizon_rate(model), z, 200.0)


def point_by_point(f):
    """`f`, with an array taken one entry at a time."""
    return lambda x: one_by_one(f, x) if isinstance(x, np.ndarray) else f(x)


class TestPhaseGroups(SameBits):
    @classmethod
    def setUpClass(cls):
        cls.case = case = Case(0.0, SHAPES[0], 100.0, exact=False)
        partition = case.partition()
        G = case.GkPolicy.functions

        def splined(f, z_max, z_min):
            u = np.linspace(log(1.0 + z_min), log(1.0 + z_max), 60)
            samples = [f(v, z_is_log=True) for v in u]
            return ZSplineWrapper(make_interp_spline(u, samples), "G", z_max, z_min)

        cls.items = [i for i in partition["subintervals"] if i["method"] != "quad"]
        z_top = max(item["z_max"] for item in cls.items)
        smooth = [item for item in cls.items if not item["regime"][0]]
        # production's shape for the two parts of G that the Case supplies as functions of a number
        cls.G = G._replace(
            sin_amplitude=splined(G.sin_amplitude, *case.gk.WKB_region),
            numeric_Gk=splined(
                G.numeric_Gk,
                max(i["z_max"] for i in smooth),
                min(i["z_min"] for i in smooth),
            ),
        )
        # the stand-in backgrounds' H is (1+z)**p. ** is pow() on a number and a product on an array
        # when p = 2, so it is read point by point here; CosmologyModels' test_array_arguments.py
        # compares the real cosmologies' H
        cls.patches = []
        T_backgrounds = [
            T[1].model_proxy.get() for T in (case.Tq_inputs, case.Tr_inputs)
        ]
        for model in (case.model, case.gk.model, *T_backgrounds):
            H = point_by_point(model.functions.Hubble)
            functions = model.functions._replace(Hubble=H)
            cls.patches += [
                mock.patch.object(model, "Hubble", H),
                mock.patch.object(model, "functions", functions),
            ]
        for phase in (cls.G.phase, cls.items[0]["Tq"].phase, cls.items[0]["Tr"].phase):
            H = point_by_point(phase._Hubble)
            cls.patches.append(mock.patch.object(phase, "_Hubble", H))
            # the table behind the phase holds H inside its integrand
            table = phase._leading._table
            cls.patches.append(mock.patch.object(table, "_f", point_by_point(table._f)))
        # and production's shape for the friction primitive of each T
        cls.patches += [
            mock.patch.object(
                cls.items[0][name], "_friction_F", friction_table(z_top, case.z_resp)
            )
            for name in ("Tq", "Tr")
        ]
        recorder = Recorder()
        for patch in cls.patches:
            patch.start()
            cls.addClassCleanup(patch.stop)
        with mock.patch.object(QSI, "adaptive_levin_sincos", recorder):
            for item in cls.items:
                QSI.phase_group_Levin_integral(
                    case.model,
                    case.k.k,
                    case.q.k,
                    case.r.k,
                    item["regime"],
                    cls.G,
                    item["Tq"],
                    item["Tr"],
                    FakeZ(case.z_resp),
                    max_z=item["z_max"],
                    min_z=item["z_min"],
                    atol=1e-25,
                    rtol=1e-10,
                )
        cls.calls = recorder.calls

    @staticmethod
    def callables(call):
        yield from (("f_sin", call["f"][0]), ("f_cos", call["f"][1]))
        yield from ((name, call["theta"][name]) for name in PHASE)

    def test_every_callable_gives_the_same_bits(self):
        # one group of (F, F, T), two of (T, F, T) and four of (T, T, T)
        self.assertEqual(len(self.calls), 7)
        for call in self.calls:
            a, b = call["x_span"]
            knots = np.array(call["kw"]["knots"])
            self.assertGreater(knots.size, 0)
            x = np.concatenate(
                [
                    np.random.default_rng(6).uniform(a, b, 700),
                    [a, b],
                    knots[:: max(1, knots.size // 100)],
                ]
            )
            for name, f in self.callables(call):
                label = f"{call['label']}: {name}"
                self.assertSameBits(f(x), one_by_one(f, x), label)
                self.assertTrue(_detect_vectorized(f, np.linspace(a, b, 5)), label)

    def test_the_smooth_T_above_the_numeric_region(self):
        """T = 1 and dT/dz = 0 exactly above it, in an array that straddles the top."""
        T = self.items[0]["Tq"]
        top = T._numeric_max_z
        z = np.concatenate([top * np.array([0.9, 0.99, 1.0, 1.01, 3.0]), [top]])
        for f in (T.T, T.dT_dz):
            self.assertSameBits(f(z), one_by_one(f, z), f.__name__)
        self.assertEqual(T.T(z)[4], 1.0)
        self.assertEqual(T.dT_dz(z)[4], 0.0)
        low = 0.5 * T._numeric_min_z
        self.assertSameError(T.T, np.array([top, low]), low)

    def test_T_outside_the_WKB_region(self):
        T = self.items[-1]["Tq"]
        z_max, z_min = T.WKB_region
        middle = 0.5 * (z_max + z_min)
        for offender in (2.0 * z_max, 0.5 * z_min):
            for f in (T.M, T.dlnM_dz, T.omega):
                self.assertSameError(f, np.array([middle, offender]), offender)

    def test_the_solver_uses_arrays(self):
        """
        Every callable's single points are accounted for: two when the solver checks whether it
        takes arrays, the phase at the two ends of every region solved, and the root finding.
        """
        for call in self.calls:
            points, grids = Counter(), Counter()

            def counted(name, f):
                def g(x):
                    if isinstance(x, np.ndarray):
                        grids[name] += x.size
                    else:
                        points[name] += 1
                    return f(x)

                return g

            callables = {n: counted(n, f) for n, f in self.callables(call)}
            data = adaptive_levin_sincos(
                call["x_span"],
                [callables["f_sin"], callables["f_cos"]],
                {name: callables[name] for name in PHASE},
                **call["kw"],
            )
            regions = data["num_subregion_solves"] + data["num_knot_solves"] + 1
            allowed = {
                "f_sin": 2,
                "f_cos": 2,
                "theta": 2,
                "theta_mod_2pi": 2 + 2 * regions,
                "theta_deriv": 60,
            }
            for name, most in allowed.items():
                label = f"{call['label']}: {name}"
                self.assertLessEqual(points[name], most, label)
                self.assertGreater(grids[name], 0, label)

    def test_the_cached_amplitudes_are_read_only(self):
        for call in self.calls:
            x = np.linspace(*call["x_span"], 12)
            for f in call["f"]:
                with self.assertRaises(ValueError):
                    f(x)[0] = 0.0
                self.assertIs(f(x), f(x.copy()))

    def test_signed_sum(self):
        """What sum() gives on floats, which a plain sum of arrays does not."""
        rng = np.random.default_rng(7)
        terms = [rng.uniform(-1e8, 1e8, 5000) for _ in range(3)]
        scalar = np.array([sum(t) for t in zip(*(t.tolist() for t in terms))])
        self.assertSameBits(_signed_sum(terms), scalar, "three terms")
        self.assertGreater(int((sum(terms) != scalar).sum()), 100)


if __name__ == "__main__":
    unittest.main()
