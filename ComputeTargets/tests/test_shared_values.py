"""
The values the phase groups of one row share, and the last grid a cumulative table keeps
(prompts/phase-arrays prompt 01a, tests S1 to S6).

The groups are those of test_array_arguments.py: test_quadsource_knots.py's realistic Case, with
production's spline wrappers. No Ray and no datastore.
"""

import gc
import unittest
import weakref
from collections import Counter
from unittest import mock

import numpy as np

from AdaptiveLevin.levin_quadrature import adaptive_levin_sincos
from ComputeTargets.phase_groups import _remembered, build_phase_groups
from ComputeTargets.tests import test_array_arguments as arrays
from ComputeTargets.tests.test_array_arguments import (
    PHASE,
    SameBits,
    one_by_one,
    tables,
)

QUANTITIES = ("f_sin", "f_cos", *PHASE)


class TestSharedValues(SameBits):
    @classmethod
    def setUpClass(cls):
        # its groups' inputs, with the patches it needs; its own tests are not run again
        arrays.TestPhaseGroups.setUpClass()
        cls.addClassCleanup(arrays.TestPhaseGroups.doClassCleanups)
        cls.item = next(
            i for i in arrays.TestPhaseGroups.items if i["regime"] == (True,) * 3
        )
        cls.calls = [
            c for c in arrays.TestPhaseGroups.calls if "regime Gqr" in c["label"]
        ]

    def groups(self):
        """The four groups of (T, T, T), with a memory of their own, empty."""
        functions = arrays.TestPhaseGroups.case.model.functions
        groups = build_phase_groups(
            self.item["regime"],
            Gk=arrays.TestPhaseGroups.G,
            Tq=self.item["Tq"],
            Tr=self.item["Tr"],
            model_functions=functions,
            w_background=functions.wBackground,
        )
        self.assertEqual(len(groups), 4)
        return groups

    @staticmethod
    def factors(groups):
        """The adapters of G, q and r."""
        return [f for _, f in groups[0].theta.__closure__[0].cell_contents]

    def solve(self, groups):
        self.assertEqual(len(self.calls), 4)
        for group, call in zip(groups, self.calls):
            self.assertTrue(call["label"].endswith("group " + group.label))
            adaptive_levin_sincos(
                call["x_span"],
                [group.f_sin, group.f_cos],
                group.levin_theta(),
                **call["kw"],
            )

    def test_s1_a_warm_memory_gives_the_same_bits(self):
        a, b = self.calls[0]["x_span"]
        rng = np.random.default_rng(11)
        first = np.sort(rng.uniform(a, b, 40))
        last_differs, first_differs = first.copy(), first.copy()
        last_differs[-1] = 0.5 * (first[-2] + first[-1])
        first_differs[0] = 0.5 * (first[0] + first[1])
        grids = [first, last_differs, first_differs, first[:-1], first[::-1].copy()]
        grids += [first[::2], np.array([a, b]), rng.uniform(a, b, 176)]

        # what a scalar call gives in groups that have been asked for nothing else
        expected = {}
        for n, group in enumerate(self.groups()):
            for name in QUANTITIES:
                f = getattr(group, name)
                for m, x in enumerate(grids):
                    expected[n, name, m] = one_by_one(f, x)

        groups = self.groups()
        order = [key for key in expected for _ in range(2)]
        rng.shuffle(order)
        for n, name, m in order:
            n, m = int(n), int(m)
            f = getattr(groups[n], name)
            label = f"{groups[n].label} {name}, grid {m}"
            self.assertSameBits(f(grids[m]), expected[n, name, m], label)
            self.assertEqual(f(float(grids[m][1])), expected[n, name, m][1], label)

    def test_s2_no_grid_is_computed_twice(self):
        """Under the four integrals of a row, no quantity is asked for one grid more than once."""
        asked = Counter()

        def counted(name, f):
            def g(x, **kwargs):
                if isinstance(x, np.ndarray):
                    asked[name, x.tobytes()] += 1
                return f(x, **kwargs)

            return g

        Tq, Tr, G = self.item["Tq"], self.item["Tr"], arrays.TestPhaseGroups.G
        self.assertIsNot(Tq, Tr)
        watched = [(T, name) for T in (Tq, Tr) for name in ("omega", "M", "dlnM_dz")]
        watched += [
            (f.phase, n) for f in (Tq, Tr, G) for n in ("raw_theta", "theta_mod_2pi")
        ]
        watched.append((G.phase, "theta_deriv"))
        for n, (owner, name) in enumerate(watched):
            patch = mock.patch.object(owner, name, counted(n, getattr(owner, name)))
            patch.start()
            self.addCleanup(patch.stop)
        self.solve(self.groups())

        for n, (_, name) in enumerate(watched):
            grids = [times for (m, _), times in asked.items() if m == n]
            self.assertGreater(len(grids), 10, name)
            self.assertEqual(max(grids), 1, name)

    def test_s3_nothing_returned_can_change_the_memory(self):
        x = np.linspace(*self.calls[0]["x_span"], 12)
        groups = self.groups()
        factors = self.factors(groups)
        remembered = [f for g in groups for f in (g.f_sin, g.f_cos)]
        remembered += [f for a in factors for f in (a.raw_theta, a.theta_mod_2pi)]
        remembered += [factors[0].theta_deriv, factors[1].omega, factors[2].omega]
        for f in remembered:
            with self.assertRaises(ValueError):
                f(x)[0] = 0.0
            self.assertIs(f(x), f(x.copy()))
        for group in groups:
            for name in PHASE:
                f = getattr(group, name)
                answer = f(x)
                before = answer.copy()
                answer[0] = 1e300  # a new array: the caller's own
                self.assertSameBits(f(x), before, name)
        table = tables("QCD_Consistent")["tau"]
        for array in table.end_partial(table.z_nodes[5:9] * 1.0001):
            with self.assertRaises(ValueError):
                array[0] = 0

    def test_s4_the_memory_goes_with_the_groups(self):
        x = np.linspace(*self.calls[0]["x_span"], 12)
        groups = self.groups()
        G, q, r = self.factors(groups)
        kept = [groups[3].f_cos(x), G.theta_deriv(x), q.omega(x), r.omega(x)]
        for factor in (G, q, r):
            kept += [factor.raw_theta(x), factor.theta_mod_2pi(x)]
        kept = [weakref.ref(array) for array in kept]
        self.assertTrue(gc.isenabled())
        gc.disable()
        try:
            self.assertTrue(all(ref() is not None for ref in kept))
            del G, q, r, factor
            self.solve(groups)
            self.assertTrue(all(ref() is not None for ref in kept))
            del groups
            self.assertTrue(all(ref() is None for ref in kept))
        finally:
            gc.enable()

    def test_s5_a_table_keeps_the_right_grid(self):
        by_name = tables("QCD_Cosmology")
        tau, cs_tau = by_name["tau"], by_name["cs_tau"]
        A = np.geomspace(2.0e13, 3.0e9, 25)
        B = A * 1.003

        def expected(table, z):
            pairs = [table.end_partial(v) for v in z.tolist()]
            return [np.array(column) for column in zip(*pairs)]

        def check(table, z):
            for got, want in zip(table.end_partial(z), expected(table, z)):
                self.assertSameBits(got, want, table.label)

        for z in (A, B, A, A):
            check(tau, z)
        for table in (tau, cs_tau, tau, cs_tau):
            check(table, B)
        # the same array object, after its contents change
        z = A.copy()
        check(tau, z)
        z[-1] *= 1.01
        check(tau, z)
        # and a grid asked for twice running calls no integrand the second time
        used = tau.total_evaluations
        tau.end_partial(z.copy())
        self.assertEqual(tau.total_evaluations, used)

    def test_s6_an_error_is_not_remembered(self):
        T = self.item["Tq"]
        a, b = self.calls[0]["x_span"]
        good = np.linspace(a, b, 12)
        bad = good.copy()
        bad[7] = 1.5 * np.log1p(T.WKB_region[0])
        fresh, groups = self.groups(), self.groups()
        for name in QUANTITIES:
            f = getattr(groups[1], name)
            for _ in range(2):
                self.assertSameError(f, bad, float(bad[7]))
            expected = one_by_one(getattr(fresh[1], name), good)
            self.assertSameBits(f(good), expected, name)

        table = tables("QCD_Consistent")["tau"]
        z = table.z_nodes[5:9] * 1.0001
        beyond = np.append(z, 2.0 * table.z_nodes[0])
        for _ in range(2):
            self.assertSameError(table.end_partial, beyond, float(beyond[-1]))
        expected = [table.end_partial(v)[1] for v in z.tolist()]
        self.assertSameBits(table.end_partial(z)[1], np.array(expected), "after")

    def test_the_type_of_a_single_abscissa_is_kept_apart(self):
        """sum() compensates floats and not np.float64s, so one must not be answered with the other's."""
        f = _remembered(lambda x: x)
        self.assertIs(type(f(1.5)), float)
        self.assertIs(type(f(np.float64(1.5))), np.float64)


if __name__ == "__main__":
    unittest.main()
