"""
prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md section 3, as amended at Part A''s stop
(section 9.3): the knot re-solve on a trusted Levin leaf (variant VKDH5 of 08 Part A'').

With the integrand's knots supplied (adaptive_levin_sincos(..., knots=...)), a Levin leaf the trust check and the
rate rules trust, spanning m >= _LEVIN_KNOT_MIN_KNOTS (1) knots strictly inside it, is re-solved on its m + 1 knot
intervals, K their math.fsum; it declares D + |K - Q|, D = max(abserr, delta1) / (1 - r) the trust declaration,
and returns K (value_kind "knots") if m >= _LEVIN_KNOT_VALUE_MIN_KNOTS (5), else Q ("quarters"). It stays
trusted. The counts num_knot_checks, num_knot_values and num_knot_solves, and knots_supplied, are in the result;
the interval solves are made outside the driver's _solve() and are in no other count.

The constructed integrand of (a), (c) and (d): on [0, 1], f = (p, 0) against sin(theta), theta = 90 pi x (V =
90 pi over the region, theta' supplied, so no stationary point and no rate-rule refusal), p piecewise linear,
p(x) = 1 + x/2 + eps z(x) with z linear between 40 knots drawn uniformly in (0, 1) (numpy default_rng, seed
5008) and values uniform in [-1, 1], eps = 1e-6: a derivative jump at every knot. Its integral is exact in closed
form, piece by piece (mpmath at 40 digits). At production's N = 24 and rtol = 1e-6, without knots, the call ends
on its root leaf, trusted (r = 0.165), its error 5.9 times its declaration: the blind spot (08 section 0.1), its
leaf, halves and quarters sharing the error the collocation makes at the kinks. The integrand was chosen by a
search over seeds, knot counts and V in the agent's scratchpad, recorded in 08's log.

The parent is the dispatch commit's module (PARENT_SHA_08, 07d's code), read with `git show` and executed under
another name, as the other modules of this directory read their parents.

No Ray and no datastore.
"""

import math
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import mpmath as mp
import numpy as np

import AdaptiveLevin.levin_quadrature as lq
from AdaptiveLevin.levin_quadrature import adaptive_levin_sincos

PARENT_SHA_08 = "d4056584e694aab49f6af69871b129df5732964e"
_PARENT_NAME_08 = "levin_quadrature_parent_08_d405658"
_REPO = Path(__file__).resolve().parents[2]

mp.mp.dps = 40


def load_parent_08():
    """
    The dispatch commit's module: AdaptiveLevin/levin_quadrature.py at PARENT_SHA_08 (07d's code), read with
    `git show` and executed as a module of another name, once per process.
    """
    module = sys.modules.get(_PARENT_NAME_08)
    if module is None:
        source = subprocess.run(
            [
                "git",
                "-C",
                str(_REPO),
                "show",
                f"{PARENT_SHA_08}:AdaptiveLevin/levin_quadrature.py",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        module = types.ModuleType(_PARENT_NAME_08)
        module.__file__ = (
            f"<git show {PARENT_SHA_08[:7]}:AdaptiveLevin/levin_quadrature.py>"
        )
        sys.modules[_PARENT_NAME_08] = module
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------------------------------------------
# (a)'s integrand: piecewise linear amplitude with 40 knots, V = 90 pi
# ---------------------------------------------------------------------------------------------------------------

N_ORDER = 24
RTOL = 1.0e-6
ATOL = 1.0e-15
OMEGA = 90.0 * math.pi
_RNG = np.random.default_rng(5008)
KNOTS = np.sort(_RNG.uniform(0.0, 1.0, 40))
_XS = np.concatenate([[0.0], KNOTS, [1.0]])
_YS = 1.0 + 0.5 * _XS + 1.0e-6 * _RNG.uniform(-1.0, 1.0, len(_XS))


def amplitude(x):
    """p(x): linear between consecutive points of _XS, through _YS."""
    x = float(x)
    i = int(np.searchsorted(_XS, x, side="right")) - 1
    i = min(max(i, 0), len(_XS) - 2)
    t = (x - _XS[i]) / (_XS[i + 1] - _XS[i])
    return _YS[i] * (1.0 - t) + _YS[i + 1] * t


F_A = [amplitude, lambda x: 0.0]
THETA_A = {"theta": lambda x: OMEGA * x, "theta_deriv": lambda x: OMEGA + 0.0 * x}


def exact(lo, hi):
    """int_lo^hi p(x) sin(omega x) dx, each linear piece integrated in closed form at 40 digits."""
    a, b = min(lo, hi), max(lo, hi)
    points = [a] + [float(x) for x in _XS if a < x < b] + [b]
    w = mp.mpf(OMEGA)
    total = mp.mpf(0)
    for u, v in zip(points[:-1], points[1:]):
        i = int(np.searchsorted(_XS, 0.5 * (u + v), side="right")) - 1
        x0, x1 = mp.mpf(float(_XS[i])), mp.mpf(float(_XS[i + 1]))
        y0, y1 = mp.mpf(float(_YS[i])), mp.mpf(float(_YS[i + 1]))
        slope = (y1 - y0) / (x1 - x0)
        intercept = y0 - slope * x0

        def F(x):
            return (
                -(intercept + slope * x) * mp.cos(w * x) / w
                + slope * mp.sin(w * x) / w**2
            )

        total += F(mp.mpf(v)) - F(mp.mpf(u))
    return float(total) if lo <= hi else -float(total)


def solve(span):
    """One subregion solve with the driver's arguments for this call (single phase: no guard rates)."""
    return lq._adaptive_levin_subregion(
        span,
        F_A,
        lq._Basis_SinCos(THETA_A),
        id_label="test",
        chebyshev_order=N_ORDER,
        rtol=RTOL,
        vectorize_cache={},
    )


def leaf_check(a, b, knots):
    """
    The trust check and the knot re-solve on the leaf (a, b), recomputed here from the leaf's own solves: V_P, the
    halves at c = (a + b)/2, the quarters at (c + a)/2 and (b + c)/2; Q, delta1, delta2, r; K the fsum of the solves
    on the knot intervals of the ordered span (negated on a reversed span); and m, the knots strictly inside.
    """
    c = (b + a) / 2.0
    cL, cR = (c + a) / 2.0, (b + c) / 2.0
    own = solve((a, b))
    halves = solve((a, c))["value"] + solve((c, b))["value"]
    quarters = (solve((a, cL))["value"] + solve((cL, c))["value"]) + (
        solve((c, cR))["value"] + solve((cR, b))["value"]
    )
    delta1 = float(np.fabs(own["value"] - halves))
    delta2 = float(np.fabs(halves - quarters))
    lo, hi = min(a, b), max(a, b)
    inside = [float(k) for k in sorted(knots) if lo < k < hi]
    breaks = [lo] + inside + [hi]
    K = math.fsum(solve((u, v))["value"] for u, v in zip(breaks[:-1], breaks[1:]))
    if a > b:
        K = -K
    return {
        "V_P": own["value"],
        "Q": quarters,
        "delta1": delta1,
        "delta2": delta2,
        "r": delta2 / delta1,
        "K": K,
        "m": len(inside),
    }


def declared_D(region, check):
    """D = max(abserr, delta1) / (1 - r), as _check_leaf forms it."""
    return max(region.abserr, check["delta1"]) / (1.0 - check["r"])


REGION_FIELDS = (
    "start",
    "end",
    "depth",
    "type",
    "abserr",
    "relerr",
    "phase_err",
    "phase_limited",
    "value",
    "value_kind",
    "value_own",
    "trusted",
    "delta1",
    "delta2",
    "convergence_ratio",
    "declared_resolution",
    "total_err",
    "budget_err",
    "node_error_signed",
    "phase_err_less_node",
    "window",
    "guarded",
    "guard_at_depth_max",
)
CALL_KEYS = (
    "value",
    "abserr",
    "converged",
    "num_regions",
    "max_depth",
    "num_cc_solves",
    "num_subregion_solves",
    "num_untrusted_regions",
    "num_edge_rule_refusals",
    "num_range_rule_refusals",
    "num_chase_stops",
)


class TestBlindSpot(unittest.TestCase):
    """(a) The constructed piecewise integrand: the blind spot reproduced without knots, and fixed with them."""

    @classmethod
    def setUpClass(cls):
        cls.reference = exact(0.0, 1.0)
        cls.check = leaf_check(0.0, 1.0, KNOTS)

    def test_a1_without_knots_a_trusted_leaf_understates(self):
        """
        Without knots (knots=None, 07d's code), the call ends on its root leaf, a trusted Levin leaf over all 40
        knots, r < 1/4, whose true error is above its declaration (and its call's abserr): the blind spot.
        """
        data = adaptive_levin_sincos(
            (0.0, 1.0),
            F_A,
            THETA_A,
            atol=ATOL,
            rtol=RTOL,
            chebyshev_order=N_ORDER,
        )
        self.assertEqual(data["num_regions"], 1)
        leaf = data["regions"][0]
        self.assertEqual(leaf.type, "Levin")
        self.assertTrue(leaf.trusted)
        self.assertLess(leaf.convergence_ratio, 0.25)
        self.assertEqual(self.check["m"], 40)
        true_error = abs(leaf.value - self.reference)
        print(
            f"\n[(a) no knots] r={leaf.convergence_ratio:.4g} declared={leaf.declared_resolution:.4g} "
            f"e'={leaf.budget_err:.4g} true={true_error:.4g} ratio={true_error / leaf.budget_err:.3f}"
        )
        self.assertGreater(true_error, leaf.budget_err)
        self.assertGreater(true_error, leaf.declared_resolution)
        self.assertTrue(data["converged"])
        self.assertGreater(abs(data["value"] - self.reference), data["abserr"])
        self.assertEqual(data["num_knot_checks"], 0)
        self.assertFalse(data["knots_supplied"])

    def test_a2_with_knots_the_leaf_returns_K_and_bounds_its_error(self):
        """
        With the knots, that leaf (held as the returned leaf by depth_max = 0) returns K (value kind "knots"),
        declares D + |K - Q| with D and Q recomputed here from the leaf's own solves, bit for bit, and the
        declaration is at or above its true error; it stays trusted. The call at depth_max = 0 is unconverged.
        """
        data = adaptive_levin_sincos(
            (0.0, 1.0),
            F_A,
            THETA_A,
            atol=ATOL,
            rtol=RTOL,
            chebyshev_order=N_ORDER,
            depth_max=0,
            knots=list(KNOTS),
        )
        self.assertEqual(data["num_regions"], 1)
        leaf = data["regions"][0]
        check = self.check
        self.assertTrue(leaf.trusted)
        self.assertEqual(leaf.value_kind, "knots")
        self.assertEqual(leaf.value.hex(), check["K"].hex())
        self.assertEqual(leaf.value_own.hex(), check["V_P"].hex())
        self.assertEqual(leaf.convergence_ratio.hex(), check["r"].hex())
        D = declared_D(leaf, check)
        expected = D + float(np.fabs(check["K"] - check["Q"]))
        self.assertEqual(leaf.declared_resolution.hex(), expected.hex())
        true_error = abs(leaf.value - self.reference)
        print(
            f"\n[(a) knots, depth_max 0] D={D:.4g} |K-Q|={abs(check['K'] - check['Q']):.4g} "
            f"declared={leaf.declared_resolution:.4g} true={true_error:.4g} "
            f"ratio={true_error / leaf.declared_resolution:.3g}"
        )
        self.assertGreaterEqual(leaf.declared_resolution, true_error)
        self.assertGreaterEqual(data["abserr"], abs(data["value"] - self.reference))
        self.assertFalse(data["converged"])
        self.assertEqual(data["num_knot_checks"], 1)
        self.assertEqual(data["num_knot_values"], 1)
        self.assertEqual(data["num_knot_solves"], 41)

    def test_a3_with_knots_the_call_is_honest(self):
        """With the knots and the default depth, the call is honest or unconverged against the exact integral."""
        data = adaptive_levin_sincos(
            (0.0, 1.0),
            F_A,
            THETA_A,
            atol=ATOL,
            rtol=RTOL,
            chebyshev_order=N_ORDER,
            knots=list(KNOTS),
        )
        error = abs(data["value"] - self.reference)
        print(
            f"\n[(a) knots] converged={data['converged']} regions={data['num_regions']} "
            f"error/abserr={error / data['abserr']:.3g} checks={data['num_knot_checks']} "
            f"values={data['num_knot_values']} solves={data['num_knot_solves']}"
        )
        self.assertTrue(error <= data["abserr"] or not data["converged"])
        self.assertGreater(data["num_knot_checks"], 0)
        for leaf in data["regions"]:
            with self.subTest(leaf=(leaf.start, leaf.end)):
                self.assertLessEqual(
                    abs(leaf.value - exact(leaf.start, leaf.end)), leaf.budget_err
                )

    def test_a4_reversed_span_K_keeps_the_orientation(self):
        """
        On the reversed span (1, 0) the knot intervals are solved ascending and K is negated, so that K and Q
        integrate in the same direction: the leaf returns K = -(the ascending fsum), within its declaration of the
        exact reversed integral.
        """
        data = adaptive_levin_sincos(
            (1.0, 0.0),
            F_A,
            THETA_A,
            atol=ATOL,
            rtol=RTOL,
            chebyshev_order=N_ORDER,
            depth_max=0,
            knots=list(KNOTS),
        )
        leaf = data["regions"][0]
        check = leaf_check(1.0, 0.0, KNOTS)
        self.assertTrue(leaf.trusted)
        self.assertEqual(leaf.value_kind, "knots")
        self.assertEqual(leaf.value.hex(), check["K"].hex())
        # K, the reversed integral, has the sign of -(the integral from 0 to 1)
        self.assertEqual(np.sign(check["K"]), -np.sign(self.reference))
        self.assertGreaterEqual(
            leaf.declared_resolution, abs(leaf.value - exact(1.0, 0.0))
        )


class TestArgument(unittest.TestCase):
    """(b) knots=None and knots=[] are 07d's computation; knots no trusted Levin leaf spans change nothing."""

    def assert_same(self, data, parent, label):
        for key in CALL_KEYS:
            self.assertEqual(repr(data[key]), repr(parent[key]), f"{label}: {key}")
        self.assertEqual(len(data["regions"]), len(parent["regions"]))
        for new, old in zip(data["regions"], parent["regions"]):
            for name in REGION_FIELDS:
                self.assertEqual(
                    repr(getattr(new, name)),
                    repr(getattr(old, name)),
                    f"{label}: {name}",
                )
        self.assertEqual(data["num_knot_checks"], 0, label)
        self.assertEqual(data["num_knot_values"], 0, label)
        self.assertEqual(data["num_knot_solves"], 0, label)

    def test_b1_none_and_empty_on_a(self):
        """(a)'s integrand: knots=None and knots=[] each equal the parent; knots_supplied False and True."""
        kwargs = dict(atol=ATOL, rtol=RTOL, chebyshev_order=N_ORDER)
        parent = load_parent_08().adaptive_levin_sincos(
            (0.0, 1.0), F_A, THETA_A, **kwargs
        )
        for knots, supplied in ((None, False), ([], True)):
            with self.subTest(knots=knots):
                data = adaptive_levin_sincos(
                    (0.0, 1.0), F_A, THETA_A, knots=knots, **kwargs
                )
                self.assert_same(data, parent, f"(a) knots={knots}")
                self.assertIs(data["knots_supplied"], supplied)

    def test_b2_none_empty_and_outside_on_an_existing_test(self):
        """
        07d's (d) integrand (07c's (f1): theta = 1e3 x on [0, 1], f = (e^{-x}, cos 30x), four trusted Levin leaves):
        knots=None, knots=[] and knots all outside the span each equal the parent.
        """
        f = [lambda x: np.exp(-x), lambda x: np.cos(30.0 * x)]
        theta = {"theta": lambda x: 1.0e3 * x, "theta_deriv": lambda x: 1.0e3 + 0.0 * x}
        kwargs = dict(atol=1e-14, rtol=1e-7)
        parent = load_parent_08().adaptive_levin_sincos((0.0, 1.0), f, theta, **kwargs)
        for knots in (None, [], [-0.5, 0.0, 1.0, 1.25, 7.0]):
            with self.subTest(knots=knots):
                data = adaptive_levin_sincos(
                    (0.0, 1.0), f, theta, knots=knots, **kwargs
                )
                self.assert_same(data, parent, f"(f1) knots={knots}")

    def test_b3_knots_only_inside_clenshaw_curtis_leaves(self):
        """
        theta = 1e3 (x - 1/2)^2 on [0, 1] (07d's (e), noise-free): knots strictly inside the stationary point's
        window pieces, which are Clenshaw-Curtis leaves, and inside no Levin leaf, change nothing.
        """
        f = [lambda x: np.exp(-x), lambda x: np.cos(x)]
        theta = {
            "theta": lambda x: 1.0e3 * ((x - 0.5) * (x - 0.5)),
            "theta_deriv": lambda x: 2.0e3 * (x - 0.5),
        }
        kwargs = dict(atol=1e-16, rtol=1e-8, depth_max=12)
        parent = load_parent_08().adaptive_levin_sincos((0.0, 1.0), f, theta, **kwargs)
        windows = parent["stationary_windows"]
        self.assertEqual(len(windows), 1)
        lo, hi = windows[0]["lo"], windows[0]["hi"]
        knots = [lo + (hi - lo) * t for t in (0.13, 0.31, 0.5, 0.77)]
        data = adaptive_levin_sincos((0.0, 1.0), f, theta, knots=knots, **kwargs)
        self.assert_same(data, parent, "(e) knots in the window")
        for leaf in data["regions"]:
            if any(leaf.start < k < leaf.end for k in knots):
                self.assertEqual(leaf.type, "direct")

    def test_b4_unsorted_knots_as_sorted(self):
        """Unsorted knots give the same call as sorted ones, bit for bit."""
        kwargs = dict(atol=ATOL, rtol=RTOL, chebyshev_order=N_ORDER)
        sorted_data = adaptive_levin_sincos(
            (0.0, 1.0), F_A, THETA_A, knots=list(KNOTS), **kwargs
        )
        shuffled = list(KNOTS)
        np.random.default_rng(1).shuffle(shuffled)
        self.assertNotEqual(shuffled, list(KNOTS))
        data = adaptive_levin_sincos((0.0, 1.0), F_A, THETA_A, knots=shuffled, **kwargs)
        for key in CALL_KEYS + (
            "num_knot_checks",
            "num_knot_values",
            "num_knot_solves",
        ):
            self.assertEqual(repr(data[key]), repr(sorted_data[key]), key)
        for new, old in zip(data["regions"], sorted_data["regions"]):
            for name in REGION_FIELDS:
                self.assertEqual(
                    repr(getattr(new, name)), repr(getattr(old, name)), name
                )


class TestThresholds(unittest.TestCase):
    """
    (c) The two thresholds, on (a)'s root leaf, trusted, held by depth_max = 0 and accepted by atol = 1e-6, with
    knots the test places: one, four and five, at the first knots of (a).
    """

    def run_with(self, knots):
        intervals = []
        original = lq._adaptive_levin_subregion

        def wrapper(span, *args, **kwargs):
            if sys._getframe(1).f_code.co_name == "_check_leaf":
                intervals.append(tuple(span))
            return original(span, *args, **kwargs)

        with mock.patch.object(lq, "_adaptive_levin_subregion", wrapper):
            data = adaptive_levin_sincos(
                (0.0, 1.0),
                F_A,
                THETA_A,
                atol=1.0e-6,
                rtol=RTOL,
                chebyshev_order=N_ORDER,
                depth_max=0,
                knots=knots,
            )
        self.assertEqual(data["num_regions"], 1)
        leaf = data["regions"][0]
        self.assertTrue(leaf.trusted)
        self.assertEqual(leaf.type, "Levin")
        check = leaf_check(0.0, 1.0, knots)
        self.assertEqual(check["m"], len(knots))
        D = declared_D(leaf, check)
        expected = D + float(np.fabs(check["K"] - check["Q"]))
        self.assertEqual(leaf.declared_resolution.hex(), expected.hex())
        self.assertEqual(data["num_knot_checks"], 1)
        self.assertEqual(data["num_knot_solves"], len(knots) + 1)
        return data, leaf, check, intervals

    def test_c1_one_knot(self):
        """A leaf over one knot is re-solved as two intervals, re-declared, and returns Q."""
        knots = [float(KNOTS[0])]
        data, leaf, check, intervals = self.run_with(knots)
        self.assertEqual(intervals, [(0.0, knots[0]), (knots[0], 1.0)])
        self.assertEqual(leaf.value_kind, "quarters")
        self.assertEqual(leaf.value.hex(), check["Q"].hex())
        self.assertEqual(data["num_knot_values"], 0)

    def test_c4_four_knots(self):
        """A leaf over four knots is re-declared D + |K - Q| and returns Q."""
        knots = [float(k) for k in KNOTS[:4]]
        data, leaf, check, intervals = self.run_with(knots)
        self.assertEqual(len(intervals), 5)
        self.assertEqual(leaf.value_kind, "quarters")
        self.assertEqual(leaf.value.hex(), check["Q"].hex())
        self.assertEqual(data["num_knot_values"], 0)

    def test_c5_five_knots(self):
        """A leaf over five knots returns K, with the same form of declaration."""
        knots = [float(k) for k in KNOTS[:5]]
        data, leaf, check, intervals = self.run_with(knots)
        self.assertEqual(len(intervals), 6)
        self.assertEqual(leaf.value_kind, "knots")
        self.assertEqual(leaf.value.hex(), check["K"].hex())
        self.assertEqual(data["num_knot_values"], 1)


class TestCounts(unittest.TestCase):
    def test_d_counts(self):
        """
        (d) On (a) with knots: num_knot_checks equals the trusted Levin leaves re-solved on their knots,
        num_knot_values those of them over at least five knots, num_knot_solves the interval solves, each counted
        here through a wrapper of _adaptive_levin_subregion (an interval solve is one made from _check_leaf; a
        check's intervals start at the leaf's start, which is not a knot, and then at its knots). num_cc_solves and
        num_subregion_solves count only the driver's own solves (from _solve()): none of the interval solves,
        some of which go to Clenshaw-Curtis below the gate.
        """
        records = []
        original = lq._adaptive_levin_subregion

        def wrapper(span, *args, **kwargs):
            result = original(span, *args, **kwargs)
            records.append(
                (
                    sys._getframe(1).f_code.co_name,
                    tuple(span),
                    bool(result.get("is_direct", False)),
                )
            )
            return result

        with mock.patch.object(lq, "_adaptive_levin_subregion", wrapper):
            data = adaptive_levin_sincos(
                (0.0, 1.0),
                F_A,
                THETA_A,
                atol=ATOL,
                rtol=RTOL,
                chebyshev_order=N_ORDER,
                knots=list(KNOTS),
            )
        callers = {caller for caller, _, _ in records}
        self.assertLessEqual(callers, {"_solve", "_check_leaf"})
        intervals = [
            (span, direct)
            for caller, span, direct in records
            if caller == "_check_leaf"
        ]
        knot_set = {float(k) for k in KNOTS}
        groups = []
        for span, direct in intervals:
            if span[0] not in knot_set:
                groups.append([])
            groups[-1].append((span, direct))
        for group in groups:
            for (prev, _), (span, _) in zip(group[:-1], group[1:]):
                self.assertEqual(prev[1], span[0])
        print(
            f"\n[(d)] checks={data['num_knot_checks']} values={data['num_knot_values']} "
            f"solves={data['num_knot_solves']} interval solves at Clenshaw-Curtis="
            f"{sum(direct for _, direct in intervals)} num_cc_solves={data['num_cc_solves']}"
        )
        self.assertGreater(len(groups), 1)
        self.assertEqual(data["num_knot_checks"], len(groups))
        self.assertEqual(
            data["num_knot_values"], sum(len(group) - 1 >= 5 for group in groups)
        )
        self.assertEqual(data["num_knot_solves"], len(intervals))
        own = [(span, direct) for caller, span, direct in records if caller == "_solve"]
        self.assertEqual(data["num_subregion_solves"], len(own))
        self.assertEqual(data["num_cc_solves"], sum(direct for _, direct in own))
        self.assertGreater(sum(direct for _, direct in intervals), 0)


if __name__ == "__main__":
    unittest.main()
