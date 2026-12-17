"""
`handover` prompt 21 §2.9: the exact-phase adapter, ``ComputeTargets/exact_phase.py``.

On prompt 16's constant-w stand-in (``exact_phase_standin.ConstWModel``), whose exact solution is
the Bessel-modulus phase, with a stand-in cosmology that declares null points where the test
chooses (``NullPointCosmology``), and a stand-in exit time (``StandinExit``). No Ray, no store.

Each threshold states its basis. The accuracy thresholds are measured: the worst error with a
margin, and at least ten times the reference's own error (``scipy.special`` against prompt 16's
40-digit ``Reference``) at the same points, which the record
``docs/handover/exact-phase-adapter/scripts/test_thresholds.py`` measures
(``out/test_thresholds.txt``).
"""

import unittest
from math import exp, expm1, log, log1p
from unittest import mock

from Collocation import kummer_collocation as kcol
from Collocation import kummer_ivp as kivp
from Collocation.kummer_ivp import integrate_kummer, restart_across
from Collocation.problem import KummerSolveError
from ComputeTargets import exact_phase as xp
from ComputeTargets.GkNumericIntegration import RHS as G_RHS
from ComputeTargets.TkNumericIntegration import RHS as T_RHS
from ComputeTargets.WKB_Gk import Gk_omegaEff_sq_correction, Gk_omegaEff_sq_leading
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_correction, Tk_omegaEff_sq_leading
from ComputeTargets.tests import exact_phase_standin as es

EPS = 2.220446049250313e-16
#: the stand-in's w for every test (prompt 16's 2/9: neither G = sin nor T's radiation case)
W = 2.0 / 9.0
#: null points, as x of the sector: one in K's band (between x(e5) and x(e2): T 84..4.2,
#: G 178..8.9), one below the junction spanning more than 150 rad (unmoved), one spanning less
#: (moved)
X_POINT = {
    "T": {"band": 20.0, "below": 400.0, "moved": 120.0},
    "G": {"band": 30.0, "below": 400.0, "moved": 220.0},
}

#: End to end, against scipy.special's Bessel modulus (measured in out/test_thresholds.txt). The
#: comparison is dominated by scipy's own error: against the 40-digit reference the adapter is off
#: by at most 2.5e-16 (y) and 3.4e-16 rad (R) below the junction and 2.3e-14 and 3.9e-14 above it,
#: while scipy itself is off by up to 1.05e-15 and 1.28e-13 below and 6.0e-14 and 8.3e-14 above.
#: Each threshold is at least 15 times scipy's own error at the same points, and 13 times or more
#: the worst error the test sees.
KC_Y_TOL = 2.0e-14
KC_R_TOL = 2.0e-12
K_Y_TOL = 1.0e-12
K_R_TOL = 2.0e-12
#: With and without null points: K's states above a point move by about 2 sigma m, measured
#: 1.61-1.95e-12 in y and 0.83-1.05e-12 rad in R by prompt 20
#: ([20-a-null-point-shifts-ks-states-above-it-by-the-standoff]); below it the solves differ by
#: K_c's own rounding (prompt 20: 9.9e-15). Five times the larger.
NULL_POINT_TOL = 1.0e-11


def build(sector, points=(), declare=True, k=None, stops=None, refuse=True):
    """A fresh solve on the stand-in, ``points`` given as x of the sector."""
    m0 = es.ConstWModel(sector, W)
    z_points = [m0.z_of_x(x) for x in points]
    model = es.ConstWModel(sector, W, z_points=z_points, declare=declare)
    kx = es.StandinExit(model, k=k)
    ph = xp.build_exact_phase(
        model, kx, es.SECT[sector], model.z_nodes, stops=stops, refuse=refuse
    )
    return model, kx, ph


def hexes(r):
    return tuple(
        float(getattr(r, f)).hex()
        for f in ("z", "t", "y", "p", "R", "alpha", "omega", "dlnM_dz", "dlnM_scale")
    )


def end_to_end_points(ph, n_kc=21, n_k=37):
    """The test's points: n_kc uniform in t on [t_bot, t_j], n_k uniform on (t_j, t_top]."""
    J = ph.junction
    below = [ph.t_bot + (J.t_j - ph.t_bot) * i / (n_kc - 1) for i in range(n_kc)]
    above = [J.t_j + (ph.t_top - J.t_j) * i / n_k for i in range(1, n_k + 1)]
    return below, above


def end_to_end_errors(model, ph):
    """Worst |dy| and |dR| (R from t_bot) below and above the junction against the exact."""
    below, above = end_to_end_points(ph)
    out = {}
    for part, ts in (("Kc", below), ("K", above)):
        ey = eR = 0.0
        for t in ts:
            r = ph.read_t(t)
            ey = max(ey, abs(r.y - model.exact_y(t)))
            eR = max(eR, abs(r.R - model.exact_R(t, ph.t_bot)))
        out[part] = (ey, eR)
    return out


class TestProblemCoefficients(unittest.TestCase):
    """SectorProblem's five quantities against production's split and the numerical RHS."""

    T_SAMPLES = (0.5, 1.7, 3.0, 4.4, 6.0)
    K = 10.0

    def setUp(self):
        self.model = es.VaryingModel()

    def problems(self):
        for sector, lead, corr in (
            ("Tk", Tk_omegaEff_sq_leading, Tk_omegaEff_sq_correction),
            ("Gk", Gk_omegaEff_sq_leading, Gk_omegaEff_sq_correction),
        ):
            yield sector, xp.SectorProblem(self.model, self.K, sector), lead, corr

    def test_alpha_lead_squared_is_s2_A(self):
        # Five roundings of half an ulp each (sqrt, two products, the square, s*s): 4.5 eps.
        for sector, P, lead, _ in self.problems():
            for t in self.T_SAMPLES:
                s = exp(t)
                ref = s * s * lead(self.model, self.K, expm1(t))
                self.assertLess(
                    abs(P.alpha_lead(t) ** 2 / ref - 1.0), 4.5 * EPS, (sector, t)
                )

    def test_q_rest_is_s2_C_minus_a_quarter(self):
        # s*s against s**2 and one subtraction: 4 eps of the larger term.
        for sector, P, _, corr in self.problems():
            for t in self.T_SAMPLES:
                C = corr(self.model, self.K, expm1(t))
                ref = exp(t) ** 2 * C - 0.25
                scale = max(abs(exp(t) ** 2 * C), 0.25)
                self.assertLessEqual(
                    abs(P.q_rest(t) - ref), 4.0 * EPS * scale, (sector, t)
                )

    def test_dln_alpha_lead_is_the_slope_of_ln_alpha_lead(self):
        # A centred difference with h = 1e-5: its truncation is h^2/6 |(ln alpha_lead)'''|, under
        # 2e-12 here (|(ln alpha_lead)'''| <= 0.11 on these samples), and its rounding about
        # eps |ln alpha_lead| / h, under 1e-10 (|ln alpha_lead| <= 4.3). Measured worst 8.6e-11;
        # threshold 5e-10.
        h = 1.0e-5
        for sector, P, _, _ in self.problems():
            for t in self.T_SAMPLES:
                fd = (log(P.alpha_lead(t + h)) - log(P.alpha_lead(t - h))) / (2.0 * h)
                self.assertLess(abs(log(P.alpha_lead(t))), 4.5)
                self.assertLess(abs(P.dln_alpha_lead(t) - fd), 5.0e-10, (sector, t))

    def test_friction_is_the_numerical_rhs_coefficient(self):
        # a_t = (1+z) a_z - 1, a_z read from the sector's numerical RHS at (v, v') = (0, 1).
        # A few roundings of O(5) terms: 1e-14 absolute.
        sup = mock.Mock(notify_available=False)
        for sector, P, _, _ in self.problems():
            rhs = T_RHS if sector == "Tk" else G_RHS
            for t in self.T_SAMPLES:
                z = expm1(t)
                a_z = -rhs(z, [0.0, 1.0], self.model, self.K, sup)[1]
                self.assertLess(
                    abs(P.friction(t) - ((1.0 + z) * a_z - 1.0)), 1.0e-14, (sector, t)
                )


class TestEndToEnd(unittest.TestCase):
    """y and R from ``read`` against the Bessel-modulus solution, below and above the junction."""

    def check(self, sector):
        model, _, ph = build(sector)
        self.assertTrue(ph.passed)
        self.assertFalse(ph.junction.moved)
        err = end_to_end_errors(model, ph)
        self.assertLess(err["Kc"][0], KC_Y_TOL)
        self.assertLess(err["Kc"][1], KC_R_TOL)
        self.assertLess(err["K"][0], K_Y_TOL)
        self.assertLess(err["K"][1], K_R_TOL)

    def test_T(self):
        self.check("T")

    def test_G(self):
        self.check("G")


class TestJunctionRule(unittest.TestCase):
    def test_a_point_spanning_more_than_150_rad_leaves_the_junction(self):
        for sector in ("T", "G"):
            model, kx, ph = build(sector, points=[X_POINT[sector]["below"]])
            J = ph.junction
            self.assertEqual(J.u_b, ph.points[0])
            self.assertGreater(J.span, xp.JUNCTION_SPAN)
            self.assertFalse(J.moved)
            self.assertEqual(J.t_j, log1p(kx.z_exit_subh_e5))
            self.assertEqual(ph.crossed, ())

    def test_a_point_spanning_less_moves_it_and_the_adapter_crosses_it(self):
        """§0.1: restart_across at u_b from K_c's state at t_j, then K from u_b + sigma."""
        for sector in ("T", "G"):
            model, kx, ph = build(sector, points=[X_POINT[sector]["moved"]])
            J, so = ph.junction, ph.standoff
            u_b = ph.points[0]
            self.assertLess(J.span, xp.JUNCTION_SPAN)
            self.assertTrue(J.moved)
            self.assertEqual(J.u_b, u_b)
            self.assertEqual(J.t_j, u_b - so)
            self.assertEqual(ph.crossed[0], u_b)
            # alpha continuous across the crossing, to the rounding of the restart (prompt 20
            # found 2.2e-16; 4.5 eps)
            lo = ph.read_t(u_b - so, "lo")
            hi = ph.read_t(u_b + so, "hi")
            self.assertLess(abs(hi.alpha / lo.alpha - 1.0), 4.5 * EPS)
            # the same as restart_across and integrate_kummer from u_b + sigma, bit for bit
            P = xp.SectorProblem(model, kx.k.k, es.SECT[sector])
            after = restart_across(P, u_b, so, *ph.kc.state(J.t_j, "lo"))
            stops = [s for s in ph.stops if s > u_b + so]
            ref = integrate_kummer(
                P,
                u_b + so,
                after,
                ph.t_top,
                points=ph.points,
                standoff=so,
                tol=xp.K_TOL,
                stops=stops,
            )
            self.assertEqual(ph.states[u_b + so], after)
            for s in stops:
                self.assertEqual(
                    [v.hex() for v in ph.states[s]], [v.hex() for v in ref.states[s]], s
                )


class TestNullPoints(unittest.TestCase):
    """C3's analogue: a null point in K's band and one below the junction."""

    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for sector in ("T", "G"):
            pts = [X_POINT[sector]["band"], X_POINT[sector]["below"]]
            cls.cases[sector] = (build(sector)[2], build(sector, points=pts))

    def test_readings_agree_with_and_without_the_points(self):
        for sector, (bare, (model, _, ph)) in self.cases.items():
            self.assertEqual(len(ph.points), 2)
            below, above = end_to_end_points(ph)
            worst = 0.0
            for t in below + above:
                if any(u - ph.standoff < t < u + ph.standoff for u in ph.points):
                    continue
                a, b = ph.read_t(t), bare.read_t(t)
                worst = max(
                    worst, abs(a.y - b.y), abs(a.R - b.R), abs(a.alpha / b.alpha - 1)
                )
            self.assertLess(worst, NULL_POINT_TOL, sector)

    def test_the_stop_set_holds_the_side_samples(self):
        for sector, (_, (_, _, ph)) in self.cases.items():
            u = max(ph.points)
            so = ph.standoff
            self.assertGreater(u, ph.junction.t_j)
            for t in (u - 2 * so, u - so, u + so, u + 2 * so):
                self.assertIn(t, ph.stops)
                self.assertIn(t, ph.states)
            # the point below the junction is K_c's: no stop there
            self.assertFalse(any(s < ph.junction.t_j for s in ph.stops))

    def test_side_at_the_standoff_edges(self):
        for sector, (_, (_, _, ph)) in self.cases.items():
            so = ph.standoff
            for u in ph.points:
                self.assertEqual(
                    ph.state_t(u - so, "lo"), ph.state_t(u - so), (sector, u)
                )
                self.assertEqual(ph.state_t(u + so, "hi"), ph.state_t(u + so))
                with self.assertRaisesRegex(ValueError, "lower edge of the gap"):
                    ph.read_t(u - so, "hi")
                with self.assertRaisesRegex(ValueError, "upper edge of the gap"):
                    ph.read_t(u + so, "lo")
            u = max(ph.points)
            self.assertEqual(ph.state_t(u - so, "lo"), ph.states[u - so])
            self.assertEqual(ph.state_t(u + so, "hi"), ph.states[u + so])

    def test_a_read_inside_the_gap_raises(self):
        for sector, (_, (_, _, ph)) in self.cases.items():
            for u in ph.points:
                with self.assertRaisesRegex(ValueError, "inside the standoff gap"):
                    ph.read_t(u)
                with self.assertRaisesRegex(ValueError, "inside the standoff gap"):
                    ph.read(expm1(u))


class TestDeclaration(unittest.TestCase):
    """The points come only from the cosmology's declaration."""

    def test_changing_the_declaration_changes_segments_and_stops(self):
        _, _, one = build("T", points=[X_POINT["T"]["band"]])
        _, _, two = build("T", points=[X_POINT["T"]["band"], X_POINT["T"]["below"]])
        self.assertEqual(len(one.points), 1)
        self.assertEqual(len(two.points), 2)
        self.assertEqual(len(one.kc_segments), 1)
        self.assertEqual(len(two.kc_segments), 2)
        u = min(two.points)
        self.assertEqual(two.kc_segments[0][1], u - two.standoff)
        self.assertEqual(two.kc_segments[1][0], u + two.standoff)
        # the band point's four side stops are the only stops either has that the bare solve has
        _, _, bare = build("T")
        u = one.points[0]
        so = one.standoff
        self.assertEqual(
            set(one.stops) - set(bare.stops),
            {u - 2 * so, u - so, u + so, u + 2 * so},
        )

    def test_a_cosmology_that_declares_nothing_gives_no_points(self):
        for declare in (True, False):
            _, _, ph = build("G", points=[], declare=declare)
            self.assertEqual(ph.points, ())
            self.assertEqual(len(ph.kc_segments), 1)
            self.assertEqual(ph.crossed, ())


class TestScheduling(unittest.TestCase):
    """Q5: a value depends on the stop set only, never on what else was asked for."""

    def test_readings_do_not_depend_on_the_order(self):
        for sector in ("T", "G"):
            pts = [X_POINT[sector]["band"]]
            _, _, first = build(sector, points=pts)
            _, _, second = build(sector, points=pts)
            self.assertIsNot(first, second)
            st = [s for s in first.stops if s > first.junction.t_j]
            ts = [st[3], st[10], st[-1]]
            ts += [0.5 * (st[i] + st[i + 1]) for i in (2, 9, 40, len(st) - 3)]
            ts += [first.t_bot, 0.5 * (first.t_bot + first.junction.t_j)]
            # two off-stop points between the same pair of stops: the second must not start from
            # the first
            ts += [st[20] + f * (st[21] - st[20]) for f in (0.3, 0.7)]
            a = {t: hexes(first.read_t(t)) for t in ts}
            b = {t: hexes(second.read_t(t)) for t in reversed(ts)}
            self.assertEqual(a, b, sector)
            # an off-stop value, asked for alone first and again after the rest
            t_off = ts[-1]
            _, _, third = build(sector, points=pts)
            alone = hexes(third.read_t(t_off))
            for t in ts:
                third.read_t(t)
            self.assertEqual(alone, hexes(third.read_t(t_off)))
            self.assertEqual(alone, a[t_off])

    def test_a_short_integration_does_not_join_the_stop_set(self):
        _, _, ph = build("T")
        stops, states = ph.stops, dict(ph.states)
        st = [s for s in stops if s > ph.junction.t_j]
        t_off = 0.5 * (st[5] + st[6])
        self.assertNotIn(t_off, stops)
        ph.read_t(t_off)
        self.assertEqual(ph.stops, stops)
        self.assertEqual(dict(ph.states), states)
        self.assertNotIn(t_off, ph.states)
        with self.assertRaises(AttributeError):
            ph.stops = ()


class TestCache(unittest.TestCase):
    """Q5 and Q7: the cache's key, guard and cap."""

    def setUp(self):
        xp.clear_exact_phase_cache()
        self.model = es.ConstWModel("T", W)
        self.kx = es.StandinExit(self.model)
        self.grid = self.model.z_nodes

    def tearDown(self):
        xp.clear_exact_phase_cache()

    def cached(self, model=None, kx=None, sector="Tk", store_id=None):
        return xp.cached_exact_phase(
            model or self.model, kx or self.kx, sector, self.grid, store_id=store_id
        )

    def test_a_hit_returns_the_same_object(self):
        first, reused = self.cached()
        self.assertFalse(reused)
        again, reused = self.cached()
        self.assertTrue(reused)
        self.assertIs(again, first)
        self.assertEqual(xp.exact_phase_cache_size(), 1)

    def test_store_id_k_sector_and_setting_each_miss(self):
        base, _ = self.cached(store_id=1)
        other, reused = self.cached(store_id=2)
        self.assertFalse(reused)
        self.assertIsNot(other, base)
        kx2 = es.StandinExit(self.model, k=self.model.k * 1.01)
        _, reused = self.cached(kx=kx2, store_id=1)
        self.assertFalse(reused)
        _, reused = self.cached(sector="Gk", store_id=1)
        self.assertFalse(reused)
        with mock.patch.object(xp, "K_TOL", 1.0e-10):
            at_other, reused = self.cached(store_id=1)
            self.assertFalse(reused)
            self.assertEqual(at_other.settings["k_tol"], 1.0e-10)
        self.assertEqual(xp.exact_phase_cache_size(), 5)
        back, reused = self.cached(store_id=1)
        self.assertTrue(reused)
        self.assertIs(back, base)

    def test_two_models_given_one_store_id_do_not_share_a_solve(self):
        # `[22-the-exact-phase-cache-shares-a-solve-between-models-given-one-store-id]`: a store id
        # is unique only within its store, and prompt 22's record script gave two models id 1
        other = es.ConstWModel("T", 0.2)
        other_kx = es.StandinExit(
            other, k=self.kx.k.k
        )  # one k, so only the model differs

        def cached_other():
            return xp.cached_exact_phase(
                other, other_kx, "Tk", other.z_nodes, store_id=1
            )

        first, _ = self.cached(store_id=1)
        second, reused = cached_other()
        self.assertFalse(reused)
        self.assertIsNot(second, first)
        self.assertIs(second.problem.model, other)
        # and each is still served its own
        self.assertIs(self.cached(store_id=1)[0], first)
        self.assertIs(cached_other()[0], second)
        self.assertEqual(xp.exact_phase_cache_size(), 2)

    def test_the_weakref_guard_refuses_another_object_with_the_same_id(self):
        # Simulate a model inheriting a dead model's id(): the entry under the second model's key
        # was made for the first.
        first, _ = self.cached()
        second_model = es.ConstWModel("T", W)
        key = xp.exact_phase_cache_key(second_model, self.kx.k.k, "Tk")
        xp._EXACT_PHASE_CACHE[key] = xp._ExactPhaseCacheEntry(
            first, self.model, by_identity=True
        )
        got, reused = self.cached(model=second_model)
        self.assertFalse(reused)
        self.assertIsNot(got, first)
        self.assertIs(got.problem.model, second_model)

    def test_the_cap_evicts_the_least_recently_used(self):
        with mock.patch.object(xp, "EXACT_PHASE_CACHE_MAX_ENTRIES", 2):
            one, _ = self.cached(store_id=1)
            self.cached(store_id=2)
            self.assertTrue(self.cached(store_id=1)[1])  # 1 is now the most recent
            self.cached(store_id=3)  # evicts 2
            self.assertEqual(xp.exact_phase_cache_size(), 2)
            again, reused = self.cached(store_id=1)
            self.assertTrue(reused)
            self.assertIs(again, one)
            self.assertFalse(self.cached(store_id=2)[1])

    def test_a_cached_phase_reads_as_a_fresh_build(self):
        cached, _ = self.cached(store_id=7)
        fresh = xp.build_exact_phase(self.model, self.kx, "Tk", self.grid)
        below, above = end_to_end_points(fresh, n_kc=7, n_k=9)
        for t in below + above:
            self.assertEqual(hexes(cached.read_t(t)), hexes(fresh.read_t(t)), t)


class TestRefusals(unittest.TestCase):
    """Q7: each refusal reaches the caller, names k and the sector, and nothing is cached."""

    def setUp(self):
        xp.clear_exact_phase_cache()
        self.model = es.ConstWModel("T", W)
        self.kx = es.StandinExit(self.model)

    def tearDown(self):
        xp.clear_exact_phase_cache()

    def refuses(self, reason):
        before = xp.exact_phase_cache_size()
        with self.assertRaises(KummerSolveError) as cm:
            xp.cached_exact_phase(
                self.model, self.kx, "Tk", self.model.z_nodes, store_id=11
            )
        e = cm.exception
        self.assertEqual(e.reason, reason)
        self.assertIn(reason, str(e))
        notes = " ".join(getattr(e, "__notes__", []))
        self.assertIn(f"k = {self.kx.k.k_inv_Mpc:.8g}/Mpc", notes)
        self.assertIn("sector Tk", notes)
        self.assertIn("store id 11", notes)
        self.assertEqual(xp.exact_phase_cache_size(), before)
        return e

    def test_max_depth(self):
        # a K_c tolerance no interval can meet: every interval is bisected to depth 6
        with mock.patch.object(xp, "KC_TOL", 1.0e-30):
            self.refuses(KummerSolveError.MAX_DEPTH)

    def test_strict_test(self):
        # every accepted condition number exceeds a limit of 1
        with mock.patch.object(kcol, "STRICT_COND", 1.0):
            self.refuses(KummerSolveError.STRICT_TEST)

    def test_step_cap(self):
        with mock.patch.dict(kivp.integrate_kummer.__kwdefaults__, {"step_cap": 3}):
            self.refuses(KummerSolveError.STEP_CAP)

    def test_radau_failed(self):
        # a problem built to fail: above a t in K's band its q_rest is not finite, so Radau's
        # Newton iteration never converges and its step falls below the spacing of the floats
        t_j = log1p(self.kx.z_exit_subh_e5)
        t_bad = t_j + 0.25 * (log1p(self.kx.z_exit_subh_e2) - t_j)
        original = xp.SectorProblem.q_rest

        def q_rest(problem, t):
            return float("nan") if t > t_bad else original(problem, t)

        with mock.patch.object(xp.SectorProblem, "q_rest", q_rest):
            self.refuses(KummerSolveError.RADAU_FAILED)


class TestDomain(unittest.TestCase):
    def test_reads_outside_the_domain_raise(self):
        model, kx, ph = build("G")
        z_lo, z_hi = ph.domain_z
        for z in (kx.z_exit_subh_e2 * (1.0 + 1e-9), z_lo * (1.0 - 1e-9), -0.5):
            with self.assertRaisesRegex(ValueError, "outside the domain"):
                ph.read(z)
        # both ends are inside
        ph.read_t(ph.t_bot)
        ph.read_t(ph.t_top)


if __name__ == "__main__":
    unittest.main()
