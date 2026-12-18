"""
Tests for ``handover`` prompt 25, Part A: the realistic flavour of
``test_quadsource_integral.Case`` gets its Liouville-Green rows from production's producers
(``realistic_producers``' module docstring has the construction and the route).

* ``TestRoute`` -- the route's check (prompt 25 §1.1): the producers run on the fixture's own
  background, ``FakeModel``'s closed forms with production's tables, and each row is what the
  shipped ``store()`` stores.
* ``TestProducerReproducesTheExactSolution`` -- test (a): the stored rows against the exact
  constant-w T (and G, where the producer drives it), as a fraction of the envelope.
* ``TestConsumerIsConsistent`` -- test (b): the consumer's phase rate against the rows' ``omega``,
  and its ``d ln M/dz`` against a finite difference of its ``log M``. Prompt 14's test (a), on
  production's rows.
* ``TestMatchingAtZInit`` -- test (c): piece 0 of each row reproduces the exact T and T' at
  ``z_init``.

The rows are every realistic T of ``TestAnalyticOracle.test_realistic_fixtures`` (both b, the
four wavenumbers of the three shapes: eight rows) and every G of its cells the producer can drive
(fourteen of eighteen). No Ray, no store.
"""

import unittest
from math import cos, exp, fabs, log, log1p, sin, sqrt

import numpy as np

from ComputeTargets import exact_phase as xp
from ComputeTargets.TkWKBIntegration import TkWKBIntegration
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.tests import gk_exact_phase_standin as gs
from ComputeTargets.tests import realistic_producers as rp
from ComputeTargets.tests import tk_exact_phase_standin as ts
import ComputeTargets.tests.test_tk_source_functions as tk_fixtures
from ComputeTargets.tests.test_tk_source_functions import FakeModel
from ComputeTargets.tests.test_quadsource_integral import (
    B_VALUES,
    SHAPES,
    X_RESP_VALUES,
    Case,
    w_of_b,
)

#: (a): the stored T and T' (T per envelope M, T' per M omega), and the stored G per amplitude,
#: against the exact constant-w solution. Prompt 22 put production's stored T rows within 7.6e-13
#: of the envelope of its representation (docs/handover/T-ON-THE-EXACT-PHASE.md Q1, QCD's worst;
#: LambdaCDM's 8.2e-14), and its stand-ins' stored T within 3.7e-13 of the exact constant-w T
#: (test_tk_wkb_phase.CLOSED_FORM_TOL's comment). The bar is ten times prompt 22's worst; it is
#: 87 times compute_analytic_T's own error near x = 20 (8.7e-14, its x^-3 cancellation, the same
#: comment), so the reference does not bind. Measured: T 3.4e-13, T' 3.3e-13, G 2.8e-13.
A_TOL = 7.6e-12

#: (b): the central difference's step in log(1+z) for d ln M/du. Prompt 14's choice from its scan
#: (1e-5 is rounding-dominated, 1e-3 truncation-dominated, at this grid's x).
H_FD = 1.0e-4

#: (b): the cubic through four equispaced samples has derivative error h^3 f''''/4 at its end
#: node, six times a complete cubic spline's h^3 f''''/24 (Hall & Meyer 1976). The consumer's
#: not-a-knot splines meet that end effect at the switch node, where the mismatch peaks. The
#: bound is that estimate, f'''' taken from the rows' own fourth differences: an estimate of the
#: right order for the end effect, not a theorem for the not-a-knot spline (prompt 14's log,
#: deviation 5, measured its end mismatch at 0.70 of the same bound).
END_EFFECT_DIVISOR = 4.0

#: (b): a double's rounding in the central difference, as prompt 14 bounded it: delta / h_fd with
#: delta = 8 eps (1 + max |log M|)
FD_ROUNDING_EPS_MULTIPLE = 8.0

#: (c): T and T' rebuilt from piece 0 at z_init against the values it was matched to, per envelope
#: (B omega^-1/2) and per envelope times omega: the matching formula's few roundings (a square
#: root, atan2, sin, cos), as prompt 22's CONTINUITY_TOL bounds the same arithmetic on the two
#: sides of a re-match (test_tk_wkb_phase).
MATCH_TOL = 1.0e-13

#: the route: the tables against FakeModel's closed forms, relative for cs_tau and tau and
#: absolute for the friction integral, at every sample. Each is a Gauss-4 table on a 100-per-decade
#: grid of a power law, exact to a few ulp; prompt 14 held cs_tau's to the same 1e-13.
TABLE_TOL = 1.0e-13

#: the cells of test_realistic_fixtures where the producer cannot give a WKB G at z_resp
#: (realistic_producers.producer_can_drive_G): T-first at x_resp = 30 and 100, both b
G_NOT_DRIVEN = {("T-first", 30.0), ("T-first", 100.0)}


def realistic_T_rows():
    """[(label, production fixture, stored TkWKBIntegration)] for test_realistic_fixtures' T."""
    rows = []
    for b in B_VALUES:
        w = w_of_b(b)
        for k in sorted({s.q for s in SHAPES} | {s.r for s in SHAPES}):
            P = Case.production_fixture(Case.fixture(w, k))
            rows.append((f"b={b:g} k={k:g}", P, Case.produced_T(P)))
    return rows


def realistic_G_cases():
    """[(label, Case)] for test_realistic_fixtures' cells whose G the producer drives, and the
    (shape, x_resp, b) it does not."""
    driven, not_driven = [], []
    for b in B_VALUES:
        for shape in SHAPES:
            for x_resp in X_RESP_VALUES:
                case = Case(b, shape, x_resp, exact=False)
                if isinstance(case.gk, rp.ProducerGk):
                    driven.append((case.label(), case))
                else:
                    not_driven.append((shape.name, x_resp, b))
    return driven, not_driven


def stored_T_and_Tprime(v):
    """T = M sin Theta and T' = M (d ln M/dz sin Theta + omega cos Theta), from one stored row."""
    th = v.theta_mod_2pi
    return v.T_WKB, v.M * (v.dlnM_dz * sin(th) + v.omega * cos(th))


def consumer(P, obj):
    """TkSourceFunctions on a produced row, read against the background it was produced on."""
    return tk_fixtures.TkSourceFunctions(
        obj.model_proxy.get(), P.k_object, P.Tk_numeric, obj
    )


def exact_phase_of(obj):
    model = obj.model_proxy.get()
    phase, _ = xp.cached_exact_phase(
        model, ts.Exit(model, k=float(obj.k.k)), "Tk", model.z_sample
    )
    return phase


class _Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = realistic_T_rows()


class TestRoute(_Rows):
    """
    Prompt 25 §1.1's first route: FakeModel cannot drive either producer, so each runs on a
    FakeModel of the case's own w and H0 given production's tables. This checks that it is the
    fixture's background and the shipped store()'s row.
    """

    def test_T_runs_on_the_fixtures_background(self):
        lines = []
        for label, P, obj in self.rows:
            with self.subTest(row=label):
                self.assertIsInstance(obj, TkWKBIntegration)
                bg = obj.model_proxy.get()
                self.assertIsInstance(bg, rp.TkProducerBackground)
                ref = FakeModel(P.w, P.model.H0)
                f, g = bg.functions, ref.functions
                z_init = P.crossover_z

                # the fixture's grid, seam and matching values
                self.assertEqual(
                    [v.z.z for v in obj.values], [float(z) for z in P.z_WKB]
                )
                self.assertEqual(obj.z_init, z_init)
                stop = next(v for v in P.Tk_numeric.values if v.z.z == z_init)
                self.assertEqual((obj.T_init, obj.Tprime_init), (stop.T, stop.Tprime))
                self.assertLess(obj.values[0].z.z, z_init)
                self.assertEqual(obj.cos_coeff, 0.0)

                # the closed forms are FakeModel's, bit for bit
                for v in obj.values:
                    z = v.z.z
                    for name in ("Hubble", "epsilon", "wPerturbations"):
                        self.assertEqual(getattr(f, name)(z), getattr(g, name)(z))
                    self.assertEqual(f.tau(z), g.tau(z))

                # cs_tau is the fixture's table: its nodes, z_init off them
                table = f.cs_tau.table
                self.assertIsInstance(table, CumulativeTable)
                self.assertEqual(
                    [float(z) for z in table.z_nodes],
                    [float(z) for z in P.cs_tau_nodes()],
                )
                self.assertIsNone(f.cs_tau.table.node_index(z_init))
                self.assertEqual(list(bg.z_sample), [float(z) for z in table.z_nodes])

                cs = max(
                    fabs(f.cs_tau(z) / g.cs_tau(z) - 1.0)
                    for z in [z_init] + [v.z.z for v in obj.values]
                )
                F = max(
                    fabs(
                        f.friction_F.delta(z_init, v.z.z)
                        - 1.5 * (1.0 + P.w) * log((1.0 + v.z.z) / (1.0 + z_init))
                    )
                    for v in obj.values
                )
                self.assertLess(cs, TABLE_TOL)
                self.assertLess(F, TABLE_TOL)
                # the stored friction is the producer's own read of the table
                for v in obj.values:
                    self.assertEqual(v.friction, f.friction_F.delta(z_init, v.z.z))
                lines.append(
                    f"{label}: {len(obj.values)} samples from z={obj.values[0].z.z:.8g} below "
                    f"z_init={z_init:.8g}; cs_tau table {cs:.1e} rel, friction table "
                    f"{F:.1e} abs; {len(obj.pieces)} piece(s)"
                )
        print("\n[25 route, T] " + "\n  ".join([""] + lines))

    def test_G_runs_on_the_fixtures_background(self):
        driven, not_driven = realistic_G_cases()
        self.assertEqual(
            {(name, x) for name, x, b in not_driven}, G_NOT_DRIVEN, not_driven
        )
        self.assertEqual(len(not_driven), len(G_NOT_DRIVEN) * len(B_VALUES))
        worst = 0.0
        for label, case in driven:
            gk = case.gk
            with self.subTest(case=label):
                ref = case.model
                f = gk.model.functions
                self.assertEqual(gk.model.w, case.w)
                self.assertEqual(gk.z_resp, case.z_resp)
                self.assertIn(case.z_resp, set(float(z) for z in f.tau.table.z_nodes))
                zs = [o.z_source.z for o in gk.objects]
                for z in zs:
                    self.assertEqual(f.Hubble(z), ref.functions.Hubble(z))
                tau = max(fabs(f.tau(z) / ref.tau(z) - 1.0) for z in zs)
                self.assertLess(tau, TABLE_TOL)
                worst = max(worst, tau)
                for o in gk.objects:
                    self.assertEqual([v.z.z for v in o.values], [case.z_resp])
        print(
            f"\n[25 route, G] driven in {len(driven)} of {len(driven) + len(not_driven)} "
            f"cells; not driven: {sorted(not_driven)}; tau table against the closed form "
            f"{worst:.1e} rel"
        )


class TestProducerReproducesTheExactSolution(_Rows):
    """Prompt 25 §1.2 test (a)."""

    def test_a_T(self):
        lines = []
        overall = 0.0
        for label, P, obj in self.rows:
            wT = wTp = 0.0
            at = None
            for v in obj.values:
                z = v.z.z
                T, Tp = stored_T_and_Tprime(v)
                eT = fabs(T - P.T_exact(z)) / fabs(v.M)
                eTp = fabs(Tp - P.Tprime_exact(z)) / fabs(v.M * v.omega)
                if max(eT, eTp) > max(wT, wTp):
                    at = P.x(z)
                wT, wTp = max(wT, eT), max(wTp, eTp)
            overall = max(overall, wT, wTp)
            lines.append(
                f"{label}: |dT|/M {wT:.3e}, |dT'|/(M omega) {wTp:.3e} (worst at x={at:.1f}), "
                f"over x in [{P.x(obj.values[0].z.z):.2f}, {P.x(obj.values[-1].z.z):.0f}]"
            )
            with self.subTest(row=label):
                self.assertGreater(wT, 0.0)
                self.assertLess(wT, A_TOL)
                self.assertLess(wTp, A_TOL)
        print(
            f"\n[25 test (a), T] stored rows against the exact T, worst {overall:.3e} "
            f"(bar {A_TOL:g}):" + "\n  ".join([""] + lines)
        )

    def test_a_G(self):
        driven, _ = realistic_G_cases()
        lines = []
        overall = 0.0
        for label, case in driven:
            gk = case.gk
            worst, at = 0.0, None
            for o in gk.objects:
                v = o.values[0]
                G, _ = gs.exact_G(gk.model, case.z_resp, o.z_source.z)
                e = fabs(v.G_WKB - G) / fabs(v.amplitude)
                if e > worst:
                    worst, at = e, gk.k * gk.model.tau_exact(o.z_source.z)
            overall = max(overall, worst)
            # the consumer, between sources (printed, not asserted: (a) is the rows)
            srt = sorted(o.z_source.z for o in gk.objects)
            mids = [
                exp(0.5 * (log1p(a) + log1p(c))) - 1.0
                for a, c in zip(srt[:-1], srt[1:])
            ]
            cw = 0.0
            for z in mids:
                G, _ = gs.exact_G(gk.model, case.z_resp, z)
                A = gk.sin_amplitude(z)
                cw = max(cw, fabs(A * sin(gk.phase.raw_theta(z)) - G) / A)
            lines.append(
                f"{label}: {len(gk.objects)} sources "
                f"({sum(o.z_source.z > gk.z_seed for o in gk.objects)} seeded at "
                f"x_G={gk.k * gk.model.tau_exact(gk.z_seed):.1f}), stored |dG|/amplitude "
                f"{worst:.3e} (x_source={at:.1f}); consumer between sources {cw:.3e}"
            )
            with self.subTest(case=label):
                self.assertLess(worst, A_TOL)
        print(
            f"\n[25 test (a), G] stored rows against exact_G at z_resp, worst {overall:.3e} "
            f"(bar {A_TOL:g}):" + "\n  ".join([""] + lines)
        )


class TestConsumerIsConsistent(_Rows):
    """
    Prompt 25 §1.2 test (b), prompt 14's test (a) on production's rows. Over each realistic T's
    WKB region:

    * phase: the consumer's d theta/d log(1+z), from the leading term and its spline of the rows'
      phi, against omega (1+z) -- the rows' own omega at the samples, and the exact phase's reading
      (what the producer stores) at the log-midpoints between them;
    * amplitude: the consumer's d ln M/dz, a spline of the rows' (1+z) d ln M/dz, against a central
      difference of the log of its M, a spline of the rows' log M, at the samples and midpoints at
      least H_FD inside the region.

    Each is bounded from the consumer's splines on this grid (END_EFFECT_DIVISOR's comment), with
    the derivatives taken from the rows' own differences.
    """

    def test_b(self):
        lines = []
        eps = np.finfo(float).eps
        for label, P, obj in self.rows:
            f = consumer(P, obj)
            phase = exact_phase_of(obj)
            vals = sorted(obj.values, key=lambda v: v.z.z)
            us = np.array([log1p(v.z.z) for v in vals])
            h = float(np.max(np.diff(us)))
            alpha = np.array([v.omega * (1.0 + v.z.z) for v in vals])
            phi = np.array([v.theta_residual for v in vals])
            lnM = np.array([log(v.M) for v in vals])
            g = np.array([(1.0 + v.z.z) * v.dlnM_dz for v in vals])
            d4 = lambda y: float(np.max(np.abs(np.diff(y, 4)))) / h**4
            d3 = lambda y: float(np.max(np.abs(np.diff(y, 3)))) / h**3

            bound_phase = (
                h**3 * d4(phi) / END_EFFECT_DIVISOR / float(np.min(np.abs(alpha)))
            )
            delta = FD_ROUNDING_EPS_MULTIPLE * eps * (1.0 + float(np.max(np.abs(lnM))))
            bound_amp = (
                h**3 * d4(lnM) / END_EFFECT_DIVISOR
                + h**4 * d4(g) / 384.0
                + H_FD**2 * d3(lnM) / 6.0
                + delta / H_FD
            ) / float(np.min(np.abs(g)))

            rate = lambda u: f.phase.theta_deriv(u, x_is_log=True, log_derivative=True)
            mids = 0.5 * (us[1:] + us[:-1])
            phase_err, phase_at = 0.0, None
            for u, a in zip(us, alpha):
                e = fabs(rate(u) - a) / fabs(a)
                if e > phase_err:
                    phase_err, phase_at = e, u
            for u in mids:
                a = phase.read_t(float(u)).omega * exp(u)
                e = fabs(rate(u) - a) / fabs(a)
                if e > phase_err:
                    phase_err, phase_at = e, u

            amp_err, amp_at = 0.0, None
            for u in sorted(list(us) + list(mids)):
                if not us[0] + H_FD <= u <= us[-1] - H_FD:
                    continue
                fd = (
                    log(f.M(u + H_FD, z_is_log=True))
                    - log(f.M(u - H_FD, z_is_log=True))
                ) / (2.0 * H_FD)
                d = f.dlnM_dz(u, z_is_log=True) * exp(u)
                e = fabs(fd - d) / fabs(d)
                if e > amp_err:
                    amp_err, amp_at = e, u

            x = lambda u: P.x(exp(u) - 1.0)
            lines.append(
                f"{label}: phase {phase_err:.3e} at x={x(phase_at):.2f}, bound "
                f"{bound_phase:.3e} ({phase_err / bound_phase:.2f} of it; h={h:.5f}); "
                f"d ln M/dz {amp_err:.3e} at x={x(amp_at):.2f}, bound {bound_amp:.3e} "
                f"({amp_err / bound_amp:.2f})"
            )
            with self.subTest(row=label):
                self.assertLess(phase_err, bound_phase)
                self.assertLess(amp_err, bound_amp)
        print(
            "\n[25 test (b)] the consumer against the rows:" + "\n  ".join([""] + lines)
        )


class TestMatchingAtZInit(_Rows):
    """
    Prompt 25 §1.2 test (c). The realistic row starts one grid step below z_init (production's
    seam), where the consumer is not defined; the representation at z_init is piece 0's,
    T = B omega^-1/2 sin(delta) and T' = T d ln M/dz + B omega^1/2 cos(delta), with omega and
    d ln M/dz the exact phase's reading there (Theta = 0, F = 0 and H_a/H = 1 at the anchor). It
    must give back the exact T and T' it was matched to.
    """

    def test_c(self):
        lines = []
        for label, P, obj in self.rows:
            z_init = P.crossover_z
            piece = obj.pieces[0]
            r = exact_phase_of(obj).read(z_init)
            env = piece.B / sqrt(r.omega)
            T = env * sin(piece.delta)
            Tp = T * r.dlnM_dz + piece.B * sqrt(r.omega) * cos(piece.delta)
            eT = fabs(T - P.T_exact(z_init)) / env
            eTp = fabs(Tp - P.Tprime_exact(z_init)) / (env * r.omega)
            lines.append(
                f"{label}: T {T:+.16e} against {P.T_exact(z_init):+.16e} ({eT:.1e} of the "
                f"envelope); T' {Tp:+.16e} against {P.Tprime_exact(z_init):+.16e} ({eTp:.1e} of "
                f"envelope x omega)"
            )
            with self.subTest(row=label):
                self.assertEqual(piece.index, 0)
                self.assertEqual(piece.z_anchor, z_init)
                self.assertEqual(obj.sin_coeff, piece.B)
                self.assertLess(eT, MATCH_TOL)
                self.assertLess(eTp, MATCH_TOL)
        print("\n[25 test (c)] piece 0 at z_init:" + "\n  ".join([""] + lines))


if __name__ == "__main__":
    unittest.main()
