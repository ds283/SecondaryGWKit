"""
The repair of the stored phase's 2pi wraps and `PrimitivePhase` together (GkTk-remedial prompt 09,
Sec 4).

`GkSourcePolicyData` builds one phase object from the stored samples of ~1300 *independent*
`GkWKBIntegration` objects, one per source redshift. Prompt 06 removed the cross-sample rebase that
used to make neighbouring objects disagree by a whole cycle, but it did not remove -- and campaign
decision D5 says it must not -- the *second* mechanism review Sec 8.3 measured: in the
numeric-initialised band the initial-data offset `delta = atan2(raw_cos, raw_sin)` is computed per
object, and where the numeric stop point `z_init(z_s)` moves to the next extremum between
neighbouring source redshifts the stored cycle count steps by one while the physical phase stays
smooth (`RECONCILIATION.md` Sec 2 item 6). Prompt 06's log measures 90 such steps in 990 objects
and names the concrete case reproduced below: `k = 1e7`, `x_r = 1e3`, 22 objects, 2 steps, between
`z_s = 316700 -> 324331` and `401839 -> 411522`.

The repair of those steps is the consumer's unwrap, `GkSourcePolicyData._phi_samples`: each `phi`
sample is moved by the whole number of 2pi that brings it nearest its predecessor. This module
checks that the repair is what `phi` needs:

1. `phi` built from the producer's cycle counts has a jump of exactly one cycle at every stop-point
   transition and nowhere else; after the unwrap it has none.
2. The resulting `PrimitivePhase` reproduces the exact radiation phase between the samples.
3. On pure-WKB objects -- source redshifts below `sqrt(z_e3 z_e4)`, which carry their own analytic
   initial data rather than a numeric hand-over -- there is nothing to repair, and the unwrap
   moves no sample.

Until handover prompt 23 the repair was also made on the stored cycle counts, by
`GkSource.assemble_GkSource_values`' "rectifier", and this module tested a transcribed copy of it.
The rectifier was removed after that prompt
(`[23-gksources-rectifier-rewrites-the-cycle-count-of-re-matched-values]`), with the copy; the
unwrap is called here as production calls it, on stand-in values whose stored residual is the
`phi` sample (`z_init` null, so `_phi_samples` adds no span term).

Offline: exact radiation, prompt 06's sweep geometry, production's matching formula
(`GkWKBIntegration._match`, called through `store_algebra` below) and a real `CumulativeTable`. No
Ray, no datastore.
"""

import importlib
import unittest
from math import ceil, cos, exp, fabs, sin, sqrt, pi

import numpy as np

from types import SimpleNamespace

from ComputeTargets.BackgroundModel import TablePrimitive
from ComputeTargets.GkSourcePolicyData import _phi_samples
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.primitive_phase import PrimitivePhase, build_phi_samples
from LiouvilleGreen.WKBtools import WKB_mod_2pi, apply_phase_offset
from LiouvilleGreen.constants import TWO_PI

# prompt 06's sweep geometry (its `test_gk_wkb_phase._sweep`), reproduced with the response point
# and the source samples taken from the background grid, as production does (main.py:476)
RADIATION_H0 = 1.0
SAMPLES_PER_DECADE = 100
RESPONSE_SPARSENESS = 12

# the concrete case prompt 06's log names
CASE_K = 1.0e7
CASE_X_R = 1.0e3

# prompt 09 Sec 4 test 1: after the unwrap, neighbouring phi differ by less than this
PHI_JUMP_TOL = 0.1
# prompt 09 Sec 4 test 2: raw_theta against the exact radiation phase
RAW_THETA_TOL = 1.0e-8

TAU_GAUSS_ORDER = 4


# ------------------------------------------------------------------------------------------------
# exact radiation background
# ------------------------------------------------------------------------------------------------


def _Hubble(z: float) -> float:
    return RADIATION_H0 * (1.0 + z) * (1.0 + z)


class _Functions:
    Hubble = staticmethod(_Hubble)


def _theta(s_a: float, s_b: float) -> float:
    """`theta(z_b; z_a) = -k (1/s_b - 1/s_a)` without the `k`, factored so that a short baseline
    keeps its digits: returns `-(s_a - s_b)/(s_a s_b)`, negative for `s_b < s_a`."""
    return -(s_a - s_b) / (s_a * s_b)


# ------------------------------------------------------------------------------------------------
# production's matching formula
# ------------------------------------------------------------------------------------------------

# the package re-exports the class under the module's name, so the module is reached by importlib
_GK_WKB_MODULE = importlib.import_module("ComputeTargets.GkWKBIntegration")


class _EpsilonFunctions:
    def __init__(self, eps: float):
        self._eps = float(eps)

    def epsilon(self, z: float) -> float:
        return self._eps


class _EpsilonModel:
    """The one attribute `_match` reads from its model: `functions.epsilon(z)`."""

    def __init__(self, eps: float):
        self.functions = _EpsilonFunctions(eps)


def store_algebra(omega_sq, d_ln_omega, eps, z, G, Gprime):
    """
    `(B, delta)` from production's `GkWKBIntegration._match` -- the matching formula of the
    `store()` it replaced, unchanged -- at redshift `z`, with `omega = sqrt(omega_sq)` and a model
    whose `epsilon` is `eps`.
    """
    return _GK_WKB_MODULE._match(
        _EpsilonModel(eps), z, sqrt(omega_sq), d_ln_omega, G, Gprime
    )


# ------------------------------------------------------------------------------------------------
# the sweep: one GkSource's worth of stand-in GkSourceValues
# ------------------------------------------------------------------------------------------------


class Sweep:
    """
    One `GkSource` at fixed response redshift, in exact radiation, built from independent
    `GkWKBIntegration` stand-ins exactly as prompt 06's `test_gk_wkb_phase._sweep` built them:
    the numeric stop point is the first **maximum** of `G` past the 4-e-fold point (the production
    geometry, README Sec 2 (h)), the exact initial data there go through production's matching
    formula `_match`, and `apply_phase_offset` attaches `delta` per sample with no rebase.

    The source samples and the response point are taken from the background grid, so every
    `tau.delta` call has both endpoints on a node -- as in production, where the background model
    is built on the source grid.
    """

    def __init__(self, k: float, x_r: float):
        self.k = float(k)
        e3, e4 = exp(3.0), exp(4.0)
        self.s_e3 = k / e3
        self.s_e4 = k / e4
        self.s_lim = sqrt(self.s_e3 * self.s_e4)

        # the background/source grid, 100 per decade of s = 1+z
        n = int(np.log10(self.s_e3) * SAMPLES_PER_DECADE) + 1
        self.full = np.geomspace(1.0, self.s_e3, n)
        response = self.full[::-1][::RESPONSE_SPARSENESS][::-1]
        self.s_r = float(response[np.argmin(np.abs(response - k / x_r))])

        z_nodes = (self.full - 1.0)[::-1]  # descending
        table = CumulativeTable(
            z_nodes, lambda z: 1.0 / _Hubble(z), TAU_GAUSS_ORDER, label="tau"
        )
        self.leading = TablePrimitive(table, "tau")
        self.z_response = self.s_r - 1.0

        # the numeric-initialised band, ascending in z
        band = self.full[(self.full >= self.s_lim) & (self.full <= self.s_e3)]
        self.numeric_sources = band

        # the pure-WKB band: source redshifts at or below sqrt(z_e3 z_e4), from the response
        # point (where theta vanishes) upwards
        self.wkb_sources = self.full[
            (self.full >= self.s_r) & (self.full <= self.s_lim)
        ]

    # -- the two producers -------------------------------------------------------------------

    def numeric_initialised(self):
        """
        One record per source in the numeric-initialised band: the stop index `n`, the offset
        `delta` from the matching formula, the stored `(div, mod)` at the response point, and the
        exact phase there.
        """
        k = self.k
        e4 = exp(4.0)
        out = []
        for s_s in self.numeric_sources:
            x_s = k / s_s
            p4 = x_s - e4
            # theta_i = -(3pi/2 + 2 pi n): the maxima of sin(theta) on the negative axis
            n = max(0, ceil((-p4 - 1.5 * pi) / TWO_PI))
            theta_i = -(1.5 * pi + TWO_PI * n)
            s_i = 1.0 / (1.0 / s_s - theta_i / k)

            G_i = (s_s * s_s / k) * sin(theta_i)
            Gprime_i = cos(theta_i) * s_s * s_s / (s_i * s_i)
            omega_sq_i = (k / (s_i * s_i)) ** 2
            B, delta = store_algebra(
                omega_sq_i, -2.0 / s_i, 2.0, s_i - 1.0, G_i, Gprime_i
            )
            assert B > 0.0

            div, mod = WKB_mod_2pi(k * _theta(s_i, self.s_r))
            div2, mod2 = apply_phase_offset([div], [mod], delta)

            out.append(
                {
                    "s_s": float(s_s),
                    "z_s": float(s_s - 1.0),
                    "n": int(n),
                    "delta": float(delta),
                    "div": int(div2[0]),
                    "mod": float(mod2[0]),
                    "exact": k * _theta(s_s, self.s_r),
                }
            )
        return out

    def pure_WKB(self):
        """
        One record per source below `sqrt(z_e3 z_e4)`. These objects take their initial data from
        the analytic Green's function at `z_init = z_source` itself, where the unit-jump condition
        gives `G = 0` and `G' > 0`; the matching formula then returns `delta = atan2(0, positive) = 0`
        exactly, the same for every object, so the stored phase is the physical one and there is
        nothing to repair.
        """
        k = self.k
        out = []
        for s_s in self.wkb_sources:
            s_i = float(s_s)
            omega_sq_i = (k / (s_i * s_i)) ** 2
            B, delta = store_algebra(
                omega_sq_i, -2.0 / s_i, 2.0, s_i - 1.0, 0.0, s_s * s_s / (s_i * s_i)
            )
            assert B > 0.0
            assert delta == 0.0

            div, mod = WKB_mod_2pi(k * _theta(s_i, self.s_r))
            div2, mod2 = apply_phase_offset([div], [mod], delta)
            out.append(
                {
                    "s_s": float(s_s),
                    "z_s": float(s_s - 1.0),
                    "delta": float(delta),
                    "div": int(div2[0]),
                    "mod": float(mod2[0]),
                    "exact": k * _theta(s_s, self.s_r),
                }
            )
        return out

    # -- the consumer ------------------------------------------------------------------------

    def phi(self, records):
        """`phi` at the source samples, from the producer's cycle counts."""
        z = [r["z_s"] for r in records]
        theta = [r["div"] * TWO_PI + r["mod"] for r in records]
        return build_phi_samples(
            self.k, self.leading, self.z_response, z, theta, sign=-1
        )

    def unwrapped(self, records):
        """`phi` from the producer's counts, unwrapped by the consumer's own
        `GkSourcePolicyData._phi_samples`: each sample a stand-in value whose stored residual is
        that `phi` and whose `z_init` is null, so that the residual is the sample unchanged.
        """
        values = [
            SimpleNamespace(
                z_source=SimpleNamespace(z=r["z_s"], store_id=i),
                WKB=SimpleNamespace(theta_residual=float(p), z_init=None),
            )
            for i, (r, p) in enumerate(zip(records, self.phi(records)))
        ]
        source = SimpleNamespace(z_response=SimpleNamespace(z=self.z_response))
        return np.array(
            _phi_samples(source, values, self.k, self.leading, "sweep"), dtype=float
        )

    def phase(self, records) -> PrimitivePhase:
        """The consumer's phase over the samples: from the unwrapped `phi`."""
        return PrimitivePhase(
            self.k,
            self.leading,
            self.z_response,
            [r["z_s"] for r in records],
            self.unwrapped(records),
            sign=-1,
            model_functions=_Functions,
            label="sweep",
        )


# ------------------------------------------------------------------------------------------------
# 1. phi has no 2pi jumps after the unwrap, and has them before it
# ------------------------------------------------------------------------------------------------


def _unwrap_steps(phi_raw, phi_unwrapped):
    """The neighbouring pairs between which the unwrap's whole-cycle shift changes."""
    shifts = np.rint((phi_raw - phi_unwrapped) / TWO_PI).astype(int)
    return [i for i in range(len(shifts) - 1) if shifts[i + 1] != shifts[i]]


class TestTheUnwrapMakesPhiSmooth(unittest.TestCase):
    """Prompt 09 Sec 4 (`test_gk_source_primitive_phase`) test 1. This documents D5."""

    def test_the_named_case_from_prompt_06(self):
        sweep = Sweep(CASE_K, CASE_X_R)
        recs = sweep.numeric_initialised()

        phi_raw = sweep.phi(recs)
        phi_unwrapped = sweep.unwrapped(recs)
        steps = _unwrap_steps(phi_raw, phi_unwrapped)

        d_raw = np.diff(phi_raw)
        d_rect = np.diff(phi_unwrapped)

        transitions = [
            i for i in range(len(recs) - 1) if recs[i + 1]["n"] != recs[i]["n"]
        ]
        jumps = [i for i in range(len(d_raw)) if fabs(d_raw[i]) > PHI_JUMP_TOL]

        print(
            f"\n[prompt 09 test 1] k = {CASE_K:.3g}/Mpc, x_r = {CASE_X_R:.0e} "
            f"(z_response = {sweep.z_response:.6g}): {len(recs)} objects in the "
            f"numeric-initialised band z_s in "
            f"[{sweep.s_lim - 1.0:.6g}, {sweep.s_e3 - 1.0:.6g}]"
        )
        print(
            f"  before the unwrap: {len(jumps)} jumps in phi, at z_s "
            + ", ".join(
                f"({recs[i]['z_s']:.6g} -> {recs[i + 1]['z_s']:.6g}: "
                f"{d_raw[i] / TWO_PI:+.4f} cycles)"
                for i in jumps
            )
        )
        print(
            f"  stop-point transitions at z_s "
            + ", ".join(
                f"({recs[i]['z_s']:.6g} -> {recs[i + 1]['z_s']:.6g})"
                for i in transitions
            )
        )
        print(
            f"  after the unwrap ({len(steps)} whole-cycle steps removed): "
            f"max |d phi| = {np.max(np.abs(d_rect)) if len(d_rect) else 0.0:.3g} rad, "
            f"phi = {phi_unwrapped[0]:.6g} rad = {phi_unwrapped[0] / TWO_PI:.6g} cycles"
        )

        # the jumps before the unwrap are exactly the stop-point transitions ...
        self.assertEqual(jumps, transitions)
        self.assertGreater(len(jumps), 0)
        # ... each of exactly one cycle, upwards
        for i in jumps:
            self.assertAlmostEqual(d_raw[i] / TWO_PI, 1.0, places=9)
        # ... and the unwrap removes every one of them, and moves nothing else
        self.assertEqual(steps, transitions)
        self.assertLessEqual(float(np.max(np.abs(d_rect))), PHI_JUMP_TOL)

        # Prompt 06's log for this case: 22 objects, 2 steps, between z_s = 316700 -> 324331 and
        # 401839 -> 411522. The source samples here are taken from the background grid rather
        # than from an independent geomspace over the band (production builds the background
        # model on the source grid, main.py:476), so the sample redshifts differ from prompt 06's
        # by up to one grid spacing; the transitions are required to land in the same place to
        # that accuracy.
        spacing = 10.0 ** (1.0 / SAMPLES_PER_DECADE)
        self.assertEqual(len(recs), 22)
        self.assertEqual(len(jumps), 2)
        for i, (lo, hi) in zip(jumps, ((316700.0, 324331.0), (401839.0, 411522.0))):
            self.assertLessEqual(fabs(np.log(recs[i]["z_s"] / lo)), np.log(spacing))
            self.assertLessEqual(fabs(np.log(recs[i + 1]["z_s"] / hi)), np.log(spacing))

    def test_across_the_sweep(self):
        """The same statement over prompt 06's 15 x 3 grid of wavenumbers and response points."""
        totals = {"objects": 0, "jumps": 0, "transitions": 0, "steps": 0}
        worst_rect = 0.0
        for k in np.geomspace(1.0e6, 1.0e8, 15):
            for x_r in (1.0e2, 1.0e3, 1.0e4):
                sweep = Sweep(float(k), x_r)
                recs = sweep.numeric_initialised()

                phi_raw = sweep.phi(recs)
                phi_unwrapped = sweep.unwrapped(recs)
                steps = _unwrap_steps(phi_raw, phi_unwrapped)
                d_raw = np.diff(phi_raw)
                d_rect = np.diff(phi_unwrapped)

                transitions = [
                    i for i in range(len(recs) - 1) if recs[i + 1]["n"] != recs[i]["n"]
                ]
                jumps = [i for i in range(len(d_raw)) if fabs(d_raw[i]) > PHI_JUMP_TOL]

                self.assertEqual(jumps, transitions, msg=f"k={k:.4g}, x_r={x_r:g}")
                self.assertEqual(steps, transitions, msg=f"k={k:.4g}, x_r={x_r:g}")
                totals["objects"] += len(recs)
                totals["jumps"] += len(jumps)
                totals["transitions"] += len(transitions)
                totals["steps"] += len(steps)
                if len(d_rect):
                    worst_rect = max(worst_rect, float(np.max(np.abs(d_rect))))

        print(
            f"[prompt 09 test 1] sweep: {totals['objects']} objects, {totals['jumps']} phi "
            f"jumps before the unwrap = {totals['transitions']} stop-point transitions, "
            f"{totals['steps']} whole-cycle steps removed by it; after the unwrap "
            f"max |d phi| = {worst_rect:.3g} rad"
        )
        self.assertGreater(totals["jumps"], 0)
        self.assertEqual(totals["jumps"], totals["transitions"])
        self.assertEqual(totals["steps"], totals["transitions"])
        self.assertLessEqual(worst_rect, PHI_JUMP_TOL)


# ------------------------------------------------------------------------------------------------
# 2. the resulting PrimitivePhase reproduces the exact phase
# ------------------------------------------------------------------------------------------------


class TestPhaseFromUnwrappedSamples(unittest.TestCase):
    """Prompt 09 Sec 4 (`test_gk_source_primitive_phase`) test 2."""

    def test_raw_theta_against_the_exact_radiation_phase(self):
        sweep = Sweep(CASE_K, CASE_X_R)
        recs = sweep.numeric_initialised()
        phase = sweep.phase(recs)

        # 10 points per interval over the band
        u = np.log1p(np.array([r["z_s"] for r in recs]))
        fine = np.concatenate(
            [np.linspace(u[i], u[i + 1], 12)[1:-1] for i in range(len(u) - 1)]
        )

        # the phase differs from the exact one by a whole number of cycles, fixed by the first
        # sample's offset delta; sin(theta) is unchanged by it, and so is every consumer
        offsets = []
        for uu in fine:
            z = float(np.expm1(uu))
            s = 1.0 + z
            exact = sweep.k * _theta(s, sweep.s_r)
            offsets.append(phase.raw_theta(float(uu), x_is_log=True) - exact)
        offsets = np.array(offsets)
        cycles = offsets / TWO_PI
        N = int(round(float(np.mean(cycles))))
        residual = np.max(np.abs(offsets - N * TWO_PI))

        print(
            f"\n[prompt 09 test 2] k = {CASE_K:.3g}/Mpc, {len(fine)} interior points: "
            f"raw_theta - exact = {N} cycles + {residual:.3g} rad "
            f"(|theta| up to {max(abs(r['exact']) for r in recs):.6g} rad)"
        )
        self.assertLessEqual(residual, RAW_THETA_TOL)
        # the offset really is whole cycles, not a fitted constant
        self.assertLessEqual(float(np.max(np.abs(cycles - N))), 1.0e-9)

    def test_theta_mod_2pi_reproduces_the_stored_remainder(self):
        """At a sample, the reduced phase is the stored `theta_mod_2pi` -- this is what
        `GkWKBSplineWrapper` feeds to `sin()`."""
        sweep = Sweep(CASE_K, CASE_X_R)
        recs = sweep.numeric_initialised()
        phase = sweep.phase(recs)

        worst = max(
            fabs(phase.theta_mod_2pi(r["z_s"]) - r["mod"])
            for r in recs
            # the remainder wraps discontinuously; compare only where it is not within a
            # rounding of the (-2pi, 0] boundary
            if -TWO_PI + 1.0e-6 < r["mod"] < -1.0e-6
        )
        print(
            f"[prompt 09 test 2] theta_mod_2pi at the samples reproduces the stored "
            f"remainder to {worst:.3g} rad"
        )
        self.assertLessEqual(worst, 1.0e-8)


# ------------------------------------------------------------------------------------------------
# 3. there is nothing to repair on pure-WKB objects
# ------------------------------------------------------------------------------------------------


class TestNothingToRepairOnPureWKB(unittest.TestCase):
    """Prompt 09 Sec 4 (`test_gk_source_primitive_phase`) test 3."""

    def test_the_unwrap_moves_no_sample(self):
        for k, x_r in ((CASE_K, CASE_X_R), (1.0e6, 1.0e2), (1.0e8, 1.0e4)):
            with self.subTest(k=k, x_r=x_r):
                sweep = Sweep(k, x_r)
                recs = sweep.pure_WKB()

                phi = sweep.phi(recs)
                phi_unwrapped = sweep.unwrapped(recs)
                print(
                    f"\n[prompt 09 test 3] k = {k:.3g}/Mpc, x_r = {x_r:.0e}: "
                    f"{len(recs)} pure-WKB objects (z_s from {recs[0]['z_s']:.6g} to "
                    f"{recs[-1]['z_s']:.6g}, all delta = 0), max |phi| = "
                    f"{np.max(np.abs(phi)):.3g} rad"
                )
                # theta vanishes at the response point
                self.assertEqual(recs[0]["div"], 0)
                # the unwrap moves no sample
                self.assertEqual(
                    [float.hex(float(x)) for x in phi_unwrapped],
                    [float.hex(float(x)) for x in phi],
                )
                # and phi is the residual, which is identically zero in radiation
                self.assertLessEqual(float(np.max(np.abs(phi))), 1.0e-6)

    def test_the_phase_is_the_exact_one(self):
        sweep = Sweep(CASE_K, CASE_X_R)
        recs = sweep.pure_WKB()
        phase = sweep.phase(recs)

        u = np.log1p(np.array([r["z_s"] for r in recs]))
        fine = np.concatenate(
            [np.linspace(u[i], u[i + 1], 12)[1:-1] for i in range(len(u) - 1)]
        )
        worst = 0.0
        for uu in fine:
            z = float(np.expm1(uu))
            exact = sweep.k * _theta(1.0 + z, sweep.s_r)
            worst = max(worst, fabs(phase.raw_theta(float(uu), x_is_log=True) - exact))
        print(
            f"[prompt 09 test 3] pure-WKB band, {len(fine)} interior points: "
            f"max |raw_theta - exact| = {worst:.3g} rad "
            f"(|theta| up to {max(abs(r['exact']) for r in recs):.6g} rad)"
        )
        self.assertLessEqual(worst, RAW_THETA_TOL)


if __name__ == "__main__":
    unittest.main()
