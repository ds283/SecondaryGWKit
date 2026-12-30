"""
A two-region representation of the transfer function T_k(z) for downstream consumers.

This is the transfer-function analogue of `GkSourceFunctions`
(`ComputeTargets/GkSourcePolicyData.py:19-32`, built in `_create_functions()` at
`GkSourcePolicyData.py:573-702`), with one simplification: the numeric -> WKB hand-over for
the transfer function is fixed by the stored rows themselves -- the switch node is the
Liouville-Green row's first sample, and the overlap below it is a fixed number of nodes
(`ComputeTargets.handover`) -- so there is no policy object to choose a crossover.

`main.py` integrates `TkNumericIntegration` in `mode="stop"` from `z_exit_suph_e5` to the end of
its search window `[z_exit_subh_e3, z_exit_subh_e6]`, storing every grid node on the way, and
locates a phase extremum inside the window afterwards; it then starts `TkWKBIntegration` at
exactly that extremum, `z_init = k_exit.z_exit - Tk.stop_deltaz_subh`, with `T_init = Tk.stop_T`,
`Tprime_init = Tk.stop_Tprime`. The initialisation redshift is therefore recoverable from either
object, and this class cross-checks the two readings against each other.

Nothing here is a new computed result: every number is a re-reading of stored
`TkNumericIntegration`/`TkWKBIntegration` values, plus closed-form model functions. The object
is deliberately **not** a compute target and is not persisted; persisting it would only
duplicate rows.

Three regions, as z descends:

  * above the numeric region, T = 1 and dT/dz = 0 exactly (spec 01 section 2.8; this is the
    default `compute_quad_source` already substitutes at `QuadSource.py:116-121`);
  * the *numeric* region, where T and dT/dz are smooth and are supplied as splines in
    log(1+z) through the stored `TkNumericValue.T`, `.Tprime` samples;
  * the *WKB* region, where T = M(z) sin(theta(z)) and the consumer is given the amplitude M,
    its logarithmic derivative d ln M/dz, the phase theta and d(theta)/dz = omega, all from the
    exact phase (below).

The exact phase (handover prompt 22)
------------------------------------

Since handover prompt 22 `TkWKBIntegration` builds T on the exact non-oscillatory phase
(`ComputeTargets/exact_phase.py`; docs/handover/PHASE-REPAIR-DESIGN.md §1.2), not on the
Liouville-Green closed forms this class used to supply. Each stored value carries, besides the
reduced phase:

  * `M` -- the amplitude B_j sqrt(H_a/H) omega^(-1/2) e^F(z_a, z) of its piece, with omega the
    exact frequency;
  * `dlnM_dz` -- d ln M/dz of the exact phase;
  * `omega` -- the exact d(theta)/dz, sqrt(A) + phi'/(1+z) in the adapter's terms;
  * `theta_residual` -- phi_j = c_j + delta_j - R_a + R, formed from small terms;
  * `piece_index` -- the piece it belongs to.

**Pieces.** Piece 0 is matched to (T_init, T'_init) at z_init; the representation is re-matched
at every point the cosmology declares below z_init, so (B_j, delta_j), and with them M and phi,
jump there while T and T' are continuous. The row's `pieces` (`TkWKBPiece`) hold each piece's
span and its end samples at u -+ 2 sigma of the point. This class splines phi, M and d ln M/dz in
log(1+z) **once per piece**, each run to its points through its end samples, and holds the phase
as a `PrimitivePhase` per piece: a `SegmentedPrimitivePhase` when the WKB region holds a declared
point, the `PrimitivePhase` itself when it holds none. A read exactly at a declared point must say
which side it wants (`side="hi"` or `"lo"`); `break_points` lists the points and `segment_for`
hands a sub-interval that lies inside one piece that piece's representation, which is what
`QuadSourceIntegral` integrates (each point is a partition edge).

**Amplitude.** M and d ln M/dz are the per-piece splines of the stored samples: no closed form is
evaluated. M is splined as ln M and read back exponentiated (handover prompt 23): M is near
e^{pu}, so its own cubic spline carries h^4 p^4/384 relative at mid-interval
([22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]). d ln M/dz is splined as
(1+z) d ln M/dz, which is nearly constant in log(1+z), and read back divided by 1+z: d ln M/dz
itself goes like e^-u, and a cubic spline of e^-u in u carries a relative error of h^4/384 at
mid-interval (7.32e-10 on the constant-w stand-ins' h = ln10/100, zero at a node), which a c_2/x^2 fit read as c_2 ~ -6e-5 at w = 1/5 and 1/9 (handover prompt 22's Q5
stop; the user's decision of 2026-12-15). omega is sqrt(A) + phi'(u)/(1+z): the leading frequency k c_s/H in closed form plus
the derivative of the piece's phi spline (prompt 19's consumer_d), which equals the stored exact
omega to phi's spline accuracy and has no x^-2 error
([14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]). The stored `friction` F(z_init, z) is still read, only to cross-check
`model.functions.friction_F` at construction (`FRICTION_CROSS_CHECK_RTOL`; a store written by the
retired friction ODE disagrees by 2.261e-07 absolute in F and is refused). A value without the
exact phase's columns, from a store written before prompt 22, is refused by name: there is no
fallback.

Phase
-----

The phase convention is the code's: d(theta)/dz = +omega integrated towards *smaller* z from
theta(z_init) = delta_0, so theta is an increasing function of z (audit `TK-report.md` TK-8(a)).

The phase is a `ComputeTargets.primitive_phase.PrimitivePhase` (per piece), not a cubic spline of
the stored theta samples, whose h^4 x_T/384 error reaches ~10 rad at k = 3e8/Mpc (review section 5,
section 12.6). Instead

    theta(z) = + k * cs_tau.delta(z, z_init) + phi(z)

with `cs_tau` the background model's sound-horizon table int c_s dz/H, evaluated through its
double-double interval accessor, and phi the small remainder: on piece j, phi_j = c_j + delta_j -
R_a + R, where c_j = k cs_tau.delta(z_init, z_j) reduced exactly against 2pi, delta_j the piece's
matching phase, and R the exact phase's non-oscillatory part. phi is formed by the producer from
those small terms, summed exactly and rounded once: never the difference of two numbers of size
k cs_tau, which is quantised to ulp(theta) (`[02-consumer-phi-below-the-storage-granularity]`).

`sign = +1` here, against -1 for the Green's function: `PrimitivePhase` measures the leading
term from a fixed anchor, and the transfer function's anchor is `z_init` at the *top* of its
WKB region (the Green's function's is the response redshift at the bottom), so
theta = +k cs_tau.delta(z, z_init) = -k cs_tau.delta(z_init, z), which is what
`TkWKBIntegration` stores. It is checked at construction against the stored samples: the stored
remainder must equal (k cs_tau.delta(z, z_init) + phi) mod 2pi at every sample, which with the
wrong sign it does not (`_check_phase_sign`).

`PrimitivePhase` computes the leading part of d(theta)/dz in closed form as
`sign * k * rate(z)`, where for the sound horizon d(cs_tau)/dz = -c_s/H, so rate = c_s/H;
`_sound_horizon_rate` below builds exactly that callable.

**The remainder is node-anchored** (`exact_remainder=True`, the default;
`prompts/levin-phase-floor` prompt 05a, on the user's decision of 2026-10-26). `theta_mod_2pi`
reduces the large constant k [cs_tau(n_init) - cs_tau(n) + p_init] exactly against 2pi itself,
once per table node n, and forms only the small part -k p_z + phi in double, exactly as
`GkSourcePolicyData._build_phase` does for the Green's function (`primitive_phase.py`'s module
docstring, "Anchoring"). `z_init` is a root, not a table node, so its end partial p_init is
non-zero in production. The constructor keyword exists for test fixtures whose `cs_tau` is a
closed form with no table nodes: they pass `exact_remainder=False`. Production never passes it.

`sin_coeff` is exposed as well (piece 0's B): `M` already includes it, but a consumer that wants
T's sign convention needs it.

Duck-typed input protocol
-------------------------

The background model and the two integration objects are consumed through the following
attributes only, so that tests and future callers can pass synthetic stand-ins:

  `model` (a `BackgroundModel`, or anything exposing `.functions` with):
      `.Hubble`, `.epsilon`, `.wPerturbations`  -- callables of z, as before
      `.cs_tau`     -- the sound-horizon primitive, with `delta(z_a, z_b) = cs_tau(z_b) -
                       cs_tau(z_a)`; `BackgroundModel.TablePrimitive` in production
      `.friction_F` -- the Liouville-Green friction primitive, same `delta` convention
    Both are new requirements of this class (prompt 10 of `prompts/GkTk-remedial`); a stand-in
    that leaves them at their `None` default is refused by name at construction.

  `Tk_numeric` (a `TkNumericIntegration`, or anything exposing):
      `.values`     -- list of samples, in any z order, each with `.z.z` (float redshift),
                       `.T` and `.Tprime` (= dT/dz). `.z.store_id`, where both rows' samples
                       carry one, is what identifies the switch node in both rows; otherwise
                       the stored float z is compared exactly
      `.stop_deltaz_subh`  -- float, the "stop" mode hand-over offset below z_exit
      `.z_exit`     -- optional float; used for the crossover cross-check if `k` does not
                       carry one

  `Tk_WKB` (a `TkWKBIntegration`, or anything exposing):
      `.values`     -- list of samples, in any z order, each with `.z.z`, `.theta_div_2pi`,
                       `.theta_mod_2pi`, `.theta_residual` (phi), `.M`, `.dlnM_dz`, `.omega`,
                       `.piece_index` (handover prompt 22) and `.friction`. `.friction` is not
                       used to build the amplitude -- it is cross-checked against `friction_F`
                       and then discarded -- but it is still required, because that cross-check
                       is what detects a datastore built by the retired friction ODE
      `.pieces`     -- the `TkWKBPiece`s: `.index`, `.t_top`, `.t_bottom` (log(1+z)) and the
                       end samples `.top_end`, `.bottom_end` (dicts with `t`, `M`, `dlnM_dz`,
                       `phi`, `omega`, or None)
      `.sin_coeff`, `.cos_coeff` -- floats; `cos_coeff` must vanish
      `.z_init`     -- float, the Liouville-Green initialisation point (the phase extremum)

`.z_sample` is deliberately *not* used: in `mode="stop"` a `TkNumericIntegration` holds fewer
values than its `z_sample` (`TkNumericIntegration.py:424-426`), and the WKB `z_sample` may
begin below `z_init` (`main.py:695-697`), so the value lists are the authoritative record of
what was actually sampled.

Regions and the sampled ranges
------------------------------

Three redshifts are held apart (`ComputeTargets.handover`; prompts/handover prompt 12):

  * `z_init` -- the Liouville-Green initialisation point, the phase extremum. It is cross-checked
    against `z_exit - stop_deltaz_subh`, and it anchors the phase, the friction integral and
    `H_init`. It is a root, not a grid node.
  * `crossover_z` -- the **switch node** z_sw, the largest source-grid node strictly below
    `z_init`. It is the Liouville-Green row's first stored sample, and it is where consumers
    change representation. It must also be a stored numeric sample (matched by redshift
    identity, never by a log(1+z) round trip), and it must be the node
    `handover_switch_node(z_init, numeric grid)` names. The one exception is a Liouville-Green
    sample stored *at* `z_init` itself (the test fixtures' default shape); there is then no
    gap to begin with, and that sample is the switch.
  * the **overlap** -- `HANDOVER_OVERLAP_NODES` numeric samples immediately below the switch
    node, kept in the numeric spline so that z_sw sits that many intervals inside it, not in its
    end interval.

The numeric data do **not** stop at the hand-over. In mode="stop" `numeric_with_phase_cut`
integrates to the end of its search window, z_exit_subh_e6, and samples every grid node on the
way; the extremum is found afterwards. On A3 v2 every `TkNumericIntegration` row stores 118-126
samples below `z_init`, the switch node among them. This class keeps the ones at or above the
switch node plus the overlap, and drops the rest, which the Liouville-Green representation
supersedes.

`numeric_region` and `WKB_region` are the ranges over which the returned callables may actually
be evaluated, i.e. the sampled ranges kept:

    numeric_region = (largest numeric sample z, the HANDOVER_OVERLAP_NODES-th numeric sample
                      below crossover_z)
    WKB_region     = (crossover_z, smallest WKB sample z)

so `numeric_region[1] < crossover_z == WKB_region[0] <= z_init`. Both representations are
evaluable on `[numeric_region[1], crossover_z]`; a consumer switches at `crossover_z` and needs
no clamp. Since both are *stored* at the switch node and the overlap nodes, their difference
there is recorded, in `handover_continuity`, as a comparison of stored samples (the follow-up
docs/lg-phase-and-handover-followup-2026-09.md section 1.4 check).
"""

from math import cos, exp, expm1, fabs, inf, log, log1p, sin, sqrt
from typing import List, Tuple

import numpy as np
from scipy.interpolate import make_interp_spline

from ComputeTargets.BackgroundModel import BackgroundModel
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_leading
from ComputeTargets.handover import (
    HANDOVER_OVERLAP_NODES,
    handover_switch_node,
    same_redshift,
)
from ComputeTargets.primitive_phase import PrimitivePhase, SegmentedPrimitivePhase
from ComputeTargets.spline_wrappers import ZSplineWrapper
from LiouvilleGreen.WKBtools import WKB_mod_2pi
from LiouvilleGreen.constants import TWO_PI
from config.defaults import DEFAULT_FLOAT_PRECISION

MIN_SPLINE_DATA_POINTS = 5

# PrimitivePhase measures the leading term from a fixed anchor. For the transfer function the
# anchor is z_init, at the *top* of the WKB region, so
#
#     theta(z) = +k * cs_tau.delta(z, z_init) = -k * cs_tau.delta(z_init, z)
#
# which is what TkWKBIntegration stores. (GkSourcePolicyData anchors at the response redshift,
# at the bottom of its range, and carries sign = -1.)
#
# Its remainder is node-anchored, as the Green's function's is (PrimitivePhase's
# exact_remainder; prompts/levin-phase-floor prompt 05a): the constant k [cs_tau(n_init) -
# cs_tau(n) + p_init] is reduced exactly against 2pi once per table node n, so no double of size
# k cs_tau is rounded on the way to theta_mod_2pi. z_init is a root, not a node, so the anchor's
# end partial p_init is non-zero here, where the Green's function's is zero.
TK_PHASE_SIGN = +1

# The stored `friction` samples must agree with model.functions.friction_F to this fraction of
# the largest |F| on the sampled range. Prompt 07 makes the two bit-equal; the retired friction
# ODE it replaced disagrees by 2.261e-07 absolute in F (prompts/GkTk-remedial log 04), which is
# ~4e-9 of the production max |F| = 55.07. The table's own accuracy is 1.42e-14 absolute, i.e.
# ~3e-16 of the same scale, so any tolerance between ~1e-14 and ~1e-9 separates the two cases;
# 1e-12 sits in the middle of that band.
FRICTION_CROSS_CHECK_RTOL = 1.0e-12


def _one_plus_z(z: float, z_is_log: bool) -> Tuple[float, float]:
    """
    Return (z, log(1+z)) from either representation, for a number or an array.
    """
    if isinstance(z, np.ndarray):
        return (np.exp(z) - 1.0, z) if z_is_log else (z, np.log(1.0 + z))
    if z_is_log:
        return exp(z) - 1.0, z

    return z, log(1.0 + z)


def _sqrt(x):
    """The square root of a number or an array. numpy's is slower than math's on one number."""
    return np.sqrt(x) if isinstance(x, np.ndarray) else sqrt(x)


def _log_amplitude(M, z: float, piece_index: int, k_float: float) -> float:
    """
    ``ln M`` for the amplitude spline (handover prompt 23). ``M = B_j sqrt(H_a/H) omega^-1/2
    e^F`` is positive by construction (``B_j`` is a square root, ``TkWKBIntegration._match``), so
    the logarithm needs no sign; one that is not positive is refused, loudly, rather than splined.
    """
    M = float(M)
    if not M > 0.0:
        raise RuntimeError(
            f"TkSourceFunctions: the amplitude M = {M!r} at z = {z!r} on piece {piece_index}, "
            f"for k={k_float:.8g}, is not positive; its logarithm cannot be splined"
        )
    return log(M)


def _segment_M(seg: dict, log_z: float) -> float:
    """``M`` on a segment: the exponential of its ``ln M`` spline."""
    if isinstance(log_z, np.ndarray):
        return np.exp(seg["lnM"](log_z))
    return exp(float(seg["lnM"](log_z)))


def _segment_dlnM_dz(seg: dict, raw_z: float, log_z: float, z_is_log: bool) -> float:
    """
    d ln M/dz from a segment's spline of (1+z) d ln M/dz (see `_build_WKB`): divided by 1+z
    formed from z when z is in hand, or as exp(log(1+z)) when only log(1+z) is.
    """
    if isinstance(log_z, np.ndarray):
        return seg["dlnM_dz_scaled"](log_z) / (
            np.exp(log_z) if z_is_log else 1.0 + raw_z
        )
    one_plus_z = exp(log_z) if z_is_log else 1.0 + raw_z
    return float(seg["dlnM_dz_scaled"](log_z)) / one_plus_z


def _sound_horizon_rate(functions):
    """
    Build the `rate(z)` callable `PrimitivePhase` needs for the sound-horizon leading term.

    `PrimitivePhase` evaluates the derivative of its leading term in closed form as
    `sign * k * rate(z)` (its `rate` constructor parameter). For the Green's function the
    leading primitive is tau with d(tau)/dz = -1/H, so `rate = 1/H` -- `PrimitivePhase`'s own
    default. The transfer function's leading primitive is cs_tau with d(cs_tau)/dz = -c_s/H,
    so what it needs here is

        d/dz [k cs_tau.delta(z, z_anchor)] = + k c_s(z)/H(z),

    i.e. `rate(z) = c_s(z)/H(z)`, with c_s^2 = `wPerturbations(z)` (the author's convention:
    `wPerturbations` is c_s^2 in the transfer-function sector, `wBackground` is w_0). Unlike the
    retired `_SoundHorizonRate` adapter this replaces, `functions` (the model's real
    `ModelFunctions`) is passed to `PrimitivePhase` unmodified -- `rate` carries the c_s/H
    correction on its own, so `model_functions.Hubble` on the resulting `PrimitivePhase` still
    returns the genuine Hubble rate.
    """

    def rate(z: float) -> float:
        cs_sq = functions.wPerturbations(z)
        if isinstance(z, np.ndarray):
            refused = np.flatnonzero(cs_sq <= 0.0)
            if refused.size > 0:
                rate(float(z[refused[0]]))  # raises
            return np.sqrt(cs_sq) / functions.Hubble(z)

        if cs_sq <= 0.0:
            raise RuntimeError(
                f"TkSourceFunctions: the sound speed squared c_s^2 = wPerturbations(z) must be "
                f"positive to evaluate the transfer-function phase derivative (got {cs_sq:.8g} "
                f"at z={z:.8g})"
            )

        return sqrt(cs_sq) / functions.Hubble(z)

    return rate


class TkSourceFunctions:
    """
    Non-persisted description of T_k(z) over the whole source-redshift range, in a numeric
    region and a Liouville-Green region. See the module docstring for the input protocol and
    the closed forms used.
    """

    def __init__(
        self,
        model: BackgroundModel,
        k,
        Tk_numeric,
        Tk_WKB,
        exact_remainder: bool = True,
    ):
        """
        :param model: a BackgroundModel (only `model.functions` is used)
        :param k: the wavenumber; `float(k)` must give k/a0 in the same units as H(z). If it
            carries a `z_exit` attribute (a `wavenumber_exit_time` does), that value is used
            for the crossover cross-check.
        :param Tk_numeric: numeric-region data; see the module docstring for the protocol
        :param Tk_WKB: WKB-region data; see the module docstring for the protocol
        :param exact_remainder: passed to the phase's `PrimitivePhase`. `True` (the default,
            and what production uses: it never passes this) gives the node-anchored remainder,
            reduced exactly against 2pi once per table node (module docstring, "Phase"). It
            needs `model.functions.cs_tau` to supply the node accessors `end_partial` and
            `node_limbs`, as `BackgroundModel.TablePrimitive` does; without them
            `PrimitivePhase` raises `ValueError`, and there is no fallback. `False` reduces
            `raw_theta` with `WKB_mod_2pi`, as before prompt 05a of `prompts/levin-phase-floor`:
            for test fixtures whose `cs_tau` is a closed form with no table nodes
        """
        self._model = model
        self._k = k
        self._k_float = float(k)

        # --- the two background tables this class now reads ------------------------------
        # Both are prompt 04's TablePrimitive objects in production. A ModelFunctions built
        # before prompt 04 leaves them at their None default, and a stand-in may simply not
        # supply them; say which one is missing rather than failing later on None.delta.
        for name in ("cs_tau", "friction_F"):
            accessor = getattr(model.functions, name, None)
            if accessor is None or not hasattr(accessor, "delta"):
                raise RuntimeError(
                    f"TkSourceFunctions: model.functions.{name} must be a primitive accessor "
                    f"with an interval method delta(z_a, z_b) (got {accessor!r}). The transfer "
                    f"function's phase and amplitude are read from the background model's "
                    f"sound-horizon and Liouville-Green friction tables; a BackgroundModel "
                    f"built before prompt 04 of prompts/GkTk-remedial does not carry them, and "
                    f"its datastore must be regenerated."
                )

        self._cs_tau = model.functions.cs_tau
        self._friction_F = model.functions.friction_F

        # --- the Liouville-Green initialisation point, and its cross-check ----------------
        # z_init is the phase extremum TkWKBIntegration starts at. It is not where consumers
        # switch representation: that is the switch node, found in _build_WKB/_build_numeric.
        self._z_init = float(Tk_WKB.z_init)

        z_exit = getattr(k, "z_exit", None)
        if z_exit is None:
            z_exit = getattr(Tk_numeric, "z_exit", None)

        stop_deltaz_subh = getattr(Tk_numeric, "stop_deltaz_subh", None)
        if z_exit is not None and stop_deltaz_subh is not None:
            expected = float(z_exit) - float(stop_deltaz_subh)
            if fabs(expected - self._z_init) > DEFAULT_FLOAT_PRECISION * max(
                1.0, fabs(self._z_init)
            ):
                raise RuntimeError(
                    f"TkSourceFunctions: inconsistent Liouville-Green initialisation redshift: TkWKBIntegration.z_init={self._z_init:.8g}, "
                    f"but z_exit - stop_deltaz_subh = {float(z_exit):.8g} - {float(stop_deltaz_subh):.8g} = {expected:.8g} "
                    f"(relative difference {fabs(expected - self._z_init)/max(1.0, fabs(self._z_init)):.5g})"
                )

        cos_coeff = float(Tk_WKB.cos_coeff)
        if fabs(cos_coeff) > DEFAULT_FLOAT_PRECISION:
            raise RuntimeError(
                f"TkSourceFunctions: expected the Liouville-Green representation of T_k to be a pure sine "
                f"(TkWKBIntegration.store() sets cos_coeff = 0 at TkWKBIntegration.py:458), but cos_coeff={cos_coeff:.8g}"
            )
        self._sin_coeff = float(Tk_WKB.sin_coeff)

        # passed to the phase unchanged: no fallback when cs_tau lacks the node accessors
        self._exact_remainder = bool(exact_remainder)

        # The Liouville-Green row fixes the switch node (its first sample); the numeric spline is
        # then cut relative to that node, so the WKB side is built first.
        self._build_WKB(Tk_WKB)
        self._build_numeric(Tk_numeric)

        # recorded lazily: see handover_continuity
        self._handover_continuity = None

    # ------------------------------------------------------------------------------------
    # construction

    def _build_numeric(self, Tk_numeric) -> None:
        """
        Spline the stored numeric samples at or above the switch node, plus the
        HANDOVER_OVERLAP_NODES samples immediately below it.

        The numeric data do not stop at the hand-over. In mode="stop" the solve runs to the end
        of its search window and stores every grid node on the way (118-126 nodes below z_init
        on A3 v2), so the samples below the switch node exist; the ones beyond the overlap are
        dropped here only because the Liouville-Green representation supersedes them.
        """
        ordered = sorted(Tk_numeric.values, key=lambda v: v.z.z, reverse=True)

        # the switch node must be a stored numeric sample, matched by redshift identity
        i_switch = next(
            (
                i
                for i, v in enumerate(ordered)
                if same_redshift(v.z, self._switch_sample.z)
            ),
            None,
        )
        if i_switch is None:
            raise RuntimeError(
                f"TkSourceFunctions: the switch node z_sw={self._switch_z:.10g} (the first "
                f"Liouville-Green sample) is not among the stored numeric samples, for "
                f"k={self._k_float:.8g} with z_init={self._z_init:.10g}. Both rows are sampled "
                f"on the same source grid and the numeric solve runs past z_init, so the node "
                f"should be present in both."
            )

        # ... and it must be the node the shared helper names, unless the Liouville-Green row
        # carries a sample at z_init itself (no gap, and that sample is the switch)
        if not self._switch_on_init:
            expected = handover_switch_node(self._z_init, [v.z for v in ordered])
            if expected is None or not same_redshift(expected, self._switch_sample.z):
                expected_text = (
                    "none" if expected is None else f"z={float(expected.z):.10g}"
                )
                raise RuntimeError(
                    f"TkSourceFunctions: the first Liouville-Green sample z={self._switch_z:.10g} "
                    f"is not the largest numeric grid node strictly below z_init="
                    f"{self._z_init:.10g} ({expected_text}), for k={self._k_float:.8g}. The "
                    f"Liouville-Green row has skipped a grid node, so the two rows do not "
                    f"describe the same hand-over."
                )

        below = len(ordered) - 1 - i_switch
        if below < HANDOVER_OVERLAP_NODES:
            raise RuntimeError(
                f"TkSourceFunctions: the numeric representation must extend "
                f"{HANDOVER_OVERLAP_NODES} stored nodes below the switch node "
                f"z_sw={self._switch_z:.10g} (z_init={self._z_init:.10g}, "
                f"k={self._k_float:.8g}), but only {below} numeric sample(s) lie below it"
            )

        data = ordered[: i_switch + 1 + HANDOVER_OVERLAP_NODES]
        if len(data) < MIN_SPLINE_DATA_POINTS:
            raise RuntimeError(
                f"TkSourceFunctions: too few numeric samples at or above the switch node "
                f"z_sw={self._switch_z:.5g}, with its overlap ({len(data)} found, "
                f"{MIN_SPLINE_DATA_POINTS} required)"
            )

        # the switch node and the overlap nodes, descending: both representations are stored
        # at each of them, and handover_continuity compares the two there
        self._overlap_samples = data[i_switch:]

        data = list(reversed(data))

        self._numeric_min_z = data[0].z.z
        self._numeric_max_z = data[-1].z.z

        log_x = [log(1.0 + v.z.z) for v in data]

        self._T_spline = ZSplineWrapper(
            make_interp_spline(log_x, [v.T for v in data]),
            "numeric T_k",
            self._numeric_max_z,
            self._numeric_min_z,
            log_z=True,
        )

        # spline the *stored* dT/dz samples; do not differentiate the T spline
        self._dT_dz_spline = ZSplineWrapper(
            make_interp_spline(log_x, [v.Tprime for v in data]),
            "numeric dT_k/dz",
            self._numeric_max_z,
            self._numeric_min_z,
            log_z=True,
        )

    def _build_WKB(self, Tk_WKB) -> None:
        one_plus_init = 1.0 + self._z_init

        # keep only samples at or below z_init, which is every sample the row has
        data = [
            v
            for v in Tk_WKB.values
            if (1.0 + v.z.z) <= one_plus_init * (1.0 + DEFAULT_FLOAT_PRECISION)
        ]
        if len(data) < MIN_SPLINE_DATA_POINTS:
            raise RuntimeError(
                f"TkSourceFunctions: too few WKB samples at or below the initialisation redshift "
                f"z={self._z_init:.5g} ({len(data)} found, {MIN_SPLINE_DATA_POINTS} required)"
            )

        data.sort(key=lambda v: v.z.z)

        self._WKB_min_z = data[0].z.z
        self._WKB_max_z = data[-1].z.z

        # The switch node is the Liouville-Green row's first sample: main.py starts the WKB grid
        # at the largest source-grid node at or below z_init. A sample within the filter's own
        # tolerance of z_init is a sample *at* z_init, and is then the switch itself.
        self._switch_sample = data[-1]
        self._switch_z = float(data[-1].z.z)
        self._switch_on_init = fabs(self._switch_z - self._z_init) <= (
            DEFAULT_FLOAT_PRECISION * (1.0 + self._z_init)
        )

        z_points = [v.z.z for v in data]

        # The stored friction F(z_init, z) is no longer used to build the amplitude (the stored
        # M carries e^F, per piece); it is still read once, here, to confirm that the table and
        # the datastore describe the same friction integral.
        self._check_friction_samples(z_points, [v.friction for v in data])

        # Since handover prompt 22 the transfer function is built on the exact phase
        # (docs/handover/PHASE-REPAIR-DESIGN.md §1.3): every value carries phi (theta_residual),
        # the amplitude M, d ln M/dz, the exact omega and its piece. A value without them, from a
        # store written before then, is refused: no fallback.
        for name in ("theta_residual", "M", "dlnM_dz", "omega", "piece_index"):
            missing = [v.z.z for v in data if getattr(v, name, None) is None]
            if len(missing) > 0:
                raise RuntimeError(
                    f"TkSourceFunctions: {len(missing)} of {len(data)} Liouville-Green samples "
                    f"carry no {name} (first at z={missing[0]:.8g}), for k={self._k_float:.8g} "
                    f"with z_init={self._z_init:.10g}. The producer stores it since handover "
                    f"prompt 22, and T is built from it; a store written before then is read at "
                    f"the commit that wrote it."
                )
        pieces = getattr(Tk_WKB, "pieces", None)
        if not pieces:
            raise RuntimeError(
                f"TkSourceFunctions: the Liouville-Green row carries no pieces, for "
                f"k={self._k_float:.8g} with z_init={self._z_init:.10g}. The producer stores them "
                f"since handover prompt 22; a store written before then is read at the commit "
                f"that wrote it."
            )
        pieces = sorted(pieces, key=lambda p: p.index)

        phi_points = [float(v.theta_residual) for v in data]
        self._check_phase_sign(z_points, data, phi_points)

        # The segmented splines:
        # [19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines].
        # phi, M and d ln M/dz are splined in log(1+z) once per piece, split
        # at every declared point inside the region, because the re-match makes delta_j (so phi)
        # and B_j (so M) jump there; one spline across a point would be wrong by the jump, which
        # is why this overrides TestBreakPointKnotsBuyWhatTheSamplesResolve's finding that one
        # spline is better for a smooth phi (that test now shows both cases). Each piece's
        # splines run to the point through its end samples at u -+ 2 sigma (Q4 kept them). phi
        # is the producer's c_j + delta_j - R_a + R, formed from small terms: never the float
        # difference of two numbers of size k x, which is quantised to an ulp of k x
        # ([02-consumer-phi-below-the-storage-granularity]). d ln M/dz is splined as
        # (1+z) d ln M/dz, nearly constant in u, and divided by 1+z on reading: a cubic spline of
        # d ln M/dz ~ e^-u itself is wrong by h^4/384 relative at mid-interval, 7.32e-10 on the
        # constant-w stand-ins (h = ln10/100), which Q5's c_2 fit read as -6.8e-5 at w = 1/5
        # (handover prompt 22's Q5 stop; the user's decision, 2026-12-15). 1+z is the stored z's,
        # or exp(t) where only t is in hand, never recovered from log(1+z) in a comparison.
        u_lo, u_hi = log1p(self._WKB_min_z), log1p(self._WKB_max_z)
        edges = [p.t_bottom for p in pieces[:-1] if u_lo < p.t_bottom < u_hi]
        if len(edges) != len(set(edges)) or edges != sorted(edges, reverse=True):
            raise RuntimeError(
                f"TkSourceFunctions: the pieces' declared points {edges!r} are not distinct "
                f"and descending, for k={self._k_float:.8g}"
            )
        self._edges = tuple(sorted(edges))

        by_piece = {}
        for v in data:
            by_piece.setdefault(int(v.piece_index), []).append(v)

        segments = []
        bounds = []
        cuts = [u_lo] + list(self._edges) + [u_hi]
        for a, b in zip(cuts[:-1], cuts[1:]):
            # the piece whose span (t_bottom, t_top] holds this interval
            mid = 0.5 * (a + b)
            piece = next((p for p in pieces if p.t_bottom < mid <= p.t_top), None)
            if piece is None:
                raise RuntimeError(
                    f"TkSourceFunctions: no piece spans log(1+z) in [{a!r}, {b!r}], for "
                    f"k={self._k_float:.8g}"
                )
            # dlnMs holds (1+z) d ln M/dz (above)
            us, phis, Ms, dlnMs, zs = [], [], [], [], []
            for v in by_piece.get(piece.index, []):
                u = log1p(v.z.z)
                if a <= u <= b:
                    us.append(u)
                    zs.append(v.z.z)
                    phis.append(float(v.theta_residual))
                    Ms.append(_log_amplitude(v.M, v.z.z, piece.index, self._k_float))
                    dlnMs.append((1.0 + float(v.z.z)) * float(v.dlnM_dz))
            for end in (piece.top_end, piece.bottom_end):
                if end is not None and a < end["t"] < b:
                    # in log1p(z) of the end sample's own z, as PrimitivePhase places it
                    t_end = float(end["t"])
                    z_end = expm1(t_end)
                    us.append(log1p(z_end))
                    zs.append(z_end)
                    phis.append(float(end["phi"]))
                    Ms.append(
                        _log_amplitude(end["M"], z_end, piece.index, self._k_float)
                    )
                    dlnMs.append(exp(t_end) * float(end["dlnM_dz"]))
            if len(us) < 2:
                raise RuntimeError(
                    f"TkSourceFunctions: piece {piece.index} holds {len(us)} sample(s) on "
                    f"log(1+z) in [{a!r}, {b!r}], for k={self._k_float:.8g}; a spline needs two"
                )
            order = sorted(range(len(us)), key=lambda i: us[i])
            us = [us[i] for i in order]
            # cubic where the piece has the samples for it, as p4_consumers.split_splines
            degree = min(3, len(us) - 1)
            segments.append(
                {
                    "piece": piece,
                    "phase": PrimitivePhase(
                        self._k_float,
                        self._cs_tau,
                        self._z_init,
                        [zs[i] for i in order],
                        [phis[i] for i in order],
                        sign=TK_PHASE_SIGN,
                        model_functions=self._model.functions,
                        rate=_sound_horizon_rate(self._model.functions),
                        label=f"T_k WKB phase, piece {piece.index}",
                        spline_order=degree,
                        exact_remainder=self._exact_remainder,
                    ),
                    # the amplitude's logarithm: M is near e^{pu}, so a cubic spline of M itself is
                    # wrong by h^4 p^4/384 relative at mid-interval, and one of ln M is not. On
                    # LambdaCDM's 50 cells the M spline's worst relative error moves from 1.18e-7
                    # to 2.23e-10, and T's worst against the tight reference from 1.169e-7 to
                    # 1.45e-9, the representation's own (handover prompt 23, Q12,
                    # docs/handover/G-ON-THE-EXACT-PHASE.md §6)
                    # [22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]
                    "lnM": make_interp_spline(us, [Ms[i] for i in order], k=degree),
                    "dlnM_dz_scaled": make_interp_spline(
                        us, [dlnMs[i] for i in order], k=degree
                    ),
                    "bounds": (a, b),
                }
            )
            bounds.append((a, b))
        used = sum(
            1
            for seg in segments
            for v in by_piece.get(seg["piece"].index, [])
            if seg["bounds"][0] <= log1p(v.z.z) <= seg["bounds"][1]
        )
        if used != len(data):
            raise RuntimeError(
                f"TkSourceFunctions: {len(data) - used} of {len(data)} Liouville-Green samples "
                f"lie outside their own piece's span, for k={self._k_float:.8g}"
            )
        self._segments = segments
        self._bounds = tuple(bounds)

        if len(segments) == 1:
            # one piece in the region: the phase is the PrimitivePhase itself
            self._phase = segments[0]["phase"]
        else:
            self._phase = SegmentedPrimitivePhase(
                [s["phase"] for s in segments], bounds, label="T_k WKB phase"
            )

        self._H_init = self._model.functions.Hubble(self._z_init)

    def _check_friction_samples(self, z_points, friction_points) -> None:
        """
        The stored `friction` samples must reproduce `friction_F.delta(z_init, z)`.

        They are bit-equal for a `TkWKBIntegration` written by prompt 07 of
        `prompts/GkTk-remedial`, which stores exactly that quantity; the retired friction ODE
        they replaced carried ~2e-7 absolute in F (prompt 04's `TestFrictionODEComparison`).
        The discrepancy is therefore a clean signal that the datastore and the background model
        disagree -- most likely a datastore predating prompt 07 read against a table-built
        model -- and refusing to build is better than silently using a table that does not
        describe the stored amplitude.

        The comparison is absolute, scaled by the largest |F| on the sampled range: F vanishes
        at z_init by construction, so a per-sample relative test would divide by zero
        there.
        """
        table = [self._friction_F.delta(self._z_init, z) for z in z_points]

        scale = max(fabs(value) for value in table)
        if scale <= 0.0:
            return

        worst = 0.0
        worst_z = z_points[0]
        for z, stored, expected in zip(z_points, friction_points, table):
            err = fabs(float(stored) - expected)
            if err > worst:
                worst = err
                worst_z = z

        if worst > FRICTION_CROSS_CHECK_RTOL * scale:
            raise RuntimeError(
                f"TkSourceFunctions: the stored Liouville-Green friction samples disagree with "
                f"model.functions.friction_F by {worst:.5g} ({worst/scale:.5g} of the largest "
                f"|F| = {scale:.5g} on the sampled range, tolerance "
                f"{FRICTION_CROSS_CHECK_RTOL:.5g}), worst at z={worst_z:.8g}. The amplitude is "
                f"built from the table, so the two must describe the same integral: this "
                f"normally means the TkWKBIntegration was written by the retired friction ODE "
                f"(~2e-7 absolute in F) and its datastore must be regenerated."
            )

    def _check_phase_sign(self, z_points, data, phi_points) -> None:
        """
        Confirm `TK_PHASE_SIGN` against the stored samples.

        Since prompt 06 of `prompts/levin-phase-floor` phi is the producer's stored residual,
        small whatever convention produced it, so the old test -- that phi vary by less than the
        leading term -- can no longer see the sign. The convention is checked instead by putting
        the phase back together: at every sample, the stored remainder `theta_mod_2pi` must equal

            (TK_PHASE_SIGN k cs_tau.delta(z, z_init) + phi) mod 2pi

        by cyclic distance, to within the rounding of that sum in double,
        `16 eps (k |cs_tau.delta| + |phi|) + 1e-12` rad. With the right sign the two are the same
        phase. With the wrong one they differ by `2 k cs_tau.delta mod 2pi`, which is not small
        away from z_init, so data of the opposite convention cannot pass. The sum is formed only
        to compare remainders; phi is never formed from it.
        """
        if len(z_points) < 2:
            return

        eps = 2.220446049250313e-16
        worst, worst_z, worst_tol = 0.0, None, None
        failed = 0
        for z, v, phi in zip(z_points, data, phi_points):
            leading = (
                TK_PHASE_SIGN * self._k_float * self._cs_tau.delta(z, self._z_init)
            )
            expected = WKB_mod_2pi(leading + phi)[1]
            distance = fabs(float(v.theta_mod_2pi) - expected) % TWO_PI
            distance = min(distance, TWO_PI - distance)
            tolerance = 16.0 * eps * (fabs(leading) + fabs(phi)) + 1.0e-12
            if distance > tolerance:
                failed += 1
                if worst_z is None or distance / tolerance > worst / worst_tol:
                    worst, worst_z, worst_tol = distance, z, tolerance

        if failed > 0:
            raise RuntimeError(
                f"TkSourceFunctions: the stored phase samples are not consistent with the "
                f"transfer-function sign convention theta(z) = +k cs_tau.delta(z, z_init) + phi "
                f"(TK_PHASE_SIGN = {TK_PHASE_SIGN:+d}), with phi the stored theta_residual: at "
                f"{failed} of {len(z_points)} samples the stored remainder theta_mod_2pi differs "
                f"from (k cs_tau.delta + phi) mod 2pi, worst by {worst:.5g} rad at z={worst_z:.8g} "
                f"(tolerance {worst_tol:.3g} rad). Either the samples carry the opposite sign "
                f"convention, or they were not produced from this background model's sound "
                f"horizon."
            )

    # ------------------------------------------------------------------------------------
    # region bookkeeping

    @property
    def z_init(self) -> float:
        """
        The Liouville-Green initialisation point: the phase extremum TkWKBIntegration starts at,
        cross-checked against z_exit - stop_deltaz_subh. Not a grid node.
        """
        return self._z_init

    @property
    def crossover_z(self) -> float:
        """
        The switch node z_sw: the Liouville-Green row's first sample, the largest source-grid
        node at or below z_init, and the point at which consumers change representation. Both
        representations are stored there.
        """
        return self._switch_z

    @property
    def numeric_region(self) -> Tuple[float, float]:
        """
        The sampled extent of the numeric spline: from its first sample down to the
        HANDOVER_OVERLAP_NODES-th sample below crossover_z. It reaches below crossover_z; the
        extra intervals exist so that crossover_z is not in the spline's end interval, and a
        consumer that switches at crossover_z never evaluates them.
        """
        return self._numeric_max_z, self._numeric_min_z

    @property
    def handover_continuity(self) -> List[dict]:
        """
        The continuity record at the switch node and at each overlap node, in descending z: a
        list of {"z", "dT_rel", "dTprime_rel"} with

            dT_rel      = (T_num - T_LG) / |M|
            dTprime_rel = (T'_num - T'_LG) / (|M| omega)

        M the Liouville-Green amplitude and omega its frequency there, T_LG = M sin(theta) and
        T'_LG = M (dlnM_dz sin(theta) + omega cos(theta)) (d theta/dz = +omega). T_num, T'_num
        are the *stored* numeric samples at the node, not the spline, and the Liouville-Green
        side is evaluated at a node it also stores: this compares stored samples, not an
        interpolation of either (docs/lg-phase-and-handover-followup-2026-09.md section 1.4).
        """
        if self._handover_continuity is None:
            records = []
            for v in self._overlap_samples:
                z = float(v.z.z)
                M = self.M(z)
                omega = self.omega(z)
                theta = self._phase.theta_mod_2pi(z)
                sin_theta, cos_theta = sin(theta), cos(theta)

                T_LG = M * sin_theta
                Tprime_LG = M * (self.dlnM_dz(z) * sin_theta + omega * cos_theta)

                records.append(
                    {
                        "z": z,
                        "dT_rel": float((float(v.T) - T_LG) / fabs(M)),
                        "dTprime_rel": float(
                            (float(v.Tprime) - Tprime_LG) / (fabs(M) * omega)
                        ),
                    }
                )
            self._handover_continuity = records

        return [dict(record) for record in self._handover_continuity]

    @property
    def WKB_region(self) -> Tuple[float, float]:
        return self._WKB_max_z, self._WKB_min_z

    @property
    def sin_coeff(self) -> float:
        return self._sin_coeff

    @property
    def phase(self) -> PrimitivePhase:
        return self._phase

    def _check_numeric(self, z: float) -> None:
        if (1.0 + z) < (1.0 + self._numeric_min_z) * (1.0 - DEFAULT_FLOAT_PRECISION):
            raise RuntimeError(
                f"TkSourceFunctions: numeric region of T_k evaluated below its lower limit "
                f"(z={z:.5g}, numeric region = ({self._numeric_max_z:.5g}, {self._numeric_min_z:.5g}), "
                f"switch node z={self._switch_z:.5g}, z_init={self._z_init:.5g})"
            )

    def _check_WKB(self, z: float, label: str) -> None:
        if isinstance(z, np.ndarray):
            self._check_WKB(float(z.max()), label)
            self._check_WKB(float(z.min()), label)
            return

        if (1.0 + z) > (1.0 + self._WKB_max_z) * (1.0 + DEFAULT_FLOAT_PRECISION):
            raise RuntimeError(
                f"TkSourceFunctions: {label} evaluated above the top of the WKB region "
                f"(z={z:.5g}, WKB region = ({self._WKB_max_z:.5g}, {self._WKB_min_z:.5g}), "
                f"switch node z={self._switch_z:.5g}, z_init={self._z_init:.5g})"
            )
        if (1.0 + z) < (1.0 + self._WKB_min_z) * (1.0 - DEFAULT_FLOAT_PRECISION):
            raise RuntimeError(
                f"TkSourceFunctions: {label} evaluated below the bottom of the WKB region "
                f"(z={z:.5g}, WKB region = ({self._WKB_max_z:.5g}, {self._WKB_min_z:.5g}))"
            )

    # ------------------------------------------------------------------------------------
    # numeric region

    def T(self, z: float, z_is_log: bool = False) -> float:
        """
        T_k in the numeric region. Above the numeric region T = 1 exactly (spec 01 section 2.8).
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        if isinstance(z, np.ndarray):
            return self._numeric_on_array(self._T_spline, 1.0, raw_z, log_z)

        if (1.0 + raw_z) > (1.0 + self._numeric_max_z) * (
            1.0 + DEFAULT_FLOAT_PRECISION
        ):
            return 1.0

        self._check_numeric(raw_z)
        return self._T_spline(log_z, z_is_log=True)

    def _numeric_on_array(self, spline, above_value: float, raw_z, log_z) -> np.ndarray:
        """T() or dT_dz() for an array: `spline` in the numeric region, `above_value` above it."""
        inside = (1.0 + raw_z) <= (1.0 + self._numeric_max_z) * (
            1.0 + DEFAULT_FLOAT_PRECISION
        )
        values = np.full(raw_z.shape, above_value)
        if inside.any():
            self._check_numeric(float(raw_z[inside].min()))
            values[inside] = spline(log_z[inside], z_is_log=True)
        return values

    def dT_dz(self, z: float, z_is_log: bool = False) -> float:
        """
        dT_k/dz in the numeric region, splined from the stored `Tprime` samples. Above the
        numeric region dT/dz = 0 exactly.
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        if isinstance(z, np.ndarray):
            return self._numeric_on_array(self._dT_dz_spline, 0.0, raw_z, log_z)

        if (1.0 + raw_z) > (1.0 + self._numeric_max_z) * (
            1.0 + DEFAULT_FLOAT_PRECISION
        ):
            return 0.0

        self._check_numeric(raw_z)
        return self._dT_dz_spline(log_z, z_is_log=True)

    # ------------------------------------------------------------------------------------
    # WKB region

    @property
    def break_points(self) -> Tuple[float, ...]:
        """
        The declared points inside the WKB region at which the representation was re-matched, in
        log(1+z), ascending: the inner edges of the segmented splines. ``QuadSourceIntegral``
        makes each a partition edge.
        """
        return self._edges

    def _segment(self, log_z: float, side) -> dict:
        """The segment a read at log(1+z) belongs to: inside one interval, that one; exactly at a
        declared point, the side asked for, and refused without one."""
        if len(self._segments) == 1:
            return self._segments[0]
        return self._segments[self._phase.index(log_z, x_is_log=True, side=side)]

    def segment_for(self, log_z_max: float, log_z_min: float):
        """
        The representation on a sub-interval [log_z_min, log_z_max] that lies inside one segment:
        this object if there is only one, else a view of the segment whose reads at the
        sub-interval's own ends are the one-sided limits from inside it. A sub-interval holding a
        declared point is refused: ``QuadSourceIntegral.build_partition`` makes every point an
        edge.
        """
        if len(self._segments) == 1:
            return self
        lo, hi = min(log_z_min, log_z_max), max(log_z_min, log_z_max)
        # the inner edges are the declared points, compared exactly (build_partition makes the
        # same floats its edges); the outer ends are the WKB region's, which build_partition's
        # coverage check holds the sub-interval to, in its own tolerance
        inner = list(self._edges)
        for i, (a, b) in enumerate(zip([-inf] + inner, inner + [inf])):
            if a <= lo and hi <= b:
                return TkSourceSegment(self, i)
        raise RuntimeError(
            f"TkSourceFunctions: the sub-interval log(1+z) in [{lo!r}, {hi!r}] holds a declared "
            f"point of T (segments {self._bounds!r}), for k={self._k_float:.8g}; every declared "
            f"point inside T's oscillatory range must be a partition edge"
        )

    def friction(self, z: float, z_is_log: bool = False) -> float:
        """
        The Liouville-Green friction integral F(z) = friction_F.delta(z_init, z), read
        from the background model's table. No spline: this is exact to the table's own ~1e-14
        absolute, and it is negative below z_init (`dF/dz > 0`). M no longer uses it: each piece's
        stored M carries its own e^{F(z_a, z)}.
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "the T_k friction function")
        return self._friction_F.delta(self._z_init, raw_z)

    def M(self, z: float, z_is_log: bool = False, side=None) -> float:
        """
        The amplitude M = B_j sqrt(H_a/H) omega^(-1/2) e^{F(z_a, z)} on piece j, splined in
        log(1+z) from the stored samples and the piece's end samples (design §1.3). At a declared
        point, ``side`` says which piece.
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "the T_k amplitude")
        return _segment_M(self._segment(log_z, side), log_z)

    def dlnM_dz(self, z: float, z_is_log: bool = False, side=None) -> float:
        """d ln M/dz from the exact phase's stored readings, per piece: (1+z) d ln M/dz splined in
        log(1+z), divided by 1+z (`_build_WKB`)."""
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "the T_k amplitude derivative")
        return _segment_dlnM_dz(self._segment(log_z, side), raw_z, log_z, z_is_log)

    def omega(self, z: float, z_is_log: bool = False, side=None) -> float:
        """
        d(theta)/dz = sqrt(A) + phi'(z): the leading frequency k c_s/H in closed form plus the
        derivative of the piece's phi spline (design §1.3; prompt 19's consumer_d). The
        Liouville-Green closed form it replaces carried the x^-2 error of
        [14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation].
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "the T_k frequency")
        phase = self._segment(log_z, side)["phase"]
        return _sqrt(
            Tk_omegaEff_sq_leading(self._model, self._k_float, raw_z)
        ) + phase.phi_deriv(log_z, x_is_log=True) / (1.0 + raw_z)

    def T_WKB(self, z: float, z_is_log: bool = False, side=None) -> float:
        """
        Convenience: M(z) sin(theta(z) mod 2pi), for tests and diagnostics.
        """
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "T_k^WKB")
        seg = self._segment(log_z, side)
        return _segment_M(seg, log_z) * sin(
            seg["phase"].theta_mod_2pi(log_z, x_is_log=True)
        )

    def dT_WKB_dz(self, z: float, z_is_log: bool = False, side=None) -> float:
        """Convenience: M (d ln M/dz sin theta + omega cos theta), for tests and diagnostics."""
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._check_WKB(raw_z, "dT_k^WKB/dz")
        seg = self._segment(log_z, side)
        theta = seg["phase"].theta_mod_2pi(log_z, x_is_log=True)
        return _segment_M(seg, log_z) * (
            _segment_dlnM_dz(seg, raw_z, log_z, z_is_log) * sin(theta)
            + self.omega(log_z, z_is_log=True, side=side) * cos(theta)
        )


class TkSourceSegment:
    """
    One segment of a ``TkSourceFunctions``, as ``QuadSourceIntegral`` hands it to a sub-interval
    that lies inside it (``TkSourceFunctions.segment_for``): the WKB accessors read that segment
    only, so a read at the sub-interval's end -- a declared point -- is the one-sided limit from
    inside, and ``phase`` is the segment's own ``PrimitivePhase``. Everything else is the parent's.
    """

    def __init__(self, parent: TkSourceFunctions, index: int):
        self._parent = parent
        self._index = index
        self._seg = parent._segments[index]
        self._side = None
        self.phase = self._seg["phase"]

    @property
    def bounds(self) -> Tuple[float, float]:
        return self._parent._bounds[self._index]

    def _read(self, z, z_is_log, label):
        raw_z, log_z = _one_plus_z(z, z_is_log)
        self._parent._check_WKB(raw_z, label)
        return raw_z, log_z

    def M(self, z: float, z_is_log: bool = False) -> float:
        raw_z, log_z = self._read(z, z_is_log, "the T_k amplitude")
        return _segment_M(self._seg, log_z)

    def dlnM_dz(self, z: float, z_is_log: bool = False) -> float:
        raw_z, log_z = self._read(z, z_is_log, "the T_k amplitude derivative")
        return _segment_dlnM_dz(self._seg, raw_z, log_z, z_is_log)

    def omega(self, z: float, z_is_log: bool = False) -> float:
        raw_z, log_z = self._read(z, z_is_log, "the T_k frequency")
        p = self._parent
        return _sqrt(
            Tk_omegaEff_sq_leading(p._model, p._k_float, raw_z)
        ) + self.phase.phi_deriv(log_z, x_is_log=True) / (1.0 + raw_z)

    def __getattr__(self, name):
        # T, dT_dz, friction, crossover_z, z_init, the regions, handover_continuity, _friction_F:
        # the parent's (only called for attributes this view does not define)
        return getattr(self._parent, name)
