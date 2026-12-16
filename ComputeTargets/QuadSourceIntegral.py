import time
from math import log, exp, fsum, pow, sqrt, pi, gamma, inf
from typing import Optional, List, Union, Callable, Sequence, Tuple

import numpy as np
import ray
from ray import ObjectRef
from scipy.special import yv, jv

from AdaptiveLevin import adaptive_levin_sincos
from ComputeTargets.BackgroundModel import BackgroundModel, ModelProxy, ModelFunctions
from ComputeTargets.GkSource import GkSource
from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData, GkSourceFunctions
from ComputeTargets.QuadSource import QuadSource
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
from ComputeTargets.phase_groups import build_phase_groups
from CosmologyConcepts import wavenumber, wavenumber_exit_time, redshift
from datastorekit import DatastoreObject
from LiouvilleGreen.three_bessel_integrals import BesselPhaseGroup
from MetadataConcepts import store_tag, tolerance, GkSourcePolicy, QuadSourcePolicy
from Quadrature.integration_metadata import IntegrationData, LevinData
from Quadrature.simple_quadrature import simple_quadrature
from config.defaults import (
    DEFAULT_QUADRATURE_RTOL,
    DEFAULT_FLOAT_PRECISION,
    DEFAULT_QUADRATURE_ATOL,
)
from utilities import WallclockTimer

# NO QUADRATURE GATE LIVES IN THIS MODULE. Until prompt 08 of prompts/source-remediation (audit
# QI-6) the Levin quadrature of the source time integral was gated on the *Green's-function*
# phase alone: GkSourcePolicyData.Levin_z (where |d theta_G/d log(1+z)| first exceeds
# Levin_threshold) and the net phase change theta_G(z_response) - theta_G(Levin_z) >
# LEVIN_MIN_PHASE_DIFF = 10 * 2 pi. Neither gate consulted T_q or T_r, so a region in which
# theta_q - theta_r turned over thousands of cycles could be classified "not worth Levin" and
# handed to scipy.quad. Every sub-interval with at least one oscillatory factor now goes to
# adaptive_levin_sincos, whose total-variation gate (AdaptiveLevin/levin_quadrature.py,
# docs/adaptive-levin-verification.md section 4.2) routes weakly oscillatory sub-regions to
# Clenshaw-Curtis itself; GkPolicy.Levin_z is still read (it is persisted) and recorded in
# metadata["partition"], but drives nothing.
#
# Prompt 10 removed the two retired constants (LEVIN_MIN_2PI_CYCLES, LEVIN_MIN_PHASE_DIFF) rather
# than reviving them through MetadataConcepts/QuadSourcePolicy.Levin_threshold. Prompt 08 section 6
# measured the weakly oscillatory case the old gate used to divert (theta_G turning over 3.5-5.4
# cycles): the single-group Levin call is 2.65-3.56x slower in wall-clock than the old direct
# quadrature while doing only 1.00-1.44x the integrand evaluations, i.e. the excess is the Levin
# driver's per-region overhead once its own gate has already sent every region to Clenshaw-Curtis.
# The author's decision was to accept that cost here and make the *driver* choose its fallback
# better -- routing a weakly oscillatory integrand to Clenshaw-Curtis wholesale at the outset
# instead of discovering it after many bisections -- which is work in AdaptiveLevin/, not a second
# threshold duplicating the decision in this module. See prompts/source-remediation
# logs/08-qsi-phase-group-integration.md (deviation 10) and logs/10-qsi-main-plumbing.md.

# Retuned from 64 to 24 in prompts/levin-refactor's prompt 08 (see
# prompts/levin-refactor/logs/08-order-and-sampling.md for the measurement). This module has no
# analytic oracle, so the order was chosen by self-consistency against a synthetic problem built
# directly from bessel_phase() with the same domain, amplitude form and phase contract (theta +
# theta_mod_2pi, no theta_deriv) as this file's own nine call sites, swept across three
# configurations spanning the phase magnitude the then-current LEVIN_MIN_PHASE_DIFF gate allowed (a
# near-threshold ~14-cycle case up to a ~4.5e6-cycle deep-sub-horizon case). Orders 12 through 64
# agreed with each other to within their own round-off floor in every configuration -- the same
# "accuracy is set by the phase/modulus splines, not the spectral order" finding that took
# three_bessel_integrals.py's DEFAULT_3BESSEL_CHEBYSHEV_ORDER from 64 to 12 in commit cc64ae4, here
# transferred by self-consistency rather than re-derived against an analytic reference. 24 was
# chosen over three_bessel_integrals.py's more aggressive 12 specifically because that finding
# rests on self-consistency here, not an analytic oracle (the audit sec 7 caveat on same-core
# references applies): at 24 every large-phase configuration measured had already collapsed to its
# minimal one-region solution (matching order 64's region count while costing 2-2.6x less per
# solve), whereas order 16 had not always done so. See the log for the full sweep table; this is
# an "evidence supports choosing an order, not evidence of absolute accuracy" result -- the
# self-consistency check cannot rule out an order-independent bias shared by every order tested.
CHEBYSHEV_ORDER = 24

# The module constants LEVIN_RELERR = 1e-8 / LEVIN_ABSERR = 1e-23 were deleted by
# prompts/source-remediation prompt 09 (audit B5/QI-8). Their only remaining use was the "Y3"
# call of _three_bessel_Levin, which passed them where its seven siblings pass the caller's
# atol/rtol; that asymmetry made the four cancelling phase groups' error bars non-uniform.
# Every Levin call in this module now takes the tolerances it was given.

# Relative tolerance of the Bessel-order guard _check_bessel_order below, as a fraction of the
# local Liouville-Green envelope m = sqrt(J^2 + Y^2). The ~2e-8 of that envelope this comment used
# to quote (audit QI-1) was the floor of the bessel_phase() construction that prompts/transfer-
# remedial's prompt 05 replaced. The phase object now *declares* its own absolute phase error --
# BesselPhaseFunction.theta_abserr, 5e-12 rad at the orders used here (8.9e-16 at nu = 1/2
# exactly, where the phase is closed-form) -- and is measured inside it: over the whole domain at
# max_x = 1e5 the reconstruction J_nu = m sin(theta) tracks scipy's J_nu to at worst 2.1e-12 of
# the envelope at nu = 1/2 + b and 2.4e-12 at nu = 5/2 + b, and to 2e-16 to 1e-14 at the two
# abscissae this guard actually samples. An order wrong by delta still shifts the phase by
# delta*pi/2 -- 0.31 rad for the smallest interesting mismatch, delta = 0.2 -- and so moves J by
# O(0.1) of the envelope. 1e-3 therefore sits nine orders above the reconstruction floor (it was
# five) and two below the smallest defect it has to catch; the reasoning that fixes it between
# those two scales is unchanged, and the extra headroom only makes the guard safer against a false
# positive.
BESSEL_ORDER_CHECK_TOL = 1e-3

# Whether the composed phase derivative d Psi/d log(1+z') (closed-form omega (1+z') for each
# transfer function, the phase-spline log-derivative for the Green's function; see
# ComputeTargets/phase_groups.py) is handed to adaptive_levin_sincos as "theta_deriv". Without it
# the driver differentiates the sampled raw phase spectrally, which loses precision in proportion
# to |theta| / (phase change across the sub-region). Validated end-to-end in prompt 08 on the
# exact constant-w fixtures (prompts/source-remediation/logs/08-qsi-phase-group-integration.md,
# "theta_deriv decision"): see that log for the numbers behind this setting.
LEVIN_USE_THETA_DERIV = True

# THERE IS NO CLAMP AT THE TRANSFER-FUNCTION HAND-OVER. Until prompts/handover prompt 12 the
# partition broke each T_k at its Liouville-Green initialisation point z_init, which is a root and
# not a grid node; the Liouville-Green row's first sample sat up to one grid step below it and
# the numeric spline stopped at it, so neither representation covered the interval between, and
# the Liouville-Green accessors were held ("clamped") at their first sample across it, up to a
# retired tolerance of 1.5 mean source-grid steps. Handover 11 measured the gap at a
# median 0.5 and a maximum 0.98 grid step on every A3 v2 row with a Levin sub-interval. Prompt 12
# moved the break to the switch node (ComputeTargets/handover.py), the Liouville-Green row's first
# sample, and kept HANDOVER_OVERLAP_NODES numeric nodes below it in both the T_k and the source
# splines. Both representations then cover their sub-intervals by construction, every factor is
# checked with the strict _check_region_covers the Green's function always had, and a shortfall
# raises: a gap is a defect to report, not to bridge.

# A sub-interval narrower than this in log(1+z') is treated as empty (two breakpoints that
# coincide, e.g. q = r, or a breakpoint landing on an end of the range). This is audit B11's
# fix (QI-4): before prompt 08 the region-nonempty guards compared get_z(max_z)/get_z(min_z)
# against 1 + DEFAULT_QUADRATURE_RTOL, a ratio in z rather than in 1+z, so the smallest accepted
# interval varied by orders of magnitude across the range and the test divided by zero at
# z_response = 0. A width in the integration variable log(1+z') does neither.
#
# Value: DEFAULT_FLOAT_PRECISION = 1e-7 is the tolerance at which this codebase treats two
# redshifts as the same, which is what a coincident breakpoint (q = r, or a hand-over landing on
# an end of the range) is. It is also small enough to be numerically irrelevant: the production
# range is log(1+1e5) - log(1+0.1) = 11.4 wide, so a discarded sub-interval carries at most
# 1e-7/11.4 ~ 1e-8 of the integral -- a tenth of the quadrature rtol (DEFAULT_QUADRATURE_RTOL, 1e-7
# since prompts/a3-v2-readiness prompt 01; it was 1e-8, the same size, when this was written), and
# below every representation floor recorded on the campaign's status board. Discarded
# breakpoints are recorded in metadata["partition"]["skipped"] rather than dropped silently.
MIN_SUBINTERVAL_LOG_WIDTH = DEFAULT_FLOAT_PRECISION

# THE INTEGRAND'S KNOTS (prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md,
# section 1.2). adaptive_levin_sincos takes an optional `knots`: the x at which some ingredient of
# the integrand changes representation. On a trusted Levin region that spans such knots the
# Chebyshev collocation may not resolve the piecewise amplitude, an error the trust check cannot
# see (08's Part A); with knots the integrator re-solves the region between them and widens its
# declaration (AdaptiveLevin/levin_quadrature.py, _LEVIN_KNOT_MIN_KNOTS). The integrator names no
# table, so this module, which builds the integrand, says where its pieces join, on every
# adaptive_levin_sincos call it makes:
#   * a phase-group call (phase_group_Levin_integral): _phase_group_knots(), read from the
#     Green's-function and transfer-function objects the groups are built from;
#   * a three-Bessel call (_three_bessel_Levin): _three_bessel_knots(), read from the Bessel phase
#     and modulus objects, for every component (the J calls carry the amplitude in f[0], the Y
#     calls in f[1]; the objects, and so the knots, are the same).
# Each list equals, value for value, what 08's readers read from a captured call's closures --
# tools/filon_reference.py's production_edges for a group call, and Part A''s extended reader
# (docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py, call_knots_add) for a
# three-Bessel call -- which are the lists 08's Part A'' measured the fix with. Both read some
# attributes those objects keep private (a phase's spline and leading table, a transfer function's
# friction table, a spline wrapper's spline, a Bessel object's two-region corrections), as the
# readers do: no public accessor exposes them. An object without such a representation (a test's
# closed-form stand-in) contributes no knots.

#: Knots closer than this in x = log(1+z') to the previous one kept are merged (production_edges).
KNOT_MERGE_SEPARATION = 1e-9


def _spline_knots(wrapper) -> List[float]:
    """The knot vector of the scipy BSpline a spline wrapper holds as _spline; [] if it holds none."""
    t = getattr(getattr(wrapper, "_spline", None), "t", None)
    return [] if t is None else [float(v) for v in t]


def _phase_group_knots(
    x_span: Tuple[float, float],
    regime: Sequence[bool],
    signs: Sequence[int],
    Gk_f,
    Tq_f,
    Tr_f,
) -> List[float]:
    """
    The knots strictly inside x_span = (log(1+min_z), log(1+max_z)) of one phase group's integrand,
    in ascending order: each active oscillatory constituent's phase-spline knots and its leading
    table; the Green's function's amplitude-spline knots if it is oscillatory; each transfer
    function's friction table; every table's nodes, its nearest-node switch midpoints and its
    declared breaks; merged where closer than KNOT_MERGE_SEPARATION. This is
    tools/filon_reference.py's production_edges, read from the objects rather than from the
    integrand's closures (08 section 1.2).

    :param regime: (G_osc, q_osc, r_osc), as passed to build_phase_groups
    :param signs: the group's PhaseGroup.signs; a constituent is active if its sign is non-zero and
        it is oscillatory
    """
    lo, hi = min(x_span), max(x_span)
    xs = set()
    tables = []
    for sign, oscillatory, functions in zip(signs, regime, (Gk_f, Tq_f, Tr_f)):
        if sign == 0 or not oscillatory:
            continue
        phase = functions.phase
        # a segmented phase (TkSourceFunctions on a piece-wise representation) has one spline
        # per segment: every segment's knots are the integrand's
        for part in getattr(phase, "segments", (phase,)):
            xs.update(_spline_knots(part))
        phase = getattr(phase, "segments", (phase,))[0]
        leading_table = getattr(getattr(phase, "_leading", None), "table", None)
        if leading_table is not None:
            tables.append(leading_table)
    for functions in (Tq_f, Tr_f):
        friction_table = getattr(getattr(functions, "_friction_F", None), "table", None)
        if friction_table is not None:
            tables.append(friction_table)
    if regime[0]:
        xs.update(_spline_knots(Gk_f.sin_amplitude))
    seen = set()
    for table in tables:
        if id(table) in seen:
            continue
        seen.add(id(table))
        ascending = np.asarray(table.u_nodes[::-1], dtype=float)
        xs.update(ascending.tolist())
        xs.update((ascending[:-1] + (ascending[1:] - ascending[:-1]) / 2).tolist())
        xs.update(float(v) for v in np.asarray(table.break_points).ravel())
    inner = sorted(v for v in xs if lo < v < hi)
    edges = [lo]
    for v in inner:
        if v - edges[-1] > KNOT_MERGE_SEPARATION:
            edges.append(v)
    if hi - edges[-1] <= KNOT_MERGE_SEPARATION:
        edges.pop()
    edges.append(hi)
    return [v for v in edges if lo < v < hi]


def _three_bessel_knots(
    x_span: Tuple[float, float], amplitudes: Sequence[Tuple[object, float]]
) -> List[float]:
    """
    The knots strictly inside x_span = (log(min_eta), log(max_eta)) of a three-Bessel call's
    integrand, sorted and distinct. For each Bessel object (a phase or a modulus) evaluated at
    c eta: its crossover log(x_star / c), and, if the span reaches its near region (c eta < x_star
    at the span's lower end), its near-region interpolants' breakpoints less log c. This is Part
    A''s extended reader (call_knots_add), read from the objects rather than from the integrand's
    closures (08 section 1.2); a span that reaches no near region gets an empty list.

    :param amplitudes: (object, c) pairs, each object holding its two-region representation
    """
    lo, hi = min(x_span), max(x_span)
    ks = []
    for obj, c in amplitudes:
        corrections = getattr(obj, "_corrections", None)
        if corrections is None:
            continue
        x_star = corrections.x_star
        if x_star > 0:
            ks.append(log(x_star / c))
        near = corrections.near
        if near is not None and c * exp(lo) < x_star:
            for interp in (near.r_interp, near.log_a_interp):
                if interp is not None:
                    ks.extend(
                        float(B) - log(c)
                        for B in np.asarray(interp.breakpoints).ravel()
                    )
    return sorted(set(k for k in ks if lo < k < hi))


class BesselPhaseProxy:
    def __init__(self, obj: dict):
        self._ref: ObjectRef = ray.put(obj)

    def get(self):
        """
        The return value should only be held locally and not persisted
        """
        return ray.get(self._ref)


def get_z(z):
    # duck-typed: a redshift, or any stand-in exposing .z (as the audit's QI_* scripts use)
    if isinstance(z, redshift) or hasattr(z, "z"):
        return z.z

    elif isinstance(z, float):
        return z

    return float(z)


# ------------------------------------------------------------------------------------------
# the partition


def _factor_breakpoint(
    label: str, z_break: Optional[float], log_top: float, log_bottom: float
):
    """
    Classify one factor's hand-over redshift against the integration range
    [z_response, z_source_max]. Returns (mode, record) where mode is "smooth" (smooth over the
    whole range), "oscillatory" (oscillatory over the whole range) or "split" (breakpoint
    strictly inside the range), and record is the metadata["partition"]["breakpoints"] entry.
    """
    if z_break is None:
        return "smooth", None

    log_break = log(1.0 + z_break)
    record = {"factor": label, "z": float(z_break), "inside_range": False}

    if log_break >= log_top - MIN_SUBINTERVAL_LOG_WIDTH:
        # hands over at or above the top of the range: oscillatory throughout
        return "oscillatory", record
    if log_break <= log_bottom + MIN_SUBINTERVAL_LOG_WIDTH:
        # hands over at or below the response redshift: never oscillatory here
        return "smooth", record

    record["inside_range"] = True
    return "split", record


def build_partition(
    GkPolicy: GkSourcePolicyData,
    Tq_f,
    Tr_f,
    source: QuadSource,
    z_response: float,
    z_source_max: float,
) -> dict:
    """
    Partition [z_response, z_source_max] at the hand-over redshifts of all three factors of the
    integrand G_k(z, z') f(z' | q, r) / H(z')^2 (README section 6 of prompts/source-remediation/):

        factor   smooth representation above   oscillatory (Liouville-Green) below   breakpoint
        G        Gk_f.numeric_Gk               Gk_f.sin_amplitude, Gk_f.phase       GkPolicy.crossover_z (type "mixed";
                                                                                     "numeric" = smooth throughout,
                                                                                     "WKB" = oscillatory throughout)
        T_q      Tq_f.T, Tq_f.dT_dz (T = 1 above its grid)   Tq_f.M, dlnM_dz, omega, phase   Tq_f.crossover_z
        T_r      likewise                                     likewise                        Tr_f.crossover_z

    A transfer function's breakpoint is its *switch node*, `crossover_z`: the Liouville-Green
    row's first sample, the largest source-grid node strictly below its initialisation point
    z_init (ComputeTargets/handover.py). Both of its representations are stored there, and its
    numeric spline and the QuadSource spline of f continue HANDOVER_OVERLAP_NODES nodes below
    it, so each sub-interval is covered by the representation its regime selects, with no gap.

    Each sub-interval carries a regime (G_osc, q_osc, r_osc), and for every factor -- and for the
    QuadSource spline on an all-smooth sub-interval -- the representation it uses is checked to
    cover the sub-interval strictly (_check_region_covers). A representation that falls short
    raises, naming the factor, the sub-interval and the region. There is no clamp and no
    tolerance beyond MIN_SUBINTERVAL_LOG_WIDTH.

    :return: dict with "subintervals" (list of dicts, descending in z, each with z_max, z_min,
        regime, method and the two transfer-function objects) and "metadata" (the JSON-able
        record stored as metadata["partition"]).
    """
    Gk_f: GkSourceFunctions = GkPolicy.functions

    log_top = log(1.0 + z_source_max)
    log_bottom = log(1.0 + z_response)
    if log_top - log_bottom <= MIN_SUBINTERVAL_LOG_WIDTH:
        raise RuntimeError(
            f"compute_QuadSource_integral: empty integration range z_source_max={z_source_max:.5g}, z_response={z_response:.5g}"
        )

    # --- G ---------------------------------------------------------------------------------
    G_type = GkPolicy.type
    if G_type == "numeric":
        G_mode, G_record = "smooth", None
    elif G_type == "WKB":
        G_mode, G_record = "oscillatory", None
    elif G_type == "mixed":
        if GkPolicy.crossover_z is None:
            raise RuntimeError(
                f"compute_QuadSource_integral: GkSourcePolicyData (store_id={GkPolicy.store_id}) has type 'mixed' but no crossover_z"
            )
        G_mode, G_record = _factor_breakpoint(
            "G", float(GkPolicy.crossover_z), log_top, log_bottom
        )
    else:
        raise NotImplementedError(f"Gk {G_type} not implemented")

    # --- T_q, T_r --------------------------------------------------------------------------
    q_mode, q_record = _factor_breakpoint("Tq", Tq_f.crossover_z, log_top, log_bottom)
    r_mode, r_record = _factor_breakpoint("Tr", Tr_f.crossover_z, log_top, log_bottom)

    def log_break(mode, record):
        if mode == "oscillatory":
            return inf
        if mode == "smooth":
            return -inf
        return log(1.0 + record["z"])

    G_log_break = log_break(G_mode, G_record)
    q_log_break = log_break(q_mode, q_record)
    r_log_break = log_break(r_mode, r_record)

    # --- edges: the range ends plus every breakpoint strictly inside, descending, deduplicated
    # A breakpoint within MIN_SUBINTERVAL_LOG_WIDTH of the edge above it would open a sub-interval
    # too narrow to carry any of the integral (see that constant); it is merged into that edge and
    # recorded as skipped (audit B11), so that a reader of the stored metadata can tell a merged
    # hand-over from one that never happened.
    edges = [log_top]
    skipped = []
    for value, label in sorted(
        (
            (value, label)
            for value, label in (
                (G_log_break, "G"),
                (q_log_break, "Tq"),
                (r_log_break, "Tr"),
            )
            if log_bottom < value < log_top
        ),
        reverse=True,
    ):
        if edges[-1] - value > MIN_SUBINTERVAL_LOG_WIDTH:
            edges.append(value)
        else:
            skipped.append(
                {
                    "factor": label,
                    "z": exp(value) - 1.0,
                    "log_width": edges[-1] - value,
                    "reason": "hand-over within MIN_SUBINTERVAL_LOG_WIDTH of the sub-interval above it",
                }
            )
    # --- every factor's declared points inside its oscillatory range -----------------------
    # [19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]. Each
    # is an edge because the composed phase jumps there: T is re-matched at every declared point
    # (TkWKBIntegration), so its phi jumps by the change in delta_j, and adaptive_levin_sincos
    # assumes a smooth phase on its span. Prompt 19 measured Levin only on windows above a point,
    # so this is correct by construction, not by measurement; the extra work Levin does on a window
    # above a QCD discontinuity, up to 79 times a window below, is open. G's declared points in
    # z_source are edges too (handover prompt 23): G's phase in z_source is not smooth there --
    # the leading term's rate k/H jumps with H, and which piece of each source's object z_response
    # lies on changes. The points come from the cosmology's declaration: T's through each factor's
    # own pieces, G's through GkSourceFunctions.break_points.
    declared_points = []
    for label, functions, log_brk in (
        ("G", Gk_f, G_log_break),
        ("Tq", Tq_f, q_log_break),
        ("Tr", Tr_f, r_log_break),
    ):
        for u in getattr(functions, "break_points", ()):
            u = float(u)
            if log_bottom < u < min(log_top, log_brk):
                declared_points.append((u, label))
    for u in sorted({u for u, _ in declared_points}, reverse=True):
        nearest = min(abs(u - e) for e in edges + [log_bottom])
        if nearest <= MIN_SUBINTERVAL_LOG_WIDTH:
            # a declared point is never a grid node: the source grid keeps a quarter interval
            # either side of each one, so this cannot happen on the grid main.py builds
            raise RuntimeError(
                f"compute_QuadSource_integral: the declared point "
                f"log(1+z) = {u!r} (z = {exp(u) - 1.0:.10g}) lies within "
                f"MIN_SUBINTERVAL_LOG_WIDTH = {MIN_SUBINTERVAL_LOG_WIDTH:g} of a partition edge "
                f"(edges {edges!r}, response log(1+z) = {log_bottom!r}); it cannot be made an "
                f"edge of its own"
            )
        edges.append(u)
    edges = sorted(edges, reverse=True)

    if edges[-1] - log_bottom > MIN_SUBINTERVAL_LOG_WIDTH:
        edges.append(log_bottom)
    else:
        skipped.append(
            {
                "factor": None,
                "z": exp(edges[-1]) - 1.0,
                "log_width": edges[-1] - log_bottom,
                "reason": "lowest hand-over within MIN_SUBINTERVAL_LOG_WIDTH of z_response; snapped to it",
            }
        )
        edges[-1] = log_bottom

    source_region = source.numeric_region
    if source_region is None:
        raise RuntimeError(
            f"compute_QuadSource_integral: QuadSource (store_id={source.store_id}) has no numeric_region"
        )

    subintervals = []
    records = []
    for log_hi, log_lo in zip(edges[:-1], edges[1:]):
        z_hi = exp(log_hi) - 1.0
        z_lo = exp(log_lo) - 1.0

        # a factor is oscillatory on this sub-interval if the sub-interval lies below its breakpoint
        regime = (
            G_log_break >= log_hi - MIN_SUBINTERVAL_LOG_WIDTH,
            q_log_break >= log_hi - MIN_SUBINTERVAL_LOG_WIDTH,
            r_log_break >= log_hi - MIN_SUBINTERVAL_LOG_WIDTH,
        )
        G_osc, q_osc, r_osc = regime

        # Green's function: GkSourcePolicyData guarantees its regions cover the crossover with
        # clearance; the checks are strict.
        if G_osc:
            if (
                Gk_f.sin_amplitude is None
                or Gk_f.phase is None
                or Gk_f.WKB_region is None
            ):
                raise RuntimeError(
                    f"compute_QuadSource_integral: Green's function is oscillatory on z in ({z_hi:.5g}, {z_lo:.5g}) but has no WKB representation (type={G_type}, quality={GkPolicy.quality}, {_Gk_diagnostics(GkPolicy)})"
                )
            _check_region_covers("Gk WKB", Gk_f.WKB_region, log_hi, log_lo, z_hi, z_lo)
        else:
            if Gk_f.numeric_Gk is None or Gk_f.numeric_region is None:
                raise RuntimeError(
                    f"compute_QuadSource_integral: Green's function is smooth on z in ({z_hi:.5g}, {z_lo:.5g}) but has no numeric representation (type={G_type}, quality={GkPolicy.quality}, {_Gk_diagnostics(GkPolicy)})"
                )
            _check_region_covers(
                "Gk numeric", Gk_f.numeric_region, log_hi, log_lo, z_hi, z_lo
            )

        # transfer functions: partitioned at their switch nodes, and now checked as strictly as
        # G. Both representations are stored at the switch node and the numeric spline runs
        # HANDOVER_OVERLAP_NODES nodes past it, so coverage holds by construction.
        for label, functions, osc in (("Tq", Tq_f, q_osc), ("Tr", Tr_f, r_osc)):
            if osc:
                region_max, region_min = functions.WKB_region
                if log(1.0 + region_min) > log_lo + MIN_SUBINTERVAL_LOG_WIDTH:
                    raise RuntimeError(
                        f"compute_QuadSource_integral: z_response={z_response:.5g} (sub-interval bottom z={z_lo:.5g}) lies below the lowest Liouville-Green sample z={region_min:.5g} of {label} (WKB region = ({region_max:.5g}, {region_min:.5g}))"
                    )
                _check_region_covers(
                    f"Liouville-Green representation of {label} (switch node z={functions.crossover_z:.8g}, z_init={functions.z_init:.8g})",
                    functions.WKB_region,
                    log_hi,
                    log_lo,
                    z_hi,
                    z_lo,
                )
            else:
                # open above: T = 1 and dT/dz = 0 exactly above the numeric samples
                region_max, region_min = functions.numeric_region
                _check_region_covers(
                    f"numeric representation of {label} (switch node z={functions.crossover_z:.8g}, z_init={functions.z_init:.8g})",
                    (inf, region_min),
                    log_hi,
                    log_lo,
                    z_hi,
                    z_lo,
                )

        if not any(regime):
            # ordinary quadrature of the QuadSource spline of f, valid on source.numeric_region
            _check_region_covers(
                "QuadSource spline of f",
                source_region,
                log_hi,
                log_lo,
                z_hi,
                z_lo,
            )
            method = "quad"
        else:
            method = "Levin"

        # an oscillatory transfer function hands the sub-interval the one segment of its
        # representation that holds it (no declared point lies inside: each is an edge above)
        subintervals.append(
            {
                "z_max": z_hi,
                "z_min": z_lo,
                "log_width": log_hi - log_lo,
                "regime": regime,
                "method": method,
                "Tq": _segment_of(Tq_f, q_osc, log_hi, log_lo),
                "Tr": _segment_of(Tr_f, r_osc, log_hi, log_lo),
            }
        )
        records.append(
            {
                "z_max": z_hi,
                "z_min": z_lo,
                "regime": list(regime),
                "method": method,
            }
        )

    # where each transfer function hands over, and how well its two representations agree at
    # the switch node and the overlap nodes, where both are stored
    handover = {
        label: {
            "z_init": float(functions.z_init),
            "z_switch": float(functions.crossover_z),
            "handover_continuity": functions.handover_continuity,
        }
        for label, functions in (("Tq", Tq_f), ("Tr", Tr_f))
    }

    metadata = {
        "z_source_max": float(z_source_max),
        "z_response": float(z_response),
        "G_type": G_type,
        "breakpoints": [r for r in (G_record, q_record, r_record) if r is not None],
        # the transfer functions' breakpoints: their switch nodes (not z_init; see "handover")
        "crossover_z_q": Tq_f.crossover_z,
        "crossover_z_r": Tr_f.crossover_z,
        # persisted by GkSourcePolicyData, read here for the record only; not used (see the
        # "no quadrature gate lives in this module" comment at the top of this module)
        "Levin_z_unused": (
            get_z(GkPolicy.Levin_z) if GkPolicy.Levin_z is not None else None
        ),
        "min_subinterval_log_width": MIN_SUBINTERVAL_LOG_WIDTH,
        "skipped": skipped,
        # every factor's declared points made edges, as z (G's since handover prompt 23)
        "declared_points": [
            {"factor": label, "z": exp(u) - 1.0}
            for u, label in sorted(declared_points, reverse=True)
        ],
        "handover": handover,
        "subintervals": records,
    }

    return {"subintervals": subintervals, "metadata": metadata}


def _segment_of(functions, oscillatory: bool, log_hi: float, log_lo: float):
    """
    The representation of a transfer function a sub-interval uses: on an oscillatory one, the
    segment that holds it (``TkSourceFunctions.segment_for``; the object itself when it has one
    segment, or for a stand-in without segments); on a smooth one, the object, whose numeric
    accessors are read.
    """
    if oscillatory and hasattr(functions, "segment_for"):
        return functions.segment_for(log_hi, log_lo)
    return functions


def _check_region_covers(
    label: str,
    region,
    log_z_max: float,
    log_z_min: float,
    z_max: float,
    z_min: float,
) -> None:
    """
    Check that a factor's region of validity covers a sub-interval, comparing in the integration
    variable log(1+z') with MIN_SUBINTERVAL_LOG_WIDTH as the tolerance.

    This comparison must not be made in z. build_partition carries its edges in log(1+z) and
    recovers z for the quadrature by z = exp(log_z) - 1; at z ~ 5e14, log(1+z) ~ 32.3 exhausts the
    ~16 significant digits of a double, so the recoverable 1+z has a granularity of ~0.02 -- five
    orders of magnitude above DEFAULT_FLOAT_PRECISION. The information is gone in the log
    representation and no amount of expm1 care recovers it. Because the Green's-function region
    always ends exactly at z_response, the bottom of the lowest sub-interval always coincides with
    a region boundary, and an absolute tolerance in z therefore let the sign of the round-trip
    rounding decide whether the guard fired: 1372 of 3185 production work items raised
    (docs/source-remediation-verification.md section 5.1). Converting the region bounds
    z -> log(1+z) costs ~1 ulp of the log and does not amplify, so only that direction appears in
    the decision path below; this is the shape the Tq/Tr branch of build_partition already used.

    The error messages stay in z: they are for humans, and 5 significant figures is the right
    resolution there.

    Note this is a guard on an *equality-like* comparison. The same z_max/z_min are also passed on
    as quadrature limits, where the round trip is harmless -- 0.02 absolute at z = 5e14 is 4e-17
    relative -- so nothing about how those are computed should be "fixed" to match.
    """
    region_max_z, region_min_z = region

    # log(1+z) needs z > -1. The pipeline never goes below DEFAULT_ZEND = 0.1 and z_response >= 0,
    # so this is unreachable today, but the bounds arrive from the factor objects as plain floats.
    if region_min_z <= -1.0 or region_max_z <= -1.0:
        raise RuntimeError(
            f"compute_QuadSource_integral: the {label} region ({region_max_z:.5g}, {region_min_z:.5g}) contains a redshift z <= -1, which has no log(1+z) [domain={z_max:.5g}, {z_min:.5g}]"
        )

    if log_z_max > log(1.0 + region_max_z) + MIN_SUBINTERVAL_LOG_WIDTH:
        raise RuntimeError(
            f"compute_QuadSource_integral: sub-interval top z={z_max:.5g} is out-of-bounds for the {label} region ({region_max_z:.5g}, {region_min_z:.5g}) [domain={z_max:.5g}, {z_min:.5g}]"
        )
    if log_z_min < log(1.0 + region_min_z) - MIN_SUBINTERVAL_LOG_WIDTH:
        raise RuntimeError(
            f"compute_QuadSource_integral: sub-interval bottom z={z_min:.5g} is out-of-bounds for the {label} region ({region_max_z:.5g}, {region_min_z:.5g}) [domain={z_max:.5g}, {z_min:.5g}]"
        )


def _Gk_diagnostics(GkPolicy) -> str:
    """Best-effort description of the underlying GkSource for error messages."""
    proxy = getattr(GkPolicy, "_source_proxy", None)
    if proxy is None:
        return "GkSource unavailable"
    try:
        Gk: GkSource = proxy.get()
        return f"lowest numeric z={_extract_z(Gk._numeric_smallest_z)}, primary WKB largest z={_extract_z(Gk._primary_WKB_largest_z)}, z_crossover={_extract_z(GkPolicy.crossover_z)}, z_Levin={_extract_z(GkPolicy.Levin_z)}"
    except Exception as e:  # diagnostics only; never mask the original error
        return f"GkSource diagnostics unavailable ({type(e).__name__})"


# ------------------------------------------------------------------------------------------
# aggregation of per-sub-interval integration records


def _aggregate_IntegrationData(
    items: Sequence[IntegrationData],
) -> Optional[IntegrationData]:
    if len(items) == 0:
        return None
    evaluations = sum(item.RHS_evaluations for item in items)
    if evaluations > 0:
        mean_RHS_time = (
            sum(item.mean_RHS_time * item.RHS_evaluations for item in items)
            / evaluations
        )
    else:
        mean_RHS_time = 0.0
    return IntegrationData(
        compute_time=sum(item.compute_time for item in items),
        compute_steps=sum(item.compute_steps for item in items),
        mean_RHS_time=mean_RHS_time,
        max_RHS_time=max(item.max_RHS_time for item in items),
        min_RHS_time=min(item.min_RHS_time for item in items),
        RHS_evaluations=evaluations,
    )


def _aggregate_LevinData(items: Sequence[dict]) -> Optional[LevinData]:
    """
    Aggregate the adaptive_levin_sincos result dicts of every Levin call made for one integral:
    counters are summed, chebyshev_min_order is the minimum, max_depth the maximum.
    """
    if len(items) == 0:
        return None
    return LevinData(
        num_regions=sum(item["num_regions"] for item in items),
        evaluations=sum(item["evaluations"] for item in items),
        num_simple_regions=sum(item["num_simple_regions"] for item in items),
        num_SVD_errors=sum(item["num_SVD_errors"] for item in items),
        num_order_changes=sum(item["num_order_changes"] for item in items),
        chebyshev_min_order=min(item["chebyshev_min_order"] for item in items),
        max_depth=max(item["max_depth"] for item in items),
        elapsed=sum(item["elapsed"] for item in items),
    )


# ------------------------------------------------------------------------------------------
# the source time integral


def _check_bessel_order(label: str, phase_data: dict, nu: float) -> None:
    """
    The Levin branch of the analytic oracle uses the caller-supplied bessel_phase splines while
    _three_bessel_quad recomputes jv(nu + b, .) for itself; the two agree only if the splines
    were built at the same b that is passed as `b` (audit QI-1: "correct at HEAD but an
    unguarded invariant"). The order is checked numerically: the spline's own reconstruction
    J_nu = m sin(theta) is compared against scipy's J_nu, normalised by the local envelope m
    (which is never zero, unlike J itself). An order wrong by delta puts the phase out by
    delta*pi/2 -- 0.31 rad for delta = 0.2 -- so J moves by O(0.1) of the envelope, while the
    reconstruction's own error is at worst ~2e-12 of it and 2e-16 to 1e-14 at the two abscissae
    used below (see BESSEL_ORDER_CHECK_TOL).

    The return dict this reads is the one described in LiouvilleGreen/bessel_phase.py. Two things
    about it changed in prompts/transfer-remedial's prompt 05 and this docstring used to state
    both of them backwards. It does now carry a "nu" key, and it no longer carries "Q" at all --
    reading data["Q"] raises KeyError -- so the old justification for a numeric check ("bessel_phase()
    does not record its own order") is false. The numeric check is kept anyway and deliberately:
    replacing it with a direct comparison against phase_data["nu"] is a behaviour change (it would
    reject a differently constructed but numerically correct phase object, and accept one whose
    declared order disagreed with its own splines), and prompts/qsi-phase-groups' prompt 01, which
    corrected this text, is scoped to the phase assembly rather than to the guard. What the check
    actually tests is stronger than the label: it verifies that the supplied reconstruction *is*
    J_{nu}, not merely that something in the dict says so.
    """
    min_x = phase_data["min_x"]
    max_x = phase_data["max_x"]

    # Two abscissae just inside the oscillatory region, x ~ 2 nu to 5 nu: far apart in phase, so
    # that a wrong order cannot escape both by sitting at a node of the difference, but small
    # enough that the phase spline is at its most accurate (its error grows with x, and
    # production builds these splines out to x ~ 1e9). Deep inside the turning point, x << nu,
    # the check would lose its sensitivity instead: there J is exponentially small compared with
    # the envelope, so even a wrong order moves it by far less than the envelope.
    x_lo = min(max(1.01 * min_x, 2.0 * max(nu, 0.5)), max_x)
    for x_test in sorted({x_lo, min(2.5 * x_lo, max_x)}):
        envelope = phase_data["mod"](x_test)
        residual = abs(phase_data["bessel_j"](x_test) - jv(nu, x_test))
        if residual > BESSEL_ORDER_CHECK_TOL * envelope:
            raise RuntimeError(
                f"compute_QuadSource_integral: the supplied {label} phase spline does not appear to be "
                f"a Liouville-Green representation of the Bessel function of order nu={nu:.8g} required by "
                f"b={nu - (0.5 if label == 'Bessel_0pt5' else 2.5):.8g}: at x={x_test:.5g} the spline gives "
                f"J={phase_data['bessel_j'](x_test):.8g} against scipy's J_nu={jv(nu, x_test):.8g}, a "
                f"discrepancy of {residual / envelope:.3e} of the local envelope m={envelope:.5g} (tolerance "
                f"{BESSEL_ORDER_CHECK_TOL:.1e}). The Bessel phase splines must be built with the same b that "
                f"is passed to the source time integral (audit QI-1)"
            )


def evaluate_QuadSource_integral(
    model: BackgroundModel,
    k: wavenumber_exit_time,
    q: wavenumber_exit_time,
    r: wavenumber_exit_time,
    source: QuadSource,
    GkPolicy: GkSourcePolicyData,
    z_response: redshift,
    z_source_max: redshift,
    b: float,
    Bessel_0pt5: dict,
    Bessel_2pt5: dict,
    Tq_numeric,
    Tq_WKB,
    Tr_numeric,
    Tr_WKB,
    atol: float = DEFAULT_QUADRATURE_ATOL,
    rtol: float = DEFAULT_QUADRATURE_RTOL,
    Tk_functions_builder=TkSourceFunctions,
) -> dict:
    """
    The source time integral (spec 03 R28 with Q_s/a_0^2 stripped, audit section 3.1),

        total = (1 + z_response) int d log(1+z') G_k(z_response, z') f(z' | q, r) / H(z')^2

    over z' in [z_response, z_source_max], together with the analytic constant-w oracle
    `analytic_rad`. The range is partitioned at the hand-over redshifts of G, T_q and T_r
    (build_partition); an all-smooth sub-interval is integrated by scipy.quad of the QuadSource
    spline (numeric_quad_integral), every other sub-interval by one adaptive_levin_sincos call
    per phase group of ComputeTargets.phase_groups (phase_group_Levin_integral).

    This is the body of the Ray task compute_QuadSource_integral, callable directly (no Ray
    runtime needed) with the Bessel phase dicts rather than their proxies. Tk_functions_builder
    exists so that tests can substitute an exact two-region representation of T_k for
    TkSourceFunctions; production never passes it.
    """
    model_f: ModelFunctions = model.functions
    Gk_f: GkSourceFunctions = GkPolicy.functions

    with WallclockTimer() as timer:
        # the Bessel phase splines must have been built at this b (audit QI-1)
        _check_bessel_order("Bessel_0pt5", Bessel_0pt5, 0.5 + b)
        _check_bessel_order("Bessel_2pt5", Bessel_2pt5, 2.5 + b)

        # two-region (numeric + Liouville-Green) representations of the transfer functions
        Tq_f = Tk_functions_builder(model, q.k, Tq_numeric, Tq_WKB)
        Tr_f = Tk_functions_builder(model, r.k, Tr_numeric, Tr_WKB)

        # like with like: the Liouville-Green initialisation point z_init from the supplied Tk
        # objects against the z_init QuadSource recorded when it walked its region (its
        # crossover_z_q/crossover_z_r are numeric_z_init(), not switch nodes)
        for label, functions, recorded in (
            ("q", Tq_f, source.crossover_z_q),
            ("r", Tr_f, source.crossover_z_r),
        ):
            if recorded is not None and abs(
                functions.z_init - recorded
            ) > DEFAULT_FLOAT_PRECISION * max(1.0, abs(recorded)):
                raise RuntimeError(
                    f"compute_QuadSource_integral: Liouville-Green initialisation redshift z_init of T_{label} from the supplied Tk objects is z={functions.z_init:.8g}, but the QuadSource (store_id={source.store_id}) records z_init={recorded:.8g}"
                )

        z_resp = get_z(z_response)
        z_top = get_z(z_source_max)

        partition = build_partition(GkPolicy, Tq_f, Tr_f, source, z_resp, z_top)
        subintervals = partition["subintervals"]
        total_log_width = sum(item["log_width"] for item in subintervals)

        source_f = source.functions.source

        numeric_quad: float = 0.0
        numeric_quad_abserr: float = 0.0
        numeric_quad_converged: bool = True
        numeric_quad_items: List[IntegrationData] = []
        numeric_quad_records = []

        # every atol share passed, to numeric_quad_integral and to each phase-group Levin call,
        # in the integral's unscaled units; A_row below is summed from them
        atol_shares: List[float] = []

        WKB_Levin: float = 0.0
        WKB_Levin_abserr: float = 0.0
        WKB_Levin_converged: bool = True
        WKB_Levin_phase_limited: bool = False
        WKB_Levin_items: List[dict] = []
        WKB_Levin_records = []

        for item in subintervals:
            z_hi = item["z_max"]
            z_lo = item["z_min"]
            # each sub-interval gets a share of the row's atol by its length in log(1+z')
            # (prompts/levin-refactor prompt 05, audit C3). The shares sum to atol over every
            # sub-interval, numeric_quad's included, and are in the integral's unscaled units:
            # numeric_quad_integral and phase_group_Levin_integral multiply value and abserr by
            # (1 + z_response) after their calls. So the row's absolute bound, in the stored
            # units, is A_row = (1 + z_response) times the sum of the shares as passed
            # (atol_shares: atol_sub to numeric_quad_integral, atol_sub / n_groups to each
            # phase-group Levin call), at most (1 + z_response) * atol; DEFAULT_QUADRATURE_ATOL's
            # comment in config/defaults.py states it. This once matched
            # how adaptive_levin_sincos distributed atol over its own sub-regions; since
            # prompts/levin-phase-floor 06c it does not -- the driver holds one budget,
            # max(atol, rtol*|value|), for each call, met by the summed error of its regions.
            # The share here is this caller's own, across its calls, and rtol is still applied
            # per call, against each call's own value. What the row met is stored beside
            # total_converged (prompts/levin-phase-floor prompt 09): numeric_quad_converged,
            # True iff no numeric_quad sub-interval's quad returned a message, and
            # total_within_request, total_abserr <= max(rtol * |total|, A_row). See
            # QuadSourceIntegral.total_converged's docstring.
            atol_sub = atol * item["log_width"] / total_log_width

            if item["method"] == "quad":
                payload = numeric_quad_integral(
                    model,
                    k.k,
                    q.k,
                    r.k,
                    source,
                    GkPolicy,
                    z_response,
                    max_z=z_hi,
                    min_z=z_lo,
                    atol=atol_sub,
                    rtol=rtol,
                    source_f=source_f,
                )
                atol_shares.append(atol_sub)
                numeric_quad += payload["value"]
                numeric_quad_abserr += payload["abserr"]
                numeric_quad_converged = (
                    numeric_quad_converged and not payload["quad_message_returned"]
                )
                numeric_quad_items.append(payload["data"])
                numeric_quad_records.append(
                    {
                        "z_max": z_hi,
                        "z_min": z_lo,
                        "value": payload["value"],
                        "abserr": payload["abserr"],
                        # the message scipy's quad returned, or None
                        "quad_message": payload["quad_message"],
                    }
                )
            else:
                payload = phase_group_Levin_integral(
                    model,
                    k.k,
                    q.k,
                    r.k,
                    item["regime"],
                    Gk_f,
                    item["Tq"],
                    item["Tr"],
                    z_response,
                    max_z=z_hi,
                    min_z=z_lo,
                    atol=atol_sub,
                    rtol=rtol,
                )
                atol_shares.extend(payload["atol_shares"])
                WKB_Levin += payload["value"]
                WKB_Levin_abserr += payload["abserr"]
                WKB_Levin_converged = WKB_Levin_converged and payload["converged"]
                WKB_Levin_phase_limited = (
                    WKB_Levin_phase_limited or payload["phase_limited"]
                )
                WKB_Levin_items.extend(payload["Levin_results"])
                WKB_Levin_records.append(
                    {
                        "z_max": z_hi,
                        "z_min": z_lo,
                        "regime": list(item["regime"]),
                        "value": payload["value"],
                        "abserr": payload["abserr"],
                        "converged": payload["converged"],
                        "phase_limited": payload["phase_limited"],
                        "groups": payload["groups"],
                    }
                )

        # calculate analytic approximation for specified value of b using pre-supplied Bessel function splines
        analytic_data = analytic_integral(
            model,
            k.k,
            q.k,
            r.k,
            z_response,
            max_z=z_source_max,
            min_z=z_response,
            b=b,
            Bessel_0pt5=Bessel_0pt5,
            Bessel_2pt5=Bessel_2pt5,
            rtol=rtol,
            atol=atol,
        )

    # A bound on the error of "total" (audit B8/QI-11). Both contributions are absolute errors
    # already scaled by (1 + z_response) -- numeric_quad_integral and phase_group_Levin_integral
    # each scale their own "abserr" exactly as they scale their "value" -- so they are summed
    # directly, and linearly rather than in quadrature: neighbouring sub-intervals share the same
    # representation of every factor, so a representation error is a common drift and not
    # independent noise (the same reasoning as the three-Bessel machinery below).
    #
    # This is an absolute bound and must stay one: numeric_quad and WKB_Levin cancel by up to 5x
    # on the prompt-08 fixtures (logs/08-qsi-phase-group-integration.md observation 5), so a
    # relative error scaled by |total| would understate the error of a cancelling case.
    total_abserr = numeric_quad_abserr + WKB_Levin_abserr

    # The row's absolute bound in the stored units (prompts/levin-phase-floor prompt 09, gate G4
    # Q-A (a)): the shares as passed, summed (correctly rounded, by fsum), and scaled once by
    # (1 + z_response), as numeric_quad_integral and phase_group_Levin_integral scale their
    # values. The analytic route's tolerances are not in it: analytic_rad is not in total.
    A_row = (1.0 + z_resp) * fsum(atol_shares)
    total_within_request = total_abserr <= max(
        rtol * abs(numeric_quad + WKB_Levin), A_row
    )

    # The persisted columns keep their names, with these meanings since prompt 08:
    #   numeric_quad  -- sum over the all-smooth sub-intervals (scipy.quad of the QuadSource spline)
    #   WKB_Levin     -- sum over every sub-interval with at least one oscillatory factor
    #   total         -- numeric_quad + WKB_Levin
    #   total_abserr  -- the bound above
    #   total_converged -- the AND of the Levin calls' own "converged" flags, the phase-group
    #                    calls' (not the analytic calls'); see QuadSourceIntegral.total_converged
    #   numeric_quad_converged -- True iff no numeric_quad sub-interval's scipy quad returned a
    #                    message; True by construction with no numeric_quad sub-interval
    #                    (prompts/levin-phase-floor prompt 09)
    #   total_within_request -- total_abserr <= max(rtol * |total|, A_row), with A_row above,
    #                    recorded in metadata["A_row"] (prompt 09)
    #   total_phase_limited -- the Levin driver's flag, aggregated over every group of every
    #                    sub-interval
    #   b             -- the b these were computed at (audit B7): it fixes c_s, the Bessel orders
    #                    and the eta' weight of analytic_rad
    return {
        "total": numeric_quad + WKB_Levin,
        "total_abserr": total_abserr,
        "total_converged": WKB_Levin_converged,
        "numeric_quad_converged": numeric_quad_converged,
        "total_within_request": total_within_request,
        "total_phase_limited": WKB_Levin_phase_limited,
        "b": b,
        "numeric_quad": numeric_quad,
        "WKB_Levin": WKB_Levin,
        "GkPolicy_serial": GkPolicy.store_id,
        "source_serial": source.store_id,
        "numeric_quad_data": _aggregate_IntegrationData(numeric_quad_items),
        "WKB_Levin_data": _aggregate_LevinData(WKB_Levin_items),
        "WKB_phase_spline_chunks": (
            getattr(Gk_f.phase, "num_chunks", None) if Gk_f.phase is not None else None
        ),
        "eta_source_max": model_f.tau(z_top),
        "eta_response": model_f.tau(z_resp),
        "analytic_rad": analytic_data["value"],
        "compute_time": timer.elapsed,
        "analytic_compute_time": analytic_data["elapsed"],
        # Error bounds: the Levin sub-intervals' abserr (summed linearly across groups and
        # sub-intervals) and the quad sub-intervals' scipy error estimates. Their sum is the
        # top-level "total_abserr" above; the per-part and per-sub-interval detail stays here.
        "metadata": {
            "analytic": {
                **analytic_data["metadata"],
                "abserr": analytic_data["abserr"],
                "converged": analytic_data["converged"],
            },
            "numeric_quad": {
                "abserr": numeric_quad_abserr,
                "subintervals": numeric_quad_records,
            },
            "WKB_Levin": {
                "abserr": WKB_Levin_abserr,
                "converged": WKB_Levin_converged,
                "phase_limited": WKB_Levin_phase_limited,
                "theta_deriv_supplied": LEVIN_USE_THETA_DERIV,
                "subintervals": WKB_Levin_records,
            },
            "partition": partition["metadata"],
            # the row's absolute bound in the stored units, against which total_within_request
            # tests total_abserr
            "A_row": A_row,
        },
    }


@ray.remote
def compute_QuadSource_integral(
    model_proxy: ModelProxy,
    k: wavenumber_exit_time,
    q: wavenumber_exit_time,
    r: wavenumber_exit_time,
    source: QuadSource,
    GkPolicy: GkSourcePolicyData,
    z_response: redshift,
    z_source_max: redshift,
    b: float,
    Bessel_0pt5: BesselPhaseProxy,
    Bessel_2pt5: BesselPhaseProxy,
    Tq_numeric,
    Tq_WKB,
    Tr_numeric,
    Tr_WKB,
    atol: float = DEFAULT_QUADRATURE_ATOL,
    rtol: float = DEFAULT_QUADRATURE_RTOL,
) -> dict:
    # we are entitled to assume that the GkSource embedded in GkPolicy and source are evaluated at the same z_response
    # also that source and Gk have z_samples at least as far back as z_source_max
    model: BackgroundModel = model_proxy.get()

    return evaluate_QuadSource_integral(
        model,
        k,
        q,
        r,
        source,
        GkPolicy,
        z_response,
        z_source_max,
        b,
        Bessel_0pt5.get(),
        Bessel_2pt5.get(),
        Tq_numeric,
        Tq_WKB,
        Tr_numeric,
        Tr_WKB,
        atol=atol,
        rtol=rtol,
    )


def phase_group_Levin_integral(
    model: BackgroundModel,
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    regime: Tuple[bool, bool, bool],
    Gk_f: GkSourceFunctions,
    Tq_f,
    Tr_f,
    z_response: redshift,
    max_z: float,
    min_z: float,
    atol: float,
    rtol: float,
) -> dict:
    """
    (1 + z_response) int_{log(1+min_z)}^{log(1+max_z)} G f / H^2 d log(1+z') over one sub-interval
    on which at least one factor is oscillatory, as one adaptive_levin_sincos call per phase
    group of build_phase_groups(regime, ...). Group values and error estimates are summed
    linearly (the groups share a phase construction, so an inaccurate phase produces a common
    drift, not independent noise -- the same reasoning as _three_bessel_Levin below).

    atol is the absolute tolerance for this sub-interval, in the integral's unscaled units; each
    group receives atol / n_groups, so the groups' shares sum to atol. rtol is passed to every
    group unchanged (a relative tolerance has no additive share). A group's request is the larger
    of its share and rtol times its own unscaled value, so the groups' errors are not bounded by
    atol alone; and the returned "abserr", like "value", is scaled by (1 + z_response). See
    QuadSourceIntegral.total_converged and QuadSourceIntegral.total_within_request for what a
    row meets.

    :param Tq_f, Tr_f: TkSourceFunctions-protocol objects whose numeric accessors are read if
        the factor is smooth in `regime`, WKB accessors if not. build_partition has checked that
        the representation each regime selects covers the sub-interval; nothing is clamped
    :return: dict with "value", "abserr", "converged" (the AND over its groups' calls, each
        against atol / n_groups and the full rtol; it enters the row's total_converged),
        "phase_limited", "groups" (per-group metadata, values scaled by (1 + z_response) like
        "value"), "Levin_results" (the raw driver result dicts, for aggregation into LevinData)
        and "atol_shares" (the atol passed to each group's call, in the integral's unscaled
        units, which evaluate_QuadSource_integral sums into the row's A_row)
    """
    model_f: ModelFunctions = model.functions
    z_resp = get_z(z_response)

    groups = build_phase_groups(
        regime,
        Gk=Gk_f if regime[0] else Gk_f.numeric_Gk,
        Tq=Tq_f,
        Tr=Tr_f,
        model_functions=model_f,
        w_background=model_f.wBackground,
    )

    x_span = (log(1.0 + min_z), log(1.0 + max_z))
    atol_group = atol / len(groups)
    regime_label = "".join(name for name, flag in zip(("G", "q", "r"), regime) if flag)

    results = []
    atol_shares = []
    for group in groups:
        atol_shares.append(atol_group)
        data = adaptive_levin_sincos(
            x_span,
            [group.f_sin, group.f_cos],
            theta=group.levin_theta(include_deriv=LEVIN_USE_THETA_DERIV),
            atol=atol_group,
            rtol=rtol,
            chebyshev_order=CHEBYSHEV_ORDER,
            notify_label=f"k={k.k_inv_Mpc:.3g}/Mpc, q={q.k_inv_Mpc:.3g}/Mpc, r={r.k_inv_Mpc:.3g}/Mpc @ z_response={z_resp:.5g}, z in ({max_z:.5g}, {min_z:.5g}), regime {regime_label}, group {group.label}",
            # where the integrand's pieces join (prompt 08 section 1.2; see _phase_group_knots)
            knots=_phase_group_knots(x_span, regime, group.signs, Gk_f, Tq_f, Tr_f),
        )
        results.append((group, data))

    scale = 1.0 + z_resp
    value = scale * sum(data["value"] for _, data in results)
    # abserr is an absolute error, so it scales linearly under the same rescaling as "value"
    abserr = scale * sum(data["abserr"] for _, data in results)

    return {
        "value": value,
        "abserr": abserr,
        "converged": all(data["converged"] for _, data in results),
        "phase_limited": any(data["phase_limited"] for _, data in results),
        "groups": [
            {
                "label": group.label,
                "value": scale * data["value"],
                "abserr": scale * data["abserr"],
                "converged": data["converged"],
                "phase_limited": data["phase_limited"],
                "regions": data["num_regions"],
                "simple_regions": data["num_simple_regions"],
                "evaluations": data["evaluations"],
                "elapsed": data["elapsed"],
                # the integrator's stationary-point guard (prompts/levin-phase-floor/
                # 07-stationary-point-guard.md section 1.6): points located, window pieces
                # returned, leaves found guarded, and guarded leaves re-solved at depth_max
                "stationary_points": len(data["stationary_points"]),
                "window_pieces": data["num_window_pieces"],
                "guarded_regions": data["num_guarded_regions"],
                "guard_at_depth_max": data["num_guard_at_depth_max"],
            }
            for group, data in results
        ],
        "Levin_results": [data for _, data in results],
        "atol_shares": atol_shares,
    }


def _three_bessel_integrals(
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    min_eta: float,
    max_eta: float,
    b: float,
    phase_data: dict,
    nu_type: str,
    atol: float,
    rtol: float,
):
    if nu_type not in ["0pt5", "2pt5"]:
        raise RuntimeError('phase_data should be "0pt5" or "2pt5"')

    assert min_eta <= max_eta

    cs = sqrt((1.0 - b) / (1.0 + b) / 3.0)

    phase_data_Gk = phase_data["0pt5"]
    phase_data_Tk = phase_data[nu_type]

    min_x_Gk = phase_data_Gk["min_x"]
    min_x_Tk = phase_data_Tk["min_x"]

    # the nu = 0.5 Bessel function will have min_x nearly zero, and in principle we can use it for almost any values
    # of eta. But this doesn't actually produce good results, probably because of cancellations between the different
    # phases in the 4 sin/cos integrals that are needed. In this region, we are better using ordinary numerical quadrature.
    x_cut = max(min_x_Gk, min_x_Tk, 0.5)

    min_k_mode = min(k.k, q.k, r.k)

    eta_cut = x_cut / min_k_mode / cs

    if eta_cut / min_eta <= 1.0 + DEFAULT_FLOAT_PRECISION:
        Levin = _three_bessel_Levin(
            k,
            q,
            r,
            min_eta=min_eta,
            max_eta=max_eta,
            b=b,
            phase_data_Gk=phase_data_Gk,
            phase_data_Tk=phase_data_Tk,
            x_cut=x_cut,
            atol=atol,
            rtol=rtol,
        )
        value = Levin["value"]
        abserr = Levin["abserr"]
        converged = Levin["converged"]
        return {
            "J": value[0],
            "Y": value[1],
            "J_abserr": abserr[0],
            "Y_abserr": abserr[1],
            "J_converged": converged[0],
            "Y_converged": converged[1],
            "metadata": Levin["metadata"] | {"compute_time": Levin["compute_time"]},
        }

    if eta_cut / max_eta >= 1.0 - DEFAULT_FLOAT_PRECISION:
        quad = _three_bessel_quad(
            k,
            q,
            r,
            min_eta=min_eta,
            max_eta=max_eta,
            b=b,
            nu_type=nu_type,
            atol=atol,
            rtol=rtol,
        )
        value = quad["value"]
        abserr = quad["abserr"]
        converged = quad["converged"]
        return {
            "J": value[0],
            "Y": value[1],
            "J_abserr": abserr[0],
            "Y_abserr": abserr[1],
            "J_converged": converged[0],
            "Y_converged": converged[1],
            "metadata": quad["metadata"] | {"compute_time": quad["compute_time"]},
        }

    # otherwise, eta_cut calls between min_eta and max_eta

    quad = _three_bessel_quad(
        k,
        q,
        r,
        min_eta=min_eta,
        max_eta=eta_cut,
        b=b,
        nu_type=nu_type,
        atol=atol,
        rtol=rtol,
    )
    Levin = _three_bessel_Levin(
        k,
        q,
        r,
        min_eta=eta_cut,
        max_eta=max_eta,
        b=b,
        phase_data_Gk=phase_data_Gk,
        phase_data_Tk=phase_data_Tk,
        x_cut=x_cut,
        atol=atol,
        rtol=rtol,
    )
    quad_value = quad["value"]
    Levin_value = Levin["value"]
    quad_abserr = quad["abserr"]
    Levin_abserr = Levin["abserr"]
    return {
        "J": quad_value[0] + Levin_value[0],
        "Y": quad_value[1] + Levin_value[1],
        "J_abserr": quad_abserr[0] + Levin_abserr[0],
        "Y_abserr": quad_abserr[1] + Levin_abserr[1],
        "J_converged": quad["converged"][0] and Levin["converged"][0],
        "Y_converged": quad["converged"][1] and Levin["converged"][1],
        "metadata": {
            "quad": quad["metadata"],
            "Levin": Levin["metadata"],
            "compute_time": quad["compute_time"] + Levin["compute_time"],
        },
    }


def _three_bessel_Levin(
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    min_eta: float,
    max_eta: float,
    b: float,
    phase_data_Gk,
    phase_data_Tk,
    x_cut: float,
    atol: float,
    rtol: float,
):
    assert min_eta <= max_eta

    start = time.perf_counter()

    cs = sqrt((1.0 - b) / (1.0 + b) / 3.0)
    x_span = (log(min_eta), log(max_eta))

    min_k_mode = min(k.k, q.k, r.k)
    if min_k_mode * min_eta * cs < (1.0 - DEFAULT_FLOAT_PRECISION) * x_cut:
        raise RuntimeError(
            f"!! three_bessel_Levin: ERROR: smallest required x is smaller than x_cut (smallest x={min_k_mode * min_eta * cs:.5g}, x_cut={x_cut:.5g}, min_eta={min_eta:.5g}, min_k_mode={min_k_mode:.5g}, cs={cs:.5g}, coeff={min_k_mode*cs:.5g}, x_cut/coeff={x_cut/(min_k_mode*cs):.5g})"
        )

    phase_Gk = phase_data_Gk["phase"]
    mod_Gk = phase_data_Gk["mod"]

    phase_Tk = phase_data_Tk["phase"]
    mod_Tk = phase_data_Tk["mod"]

    def Levin_f(log_eta: float):
        eta = exp(log_eta)

        x1 = k.k * eta
        x2 = q.k * cs * eta
        x3 = r.k * cs * eta

        A = pow(eta, 1.5 - b)
        B = mod_Gk(x1) * mod_Tk(x2) * mod_Tk(x3)

        return A * B

    # The four sum-and-difference phase groups, with signs (+,+,+), (+,+,-), (+,-,+), (+,-,-) on
    # (theta_Gk(k eta), theta_Tk(q cs eta), theta_Tk(r cs eta)). Each is used by one J call (the
    # sin component) and one Y call (the cos component), so these four objects serve all eight
    # adaptive_levin_sincos calls below.
    #
    # Until prompts/qsi-phase-groups' prompt 01 each group was assembled twice over by summation,
    # once from three raw_theta values and once from three theta_mod_2pi values, and was handed to
    # the driver with neither a theta_deriv nor a theta_abserr. Three things were wrong with that.
    # (i) Each raw_theta is a double of size ~m eta carrying an absolute error ~eps m eta, and
    # those errors do not cancel with the group's signs, so a group whose own phase is small --
    # the near-resonant case this four-group decomposition exists to handle -- came back with the
    # absolute error of its *largest* constituent. BesselPhaseGroup instead holds the group as
    # K eta + C + R(eta) with K = k + e_q q cs + e_r r cs and C the signed sum of the zero-points,
    # both formed once, before any multiplication by eta. (ii) The signed sum of three values in
    # (-pi, pi] is not the bounded angle of the sum; the group takes atan2 of a split (sin, cos)
    # pair instead. (iii) Without theta_deriv the driver obtains theta' by spectral differentiation
    # of the raw phase, whose absolute resolution is ~eps theta, and sizes its subdivision from
    # that (AdaptiveLevin/levin_quadrature.py:1038, :1090); without theta_abserr the reported
    # abserr cannot see the phase construction's own error at all (:2360). The sibling module
    # LiouvilleGreen/three_bessel_integrals.py, which owns this class, measured the group phase
    # error fall from 2.86e-5 rad to 1.42e-13 at exact resonance and the group log-derivative from
    # 3.05e-5 to 1.00e-12 (prompts/transfer-remedial/logs/07-bessel-phase-groups.md); the same
    # measurement at this call site's own orders and coefficients is in
    # ComputeTargets/tests/test_quadsource_integral.py's TestThreeBesselPhaseGroups.
    #
    # Note that "theta_mod_2pi" changes representative here: the route this replaced returned a
    # signed sum of three values in (-pi, pi], which lies in (-3 pi, 3 pi], while the group returns
    # atan2 of its split pair, which lies in (-pi, pi]. Both are valid and the change is invisible
    # downstream, because every consumer takes only sin/cos of it (levin_quadrature.py:1103-1105,
    # :1120-1121).
    #
    # ComputeTargets/phase_groups.py, used by phase_group_Levin_integral above, is a different
    # object and is deliberately not used here: it composes *cosmological* phase_spline objects
    # over log(1+z), which have no analytic leading term to split off, so summing their raw phases
    # is the correct construction there. The Bessel leading term x is what makes this split
    # possible.
    group_phases = (phase_Gk, phase_Tk, phase_Tk)
    group_coefficients = (k.k, q.k * cs, r.k * cs)

    group1 = BesselPhaseGroup(group_phases, group_coefficients, (1.0, 1.0, 1.0))
    group2 = BesselPhaseGroup(group_phases, group_coefficients, (1.0, 1.0, -1.0))
    group3 = BesselPhaseGroup(group_phases, group_coefficients, (1.0, -1.0, 1.0))
    group4 = BesselPhaseGroup(group_phases, group_coefficients, (1.0, -1.0, -1.0))

    # Where the integrand's pieces join (prompts/levin-phase-floor/08 section 1.2; see
    # _three_bessel_knots): the Bessel phases at the groups' coefficients and the moduli Levin_f
    # evaluates, the same objects for all eight calls, whichever component carries the amplitude
    # (f[0] on the J calls, f[1] on the Y calls).
    knots = _three_bessel_knots(
        x_span,
        (
            (phase_Gk, group_coefficients[0]),
            (phase_Tk, group_coefficients[1]),
            (phase_Tk, group_coefficients[2]),
            (mod_Gk, k.k),
            (mod_Tk, q.k * cs),
            (mod_Tk, r.k * cs),
        ),
    )

    J1_data = adaptive_levin_sincos(
        x_span,
        f=[Levin_f, lambda x: 0.0],
        theta=group1.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic J1",
    )
    Y1_data = adaptive_levin_sincos(
        x_span,
        f=[lambda x: 0.0, lambda x: -Levin_f(x)],
        theta=group1.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic Y1",
    )

    J2_data = adaptive_levin_sincos(
        x_span,
        f=[Levin_f, lambda x: 0.0],
        theta=group2.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic J2",
    )
    Y2_data = adaptive_levin_sincos(
        x_span,
        f=[lambda x: 0.0, lambda x: -Levin_f(x)],
        theta=group2.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic Y2",
    )

    J3_data = adaptive_levin_sincos(
        x_span,
        f=[Levin_f, lambda x: 0.0],
        theta=group3.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic J3",
    )
    Y3_data = adaptive_levin_sincos(
        x_span,
        f=[lambda x: 0.0, lambda x: -Levin_f(x)],
        theta=group3.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic Y3",
    )

    J4_data = adaptive_levin_sincos(
        x_span,
        f=[Levin_f, lambda x: 0.0],
        theta=group4.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic J4",
    )
    Y4_data = adaptive_levin_sincos(
        x_span,
        f=[lambda x: 0.0, lambda x: -Levin_f(x)],
        theta=group4.levin_theta(),
        atol=atol,
        rtol=rtol,
        chebyshev_order=CHEBYSHEV_ORDER,
        knots=knots,
        notify_label="analytic Y4",
    )

    J1_value = J1_data["value"]
    J2_value = J2_data["value"]
    J3_value = J3_data["value"]
    J4_value = J4_data["value"]

    Y1_value = Y1_data["value"]
    Y2_value = Y2_data["value"]
    Y3_value = Y3_data["value"]
    Y4_value = Y4_data["value"]

    norm_factor = 1.0 / 4.0
    J = norm_factor * (-J1_value + J2_value + J3_value - J4_value)
    Y = norm_factor * (-Y1_value + Y2_value + Y3_value - Y4_value)

    J_blocks = [J1_data, J2_data, J3_data, J4_data]
    Y_blocks = [Y1_data, Y2_data, Y3_data, Y4_data]

    # combined linearly, not in quadrature, for the same reason as three_bessel_integrals.py's
    # BesselIntegralResult (prompts/levin-refactor's prompt 09): the four groups share a phase
    # construction, so an inaccurate phase produces a common drift, not independent noise. Every
    # combination coefficient here has magnitude 1, so |coefficient| is elided.
    J_abserr = norm_factor * sum(item["abserr"] for item in J_blocks)
    Y_abserr = norm_factor * sum(item["abserr"] for item in Y_blocks)
    J_converged = all(item["converged"] for item in J_blocks)
    Y_converged = all(item["converged"] for item in Y_blocks)
    J_phase_limited = any(item["phase_limited"] for item in J_blocks)
    Y_phase_limited = any(item["phase_limited"] for item in Y_blocks)

    data_blocks = {
        "J1_data": J1_data,
        "J2_data": J2_data,
        "J3_data": J3_data,
        "J4_data": J4_data,
        "Y1_data": Y1_data,
        "Y2_data": Y2_data,
        "Y3_data": Y3_data,
        "Y4_data": Y4_data,
    }
    metadata = {
        key: {
            "elapsed": item["elapsed"],
            "regions": len(item["regions"]),
            "abserr": item["abserr"],
            "converged": item["converged"],
            "phase_limited": item["phase_limited"],
            # the integrator's stationary-point guard (prompts/levin-phase-floor/
            # 07-stationary-point-guard.md section 1.6), as in phase_group_Levin_integral's
            # group records
            "stationary_points": len(item["stationary_points"]),
            "window_pieces": item["num_window_pieces"],
            "guarded_regions": item["num_guarded_regions"],
            "guard_at_depth_max": item["num_guard_at_depth_max"],
        }
        for key, item in data_blocks.items()
    }

    stop = time.perf_counter()

    return {
        "value": [J, Y],
        "abserr": [J_abserr, Y_abserr],
        "converged": [J_converged, Y_converged],
        "phase_limited": [J_phase_limited, Y_phase_limited],
        "compute_time": stop - start,
        "metadata": metadata,
    }


def _three_bessel_quad(
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    min_eta: float,
    max_eta: float,
    b: float,
    nu_type: str,
    atol: float,
    rtol: float,
):
    assert min_eta <= max_eta

    cs = sqrt((1.0 - b) / (1.0 + b) / 3.0)
    log_min_eta = log(min_eta)
    log_max_eta = log(max_eta)

    nu_types = {"0pt5": 0.5, "2pt5": 2.5}
    nu = nu_types[nu_type]

    def J_integrand(log_eta):
        eta = exp(log_eta)

        x1 = k.k * eta
        x2 = q.k * cs * eta
        x3 = r.k * cs * eta

        A = pow(eta, 1.5 - b)
        B = jv(0.5 + b, x1) * jv(nu + b, x2) * jv(nu + b, x3)

        return A * B

    def Y_integrand(log_eta):
        eta = exp(log_eta)

        x1 = k.k * eta
        x2 = q.k * cs * eta
        x3 = r.k * cs * eta

        A = pow(eta, 1.5 - b)
        B = yv(0.5 + b, x1) * jv(nu + b, x2) * jv(nu + b, x3)

        return A * B

    data = simple_quadrature(
        [J_integrand, Y_integrand],
        a=log_min_eta,
        b=log_max_eta,
        atol=atol,
        rtol=rtol,
        label=f"three_bessel_quad for  k={k.k_inv_Mpc:.5g}/Mpc (store_id={k.store_id}), q={q.k_inv_Mpc:.5g}/Mpc (store_id={q.store_id}), r={r.k_inv_Mpc:.5g}/Mpc (store_id={r.store_id})",
        method="quad",
    )

    J_value, Y_value = data["value"]
    J_abserr, Y_abserr = data["abserr"]

    return {
        "value": data["value"],
        "abserr": data["abserr"],
        "converged": [
            J_abserr <= max(atol, rtol * abs(J_value)),
            Y_abserr <= max(atol, rtol * abs(Y_value)),
        ],
        "compute_time": data["data"].compute_time,
        "metadata": {},
    }


def analytic_integral(
    model: BackgroundModel,
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    z_response: redshift,
    max_z: redshift,
    min_z: redshift,
    b: float,
    Bessel_0pt5,
    Bessel_2pt5,
    rtol: float,
    atol: float,
):
    start = time.perf_counter()

    functions: ModelFunctions = model.functions
    min_eta: float = functions.tau(max_z.z)
    max_eta: float = functions.tau(min_z.z)

    eta_response: float = functions.tau(z_response.z)

    cs_sq = (1.0 - b) / (1.0 + b) / 3.0

    # atol and rtol are the caller's -- i.e. the QuadSourceIntegral row's own atol_serial and
    # rtol_serial. They used to be dead arguments here, with 1e-21 / 1e-8 hardwired on both
    # calls, so the stored tolerance columns did not describe analytic_rad (audit B6/QI-9). The
    # pipeline supplies DEFAULT_QUADRATURE_ATOL and DEFAULT_QUADRATURE_RTOL (config/defaults.py).
    # When that log was written they were 1e-25 and 1e-8, so the absolute tolerance was then 1e4
    # tighter than the retired literal 1e-21; neither constant has that value now, and the 1e4 is
    # a statement about that measurement only. Measured effect on analytic_rad and on runtime:
    # prompts/source-remediation/logs/09-qsi-errors-schema-tolerances.md.
    data0pt5 = _three_bessel_integrals(
        k,
        q,
        r,
        min_eta=min_eta,
        max_eta=max_eta,
        b=b,
        phase_data={"0pt5": Bessel_0pt5},
        nu_type="0pt5",
        atol=atol,
        rtol=rtol,
    )
    data2pt5 = _three_bessel_integrals(
        k,
        q,
        r,
        min_eta=min_eta,
        max_eta=max_eta,
        b=b,
        phase_data={"0pt5": Bessel_0pt5, "2pt5": Bessel_2pt5},
        nu_type="2pt5",
        atol=atol,
        rtol=rtol,
    )

    metadata = {
        "0pt5": data0pt5["metadata"],
        "2pt5": data2pt5["metadata"],
    }

    A = (2.0 + b) / (1.0 + b)

    Y_factor = data0pt5["J"] + A * data2pt5["J"]
    J_factor = data0pt5["Y"] + A * data2pt5["Y"]

    # combined linearly, not in quadrature, for the same reason as everywhere else in this file's
    # three-Bessel machinery (prompts/levin-refactor's prompt 09): a common phase-spline drift, not
    # independent noise
    Y_factor_abserr = data0pt5["J_abserr"] + abs(A) * data2pt5["J_abserr"]
    J_factor_abserr = data0pt5["Y_abserr"] + abs(A) * data2pt5["Y_abserr"]
    converged = (
        data0pt5["J_converged"]
        and data0pt5["Y_converged"]
        and data2pt5["J_converged"]
        and data2pt5["Y_converged"]
    )

    B = pi / 2.0
    C = pow(2.0, 3.0 + 2.0 * b) / (3.0 + 2.0 * b) / (2.0 + b)
    D = gamma(2.5 + b) * gamma(2.5 + b)
    E = pow(q.k * r.k * cs_sq * eta_response, -0.5 - b)

    F = -B * C * D * E
    x = k.k * eta_response

    Y_bessel = yv(0.5 + b, x)
    J_bessel = jv(0.5 + b, x)

    value = F * (Y_bessel * Y_factor - J_bessel * J_factor)
    abserr = abs(F) * (
        abs(Y_bessel) * Y_factor_abserr + abs(J_bessel) * J_factor_abserr
    )

    stop = time.perf_counter()

    return {
        "value": value,
        "abserr": abserr,
        "converged": converged,
        "elapsed": stop - start,
        "metadata": metadata,
    }


def _extract_z(z: Union[type(None), redshift, float]) -> str:
    if z is None:
        return "(not set)"

    if isinstance(z, redshift):
        return f"{z.z:.5g}"

    if isinstance(z, float):
        return f"{z:.5g}"

    return f"{float(z):..5g}"


def numeric_quad_integral(
    model: BackgroundModel,
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    source: QuadSource,
    GkPolicy: GkSourcePolicyData,
    z_response: redshift,
    max_z: float,
    min_z: float,
    atol: float,
    rtol: float,
    source_f: Optional[Callable] = None,
) -> dict:
    """
    (1 + z_response) int_{log(1+min_z)}^{log(1+max_z)} G f / H^2 d log(1+z') by scipy.quad, on a
    sub-interval where every factor is smooth: G from Gk_f.numeric_Gk and f from the QuadSource
    dense-output spline (or `source_f`, a callable f(log(1+z'), z_is_log=True) standing in for it). The measure is spec 03 R28 /
    spec 04 R1 (audit QI-2): d log(1+z') supplies the 1/(1+z'), the post-multiplication the (1+z).

    atol is this sub-interval's share of the row's atol, in the integral's unscaled units, and
    rtol the row's; both are passed to quad unchanged, and the scaling by (1 + z_response) comes
    after the call. quad returns no convergence flag: what it reports is its message, kept since
    prompts/levin-phase-floor prompt 09 (Quadrature.simple_quadrature._quadrature_quad_impl).

    :return: dict with "value", "abserr" (scipy's estimate, scaled like "value"), "data" (an
        IntegrationData record), "quad_message" (the text of the message quad returned, or
        None) and "quad_message_returned" (True iff it returned one). The row's
        numeric_quad_converged is the AND of "not quad_message_returned" over its numeric_quad
        sub-intervals
    """
    Gk_f: GkSourceFunctions = GkPolicy.functions
    model_f: ModelFunctions = model.functions

    if source_f is None:
        source_f = source.functions.source

    if GkPolicy.type not in ["numeric", "mixed"]:
        raise RuntimeError(
            f'compute_QuadSource_integral: attempting to evaluate numerical quadrature, but Gk object is not of "numeric" or "mixed" type [domain={max_z:.5g}, {min_z:.5g}]'
        )

    if Gk_f.numeric_Gk is None:
        raise RuntimeError(
            f"compute_QuadSource_integral: attempting to evaluate numerical quadrature, but Gk_f.numeric_Gk is absent (type={GkPolicy.type}, quality={GkPolicy.quality}, {_Gk_diagnostics(GkPolicy)}) [domain={max_z:.5g}, {min_z:.5g}]"
        )

    if Gk_f.numeric_region is None:
        raise RuntimeError(
            f"compute_QuadSource_integral: attempting to evaluate numerical quadrature, but Gk_f.numeric_region is absent (type={GkPolicy.type}, quality={GkPolicy.quality}, {_Gk_diagnostics(GkPolicy)}) [domain={max_z:.5g}, {min_z:.5g}]"
        )

    log_min_z = log(1.0 + min_z)
    log_max_z = log(1.0 + max_z)

    # This duplicates the "Gk numeric" check build_partition already made on the same region over
    # the same sub-interval (_check_region_covers), and it must be made in the same variable, for
    # the same reason: min_z and max_z reach here as exp(log_z) - 1 (build_partition:439-440), and
    # at z ~ 5e14 that round trip moves z by ~1e7 times DEFAULT_FLOAT_PRECISION. Comparing in z
    # with an absolute tolerance let the sign of the rounding decide whether the guard fired, and
    # because the Green's-function numeric region ends exactly at z_response the bottom of the
    # lowest sub-interval always coincides with the region boundary. build_partition raised first
    # and masked this copy: with that guard corrected, 771 of 3185 production work items raised
    # here instead (prompts/source-remediation/logs/13-region-guard-tolerance.md). Recovering
    # log(1+z) from the round-tripped z costs ~1 ulp of the log and is safe; it is only the other
    # direction, log(1+z) -> z, that is lossy at large z.
    region_max_z, region_min_z = Gk_f.numeric_region
    if region_min_z <= -1.0 or region_max_z <= -1.0:
        raise RuntimeError(
            f"compute_QuadSource_integral: attempting to evaluate numerical quadrature, but the region ({region_max_z:.5g}, {region_min_z:.5g}) where a numerical solution is available contains a redshift z <= -1, which has no log(1+z) [domain={max_z:.5g}, {min_z:.5g}]"
        )
    if log_max_z > log(1.0 + region_max_z) + MIN_SUBINTERVAL_LOG_WIDTH:
        raise RuntimeError(
            f"compute_QuadSource_integral: attempting to evaluate numerical quadrature, but max_z={max_z:.5g} is out-of-bounds for the region ({region_max_z:.5g}, {region_min_z:.5g}) where a numerical solution is available [domain={max_z:.5g}, {min_z:.5g}]"
        )
    if log_min_z < log(1.0 + region_min_z) - MIN_SUBINTERVAL_LOG_WIDTH:
        raise RuntimeError(
            f"compute_QuadSource_integral: attempting to evaluate numerical quadrature, but min_z={min_z:.5g} is out-of-bounds for the region ({region_max_z:.5g}, {region_min_z:.5g}) where a numerical solution is available [domain={max_z:.5g}, {min_z:.5g}]"
        )

    def integrand(log_z_source) -> float:
        Green = Gk_f.numeric_Gk(log_z_source, z_is_log=True)
        H = model_f.Hubble(exp(log_z_source) - 1.0)
        H_sq = H * H
        f = source_f(log_z_source, z_is_log=True)

        return Green * f / H_sq

    data = simple_quadrature(
        integrand,
        a=log_min_z,
        b=log_max_z,
        atol=atol,
        rtol=rtol,
        label=f"numeric_quad_integral for k={k.k_inv_Mpc:.5g}/Mpc (store_id={k.store_id}), q={q.k_inv_Mpc:.5g}/Mpc (store_id={q.store_id}), r={r.k_inv_Mpc:.5g}/Mpc (store_id={r.store_id})",
        method="quad",
    )

    scale = 1.0 + get_z(z_response)
    data["value"] = scale * data["value"]
    # abserr is an absolute error, so it scales linearly under the same rescaling as "value"
    data["abserr"] = scale * data["abserr"]

    return data


class QuadSourceIntegral(DatastoreObject):
    # The six stored rows a QuadSourceIntegral is computed from, as its lookup, its constructor
    # and its row name them by serial (prompts/datastore-integrity, prompt 09c, K5): its QuadSource
    # and its GkSourcePolicyData, and the TkNumericIntegration and TkWKBIntegration rows for q and
    # r. A derived row is keyed on the rows its compute() receives, and nothing further up: the
    # parents' own keys carry the rest (charter prompt 09, section 2)
    PARENTS = (
        "source_serial",
        "data_serial",
        "Tq_numeric_serial",
        "Tq_WKB_serial",
        "Tr_numeric_serial",
        "Tr_WKB_serial",
    )

    def __init__(
        self,
        payload,
        model: ModelProxy,
        policy: GkSourcePolicy,
        quad_policy: QuadSourcePolicy,
        z_response: redshift,
        z_source_max: redshift,
        k: wavenumber_exit_time,
        q: wavenumber_exit_time,
        r: wavenumber_exit_time,
        atol: tolerance,
        rtol: tolerance,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
        source_serial: Optional[int] = None,
        data_serial: Optional[int] = None,
        Tq_numeric_serial: Optional[int] = None,
        Tq_WKB_serial: Optional[int] = None,
        Tr_numeric_serial: Optional[int] = None,
        Tr_WKB_serial: Optional[int] = None,
    ):
        self._model_proxy = model
        self._policy = policy

        # The QuadSourcePolicy this integral is keyed on (prompts/datastore-integrity, prompt 08).
        # It is named quad_policy, not policy, because `policy` is the GkSourcePolicy that the
        # GkSourcePolicyData is checked against, and the two classes are easily confused. It is
        # required: a row is stored under it, and nothing reads its fields, so nothing checks it
        # at compute time
        if quad_policy is None:
            raise ValueError(
                "QuadSourceIntegral: a QuadSourcePolicy (quad_policy) is required"
            )
        self._quad_policy = quad_policy

        self._k_exit = k
        self._q_exit = q
        self._r_exit = r

        self._z_response = z_response
        self._z_source_max = z_source_max

        if payload is None:
            DatastoreObject.__init__(self, None)

            self._total = None
            self._total_abserr = None
            self._total_converged = None
            self._numeric_quad_converged = None
            self._total_within_request = None
            self._total_phase_limited = None
            self._b = None
            self._numeric_quad = None
            self._WKB_Levin = None

            self._numeric_quad_data = None
            self._WKB_Levin_data = None
            self._WKB_phase_spline_chunks = None

            self._eta_source_max = None
            self._eta_response = None
            self._analytic_rad = None

            self._compute_time = None
            self._analytic_compute_time = None

            # an object to be computed is keyed on the six rows it will be computed from, so it
            # names them all from construction (prompt 09c); compute() asserts that the rows it is
            # handed are these, and store() writes them
            parents = {
                "source_serial": source_serial,
                "data_serial": data_serial,
                "Tq_numeric_serial": Tq_numeric_serial,
                "Tq_WKB_serial": Tq_WKB_serial,
                "Tr_numeric_serial": Tr_numeric_serial,
                "Tr_WKB_serial": Tr_WKB_serial,
            }
            missing = [name for name in self.PARENTS if parents[name] is None]
            if len(missing) > 0:
                raise ValueError(
                    f"QuadSourceIntegral: an object to be computed must name the six stored rows "
                    f"it is computed from; missing {', '.join(missing)}"
                )

            self._source_serial = source_serial
            self._data_serial = data_serial
            self._Tq_numeric_serial = Tq_numeric_serial
            self._Tq_WKB_serial = Tq_WKB_serial
            self._Tr_numeric_serial = Tr_numeric_serial
            self._Tr_WKB_serial = Tr_WKB_serial

            self._metadata = {}

        else:
            DatastoreObject.__init__(self, payload["store_id"])

            self._total = payload["total"]
            self._total_abserr = payload["total_abserr"]
            self._total_converged = payload["total_converged"]
            self._numeric_quad_converged = payload["numeric_quad_converged"]
            self._total_within_request = payload["total_within_request"]
            self._total_phase_limited = payload["total_phase_limited"]
            self._b = payload["b"]
            self._numeric_quad = payload["numeric_quad"]
            self._WKB_Levin = payload["WKB_Levin"]
            self._WKB_phase_spline_chunks = payload["WKB_phase_spline_chunks"]

            self._eta_source_max = payload["eta_source_max"]
            self._eta_response = payload["eta_response"]
            self._analytic_rad = payload["analytic_rad"]

            # a stored object takes the six parents from the row that records them (prompt 09c)
            self._source_serial = payload["source_serial"]
            self._data_serial = payload["data_serial"]
            self._Tq_numeric_serial = payload["Tq_numeric_serial"]
            self._Tq_WKB_serial = payload["Tq_WKB_serial"]
            self._Tr_numeric_serial = payload["Tr_numeric_serial"]
            self._Tr_WKB_serial = payload["Tr_WKB_serial"]

            self._numeric_quad_data = payload["numeric_quad_data"]
            self._WKB_Levin_data = payload["WKB_Levin_data"]

            self._compute_time = payload["compute_time"]
            self._analytic_compute_time = payload["analytic_compute_time"]

            self._metadata = payload["metadata"]

        # store parameters
        self._label = label
        self._tags = tags if tags is not None else []

        self._atol = atol
        self._rtol = rtol

        self._compute_ref = None

    @property
    def model_proxy(self) -> ModelProxy:
        return self._model_proxy

    @property
    def quad_policy(self) -> QuadSourcePolicy:
        return self._quad_policy

    @property
    def k(self) -> wavenumber:
        return self._k_exit.k

    @property
    def q(self) -> wavenumber:
        return self._q_exit.k

    @property
    def r(self) -> wavenumber:
        return self._r_exit.k

    @property
    def z_response(self) -> redshift:
        return self._z_response

    @property
    def z_source_max(self) -> redshift:
        return self._z_source_max

    @property
    def total(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._total

    @property
    def total_abserr(self) -> Optional[float]:
        """
        Bound on the *quadrature* error of `total`: the linear sum of every sub-interval's
        absolute error estimate, scipy's on the all-smooth sub-intervals and the Levin driver's
        on the rest (audit B8). Absolute, deliberately: numeric_quad and WKB_Levin cancel, so do
        not turn this into a relative error by dividing by |total|.

        It does *not* include the error of the ingredients -- the QuadSource spline of f, the
        Liouville-Green closed forms, the re-splined phases, the two representations' mismatch
        at the hand-over (metadata["partition"]["handover"]) -- which is
        four to five orders larger at production settings and is recorded on the campaign's
        status board (prompts/source-remediation/IMPLEMENTATION_STATE.md section 3, issue
        [09-abserr-is-a-quadrature-bound]). total_within_request tests this bound against
        max(rtol * |total|, A_row); what total_converged and numeric_quad_converged do and do
        not say about it is in their own docstrings.
        """
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._total_abserr

    @property
    def total_converged(self) -> Optional[bool]:
        """
        True iff every adaptive_levin_sincos call that phase_group_Levin_integral made for this
        row reported "converged": one call per phase group of every sub-interval taken by the
        Levin path (each sub-interval's "converged" is the AND over its groups' calls, and
        evaluate_QuadSource_integral ANDs the sub-intervals'). What one call's "converged" means
        is the "converged" entry of adaptive_levin_sincos's docstring: in short, its "abserr" is
        within max(atol, rtol*|value|) for its own atol and its own value, and it returned no
        untrusted leaf and no guarded leaf re-solved at depth_max.

        The analytic route does not enter it, nor either of the row's other flags, and it is not
        in total: analytic_rad is the analytic oracle. Its flag, metadata["analytic"]["converged"],
        is the AND, over both Bessel orders, of whichever of analytic_integral's two paths each
        order takes (_three_bessel_integrals: scipy's quad below eta_cut, the Levin path above
        it, or both): _three_bessel_quad's own test, |abserr| <= max(atol, rtol * |value|) on
        the J and the Y parts, and the flags of _three_bessel_Levin's calls, eight for each
        order that takes the Levin path. On 08's census it differs from total_converged on
        1,205 rows at rtol = 1e-7 and 1,212 at 1e-8, of 9,280, by _three_bessel_quad's test,
        not by the analytic Levin calls (prompts/levin-phase-floor 09 Part A, table 3;
        IMPLEMENTATION_STATE.md section 2.5).

        Each call's request is its own. Its atol is a share of the row's atol: by width in
        log(1+z') across the sub-intervals, atol_sub = atol * log_width / total_log_width (the
        total over every sub-interval, numeric_quad's included), then equally across the
        sub-interval's phase groups, atol_sub / n_groups. Its rtol is the row's, applied to the
        call's own value. The shares are formed in the integral's unscaled units, before
        phase_group_Levin_integral multiplies value and abserr by (1 + z_response). So when every
        call converged, the Levin part of the row meets

            WKB_Levin abserr <= sum_i max((1 + z_response) * atol_i, rtol * |V_i|)

        over the calls i, with atol_i the call's share and V_i its value after scaling: an
        absolute part (1 + z_response) * sum_i atol_i, at most (1 + z_response) * atol, and rtol
        against each call's own value.

        That is the row's absolute bound (gate G4, Q-A (a), 2026-12-10): DEFAULT_QUADRATURE_ATOL
        bounds the integral in its unscaled units, the scale it was chosen on, so in the stored
        units a row requests A_row = (1 + z_response) * sum_i atol_i, summed over the shares as
        passed to the phase-group Levin calls and to numeric_quad_integral's sub-intervals, and
        recorded in metadata["A_row"]. No call is asked for A_row in the stored units: each is
        asked for its share in the unscaled units, and rtol against its own value.

        It does not speak for numeric_quad. The sub-intervals integrated by scipy's quad
        (numeric_quad_integral) return a value and an abserr and no convergence flag, and nothing
        of theirs enters total_converged, although total and total_abserr include them. A row
        with no Levin sub-interval is True by construction. What quad reported is
        numeric_quad_converged.

        It is not a test of the row's total. Each call meets its own request. Where atol sets the
        calls' requests, or where calls and sub-intervals cancel, a row with total_converged True
        may have total_abserr well above rtol * |total|. On 08's census total_abserr > rtol *
        |total| on 6,183 rows at rtol = 1e-7 and 7,704 at 1e-8, of 9,280, almost all of them
        converged (prompts/levin-phase-floor/IMPLEMENTATION_STATE.md section 2.4;
        docs/levin-phase-floor/08/factfinding/out/tables/D-conv.md). The row's total against
        max(rtol * |total|, A_row) is total_within_request.

        So a consumer reads three flags, each a plain fact: total_converged, that every
        phase-group Levin call met its own request; numeric_quad_converged, that no numeric_quad
        sub-interval's quad returned a message; and total_within_request, that total_abserr is
        within max(rtol * |total|, A_row). False here means that some Levin call did not converge.
        adaptive_levin_sincos's docstring gives the ways ("converged", "node_limited",
        "num_untrusted_regions", "num_chase_stops"): every leaf still holding error back is at
        depth_max or floor-limited (the window and chase stops return their stopped leaves
        floor-limited), or the call stopped node-limited; or, by separate terms of "converged"
        and not budget misses, an untrusted leaf at depth_max, or a guarded leaf re-solved there,
        is returned.
        Nor does total_converged say anything about the error of the ingredients: see
        total_abserr ([09-abserr-is-a-quadrature-bound]).

        Its basis: gate G3, Q4 (v) (a), 2026-12-08, and gate G4, Q-B (c), 2026-12-10, which kept
        it as it is and put the rest in the two columns beside it (prompts/levin-phase-floor/
        IMPLEMENTATION_STATE.md, Decisions G3 and G4).
        """
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._total_converged

    @property
    def numeric_quad_converged(self) -> Optional[bool]:
        """
        True iff no numeric_quad sub-interval's scipy quad returned a message: for each, quad's
        ier was 0, so QUADPACK reported reaching its request max(atol_sub, rtol * |value|), with
        atol_sub the sub-interval's share in the integral's unscaled units and value unscaled
        (Quadrature.simple_quadrature._quadrature_quad_impl, which calls it with
        full_output=1). A row with no numeric_quad sub-interval is True by construction, as
        total_converged is for a row with no Levin sub-interval. Each sub-interval's message, or
        None, is metadata["numeric_quad"]["subintervals"][i]["quad_message"].

        It is quad's own report, and no more: at the seam quad's declared error can understate its
        error with no message returned (prompts/levin-phase-floor 09 Part A, table 4; board issue
        [09A-numeric-quad-declared-error-understates-at-the-seam]). Its basis: gate G4, Q-B (c),
        2026-12-10 (prompts/levin-phase-floor/IMPLEMENTATION_STATE.md, Decisions G4).
        """
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._numeric_quad_converged

    @property
    def total_within_request(self) -> Optional[bool]:
        """
        True iff total_abserr <= max(rtol * |total|, A_row): the row's total against what the row
        requests. A_row = (1 + z_response) * sum_i atol_i is the row's absolute bound in the
        stored units, summed over the atol shares as passed to the phase-group Levin calls and
        to numeric_quad_integral (the analytic route is not in total, so its tolerances are not in
        it), and recorded in metadata["A_row"]; see total_converged for how the shares are formed.
        It is evaluated in floating point, the shares' sum correctly rounded.

        It is the one flag that tests the row's total: total_converged and
        numeric_quad_converged test calls. A row whose calls each met their own request can still
        miss it, where the row's parts cancel, or where numeric_quad's error is the larger. On
        08's census it is False on 938 rows at rtol = 1e-7 and 951 at 1e-8, of 9,280
        (prompts/levin-phase-floor 09 Part A, table 3, F3 (a)). Like total_abserr, which it tests,
        it speaks for the quadrature only, not for the error of the ingredients
        ([09-abserr-is-a-quadrature-bound]).
        Its basis: gate G4, Q-A (a) and Q-B (c), 2026-12-10 (prompts/levin-phase-floor/
        IMPLEMENTATION_STATE.md, Decisions G4).
        """
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._total_within_request

    @property
    def total_phase_limited(self) -> Optional[bool]:
        """Whether any phase group of any Levin sub-interval was phase-limited."""
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._total_phase_limited

    @property
    def b(self) -> Optional[float]:
        """
        The b at which this row was computed (audit B7): it fixes c_s^2 = (1-b)/(3(1+b)), the
        Bessel orders 1/2 + b and 5/2 + b, and the eta' weight of `analytic_rad`.
        """
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._b

    @property
    def numeric_quad(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._numeric_quad

    @property
    def WKB_Levin(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._WKB_Levin

    @property
    def analytic_rad(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._analytic_rad

    @property
    def eta_source_max(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._eta_source_max

    @property
    def eta_response(self) -> float:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._eta_response

    @property
    def data_serial(self) -> Optional[int]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._data_serial

    @property
    def source_serial(self) -> Optional[int]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._source_serial

    @property
    def parents(self) -> dict:
        """The six stored rows this integral is keyed on, by serial (prompt 09c): known from
        construction, whether or not the object has been computed or read."""
        return {
            "source_serial": self._source_serial,
            "data_serial": self._data_serial,
            "Tq_numeric_serial": self._Tq_numeric_serial,
            "Tq_WKB_serial": self._Tq_WKB_serial,
            "Tr_numeric_serial": self._Tr_numeric_serial,
            "Tr_WKB_serial": self._Tr_WKB_serial,
        }

    @property
    def Tq_numeric_serial(self) -> Optional[int]:
        return self._Tq_numeric_serial

    @property
    def Tq_WKB_serial(self) -> Optional[int]:
        return self._Tq_WKB_serial

    @property
    def Tr_numeric_serial(self) -> Optional[int]:
        return self._Tr_numeric_serial

    @property
    def Tr_WKB_serial(self) -> Optional[int]:
        return self._Tr_WKB_serial

    @property
    def numeric_quad_data(self) -> Optional[IntegrationData]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._numeric_quad_data

    @property
    def WKB_Levin_data(self) -> Optional[LevinData]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._WKB_Levin_data

    @property
    def compute_time(self) -> Optional[float]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._compute_time

    @property
    def analytic_compute_time(self) -> Optional[float]:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._analytic_compute_time

    @property
    def metadata(self) -> dict:
        if self._total is None:
            raise RuntimeError("value has not yet been populated")

        return self._metadata

    @property
    def label(self) -> str:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

    # payload keys compute() requires. The four Tk keys were added by prompts/source-remediation
    # prompt 08 and are supplied by main.py from prompt 10 onwards; until then compute() fails
    # loudly here rather than with a KeyError.
    REQUIRED_PAYLOAD_KEYS = (
        "source",
        "GkPolicy",
        "b",
        "Bessel_0pt5",
        "Bessel_2pt5",
        "Tq_numeric",
        "Tq_WKB",
        "Tr_numeric",
        "Tr_WKB",
    )

    def compute(self, payload, label: Optional[str] = None):
        if self._total is not None:
            raise RuntimeError(
                "QuadSourceIntegral: compute() called, but value has already been computed"
            )

        missing = [key for key in self.REQUIRED_PAYLOAD_KEYS if key not in payload]
        if len(missing) > 0:
            raise RuntimeError(
                f"QuadSourceIntegral: compute() payload is missing the required key(s) {', '.join(repr(key) for key in missing)} "
                f"(the transfer-function keys 'Tq_numeric', 'Tq_WKB', 'Tr_numeric', 'Tr_WKB' are the TkNumericIntegration and "
                f"TkWKBIntegration objects for q and r, needed since prompts/source-remediation prompt 08)"
            )

        # replace label if specified
        if label is not None:
            self._label = label

        source: QuadSource = payload["source"]
        GkPolicy: GkSourcePolicyData = payload["GkPolicy"]

        if self._policy.store_id != GkPolicy.policy.store_id:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied GkSourcePolicyData object does not match specified policy (required policy store_id={self._policy.store_id}, supplied GkSourcePolicyData object has policy store_id={GkPolicy.policy.store_id})"
            )

        Gk = GkPolicy._source_proxy.get()

        # TODO: improve compatibility check between source and Gk
        if self._z_response.store_id != Gk.z_response.store_id:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied GkSource object does not match specified z_response (z_response={self._z_response.z:.5g}, GkSource object evaluated at z_response={Gk.z_response.z:.5g})"
            )

        if source.z_sample.max.z < self._z_source_max.z - DEFAULT_FLOAT_PRECISION:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied quadratic source term has maximum z_source={source.z_sample.max.z:.5g}, but required value is at least z_source={self._z_source_max.z:.5g}"
            )

        if Gk.z_sample.max.z < self._z_source_max.z - DEFAULT_FLOAT_PRECISION:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied Gk has maximum z_source={Gk.z_sample.max.z:.5g}, but required value is at least z_source={self._z_source_max.z:.5g}"
            )

        if Gk.k.store_id != self._k_exit.k.store_id:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied Gk is evaluated for a k-mode that does not match the required value (supplied Gk is for k={Gk.k.k_inv_Mpc:.3g}/Mpc [store_id={Gk.k.store_id}], required value is k={self._k_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={self._k_exit.k.store_id}])"
            )

        if source.q.store_id != self._q_exit.k.store_id:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied QuadSource is evaluated for a q-mode that does not match the required value (supplied source is for q={source.q.k_inv_Mpc:.3g}/Mpc [store_id={source.q.store_id}], required value is k={self._q_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={self._q_exit.k.store_id}])"
            )

        if source.r.store_id != self._r_exit.k.store_id:
            raise RuntimeError(
                f"QuadSourceIntegral: supplied QuadSource is evaluated for an r-mode that does not match the required value (supplied source is for r={source.r.k_inv_Mpc:.3g}/Mpc [store_id={source.r.store_id}], required value is k={self._r_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={self._r_exit.k.store_id}])"
            )

        # the transfer-function objects must describe the same q and r modes as the source
        for key, required in (
            ("Tq_numeric", self._q_exit),
            ("Tq_WKB", self._q_exit),
            ("Tr_numeric", self._r_exit),
            ("Tr_WKB", self._r_exit),
        ):
            Tk = payload[key]
            if Tk.k.store_id != required.k.store_id:
                raise RuntimeError(
                    f"QuadSourceIntegral: supplied {key} is evaluated for a mode that does not match the required value (supplied {key} is for k={Tk.k.k_inv_Mpc:.3g}/Mpc [store_id={Tk.k.store_id}], required value is k={required.k.k_inv_Mpc:.3g}/Mpc [store_id={required.k.store_id}])"
                )

        self._check_the_rows_it_is_keyed_on(source, GkPolicy, payload)

        self._compute_ref = compute_QuadSource_integral.remote(
            self._model_proxy,
            self._k_exit,
            self._q_exit,
            self._r_exit,
            source=source,
            GkPolicy=GkPolicy,
            z_response=self._z_response,
            z_source_max=self._z_source_max,
            b=payload["b"],
            Bessel_0pt5=payload["Bessel_0pt5"],
            Bessel_2pt5=payload["Bessel_2pt5"],
            Tq_numeric=payload["Tq_numeric"],
            Tq_WKB=payload["Tq_WKB"],
            Tr_numeric=payload["Tr_numeric"],
            Tr_WKB=payload["Tr_WKB"],
            atol=self._atol.tol,
            rtol=self._rtol.tol,
        )

        return self._compute_ref

    def _check_the_rows_it_is_keyed_on(self, source, GkPolicy, payload):
        """
        A derived row is keyed on the rows its compute() receives, so they must be the rows it was
        made to be keyed under; and where two of them are related, the relation must hold
        (prompts/datastore-integrity, prompt 09c; charter prompt 09, section 2). Each mismatch
        raises RuntimeError naming both sides, before anything is computed:
          * the six rows handed in are the six this integral is keyed on;
          * the Tq numeric row is its QuadSource's Tq_serial, and the Tr numeric row its
            Tr_serial (audit section 2.4: nothing checked this before);
          * each WKB row starts from its own numeric row (its numeric_serial, prompt 07).
        """
        Tq_numeric = payload["Tq_numeric"]
        Tq_WKB = payload["Tq_WKB"]
        Tr_numeric = payload["Tr_numeric"]
        Tr_WKB = payload["Tr_WKB"]

        handed = {
            "source_serial": ("QuadSource", source.store_id),
            "data_serial": ("GkSourcePolicyData", GkPolicy.store_id),
            "Tq_numeric_serial": ("TkNumericIntegration", Tq_numeric.store_id),
            "Tq_WKB_serial": ("TkWKBIntegration", Tq_WKB.store_id),
            "Tr_numeric_serial": ("TkNumericIntegration", Tr_numeric.store_id),
            "Tr_WKB_serial": ("TkWKBIntegration", Tr_WKB.store_id),
        }
        keyed = self.parents
        differ = [
            f"{name}={keyed[name]} but the {cls_name} handed in has store_id={store_id}"
            for name, (cls_name, store_id) in handed.items()
            if store_id != keyed[name]
        ]
        if len(differ) > 0:
            raise RuntimeError(
                "QuadSourceIntegral: compute() was handed rows other than the ones this integral "
                f"is keyed on: {'; '.join(differ)}"
            )

        for label, numeric, source_serial in (
            ("Tq", Tq_numeric, source.Tq_serial),
            ("Tr", Tr_numeric, source.Tr_serial),
        ):
            if numeric.store_id != source_serial:
                raise RuntimeError(
                    f"QuadSourceIntegral: the {label} numeric row (TkNumericIntegration "
                    f"store_id={numeric.store_id}) is not the one its QuadSource (store_id="
                    f"{source.store_id}) is computed from ({label}_serial={source_serial})"
                )

        for label, WKB, numeric in (
            ("Tq", Tq_WKB, Tq_numeric),
            ("Tr", Tr_WKB, Tr_numeric),
        ):
            if WKB.numeric_serial != numeric.store_id:
                raise RuntimeError(
                    f"QuadSourceIntegral: the {label} WKB row (TkWKBIntegration store_id="
                    f"{WKB.store_id}) starts from TkNumericIntegration numeric_serial="
                    f"{WKB.numeric_serial}, not from the {label} numeric row (store_id="
                    f"{numeric.store_id})"
                )

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "QuadSourceIntegral: store() called, but no compute() is in progress"
            )

            # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        if len(resolved) == 0:
            return None

        payload = ray.get(self._compute_ref)
        self._compute_ref = None

        self._total = payload["total"]
        self._total_abserr = payload["total_abserr"]
        self._total_converged = payload["total_converged"]
        self._numeric_quad_converged = payload["numeric_quad_converged"]
        self._total_within_request = payload["total_within_request"]
        self._total_phase_limited = payload["total_phase_limited"]
        self._b = payload["b"]
        self._numeric_quad = payload["numeric_quad"]
        self._WKB_Levin = payload["WKB_Levin"]

        self._eta_source_max = payload["eta_source_max"]
        self._eta_response = payload["eta_response"]
        self._analytic_rad = payload["analytic_rad"]

        self._numeric_quad_data = payload["numeric_quad_data"]
        self._WKB_Levin_data = payload["WKB_Levin_data"]
        self._WKB_phase_spline_chunks = payload["WKB_phase_spline_chunks"]

        self._compute_time = payload["compute_time"]
        self._analytic_compute_time = payload["analytic_compute_time"]

        self._metadata = payload["metadata"]
