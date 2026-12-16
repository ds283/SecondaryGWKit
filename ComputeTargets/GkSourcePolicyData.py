from collections import namedtuple
from math import exp, log, fabs, floor, sqrt
from typing import Optional, Union, List

import ray
from scipy.interpolate import make_interp_spline

from ComputeTargets.BackgroundModel import BREAK_POINT_ALL, _cosmology_break_points
from ComputeTargets.GkSource import GkSourceProxy, GkSource
from ComputeTargets.primitive_phase import PrimitivePhase
from ComputeTargets.spline_wrappers import ZSplineWrapper, GkWKBSplineWrapper
from CosmologyConcepts import wavenumber_exit_time, redshift, wavenumber
from datastorekit import DatastoreObject
from LiouvilleGreen.constants import TWO_PI
from MetadataConcepts import GkSourcePolicy
from config.defaults import DEFAULT_FLOAT_PRECISION

MIN_SPLINE_DATA_POINTS = 5


GkSourceFunctions = namedtuple(
    "GkSourceFunctions",
    [
        "numeric_region",
        "WKB_region",
        "numeric_Gk",
        "WKB_Gk",
        "phase",
        "sin_amplitude",
        "type",
        "quality",
        "crossover_z",
        # the cosmology's declared points strictly inside the WKB region in z_source, in
        # log(1+z_source), ascending; empty without a WKB region. QuadSourceIntegral makes each
        # one inside G's oscillatory range a partition edge (TkSourceFunctions.break_points)
        "break_points",
    ],
)


class _ExpSplineWrapper:
    """
    The amplitude, read as the exponential of its logarithm's spline (handover prompt 23):
    ``GkSourceFunctions.sin_amplitude`` and the amplitude ``GkWKBSplineWrapper`` multiplies by.
    Bounds, the soft cushion at the ends and the refusals are ``ZSplineWrapper``'s, which holds
    the spline of ``ln A``; ``_spline`` is that spline, so ``QuadSourceIntegral``'s knot reader
    finds the same knots as before.
    """

    def __init__(self, log_spline, label: str, max_z: float, min_z: float):
        self._log = ZSplineWrapper(log_spline, label, max_z, min_z, log_z=True)
        self._spline = log_spline

    def __call__(self, z: float, z_is_log: bool = False) -> float:
        return exp(self._log(z, z_is_log=z_is_log))


@ray.remote
def apply_GkSource_policy(source_proxy: GkSourceProxy, policy: GkSourcePolicy) -> dict:
    source: GkSource = source_proxy.get()

    if not source.available:
        raise

    payload = {"metadata": {}}

    crossover_data = _classify_crossover(source, policy)
    payload["type"] = crossover_data["type"]
    payload["quality"] = crossover_data["quality"]
    payload["crossover_z"] = crossover_data.get("crossover_z", None)
    payload["metadata"] = crossover_data["metadata"]

    # Levin_z is DIAGNOSTIC ONLY since prompt 10 of prompts/source-remediation. It is still
    # computed and persisted (dropping it would be a schema change for no gain, and the extract
    # scripts still plot it), but no consumer routes on it: prompt 08 replaced the
    # Green's-function-only Levin gate of QuadSourceIntegral with a partition at every factor's
    # hand-over plus one adaptive_levin_sincos call per phase group (audit 2026-09 A4/QI-6), and
    # QuadSourceIntegral now reads Levin_z only into metadata["partition"]["Levin_z_unused"].
    # GkSourcePolicy.Levin_threshold, which sets it, is likewise diagnostic from here on.
    Levin_data = _classify_Levin(source, policy, crossover_data)
    payload["Levin_z"] = Levin_data["Levin_z"]
    payload["metadata"].update(Levin_data["metadata"])

    return payload


RedshiftLike = Union[float, redshift]
StringListLike = Union[str, List[str]]


class RedshiftRangePredicate:

    def __init__(
        self,
        min_z: RedshiftLike,
        max_z: RedshiftLike,
        property_list: Optional[StringListLike] = None,
    ):
        self.min_z: RedshiftLike = min_z
        self.max_z: RedshiftLike = max_z

        self.property_list = None
        if property_list is not None:
            if isinstance(property_list, str):
                self.property_list = [property_list]
            else:
                self.property_list = property_list

    def _less_than_max(self, z: RedshiftLike):
        if isinstance(self.max_z, redshift):
            return (
                z.z <= self.max_z.z + DEFAULT_FLOAT_PRECISION
                or z.store_id == self.max_z.store_id
            )

        return float(z) <= self.max_z + DEFAULT_FLOAT_PRECISION

    def _greater_than_min(self, z: RedshiftLike):
        if isinstance(self.min_z, redshift):
            return (
                z.z >= self.min_z.z - DEFAULT_FLOAT_PRECISION
                or z.store_id == self.min_z.store_id
            )

        return float(z) >= self.min_z - DEFAULT_FLOAT_PRECISION

    def _has_properties(self, v):
        if self.property_list is None:
            return True

        return all(getattr(v, p) for p in self.property_list)

    def __call__(self, z):
        return (
            self._less_than_max(z.z_source)
            and self._greater_than_min(z.z_source)
            and self._has_properties(z)
        )


def _filter_values_from_range(
    source: GkSource,
    max_z: RedshiftLike,
    min_z: RedshiftLike,
    property_list: Optional[StringListLike] = None,
):
    predicate: RedshiftRangePredicate = RedshiftRangePredicate(
        min_z, max_z, property_list=property_list
    )

    # must be sorted into ascending order of redshift for a smoothing spline
    data = [v for v in source.values if predicate(v)]
    data.sort(key=lambda x: x.z_source.z)

    return data


# The Green's-function phase theta(z_response; z_source) is measured at a fixed response redshift
# and becomes more negative as the source redshift rises, so the conformal-time primitive enters
# with sign = -1 (campaign README Sec 2 (c), whose convention is
# tau.delta(z_a, z_b) = tau(z_b) - tau(z_a)):
#
#     theta(z_s) = -k * tau.delta(z_s, z_r) + phi(z_s)
GK_PHASE_SIGN = -1


def _build_phase(source: GkSource, WKB_data, label: str) -> PrimitivePhase:
    """
    The phase of this Green's function over its WKB region, as a ``PrimitivePhase``: the leading
    term ``-k tau.delta(z_s, z_response)`` evaluated from the background model's double-double
    conformal-time table, plus a cubic spline of the small residual ``phi``.

    This replaces the cubic spline of the stored phase that both consumers built until prompt 09
    of ``prompts/GkTk-remedial`` (``ComputeTargets/primitive_phase.py``'s module docstring has the
    full comparison). A cubic spline of ``theta`` itself carries
    ``h^4 x_source / 384`` (review Sec 5), which is 8.3e-3 rad at ``x_source = 1e7`` and
    O(1)-O(10) rad at the production ``x_source`` of 1e9-1e12: the phase it was interpolating is
    not resolvable at any affordable sample density. ``phi`` is O(1) rad and smooth, so the same
    cubic spline of *it* is six or more orders better, and the growing part of the phase is no
    longer interpolated at all.

    **``phi`` is built from the stored residual** (``prompts/levin-phase-floor`` prompt 06). Each
    value is the producer ``GkWKBIntegration`` for its source redshift ``z_s``, read at the response
    redshift ``z_R``, and anchored at that object's own ``z_init`` (``z_s`` itself for a pure-WKB
    object, whose ``z_init`` the store holds as null; the numeric hand-over, below ``z_s``, for a
    numerically seeded one). It stores ``r = theta + k tau.delta(z_init, z_R)``, formed from small
    terms: ``c_j + delta_j - R_a + R`` on the piece ``j`` of that object ``z_R`` lies on (handover
    prompt 23; ``deltaTheta - rho.delta(z_init, z_R)`` until then). With ``tau.delta(a, b) = tau(b) -
    tau(a)`` and the leading term ``-k tau.delta(z_s, z_R)`` (``GK_PHASE_SIGN = -1``),

        phi(z_s) = theta - GK_PHASE_SIGN k tau.delta(z_s, z_R) = r + k tau.delta(z_s, z_init).

    The second term is zero for a pure-WKB value, and the numeric span's phase, tens of rad, for a
    seeded one; it is a double of that small size, from ``delta``'s own node term and partials. No
    ``phi`` is formed by subtracting two numbers of size ``k tau``, as ``build_phi_samples`` did:
    that difference was quantised to ``ulp(theta)``
    (``[02-consumer-phi-below-the-storage-granularity]``).

    **The 2pi wraps of ``deltaTheta``** between neighbouring source redshifts (where the numeric
    stop point moves to the next extremum: ``RECONCILIATION.md`` Sec 2 item 6, campaign decision
    D5) appear in ``r`` as jumps of whole cycles. They are removed here by unwrapping ``phi``: each
    sample is moved by the whole number of 2pi that brings it nearest its predecessor, in
    ascending ``z_s``, the order ``GkSource.assemble_GkSource_values``' rectifier walks. The
    rectifier repairs the same wraps on the stored cycle counts, and its shifts are recorded in
    every value as ``raw_theta_div_2pi - theta_div_2pi``. **The two repairs must agree**, sample for
    sample, relative to the first sample. Where they do not, one ``!! WARNING`` line names ``k``,
    ``z_R`` and the samples, and ``phi`` is built from its own unwrap: a build is never stopped by
    it (prompt 06 §0.2).

    A value with no stored residual -- a store written before prompt 06 -- is refused, with no
    fallback to the old construction. Such a store is read at the commit that wrote it.

    **The remainder is node-anchored** (``exact_remainder=True``; ``prompts/levin-phase-floor``
    prompt 05, on the user's answer at its gate G1, 2026-10-26). ``theta_mod_2pi`` reduces the
    large constant ``k tau_R`` exactly, against 2pi itself, once per table node, and forms only a
    small remainder in double; it never rounds a double of size ``k tau_R``, whose ``eps k tau_R``
    jitter sent the Levin bisection to its depth cap (``primitive_phase.py``'s module docstring,
    "Anchoring"). ``raw_theta`` and ``theta_deriv`` are unchanged.
    """
    model = source.model_proxy.get()

    k_float = float(source.k.k)
    z_anchor = source.z_response.z
    leading = model.functions.tau

    z_points = [v.z_source.z for v in WKB_data]
    phi_points = _phi_samples(source, WKB_data, k_float, leading, label)

    return PrimitivePhase(
        k_float,
        leading,
        z_anchor,
        z_points,
        phi_points,
        sign=GK_PHASE_SIGN,
        model_functions=model.functions,
        label=label,
        exact_remainder=True,
    )


def _phi_samples(source: GkSource, WKB_data, k_float: float, leading, label: str):
    """
    ``phi`` at each value of ``WKB_data`` (ascending in ``z_s``), from the stored residual and
    unwrapped by whole multiples of 2pi, with the agreement check against the rectifier's shifts
    (``_build_phase``'s docstring). Returns the list of samples.
    """
    raw = []
    for v in WKB_data:
        r = v.WKB.theta_residual
        if r is None:
            raise RuntimeError(
                f"GkSourcePolicyData ({label}): the WKB value at z_source={v.z_source.z:.8g} "
                f"(store_id={v.z_source.store_id}) for k={k_float:.8g}/Mpc, "
                f"z_response={source.z_response.z:.8g} carries no theta_residual. The producers "
                f"store it since prompt 06 of prompts/levin-phase-floor, and phi is built from it "
                f"alone; a store written before then is read at the commit that wrote it"
            )
        z_s = v.z_source.z
        z_init = v.WKB.z_init
        # zero for a pure-WKB value (z_init null: the object is anchored at z_s itself)
        span = 0.0 if z_init is None else k_float * leading.delta(z_s, float(z_init))
        raw.append(float(r) + span)

    phi = []
    disagree = []
    compared = 0
    last_cycles, last_shift, last_piece = 0, 0, None
    for i, (v, value) in enumerate(zip(WKB_data, raw)):
        # the whole cycles removed from this sample, counted from the first: the multiple of
        # 2pi that brings it nearest the previous unwrapped sample
        cycles = 0 if i == 0 else int(floor((value - phi[-1]) / TWO_PI + 0.5))
        phi.append(value - cycles * TWO_PI)

        # the rectifier's shift at this sample (raw_theta_div_2pi - theta_div_2pi). Between two
        # neighbours it must move by the same number of cycles as the unwrap -- where both
        # values lie on piece 0 of their objects (handover prompt 23). There theta is anchored at
        # the object's own z_init, as before, and a 2pi wrap of delta_0 moves theta and phi
        # together. On a later piece theta is anchored at the declared point z(u), and phi's
        # c_j = k tau.delta(z_init, z(u)) is reduced exactly modulo 2pi, so from one source to
        # the next phi moves by whole cycles that theta's count does not, and the rectifier's
        # heuristic, which expects theta to fall with z_source, has nothing to repair: the
        # comparison means nothing there, and is not made. The unwrap alone builds phi_G
        shift = int(v.WKB.raw_theta_div_2pi) - int(v.WKB.theta_div_2pi)
        piece = v.WKB.piece_index
        if i > 0 and piece == 0 and last_piece == 0:
            compared += 1
            if shift - last_shift != cycles - last_cycles:
                disagree.append(
                    (v.z_source.z, cycles - last_cycles, shift - last_shift)
                )
        last_cycles, last_shift, last_piece = cycles, shift, piece

    if len(disagree) > 0:
        shown = ", ".join(
            f"z_s={z:.8g} (unwrap {u:+d}, rectifier {b:+d})" for z, u, b in disagree[:8]
        )
        print(
            f"!! WARNING (GkSourcePolicyData, {label}): the 2pi unwrap of phi_G disagrees with "
            f"the rectifier's block shifts at {len(disagree)} of {compared} neighbouring pairs "
            f"on piece 0, of {len(WKB_data)} samples, for "
            f"k={k_float:.8g}/Mpc, z_response={source.z_response.z:.8g}: {shown}; "
            f"phi_G is built from its own unwrap"
        )

    return phi


def _classify_Levin(source: GkSource, policy: GkSourcePolicy, data) -> dict:
    """
    Determine the point where we should enable Levin integration for this Green's function,
    assuming it has some WKB phase data that can be used for a Levin quadrature.
    (GkSource instances that are "numeric" only cannot be used with Levin quadrature.)
    :param source:
    :param policy:
    :param data:
    :return:
    """

    # Levin_z stays None unless the loop below finds a crossing. A Green's function whose
    # |d theta_G / d log(1+z)| never exceeds policy.Levin_threshold anywhere in its WKB range is
    # a legitimate outcome -- it means no Levin quadrature is indicated -- and the early return
    # below already reports that case as None. Without this default the loop's non-crossing path
    # left the key absent and apply_GkSource_policy:58 raised KeyError('Levin_z'), aborting the
    # --gk-source-policy-queue stage (board issue [10-classify-levin-keyerror], opened by prompt 10
    # of prompts/source-remediation, which was not allowed to edit this file).
    payload = {"Levin_z": None}
    metadata = {}

    source_type = data["type"]
    source_quality = data["quality"]
    crossover_z = data.get("crossover_z", None)

    if source_quality in ["incomplete"] or source_type in ["numeric", "fail"]:
        return {"Levin_z": None, "metadata": metadata}

    max_z = crossover_z if crossover_z is not None else source.primary_WKB_largest_z.z
    min_z = source.z_sample.min.z
    WKB_data = _filter_values_from_range(
        source, max_z=max_z, min_z=min_z, property_list="has_WKB"
    )

    # The threshold test below needs a smooth derivative. It is now available in closed form:
    # d theta / d log(1+z_s) = -k (1 + z_s)/H(z_s) + d phi / d log(1+z_s), with only the second,
    # small term coming from a spline (PrimitivePhase.theta_deriv). Previously the whole
    # derivative was obtained by differentiating a cubic spline of the growing phase.
    theta_phase: PrimitivePhase = _build_phase(source, WKB_data, "Levin classification")

    # note that we compute the logarithmic derivative of theta with respect to log(1+z)

    # We are eventually going to do the Levin quadrature in log(1+z), so it is the
    # frequency of oscillation with respect to log(1+z) that matters

    # finally, note _z_sample is guaranteed to be in descending order of redshift

    for z_source in source.z_sample:
        if max_z >= z_source.z >= min_z:
            if (
                fabs(theta_phase.theta_deriv(z_source.z, log_derivative=True))
                > policy.Levin_threshold
            ):
                payload["Levin_z"] = z_source
                metadata["Levin_z_dtheta_dlogz"] = float(
                    theta_phase.theta_deriv(z_source.z, log_derivative=True)
                )
                break

    payload["metadata"] = metadata

    return payload


# a point is good if we have more than 5% clearance;
# acceptable if we have less than 5% but more than 2.5% clearance
# marginal if we have less than 2.5% but more than 1% clearance
# otherwise minimal
CLEARANCE_GOOD = 0.05
CLEARANCE_ACCEPTABLE = 0.025
CLEARANCE_MARGINAL = 0.01


# select candidate crossover points in a given order of preference
CLASSIFICATION_BANDS = [
    ("complete", ["numeric_good", "WKB_good"]),
    ("acceptable", ["numeric_acceptable", "WKB_good"]),
    ("acceptable", ["numeric_good", "WKB_acceptable"]),
    ("acceptable", ["numeric_acceptable", "WKB_acceptable"]),
    ("marginal", ["numeric_marginal", "WKB_good"]),
    ("marginal", ["numeric_marginal", "WKB_acceptable"]),
    ("marginal", ["numeric_good", "WKB_marginal"]),
    ("marginal", ["numeric_acceptable", "WKB_marginal"]),
    ("marginal", ["numeric_marginal", "WKB_marginal"]),
    ("minimal", ["numeric_minimal", "WKB_minimal"]),
]


def _classify_crossover(source: GkSource, policy: GkSourcePolicy) -> dict:
    """
    Classify this Green's function. We classify whether the combination of numeric and WKB
    data form a complete or incomplete representation of the Green's function over the range of interest.
    We also classify whether the *quality* of the representation is good. This means that we can spline
    the data in both regions without getting too close to one of the end-points. For that we need
    some overlap between the numeric and WKB regions.
    Finally, we apply a numerical policy to decide where we should switch from using the
    numeric data to using the WKB data.
    :param source:
    :param policy:
    :return:
    """
    has_WKB_region: bool = source.primary_WKB_largest_z is not None
    has_WKB_spline_points: bool = False

    has_numeric_region: bool = source.numeric_smallest_z is not None
    has_numeric_spline_points: bool = False

    payload = {}
    metadata = {}

    # do we have WKB data?
    if has_WKB_region:
        WKB_data = _filter_values_from_range(
            source,
            max_z=source.primary_WKB_largest_z,
            min_z=source.z_sample.min,
            property_list="has_WKB",
        )

        # if we have enough data points, we can build an adequate spline. Otherwise, we can't.
        if len(WKB_data) >= MIN_SPLINE_DATA_POINTS:
            has_WKB_spline_points = True
        else:
            metadata["WKB_spline_points"] = len(WKB_data)

    # do we have numeric data?
    if has_numeric_region:
        numeric_data = _filter_values_from_range(
            source,
            max_z=source.z_sample.max,
            min_z=source.numeric_smallest_z,
            property_list="has_numeric",
        )

        if len(numeric_data) >= MIN_SPLINE_DATA_POINTS:
            has_numeric_spline_points = True
        else:
            metadata["numeric_spline_points"] = len(numeric_data)

    # if both the WKB and numeric regions are missing, we have a fail
    if (not has_numeric_region or not has_numeric_spline_points) and (
        not has_WKB_region or not has_WKB_spline_points
    ):
        payload["type"] = "fail"
        payload["crossover_z"] = None
        payload["quality"] = "incomplete"
        metadata["comment"] = "No WKB region and no numeric region"

    # if the primary WKB region is missing, or there are not enough points to construct an adequate spline,
    # we need the numeric data to go all the way *down* to the smallest relevant redshift. Otherwise we have
    # an incomplete representation
    elif not has_WKB_region or not has_WKB_spline_points:
        # can assume has_numeric_region and has_numeric_spline_points
        payload["type"] = "numeric"
        payload["crossover_z"] = None

        if source.numeric_smallest_z.store_id == source.z_sample.min.store_id:
            payload["quality"] = "complete"
        else:
            payload["quality"] = "incomplete"
            metadata["comment"] = (
                f"No WKB region. Numeric region does not cover full range. numeric_smallest_z={source.numeric_smallest_z.z:.5g}, z_sample.min={source.z_sample.min.z:.5g}"
            )

    # if the numeric region is missing, or there are not enough points to construct an adequate spline,
    # we need the WKB data to go all the way *up* to the highest relevant redshift. Otherwise we have
    # an incomplete representation
    elif not has_numeric_region or not has_numeric_spline_points:
        # can assume has_WKB_region and has_WKB_spline_points
        payload["type"] = "WKB"
        payload["crossover_z"] = None

        if source.primary_WKB_largest_z.store_id == source.z_sample.max.store_id:
            payload["quality"] = "complete"
        else:
            payload["quality"] = "incomplete"
            metadata["comment"] = (
                f"No numeric region. WKB region does not cover full range. primary_WKB_largest_z={source.primary_WKB_largest_z.z:.5g}, z_sample.max={source.z_sample.max.z:.5g}"
            )

    # otherwise, we have both a WKB region and a numeric region, and we need to decide where we are going
    # to switch between them. We're also allowed to assume that we have at least a minimum number of
    # sample points to produce both numeric and WKB splines
    else:
        payload["type"] = "mixed"

        # if there is no overlap, we have a gap, and this Green's function is incomplete
        if (
            source.numeric_smallest_z.z
            >= source.primary_WKB_largest_z.z - DEFAULT_FLOAT_PRECISION
        ):
            payload["quality"] = "incomplete"
            payload["crossover_z"] = source.numeric_smallest_z.z
            metadata["comment"] = (
                "WKB and numeric regions are both present, but the numeric region does not overlap with the primary WKB region"
            )

        else:
            # get numeric policy from the policy object
            policy_name = policy.numeric_policy

            # Can assume there is an overlap. Filter out all values in the overlapping region.
            overlap_values = _filter_values_from_range(
                source,
                max_z=source.primary_WKB_largest_z,
                min_z=source.numeric_smallest_z,
                property_list=["has_WKB", "has_numeric"],
            )

            # For each value, figure out how close we would be to the corresponding end of the spline, bearing in mind
            # that we spline in log(1+z), not z itself
            numeric_logz_low = log(1.0 + source.numeric_smallest_z.z)
            WKB_logz_high = log(1.0 + source.primary_WKB_largest_z.z)

            def classify_point(v) -> dict:
                logz = log(1.0 + v.z_source.z)
                numeric_clearance = (logz - numeric_logz_low) / numeric_logz_low
                WKB_clearance = (WKB_logz_high - logz) / WKB_logz_high

                return {
                    "value": v,
                    "numeric_clearance": numeric_clearance,
                    "WKB_clearance": WKB_clearance,
                    "numeric_good": numeric_clearance > CLEARANCE_GOOD,
                    "WKB_good": WKB_clearance > CLEARANCE_GOOD,
                    "numeric_acceptable": numeric_clearance > CLEARANCE_ACCEPTABLE,
                    "WKB_acceptable": WKB_clearance > CLEARANCE_ACCEPTABLE,
                    "numeric_marginal": numeric_clearance > CLEARANCE_MARGINAL,
                    "WKB_marginal": WKB_clearance > CLEARANCE_MARGINAL,
                    "numeric_minimal": numeric_clearance > 0.0,
                    "WKB_minimal": WKB_clearance > 0.0,
                }

            # classify each value in the overlapping region
            classified_values = [classify_point(v) for v in overlap_values]

            crossover_z = None
            quality = None
            i: int = 0
            while crossover_z is None and i < len(CLASSIFICATION_BANDS):
                # find properties that are required to classify as target_quality
                target_quality, property_list = CLASSIFICATION_BANDS[i]
                i += 1

                # find points that satisfy these properties (if any)
                filtered_values = [
                    item
                    for item in classified_values
                    if all(item[p] for p in property_list)
                ]

                # if there are no points, move on
                if len(filtered_values) == 0:
                    continue

                quality = target_quality

                # on the maximize-WKB policy we should switch to WKB as soon as possible
                if policy_name == "maximize-WKB":
                    sorted_values = sorted(
                        filtered_values, key=lambda v: v["value"].z_source, reverse=True
                    )
                    crossover_z = sorted_values[0]["value"].z_source
                    break

                # on the maximize-numeric policy we should switch to WKB as late as possible
                elif policy_name == "minimize-WKB":
                    sorted_values = sorted(
                        filtered_values, key=lambda v: v["value"].z_source
                    )
                    crossover_z = sorted_values[0]["value"].z_source
                    break

                else:
                    raise RuntimeError(
                        f'Unknown GkSourcePolicy numeric policy "{policy_name}"'
                    )

            if crossover_z is None:
                # should get enough points for a good spline if we set the crossover scale to _primary_WKB_largest_z, since
                # we checked above that enough points are available.
                crossover_z = source.primary_WKB_largest_z
                quality = "minimal"

                WKB_data = _filter_values_from_range(
                    source,
                    max_z=crossover_z,
                    min_z=source.z_sample.min,
                    property_list="has_WKB",
                )
                numeric_data = _filter_values_from_range(
                    source,
                    max_z=source.z_sample.max,
                    min_z=source.numeric_smallest_z,
                    property_list="has_numeric",
                )

                metadata["comment"] = (
                    f"Calculation of crossover_z did not yield a result. Crossover set to largest z in primary WKB region: z={source.primary_WKB_largest_z.z:.5g}. Numeric spline contains {len(numeric_data)} points. WKB spline contains {len(WKB_data)} points."
                )

            payload["crossover_z"] = crossover_z.z
            payload["quality"] = quality

    payload["metadata"] = metadata
    return payload


class GkSourcePolicyData(DatastoreObject):
    def __init__(
        self,
        payload,
        source: GkSourceProxy,
        policy: GkSourcePolicy,
        k: wavenumber_exit_time,
        label: Optional[str] = None,
    ):
        self._label = label
        self._k_exit = k
        self._source_proxy: GkSourceProxy = source
        self._policy: GkSourcePolicy = policy

        if payload is not None:
            DatastoreObject.__init__(self, payload["store_id"])

            self._type = payload["type"]
            self._quality = payload["quality"]
            self._crossover_z = payload["crossover_z"]
            self._Levin_z = payload["Levin_z"]

            self._metadata = payload["metadata"]
        else:
            DatastoreObject.__init__(self, None)

            self._type = None
            self._quality = None
            self._crossover_z = None
            self._Levin_z = None

            self._metadata = {}

        self._functions = None
        self._compute_ref = None

    def compute(self):
        if self._type is not None:
            raise RuntimeError("values have already been computed")

        if self._source_proxy.k.store_id != self._k_exit.k.store_id:
            raise RuntimeError(
                f"GkSourcePolicyData.compute(): supplied source has incompatible k-mode (store_id={self._source_proxy.k.store_id}, expected store_id={self._k_exit.k.store_id})"
            )

        self._compute_ref = apply_GkSource_policy.remote(
            self._source_proxy,
            self._policy,
        )
        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "GkSourcePolicyData: store() called, but no compute() is in progress"
            )

        # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        # if not, return None
        if len(resolved) == 0:
            return None

        payload = ray.get(self._compute_ref)
        self._compute_ref = None

        self._type = payload["type"]
        self._quality = payload["quality"]
        self._crossover_z = payload["crossover_z"]
        self._Levin_z = payload["Levin_z"]
        self._metadata = payload["metadata"]

    @property
    def k(self) -> wavenumber:
        return self._k_exit.k

    @property
    def policy(self) -> GkSourcePolicy:
        return self._policy

    @property
    def type(self) -> Optional[str]:
        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        return self._type

    @property
    def quality(self) -> Optional[str]:
        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        return self._quality

    @property
    def crossover_z(self) -> Optional[float]:
        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        return self._crossover_z

    @property
    def Levin_z(self) -> Optional[float]:
        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        return self._Levin_z

    @property
    def metadata(self) -> dict:
        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        return self._metadata

    @property
    def functions(self) -> GkSourceFunctions:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "GkSource: attempt to construct functions, but _do_not_populate is set"
            )

        if self._type is None:
            raise RuntimeError("values have not yet been populated")

        if self._functions is None:
            self._create_functions()

        return self._functions

    def _create_functions(self):
        source = self._source_proxy.get()

        numeric_region = None
        numeric_Gk = None

        if source.numeric_smallest_z is not None:
            max_z = source.z_sample.max
            min_z = source.numeric_smallest_z

            if self._crossover_z is not None and self._crossover_z < min_z.z:
                raise RuntimeError(
                    f"GkSourcePolicyData: inconsistent values of crossover_z={self._crossover_z:.5g} and smallest numeric z={min_z.z:.5g}"
                )

            # must be sorted into ascending order of redshift for a smoothing spline
            numeric_data = _filter_values_from_range(
                source, max_z, min_z, property_list="has_numeric"
            )
            if len(numeric_data) >= MIN_SPLINE_DATA_POINTS:
                if (
                    numeric_data[0].z_source.z / min_z.z > 1.0 + DEFAULT_FLOAT_PRECISION
                    or numeric_data[-1].z_source.z / max_z.z
                    < 1.0 - DEFAULT_FLOAT_PRECISION
                ):
                    self._report_missing_data(
                        "numeric data", source, numeric_data, max_z, min_z
                    )

                numeric_Gk_data = [
                    (log(1.0 + v.z_source.z), v.numeric.G) for v in numeric_data
                ]
                numeric_Gk_x, numeric_Gk_y = zip(*numeric_Gk_data)

                _numeric_Gk_spline = make_interp_spline(
                    numeric_Gk_x,
                    numeric_Gk_y,
                )

                numeric_Gk = ZSplineWrapper(
                    _numeric_Gk_spline, "numeric Gk", max_z.z, min_z.z, log_z=True
                )

                numeric_region = (max_z.z, min_z.z)

        WKB_region = None
        WKB_Gk = None
        WKB_theta_phase = None
        WKB_sin_amplitude = None
        WKB_break_points = ()

        if source.primary_WKB_largest_z is not None:
            max_z = source.primary_WKB_largest_z
            min_z = source.z_sample.min

            if self._crossover_z is not None and self._crossover_z > max_z.z:
                raise RuntimeError(
                    f"GkSourcePolicyData: inconsistent values of crossover_z={self._crossover_z:.5g} and largest WKB z={max_z.z:.5g}"
                )

            WKB_data = _filter_values_from_range(
                source, max_z, min_z, property_list="has_WKB"
            )
            if len(WKB_data) >= MIN_SPLINE_DATA_POINTS:
                if (
                    WKB_data[0].z_source.z / min_z.z > 1.0 + DEFAULT_FLOAT_PRECISION
                    or WKB_data[-1].z_source.z / max_z.z < 1.0 - DEFAULT_FLOAT_PRECISION
                ):
                    self._report_missing_data(
                        "WKB data", source, WKB_data, max_z, min_z
                    )

                # One spline in z_source of the amplitude's logarithm, and one phase, across
                # the whole WKB region: not split at the declared points (handover prompt 23,
                # Q4, docs/handover/G-ON-THE-EXACT-PHASE.md §2). On QCD_Cosmology's 50 cells the
                # worst error over the band is 1.42e-4 unsplit and split with side samples at
                # each point, and 2.70e-4 split without them; near a point it is 6.17e-6
                # unsplit against 1.54e-5 with side samples. The band's worst is set by the
                # ripple above the discontinuity at k = 3e8/Mpc, which no split removes
                # [19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines].
                # What this choice gives away, deliberately: A and phi_G have a kink in z_source
                # at a declared point (sources above it are re-matched there, sources below are
                # not), and one spline smooths it over a few intervals. Cell by cell, in the
                # intervals beside QCD's discontinuity at z = 8.64e11, split splines ended by
                # side samples at u +/- 2 sigma are better in 18 of 21 cells, by up to 541x
                # (k index 37: 1.23e-6 unsplit against 2.28e-9). Every such figure is at least
                # 23 times below the ripple's worst in the same band, so side samples would
                # lower no worst-case error while the ripple stands, and for G each side sample
                # is a whole GkWKBIntegration at a source that is not a source-grid redshift
                # (T's side samples, in z_response, cost nothing: TkSourceFunctions splits). The
                # user kept unsplit on that ground (2026-12-16). Revisit if the ripple's floor
                # falls: unsplit's error beside the point, up to ~1.2e-6 of the envelope, is
                # then the floor here
                # [23-q4s-rule-chose-unsplit-where-side-samples-are-up-to-541-times-better-near-a-point].
                # The phase splines phi_G, formed from small terms (each value's stored
                # c_j + delta_j - R_a + R, and k tau.delta(z_s, z_init) reduced exactly; see
                # _build_phase), never from the float difference of two numbers of size k tau
                # [02-consumer-phi-below-the-storage-granularity].
                # The amplitude's logarithm, not the amplitude: the amplitude is near e^{pu}, so
                # its own cubic spline is wrong by h^4 p^4/384 relative at mid-interval. On
                # LambdaCDM's six of Part 4's cells the worst error against the tight reference
                # moves from 1.12e-7 to 7.19e-10, the representation's own (Q12;
                # TkSourceFunctions' M spline says the same for T)
                # [22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384].
                # The amplitude is positive (GkSource.assemble_GkSource_values refuses one
                # that is not), so the logarithm carries no sign
                sin_amplitude_x = [log(1.0 + v.z_source.z) for v in WKB_data]
                sin_amplitude_y = [log(v.WKB.amplitude) for v in WKB_data]
                _log_amplitude_spline = make_interp_spline(
                    sin_amplitude_x,
                    sin_amplitude_y,
                )
                WKB_sin_amplitude = _ExpSplineWrapper(
                    _log_amplitude_spline, "sin amplitude", max_z.z, min_z.z
                )

                # The phase is evaluated from the conformal-time table plus a spline of the small
                # residual, not splined itself (see _build_phase). GkWKBSplineWrapper consumes it
                # duck-typed, through theta_mod_2pi() alone.
                WKB_theta_phase = _build_phase(source, WKB_data, "Gk WKB phase")

                WKB_Gk = GkWKBSplineWrapper(
                    WKB_theta_phase,
                    lambda log_z: exp(_log_amplitude_spline(log_z)),
                    None,
                    "Gk WKB",
                    max_z.z,
                    min_z.z,
                )

                WKB_region = (max_z.z, min_z.z)

                # the declared points inside the WKB region, from the cosmology's declaration
                WKB_break_points = tuple(
                    float(u)
                    for u in _cosmology_break_points(
                        getattr(source.model_proxy.get(), "cosmology", None),
                        min_z.z,
                        max_z.z,
                        kind=BREAK_POINT_ALL,
                    )
                )

        self._functions = GkSourceFunctions(
            numeric_region=numeric_region,
            numeric_Gk=numeric_Gk,
            WKB_region=WKB_region,
            WKB_Gk=WKB_Gk,
            phase=WKB_theta_phase,
            sin_amplitude=WKB_sin_amplitude,
            type=self._type,
            quality=self._quality,
            crossover_z=self._crossover_z,
            break_points=WKB_break_points,
        )

    def _report_missing_data(self, label, source, data, max_z, min_z):
        print("!! ERROR (GkSource.create_functions)")
        print(
            f"     ** {label} missing: intended region = ({max_z.z:.5g}, {min_z.z:.5g}), but available only between ({data[-1].z_source.z:.5g}, {data[0].z_source.z:.5g})"
        )
        print(
            f"        GkSource (store_id={self.store_id}): z_response = {source.z_response.z:.5g} (store_id={source.z_response.store_id}), type = {self._type}, quality label = {self._quality}"
        )
        z_source_limit = sqrt(
            source._k_exit.z_exit_subh_e3 * source._k_exit.z_exit_subh_e4
        )
        print(
            f"        k = {source._k_exit.k.k_inv_Mpc:.5g}/Mpc, z_exit = {source._k_exit.z_exit:.5g}, z_source_limit = {z_source_limit:.5g}"
        )
        df = source.values_as_DataFrame()
        df.to_csv(
            f"GkSourcePolicyData-create_functions-ERRORDATA-GkSource-{source.store_id}.csv",
            header=True,
            index=False,
        )
        raise RuntimeError(
            f"GkSource.create_functions: {label} missing = intended region = ({max_z.z:.5g}, {min_z.z:.5g}), but available only between ({data[-1].z_source.z:.5g}, {data[0].z_source.z:.5g})."
        )
