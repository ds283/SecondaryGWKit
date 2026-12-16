from collections import namedtuple
from math import fabs, sin
from typing import Iterable, List, Optional, Tuple

import pandas as pd
import ray
from ray import ObjectRef

from ComputeTargets.BackgroundModel import BackgroundModel, ModelProxy
from ComputeTargets.GkNumericIntegration import GkNumericValue
from ComputeTargets.GkWKBIntegration import GkWKBValue
from CosmologyConcepts import wavenumber_exit_time, redshift, wavenumber, redshift_array
from datastorekit import DatastoreObject
from LiouvilleGreen.constants import TWO_PI
from MetadataConcepts import store_tag
from Units import check_units
from config.defaults import (
    DEFAULT_ABS_TOLERANCE,
    DEFAULT_FLOAT_PRECISION,
)

_NumericData = namedtuple("NumericData", ["G", "Gprime"])
_WKBData = namedtuple(
    "WKBData",
    [
        "theta_mod_2pi",
        "theta_div_2pi",
        "theta",
        "raw_theta_div_2pi",
        "raw_theta",
        # the small part of the phase the producer stored, theta + k tau.delta(z_init, z_response)
        # (prompts/levin-phase-floor prompt 06; since handover prompt 23 c_j + delta_j - R_a + R
        # on the source object's piece j): what
        # GkSourcePolicyData._build_phase forms phi from. None for a store written before it
        "theta_residual",
        "H_ratio",
        "sin_coeff",
        "cos_coeff",
        "z_init",  # if not None, shows that this WKB data point was obtained from a GkNumericIntegration initial condition
        "G_WKB",
        "new_G_WKB",
        "abs_G_WKB_err",
        "rel_G_WKB_err",
        # the exact phase's per-sample readings (handover prompt 23): the amplitude
        # B_j sqrt(H_a/H) omega^-1/2 at z_response of the source's object, the exact omega there,
        # and which piece of that object the response redshift is on. The consumer splines the
        # amplitude's logarithm across sources (GkSourcePolicyData._create_functions)
        "amplitude",
        "omega",
        "piece_index",
    ],
)

DEFAULT_G_WKB_DIFF_REL_TOLERANCE = 1e-2
DEFAULT_G_WKB_DIFF_ABS_TOLERANCE = 1e-3


# prompts/datastore-integrity, prompt 09b (board item K6). A GkSource for (k, z_response) is
# assembled, for each z_source of its grid, from the value at z_response of one GkNumericIntegration,
# one GkWKBIntegration, or both. Those integration rows are its parents, and they are a *set*: one
# member (z_source serial, numeric serial or None, WKB serial or None) per z_source. The set is the
# GkSource's lookup key (through a digest of it, ObjectFactories/GkSource.py) and is
# recorded in the GkSource_parents table. These are the only functions that form one, so that
# main.py's stages, compute() and assemble_GkSource_values cannot form it differently.
GkSourceParentSet = Tuple[Tuple[int, Optional[int], Optional[int]], ...]


def _is_serial(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def GkSource_parent_set(members: Iterable) -> GkSourceParentSet:
    """
    The canonical form of a GkSource's parent set: a tuple of (z_source serial, GkNumericIntegration
    serial or None, GkWKBIntegration serial or None), sorted by z_source serial.

    Raises ValueError for a member that is not a triple of serials, for a z_source named twice, and
    for a member with neither parent (a z_source assembled from nothing is not a member).
    """
    out = []
    seen = set()
    for member in members:
        try:
            z_source_serial, numeric_serial, wkb_serial = member
        except (TypeError, ValueError):
            raise ValueError(
                f"GkSource: a parent-set member is (z_source serial, numeric serial or None, WKB "
                f"serial or None), not {member!r}"
            )
        if not _is_serial(z_source_serial):
            raise ValueError(
                f"GkSource: a parent-set member's z_source is a redshift serial, not "
                f"{z_source_serial!r}"
            )
        for parent in (numeric_serial, wkb_serial):
            if parent is not None and not _is_serial(parent):
                raise ValueError(
                    f"GkSource: a parent-set member names its integration rows by serial, not "
                    f"{parent!r} (z_source serial={z_source_serial})"
                )
        if numeric_serial is None and wkb_serial is None:
            raise ValueError(
                f"GkSource: the parent-set member at z_source serial={z_source_serial} names "
                f"neither a numeric nor a WKB row"
            )
        if z_source_serial in seen:
            raise ValueError(
                f"GkSource: the parent set names z_source serial={z_source_serial} twice"
            )
        seen.add(z_source_serial)
        out.append((z_source_serial, numeric_serial, wkb_serial))
    return tuple(sorted(out, key=lambda m: m[0]))


def _value_parent(value, kind: str, z_source: redshift) -> int:
    """The serial of the integration a value was read from, which GkNumericValue.read_batch and
    GkWKBValue.read_batch attach to each value they return (prompt 09b)."""
    serial = getattr(value, "_parent_serial", None)
    if serial is None:
        raise RuntimeError(
            f"GkSource: the {kind} value at z_source={z_source.z:.5g} (store_id="
            f"{z_source.store_id}) does not say which integration it was read from, so the "
            f"GkSource it is assembled into could not record its parents"
        )
    return serial


def GkSource_parent_set_of_values(
    z_sample: redshift_array, numeric_data, WKB_data
) -> GkSourceParentSet:
    """
    The parent set that assembling ``numeric_data`` and ``WKB_data`` (maps from z_source serial to
    GkNumericValue / GkWKBValue) over ``z_sample`` would use: for each z_source of the sample, the
    integrations its numeric and WKB values were read from. A z_source with neither is left out,
    exactly as assemble_GkSource_values reads only the z_sources of its sample.
    """
    members = []
    for z_source in z_sample:
        numeric = numeric_data.get(z_source.store_id, None)
        WKB = WKB_data.get(z_source.store_id, None)
        if numeric is None and WKB is None:
            continue
        members.append(
            (
                z_source.store_id,
                (
                    _value_parent(numeric, "numeric", z_source)
                    if numeric is not None
                    else None
                ),
                _value_parent(WKB, "WKB", z_source) if WKB is not None else None,
            )
        )
    return GkSource_parent_set(members)


def GkSource_parent_set_of_serials(
    z_sample: redshift_array, numeric_parents, WKB_parents
) -> GkSourceParentSet:
    """
    As ``GkSource_parent_set_of_values``, from maps z_source serial -> integration serial, which is
    what the serial-only form of the two value reads returns (``parents_only``, prompt 09b).
    """
    members = []
    for z_source in z_sample:
        numeric = numeric_parents.get(z_source.store_id, None)
        WKB = WKB_parents.get(z_source.store_id, None)
        if numeric is None and WKB is None:
            continue
        members.append((z_source.store_id, numeric, WKB))
    return GkSource_parent_set(members)


def GkSource_parents_differ(a: GkSourceParentSet, b: GkSourceParentSet) -> List[int]:
    """The z_source serials at which two parent sets differ, sorted."""
    left = {m[0]: m[1:] for m in a}
    right = {m[0]: m[1:] for m in b}
    return sorted(z for z in set(left) | set(right) if left.get(z) != right.get(z))


@ray.remote
def assemble_GkSource_values(
    k_exit: wavenumber_exit_time,
    z_response: redshift,
    z_sample: redshift_array,
    numeric_data,
    WKB_data,
):
    values = []

    # work through the z_sample array, and check whether there is any numeric or WKB data for each sample point.
    # We do this in reverse order (from low to high redshift). This is done so that we can try to smooth the phase function.
    # It will have step-like discontinuities due to the way we calculate it.
    had_theta_last_step: Optional[float] = None
    last_z_for_theta: Optional[redshift] = None
    current_2pi_block_subtraction: Optional[int] = None
    current_2pi_block: Optional[int] = None

    last_theta_mod_2pi: Optional[float] = None
    last_theta_div_2pi: Optional[float] = None

    # track whether we have seen a WKB data point
    # generally, we expect that the WKB region should be continuous; we use this as a validation step to test for
    # possible trouble in the numerical solution
    seen_WKB: bool = False

    # track whether we are in the "primary" contiguous WKB region (the one that extends to lowest redshift)
    in_primary_WKB_region: Optional[bool] = None
    primary_WKB_largest_z: Optional[redshift] = None

    # track the latest redshift for which we have numerical information
    numeric_smallest_z: Optional[redshift] = None

    lowest_z = z_sample.min

    # the integration rows each value below is assembled from: the record of exactly what was
    # assembled, which store() writes to GkSource_parents (prompts/datastore-integrity, prompt 09b)
    assembled_parents = []

    # recall we work from LOW to HIGH redshift, hence we iterate through the reversed list
    for z_source in reversed(list(z_sample)):
        numeric: GkNumericValue = numeric_data.get(z_source.store_id, None)
        WKB: GkWKBValue = WKB_data.get(z_source.store_id, None)

        # If there is neither a WKB or a numerical data point, then this is an error. We cannot proceed.
        if numeric is None and WKB is None:
            raise RuntimeError(
                f"assemble_GkSource_values: no data supplied at redshift z_source={z_source.z:.5g} for k={k_exit.k.k_inv_Mpc}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
            )

        assembled_parents.append(
            (
                z_source.store_id,
                (
                    _value_parent(numeric, "numeric", z_source)
                    if numeric is not None
                    else None
                ),
                _value_parent(WKB, "WKB", z_source) if WKB is not None else None,
            )
        )

        # If we have both data points, ensure that their analytic estimates match.
        if numeric is not None and WKB is not None:
            if (
                fabs(numeric.analytic_G_rad - WKB.analytic_G_rad)
                > DEFAULT_ABS_TOLERANCE
            ):
                raise RuntimeError(
                    f"assemble_GkSource_values: analytic G (radiation) values unexpectedly differ between numeric and WKB data values by a large amount at z_source={z_source.z:.5g} for k={k_exit.k.k_inv_Mpc}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id}): numeric={numeric.analytic_G_rad}, WKB={WKB.analytic_G_rad}"
                )

            if (
                fabs(numeric.analytic_Gprime_rad - WKB.analytic_Gprime_rad)
                > DEFAULT_ABS_TOLERANCE
            ):
                raise RuntimeError(
                    f"assemble_GkSource_values: analytic Gprime (radiation) values unexpectedly differ between numeric and WKB data values by a large amount at z_source={z_source.z:.5g} for k={k_exit.k.k_inv_Mpc}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id}): numeric={numeric.analytic_Gprime_rad}, WKB={WKB.analytic_Gprime_rad}"
                )

        # If we have a WKB data point, check that the response redshift is in the expected region where z_response < z_e3 for this k-mode
        if WKB is not None and z_response.z >= k_exit.z_exit_subh_e3:
            print(
                f"!! WARNING (assemble_GkSource_values): WKB value detected for k={k_exit.k.k_inv_Mpc}/Mpc (store_id={k_exit.store_id}) for z_response less than 3 e-folds inside the horizon"
            )
            print(
                f"|  -- z_e3={k_exit.z_exit_subh_e3:.5g}, z_source={z_source.z:.5g} (store_id={z_source.store_id})), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
            )

        theta_div_2pi: Optional[int] = WKB.theta_div_2pi if WKB is not None else None
        theta_mod_2pi: Optional[float] = WKB.theta_mod_2pi if WKB is not None else None
        rectified_theta_div_2pi: Optional[int] = None
        abs_err: Optional[float] = None
        rel_err: Optional[float] = None
        new_G_WKB: Optional[float] = None

        # We need to adjust theta to produce a smooth, monotonic function of redshift.
        # The Levin quadrature method relies on representing the oscillations of G_k(z, z') using a smooth function.
        # With our current way of calculating theta, the phase gets increasingly negative as the response time
        # becomes much later than the source time. For fixed redshift, therefore, the phase is small at low
        # source redshift, becoming more negative at high source redshift. Hence the phase is a (perhaps monotone)
        # increasing function of time.

        # The main idea is to keep track of the current value of theta div 2pi and theta mod 2pi.
        # If the next value of theta mod 2pi is less negative than the current one (bearing in mind that
        # we work from low redshift to high redshift, and also that we take theta mod 2pi to be negative)
        # then there is a possibility that we have moved into the next block.
        # Mathematically this is what should happen, because theta_WKB should be a monotone increasing
        # function. But in practice, if the current theta is quite close to the last one, then doing so would
        # entail nearly a 2pi discontinuity. In this case, it is more likely that we are seeing a small "jitter".
        # We need to set a tolerance to determine where we think there is more likely jitter, and where there is
        # a genuine progression.

        if theta_mod_2pi is not None:
            # warn if the region in which we have WKB data is (seemingly) not contiguous
            # note we do not need to be too concerned if this happens in the region between 3 and 5 e-folds inside the horizon where the analytic and
            # numerical solutions overlap.
            # In this region, the place where we cut the numerical solution to provide initial data for the WKB calculation can vary depending on
            # z_source. So for some z_source we will have data at a given z_response, and for others we won't. This can cause the WKB region
            # to appear non-contiguous.
            if (
                z_response.z < k_exit.z_exit_subh_e4
                and had_theta_last_step is not True
                and seen_WKB
            ):
                print(
                    f"!! WARNING (assemble_GkSource_values): WKB region apparently non-contiguous at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )
                if last_z_for_theta is not None:
                    print(
                        f"|  -- last theta value seen at redshift z_source={last_z_for_theta.z:.5g} (store_id={last_z_for_theta.store_id}) | z_e3 = {k_exit.z_exit_subh_e3:.5g}"
                    )
                print(
                    f"|  -- last_theta_mod_2pi={last_theta_mod_2pi:.5g}, rectified_theta_div_2pi={rectified_theta_div_2pi}"
                )

            if last_theta_mod_2pi is None:
                # this is the first time we have seen a theta value. Start in the fundamental block (-2pi, 0].

                current_2pi_block_subtraction = theta_div_2pi
                current_2pi_block = 0
                rectified_theta_div_2pi = 0

                # if this is also the lowest source redshift, we can begin counting up the primary WKB region.
                # Otherwise, if the lowest source redshift has no WKB data, there is no WKB primary region.
                # Instead, we have to rely on the numerical region going all the way down the z_min.
                # (There will probably always be *some* k-modes/z_source combinations for which WKB data does not
                # go all the way down to the lowest z_source. WKB data are missing only for z_response values that lie
                # between z_source and z_init, the time of the initial condition computed from a GkNumericIntegration instance.
                # Since there will typically be *some* response redshifts in this missing window, there wll also be some
                # GkSource instances that also miss it.
                if z_source.store_id == lowest_z.store_id:
                    in_primary_WKB_region = True

            else:
                if current_2pi_block_subtraction is None:
                    raise RuntimeError(
                        f"assemble_GkSource_values: current_2pi_block_subtraction should not be None at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                    )
                if current_2pi_block is None:
                    raise RuntimeError(
                        f"assemble_GkSource_values: current_2pi_block should not be None at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                    )

                # if the 2pi block read from the data is less negative than our current one, we interpret this as a discontinuity.
                # we adjust the current subtraction to bring 2pi block into alignment with our current one.

                # note: in principle, discontinuities could occur in either sense, either with theta_div_2pi jumping suddenly up or down.
                # But in practice, because of the way we calculate theta, the most significant discontinuities seem to occur with theta_div_2pi
                # jumping *up*, which helpfully makes them easier to spot
                last_theta = TWO_PI * last_theta_div_2pi + last_theta_mod_2pi
                theta = TWO_PI * theta_div_2pi + theta_mod_2pi
                if theta > last_theta:
                    # we interpret this condition as a possible discontinuity
                    # attempt to align the phase blocks to produce as smooth a curve as possible
                    delta_theta_mod_2pi = theta_mod_2pi - last_theta_mod_2pi

                    # do we produce a closer result by staying in the current 2pi block, or by going up one, or by going down one?
                    delta_theta_mod_2pi_0 = fabs(delta_theta_mod_2pi)
                    delta_theta_mod_2pi_p1 = fabs(delta_theta_mod_2pi + TWO_PI)
                    delta_theta_mod_2pi_m1 = fabs(delta_theta_mod_2pi - TWO_PI)

                    jump_options = [
                        (delta_theta_mod_2pi_0, 0),
                        (delta_theta_mod_2pi_p1, +1),
                        (delta_theta_mod_2pi_m1, -1),
                    ]
                    best_option = min(jump_options, key=lambda x: x[0])
                    best_jump = best_option[1]

                    rectified_theta_div_2pi = current_2pi_block + best_jump

                    # adjust current subtraction to match value our chosen value of theta_div_2pi
                    current_2pi_block_subtraction = (
                        theta_div_2pi - rectified_theta_div_2pi
                    )

                else:
                    # baseline is that the rectified value of theta div 2pi is the current value minus the current subtraction:
                    rectified_theta_div_2pi = (
                        theta_div_2pi - current_2pi_block_subtraction
                    )

                current_2pi_block = rectified_theta_div_2pi

            # remember our current values of theta div 2pi and theta mod 2pi for the next step in the algorithm
            last_theta_mod_2pi = theta_mod_2pi
            last_theta_div_2pi = theta_div_2pi

            seen_WKB = True
            had_theta_last_step = True
            last_z_for_theta = z_source

            if in_primary_WKB_region and (
                primary_WKB_largest_z is None or z_source.z > primary_WKB_largest_z.z
            ):
                primary_WKB_largest_z = z_source

            # check that we are able to build the WKB solution from the data available. The
            # amplitude is positive by construction (GkWKBIntegration: B is a square root), and
            # the consumer splines its logarithm, so one that is not is refused here, loudly
            if WKB.amplitude is None or not WKB.amplitude > 0.0:
                raise RuntimeError(
                    f"assemble_GkSource_values: cannot process WKB phase because the amplitude is not positive or missing (amplitude={WKB.amplitude!r}) at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )

            if WKB.omega is None or not WKB.omega > 0.0:
                raise RuntimeError(
                    f"assemble_GkSource_values: cannot process WKB phase because the exact omega is not positive or missing (omega={WKB.omega!r}) at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )

            if WKB.H_ratio is None or WKB.H_ratio < 0.0:
                raise RuntimeError(
                    f"assemble_GkSource_values: cannot process WKB phase because H_ratio is negative or missing at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )

            if WKB.sin_coeff is None or WKB.cos_coeff is None:
                raise RuntimeError(
                    f"assemble_GkSource_values: cannot process WKB phase because at least of the sin/cos coefficients are missing at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )

            # defensively, test whether this has significantly changed the result
            # it should not, but this way we should catch any inadvertent errors. Since handover
            # prompt 23 G = amplitude sin(Theta) on the source object's piece (the amplitude
            # carries B_j and the exact omega; cos_coeff is zero)
            new_G_WKB = WKB.amplitude * sin(theta_mod_2pi)

            # if the fractional error is too large, treat as an exception, so that we cannot silently
            # write meaningless results into the datastore
            if fabs(WKB.G_WKB) < DEFAULT_ABS_TOLERANCE:
                abs_err = abs(new_G_WKB - WKB.G_WKB)
                # test abs difference
                if abs_err > DEFAULT_G_WKB_DIFF_ABS_TOLERANCE:
                    print(
                        f"!! WARNING (assemble_GkSource_values): rectified G_WKB differs from original G_WKB by an unexpectedly large amount at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id}) | old G_WKB={WKB.G_WKB:.7g}, new G_WKB={new_G_WKB:.7g}, abserr={abs_err:.3g}"
                    )
                    print(
                        f"|    -- WKB.theta_mod_2pi={WKB.theta_mod_2pi:.5g}, WKB.theta_div_2pi={WKB.theta_div_2pi}"
                    )
                    print(
                        f"|    -- WKB.amplitude={WKB.amplitude:.5g}, WKB.omega={WKB.omega:.5g}, WKB.piece_index={WKB.piece_index}"
                    )
            else:
                rel_err = fabs((new_G_WKB - WKB.G_WKB) / WKB.G_WKB)
                # test rel difference
                if rel_err > DEFAULT_G_WKB_DIFF_REL_TOLERANCE:
                    print(
                        f"!! WARNING (assemble_GkSource_values): rectified G_WKB differs from original G_WKB by an unexpectedly large amount at z_source={z_source.z:.5g} (store_id={z_source.store_id}) for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id}) | old G_WKB={WKB.G_WKB:.7g}, new G_WKB={new_G_WKB:.7g}, relerr={rel_err:.3g}"
                    )
                    print(
                        f"|    -- WKB.theta_mod_2pi={WKB.theta_mod_2pi:.5g}, WKB.theta_div_2pi={WKB.theta_div_2pi}"
                    )
                    print(
                        f"|    -- WKB.amplitude={WKB.amplitude:.5g}, WKB.omega={WKB.omega:.5g}, WKB.piece_index={WKB.piece_index}"
                    )

        else:
            # leave last_theta_mod_2pi and current_2pi_block_subtraction alone.
            # We can re-use their values later if needed.
            had_theta_last_step = False

            if in_primary_WKB_region:
                in_primary_WKB_region = False

        if numeric is not None:
            if numeric_smallest_z is None or z_source.z < numeric_smallest_z.z:
                numeric_smallest_z = z_source

        values.append(
            GkSourceValue(
                None,
                z_source=z_source,
                G=numeric.G if numeric is not None else None,
                Gprime=numeric.Gprime if numeric is not None else None,
                theta_mod_2pi=theta_mod_2pi,
                theta_div_2pi=rectified_theta_div_2pi,
                raw_theta_div_2pi=theta_div_2pi,
                # carried through unchanged: phi_G is formed from it, with the 2pi wraps of
                # deltaTheta unwrapped there, in GkSourcePolicyData._build_phase, which has the tau
                # table this function does not (prompts/levin-phase-floor prompt 06)
                theta_residual=WKB.theta_residual if WKB is not None else None,
                H_ratio=WKB.H_ratio if WKB is not None else None,
                sin_coeff=WKB.sin_coeff if WKB is not None else None,
                cos_coeff=WKB.cos_coeff if WKB is not None else None,
                z_init=WKB.z_init if WKB is not None else None,
                G_WKB=WKB.G_WKB if WKB is not None else None,
                amplitude=WKB.amplitude if WKB is not None else None,
                omega=WKB.omega if WKB is not None else None,
                piece_index=WKB.piece_index if WKB is not None else None,
                new_G_WKB=new_G_WKB,
                abs_G_WKB_err=abs_err,
                rel_G_WKB_err=rel_err,
                omega_WKB_sq=(
                    numeric.omega_WKB_sq
                    if numeric is not None
                    else WKB.omega_WKB_sq if WKB is not None else None
                ),
                WKB_criterion=(
                    numeric.WKB_criterion
                    if numeric is not None
                    else WKB.WKB_criterion if WKB is not None else None
                ),
                analytic_G_rad=(
                    numeric.analytic_G_rad
                    if numeric is not None
                    else WKB.analytic_G_rad if WKB is not None else None
                ),
                analytic_Gprime_rad=(
                    numeric.analytic_Gprime_rad
                    if numeric is not None
                    else WKB.analytic_Gprime_rad if WKB is not None else None
                ),
                analytic_G_w=(
                    numeric.analytic_G_w
                    if numeric is not None
                    else WKB.analytic_G_w if WKB is not None else None
                ),
                analytic_Gprime_w=(
                    numeric.analytic_Gprime_w
                    if numeric is not None
                    else WKB.analytic_Gprime_w if WKB is not None else None
                ),
            )
        )

    if numeric_smallest_z is None:
        if primary_WKB_largest_z is None:
            print(
                f"!! WARNING (assemble_GkSource_values): for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
            )
            print(f"|    -- no numeric region or primary WKB region was detected")
        elif primary_WKB_largest_z.z < z_sample.max.z - DEFAULT_FLOAT_PRECISION:
            print(
                f"!! WARNING (assemble_GkSource_values): for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
            )
            print(
                f"|    -- no numeric values for G_k(z,z') were detected, but largest source redshift in primary WKB region appears to be z_max={primary_WKB_largest_z.z:.5g} (store_id={primary_WKB_largest_z.store_id})"
            )

    else:
        if primary_WKB_largest_z is None:
            if numeric_smallest_z.z > z_sample.min.z + DEFAULT_FLOAT_PRECISION:
                print(
                    f"!! WARNING (assemble_GkSource_values): for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )
                print(
                    f"|    -- no WKB values for G_k(z,z') were detected, but smallest numeric source redshift appears to be z_max={numeric_smallest_z.z:.5g} (store_id={numeric_smallest_z.store_id})"
                )
        else:
            if numeric_smallest_z.z > primary_WKB_largest_z.z + DEFAULT_FLOAT_PRECISION:
                print(
                    f"!! WARNING (assemble_GkSource_values): for k={k_exit.k.k_inv_Mpc:.5g}/Mpc (store_id={k_exit.store_id}), z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                )
                print(
                    f"|    -- smallest detected numeric source redshift z_min={numeric_smallest_z.z:.5g} (store_id={numeric_smallest_z.store_id}) is larger than largest detected source redshift in primary WKB region z_max={primary_WKB_largest_z.z:.5g} (store_id={primary_WKB_largest_z.store_id})"
                )

    return {
        "values": values,
        "numeric_smallest_z": numeric_smallest_z,
        "primary_WKB_largest_z": primary_WKB_largest_z,
        "parents": GkSource_parent_set(assembled_parents),
    }


class GkSource(DatastoreObject):
    def __init__(
        self,
        payload,
        model: ModelProxy,
        k: wavenumber_exit_time,
        z_response: redshift,
        z_sample: Optional[redshift_array] = None,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
        parents: Optional[Iterable] = None,
        labels_only: bool = False,
    ):
        k_wavenumber: wavenumber = k.k
        check_units(k_wavenumber, model)

        # the parent set the object is keyed on (prompts/datastore-integrity, prompt 09b): for each
        # z_source, the GkNumericIntegration and GkWKBIntegration rows its value is assembled from.
        # An object to be computed names it; labels_only is the reader mode's parentless miss
        # (D1), which names none and cannot be computed
        if labels_only and parents is not None:
            raise ValueError(
                "GkSource: both a parent set and labels_only were given; an object keyed on its "
                "parents names them, and the reader mode names none"
            )
        if payload is None and not labels_only and parents is None:
            raise ValueError(
                "GkSource: an object to be computed must name the parent set it is keyed on "
                "(parents=...): the Gk numeric and WKB rows it is assembled from"
            )
        self._labels_only = labels_only
        self._parents: Optional[GkSourceParentSet] = (
            GkSource_parent_set(parents) if parents is not None else None
        )

        # what compute() actually assembled, recorded by store() and written by the factory to
        # GkSource_parents
        self._assembled_parents: Optional[GkSourceParentSet] = None

        self._z_sample = z_sample

        self._model_proxy = model
        self._k_exit = k
        self._z_response = z_response

        self._label = label
        self._tags = tags if tags is not None else []

        # No accuracy parameter, and since prompt 05 of prompts/tolerance-convergence none in the
        # datastore lookup key either: compute() calls assemble_GkSource_values, which stitches
        # the numeric and WKB results together and integrates nothing. The atol/rtol pair this
        # object used to carry reached no solver and described nothing.

        if payload is not None:
            DatastoreObject.__init__(self, payload["store_id"])
            self._values = payload["values"]

            self._numeric_smallest_z = payload["numeric_smallest_z"]
            self._primary_WKB_largest_z = payload["primary_WKB_largest_z"]

            self._metadata = payload["metadata"]

        else:
            DatastoreObject.__init__(self, None)
            self._values = None

            self._numeric_smallest_z = None
            self._primary_WKB_largest_z = None

            self._metadata = {}

        self._values_df = None
        self._compute_ref = None

        if self._z_sample is not None:
            z_response_float = float(z_response)
            # check that each source redshift is earlier than the specified response redshift
            for z in self._z_sample:
                z_float = float(z)

                if z_float < z_response_float:
                    raise ValueError(
                        f"GkSource: source redshift sample point z={z_float:.5g} exceeds response redshift z={z_response_float:.5g}"
                    )

    @property
    def k(self) -> wavenumber:
        return self._k_exit.k

    @property
    def model_proxy(self) -> ModelProxy:
        return self._model_proxy

    @property
    def z_response(self) -> redshift:
        return self._z_response

    @property
    def z_sample(self) -> redshift_array:
        return self._z_sample

    @property
    def label(self) -> str:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

    @property
    def parents(self) -> Optional[GkSourceParentSet]:
        """The parent set this object is keyed on: for a stored object, the set its row records;
        None for the reader mode's parentless miss."""
        return self._parents

    @property
    def assembled_parents(self) -> Optional[GkSourceParentSet]:
        """The parent set compute() assembled the values from, once store() has collected them;
        None before."""
        return self._assembled_parents

    @property
    def labels_only(self) -> bool:
        return self._labels_only

    @property
    def numeric_smallest_z(self) -> Optional[redshift]:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        return self._numeric_smallest_z

    @property
    def primary_WKB_largest_z(self) -> Optional[redshift]:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        return self._primary_WKB_largest_z

    @property
    def metadata(self) -> dict:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        return self._metadata

    @property
    def values(self) -> List:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError("GkSource: values read but _do_not_populate is set")

        if self._values is None:
            raise RuntimeError("values have not yet been populated")
        return self._values

    def values_as_DataFrame(self) -> pd.DataFrame:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError("GkSource: values read but _do_not_populate is set")

        if self._values is None:
            raise RuntimeError("values have not yet been populated")

        if self._values_df is None:
            self._create_values_df()

        return self._values_df

    def _create_values_df(self):
        model: BackgroundModel = self._model_proxy.get()

        z_source_store_id_col = [value.z_source.store_id for value in self._values]
        z_source_col = [value.z_source.z for value in self._values]
        z_source_efolds_subh_col = [
            model.efolds_subh(self._k_exit.k, value.z_source) for value in self._values
        ]
        has_numeric_col = [value.has_numeric for value in self._values]
        G_col = [value.numeric.G for value in self._values]
        Gprime_col = [value.numeric.Gprime for value in self._values]
        has_WKB_col = [value.has_WKB for value in self._values]
        theta_mod_2pi_col = [value.WKB.theta_mod_2pi for value in self._values]
        theta_div_2pi_col = [value.WKB.theta_div_2pi for value in self._values]
        theta_col = [value.WKB.theta for value in self._values]
        raw_theta_div_2pi_col = [value.WKB.raw_theta_div_2pi for value in self._values]
        raw_theta_col = [value.WKB.raw_theta for value in self._values]
        H_ratio_col = [value.WKB.H_ratio for value in self._values]
        sin_coeff_col = [value.WKB.sin_coeff for value in self._values]
        cos_coeff_col = [value.WKB.cos_coeff for value in self._values]
        z_init_col = [value.WKB.z_init for value in self._values]
        G_WKB_col = [value.WKB.G_WKB for value in self._values]
        amplitude_col = [value.WKB.amplitude for value in self._values]
        omega_col = [value.WKB.omega for value in self._values]
        piece_index_col = [value.WKB.piece_index for value in self._values]
        new_G_WKB_col = [value.WKB.new_G_WKB for value in self._values]
        abs_G_WKB_err_col = [value.WKB.abs_G_WKB_err for value in self._values]
        rel_G_WKB_err_col = [value.WKB.rel_G_WKB_err for value in self._values]
        omega_WKB_sq_col = [value.omega_WKB_sq for value in self._values]
        WKB_criterion_col = [value.WKB_criterion for value in self._values]
        analytic_G_rad_col = [value.analytic_G_rad for value in self._values]
        analytic_Gprime_rad_col = [value.analytic_Gprime_rad for value in self._values]
        analytic_G_w_col = [value.analytic_G_w for value in self._values]
        analytic_Gprime_w_col = [value.analytic_Gprime_w for value in self._values]

        df = pd.DataFrame.from_dict(
            {
                "z_source_store_id": z_source_store_id_col,
                "z_source": z_source_col,
                "z_source_efolds_subh": z_source_efolds_subh_col,
                "has_numeric": has_numeric_col,
                "G": G_col,
                "Gprime": Gprime_col,
                "has_WKB": has_WKB_col,
                "theta_mod_2pi": theta_mod_2pi_col,
                "theta_div_2pi": theta_div_2pi_col,
                "theta": theta_col,
                "raw_theta_div_2pi": raw_theta_div_2pi_col,
                "raw_theta": raw_theta_col,
                "H_ratio": H_ratio_col,
                "sin_coeff": sin_coeff_col,
                "cos_coeff": cos_coeff_col,
                "z_init": z_init_col,
                "G_WKB": G_WKB_col,
                "amplitude": amplitude_col,
                "omega": omega_col,
                "piece_index": piece_index_col,
                "new_G_WKB": new_G_WKB_col,
                "abs_G_WKB_err": abs_G_WKB_err_col,
                "rel_G_WKB_err": rel_G_WKB_err_col,
                "omega_WKB_sq": omega_WKB_sq_col,
                "WKB_criterion": WKB_criterion_col,
                "analytic_G_rad": analytic_G_rad_col,
                "analytic_Gprime_rad": analytic_Gprime_rad_col,
                "analytic_G_w": analytic_G_w_col,
                "analytic_Gprime_w": analytic_Gprime_w_col,
            }
        )

        df.sort_values(by="z_source", ascending=False, inplace=True, ignore_index=True)
        self._values_df = df

    def compute(self, payload, label: Optional[str] = None):
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError("GkSource: compute() called but _do_not_populate is set")

        if self._values is not None:
            raise RuntimeError("values have already been computed")

        if self._z_response is None or self._z_sample is None:
            raise RuntimeError(
                "Object has not been configured correctly for a concrete calculation (z_response or z_sample is missing). It can only represent a query."
            )

        if self._labels_only or self._parents is None:
            raise RuntimeError(
                "GkSource: compute() called on an object that names no parent set (the reader "
                "mode's labels_only miss). It can only represent a query."
            )

        if len(self._parents) == 0:
            raise ValueError(
                "GkSource: compute() called with an empty parent set; a GkSource is assembled "
                "from at least one Gk numeric or WKB row"
            )

        # a derived row is keyed on the rows its compute() receives, so they must be the rows it
        # was made to be keyed under (prompts/datastore-integrity, prompt 09b)
        handed = GkSource_parent_set_of_values(
            self._z_sample, payload["numeric"], payload["WKB"]
        )
        if handed != self._parents:
            differ = GkSource_parents_differ(handed, self._parents)
            raise RuntimeError(
                "GkSource: compute() was handed Gk rows other than the parent set this source is "
                f"keyed on (k store_id={self._k_exit.store_id}, z_response store_id="
                f"{self._z_response.store_id}): they differ at {len(differ)} z_source serial(s), "
                f"e.g. {differ[:5]}"
            )

        # replace label if specified
        if label is not None:
            self._label = label

        # currently we have nothing to do here
        self._compute_ref = assemble_GkSource_values.remote(
            self._k_exit,
            self._z_response,
            self._z_sample,
            payload["numeric"],
            payload["WKB"],
        )
        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "GkSource: store() called, but no compute() is in progress"
            )

        # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        # if not, return None
        if len(resolved) == 0:
            return None

        payload = ray.get(self._compute_ref)
        self._compute_ref = None

        self._values = payload["values"]
        self._numeric_smallest_z = payload["numeric_smallest_z"]
        self._primary_WKB_largest_z = payload["primary_WKB_largest_z"]

        # the rows the values were assembled from, as assemble_GkSource_values recorded them
        self._assembled_parents = payload["parents"]


class GkSourceValue(DatastoreObject):
    def __init__(
        self,
        store_id: int,
        z_source: redshift,
        G: Optional[float] = None,
        Gprime: Optional[float] = None,
        theta_mod_2pi: Optional[float] = None,
        theta_div_2pi: Optional[int] = None,
        raw_theta_div_2pi: Optional[int] = None,
        H_ratio: Optional[float] = None,
        sin_coeff: Optional[float] = None,
        cos_coeff: Optional[float] = None,
        G_WKB: Optional[float] = None,
        new_G_WKB: Optional[float] = None,
        abs_G_WKB_err: Optional[float] = None,
        rel_G_WKB_err: Optional[float] = None,
        omega_WKB_sq: Optional[float] = None,
        WKB_criterion: Optional[float] = None,
        analytic_G_rad: Optional[float] = None,
        analytic_Gprime_rad: Optional[float] = None,
        analytic_G_w: Optional[float] = None,
        analytic_Gprime_w: Optional[float] = None,
        z_init: Optional[float] = None,
        theta_residual: Optional[float] = None,
        amplitude: Optional[float] = None,
        omega: Optional[float] = None,
        piece_index: Optional[int] = None,
    ):
        DatastoreObject.__init__(self, store_id)

        self._z_source = z_source

        numeric_flags = [G is not None, Gprime is not None]
        has_numeric = any(numeric_flags)
        all_numeric = all(numeric_flags)

        WKB_flags = [
            theta_mod_2pi is not None,
            theta_div_2pi is not None,
            H_ratio is not None,
            sin_coeff is not None,
            cos_coeff is not None,
            G_WKB is not None,
            amplitude is not None,
            omega is not None,
            piece_index is not None,
        ]
        has_WKB = any(WKB_flags)
        all_WKB = all(WKB_flags)

        def emit_value(values, attr):
            value = values[attr]
            if value is None:
                print(f"|    -- {attr} is missing")
                return

            if isinstance(value, float):
                print(f"|    -- {attr} = {value:.5g}")
                return

            print(f"|    -- {attr} = {value}")

        if has_numeric and not all_numeric:
            print(
                f"!! ERROR (GkSourceValue): only partial numeric data were supplied. Please supply all of G and Gprime."
            )
            attrs = {"G": G, "Gprime": Gprime}
            for attr in attrs:
                emit_value(attrs, attr)

            raise ValueError(
                "GkSourceValue: only partial numeric data were supplied. Please supply all of G and Gprime."
            )

        if has_WKB and not all_WKB:
            print(
                f"!! ERROR (GkSourceValue): only partial WKB data were supplied. Please supply all of theta_mod_2pi, theta_div_2pi, H_ratio, sin_coeff, cos_coeff, G_WKB, amplitude, omega and piece_index."
            )
            attrs = {
                "theta_mod_2pi": theta_mod_2pi,
                "theta_div_2pi": theta_div_2pi,
                "H_ratio": H_ratio,
                "sin_coeff": sin_coeff,
                "cos_coeff": cos_coeff,
                "G_WKB": G_WKB,
                "amplitude": amplitude,
                "omega": omega,
                "piece_index": piece_index,
            }
            for attr in attrs:
                emit_value(attrs, attr)

            raise ValueError(
                "GkSourceValue: only partial WKB data were supplied. Please supply all of theta_mod_2pi, theta_div_2pi, H_ratio, sin_coeff, cos_coeff, G_WKB, amplitude, omega and piece_index."
            )

        self._has_numeric = has_numeric
        self._has_WKB = has_WKB

        self._numeric_data = _NumericData(
            G=G,
            Gprime=Gprime,
        )

        self._WKB_data = _WKBData(
            theta_mod_2pi=theta_mod_2pi,
            theta_div_2pi=theta_div_2pi,
            theta=(
                TWO_PI * theta_div_2pi + theta_mod_2pi
                if theta_div_2pi is not None and theta_mod_2pi is not None
                else None
            ),
            raw_theta_div_2pi=raw_theta_div_2pi,
            theta_residual=theta_residual,
            raw_theta=(
                TWO_PI * raw_theta_div_2pi + theta_mod_2pi
                if raw_theta_div_2pi is not None and theta_mod_2pi is not None
                else None
            ),
            H_ratio=H_ratio,
            sin_coeff=sin_coeff,
            cos_coeff=cos_coeff,
            G_WKB=G_WKB,
            new_G_WKB=new_G_WKB,
            abs_G_WKB_err=abs_G_WKB_err,
            rel_G_WKB_err=rel_G_WKB_err,
            z_init=z_init,
            amplitude=amplitude,
            omega=omega,
            piece_index=piece_index,
        )

        self._omega_WKB_sq = omega_WKB_sq
        self._WKB_criterion = WKB_criterion

        self._analytic_G_rad = analytic_G_rad
        self._analytic_Gprime_rad = analytic_Gprime_rad

        self._analytic_G_w = analytic_G_w
        self._analytic_Gprime_w = analytic_Gprime_w

    @property
    def z_source(self) -> redshift:
        return self._z_source

    @property
    def has_numeric(self) -> bool:
        return self._has_numeric

    @property
    def numeric(self) -> _NumericData:
        return self._numeric_data

    @property
    def has_WKB(self) -> bool:
        return self._has_WKB

    @property
    def WKB(self) -> _WKBData:
        return self._WKB_data

    @property
    def omega_WKB_sq(self) -> Optional[float]:
        return self._omega_WKB_sq

    @property
    def WKB_criterion(self) -> Optional[float]:
        return self._WKB_criterion

    @property
    def analytic_G_rad(self) -> Optional[float]:
        return self._analytic_G_rad

    @property
    def analytic_Gprime_rad(self) -> Optional[float]:
        return self._analytic_Gprime_rad

    @property
    def analytic_G_w(self) -> Optional[float]:
        return self._analytic_G_w

    @property
    def analytic_Gprime_w(self) -> Optional[float]:
        return self._analytic_Gprime_w


class GkSourceProxy:
    def __init__(self, obj: GkSource):
        self._ref: ObjectRef = ray.put(obj)

        self._store_id: int = obj.store_id if obj.available else None
        self._k = obj.k

    @property
    def available(self) -> bool:
        return self._store_id is not None

    @property
    def store_id(self) -> int:
        return self._store_id

    @property
    def k(self) -> wavenumber:
        return self._k

    def get(self) -> GkSource:
        """
        The return value should only be held locally and not persisted, otherwise the entire
        BackgroundModel instance may be serialized when it is passed around by Ray.
        That would defeat the purpose of the proxy.
        :return:
        """
        return ray.get(self._ref)
