"""
The source time integral in a universe of constant w, as a stored object of its own.

WHAT IT COMPUTES. The same quantity as QuadSourceIntegral's `total`, for constant
w = c_s^2 = (1 - b)/(3(1 + b)): analytic_integral is the boxed R14 of docs/spec/04-source-integral.md. At
constant w, T_q, T_r and G are Bessel functions, which leaves integrals over conformal time of a product of three
of them. Those are done numerically, between finite limits, by scipy.quad at small eta and Levin above it. It is
not a closed form, and it is not only the radiation result: radiation is b = 0, which is what main.py asks for.

WHERE THE BACKGROUND ENTERS. Only in the conformal times of z_source_max and z_response: the limits, and the
argument of the functions outside the integral. H(z) is not followed in between. So on LambdaCDM or QCD this is
what the constant-w formula gives between the model's own conformal times: a comparison for `total`, and never
an input to it.

WHY ITS KEY NAMES NO OTHER STORED ROW. It uses no T, no G, no source and no policy, so a row depends on the
background model, b, the three wavenumbers, the two redshifts and the two tolerances, and on nothing else. The
wavenumbers are `wavenumber`s and not exit times, because no exit time is read: keyed on them, its rows would
be lost to a change in the tolerance of a root this calculation never uses.

WHAT CHECKS IT. ComputeTargets/tests/test_constant_w_source_integral.py compares it, at b = 0 and b = 0.2, with
Domenech's formula at finite conformal time (ComputeTargets/tests/domenech.py), which is the same integral
transcribed from his papers and evaluated by separate code.

See prompts/constant-w-integral/README.md.
"""

import time
from math import log, exp, pow, sqrt, pi, gamma
from typing import Optional, List, Sequence, Tuple

import numpy as np
import ray
from ray import ObjectRef
from scipy.special import yv, jv

from AdaptiveLevin import adaptive_levin_sincos
from ComputeTargets.BackgroundModel import BackgroundModel, ModelProxy, ModelFunctions
from CosmologyConcepts import wavenumber, redshift
from datastorekit import DatastoreObject
from LiouvilleGreen.three_bessel_integrals import BesselPhaseGroup
from MetadataConcepts import store_tag, tolerance
from Quadrature.simple_quadrature import simple_quadrature
from config.defaults import DEFAULT_FLOAT_PRECISION

# The Chebyshev order of the eight Levin calls of _three_bessel_Levin. The measurement behind 24 is
# recorded at the constant of the same name in ComputeTargets/QuadSourceIntegral.py, which covered
# these calls and the source integral's own.
CHEBYSHEV_ORDER = 24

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
    # ComputeTargets/phase_groups.py, used by QuadSourceIntegral's phase_group_Levin_integral, is a
    # different object and is deliberately not used here: it composes *cosmological* phase_spline objects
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


def evaluate_constant_w_source_integral(
    model: BackgroundModel,
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    z_response: redshift,
    z_source_max: redshift,
    b: float,
    Bessel_0pt5: dict,
    Bessel_2pt5: dict,
    atol: float,
    rtol: float,
) -> dict:
    """
    analytic_integral between z_source_max and z_response, as the payload of a
    ConstantWSourceIntegral. Ray-free; compute_constant_w_source_integral is the task.
    """
    # the Bessel phases must have been built at this b: below eta_cut the orders are recomputed from
    # b, so phases built at another would join two different integrals without a sign
    _check_bessel_order("Bessel_0pt5", Bessel_0pt5, 0.5 + b)
    _check_bessel_order("Bessel_2pt5", Bessel_2pt5, 2.5 + b)

    data = analytic_integral(
        model,
        k,
        q,
        r,
        z_response,
        max_z=z_source_max,
        min_z=z_response,
        b=b,
        Bessel_0pt5=Bessel_0pt5,
        Bessel_2pt5=Bessel_2pt5,
        rtol=rtol,
        atol=atol,
    )

    functions: ModelFunctions = model.functions
    return {
        "value": data["value"],
        "abserr": data["abserr"],
        "converged": data["converged"],
        "eta_source_max": functions.tau(z_source_max.z),
        "eta_response": functions.tau(z_response.z),
        "compute_time": data["elapsed"],
        "metadata": data["metadata"],
    }


@ray.remote
def compute_constant_w_source_integral(
    model_proxy: ModelProxy,
    k: wavenumber,
    q: wavenumber,
    r: wavenumber,
    z_response: redshift,
    z_source_max: redshift,
    b: float,
    Bessel_0pt5: BesselPhaseProxy,
    Bessel_2pt5: BesselPhaseProxy,
    atol: float,
    rtol: float,
) -> dict:
    return evaluate_constant_w_source_integral(
        model_proxy.get(),
        k,
        q,
        r,
        z_response,
        z_source_max,
        b,
        Bessel_0pt5.get(),
        Bessel_2pt5.get(),
        atol=atol,
        rtol=rtol,
    )


class ConstantWSourceIntegral(DatastoreObject):
    """
    The constant-w source time integral for one (k, q, r), z_response and z_source_max, at one b.
    The module docstring says what it is, where the background enters, and why its key names no
    stored row but the background's.
    """

    REQUIRED_PAYLOAD_KEYS = ("b", "Bessel_0pt5", "Bessel_2pt5")

    def __init__(
        self,
        payload,
        model: ModelProxy,
        b: float,
        k: wavenumber,
        q: wavenumber,
        r: wavenumber,
        z_response: redshift,
        z_source_max: redshift,
        atol: tolerance,
        rtol: tolerance,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
    ):
        self._model_proxy = model
        self._b = b

        self._k = k
        self._q = q
        self._r = r

        self._z_response = z_response
        self._z_source_max = z_source_max

        self._atol = atol
        self._rtol = rtol

        self._label = label
        self._tags = tags if tags is not None else []

        DatastoreObject.__init__(
            self, payload["store_id"] if payload is not None else None
        )
        self._set_values(payload)

        self._compute_ref = None

    def _set_values(self, payload: Optional[dict]) -> None:
        if payload is None:
            payload = {}

        self._value = payload.get("value", None)
        self._abserr = payload.get("abserr", None)
        self._converged = payload.get("converged", None)
        self._eta_source_max = payload.get("eta_source_max", None)
        self._eta_response = payload.get("eta_response", None)
        self._compute_time = payload.get("compute_time", None)
        self._metadata = payload.get("metadata", None)

    def _require_value(self) -> None:
        if self._value is None:
            raise RuntimeError("value has not yet been populated")

    @property
    def model_proxy(self) -> ModelProxy:
        return self._model_proxy

    @property
    def b(self) -> float:
        """
        The constant equation of state, as w = (1 - b)/(3(1 + b)). It fixes c_s, the Bessel orders 1/2 + b
        and 5/2 + b, and the weight of the integral over conformal time. 0 is radiation.
        """
        return self._b

    @property
    def k(self) -> wavenumber:
        return self._k

    @property
    def q(self) -> wavenumber:
        return self._q

    @property
    def r(self) -> wavenumber:
        return self._r

    @property
    def z_response(self) -> redshift:
        return self._z_response

    @property
    def z_source_max(self) -> redshift:
        return self._z_source_max

    @property
    def value(self) -> float:
        self._require_value()
        return self._value

    @property
    def abserr(self) -> Optional[float]:
        """
        Bound on the absolute error of the three-Bessel integrals, carried through the prefactor.
        """
        self._require_value()
        return self._abserr

    @property
    def converged(self) -> Optional[bool]:
        """
        True iff every three-Bessel integral met its tolerance: for both Bessel orders, scipy.quad's
        part below eta_cut and the eight Levin calls above it. Where it is False the value cannot
        judge a QuadSourceIntegral
        ([15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]).
        """
        self._require_value()
        return self._converged

    @property
    def eta_source_max(self) -> Optional[float]:
        self._require_value()
        return self._eta_source_max

    @property
    def eta_response(self) -> Optional[float]:
        self._require_value()
        return self._eta_response

    @property
    def compute_time(self) -> Optional[float]:
        self._require_value()
        return self._compute_time

    @property
    def metadata(self) -> Optional[dict]:
        return self._metadata

    @property
    def label(self) -> Optional[str]:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

    def compute(self, payload, label: Optional[str] = None) -> ObjectRef:
        if self._value is not None:
            raise RuntimeError(
                "ConstantWSourceIntegral: compute() called, but value has already been computed"
            )

        missing = [key for key in self.REQUIRED_PAYLOAD_KEYS if key not in payload]
        if len(missing) > 0:
            raise RuntimeError(
                f"ConstantWSourceIntegral: compute() payload is missing the required key(s) {', '.join(repr(key) for key in missing)}"
            )

        # b is part of this object's key. The caller names the one it built the Bessel phases at, and
        # the task checks that the phases say the same
        if payload["b"] != self._b:
            raise RuntimeError(
                f"ConstantWSourceIntegral: compute() was given b={payload['b']!r}, but this object is keyed on b={self._b!r}"
            )

        # replace label if specified
        if label is not None:
            self._label = label

        self._compute_ref = compute_constant_w_source_integral.remote(
            self._model_proxy,
            self._k,
            self._q,
            self._r,
            z_response=self._z_response,
            z_source_max=self._z_source_max,
            b=self._b,
            Bessel_0pt5=payload["Bessel_0pt5"],
            Bessel_2pt5=payload["Bessel_2pt5"],
            atol=self._atol.tol,
            rtol=self._rtol.tol,
        )

        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "ConstantWSourceIntegral: store() called, but no compute() is in progress"
            )

        # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        if len(resolved) == 0:
            return None

        payload = ray.get(self._compute_ref)
        self._compute_ref = None

        self._set_values(payload)

        return True
