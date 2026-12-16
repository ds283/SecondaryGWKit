from math import fabs, pi, log, sqrt
from typing import Optional, List

import ray

from ComputeTargets.BackgroundModel import (
    BREAK_POINT_ALL,
    BackgroundModel,
    ModelProxy,
)
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq, Tk_d_ln_omegaEff_dz
from ComputeTargets.analytic_Tk import compute_analytic_T, compute_analytic_Tprime
from CosmologyConcepts import redshift_array, wavenumber, redshift, wavenumber_exit_time
from datastorekit import DatastoreObject
from MetadataConcepts import tolerance, store_tag
from Quadrature.integration_metadata import IntegrationSolver, IntegrationData
from Quadrature.integrators.numeric_with_phase_cut import (
    VALUE_INDEX,
    DERIV_INDEX,
    numeric_with_phase_cut,
)
from Quadrature.supervisors.base import (
    RHS_timer,
)
from Quadrature.supervisors.numeric import NumericIntegrationSupervisor
from Units import check_units
from config.defaults import (
    DEFAULT_FLOAT_PRECISION,
)


# RHS of ODE system
#
# State layout:
#   state[0] = T(z)
#   state[1] = dT/dz = T' = "T prime

# RHS of ODE system for computing transfer function T_k(z) for gravitational potential Phi(z)
# We normalize to 1.0 at high redshift, so the initial condition needs to be Phi* (the primordial
# value of the Newtonian potential) rather than \zeta* (the primordial value of the curvature
# perturbation on uniform energy hypersurfaces)


def RHS(
    z: float,
    state: List[float],
    model: BackgroundModel,
    k_float: float,
    supervisor: NumericIntegrationSupervisor,
) -> List[float]:
    """
    k *must* be measured using the same units used for H(z) in the cosmology
    """
    with RHS_timer(supervisor) as timer:
        T = state[VALUE_INDEX]
        Tprime = state[DERIV_INDEX]

        if supervisor.notify_available:
            supervisor.message(
                z,
                f"current state: T(k) = {T:.5g}, dT(k)/dz = {Tprime:.5g}",
            )
            supervisor.reset_notify_time()

        H = model.functions.Hubble(z)
        wPerturbations = model.functions.wPerturbations(z)
        eps = model.functions.epsilon(z)

        one_plus_z = 1.0 + z
        one_plus_z_2 = one_plus_z * one_plus_z

        dT_dz = Tprime

        k_over_H = k_float / H
        k_over_H_2 = k_over_H * k_over_H

        dTprime_dz = (
            -(eps - 3.0 * (1.0 + wPerturbations)) * Tprime / one_plus_z
            - (
                (3.0 * (1.0 + wPerturbations) - 2.0 * eps) / one_plus_z_2
                + wPerturbations * k_over_H_2
            )
            * T
        )

        # NOTE: the oscillation-resolution diagnostic used to live here, evaluating
        # Tk_omegaEff_sq at every step of the solver in order to feed
        # NumericIntegrationSupervisor.report_wavelength. That cost 45 % of the run
        # (review §10.2, which applies to this integrator identically -- §12.5). The test is
        # still performed, and still prints its warning, but it now runs once after the solve, on
        # the returned sample grid -- which is the grid the flag is documented to be about
        # (review §13.1). Tk_omegaEff_sq is handed to numeric_with_phase_cut as its omega_sq
        # argument in compute(), below.

    return [dT_dz, dTprime_dz]


class TkNumericIntegration(DatastoreObject):
    """
    Encapsulates all sample points produced during a single integration of the
    matter transfer function, labelled by a wavenumber k, and sampled over
    a range of redshifts
    """

    # The break-point policy this sector integrates under: which of the break points the cosmology
    # declares the ODE is split at. This is the *single* declaration of that policy -- it is passed
    # to numeric_with_phase_cut by compute(), written to the datastore by the factory's store(),
    # and filtered on by the factory's build() -- because since prompt 19 it is a genuine degree of
    # freedom that moves the stored answer, so three independent copies would be three chances to
    # look up a row computed under a policy other than the one asked for (prompt 20 of
    # prompts/GkTk-remedial, the user's decision of 2026-09-13).
    #
    # The value, and why it is this one rather than BREAK_POINT_DISCONTINUITY, is argued at the
    # numeric_with_phase_cut call site in compute() below.
    #
    # This follows GkWKBIntegration.PHASE_SOLVER_LABEL_BASE (since handover prompt 23 the exact
    # phase's label, ComputeTargets/exact_phase_solver.py) and BackgroundModel.TAU_SOLVER_LABEL:
    # a class constant, so that a caller which has only the class can read it.
    BREAK_POINT_KIND = BREAK_POINT_ALL

    def __init__(
        self,
        payload,
        solver_labels: dict,
        model: ModelProxy,
        k: wavenumber_exit_time,
        atol: tolerance,
        rtol: tolerance,
        z_init: Optional[redshift] = None,
        z_sample: Optional[redshift_array] = None,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
        delta_logz: Optional[float] = None,
        mode: Optional[str] = None,
    ):
        k_wavenumber: wavenumber = k.k
        check_units(k_wavenumber, model)

        self._solver_labels = solver_labels
        self._delta_logz = delta_logz
        self._mode = mode.lower() if mode is not None else None

        if self._mode is not None and self._mode not in ["stop"]:
            raise ValueError(
                f'TkNumericIntegration: unknown compute mode "{self._mode}"'
            )

        # search for a handover point (to the WKB calculation) from 3 to 6 e-folds inside the horizon
        self._stop_search_window_start_attr = "z_exit_subh_e3"
        self._stop_search_window_end_attr = "z_exit_subh_e6"

        # if initial time is not really compatible with the initial conditions we use, warn the user
        if z_init is not None and z_init.z < k.z_exit_suph_e3 - DEFAULT_FLOAT_PRECISION:
            print(
                f"!! Warning (TkNumericIntegration) k={k_wavenumber.k_inv_Mpc:.5g}/Mpc, log10_atol={atol.log10_tol}, log10_rtol={rtol.log10_tol}\n"
                f"|    Initial redshift z_init={z_init.z:.5g} is later than the 3-efold superhorizon time z_e3={k.z_exit_suph_e3:.5g}.\n"
                f"|    Setting initial conditions at this time may lead to meaningless results, because the initial values T_k(z) = 1, Tprime_k(z) = 0.\n"
                f"|    used for the matter transfer function integration apply only on sufficiently superhorizon scales."
            )

        self._z_sample = z_sample
        if payload is None:
            DatastoreObject.__init__(self, None)
            self._data = None

            self._has_unresolved_osc = None
            self._unresolved_z = None
            self._unresolved_efolds_subh = None

            self._init_efolds_suph = None
            self._stop_deltaz_subh = None
            self._stop_T = None
            self._stop_Tprime = None

            self._solver = None

            self._values = None
        else:
            DatastoreObject.__init__(self, payload["store_id"])
            self._data = payload["data"]

            self._has_unresolved_osc = payload["has_unresolved_osc"]
            self._unresolved_z = payload["unresolved_z"]
            self._unresolved_efolds_subh = payload["unresolved_efolds_subh"]

            self._init_efolds_suph = payload["init_efolds_suph"]
            self._stop_deltaz_subh = payload["stop_deltaz_subh"]
            self._stop_T = payload["stop_T"]
            self._stop_Tprime = payload["stop_Tprime"]

            self._solver = payload["solver"]

            self._values = payload["values"]

        # check that all sample points are *later* than the specified initial redshift
        if z_init is not None and self._z_sample is not None:
            z_init_float = float(z_init)
            for z in self._z_sample:
                z_float = float(z)
                if z_float > z_init_float:
                    raise ValueError(
                        f"Redshift sample point z={z_float} is earlier than initial redshift z={z_init_float}"
                    )

        # store parameters
        self._label = label
        self._tags = tags if tags is not None else []

        self._model_proxy = model

        self._k_exit = k
        self._z_init = z_init

        self._compute_ref = None

        self._atol = atol
        self._rtol = rtol

    @property
    def model_proxy(self) -> ModelProxy:
        return self._model_proxy

    @property
    def break_point_kind(self) -> str:
        """
        The break-point policy this object was (or will be) integrated under. It is a property of
        the sector, not of the instance, so it reads the class constant rather than any stored
        state: an instance deserialized from the datastore was selected by build() on exactly this
        value, so there is no second value it could carry.
        """
        return self.BREAK_POINT_KIND

    @property
    def k(self) -> wavenumber:
        return self._k_exit.k

    @property
    def z_exit(self) -> float:
        return self._k_exit.z_exit

    @property
    def label(self) -> str:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

    @property
    def z_init(self) -> redshift:
        return self._z_init

    @property
    def z_sample(self) -> redshift_array:
        return self._z_sample

    @property
    def data(self) -> IntegrationData:
        if self.values is None:
            raise RuntimeError("values have not yet been populated")

        return self._data

    @property
    def has_unresolved_osc(self) -> bool:
        if self._has_unresolved_osc is None:
            raise RuntimeError("has_unresolved_osc has not yet been populated")
        return self._has_unresolved_osc

    @property
    def unresolved_z(self) -> float:
        if self._has_unresolved_osc is None:
            raise RuntimeError("has_unresolved_osc has not yet been populated")

        return self._unresolved_z

    @property
    def unresolved_efolds_subh(self) -> float:
        if self._has_unresolved_osc is None:
            raise RuntimeError("has_unresolved_osc has not yet been populated")

        return self._unresolved_efolds_subh

    @property
    def init_efolds_suph(self) -> float:
        if self._init_efolds_suph is None:
            raise RuntimeError("init_efolds_suph has not yet been populated")

        return self._init_efolds_suph

    @property
    def stop_deltaz_subh(self) -> float:
        if self._stop_deltaz_subh is None:
            raise RuntimeError("stop_deltaz_subh has not yet been populated")

        return self._stop_deltaz_subh

    @property
    def stop_T(self) -> float:
        if self._stop_T is None:
            raise RuntimeError("stop_T has not yet been populated")

        return self._stop_T

    @property
    def stop_Tprime(self) -> float:
        if self._stop_Tprime is None:
            raise RuntimeError("stop_Tprime has not yet been populated")

        return self._stop_Tprime

    @property
    def solver(self) -> IntegrationSolver:
        if self._solver is None:
            raise RuntimeError("solver has not yet been populated")
        return self._solver

    @property
    def values(self) -> List:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "TkNumericIntegration: values read but _do_not_populate is set"
            )

        if self._values is None:
            raise RuntimeError("values has not yet been populated")
        return self._values

    def __len__(self):
        if self._values is None:
            return 0

        return len(self._values)

    def __getitem__(self, idx):
        if self._values is None:
            return None

        return self._values[idx]

    def compute(self, label: Optional[str] = None):
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "TkNumericIntegration: compute() called but _do_not_populate is set"
            )

        if self._values is not None:
            raise RuntimeError("values have already been computed")

        if self._z_init is None or self._z_sample is None:
            raise RuntimeError(
                "Object has not been configured correctly for a concrete calculation (z_init or z_sample is missing). It can only represent a query."
            )

        # replace label if specified
        if label is not None:
            self._label = label

        # want model to go out of scope, so that it is deleted; we don't want to keep a copy in self,
        # since that would mean it is serialized
        model: BackgroundModel = self._model_proxy.get()

        Hinit = model.functions.Hubble(self.z_init.z)
        k_over_aH = (1.0 + self.z_init.z) * self.k.k / Hinit
        wavelength = 2.0 * pi / k_over_aH
        efolds_suph = -log(k_over_aH)
        if efolds_suph < 1:
            print(
                "!! WARNING (TkNumericIntegration): T(k) COMPUTATION BEGINNING TOO CLOSE TO HORIZON SCALE"
            )
            print(
                f"|    k = {self.k.k_inv_Mpc}/Mpc, z_exit = {self.z_exit}, z_init = {self.z_init.z}, z_sample(max) = {self.z_sample.max.z}, z_sample(min) = {self.z_sample.min.z}"
            )
            print(
                f"|    k/aH = {k_over_aH:.5g}, wavelength 2pi(H/k) = {wavelength:.5g}, e-folds outside horizon = {efolds_suph}, log(z_init/z_exit) = {log(self.z_init.z/self.z_exit)}"
            )

        # set up limits for the search window used to obtain an initial condition for a subsequent
        # WKB computation of the transfer function.
        # This is done by always cutting at a point of fixed phase where T' = 0. That point is a
        # *maximum* of T -- T' passes from negative to positive as z decreases -- not the minimum
        # the comment here used to claim (review §10.2). Which extremum it is does not matter:
        # TkWKBIntegration.store() rotates arbitrary (T, T') initial data into a pure sine, so the
        # phase does not depend on where in the cycle we cut. The search is performed within a
        # fixed window.
        payload = {}
        if self._mode in ["stop"]:
            payload["mode"] = self._mode

            search_begin = getattr(self._k_exit, self._stop_search_window_start_attr)
            search_end = getattr(self._k_exit, self._stop_search_window_end_attr)

            if search_begin > self._z_init.z:
                search_begin = self._z_init.z

            if search_begin < search_end:
                raise RuntimeError(
                    f"Search window in incorrect order (search_begin={search_begin:.5g}, search_end={search_end:.5g})"
                )

            payload["stop_search_window_z_begin"] = search_begin
            payload["stop_search_window_z_end"] = search_end

        self._compute_ref = numeric_with_phase_cut.remote(
            self._model_proxy,
            self._k_exit,
            self._z_init,
            self._z_sample,
            initial_value=1.0,
            initial_deriv=0.0,
            RHS=RHS,
            omega_sq=Tk_omegaEff_sq,
            atol=self._atol.tol,
            rtol=self._rtol.tol,
            delta_logz=self._delta_logz,
            task_label="compute_Tk",
            object_label="Tk(z)",
            # the per-object warning is suppressed here, not the test: has_unresolved_osc,
            # unresolved_z and unresolved_efolds_subh are computed and returned exactly as
            # before, and main.py accumulates them over the work queue and prints one summary
            # per wavenumber (README section 7 decision D2, taken by the user 2026-09-11;
            # prompt 16 of prompts/GkTk-remedial). A direct caller of numeric_with_phase_cut
            # still gets the warning, which defaults to on.
            warn_unresolved_osc=False,
            # this sector splits its integration at *every* point the cosmology declares
            # non-smooth -- the equation-of-state jumps and its kinks alike -- rather than at the
            # jumps alone. Since prompt 07 of prompts/qcd-background-audit those two requests
            # differ by a single point on this cosmology: EOS_T_LO = 0.002 GeV, the branch join at
            # which w changes analytic form while the entropy factor does not step. Before it they
            # differed by four hundred, and the reason the value is what it is has changed
            # completely.
            #
            # Prompt 19 of prompts/GkTk-remedial chose BREAK_POINT_ALL because it was *necessary*:
            # with the jumps alone, 3 of the 50 production wavenumbers stayed above the campaign's
            # reference-convergence criterion on QCD_Cosmology -- worst 1.97e-07 of the envelope
            # against 3.4e-08 -- and declaring the 404 interior knots of the T(z) spline as well
            # took them to 4.65e-09 or better (docs/gktk-remedial/TK-NUMERIC-ATOL-SWEEP.md §9.7,
            # §10.1). Those knots were an artefact of a temperature representation that carried a
            # 1e-04-level error at them; prompts 04-06 removed the error and prompt 07 removed the
            # knots from the declaration.
            #
            # Re-measured on the corrected background (prompt 08 of prompts/qcd-background-audit,
            # docs/qcd-background-audit/PER-SECTOR-POLICY.md §2, §2b, §3): this sector converges at
            # all 50 production wavenumbers under *either* policy. Worst drift 7.08e-09 under
            # BREAK_POINT_ALL and 8.85e-09 under BREAK_POINT_DISCONTINUITY, none above the
            # criterion, median 1.96e-09 either way; and the three wavenumbers prompt 19's decision
            # turned on read 8.89e-10, 2.03e-09 and 5.60e-10 with the jumps alone, against
            # 6.1e-08, 2.0e-07 and 3.5e-08 then. **What the knots were standing in for was the
            # representation's own defect, not anything this integrator needed.**
            #
            # So the value is retained, but not for prompt 19's reason. It is retained because it
            # now costs essentially nothing -- 8,897 -> 8,986 right-hand-side evaluations per
            # object, +0.99 %, against +220 % when the knot lattice was declared -- and because
            # the mechanism must exist for an equation of state that declares more non-smooth
            # points than this one does. The per-sector distinction is, on today's cosmology,
            # vestigial.
            #
            # It is not free to *change*, which is why prompt 08 reported rather than decided: the
            # two policies still give different numbers on QCD, by up to 2.86e-04 of the envelope,
            # and this value is in the datastore lookup key (prompt 20 below), so moving it has a
            # regeneration attached. That is prompts/qcd-background-audit/README.md §7 D5, and it
            # is the user's.
            #
            # Read from the class constant rather than written as a literal: since prompt 20 the
            # same value is also stored in, and filtered on by, the datastore lookup key, and the
            # three uses must not be able to drift apart.
            break_point_kind=self.BREAK_POINT_KIND,
            **payload,
        )
        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "TkNumericIntegration: store() called, but no compute() is in progress"
            )

        # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        # if not, return None
        if len(resolved) == 0:
            return None

        # retrieve result and populate ourselves
        data = ray.get(self._compute_ref)
        self._compute_ref = None

        self._data = data["data"]

        self._has_unresolved_osc = data["has_unresolved_osc"]
        self._unresolved_z = data["unresolved_z"]
        self._unresolved_efolds_subh = data["unresolved_efolds_subh"]

        self._stop_deltaz_subh = data.get("stop_deltaz_subh", None)
        self._stop_T = data.get("stop_value", None)
        self._stop_Tprime = data.get("stop_deriv", None)

        model: BackgroundModel = self._model_proxy.get()

        Hinit = model.functions.Hubble(self.z_init.z)
        k_over_aH = (1.0 + self.z_init.z) * self.k.k / Hinit
        self._init_efolds_suph = -log(k_over_aH)

        T_sample = data["value_sample"]
        Tprime_sample = data["deriv_sample"]

        # need to be aware that T_sample may not be as long as self._z_sample, if we are working in "stop" mode
        self._values = []
        for i in range(len(T_sample)):
            current_z = self._z_sample[i]
            current_z_float = current_z.z
            H = model.functions.Hubble(current_z_float)
            tau = model.functions.tau(current_z_float)
            wPerturbations = model.functions.wPerturbations(current_z_float)

            analytic_T_rad = compute_analytic_T(self.k.k, 1.0 / 3.0, tau)
            analytic_Tprime_rad = compute_analytic_Tprime(self.k.k, 1.0 / 3.0, tau, H)

            analytic_T_w = compute_analytic_T(self.k.k, wPerturbations, tau)
            analytic_Tprime_w = compute_analytic_Tprime(
                self.k.k, wPerturbations, tau, H
            )

            omega_sq = Tk_omegaEff_sq(model, self.k.k, current_z_float)
            WKB_criterion = fabs(
                Tk_d_ln_omegaEff_dz(model, self.k.k, current_z_float)
            ) / sqrt(fabs(omega_sq))

            # create new TkNumericValue object
            self._values.append(
                TkNumericValue(
                    None,
                    current_z,
                    T_sample[i],
                    Tprime_sample[i],
                    analytic_T_rad=analytic_T_rad,
                    analytic_Tprime_rad=analytic_Tprime_rad,
                    analytic_T_w=analytic_T_w,
                    analytic_Tprime_w=analytic_Tprime_w,
                    omega_WKB_sq=omega_sq,
                    WKB_criterion=WKB_criterion,
                )
            )

        self._solver = self._solver_labels[data["solver_label"]]

        return True


class TkNumericValue(DatastoreObject):
    """
    Encapsulates a single sampled value of the matter transfer functions.
    Parameters such as wavenumber k, initial redshift z_init, etc., are held by the
    owning TkNumericIntegration object
    """

    def __init__(
        self,
        store_id: int,
        z: redshift,
        T: float,
        Tprime: float,
        analytic_T_rad: Optional[float] = None,
        analytic_Tprime_rad: Optional[float] = None,
        analytic_T_w: Optional[float] = None,
        analytic_Tprime_w: Optional[float] = None,
        omega_WKB_sq: Optional[float] = None,
        WKB_criterion: Optional[float] = None,
    ):
        DatastoreObject.__init__(self, store_id)

        self._z = z
        self._T = T
        self._Tprime = Tprime

        self._analytic_T_rad = analytic_T_rad
        self._analytic_Tprime_rad = analytic_Tprime_rad

        self._analytic_T_w = analytic_T_w
        self._analytic_Tprime_w = analytic_Tprime_w

        self._omega_WKB_sq = omega_WKB_sq
        self._WKB_criterion = WKB_criterion

    def __float__(self):
        """
        Cast to float. Returns value of the transfer function
        :return:
        """
        return self.T

    @property
    def z(self) -> redshift:
        return self._z

    @property
    def T(self) -> float:
        return self._T

    @property
    def Tprime(self) -> float:
        return self._Tprime

    @property
    def analytic_T_rad(self) -> Optional[float]:
        return self._analytic_T_rad

    @property
    def analytic_Tprime_rad(self) -> Optional[float]:
        return self._analytic_Tprime_rad

    @property
    def analytic_T_w(self) -> Optional[float]:
        return self._analytic_T_w

    @property
    def analytic_Tprime_w(self) -> Optional[float]:
        return self._analytic_Tprime_w

    @property
    def omega_WKB_sq(self) -> Optional[float]:
        return self._omega_WKB_sq

    @property
    def WKB_criterion(self) -> Optional[float]:
        return self._WKB_criterion
