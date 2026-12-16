import time
from math import atan2, cos, expm1, fabs, log, log1p, sin, sqrt
from typing import List, Optional

import ray

from ComputeTargets.BackgroundModel import BackgroundModel, ModelProxy
from ComputeTargets.TkWKBIntegration import _PieceBuilder
from ComputeTargets.WKB_Gk import Gk_omegaEff_sq, Gk_d_ln_omegaEff_dz
from ComputeTargets.analytic_Gk import (
    compute_analytic_G,
    compute_analytic_Gprime,
)
from ComputeTargets.exact_phase import cached_exact_phase
from ComputeTargets.exact_phase_solver import (
    EXACT_PHASE_SOLVER_LABEL,
    EXACT_PHASE_SOLVER_LABEL_BASE,
    EXACT_PHASE_SOLVER_STEPPING,
)
from ComputeTargets.primitive_phase import exact_leading_phase, reduce_exactly_mod_2pi
from CosmologyConcepts import wavenumber_exit_time, redshift, redshift_array, wavenumber
from datastorekit import DatastoreObject
from LiouvilleGreen.constants import TWO_PI
from MetadataConcepts import store_tag
from Quadrature.integration_metadata import IntegrationSolver, IntegrationData
from Units import check_units
from config.defaults import (
    DEFAULT_FLOAT_PRECISION,
)

#: the sector the Green's function's exact phase is solved in (ComputeTargets/exact_phase.py)
GK_SECTOR = "Gk"


def _empty_integration_data() -> IntegrationData:
    return IntegrationData(
        compute_time=None,
        compute_steps=None,
        RHS_evaluations=None,
        mean_RHS_time=None,
        max_RHS_time=None,
        min_RHS_time=None,
    )


# ---------------------------------------------------------------------------------------------
# the representation (docs/handover/PHASE-REPAIR-DESIGN.md §1.2), for G
# ---------------------------------------------------------------------------------------------


def _match(model, z: float, omega: float, dln_omega_dz: float, G: float, Gprime: float):
    """
    Production's matching formula for G, unchanged (STEP 1-2 of the store() it replaces):
    ``(B, delta)`` with ``G = B sqrt(H_a/H) omega^-1/2 sin(Theta + delta)``, ``Theta = 0`` at ``z``,
    reproducing ``(G, G')`` there. ``omega`` and ``d ln omega/dz`` are the exact phase's; epsilon is
    read at ``z``. G has no friction, so no c_s^2 term (T's ``_match`` has one).
    """
    one_plus_z = 1.0 + z
    eps = model.functions.epsilon(z)
    sqrt_omega = sqrt(omega)
    raw_cos = sqrt_omega * G
    raw_sin = (Gprime + (G / 2.0) * (dln_omega_dz + eps / one_plus_z)) / sqrt_omega
    # with delta = atan2(raw_cos, raw_sin) the sign of B sin(delta) is the sign of raw_cos, i.e.
    # of G, so B > 0 reproduces the initial data (review §8.1). B is a square root: the
    # amplitude B sqrt(H_a/H) omega^-1/2 is positive on every piece, so the consumer splines its
    # logarithm with no sign to carry
    return sqrt(raw_cos * raw_cos + raw_sin * raw_sin), atan2(raw_cos, raw_sin)


def _converted(model, reading, z_at: float):
    """
    omega, d ln omega/dz and d ln M/dz from a reading taken at one side of a declared point, for
    G: alpha = (1+z) omega formed there and epsilon read there, converted at the point's own
    1 + z_at (prompt 19's ``bp_rep.Bg.local`` with ``z_at``). G's d ln M/dz has no friction term.
    """
    s = 1.0 + z_at
    omega = reading.alpha / s
    dln_omega_dz = (reading.p - 1.0) / s
    dlnM_dz = -model.functions.epsilon(reading.z) / (2.0 * s) - 0.5 * dln_omega_dz
    return omega, dln_omega_dz, dlnM_dz


class _GkPieceBuilder(_PieceBuilder):
    """
    One piece of G while the task builds it: T's ``_PieceBuilder`` (the exact ``Theta_j`` and the
    small-term ``phi_j``, which take the leading primitive as an argument: ``tau`` here), with G's
    amplitude, which has no friction factor. End samples are T's alone: G's consumer reads each
    source's object at one response redshift, never a piece's end in z.
    """

    def amplitude(self, model, z: float, omega: float, H: float) -> float:
        """``B_j sqrt(H_a/H) omega^-1/2``."""
        return self.B * sqrt(self.H_anchor / H / omega)

    def end_sample(self, model, phase, t: float) -> dict:
        raise NotImplementedError("GkWKBIntegration's pieces carry no end samples")

    def payload(self) -> dict:
        out = super().payload()
        del out["ends"]
        return out


def Gk_WKB_payload(
    model_proxy,
    k_exit,
    z_init: float,
    G_init: float,
    Gprime_init: float,
    z_sample,
) -> dict:
    """
    The Green's function on the exact phase (docs/handover/PHASE-REPAIR-DESIGN.md §1.2), as
    prompt 19's ``bp_rep.Rep`` builds it, with the phase formed exactly: ``Tk_WKB_payload``'s
    layout, for G. The body of the Ray task ``compute_Gk_WKB``; callable directly, with no Ray
    runtime.

    - **The solve:** ``cached_exact_phase(model, k_exit, "Gk", model.z_sample, store_id)``, one per
      (model, k) per worker, serving every source of that k. A ``KummerSolveError`` propagates,
      with the adapter's note naming the store id, k and the sector: nothing is returned and
      nothing is stored (design §2, P3). There is no fallback.
    - **Piece 0** is anchored at ``z_init``: the numerical stop for a seeded object, ``z_source``
      for a pure-WKB one. Production's matching formula with the exact omega and d ln omega/dz
      read there, and ``G_init``, ``Gprime_init`` (the stop's, or (0, 1)).
    - **A re-match at every declared point** ``u`` below the anchor and above the lowest sample,
      from the adapter's own points (the cosmology's declaration): G and G' from the piece above,
      its state at ``u + sigma`` and its phase and 1 + z at ``u``; matched with the lower side's
      omega, d ln omega/dz and epsilon at ``u - sigma``; the new piece anchored at ``z(u)`` with
      ``R_a = R(u - sigma)``, ``H_a = H(u - sigma)``.
    - **Per sample:** ``Theta_j`` exactly (``exact_leading_phase``, leading primitive ``tau``) and
      reduced exactly; the amplitude ``B_j sqrt(H_a/H) omega^-1/2`` and the exact omega;
      ``phi_j = c_j + delta_j - R_a + R`` from small terms; ``G = amplitude sin Theta_j``.
    """
    start = time.perf_counter()

    k_wavenumber: wavenumber = k_exit.k
    k = float(k_wavenumber.k)
    z_init = float(z_init)
    check_units(k_wavenumber, model_proxy)

    model: BackgroundModel = model_proxy.get()
    f = model.functions
    tau = f.tau

    z_list: List[float] = z_sample.as_float_list()
    if len(z_list) == 0:
        raise RuntimeError("Gk_WKB_payload: no sample redshifts were supplied")

    phase, reused = cached_exact_phase(
        model,
        k_exit,
        GK_SECTOR,
        model.z_sample,
        store_id=getattr(model_proxy, "store_id", None),
    )
    solve_time = time.perf_counter() - start

    standoff = phase.standoff

    # piece 0, at z_init
    t_init = log1p(z_init)
    r0 = phase.read_t(t_init)
    H_init = f.Hubble(z_init)
    B0, delta0 = _match(model, z_init, r0.omega, r0.dln_omega_dz, G_init, Gprime_init)
    piece = _GkPieceBuilder(
        0, t_init, z_init, t_init, z_init, B0, delta0, 0.0, r0.R, H_init
    )
    pieces = [piece]

    t_samples = [log1p(z) for z in z_list]
    t_lowest = min(t_samples)

    # The re-match: [18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]. G's
    # amplitude carries sqrt(H), so carried across a discontinuity unchanged it would jump by
    # (1/2) Delta H/H. Matching (G, G') again on the lower side moves B by sqrt(H_-/H_+) up to
    # the square root's second-order term: B_j/B_equiv - 1 - (1/2) Delta H/H is -2.370e-9 at
    # QCD's discontinuity in K's band for G, in all 225 objects crossing it (handover prompt 23,
    # Q3, docs/handover/G-ON-THE-EXACT-PHASE.md §4), as prompt 19 found (-2.37e-9,
    # HYBRID-BREAKPOINTS.md §5.2, R1); G and G' are continuous there to 4.7e-16 and 3.1e-14
    below = sorted((u for u in phase.points if t_lowest < u < t_init), reverse=True)
    for u in below:
        z_b = expm1(u)
        r_hi = phase.read_t(u + standoff, "hi")
        r_lo = phase.read_t(u - standoff, "lo")

        # the piece above at the point: its state at u + sigma, its phase and 1 + z at u. The
        # phase is formed exactly over the piece's span and reduced exactly before its sine and
        # cosine: never k * float(delta), which costs an ulp of k tau
        # ([02-consumer-phi-below-the-storage-granularity])
        om_hi, _, dlnM_hi = _converted(model, r_hi, z_b)
        _, theta_up = reduce_exactly_mod_2pi(piece.theta_exact(k, tau, z_b, r_hi.R))
        a_up = piece.amplitude(model, z_b, om_hi, f.Hubble(r_hi.z))
        G_up = a_up * sin(theta_up)
        Gprime_up = G_up * dlnM_hi + a_up * om_hi * cos(theta_up)

        # the lower side at u - sigma, converted at 1 + z(u); matched there
        om_lo, dlno_lo, _ = _converted(model, r_lo, z_b)
        B_lo, delta_lo = _match(model, r_lo.z, om_lo, dlno_lo, G_up, Gprime_up)

        # c_j = k tau.delta(z_init, z(u)), reduced exactly: phi on the new piece is formed from it
        # and small terms, never from the difference of two numbers of size k tau
        _, c_lo = reduce_exactly_mod_2pi(
            exact_leading_phase(k, tau, z_init, z_b, sign=+1)
        )

        piece.t_bottom = u
        piece.z_bottom = z_b
        piece = _GkPieceBuilder(
            len(pieces), u, z_b, u, z_b, B_lo, delta_lo, c_lo, r_lo.R, f.Hubble(r_lo.z)
        )
        pieces.append(piece)
    piece.t_bottom = t_lowest
    piece.z_bottom = expm1(t_lowest)

    # the samples
    values = []
    has_WKB_violation = False
    WKB_violation_z = None
    WKB_violation_efolds_subh = None
    for z, t in zip(z_list, t_samples):
        pc = next(p for p in pieces if t > p.t_bottom or p is pieces[-1])
        r = phase.read(z)
        H = f.Hubble(z)
        theta_div_2pi, theta_mod_2pi = reduce_exactly_mod_2pi(
            pc.theta_exact(k, tau, z, r.R)
        )
        amplitude = pc.amplitude(model, z, r.omega, H)

        # the Liouville-Green diagnostics, as before: the frequency LG would have used and its
        # validity criterion (nothing is built from them)
        omega_WKB_sq = Gk_omegaEff_sq(model, k, z)
        WKB_criterion = fabs(Gk_d_ln_omegaEff_dz(model, k, z)) / sqrt(
            fabs(omega_WKB_sq)
        )
        if WKB_criterion > 1.0 and not has_WKB_violation:
            has_WKB_violation = True
            WKB_violation_z = z
            WKB_violation_efolds_subh = log((1.0 + z) * k / H)

        values.append(
            {
                "piece_index": pc.index,
                "H_ratio": H_init / H,
                "theta_div_2pi": theta_div_2pi,
                "theta_mod_2pi": theta_mod_2pi,
                "phi": pc.phi(r.R),
                "amplitude": amplitude,
                "omega": r.omega,
                "G_WKB": amplitude * sin(theta_mod_2pi),
                "omega_WKB_sq": omega_WKB_sq,
                "WKB_criterion": WKB_criterion,
            }
        )

    elapsed = time.perf_counter() - start
    diagnostics = phase.diagnostics
    return {
        "exact_phase_settings": dict(phase.settings),
        "pieces": [p.payload() for p in pieces],
        "values": values,
        "stage_1_data": IntegrationData(
            compute_time=solve_time,
            compute_steps=int(diagnostics["K_steps"]),
            RHS_evaluations=int(diagnostics["problem_calls_total"]),
            mean_RHS_time=None,
            max_RHS_time=None,
            min_RHS_time=None,
        ),
        "stage_2_data": IntegrationData(
            compute_time=elapsed - solve_time,
            compute_steps=len(values),
            RHS_evaluations=None,
            mean_RHS_time=None,
            max_RHS_time=None,
            min_RHS_time=None,
        ),
        "phase_solver_label": EXACT_PHASE_SOLVER_LABEL,
        "has_WKB_violation": has_WKB_violation,
        "WKB_violation_z": WKB_violation_z,
        "WKB_violation_efolds_subh": WKB_violation_efolds_subh,
        # compact: persisted as JSON in a String(DEFAULT_STRING_LENGTH) column
        "metadata": {
            "solver": "exact-phase",
            "sector": GK_SECTOR,
            "reused": bool(reused),
            "pieces": len(pieces),
            "junction_moved": bool(phase.junction.moved),
            "kc_intervals": int(diagnostics["kc_intervals"]),
            "K_steps": int(diagnostics["K_steps"]),
        },
    }


@ray.remote
def compute_Gk_WKB(model_proxy, k_exit, z_init, G_init, Gprime_init, z_sample) -> dict:
    """The Ray task: a thin wrapper of ``Gk_WKB_payload``, whose result is a plain payload."""
    return Gk_WKB_payload(model_proxy, k_exit, z_init, G_init, Gprime_init, z_sample)


class GkWKBIntegration(DatastoreObject):
    """
    The tensor Green's function in its Liouville-Green (WKB) region, on the exact phase
    (``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2; handover prompt 23).

    ``compute()`` runs ``compute_Gk_WKB``, whose body is ``Gk_WKB_payload``: one solve of Kummer's
    equation per (model, k) for the exact non-oscillatory phase (``ComputeTargets/exact_phase.py``,
    served from the worker's cache to every source of that k), then the representation of
    ``bp_rep.Rep``: piece 0 matched to ``(G_init, G'_init)`` at ``z_init`` with production's matching
    formula and the exact omega, and a re-match at every declared point below it. ``store()`` turns
    that payload into the values and the pieces. Per sample a value holds ``Theta`` (exactly
    reduced), ``phi`` (``theta_residual``, formed from small terms), the amplitude
    ``B_j sqrt(H_a/H) omega^-1/2``, the exact omega, the piece index and ``G`` itself; per piece a
    ``GkWKBPiece`` holds its constants.

    The lookup key's accuracy half is the exact phase's settings (``exact_phase_settings()``); the
    phase residual table ``rho`` and its Gauss order are gone. A solve that does not pass raises
    ``KummerSolveError`` out of ``store()``, with the adapter's note naming the store id, ``k`` and
    the sector; nothing is stored.

    It either starts from a ``GkNumericIntegration``'s stop point, or is *pure WKB*: started at
    ``z_source`` with ``G_init = 0``, ``Gprime_init = 1``. Since prompt 07 of
    ``prompts/datastore-integrity`` it carries the parent's serial, ``numeric_serial``, from
    construction to ``store()``; constructed without one it is a pure-WKB object, and
    ``pure_WKB`` says so. The parent (NULL for pure WKB) is in the datastore key, and the factory's
    ``store()`` checks the initial data against it bit for bit. A lookup asks for a pure-WKB row
    explicitly, with ``numeric_serial=GkWKBIntegration.PURE_WKB``. The unpopulated object a
    reader's ``labels_only`` lookup returns when nothing matches (``labels_only=True``) is
    neither: it reports absence and cannot be computed.
    """

    # the explicit pure-WKB marker a lookup passes as its numeric parent (prompts/
    # datastore-integrity, prompt 07). A string, so that it survives serialization to a shard
    # unchanged and compares by value; the factory filters it as numeric_serial IS NULL
    PURE_WKB = "pure-WKB"

    # The IntegrationSolver label the phase is recorded under, exposed here so that main.py can
    # register it without a new import (the pattern of BackgroundModel.TAU_SOLVER_LABEL). Since
    # handover prompt 23 it is the exact phase's, for both sectors
    # (ComputeTargets/exact_phase_solver.py says what it carries)
    PHASE_SOLVER_LABEL_BASE = EXACT_PHASE_SOLVER_LABEL_BASE
    PHASE_SOLVER_STEPPING = EXACT_PHASE_SOLVER_STEPPING
    PHASE_SOLVER_LABEL = EXACT_PHASE_SOLVER_LABEL

    def __init__(
        self,
        payload,
        solver_labels: dict,
        model: ModelProxy,
        k: wavenumber_exit_time,
        z_source: Optional[redshift] = None,
        numeric_serial: Optional[int] = None,
        z_init: Optional[float] = None,
        G_init: Optional[float] = 0.0,
        Gprime_init: Optional[float] = 1.0,
        z_sample: Optional[redshift_array] = None,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
        labels_only: bool = False,
    ):
        k_wavenumber: wavenumber = k.k
        check_units(k_wavenumber, model)

        # the GkNumericIntegration this object starts from, or None for pure WKB
        # (prompts/datastore-integrity, prompt 07). The lookup's marker is accepted here too, and
        # means the same as None
        if numeric_serial == GkWKBIntegration.PURE_WKB:
            numeric_serial = None
        if numeric_serial is not None and labels_only:
            raise ValueError(
                "GkWKBIntegration: labels_only is the reader's parentless miss, and was given a "
                "numeric parent"
            )
        self._numeric_serial = numeric_serial
        self._labels_only = labels_only

        self._solver_labels = solver_labels
        self._z_sample = z_sample

        self._z_init = z_init
        self._G_init = G_init
        self._Gprime_init = Gprime_init

        if payload is None:
            DatastoreObject.__init__(self, None)

            self._stage_1 = _empty_integration_data()
            self._stage_2 = _empty_integration_data()

            self._has_WKB_violation = None
            self._WKB_violation_z = None
            self._WKB_violation_efolds_subh = None

            self._init_efolds_subh = None
            self._metadata = None

            # nothing has been computed and no row is behind us, so there are no settings to
            # report yet; store() fills them from the payload the task returns
            self._exact_phase_settings = None
            self._pieces = None

            self._solver = None

            self._sin_coeff = None
            self._cos_coeff = None
            self._values = None

        else:
            DatastoreObject.__init__(self, payload["store_id"])

            self._stage_1 = payload["stage_1_data"]
            self._stage_2 = payload["stage_2_data"]

            self._has_WKB_violation = payload["has_WKB_violation"]
            self._WKB_violation_z = payload["WKB_violation_z"]
            self._WKB_violation_efolds_subh = payload["WKB_violation_efolds_subh"]

            self._init_efolds_subh = payload["init_efolds_subh"]
            self._metadata = payload["metadata"]

            # the exact phase's settings the row records, which are the settings this object's
            # phase was solved at. A payload key of its own and not read off "metadata", because
            # that column is nullable and carries JSON the factory may not have to hand
            self._exact_phase_settings = payload["exact_phase_settings"]
            self._pieces = payload["pieces"]

            self._solver = payload["solver"]

            self._sin_coeff = payload["sin_coeff"]
            self._cos_coeff = payload["cos_coeff"]
            self._values = payload["values"]

        # we only expect the WKB method to give a good approximation on sufficiently subhorizon
        # scales, so we should validate that none of the sample points are too close to horizon re-entry
        if z_sample is not None:
            z_limit: float = k.z_exit_subh_e3
            z_initial_float: float = z_init if z_init is not None else z_source.z

            for z in z_sample:
                # check that each sample redshift is not too close to the horizon, or outside it, for this k-mode
                z_float = float(z)

                if z_float > z_limit - DEFAULT_FLOAT_PRECISION:
                    raise ValueError(
                        f"Specified response redshift z={z_float:.5g} is closer than 3-folds to horizon re-entry for wavenumber k={k_wavenumber.k_inv_Mpc:.5g}/Mpc"
                    )

                # also, check that each response redshift is later than the specified source redshift
                if z_float > z_initial_float:
                    raise ValueError(
                        f"Redshift sample point z={z_float:.5g} exceeds initial redshift z={z_initial_float:.5g}"
                    )

        # store parameters
        self._label = label
        self._tags = tags if tags is not None else []

        self._model_proxy = model

        self._k_exit = k
        self._z_source = z_source

        self._compute_ref = None

    # The exact phase's settings, and -- since handover prompt 23 -- the accuracy half of this
    # object's datastore lookup key, in place of the residual table's Gauss order (as
    # TkWKBIntegration since prompt
    # 22). This reports what the object was built at -- the solve's own settings on the compute
    # path (store(), from the task's payload), the row's columns on the rehydration path
    # (__init__, from the factory's payload) -- while build() filters on exact_phase_settings()
    # read at call time, so a row solved at other settings is a different row rather than a miss
    # to repair.
    @property
    def exact_phase_settings(self) -> dict:
        if self._exact_phase_settings is None:
            raise RuntimeError(
                "GkWKBIntegration: exact_phase_settings was read before this object had them. "
                "They are the settings its exact phase was solved at, so they exist only once "
                "the object has been computed (store()) or rehydrated from a row."
            )

        return dict(self._exact_phase_settings)

    @property
    def pieces(self) -> List["GkWKBPiece"]:
        """The representation's pieces, in order from the anchor down (``GkWKBPiece``)."""
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "GkWKBIntegration: pieces read but _do_not_populate is set"
            )
        if self._pieces is None:
            raise RuntimeError("pieces have not yet been populated")
        return self._pieces

    @property
    def numeric_serial(self) -> Optional[int]:
        """The serial of the GkNumericIntegration this object starts from, or None for a pure-WKB
        object (and for a reader's labels-only miss)."""
        return self._numeric_serial

    @property
    def pure_WKB(self) -> bool:
        """Whether this object starts at z_source with G = 0, G' = 1 rather than from a numeric
        parent's stop point."""
        return self._numeric_serial is None and not self._labels_only

    @property
    def model_proxy(self) -> ModelProxy:
        return self._model_proxy

    @property
    def k(self) -> wavenumber:
        return self._k_exit.k

    @property
    def z_exit(self) -> float:
        return self._k_exit.z_exit

    @property
    def z_init(self) -> float:
        if self._z_init is not None:
            return self._z_init

        return self._z_source.z

    @property
    def G_init(self) -> Optional[float]:
        return self._G_init

    @property
    def Gprime_init(self) -> Optional[float]:
        return self._Gprime_init

    @property
    def label(self) -> str:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

    @property
    def z_source(self):
        return self._z_source

    @property
    def z_sample(self):
        return self._z_sample

    @property
    def stage_1_data(self) -> IntegrationData:
        if self._values is None:
            raise RuntimeError("values have not yet been populated")

        return self._stage_1

    @property
    def stage_2_data(self) -> IntegrationData:
        if self._values is None:
            raise RuntimeError("values have not yet been populated")

        return self._stage_2

    @property
    def metadata(self) -> dict:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        return self._metadata

    @property
    def has_WKB_violation(self) -> bool:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        return self._has_WKB_violation

    @property
    def WKB_violation_z(self) -> Optional[float]:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        if not self._has_WKB_violation:
            return None

        return self._WKB_violation_z

    @property
    def WKB_violation_efolds_subh(self) -> Optional[float]:
        # allow this field to be read if we have been deserialized with _do_not_populate
        # otherwise, absence of _values implies that we have not yet computed our contents
        if self._values is None and not hasattr(self, "_do_not_populate"):
            raise RuntimeError("values have not yet been populated")

        if not self._has_WKB_violation:
            return None

        return self._WKB_violation_efolds_subh

    @property
    def init_efolds_subh(self) -> float:
        if self._init_efolds_subh is None:
            raise RuntimeError("init_efolds_subh has not yet been populated")

        return self._init_efolds_subh

    @property
    def sin_coeff(self) -> float:
        if self._sin_coeff is None:
            raise RuntimeError("sin_coeff has not yet been populated")

        return self._sin_coeff

    @property
    def cos_coeff(self) -> float:
        if self._cos_coeff is None:
            raise RuntimeError("cos_coeff has not yet been populated")

        return self._cos_coeff

    @property
    def solver(self) -> IntegrationSolver:
        if self._solver is None:
            raise RuntimeError("solver has not yet been populated")
        return self._solver

    @property
    def values(self) -> List:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "GkWKBIntegration: values read but _do_not_populate is set"
            )

        if self._values is None:
            raise RuntimeError("values has not yet been populated")
        return self._values

    def compute(self, label: Optional[str] = None):
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "GkWKBIntegration: compute() called but _do_not_populate is set"
            )

        if self._values is not None:
            raise RuntimeError("values have already been computed")

        if self._z_source is None or self._z_sample is None:
            raise RuntimeError(
                "Object has not been configured correctly for a concrete calculation (z_source or z_sample is missing). It can only represent a query."
            )

        if self._labels_only:
            raise RuntimeError(
                "GkWKBIntegration: compute() called on a labels-only query object, which is "
                "neither seeded from a numeric parent nor pure WKB"
            )

        # replace label if specified
        if label is not None:
            self._label = label

        model: BackgroundModel = self._model_proxy.get()

        initial_z = self._z_init if self._z_init is not None else self._z_source.z

        # check that WKB approximation is likely to be valid at the specified initial time
        omega_sq_init = Gk_omegaEff_sq(model, self._k_exit.k.k, initial_z)
        d_ln_omega_init = Gk_d_ln_omegaEff_dz(model, self._k_exit.k.k, initial_z)

        if omega_sq_init < 0.0:
            raise ValueError(
                f"omega_WKB^2 must be non-negative at the initial time (k={self._k_exit.k.k_inv_Mpc}/Mpc, z_init={initial_z:.5g}, omega_WKB^2={omega_sq_init:.5g})"
            )

        WKB_criterion_init = fabs(d_ln_omega_init) / sqrt(omega_sq_init)
        if WKB_criterion_init > 1.0:
            print(f"!! Warning (GkWKBIntegration) k={self._k_exit.k.k_inv_Mpc:.5g}/Mpc")
            print(
                f"|    WKB diagnostic |d(omega) / omega^2| exceeds unity at initial time (value={WKB_criterion_init:.5g}, z_init={initial_z:.5g})"
            )
            print(f"     This may lead to meaningless results.")

        # the exact phase, the representation and the samples: Gk_WKB_payload, run as a Ray task
        # so that the adapter's per-worker cache serves every object of this k (design §2, P2)
        self._compute_ref = compute_Gk_WKB.remote(
            self._model_proxy,
            self._k_exit,
            initial_z,
            self._G_init,
            self._Gprime_init,
            self._z_sample,
        )
        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "GkWKBIntegration: store() called, but no compute() is in progress"
            )

        # check whether the computation has actually resolved
        resolved, unresolved = ray.wait([self._compute_ref], timeout=0)

        # if not, return None
        if len(resolved) == 0:
            return None

        # retrieve result and populate our internal fields from the payload. A solve that did not
        # pass raises KummerSolveError here, with the adapter's note naming the store id, k and
        # the sector (design §2, P3): nothing below runs, and nothing is stored
        data = ray.get(self._compute_ref)
        self._compute_ref = None

        model: BackgroundModel = self._model_proxy.get()

        values = data["values"]
        if len(values) != len(self._z_sample):
            raise RuntimeError(
                f"GkWKBIntegration: the task returned {len(values)} samples for "
                f"{len(self._z_sample)} sample redshifts"
            )

        self._stage_1 = data["stage_1_data"]
        self._stage_2 = data["stage_2_data"]

        self._has_WKB_violation = data["has_WKB_violation"]
        self._WKB_violation_z = data["WKB_violation_z"]
        self._WKB_violation_efolds_subh = data["WKB_violation_efolds_subh"]

        self._metadata = data["metadata"]

        # the settings the exact phase was actually solved at, carried out of the solve: the
        # factory writes these into the key columns
        self._exact_phase_settings = dict(data["exact_phase_settings"])

        initial_z = self._z_init if self._z_init is not None else self._z_source.z
        H_init = model.functions.Hubble(initial_z)
        self._init_efolds_subh = log((1.0 + initial_z) * self.k.k / H_init)

        # the pieces; piece 0's B is the object's sin_coeff, as the matching formula's B was
        # before (cos_coeff = 0: the representation is a pure sine, review §8.1)
        self._pieces = [GkWKBPiece.from_payload(piece) for piece in data["pieces"]]
        self._sin_coeff = self._pieces[0].B
        self._cos_coeff = 0.0

        # estimate tau at the source redshift, needed to obtain the analytical results
        # for comparison
        H_source = model.functions.Hubble(self._z_source.z)
        tau_source = model.functions.tau(self._z_source.z)

        self._values = []
        for current_z, value in zip(self._z_sample, values):
            current_z_float = current_z.z
            H = model.functions.Hubble(current_z_float)
            tau = model.functions.tau(current_z_float)
            wBackground = model.functions.wBackground(current_z_float)

            analytic_G_rad = compute_analytic_G(
                self.k.k, 1.0 / 3.0, tau_source, tau, H_source
            )
            analytic_Gprime_rad = compute_analytic_Gprime(
                self.k.k, 1.0 / 3.0, tau_source, tau, H_source, H
            )

            analytic_G_w = compute_analytic_G(
                self.k.k, wBackground, tau_source, tau, H_source
            )
            analytic_Gprime_w = compute_analytic_Gprime(
                self.k.k, wBackground, tau_source, tau, H_source, H
            )

            self._values.append(
                GkWKBValue(
                    None,
                    current_z,
                    value["H_ratio"],
                    value["theta_mod_2pi"],
                    value["theta_div_2pi"],
                    theta_residual=value["phi"],
                    omega_WKB_sq=value["omega_WKB_sq"],
                    WKB_criterion=value["WKB_criterion"],
                    G_WKB=value["G_WKB"],
                    analytic_G_rad=analytic_G_rad,
                    analytic_Gprime_rad=analytic_Gprime_rad,
                    analytic_G_w=analytic_G_w,
                    analytic_Gprime_w=analytic_Gprime_w,
                    sin_coeff=self._sin_coeff,
                    cos_coeff=self._cos_coeff,
                    z_init=self._z_init,
                    amplitude=value["amplitude"],
                    omega=value["omega"],
                    piece_index=value["piece_index"],
                )
            )

        self._solver = self._solver_labels[data["phase_solver_label"]]

        return True


class GkWKBValue(DatastoreObject):
    def __init__(
        self,
        store_id: int,
        z: redshift,
        H_ratio: float,
        theta_mod_2pi: float,
        theta_div_2pi: int,
        omega_WKB_sq: Optional[float] = None,
        WKB_criterion: Optional[float] = None,
        G_WKB: Optional[float] = None,
        sin_coeff: Optional[float] = None,
        cos_coeff: Optional[float] = None,
        z_init: Optional[float] = None,
        analytic_G_rad: Optional[float] = None,
        analytic_Gprime_rad: Optional[float] = None,
        analytic_G_w: Optional[float] = None,
        analytic_Gprime_w: Optional[float] = None,
        theta_residual: Optional[float] = None,
        amplitude: Optional[float] = None,
        omega: Optional[float] = None,
        piece_index: Optional[int] = None,
    ):
        DatastoreObject.__init__(self, store_id)

        self._z = z
        self._H_ratio = H_ratio

        self._theta_mod_2pi = theta_mod_2pi
        self._theta_div_2pi = theta_div_2pi
        # phi, the small part of the phase, theta + k tau.delta(z_init, z): since handover prompt
        # 23, c_j + delta_j - R_a + R on piece j, formed from those small terms
        # (prompts/levin-phase-floor prompt 06 began storing it)
        self._theta_residual = theta_residual
        self._omega_WKB_sq = omega_WKB_sq
        self._WKB_criterion = WKB_criterion
        self._G_WKB = G_WKB

        self._analytic_G_rad = analytic_G_rad
        self._analytic_Gprime_rad = analytic_Gprime_rad

        self._analytic_G_w = analytic_G_w
        self._analytic_Gprime_w = analytic_Gprime_w

        self._sin_coeff = sin_coeff
        self._cos_coeff = cos_coeff

        self._z_init = z_init

        # the exact phase's readings and the piece (handover prompt 23): the amplitude
        # B_j sqrt(H_a/H) omega^-1/2, the exact omega, and which piece of the representation the
        # sample is on
        self._amplitude = amplitude
        self._omega = omega
        self._piece_index = piece_index

    def __float__(self):
        """
        Cast to float. Returns value of G_k estimated using the WKB approximation
        :return:
        """
        return self._G_WKB

    @property
    def z(self) -> redshift:
        return self._z

    @property
    def H_ratio(self) -> float:
        return self._H_ratio

    @property
    def theta_mod_2pi(self) -> float:
        return self._theta_mod_2pi

    @property
    def theta_div_2pi(self) -> int:
        return self._theta_div_2pi

    @property
    def theta_residual(self) -> Optional[float]:
        """``phi = theta + k tau.delta(z_init, z) = c_j + delta_j - R_a + R``, the small part of the
        phase, formed from small terms; the consumers build their ``phi_G`` from it.
        """
        return self._theta_residual

    @property
    def theta(self) -> int:
        return self._theta_div_2pi * TWO_PI + self._theta_mod_2pi

    @property
    def omega_WKB_sq(self) -> Optional[float]:
        """The Liouville-Green frequency squared: a diagnostic since handover prompt 23 (the
        representation uses the exact ``omega``)."""
        return self._omega_WKB_sq

    @property
    def WKB_criterion(self) -> Optional[float]:
        return self._WKB_criterion

    @property
    def G_WKB(self) -> Optional[float]:
        return self._G_WKB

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

    @property
    def sin_coeff(self) -> Optional[float]:
        """Piece 0's ``B`` (the object's matching constant); the amplitude on a later piece is
        ``amplitude``, not ``sin_coeff sqrt(H_ratio/omega)``."""
        return self._sin_coeff

    @property
    def cos_coeff(self) -> Optional[float]:
        return self._cos_coeff

    @property
    def z_init(self) -> Optional[float]:
        return self._z_init

    @property
    def amplitude(self) -> Optional[float]:
        """``B_j sqrt(H_a/H) omega^-1/2`` on this sample's piece: positive, by construction."""
        return self._amplitude

    @property
    def omega(self) -> Optional[float]:
        """The exact frequency at this sample (``ExactPhase.read``)."""
        return self._omega

    @property
    def piece_index(self) -> Optional[int]:
        return self._piece_index


class GkWKBPiece(DatastoreObject):
    """
    One piece of the representation of ``G`` (``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2, §3):
    valid for ``log(1+z)`` in ``(t_bottom, t_top]``, anchored at ``z_anchor`` (``z_init`` for piece 0,
    a declared point's own ``z(u)`` for the others), with ``G = B sqrt(H_anchor/H) omega^-1/2
    sin(Theta)``, ``Theta = -[k tau.delta(z_anchor, z) + R_anchor - R] + delta``, and
    ``c = k tau.delta(z_init, z_anchor)`` reduced exactly modulo 2pi (zero on piece 0), so that
    ``phi = c + delta - R_anchor + R``.

    Unlike ``TkWKBPiece`` it holds no end samples: those exist so that T's consumer, which splines
    in the response redshift, can run each piece's splines to its ends. G's consumer splines in
    the source redshift, across objects, and reads each object at one response redshift.
    """

    def __init__(
        self,
        store_id: Optional[int],
        index: int,
        t_top: float,
        z_top: float,
        t_bottom: float,
        z_bottom: float,
        t_anchor: float,
        z_anchor: float,
        B: float,
        delta: float,
        c: float,
        R_anchor: float,
        H_anchor: float,
    ):
        DatastoreObject.__init__(self, store_id)
        self._index = int(index)
        self._t_top = t_top
        self._z_top = z_top
        self._t_bottom = t_bottom
        self._z_bottom = z_bottom
        self._t_anchor = t_anchor
        self._z_anchor = z_anchor
        self._B = B
        self._delta = delta
        self._c = c
        self._R_anchor = R_anchor
        self._H_anchor = H_anchor

    @classmethod
    def from_payload(cls, piece: dict) -> "GkWKBPiece":
        """From one entry of ``Gk_WKB_payload``'s ``"pieces"``."""
        return cls(
            None,
            piece["index"],
            piece["t_top"],
            piece["z_top"],
            piece["t_bottom"],
            piece["z_bottom"],
            piece["t_anchor"],
            piece["z_anchor"],
            piece["B"],
            piece["delta"],
            piece["c"],
            piece["R_anchor"],
            piece["H_anchor"],
        )

    @property
    def index(self) -> int:
        return self._index

    @property
    def t_top(self) -> float:
        return self._t_top

    @property
    def z_top(self) -> float:
        return self._z_top

    @property
    def t_bottom(self) -> float:
        return self._t_bottom

    @property
    def z_bottom(self) -> float:
        return self._z_bottom

    @property
    def t_anchor(self) -> float:
        return self._t_anchor

    @property
    def z_anchor(self) -> float:
        return self._z_anchor

    @property
    def B(self) -> float:
        return self._B

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def c(self) -> float:
        return self._c

    @property
    def R_anchor(self) -> float:
        return self._R_anchor

    @property
    def H_anchor(self) -> float:
        return self._H_anchor


#: the piece table's value columns, for the factory and the inventory (TkWKBIntegration's
#: TK_PIECE_END_FIELDS pattern, without the end samples)
GK_PIECE_FIELDS = (
    "index",
    "t_top",
    "z_top",
    "t_bottom",
    "z_bottom",
    "t_anchor",
    "z_anchor",
    "B",
    "delta",
    "c",
    "R_anchor",
    "H_anchor",
)
