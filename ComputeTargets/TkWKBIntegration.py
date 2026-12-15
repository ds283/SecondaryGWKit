import time
from fractions import Fraction
from math import atan2, cos, exp, expm1, fabs, log, log1p, sin, sqrt
from typing import List, Optional

import ray

from ComputeTargets import BackgroundModel, ModelProxy
from ComputeTargets.WKB_Tk import Tk_d_ln_omegaEff_dz, Tk_omegaEff_sq
from ComputeTargets.analytic_Tk import compute_analytic_T, compute_analytic_Tprime
from ComputeTargets.exact_phase import (
    SIDE_SAMPLE_STANDOFFS,
    cached_exact_phase,
)
from ComputeTargets.primitive_phase import exact_leading_phase, reduce_exactly_mod_2pi
from CosmologyConcepts import redshift, redshift_array, wavenumber, wavenumber_exit_time
from datastorekit import DatastoreObject
from LiouvilleGreen.constants import TWO_PI
from MetadataConcepts import store_tag
from Quadrature.integration_metadata import IntegrationData, IntegrationSolver
from Quadrature.integrators.WKB_phase_function import PHASE_SOLVER_LABEL
from Units import check_units
from config.defaults import DEFAULT_FLOAT_PRECISION

#: the sector the transfer function's exact phase is solved in (ComputeTargets/exact_phase.py)
TK_SECTOR = "Tk"

#: the solver label the object records its phase and friction under. main.py registers one
#: label for the WKB phase, today's; handover prompt 23 replaces it for both sectors
#: (docs/handover/PHASE-REPAIR-DESIGN.md §4), so until then T records the label main.py has
TK_PHASE_SOLVER_LABEL = PHASE_SOLVER_LABEL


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
# the representation (docs/handover/PHASE-REPAIR-DESIGN.md §1.2)
# ---------------------------------------------------------------------------------------------


def _match(model, z: float, omega: float, dln_omega_dz: float, T: float, Tprime: float):
    """
    Production's matching formula, unchanged: ``(B, delta)`` with
    ``T = B sqrt(H_a/H) omega^-1/2 e^F sin(Theta + delta)``, ``Theta = 0`` at ``z``, reproducing
    ``(T, T')`` there. ``omega`` and ``d ln omega/dz`` are the exact phase's; epsilon and c_s^2 are
    read at ``z``.
    """
    f = model.functions
    one_plus_z = 1.0 + z
    eps = f.epsilon(z)
    cs2 = f.wPerturbations(z)
    sqrt_omega = sqrt(omega)
    raw_cos = sqrt_omega * T
    raw_sin = (
        Tprime + (T / 2.0) * (dln_omega_dz + (eps - 3.0 * (1.0 + cs2)) / one_plus_z)
    ) / sqrt_omega
    # with delta = atan2(raw_cos, raw_sin), B > 0 reproduces the initial data (review §8.1)
    return sqrt(raw_cos * raw_cos + raw_sin * raw_sin), atan2(raw_cos, raw_sin)


def _converted(model, reading, z_at: float):
    """
    omega, d ln omega/dz and d ln M/dz from a reading taken at one side of a declared point:
    alpha = (1+z) omega is formed there, the background (epsilon, c_s^2) read there, and both are
    converted at the point's own 1 + z_at, so that the two sides are compared at the same 1 + z
    (prompt 19's ``bp_rep.Bg.local`` with ``z_at``).
    """
    f = model.functions
    s = 1.0 + z_at
    omega = reading.alpha / s
    dln_omega_dz = (reading.p - 1.0) / s
    dlnM_dz = (
        -f.epsilon(reading.z) / (2.0 * s)
        - 0.5 * dln_omega_dz
        + 1.5 * (1.0 + f.wPerturbations(reading.z)) / s
    )
    return omega, dln_omega_dz, dlnM_dz


class _PieceBuilder:
    """One piece while the task builds it: anchored at z_a (t_a), valid for t in (t_bottom, t_top]."""

    def __init__(self, index, t_anchor, z_anchor, t_top, z_top, B, delta, c, R_a, H_a):
        self.index = index
        self.t_anchor = t_anchor
        self.z_anchor = z_anchor
        self.t_top = t_top
        self.z_top = z_top
        self.t_bottom = None
        self.z_bottom = None
        self.B = B
        self.delta = delta
        self.c = c
        self.R_anchor = R_a
        self.H_anchor = H_a
        self.ends = {}

    def theta_exact(self, k: float, cs_tau, z: float, R: float) -> Fraction:
        """``Theta_j(z) = -[k cs_tau.delta(z_a, z) + R_a - R] + delta_j``, exactly."""
        return exact_leading_phase(
            k,
            cs_tau,
            self.z_anchor,
            z,
            sign=-1,
            small_terms=(-self.R_anchor, R, self.delta),
        )

    def phi(self, R: float) -> float:
        """``phi_j = c_j + delta_j - R_a + R``: four small terms, summed exactly, rounded once."""
        return float(
            Fraction(self.c)
            + Fraction(self.delta)
            - Fraction(self.R_anchor)
            + Fraction(R)
        )

    def amplitude(self, model, z: float, omega: float, H: float) -> float:
        """``M = B_j sqrt(H_a/H) omega^-1/2 e^{F(z_a, z)}``."""
        return (
            self.B
            * sqrt(self.H_anchor / H / omega)
            * exp(model.functions.friction_F.delta(self.z_anchor, z))
        )

    def end_sample(self, model, phase, t: float) -> dict:
        """The piece's own reading at t = u -+ 2 sigma (an end sample: not a redshift row)."""
        r = phase.read_t(t)
        H = model.functions.Hubble(r.z)
        return {
            "t": t,
            "M": self.amplitude(model, r.z, r.omega, H),
            "dlnM_dz": r.dlnM_dz,
            "phi": self.phi(r.R),
            "omega": r.omega,
        }

    def payload(self) -> dict:
        return {
            "index": self.index,
            "t_top": self.t_top,
            "z_top": self.z_top,
            "t_bottom": self.t_bottom,
            "z_bottom": self.z_bottom,
            "t_anchor": self.t_anchor,
            "z_anchor": self.z_anchor,
            "B": self.B,
            "delta": self.delta,
            "c": self.c,
            "R_anchor": self.R_anchor,
            "H_anchor": self.H_anchor,
            "ends": {side: dict(v) for side, v in self.ends.items()},
        }


def Tk_WKB_payload(
    model_proxy,
    k_exit,
    z_init: float,
    T_init: float,
    Tprime_init: float,
    z_sample,
) -> dict:
    """
    The transfer function on the exact phase (docs/handover/PHASE-REPAIR-DESIGN.md §1.2), as
    prompt 19's ``bp_rep.Rep`` builds it, with the phase formed exactly. The body of the Ray task
    ``compute_Tk_WKB``; callable directly, with no Ray runtime.

    - **The solve:** ``cached_exact_phase(model, k_exit, "Tk", model.z_sample, store_id)``, one
      per (model, k) per worker. A ``KummerSolveError`` propagates, with the adapter's note naming
      the store id, k and the sector: nothing is returned and nothing is stored (design §2, P3).
    - **Piece 0** is anchored at ``z_init``: production's matching formula with the exact omega and
      d ln omega/dz read there, and ``T_init``, ``Tprime_init``.
    - **A re-match at every declared point** ``u`` below the anchor and above the lowest sample,
      from the adapter's own points (the cosmology's declaration): T and T' from the piece above,
      its state at ``u + sigma`` and its phase, friction and 1 + z at ``u``; matched with the lower
      side's omega, d ln omega/dz, epsilon and c_s^2 at ``u - sigma``; the new piece anchored at
      ``z(u)`` with ``R_a = R(u - sigma)``, ``H_a = H(u - sigma)``.
    - **Per sample:** ``Theta_j`` exactly (``exact_leading_phase``) and reduced exactly; ``M``,
      ``d ln M/dz``, the exact omega; ``phi_j = c_j + delta_j - R_a + R`` from small terms;
      ``T = M sin Theta_j``.
    - **End samples** at ``u -+ 2 sigma`` for each point inside the sampled range, so that each
      piece's splines run to its ends (prompt 22 §2.1, Q4: the straddling pair was measured and
      not taken).
    """
    start = time.perf_counter()

    k_wavenumber: wavenumber = k_exit.k
    k = float(k_wavenumber.k)
    z_init = float(z_init)
    check_units(k_wavenumber, model_proxy)

    model: BackgroundModel = model_proxy.get()
    f = model.functions
    cs_tau = f.cs_tau

    z_list: List[float] = z_sample.as_float_list()
    if len(z_list) == 0:
        raise RuntimeError("Tk_WKB_payload: no sample redshifts were supplied")

    phase, reused = cached_exact_phase(
        model,
        k_exit,
        TK_SECTOR,
        model.z_sample,
        store_id=getattr(model_proxy, "store_id", None),
    )
    solve_time = time.perf_counter() - start

    standoff = phase.standoff

    # piece 0, at the numerical stop
    t_init = log1p(z_init)
    r0 = phase.read_t(t_init)
    H_init = f.Hubble(z_init)
    B0, delta0 = _match(model, z_init, r0.omega, r0.dln_omega_dz, T_init, Tprime_init)
    piece = _PieceBuilder(
        0, t_init, z_init, t_init, z_init, B0, delta0, 0.0, r0.R, H_init
    )
    pieces = [piece]

    t_samples = [log1p(z) for z in z_list]
    t_lowest, t_highest = min(t_samples), max(t_samples)

    # The re-match: [18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]. The
    # amplitude carries sqrt(H), so carried across a discontinuity unchanged it would jump by
    # (1/2) Delta H/H. Matching (T, T') again on the lower side moves B by exactly
    # sqrt(H_-/H_+), up to the square root's second-order term -(Delta H/H)^2/8, -2.37e-9 at
    # QCD's points (HYBRID-BREAKPOINTS.md §5.2, R1; design §5 rounds it to 2.4e-9).
    below = sorted((u for u in phase.points if t_lowest < u < t_init), reverse=True)
    for u in below:
        z_b = expm1(u)
        r_hi = phase.read_t(u + standoff, "hi")
        r_lo = phase.read_t(u - standoff, "lo")

        # the piece above at the point: its state at u + sigma, its phase, friction and 1 + z at
        # u. The phase is formed exactly over the piece's span and reduced exactly before its
        # sine and cosine: never k * float(delta), which costs an ulp of k x
        # ([02-consumer-phi-below-the-storage-granularity])
        om_hi, _, dlnM_hi = _converted(model, r_hi, z_b)
        _, theta_up = reduce_exactly_mod_2pi(piece.theta_exact(k, cs_tau, z_b, r_hi.R))
        a_up = piece.amplitude(model, z_b, om_hi, f.Hubble(r_hi.z))
        T_up = a_up * sin(theta_up)
        Tprime_up = T_up * dlnM_hi + a_up * om_hi * cos(theta_up)

        # the lower side at u - sigma, converted at 1 + z(u); matched there
        om_lo, dlno_lo, _ = _converted(model, r_lo, z_b)
        B_lo, delta_lo = _match(model, r_lo.z, om_lo, dlno_lo, T_up, Tprime_up)

        # c_j = k cs_tau.delta(z_init, z(u)), reduced exactly: phi on the new piece is formed from
        # it and small terms, never from the difference of two numbers of size k x
        _, c_lo = reduce_exactly_mod_2pi(
            exact_leading_phase(k, cs_tau, z_init, z_b, sign=+1)
        )

        piece.t_bottom = u
        piece.z_bottom = z_b
        piece = _PieceBuilder(
            len(pieces), u, z_b, u, z_b, B_lo, delta_lo, c_lo, r_lo.R, f.Hubble(r_lo.z)
        )
        pieces.append(piece)
    piece.t_bottom = t_lowest
    piece.z_bottom = expm1(t_lowest)

    # end samples, u -+ 2 sigma, for each point strictly inside the sampled range (prompt 19's
    # side_samples): the bottom end of the piece above it and the top end of the piece below
    side = SIDE_SAMPLE_STANDOFFS * standoff
    for above, below_piece in zip(pieces[:-1], pieces[1:]):
        u = above.t_bottom
        if t_lowest < u < t_highest:
            above.ends["bottom"] = above.end_sample(model, phase, u + side)
            below_piece.ends["top"] = below_piece.end_sample(model, phase, u - side)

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
            pc.theta_exact(k, cs_tau, z, r.R)
        )
        M = pc.amplitude(model, z, r.omega, H)

        # the Liouville-Green diagnostics, as before: the frequency LG would have used and its
        # validity criterion (nothing is built from them)
        omega_WKB_sq = Tk_omegaEff_sq(model, k, z)
        WKB_criterion = fabs(Tk_d_ln_omegaEff_dz(model, k, z)) / sqrt(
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
                "friction": f.friction_F.delta(z_init, z),
                "M": M,
                "dlnM_dz": r.dlnM_dz,
                "omega": r.omega,
                "T_WKB": M * sin(theta_mod_2pi),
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
        "friction_data": _empty_integration_data(),
        "phase_solver_label": TK_PHASE_SOLVER_LABEL,
        "friction_solver_label": TK_PHASE_SOLVER_LABEL,
        "has_WKB_violation": has_WKB_violation,
        "WKB_violation_z": WKB_violation_z,
        "WKB_violation_efolds_subh": WKB_violation_efolds_subh,
        # compact: persisted as JSON in a String(DEFAULT_STRING_LENGTH) column
        "metadata": {
            "solver": "exact-phase",
            "sector": TK_SECTOR,
            "reused": bool(reused),
            "pieces": len(pieces),
            "junction_moved": bool(phase.junction.moved),
            "kc_intervals": int(diagnostics["kc_intervals"]),
            "K_steps": int(diagnostics["K_steps"]),
        },
    }


@ray.remote
def compute_Tk_WKB(model_proxy, k_exit, z_init, T_init, Tprime_init, z_sample) -> dict:
    """The Ray task: a thin wrapper of ``Tk_WKB_payload``, whose result is a plain payload."""
    return Tk_WKB_payload(model_proxy, k_exit, z_init, T_init, Tprime_init, z_sample)


class TkWKBIntegration(DatastoreObject):
    """
    The transfer function in its Liouville-Green (WKB) region, on the exact phase
    (``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2; handover prompt 22).

    ``compute()`` runs ``compute_Tk_WKB``, whose body is ``Tk_WKB_payload``: one solve of Kummer's
    equation per (model, k) for the exact non-oscillatory phase (``ComputeTargets/exact_phase.py``,
    served from the worker's cache), then the representation of ``bp_rep.Rep``: piece 0 matched to
    ``(T_init, T'_init)`` at ``z_init`` with production's matching formula and the exact omega, and
    a re-match at every declared point below it. ``store()`` turns that payload into the values and
    the pieces. Per sample a value holds ``Theta`` (exactly reduced), ``phi`` (``theta_residual``,
    formed from small terms), the amplitude ``M`` with its ``e^F``, ``d ln M/dz``, the exact omega and
    the piece index; per piece a ``TkWKBPiece`` holds its constants and its end samples.

    The lookup key's accuracy half is the exact phase's settings (``exact_phase_settings()``); the
    phase residual table ``rho`` and its Gauss order no longer enter ``T`` (they stay for ``G`` until
    handover prompt 23). A solve that does not pass raises ``KummerSolveError`` out of ``store()``,
    with the adapter's note naming the store id, ``k`` and the sector; nothing is stored.

    It starts from a ``TkNumericIntegration``'s stop point, and since prompt 07 of
    ``prompts/datastore-integrity`` it carries that row's serial, ``numeric_serial``, from
    construction to ``store()``: the parent is in the datastore key, and the factory's ``store()``
    checks that ``z_init``, ``T_init`` and ``Tprime_init`` are the parent's stop values bit for bit.
    Constructing one without a parent is an error. The one exception is the unpopulated object a
    reader's ``labels_only`` lookup returns when nothing matches (``labels_only=True``): it reports
    absence and cannot be computed.
    """

    def __init__(
        self,
        payload,
        solver_labels: dict,
        model: ModelProxy,
        k: wavenumber_exit_time,
        numeric_serial: Optional[int] = None,
        z_init: Optional[float] = None,
        T_init: Optional[float] = None,
        Tprime_init: Optional[float] = None,
        z_sample: Optional[redshift_array] = None,
        label: Optional[str] = None,
        tags: Optional[List[store_tag]] = None,
        labels_only: bool = False,
    ):
        k_wavenumber: wavenumber = k.k
        check_units(k_wavenumber, model)

        # the TkNumericIntegration this object starts from (prompts/datastore-integrity, prompt
        # 07). A transfer function's WKB part is always seeded from one, so there is no
        # parentless form -- except a reader's labels-only miss, which is a report of absence
        if numeric_serial is None and not labels_only:
            raise ValueError(
                "TkWKBIntegration: constructed without a numeric parent. A TkWKBIntegration "
                "starts from a TkNumericIntegration's stop point, and names it (numeric_serial)"
            )
        if numeric_serial is not None and labels_only:
            raise ValueError(
                "TkWKBIntegration: labels_only is the reader's parentless miss, and was given a "
                "numeric parent"
            )
        self._numeric_serial = numeric_serial
        self._labels_only = labels_only

        self._solver_labels = solver_labels
        self._z_sample = z_sample

        self._z_init = z_init
        self._T_init = T_init
        self._Tprime_init = Tprime_init

        if payload is None:
            DatastoreObject.__init__(self, None)

            self._stage_1 = IntegrationData(
                compute_time=None,
                compute_steps=None,
                RHS_evaluations=None,
                mean_RHS_time=None,
                max_RHS_time=None,
                min_RHS_time=None,
            )
            self._stage_2 = IntegrationData(
                compute_time=None,
                compute_steps=None,
                RHS_evaluations=None,
                mean_RHS_time=None,
                max_RHS_time=None,
                min_RHS_time=None,
            )
            self._friction_data = IntegrationData(
                compute_time=None,
                compute_steps=None,
                RHS_evaluations=None,
                mean_RHS_time=None,
                max_RHS_time=None,
                min_RHS_time=None,
            )

            self._has_WKB_violation = None
            self._WKB_violation_z = None
            self._WKB_violation_efolds_subh = None

            self._init_efolds_subh = None
            self._metadata = None

            # nothing has been computed and no row is behind us, so there are no settings to
            # report yet; store() fills them from the payload the task returns
            self._exact_phase_settings = None
            self._pieces = None

            self._phase_solver = None
            self._friction_solver = None

            self._sin_coeff = None
            self._cos_coeff = None
            self._values = None

        else:
            DatastoreObject.__init__(self, payload["store_id"])

            self._stage_1 = payload["stage_1_data"]
            self._stage_2 = payload["stage_2_data"]
            self._friction_data = payload["friction_data"]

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

            self._phase_solver = payload["phase_solver"]
            self._friction_solver = payload["friction_solver"]

            self._sin_coeff = payload["sin_coeff"]
            self._cos_coeff = payload["cos_coeff"]
            self._values = payload["values"]

        # we only expect the WKB method to give a good approximation on sufficiently subhorizon
        # scales, so we should validate that none of the sample points are too close to horizon re-entry
        if z_sample is not None:
            if z_init is None:
                raise ValueError(
                    f"If z_sample is not None, then z_init must also be set"
                )

            z_limit: float = k.z_exit_subh_e3

            for z in z_sample:
                # check that each sample redshift is not too close to the horizon, or outside it, for this k-mode
                z_float = float(z)

                if z_float > z_limit - DEFAULT_FLOAT_PRECISION:
                    raise ValueError(
                        f"Specified response redshift z={z_float:.5g} is closer than 3-folds to horizon re-entry for wavenumber k={k_wavenumber:.5g}/Mpc"
                    )

                # also, check that each response redshift is later than the specified initial redshift
                if z_float > z_init:
                    raise ValueError(
                        f"Redshift sample point z={z_float:.5g} exceeds initial redshift z={z_init:.5g}"
                    )

        # store parameters
        self._label = label
        self._tags = tags if tags is not None else []

        self._model_proxy = model

        self._k_exit = k

        self._compute_ref = None

    # The exact phase's settings, and -- since handover prompt 22 -- the accuracy half of this
    # object's datastore lookup key, in place of rho_gauss_order. As rho_gauss_order did since
    # prompts/tolerance-convergence prompt 05b, this reports what the object was built at -- the
    # solve's own settings on the compute path (store(), from the task's payload), the row's
    # columns on the rehydration path (__init__, from the factory's payload) -- while build()
    # filters on exact_phase_settings() read at call time, so a row solved at other settings is a
    # different row rather than a miss to repair.
    @property
    def exact_phase_settings(self) -> dict:
        if self._exact_phase_settings is None:
            raise RuntimeError(
                "TkWKBIntegration: exact_phase_settings was read before this object had them. "
                "They are the settings its exact phase was solved at, so they exist only once "
                "the object has been computed (store()) or rehydrated from a row."
            )

        return dict(self._exact_phase_settings)

    @property
    def pieces(self) -> List["TkWKBPiece"]:
        """The representation's pieces, in order from the anchor down (``TkWKBPiece``)."""
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "TkWKBIntegration: pieces read but _do_not_populate is set"
            )
        if self._pieces is None:
            raise RuntimeError("pieces have not yet been populated")
        return self._pieces

    @property
    def numeric_serial(self) -> Optional[int]:
        """The serial of the TkNumericIntegration this object starts from; None only for a
        reader's labels-only miss."""
        return self._numeric_serial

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
        return self._z_init

    @property
    def T_init(self) -> Optional[float]:
        return self._T_init

    @property
    def Tprime_init(self) -> Optional[float]:
        return self._Tprime_init

    @property
    def label(self) -> str:
        return self._label

    @property
    def tags(self) -> List[store_tag]:
        return self._tags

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
    def friction_data(self) -> IntegrationData:
        if self._values is None:
            raise RuntimeError("values have not yet been populated")

        return self._friction_data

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
    def phase_solver(self) -> IntegrationSolver:
        if self._phase_solver is None:
            raise RuntimeError("solver has not yet been populated")
        return self._phase_solver

    @property
    def friction_solver(self) -> IntegrationSolver:
        if self._friction_solver is None:
            raise RuntimeError("solver has not yet been populated")
        return self._friction_solver

    @property
    def values(self) -> List:
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "TkWKBIntegration: values read but _do_not_populate is set"
            )

        if self._values is None:
            raise RuntimeError("values has not yet been populated")
        return self._values

    def compute(self, label: Optional[str] = None):
        if hasattr(self, "_do_not_populate"):
            raise RuntimeError(
                "TkWKBIntegration: compute() called but _do_not_populate is set"
            )

        if self._values is not None:
            raise RuntimeError("values have already been computed")

        if self._numeric_serial is None:
            raise RuntimeError(
                "TkWKBIntegration: compute() called on a labels-only query object, which has no "
                "numeric parent to start from"
            )

        if self._z_sample is None or self._z_init is None:
            raise RuntimeError(
                "Object has not been configured correctly for a concrete calculation (z_init or z_sample is missing). It can only represent a query."
            )

        # replace label if specified
        if label is not None:
            self._label = label

        model: BackgroundModel = self._model_proxy.get()

        # check that WKB approximation is likely to be valid at the specified initial time
        omega_WKB_sq_init = Tk_omegaEff_sq(model, self._k_exit.k.k, self._z_init)
        d_ln_omega_WKB_init = Tk_d_ln_omegaEff_dz(model, self._k_exit.k.k, self.z_init)

        if omega_WKB_sq_init < 0.0:
            raise ValueError(
                f"omega_WKB^2 must be non-negative at the initial time (k={self._k_exit.k.k_inv_Mpc}/Mpc, z_init={self._z_init:.5g}, omega_WKB^2={omega_WKB_sq_init:.5g})"
            )

        WKB_criterion_init = fabs(d_ln_omega_WKB_init) / sqrt(omega_WKB_sq_init)
        if WKB_criterion_init > 1.0:
            print(f"!! Warning (TkWKBIntegration) k={self._k_exit.k.k_inv_Mpc:.5g}/Mpc")
            print(
                f"|    WKB diagnostic |d(omega) / omega^2| exceeds unity at initial time (value={WKB_criterion_init:.5g}, z_init={self._z_init:.5g})"
            )
            print(f"     This may lead to meaningless results.")

        # the exact phase, the representation and the samples: Tk_WKB_payload, run as a Ray task
        # so that the adapter's per-worker cache serves every object of this k (design §2, P2)
        self._compute_ref = compute_Tk_WKB.remote(
            self._model_proxy,
            self._k_exit,
            self._z_init,
            self._T_init,
            self._Tprime_init,
            self._z_sample,
        )
        return self._compute_ref

    def store(self) -> Optional[bool]:
        if self._compute_ref is None:
            raise RuntimeError(
                "TkWKBIntegration: store() called, but no compute() is in progress"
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
                f"TkWKBIntegration: the task returned {len(values)} samples for "
                f"{len(self._z_sample)} sample redshifts"
            )

        self._stage_1 = data["stage_1_data"]
        self._stage_2 = data["stage_2_data"]
        self._friction_data = data["friction_data"]

        self._has_WKB_violation = data["has_WKB_violation"]
        self._WKB_violation_z = data["WKB_violation_z"]
        self._WKB_violation_efolds_subh = data["WKB_violation_efolds_subh"]

        self._metadata = data["metadata"]

        # the settings the exact phase was actually solved at, carried out of the solve: the
        # factory writes these into the key columns
        self._exact_phase_settings = dict(data["exact_phase_settings"])

        H_init = model.functions.Hubble(self._z_init)
        self._init_efolds_subh = log((1.0 + self._z_init) * self.k.k / H_init)

        # the pieces; piece 0's B is the object's sin_coeff, as the matching formula's B was
        # before (cos_coeff = 0: the representation is a pure sine, review §8.1)
        self._pieces = [TkWKBPiece.from_payload(piece) for piece in data["pieces"]]
        self._sin_coeff = self._pieces[0].B
        self._cos_coeff = 0.0

        self._values = []
        for current_z, value in zip(self._z_sample, values):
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

            self._values.append(
                TkWKBValue(
                    None,
                    current_z,
                    value["H_ratio"],
                    value["theta_mod_2pi"],
                    value["theta_div_2pi"],
                    value["friction"],
                    theta_residual=value["phi"],
                    omega_WKB_sq=value["omega_WKB_sq"],
                    WKB_criterion=value["WKB_criterion"],
                    T_WKB=value["T_WKB"],
                    analytic_T_rad=analytic_T_rad,
                    analytic_Tprime_rad=analytic_Tprime_rad,
                    analytic_T_w=analytic_T_w,
                    analytic_Tprime_w=analytic_Tprime_w,
                    sin_coeff=self._sin_coeff,
                    cos_coeff=self._cos_coeff,
                    z_init=self._z_init,
                    M=value["M"],
                    dlnM_dz=value["dlnM_dz"],
                    omega=value["omega"],
                    piece_index=value["piece_index"],
                )
            )

        self._phase_solver = self._solver_labels[data["phase_solver_label"]]
        self._friction_solver = self._solver_labels[data["friction_solver_label"]]

        return True


class TkWKBValue(DatastoreObject):
    def __init__(
        self,
        store_id: int,
        z: redshift,
        H_ratio: float,
        theta_mod_2pi: float,
        theta_div_2pi: int,
        friction: float,
        omega_WKB_sq: Optional[float] = None,
        WKB_criterion: Optional[float] = None,
        T_WKB: Optional[float] = None,
        sin_coeff: Optional[float] = None,
        cos_coeff: Optional[float] = None,
        z_init: Optional[float] = None,
        analytic_T_rad: Optional[float] = None,
        analytic_Tprime_rad: Optional[float] = None,
        analytic_T_w: Optional[float] = None,
        analytic_Tprime_w: Optional[float] = None,
        theta_residual: Optional[float] = None,
        M: Optional[float] = None,
        dlnM_dz: Optional[float] = None,
        omega: Optional[float] = None,
        piece_index: Optional[int] = None,
    ):
        DatastoreObject.__init__(self, store_id)

        self._z = z
        self._H_ratio = H_ratio

        self._theta_mod_2pi = theta_mod_2pi
        self._theta_div_2pi = theta_div_2pi
        # phi, the small part of the phase, theta + k cs_tau.delta(z_init, z): since handover
        # prompt 22, c_j + delta_j - R_a + R on piece j, formed from those small terms
        # (prompts/levin-phase-floor prompt 06 began storing it); None for a value read from a
        # store written before prompt 06
        self._theta_residual = theta_residual
        # the exact phase's readings and the piece (handover prompt 22): the amplitude M with its
        # e^F, d ln M/dz, the exact omega, and which piece of the representation the sample is on
        self._M = M
        self._dlnM_dz = dlnM_dz
        self._omega = omega
        self._piece_index = piece_index
        self._friction = friction
        self._omega_WKB_sq = omega_WKB_sq
        self._WKB_criterion = WKB_criterion
        self._T_WKB = T_WKB

        self._analytic_T_rad = analytic_T_rad
        self._analytic_Tprime_rad = analytic_Tprime_rad

        self._analytic_T_w = analytic_T_w
        self._analytic_Tprime_w = analytic_Tprime_w

        self._sin_coeff = sin_coeff
        self._cos_coeff = cos_coeff

        self._z_init = z_init

    def __float__(self):
        """
        Cast to float. Returns value of G_k estimated using the WKB approximation
        :return:
        """
        return self._T_WKB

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
        """``phi = theta + k cs_tau.delta(z_init, z)``, the small part of the phase: on piece j,
        ``c_j + delta_j - R_a + R(z)``, formed from those small terms. ``TkSourceFunctions``
        splines it per piece.
        """
        return self._theta_residual

    @property
    def M(self) -> Optional[float]:
        """The amplitude ``B_j sqrt(H_a/H) omega^-1/2 e^{F(z_a, z)}`` on the sample's piece."""
        return self._M

    @property
    def dlnM_dz(self) -> Optional[float]:
        """``d ln M/dz`` from the exact phase's reading."""
        return self._dlnM_dz

    @property
    def omega(self) -> Optional[float]:
        """The exact phase's omega, ``d theta/dz`` (not the Liouville-Green one)."""
        return self._omega

    @property
    def piece_index(self) -> Optional[int]:
        """The index of the piece of the representation the sample lies on."""
        return self._piece_index

    @property
    def theta(self) -> float:
        return self._theta_div_2pi * TWO_PI + self._theta_mod_2pi

    @property
    def friction(self) -> float:
        return self._friction

    @property
    def omega_WKB_sq(self) -> Optional[float]:
        return self._omega_WKB_sq

    @property
    def WKB_criterion(self) -> Optional[float]:
        return self._WKB_criterion

    @property
    def T_WKB(self) -> Optional[float]:
        return self._T_WKB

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
    def sin_coeff(self) -> Optional[float]:
        return self._sin_coeff

    @property
    def cos_coeff(self) -> Optional[float]:
        return self._cos_coeff

    @property
    def z_init(self) -> Optional[float]:
        return self._z_init


#: the end samples a piece carries, by side, and the quantities each holds
TK_PIECE_END_SIDES = ("top", "bottom")
TK_PIECE_END_FIELDS = ("t", "M", "dlnM_dz", "phi", "omega")


class TkWKBPiece(DatastoreObject):
    """
    One piece of the representation of ``T`` (``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.2, §3):
    valid for ``log(1+z)`` in ``(t_bottom, t_top]``, anchored at ``z_anchor`` (``z_init`` for piece 0,
    a declared point's own ``z(u)`` for the others), with ``T = B sqrt(H_anchor/H) omega^-1/2
    e^{F(z_anchor, z)} sin(Theta)``, ``Theta = -[k cs_tau.delta(z_anchor, z) + R_anchor - R] + delta``,
    and ``c = k cs_tau.delta(z_init, z_anchor)`` reduced exactly modulo 2pi (zero on piece 0), so
    that ``phi = c + delta - R_anchor + R``.

    ``top_end`` and ``bottom_end`` are its end samples, at ``u -+ 2 sigma`` of the declared point that
    ends it, where that point lies inside the sampled range (handover prompt 22 §2.1, Q4): dicts
    of ``t``, ``M``, ``d ln M/dz``, ``phi`` and ``omega``, or ``None``. They are not redshift rows: two
    of them lie 4 sigma = 4e-12 apart in ``t``, where a redshift row is identified to 1e-7 relative.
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
        top_end: Optional[dict] = None,
        bottom_end: Optional[dict] = None,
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
        for name, end in (("top_end", top_end), ("bottom_end", bottom_end)):
            if end is not None and set(end) != set(TK_PIECE_END_FIELDS):
                raise ValueError(
                    f"TkWKBPiece: {name} must hold exactly {TK_PIECE_END_FIELDS} "
                    f"(got {sorted(end)})"
                )
        self._top_end = dict(top_end) if top_end is not None else None
        self._bottom_end = dict(bottom_end) if bottom_end is not None else None

    @classmethod
    def from_payload(cls, piece: dict) -> "TkWKBPiece":
        """From one entry of ``Tk_WKB_payload``'s ``"pieces"``."""
        ends = piece["ends"]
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
            top_end=ends.get("top"),
            bottom_end=ends.get("bottom"),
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

    @property
    def top_end(self) -> Optional[dict]:
        return dict(self._top_end) if self._top_end is not None else None

    @property
    def bottom_end(self) -> Optional[dict]:
        return dict(self._bottom_end) if self._bottom_end is not None else None
