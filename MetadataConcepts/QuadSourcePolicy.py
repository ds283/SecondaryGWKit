from typing import Optional

from datastorekit import DatastoreObject
from config.defaults import DEFAULT_LEVIN_THRESHOLD, DEFAULT_QUADSOURCE_NUMERIC_POLICY

# One value, spelled as GkSourcePolicy spells it, since handover prompt 27
# ([03-quadsource-policy-vocabulary-differs]): this list held a second value, spelled differently
# from GkSourcePolicy's spelling of it. Nothing reads this field (see the class docstring); the
# value is the policy's identity in the store.
_allowed_numeric_policies = ["maximize-WKB"]


class QuadSourcePolicy(DatastoreObject):
    """
    Persisted configuration object for the quadratic source time integral, the QuadSource
    analogue of GkSourcePolicy.

    **No computation reads its fields.** It is created in main.py and threaded through
    run_pipeline, and since prompts/datastore-integrity prompt 08 every QuadSourceIntegral is
    keyed on one (the column `quad_policy_serial`, with a foreign key to this class's table): the
    row records which policy it was made under. But neither ComputeTargets/QuadSource.py nor
    ComputeTargets/QuadSourceIntegral.py consults either field, and this is deliberate as of
    prompt 10 of prompts/source-remediation:

      * `numeric_policy` would choose a numeric/WKB crossover inside an overlap region, as
        GkSourcePolicy.numeric_policy does for the Green's function. The transfer function has
        no overlap: main.py integrates TkNumericIntegration in mode="stop" down to a phase
        minimum and starts TkWKBIntegration at exactly that redshift, so the hand-over is a
        single, already-determined redshift recoverable from the stored objects
        (ComputeTargets/TkSourceFunctions.py). There is no choice left to make.

      * `Levin_threshold` would be a minimum oscillation rate below which a sub-interval of the
        source integral is sent to ordinary quadrature instead of Levin quadrature. Since prompt
        08 (audit 2026-09 A4/QI-6) every sub-interval carrying an oscillatory factor is handed to
        adaptive_levin_sincos, whose own total-variation gate decides per region whether to use
        the Levin rule or Clenshaw-Curtis. A threshold here would duplicate that decision using
        less information (it cannot see the composed phase theta_G +/- theta_q +/- theta_r).
        Prompt 08 section 6 measured the cost of relying on the driver's gate in the weakly
        oscillatory regime -- 2.65-3.56x the wall-clock of the old direct quadrature, for
        1.00-1.44x the integrand evaluations, the excess being per-region driver overhead -- and
        the author's decision was to accept it and improve the driver's choice of fallback in
        AdaptiveLevin/ rather than to reinstate a threshold here.

    The object stays persisted and threaded so that a future policy for this stage has somewhere
    to live, and so that each QuadSourceIntegral records the policy it was made under. Do not read
    `Levin_threshold` from a compute target without revisiting the reasoning above.
    """

    def __init__(
        self,
        store_id: int,
        Levin_threshold: int = DEFAULT_LEVIN_THRESHOLD,
        numeric_policy: str = DEFAULT_QUADSOURCE_NUMERIC_POLICY,
        label: Optional[str] = None,
    ):
        if store_id is None:
            raise ValueError("Store ID cannot be None")
        DatastoreObject.__init__(self, store_id)

        self._label = label

        self._Levin_threshold = Levin_threshold

        self._numeric_policy = QuadSourcePolicy.accepted_numeric_policy(numeric_policy)

    @staticmethod
    def accepted_numeric_policy(numeric_policy: str) -> str:
        """
        The numeric_policy a QuadSourcePolicy holds when asked for ``numeric_policy``: the request
        if it is allowed, otherwise the default, with a warning that names the rejected value (it
        used to name the default it substituted). The factory's build() stores this value, not the
        request, so that the row and the object it returns agree.
        """
        if numeric_policy in _allowed_numeric_policies:
            return numeric_policy

        print(
            f'!! Unknown Quadsource numeric policy "{numeric_policy}". Defaulting to policy "{DEFAULT_QUADSOURCE_NUMERIC_POLICY}"'
        )
        return DEFAULT_QUADSOURCE_NUMERIC_POLICY

    @property
    def Levin_threshold(self) -> float:
        return self._Levin_threshold

    @property
    def numeric_policy(self) -> str:
        return self._numeric_policy

    @property
    def label(self) -> Optional[str]:
        return self._label
