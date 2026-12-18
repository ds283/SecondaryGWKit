from typing import Optional

from datastorekit import DatastoreObject
from config.defaults import DEFAULT_LEVIN_THRESHOLD, DEFAULT_GKSOURCE_NUMERIC_POLICY

# One value since handover prompt 27 ([03-gksource-policy-accepts-a-value-that-raises]): a second
# value used to be accepted here, which _classify_crossover had no branch for and raised on, so it
# was legal and unusable. Every caller passes "maximize-WKB". Whether a policy step stays at all is
# prompt 30's question ([03-gk-classification-is-diagnosed-and-ignored]).
_allowed_numeric_policies = ["maximize-WKB"]


class GkSourcePolicy(DatastoreObject):
    def __init__(
        self,
        store_id: int,
        Levin_threshold: int = DEFAULT_LEVIN_THRESHOLD,
        numeric_policy: str = DEFAULT_GKSOURCE_NUMERIC_POLICY,
        label: Optional[str] = None,
    ):
        if store_id is None:
            raise ValueError("Store ID cannot be None")
        DatastoreObject.__init__(self, store_id)

        self._label = label

        self._Levin_threshold = Levin_threshold

        self._numeric_policy = GkSourcePolicy.accepted_numeric_policy(numeric_policy)

    @staticmethod
    def accepted_numeric_policy(numeric_policy: str) -> str:
        """
        The numeric_policy a GkSourcePolicy holds when asked for ``numeric_policy``: the request if
        it is allowed, otherwise the default, with a warning that names the rejected value (it used
        to name the default it substituted). The factory stores this value, not the request, so that
        the row and the object it returns agree.
        """
        if numeric_policy in _allowed_numeric_policies:
            return numeric_policy

        print(
            f'!! Unknown GkSource numeric policy "{numeric_policy}". Defaulting to policy "{DEFAULT_GKSOURCE_NUMERIC_POLICY}"'
        )
        return DEFAULT_GKSOURCE_NUMERIC_POLICY

    @property
    def Levin_threshold(self) -> float:
        return self._Levin_threshold

    @property
    def numeric_policy(self) -> str:
        return self._numeric_policy

    @property
    def label(self) -> Optional[str]:
        return self._label
