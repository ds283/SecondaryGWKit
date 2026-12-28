from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import (
    LambdaCDM_GenericEOS,
    DEFAULT_MAX_TEMPERATURE_Z_REDSHIFT,
)
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS
from Units.base import UnitsLike


class QCD_Consistent_Cosmology(LambdaCDM_GenericEOS):

    # How many e-folds inside the horizon the exact phase of T and G joins its two solvers
    # (ComputeTargets/exact_phase.py), 6 here for its default of 5:
    # - at 5, K_c refuses T at 6 of production's 50 k. At the largest k the intervals it refuses lie
    #   just below z_e5, on the cold side of the QCD crossover, where c_s^2 varies fastest. At 6 it
    #   refuses none ([02-the-exact-phase-refuses-construction-1]);
    # - the default was fixed at 5 because the phase depends on the depth where a declared break
    #   point changes side. This cosmology declares none, so that reason does not reach it.
    # The user's decision (prompts/qcd-consistent-eos/README.md section 6 D9). Every T and G row
    # records the depth it was solved at, so changing this misses the rows solved at another.
    exact_phase_junction_efolds: int = 6

    def __init__(
        self,
        store_id: int,
        units: UnitsLike,
        params,
        max_z: float = DEFAULT_MAX_TEMPERATURE_Z_REDSHIFT,
    ):
        """
        QCD_Consistent_Cosmology is a convenience wrapper that builds a ParametrizedEOS cosmology
        using the QCD_Consistent_EOS equation of state, from its committed coefficients. It takes no
        other coefficient file, because the datastore key would not record one.
        :param store_id:
        :param units:
        :param params:
        """
        LambdaCDM_GenericEOS.__init__(
            self, store_id, QCD_Consistent_EOS(units), units, params, max_z=max_z
        )
