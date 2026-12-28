"""
``check_cosmology`` tells two cosmologies of different types apart (``prompts/qcd-consistent-eos``
prompt 02, §1.3 step 5). Each cosmology type has its own table and every table's serials start at 1,
so a ``store_id`` alone does not name a cosmology. No Ray, no datastore.
"""

import unittest
from types import SimpleNamespace

from CosmologyModels.base import check_cosmology
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units import Mpc_units


class TestCheckCosmology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        units, params = Mpc_units(), Planck2018()
        cls.lambdacdm = LambdaCDM(store_id=1, units=units, params=params)
        cls.other_serial = LambdaCDM(store_id=2, units=units, params=params)
        cls.consistent = QCD_Consistent_Cosmology(
            store_id=1, units=units, params=params, max_z=1.0e6
        )

    def _forms(self, cosmology):
        """a bare cosmology, and an object that holds one"""
        return cosmology, SimpleNamespace(cosmology=cosmology)

    def _pairs(self, a, b):
        return [(x, y) for x in self._forms(a) for y in self._forms(b)]

    def test_the_same_cosmology_passes_bare_or_held_on_either_side(self):
        for a, b in self._pairs(self.lambdacdm, self.lambdacdm):
            with self.subTest(a=type(a).__name__, b=type(b).__name__):
                check_cosmology(a, b)

    def test_one_store_id_and_two_types_are_refused(self):
        for a, b in self._pairs(self.lambdacdm, self.consistent):
            with self.subTest(a=type(a).__name__, b=type(b).__name__):
                with self.assertRaisesRegex(RuntimeError, "types are different"):
                    check_cosmology(a, b)

    def test_one_type_and_two_store_ids_are_refused(self):
        for a, b in self._pairs(self.lambdacdm, self.other_serial):
            with self.subTest(a=type(a).__name__, b=type(b).__name__):
                with self.assertRaisesRegex(RuntimeError, "store_ids are different"):
                    check_cosmology(a, b)


if __name__ == "__main__":
    unittest.main()
