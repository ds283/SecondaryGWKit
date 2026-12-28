"""
``QCD_Consistent_Cosmology`` in the datastore (``prompts/qcd-consistent-eos`` prompt 02, §1.4).

* ``TestTheLookupKey``: a cosmology built under another ``CONSTRUCTION_VERSION``, or another
  ``T_Z_REPRESENTATION_VERSION``, is another row. If the lookup served the old row, every background
  computed with the old equation of state would be served with it, and no column would differ.
* ``TestTheLookupIsExact``: a duplicate raises, and a database error reaches the caller as itself.
* ``TestTheTypeNumber``: a reference of type 2 is to this cosmology's table. All three cosmology tables
  hold a serial 1, so a wrong table is found without an error.
* ``TestTheJunctionDepthIsInTheWKBKey``: a ``T`` or ``G`` row solved at another junction depth is
  not served to a cosmology that declares its own.
* ``TestTheModelList``: ``main.py`` is given all three cosmologies.

No Ray, and nothing under ``var/``. The schema is ``build_schema``'s, from
``config.datastore.factories``, and every call is to the real factory code.
"""

import contextlib
import io
import tempfile
import unittest
from math import log10
from pathlib import Path
from unittest import mock

import sqlalchemy as sqla
from sqlalchemy.exc import MultipleResultsFound

from config import model_list
from config.datastore import factories as _factories
from CosmologyConcepts import wavenumber
from CosmologyConcepts.wavenumber import (
    WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS,
    WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS,
)
from CosmologyModels.GenericEOS import QCD_Consistent_EOS as consistent_eos
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from CosmologyModels.model_ids import (
    LAMBDACDM_IDENTIFIER,
    QCD_CONSISTENT_EOS_IDENTIFIER,
    QCD_EOS_IDENTIFIER,
)
from ObjectFactories.QCD_Consistent_Cosmology import (
    sqla_QCDConsistentCosmology_factory,
)
from ObjectFactories.tests import test_wkb_numeric_parent_key as wkb_keys
from ObjectFactories.tests.test_database_errors_reach_the_caller import (
    _PassThroughCase,
    _StatementRaisingConnection,
)
from ObjectFactories.tests.test_exact_identity_lookups import Store
from ObjectFactories.wavenumber import sqla_wavenumber_exit_time_factory
from StoreFixtures.real_store_fixtures import build_full_store
from Units import Mpc_units
from datastorekit.store_inventory import read_inventory
from MetadataConcepts import tolerance

NAME = "QCD_Consistent_Cosmology"
UNITS = Mpc_units()
MAX_Z = 1.0e6


def _build(conn, table, inserter):
    with contextlib.redirect_stdout(io.StringIO()):
        return sqla_QCDConsistentCosmology_factory.build(
            {"params": Planck2018(), "units": UNITS, "max_z": MAX_Z},
            conn,
            table,
            inserter,
            None,
            None,
        )


class _StoreCase(unittest.TestCase):
    def setUp(self):
        self.s = Store()
        self.addCleanup(self.s.close)

    def build(self):
        return _build(self.s.conn, self.s.tables[NAME], self.s.inserter(NAME))


class TestTheLookupKey(_StoreCase):
    def _check(self, column, change):
        first, again = self.build(), self.build()
        self.assertEqual(first.store_id, again.store_id)
        self.assertTrue(getattr(first, "_new_insert", False))
        self.assertTrue(getattr(again, "_deserialized", False))

        with change:
            other = self.build()
            self.assertEqual(self.build().store_id, other.store_id)
        self.assertNotEqual(other.store_id, first.store_id)
        self.assertTrue(getattr(other, "_new_insert", False))

        # and the first is still found once the change is undone
        self.assertEqual(self.build().store_id, first.store_id)

        table = self.s.tables[NAME]
        rows = dict(
            self.s.conn.execute(sqla.select(table.c.serial, table.c[column])).all()
        )
        self.assertEqual(set(rows), {first.store_id, other.store_id})
        self.assertEqual(rows[other.store_id], rows[first.store_id] + 1)

    def test_another_construction_of_the_equation_of_state_is_another_row(self):
        # the committed file is read before the version changes, because load_table refuses it after
        consistent_eos.load_table(consistent_eos.DATA_FILE)
        self._check(
            "eos_construction",
            mock.patch.object(
                consistent_eos,
                "CONSTRUCTION_VERSION",
                consistent_eos.CONSTRUCTION_VERSION + 1,
            ),
        )

    def test_another_representation_of_temperature_is_another_row(self):
        self._check(
            "T_z_representation",
            mock.patch.object(
                LambdaCDM_GenericEOS,
                "T_Z_REPRESENTATION_VERSION",
                LambdaCDM_GenericEOS.T_Z_REPRESENTATION_VERSION + 1,
            ),
        )


class TestTheLookupIsExact(_StoreCase):
    def test_two_rows_with_one_key_raise(self):
        p = Planck2018()
        row = dict(
            name=p.name,
            omega_m=p.omega_m,
            omega_cc=p.omega_cc,
            h=p.h,
            f_baryon=p.f_baryon,
            T_CMB_Kelvin=p.T_CMB_Kelvin,
            Neff=p.Neff,
            log10_max_z=log10(1.0 + MAX_Z),
            T_z_representation=QCD_Consistent_Cosmology.T_Z_REPRESENTATION_VERSION,
            eos_construction=consistent_eos.CONSTRUCTION_VERSION,
        )
        self.s.insert(NAME, serial=1, **row)
        self.assertEqual(self.build().store_id, 1)
        self.s.insert(NAME, serial=2, **row)
        with self.assertRaises(MultipleResultsFound):
            self.build()


class TestDatabaseErrors(_PassThroughCase):
    def test_a_database_error_reaches_the_caller(self):
        s = Store()
        self.addCleanup(s.close)
        conn = _StatementRaisingConnection()
        self.assert_passes_through(
            lambda: _build(conn, s.tables[NAME], None),
            conn,
            ("T_z_representation", "eos_construction"),
        )
        self.assertEqual(1, conn.executed)


class _Cosmology:
    """What the exit-time factory reads of a cosmology."""

    store_id = 1
    units = UNITS

    def __init__(self, type_id):
        self.type_id = type_id


class TestTheTypeNumber(_StoreCase):
    def test_the_inventory_reads_a_type_2_exit_time_with_this_table(self):
        with tempfile.TemporaryDirectory() as scratch:
            inventory = read_inventory(build_full_store(Path(scratch)).primary, _factories)  # fmt: skip
        exit_times = inventory["wavenumber_exit_time"]
        found = {}
        for record in exit_times.records:
            kind = record.key["cosmology_type"]
            found.setdefault(kind, set()).add(
                exit_times.parent_class("cosmology", record.key)
            )
            if kind == QCD_CONSISTENT_EOS_IDENTIFIER:
                resolved = inventory.resolve("wavenumber_exit_time", record)
                self.assertIn("eos_construction", str(resolved["cosmology"]))
        self.assertEqual(
            found,
            {
                LAMBDACDM_IDENTIFIER: {"LambdaCDM"},
                QCD_EOS_IDENTIFIER: {"QCD_Cosmology"},
                QCD_CONSISTENT_EOS_IDENTIFIER: {NAME},
            },
        )

    def test_an_exit_time_is_served_only_to_the_cosmology_of_its_type(self):
        columns = {f"z_exit_suph_e{n}": 2.0e4 for n in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS}  # fmt: skip
        columns |= {f"z_exit_subh_e{n}": 5.0e3 for n in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS}  # fmt: skip
        kinds = (LAMBDACDM_IDENTIFIER, QCD_EOS_IDENTIFIER, QCD_CONSISTENT_EOS_IDENTIFIER)  # fmt: skip
        self.s.insert("tolerance", serial=1, log10_tol=-10.0)
        self.s.insert("tolerance", serial=2, log10_tol=-9.0)
        for serial, kind in enumerate(kinds, start=1):
            self.s.insert(
                "wavenumber_exit_time",
                serial=serial,
                stepping=0,
                wavenumber_serial=1,
                cosmology_type=kind,
                cosmology_serial=1,
                atol_serial=1,
                rtol_serial=2,
                z_exit=1.0e4 * serial,
                **columns,
            )
        for serial, kind in enumerate(kinds, start=1):
            with self.subTest(cosmology_type=kind):
                obj = sqla_wavenumber_exit_time_factory.build(
                    {
                        "k": wavenumber(store_id=1, k_inv_Mpc=1.0e5, units=UNITS),
                        "cosmology": _Cosmology(kind),
                        "atol": tolerance(store_id=1, log10_tol=-10.0),
                        "rtol": tolerance(store_id=2, log10_tol=-9.0),
                    },
                    self.s.conn,
                    self.s.tables["wavenumber_exit_time"],
                    None,
                    self.s.tables,
                    None,
                )
                self.assertEqual(obj.store_id, serial)
                self.assertEqual(obj.z_exit, 1.0e4 * serial)


class TestTheJunctionDepthIsInTheWKBKey(unittest.TestCase):
    def setUp(self):
        self.s = wkb_keys._base_store()
        self.addCleanup(self.s.close)

    def test_a_row_solved_at_another_depth_is_not_served(self):
        # rows solved at the default depth, on a cosmology that declares none
        wkb_keys.store_tk(self.s, numeric_serial=1)
        wkb_keys.store_gk(self.s, numeric_serial=1)

        for lookup in (wkb_keys.tk_lookup, wkb_keys.gk_lookup):
            with self.subTest(lookup=lookup.__name__):
                self.assertTrue(lookup(self.s, numeric_serial=1).available)

                # the same exit time, now on a cosmology that declares 6. Everything else in the
                # key is unchanged
                declared = QCD_Consistent_Cosmology.exact_phase_junction_efolds
                with mock.patch.object(
                    wkb_keys.K_EXIT.cosmology,
                    "exact_phase_junction_efolds",
                    declared,
                    create=True,
                ):
                    self.assertFalse(lookup(self.s, numeric_serial=1).available)


class TestTheModelList(unittest.TestCase):
    def test_all_three_cosmologies_are_built_by_default(self):
        built = {
            "LambdaCDM": lambda max_z=None, **kw: LambdaCDM(store_id=1, **kw),
            "QCD_Cosmology": lambda **kw: QCD_Cosmology(store_id=1, **kw),
            NAME: lambda **kw: QCD_Consistent_Cosmology(store_id=1, **kw),
        }
        pool = mock.Mock()
        pool.object_get = lambda cls, **payload: built[cls](**payload)
        with mock.patch.object(model_list, "ray", mock.Mock(get=lambda ref: ref)):
            with contextlib.redirect_stdout(io.StringIO()):
                models = model_list.build_model_list(pool, UNITS)

        self.assertEqual(
            [(m["label"], m["cosmology"].type_id) for m in models],
            [
                ("LambdaCDM", LAMBDACDM_IDENTIFIER),
                ("QCD_Cosmology", QCD_EOS_IDENTIFIER),
                ("QCD_Consistent", QCD_CONSISTENT_EOS_IDENTIFIER),
            ],
        )
        self.assertEqual(len({m["cosmology"].type_id for m in models}), 3)


if __name__ == "__main__":
    unittest.main()
