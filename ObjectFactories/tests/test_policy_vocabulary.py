"""
The numeric_policy vocabulary of ``GkSourcePolicy`` and ``QuadSourcePolicy`` (handover prompt 27,
Part B, C2; §8.2 item 8). It closes ``[03-gksource-policy-accepts-a-value-that-raises]`` and
``[03-quadsource-policy-vocabulary-differs]``.

- ``TestOneSpelling``: each class's vocabulary is exactly ``["maximize-WKB"]``, so no other
  spelling, including the ones prompt 27 removed, is accepted; and near misses of the legal value
  are refused through the constructor.
- ``TestTheWarningNamesTheRejectedValue``: a refused value is replaced by the default, and the
  warning names the value refused. Before prompt 27 it named the default twice.
- ``TestTheFactoryStoresWhatTheObjectHolds``: each factory's ``build`` stores, and matches on, the
  value the object it returns holds. Before prompt 27 it stored the raw request, so a refused value
  was written to the row while the object held the default (Part A's log observation 3).
- ``TestTheFixturePoliciesAreLegalAndDistinct``: ``StoreFixtures.real_store_fixtures``'s policy
  rows hold the legal value, and each class's two rows stay two identities, told apart by
  ``Levin_threshold``.

No Ray, nothing under ``var/``: the factories run against the in-memory schema of
``test_integral_read_batch.Store``.
"""

import contextlib
import importlib
import io
import unittest

import sqlalchemy as sqla

from MetadataConcepts import GkSourcePolicy, QuadSourcePolicy
from ObjectFactories.GkSourcePolicy import sqla_GkSourcePolicy_factory
from ObjectFactories.QuadSourcePolicy import sqla_QuadSourcePolicy_factory
from ObjectFactories.tests.test_integral_read_batch import Store
from StoreFixtures import real_store_fixtures as rsf

LEGAL = "maximize-WKB"

# near misses of the legal value. The values prompt 27 removed are not spelled here, so that a
# search of the tree for them finds none (§8.4 item 6); the exact-list check in TestOneSpelling
# refuses them, with every other value
REFUSED = [
    "maximize_WKB",
    "Maximize-WKB",
    "maximize-wkb",
    "maximize-WKB ",
    "",
]

CLASSES = {
    "GkSourcePolicy": (
        GkSourcePolicy,
        importlib.import_module("MetadataConcepts.GkSourcePolicy"),
        sqla_GkSourcePolicy_factory,
        "GkSource",
    ),
    "QuadSourcePolicy": (
        QuadSourcePolicy,
        importlib.import_module("MetadataConcepts.QuadSourcePolicy"),
        sqla_QuadSourcePolicy_factory,
        "Quadsource",
    ),
}


def _construct(cls, numeric_policy):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        obj = cls(store_id=1, Levin_threshold=1.5, numeric_policy=numeric_policy)
    return obj, out.getvalue()


class TestOneSpelling(unittest.TestCase):
    def test_the_legal_value_is_kept_without_a_warning(self):
        for name, (cls, _, _, _) in CLASSES.items():
            with self.subTest(name):
                obj, printed = _construct(cls, LEGAL)
                self.assertEqual(obj.numeric_policy, LEGAL)
                self.assertEqual(printed, "")

    def test_the_default_is_the_legal_value(self):
        for name, (cls, _, _, _) in CLASSES.items():
            with self.subTest(name):
                self.assertEqual(cls(store_id=1).numeric_policy, LEGAL)

    def test_no_other_spelling_is_accepted(self):
        for name, (cls, module, _, _) in CLASSES.items():
            with self.subTest(name):
                self.assertEqual(module._allowed_numeric_policies, [LEGAL])
            for value in REFUSED:
                with self.subTest(name, value=value):
                    obj, printed = _construct(cls, value)
                    self.assertEqual(obj.numeric_policy, LEGAL)
                    self.assertNotEqual(printed, "")


class TestTheWarningNamesTheRejectedValue(unittest.TestCase):
    def test_the_warning_names_the_value_and_the_default(self):
        for name, (cls, _, _, label) in CLASSES.items():
            for value in REFUSED:
                with self.subTest(name, value=value):
                    _, printed = _construct(cls, value)
                    self.assertEqual(
                        printed,
                        f'!! Unknown {label} numeric policy "{value}". '
                        f'Defaulting to policy "{LEGAL}"\n',
                    )


class TestTheFactoryStoresWhatTheObjectHolds(unittest.TestCase):
    def setUp(self):
        self.s = Store()
        self.addCleanup(self.s.close)

    def build(self, name, numeric_policy, Levin_threshold=1.5, label="a-policy"):
        _, _, factory, _ = CLASSES[name]
        table = self.s.tables[name]
        payload = {
            "Levin_threshold": Levin_threshold,
            "numeric_policy": numeric_policy,
            "label": label,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            obj = factory.build(
                payload,
                self.s.conn,
                table,
                lambda conn, data: self.s.insert(name, **data),
                self.s.tables,
                {},
            )
        return obj

    def rows(self, name):
        table = self.s.tables[name]
        return [
            dict(r._mapping)
            for r in self.s.conn.execute(
                sqla.select(
                    table.c.serial,
                    table.c.label,
                    table.c.Levin_threshold,
                    table.c.numeric_policy,
                ).order_by(table.c.serial)
            )
        ]

    def test_the_row_equals_the_object(self):
        for name in CLASSES:
            for value in [LEGAL] + REFUSED:
                with self.subTest(name, value=value):
                    self.setUp()
                    obj = self.build(name, value)
                    self.assertEqual(
                        self.rows(name),
                        [
                            {
                                "serial": obj.store_id,
                                "label": obj.label,
                                "Levin_threshold": obj.Levin_threshold,
                                "numeric_policy": obj.numeric_policy,
                            }
                        ],
                    )
                    self.assertEqual(obj.numeric_policy, LEGAL)
                    self.assertTrue(getattr(obj, "_new_insert", False))

    def test_a_refused_value_finds_the_legal_row_and_adds_none(self):
        """A second build under a refused value is the policy the first one stored: it matches
        on the value the object would hold, so it finds that row instead of inserting another.
        """
        for name in CLASSES:
            with self.subTest(name):
                self.setUp()
                first = self.build(name, LEGAL)
                second = self.build(name, "maximize_WKB")
                self.assertEqual(second.store_id, first.store_id)
                self.assertTrue(getattr(second, "_deserialized", False))
                self.assertEqual(len(self.rows(name)), 1)


class TestTheFixturePoliciesAreLegalAndDistinct(unittest.TestCase):
    def test_every_fixture_policy_row_is_legal_and_two_are_distinct(self):
        for name in CLASSES:
            with self.subTest(name):
                policies = rsf.FULL_REPLICATED_ROWS[name]
                self.assertGreaterEqual(len(policies), 2)
                self.assertEqual({row["numeric_policy"] for row in policies}, {LEGAL})
                keys = {
                    (row["Levin_threshold"], row["numeric_policy"]) for row in policies
                }
                self.assertEqual(len(keys), len(policies))


if __name__ == "__main__":
    unittest.main()
