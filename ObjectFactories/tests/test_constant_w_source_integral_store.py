"""
The ConstantWSourceIntegral factory on an in-memory store: prompts/constant-w-integral prompt 01,
T2 and T4.

  * ``TestRoundTrip`` (T2) -- every stored value returns bit for bit, by ``build()`` and by
    ``read_batch()``, with the wavenumbers and redshifts it belongs to.
  * ``TestTheKey`` (T4) -- each part of the key tells two rows apart, and a request repeated finds its
    own row.

No Ray, nothing on disk.
"""

import unittest
from math import e, pi

from sqlalchemy.exc import MultipleResultsFound

from ComputeTargets import ConstantWSourceIntegral
from CosmologyConcepts import redshift
from MetadataConcepts import tolerance
from ObjectFactories.ConstantWSourceIntegral import (
    sqla_ConstantWSourceIntegral_factory,
)
from ObjectFactories.tests.test_integral_read_batch import _Ref
from ObjectFactories.tests.test_quadsource_integral_parent_key import (
    ATOL,
    RTOL,
    TAGS,
    Z_RESPONSE,
    Z_SOURCE_MAX,
    _WithAStore,
)

CLASS = "ConstantWSourceIntegral"
OTHER_TOL = tolerance(store_id=3, log10_tol=-7.0)
OTHER_Z = redshift(store_id=3, z=3.0e5, is_source=True, is_response=False)

# no two alike, and none a short decimal, so that a column read from another's place is seen
VALUES = {
    "value": -pi * 1e-13,
    "abserr": e * 1e-25,
    "converged": False,
    "eta_source_max": pi / 7.0,
    "eta_response": 1.0e4 / 3.0,
    "compute_time": e / 11.0,
    "metadata": {"0pt5": {"value": pi, "converged": True}, "2pt5": {"value": -e}},
}


class _Rows(_WithAStore):
    def setUp(self):
        super().setUp()
        self.s.insert("tolerance", serial=3, log10_tol=-7.0)
        self.s.insert("redshift", serial=3, z=3.0e5, source=True, response=False)
        self.s.conn.commit()

    def table(self):
        return self.s.tables[CLASS]

    def key(self, **changes):
        key = dict(
            model=self.model,
            b=0.0,
            k=self.k.k,
            q=self.q.k,
            r=self.r.k,
            z_response=Z_RESPONSE,
            z_source_max=Z_SOURCE_MAX,
            atol=ATOL,
            rtol=RTOL,
            tags=[],
        )
        key.update(changes)
        return key

    def store_row(self, values=VALUES, label="a label", **changes):
        obj = ConstantWSourceIntegral(
            {"store_id": None, **values}, label=label, **self.key(**changes)
        )
        inserters = {
            name: (lambda conn, data, name=name: self.s.insert(name, **data))
            for name in (CLASS, f"{CLASS}_tags")
        }
        stored = sqla_ConstantWSourceIntegral_factory.store(
            obj,
            self.s.conn,
            self.table(),
            inserters[CLASS],
            self.s.tables,
            inserters,
        )
        self.s.conn.commit()
        return stored

    def build(self, **changes):
        return sqla_ConstantWSourceIntegral_factory.build(
            self.key(**changes), self.s.conn, self.table(), None, self.s.tables, None
        )

    def read_batch(self, **changes):
        payload = self.key()
        for name in ("q", "r", "z_response", "z_source_max"):
            del payload[name]
        payload.update(changes)
        return sqla_ConstantWSourceIntegral_factory.read_batch(
            payload, self.s.conn, self.table(), self.s.tables
        )


class TestRoundTrip(_Rows):
    """T2."""

    def check(self, obj, stored):
        self.assertTrue(obj.available)
        self.assertEqual(obj.store_id, stored.store_id)
        self.assertEqual(obj.label, "a label")
        for name, value in VALUES.items():
            with self.subTest(value=name):
                found = getattr(obj, name)
                self.assertIs(type(found), type(value))
                if isinstance(value, float):
                    self.assertEqual(found.hex(), value.hex())
                else:
                    self.assertEqual(found, value)
        self.assertEqual(obj.b, 0.2)
        for name in ("k", "q", "r"):
            with self.subTest(wavenumber=name):
                found, wanted = getattr(obj, name), self.key()[name]
                self.assertEqual(found.store_id, wanted.store_id)
                self.assertEqual(found.k_inv_Mpc, wanted.k_inv_Mpc)
        for name, wanted in (
            ("z_response", Z_RESPONSE),
            ("z_source_max", Z_SOURCE_MAX),
        ):
            with self.subTest(redshift=name):
                found = getattr(obj, name)
                self.assertEqual(
                    (found.store_id, found.z, found.is_source, found.is_response),
                    (wanted.store_id, wanted.z, wanted.is_source, wanted.is_response),
                )

    def test_by_build(self):
        stored = self.store_row(b=0.2)
        self.check(self.build(b=0.2), stored)

    def test_by_read_batch(self):
        stored = self.store_row(b=0.2)
        (found,) = self.read_batch(b=0.2)
        self.check(found, stored)

    def test_a_row_without_its_nullable_values(self):
        values = {name: None for name in VALUES}
        values["value"] = 1.0
        self.store_row(values=values)
        for obj in (self.build(), *self.read_batch()):
            self.assertEqual({n: getattr(obj, n) for n in VALUES}, values)

    def test_read_batch_returns_every_row_and_filters_on_what_it_is_given(self):
        rows = {
            "first": self.store_row(tags=[TAGS["A"]]).store_id,
            "z_response": self.store_row(z_response=OTHER_Z).store_id,
            "z_source_max": self.store_row(z_source_max=OTHER_Z).store_id,
            "q": self.store_row(q=self.r.k).store_id,
            "r": self.store_row(r=self.q.k).store_id,
        }

        def read(**changes):
            return {obj.store_id for obj in self.read_batch(**changes)}

        self.assertEqual(read(), set(rows.values()))
        self.assertEqual(read(z_response=OTHER_Z), {rows["z_response"]})
        self.assertEqual(read(z_source_max=OTHER_Z), {rows["z_source_max"]})
        self.assertEqual(read(q=self.r.k), {rows["q"]})
        self.assertEqual(read(r=self.q.k), {rows["r"]})
        self.assertEqual(read(tags=[TAGS["A"]]), {rows["first"]})


class TestTheKey(_Rows):
    """T4."""

    def test_each_part_tells_two_rows_apart(self):
        first = self.store_row()
        for name, other in (
            ("model", _Ref(2)),
            ("b", 0.2),
            # equality, not closeness
            ("b", 1.0e-15),
            ("k", self.q.k),
            ("q", self.r.k),
            ("r", self.q.k),
            ("z_response", OTHER_Z),
            ("z_source_max", OTHER_Z),
            ("atol", OTHER_TOL),
            ("rtol", OTHER_TOL),
        ):
            with self.subTest(part=name, other=other):
                change = {name: other}
                self.assertFalse(self.build(**change).available)
                second = self.store_row(**change)
                self.assertNotEqual(second.store_id, first.store_id)
                self.assertEqual(self.build(**change).store_id, second.store_id)
                self.assertEqual(self.build().store_id, first.store_id)

    def test_read_batch_reads_one_b_and_one_pair_of_tolerances(self):
        first = self.store_row()
        for change in ({"b": 0.2}, {"atol": OTHER_TOL}, {"rtol": OTHER_TOL}):
            with self.subTest(change=change):
                second = self.store_row(**change)
                (found,) = self.read_batch(**change)
                self.assertEqual(found.store_id, second.store_id)
                (found,) = self.read_batch()
                self.assertEqual(found.store_id, first.store_id)

    def test_the_tags_are_part_of_it(self):
        self.store_row(tags=[TAGS["A"]])
        self.assertTrue(self.build(tags=[TAGS["A"]]).available)
        self.assertFalse(self.build(tags=[TAGS["A"], TAGS["B"]]).available)

    def test_a_miss_keeps_the_key_it_was_asked_for(self):
        miss = self.build(b=0.2)
        self.assertFalse(miss.available)
        self.assertEqual((miss.b, miss.k, miss.q), (0.2, self.k.k, self.q.k))

    def test_a_duplicate_raises(self):
        self.store_row()
        self.store_row()
        with self.assertRaises(MultipleResultsFound):
            self.build()


if __name__ == "__main__":
    unittest.main()
