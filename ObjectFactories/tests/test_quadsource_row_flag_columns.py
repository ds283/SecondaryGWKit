"""
prompts/levin-phase-floor/09-row-bound-and-row-converged.md section 8.2 items 2 and 4: the factory writes and reads
the two columns a ``QuadSourceIntegral`` row carries beside ``total_converged`` since 09,
``numeric_quad_converged`` and ``total_within_request``. They are declared as ``total_converged`` is (``Boolean``,
nullable), written by ``store()``, and read back by ``build()`` and ``read_batch()`` onto the object's properties.

Two rows whose flags differ, column by column, so that a column read from the wrong place, or not read, fails;
and a row holding neither, which reads back None.

No Ray, nothing under ``var/``: the schema is built in memory with the real factories
(``test_quadsource_integral_parent_key``'s store).
"""

import unittest

import sqlalchemy as sqla

from ComputeTargets import QuadSourceIntegral
from ObjectFactories.QuadSourceIntegral import sqla_QuadSourceIntegral_factory
from ObjectFactories.tests.test_quadsource_integral_parent_key import (
    OTHER,
    PARENTS,
    _WithAStore,
)

COLUMNS = ("numeric_quad_converged", "total_within_request")

# (parents, numeric_quad_converged, total_within_request)
ROWS = (
    (PARENTS, False, True),
    (OTHER, True, False),
)


class TestTheTwoColumns(_WithAStore):

    def store_flags(self, parents, numeric_quad_converged, total_within_request):
        """Store a ``QuadSourceIntegral`` carrying the two flags through the factory's own ``store()``."""
        payload = {
            "store_id": None,
            "b": 0.0,
            "total": 1.0,
            "total_abserr": 1.0e-9,
            "total_converged": True,
            "numeric_quad_converged": numeric_quad_converged,
            "total_within_request": total_within_request,
            "total_phase_limited": False,
            "numeric_quad": 0.25,
            "WKB_Levin": 0.75,
            "analytic_rad": None,
            "eta_source_max": None,
            "eta_response": None,
            "numeric_quad_data": None,
            "WKB_Levin_data": None,
            "WKB_phase_spline_chunks": None,
            "compute_time": None,
            "analytic_compute_time": None,
            "metadata": {"A_row": 1.0e-26},
        }
        payload.update(parents)
        obj = QuadSourceIntegral(payload, **self.labels())
        inserters = {
            name: (lambda conn, data, name=name: self.s.insert(name, **data))
            for name in ("QuadSourceIntegral", "QuadSourceIntegral_tags")
        }
        stored = sqla_QuadSourceIntegral_factory.store(
            obj,
            self.s.conn,
            self.table(),
            inserters["QuadSourceIntegral"],
            self.s.tables,
            inserters,
        )
        self.s.conn.commit()
        return stored

    def test_the_declarations(self):
        table = self.table()
        for name in COLUMNS + ("total_converged",):
            with self.subTest(column=name):
                self.assertIsInstance(table.c[name].type, sqla.Boolean)
                self.assertTrue(table.c[name].nullable)

    def test_store_writes_them(self):
        table = self.table()
        for parents, nq, within in ROWS:
            with self.subTest(parents=parents["source_serial"]):
                stored = self.store_flags(parents, nq, within)
                row = self.s.conn.execute(
                    sqla.select(*(table.c[name] for name in COLUMNS)).where(
                        table.c.serial == stored.store_id
                    )
                ).one()
                self.assertEqual(tuple(row), (nq, within))

    def test_build_reads_them(self):
        for parents, nq, within in ROWS:
            self.store_flags(parents, nq, within)
        for parents, nq, within in ROWS:
            with self.subTest(parents=parents["source_serial"]):
                obj = self.build(parents=parents)
                self.assertTrue(obj.available)
                self.assertIs(obj.numeric_quad_converged, nq)
                self.assertIs(obj.total_within_request, within)
                self.assertIs(obj.total_converged, True)

    def test_read_batch_reads_them(self):
        for parents, nq, within in ROWS:
            self.store_flags(parents, nq, within)
        objs = {obj.parents["source_serial"]: obj for obj in self.read_batch()}
        self.assertEqual(len(objs), 2)
        for parents, nq, within in ROWS:
            with self.subTest(parents=parents["source_serial"]):
                obj = objs[parents["source_serial"]]
                self.assertIs(obj.numeric_quad_converged, nq)
                self.assertIs(obj.total_within_request, within)

    def test_a_row_without_them_reads_back_None(self):
        self.store_flags(PARENTS, None, None)
        obj = self.build()
        self.assertIsNone(obj.numeric_quad_converged)
        self.assertIsNone(obj.total_within_request)
        (read,) = self.read_batch()
        self.assertIsNone(read.numeric_quad_converged)
        self.assertIsNone(read.total_within_request)


if __name__ == "__main__":
    unittest.main()
