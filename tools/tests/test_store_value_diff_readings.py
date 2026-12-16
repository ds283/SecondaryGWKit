"""
Tests for ``tools/store_value_diff.py``'s readings (handover prompt 24 §1.4): ``--read STORE --out
READING`` writes one store's reading at the tree that can read it, and ``--compare READING_A
READING_B [--pair SPEC ...]`` compares two, across a schema change, by an exact substitution
declared on the command line.

Every store is a ``StoreFixtures.real_store_fixtures.build_full_store`` store, in a temporary
directory. No Ray; nothing under ``var/``.

The "before" store stands in for the tree before prompt 22, and is read with the factories that
tree's schema needs:
- the WKB rows are keyed on ``rho_gauss_order`` = 4 in place of the six ``ep_*`` columns (built by
  dropping those columns from the full store's shards and adding it);
- their solver is a row of its own, ``wkb-primitive``/4, where the "after" store's is
  ``exact-phase``/0;
- there are no piece tables.

Nothing else differs, so every row but those pairs under the three specs prompt 24 §P2 uses.

- **(r1)** ``--read`` then ``--compare`` gives the two-store mode's exit code, text and ``--json``
  report, on two identical stores and on two one ulp apart; a reading is the same bytes each time;
- **(r2)** the before and after stores pair completely under the right ``--pair`` specs: the only
  unpaired rows are the two solver rows and the after store's pieces. Without the specs, every WKB
  row and every descendant is in one reading only;
- **(r3)** a wrong ``--pair`` is refused (it pairs nothing, or its row is not one row), and one
  that makes two identities collide leaves those rows unmatchable, named, and the result not
  value-identical;
- **(r4)** a changed value in a descendant (a ``QuadSourceIntegral`` total, one ulp; a
  ``GkSourceValue`` phase) is found through the substitution, under the after store's identity.
"""

import contextlib
import gzip
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from StoreFixtures.real_store_fixtures import (
    build_full_store,
    find_row,
    full_rows,
)
from config.datastore import factories as _factories
from ObjectFactories.GkWKBIntegration import sqla_GkWKBIntegration_factory
from ObjectFactories.TkWKBIntegration import sqla_TkWKBIntegration_factory
from ObjectFactories.exact_phase_key import (
    exact_phase_key_columns,
    exact_phase_key_row,
)
from tools.store_value_diff import compare_readings, compare_stores, main

import sqlalchemy as sqla

QSI_SERIAL = 1
GK_SOURCE_VALUE_SERIAL = 402
# the solver row each store's WKB rows name; serials 1 and 2 are the full store's own
WKB_SOLVER_SERIAL = 3
BEFORE_SOLVER = {"serial": WKB_SOLVER_SERIAL, "label": "wkb-primitive", "stepping": 4}
AFTER_SOLVER = {"serial": WKB_SOLVER_SERIAL, "label": "exact-phase", "stepping": 0}
WKB_TABLES = ("TkWKBIntegration", "GkWKBIntegration")
PIECE_TABLES = ("TkWKBPiece", "GkWKBPiece")

EP = exact_phase_key_row()
EP_TEXT = ",".join(f"{c}={EP[c]!r}" for c in exact_phase_key_columns())
PAIRS = [
    f"key:TkWKBIntegration:rho_gauss_order=4->{EP_TEXT}",
    f"key:GkWKBIntegration:rho_gauss_order=4->{EP_TEXT}",
    "row:IntegrationSolver:label=wkb-primitive,stepping=4->label=exact-phase,stepping=0",
]


def _before_register(base):
    def register():
        spec = base.register()
        columns = [
            c for c in spec["columns"] if c.name not in set(exact_phase_key_columns())
        ]
        columns.append(
            sqla.Column("rho_gauss_order", sqla.Integer, index=True, nullable=False)
        )
        return dict(spec, columns=columns)

    return register


def _before_inventory_spec(base):
    def inventory_spec():
        spec = base.inventory_spec()
        return type(spec)(
            leaves=("rho_gauss_order",),
            parents=spec.parents,
            tags=spec.tags,
            values=spec.values,
            validated=spec.validated,
            parent_sets=spec.parent_sets,
        )

    return inventory_spec


class _BeforeTk(sqla_TkWKBIntegration_factory):
    register = staticmethod(_before_register(sqla_TkWKBIntegration_factory))
    inventory_spec = staticmethod(_before_inventory_spec(sqla_TkWKBIntegration_factory))


class _BeforeGk(sqla_GkWKBIntegration_factory):
    register = staticmethod(_before_register(sqla_GkWKBIntegration_factory))
    inventory_spec = staticmethod(_before_inventory_spec(sqla_GkWKBIntegration_factory))


# the factories of a tree whose WKB rows are keyed on rho_gauss_order and that has no pieces
BEFORE_FACTORIES = {
    name: (
        _BeforeTk
        if name == "TkWKBIntegration"
        else _BeforeGk if name == "GkWKBIntegration" else factory
    )
    for name, factory in _factories.items()
    if name not in PIECE_TABLES
}


def _point_wkb_rows_at_solver(replicated, sharded, solver):
    """Add ``solver`` to the replicated rows and make every WKB row name it."""
    replicated["IntegrationSolver"].append(dict(solver))
    for rows in sharded.values():
        for row in rows.get("TkWKBIntegration", []):
            row["phase_solver_serial"] = solver["serial"]
            row["friction_solver_serial"] = solver["serial"]
        for row in rows.get("GkWKBIntegration", []):
            row["solver_serial"] = solver["serial"]


def _before_sql(rho_of=None):
    """The SQL that turns a full store's shard into a before shard: the ep_* columns' indexes and
    the columns dropped, and rho_gauss_order added, 4 on every row but those ``rho_of`` names
    (table -> serial -> value)."""
    statements = []
    for table in WKB_TABLES:
        for column in exact_phase_key_columns():
            statements.append(f'DROP INDEX "ix_{table}_{column}"')
            statements.append(f'ALTER TABLE "{table}" DROP COLUMN "{column}"')
        statements.append(
            f'ALTER TABLE "{table}" ADD COLUMN "rho_gauss_order" INTEGER NOT NULL DEFAULT 4'
        )
        statements.append(
            f'CREATE INDEX "ix_{table}_rho_gauss_order" ON "{table}" ("rho_gauss_order")'
        )
        for serial, value in (rho_of or {}).get(table, {}).items():
            statements.append(
                f'UPDATE "{table}" SET "rho_gauss_order" = {int(value)} WHERE serial = {int(serial)}'
            )
    return statements


def _count(table):
    """The full store's number of rows of ``table``."""
    replicated, sharded, _keys = full_rows()
    return sum(
        len(rows.get(table, [])) for rows in [replicated] + list(sharded.values())
    )


def _run(argv, factories=_factories):
    """``main(argv)``'s exit code, what it printed and what it wrote to stderr."""
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv], factories=factories)
    return code, out.getvalue(), err.getvalue()


class _ReadingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._n = 0

    def tearDown(self):
        self._tmp.cleanup()

    def directory(self):
        self._n += 1
        d = self.root / f"store{self._n}"
        d.mkdir()
        return d

    def after_store(self, edit=None):
        replicated, sharded, keys = full_rows()
        _point_wkb_rows_at_solver(replicated, sharded, AFTER_SOLVER)
        if edit is not None:
            edit(replicated, sharded)
        return build_full_store(
            self.directory(), replicated=replicated, sharded=sharded, shard_keys=keys
        )

    def before_store(self, edit=None, rho_of=None):
        replicated, sharded, keys = full_rows()
        _point_wkb_rows_at_solver(replicated, sharded, BEFORE_SOLVER)
        if edit is not None:
            edit(replicated, sharded)
        return build_full_store(
            self.directory(),
            replicated=replicated,
            sharded=sharded,
            shard_keys=keys,
            missing_tables={n: PIECE_TABLES for n in sharded},
            extra_sql={n: _before_sql(rho_of) for n in sharded},
        )

    def read(self, store, factories=_factories, name=None):
        self._n += 1
        out = self.root / (name or f"reading{self._n}.jsonl.gz")
        code, text, err = _run(["--read", store.primary, "--out", out], factories)
        self.assertEqual(code, 0, text + err)
        return out

    def assert_paired_but(self, report, solver=True):
        """Every class identical but IntegrationSolver (one row in each reading only) and the WKB
        classes, whose rows all pair and whose pieces are in reading B only."""
        for name, c in report["classes"].items():
            if name in ("IntegrationSolver",) + WKB_TABLES:
                continue
            self.assertTrue(c["identical"], (name, c))
        solvers = report["classes"]["IntegrationSolver"]["rows"]
        if solver:
            self.assertEqual(len(solvers["only_in_a"]), 1, solvers)
            self.assertEqual(len(solvers["only_in_b"]), 1, solvers)
            self.assertEqual(solvers["only_in_a"][0]["key"]["label"], "wkb-primitive")
            self.assertEqual(solvers["only_in_b"][0]["key"]["label"], "exact-phase")
        for name, pieces, rows in (
            ("TkWKBIntegration", "TkWKBPiece", 3),
            ("GkWKBIntegration", "GkWKBPiece", 2),
        ):
            c = report["classes"][name]
            self.assertEqual(c["rows"]["identical"], rows, (name, c["rows"]))
            self.assertEqual(c["rows"]["only_in_a"], [], name)
            self.assertEqual(c["rows"]["only_in_b"], [], name)
            self.assertEqual(c["rows"]["unmatched"], [], name)
            # the replaced key columns are compared through the identity, not as columns
            self.assertEqual(c["rows"]["columns_only_in_a"], [], name)
            self.assertEqual(c["rows"]["columns_only_in_b"], [], name)
            for vt, table in c["values"].items():
                if vt == pieces:
                    self.assertEqual(table["table_only_in"], "b")
                    self.assertEqual(table["only_in_a"], [])
                    self.assertGreater(len(table["only_in_b"]), 0)
                else:
                    self.assertEqual(table["only_in_a"], [], (name, vt))
                    self.assertEqual(table["only_in_b"], [], (name, vt))
                    self.assertEqual(table["differ"], 0, (name, vt))
                    self.assertGreater(table["identical"], 0, (name, vt))


class TestReadThenCompare(_ReadingTest):
    def test_r1_read_then_compare_is_the_two_store_mode(self):
        a = self.after_store()
        b = self.after_store()

        def ulp(replicated, sharded):
            row = find_row(replicated, sharded, "QuadSourceIntegral", QSI_SERIAL)
            row["total"] = math.nextafter(row["total"], math.inf)

        c = self.after_store(ulp)
        ra, rb, rc = self.read(a), self.read(b, name="b.jsonl"), self.read(c)

        for (sa, sb), (pa, pb), expected in (
            ((a, b), (ra, rb), 0),
            ((a, c), (ra, rc), 1),
        ):
            for flags in ([], ["--json"], ["--max-rows", "1"]):
                stores = _run([sa.primary, sb.primary] + flags)
                readings = _run(["--compare", pa, pb] + flags)
                self.assertEqual(stores[0], expected, stores)
                self.assertEqual(readings, stores)
            self.assertEqual(
                compare_readings(pa, pb),
                compare_stores(sa.primary, sb.primary, _factories),
            )
        report = compare_readings(ra, rc)
        self.assertEqual(
            report["classes"]["QuadSourceIntegral"]["rows"]["columns"]["total"][
                "count"
            ],
            1,
        )

        # a reading is canonical: the same store read again is the same bytes, gzip header
        # included, and two stores with the same rows differ only in the header naming them
        again = self.read(a)
        self.assertEqual(again.read_bytes(), ra.read_bytes())
        lines_a = gzip.decompress(ra.read_bytes()).decode().splitlines()
        lines_b = rb.read_text().splitlines()
        self.assertEqual(lines_a[1:], lines_b[1:])
        self.assertNotEqual(lines_a[0], lines_b[0])

        # a reading is never overwritten
        code, _text, err = _run(["--read", a.primary, "--out", ra])
        self.assertEqual(code, 2)
        self.assertIn("never overwritten", err)


class TestPairing(_ReadingTest):
    def setUp(self):
        super().setUp()
        self.before = self.before_store()
        self.after = self.after_store()
        self.ra = self.read(self.before, BEFORE_FACTORIES)
        self.rb = self.read(self.after)

    def test_r2_before_and_after_pair_under_the_specs(self):
        argv = ["--compare", self.ra, self.rb, "--json"]
        for spec in PAIRS:
            argv += ["--pair", spec]
        code, text, err = _run(argv)
        # not value-identical only because of the two solver rows and the pieces
        self.assertEqual(code, 1, err)
        report = json.loads(text)
        self.assertFalse(report["identical"])
        self.assert_paired_but(report)

        pairings = report["pairings"]
        self.assertEqual([p["spec"] for p in pairings], PAIRS)
        tk, gk, solver = pairings
        self.assertEqual(tk["records_substituted"], 3)
        self.assertEqual(gk["records_substituted"], 2)
        self.assertEqual(
            tk["columns_compared_through_identity"]["a"], ["rho_gauss_order"]
        )
        # each spec reports the classes it touched and the rows it paired: the T spec reaches
        # QuadSourceIntegral through Tq_WKB/Tr_WKB, the G spec through GkSource's parent set
        self.assertEqual(tk["classes"]["TkWKBIntegration"]["rows_paired"], 3)
        self.assertEqual(
            tk["classes"]["QuadSourceIntegral"]["rows_paired"],
            _count("QuadSourceIntegral"),
        )
        self.assertNotIn("GkSource", tk["classes"])
        for name in ("GkSource", "GkSourcePolicyData", "QuadSourceIntegral"):
            e = gk["classes"][name]
            self.assertGreater(e["rows_paired"], 0, name)
            self.assertEqual(e["rows_paired"], e["rows"], name)
        self.assertEqual(gk["classes"]["GkSource"]["value_rows"], 6)
        self.assertEqual(gk["classes"]["GkSource"]["value_rows_paired"], 6)
        # the solver spec pairs the WKB rows' solver references, not the two solver rows
        self.assertEqual(solver["classes"]["TkWKBIntegration"]["rows_paired"], 3)
        self.assertEqual(solver["classes"]["GkWKBIntegration"]["rows_paired"], 2)
        self.assertNotIn("IntegrationSolver", solver["classes"])

        # the text report says the same
        code, text, err = _run([a for a in argv if a != "--json"])
        self.assertEqual(code, 1, err)
        self.assertIn("pairings (--pair)", text)
        self.assertIn("value table TkWKBPiece: present in reading B only", text)

    def test_r2_without_the_specs_the_wkb_rows_and_descendants_are_unpaired(self):
        report = compare_readings(self.ra, self.rb)
        self.assertFalse(report["identical"])
        expected = {
            name: _count(name)
            for name in (
                "TkWKBIntegration",
                "GkWKBIntegration",
                "GkSource",
                "GkSourcePolicyData",
                "QuadSourceIntegral",
            )
        }
        for name, c in report["classes"].items():
            if name in expected:
                n = expected[name]
                self.assertEqual(len(c["rows"]["only_in_a"]), n, name)
                self.assertEqual(len(c["rows"]["only_in_b"]), n, name)
                self.assertEqual(c["rows"]["identical"] + c["rows"]["differ"], 0, name)
                for vt, table in c["values"].items():
                    self.assertEqual(
                        table["identical"] + table["differ"], 0, (name, vt)
                    )
            elif name == "IntegrationSolver":
                self.assertEqual(len(c["rows"]["only_in_a"]), 1)
            else:
                self.assertTrue(c["identical"], name)

    def test_r2_the_key_specs_alone_leave_the_solver_references(self):
        report = compare_readings(self.ra, self.rb, PAIRS[:2])
        for name, n in (("TkWKBIntegration", 3), ("GkWKBIntegration", 2)):
            rows = report["classes"][name]["rows"]
            self.assertEqual(rows["differ"], n, name)
            changed = set(rows["columns"])
            self.assertTrue(
                changed
                <= {"phase_solver_serial", "friction_solver_serial", "solver_serial"},
                changed,
            )


class TestWrongPairs(_ReadingTest):
    def test_r3_a_spec_that_pairs_nothing_is_an_error(self):
        ra = self.read(self.before_store(), BEFORE_FACTORIES)
        rb = self.read(self.after_store())
        for bad, message in (
            (f"key:TkWKBIntegration:rho_gauss_order=5->{EP_TEXT}", "pairs no row"),
            (
                "row:IntegrationSolver:label=no-such-solver->label=exact-phase",
                "0 records",
            ),
            (f"key:TkWKBIntegration:ep_kc_degree=24->{EP_TEXT}", "not a leaf"),
            ("key:TkWKBIntegration:rho_gauss_order=four->", "not a value"),
            ("key:NoSuchClass:x=1->y=2", "not a class"),
            ("TkWKBIntegration:rho_gauss_order=4", "is not key:CLASS"),
        ):
            code, text, err = _run(
                [
                    "--compare",
                    ra,
                    rb,
                    "--pair",
                    PAIRS[1],
                    "--pair",
                    PAIRS[2],
                    "--pair",
                    bad,
                ]
            )
            self.assertEqual(code, 2, (bad, text, err))
            self.assertIn(message, err, bad)
            self.assertEqual(text, "", bad)

    def test_r3_a_collision_is_unmatchable_and_named(self):
        # TkWKB rows 1 and 2 hold the same parents; with the same tags their identities differ
        # only by rho_gauss_order (4 and 5), and two specs map both to the same ep_* values
        def same_tags(replicated, sharded):
            sharded[0]["TkWKB_tags"].append({"wkb_serial": 2, "tag_serial": 2})

        ra = self.read(
            self.before_store(same_tags, rho_of={"TkWKBIntegration": {2: 5}}),
            BEFORE_FACTORIES,
        )
        rb = self.read(self.after_store(same_tags))
        pairs = PAIRS + [f"key:TkWKBIntegration:rho_gauss_order=5->{EP_TEXT}"]
        code, text, err = _run(
            ["--compare", ra, rb, "--json"] + sum((["--pair", p] for p in pairs), [])
        )
        self.assertEqual(code, 1, err)
        report = json.loads(text)
        self.assertFalse(report["identical"])
        collisions = [
            c for p in report["pairings"] if "collisions" in p for c in p["collisions"]
        ]
        self.assertEqual([c["class"] for c in collisions], ["TkWKBIntegration"])
        self.assertEqual(len(collisions[0]["records_of_a"]), 2)
        rows = report["classes"]["TkWKBIntegration"]["rows"]
        self.assertTrue(
            any("share identity" in m for m in rows["unmatched"]), rows["unmatched"]
        )
        self.assertTrue(
            any("share one identity" in m for m in rows["unmatched"]), rows["unmatched"]
        )
        code, text, err = _run(
            ["--compare", ra, rb] + sum((["--pair", p] for p in pairs), [])
        )
        self.assertIn("COLLISION in TkWKBIntegration", text)
        self.assertIn("NOT value-identical", text)


class TestDescendants(_ReadingTest):
    def test_r4_a_changed_descendant_is_found_through_the_substitution(self):
        def change(replicated, sharded):
            row = find_row(replicated, sharded, "QuadSourceIntegral", QSI_SERIAL)
            row["total"] = math.nextafter(row["total"], math.inf)
            find_row(replicated, sharded, "GkSourceValue", GK_SOURCE_VALUE_SERIAL)[
                "theta_div_2pi"
            ] = 0.75

        ra = self.read(self.before_store(), BEFORE_FACTORIES)
        rb = self.read(self.after_store(change))
        report = compare_readings(ra, rb, PAIRS)

        qsi = report["classes"]["QuadSourceIntegral"]
        self.assertFalse(qsi["identical"])
        self.assertEqual(qsi["rows"]["differ"], 1)
        self.assertEqual(qsi["rows"]["only_in_a"] + qsi["rows"]["only_in_b"], [])
        self.assertEqual(list(qsi["rows"]["columns"]), ["total"])
        self.assertEqual(qsi["rows"]["columns"]["total"]["count"], 1)
        self.assertGreater(qsi["rows"]["columns"]["total"]["max_abs_delta"], 0.0)
        # the row is named by the after store's identity: its Tq_WKB is keyed on the ep_* values
        identity = qsi["rows"]["rows"][0]["key"]
        self.assertEqual(identity["Tq_WKB"]["ep_kc_degree"], EP["ep_kc_degree"])
        self.assertNotIn("rho_gauss_order", identity["Tq_WKB"])

        gs = report["classes"]["GkSource"]
        values = gs["values"]["GkSourceValue"]
        self.assertEqual(values["differ"], 1)
        self.assertEqual(values["only_in_a"] + values["only_in_b"], [])
        self.assertEqual(list(values["columns"]), ["theta_div_2pi"])
        self.assertEqual(gs["rows"]["differ"], 0)


if __name__ == "__main__":
    unittest.main()
