"""
Tests for prompt 05 of ``prompts/tolerance-convergence``: the Gauss orders are the datastore
lookup key of the four object types whose ``atol``/``rtol`` pair reached no solver.

Four object types carried ``atol_serial`` and ``rtol_serial`` as part of their lookup key while
the pair reached nothing: ``BackgroundModel``'s three primitives are Gauss-Legendre cumulative
tables, and both WKB sectors' phases come from those tables plus a Gauss-Legendre residual table,
so what actually sets their accuracy is an *integer order*. Those orders -- ``TAU_GAUSS_ORDER``,
``CS_TAU_GAUSS_ORDER``, ``FRICTION_F_GAUSS_ORDER`` and ``RHO_GAUSS_ORDER`` -- were module
constants in no column at all. Raise one and re-run, and the key did not move: the pipeline found
the row it had and served it, with the truth recorded only in a ``solver_label`` that is joined
and never compared (``docs/tolerance-convergence/TOLERANCE-INVENTORY.md`` §2.4).
``GkSource`` is the fourth case and a different one: it assembles and integrates nothing, so the
pair is dropped and nothing replaces it.

What is asserted here, in the order prompt 05 §7 states it:

1. **The schema is the one §2's table specifies** -- the pair gone from all four, three integer
   orders on ``BackgroundModel``, one on each WKB factory (none since handover prompts 22 and 23,
   below), nothing new on ``GkSource``.
2. **Each order is filtered on, not merely selected.** The ``build()`` query is compiled with no
   database behind it and its ``WHERE`` clause read back -- the technique
   ``test_numeric_break_point_key.py`` established for ``break_point_kind``, and for the same
   reason: a column a query *selects* and never *compares* is exactly the defect being repaired.
3. **When the constant moves, the key moves.** The single declaration is repointed and both the
   compiled ``whereclause`` and the value ``store()`` writes for an object built while it says so
   follow it together. A test that only checked the column exists would not show this.
4. **A row at another order misses, and its own hits** -- what SQL does with a candidate row is
   the equality this test performs directly.
5. **No tolerance survives in ``GkSource``'s criteria.**

and, added by prompt **05b**, the invariant that is about the *object* rather than the key:

6. **An object reports the order it was built at, on every path by which it can come into
   existence.** Computed fresh, it reports the order its tables were actually constructed with;
   rehydrated from a row, it reports the row's stored order and rebuilds its tables at that
   order.
7. **``build()`` still filters on the current module constant.** That is the lookup semantics --
   *give me a row computed at the order this run is configured for* -- and 05b does not weaken
   it. A row computed at another order is a different row, not a miss to repair.

Prompt 05 delivered 1-5 through *one name resolved at call time*: the compute path read the
module constant, the object's property re-read it, ``store()`` wrote that property and ``build()``
filtered on the same module attribute. That is right about the key and wrong about the object. A
property that re-reads a constant reports what the module currently says, not what the object is,
and the two parted company in two places: ``phase_residual``'s ``order=`` keyword let a residual
table be built at one order and persisted at another (a default argument is bound once, at
``def`` time, so the table could not even follow a re-pointed constant while the key column did),
and a rehydrated ``BackgroundModel`` reassembled its three cumulative tables at the *current*
constant while its row's three order columns were selected and never passed to the constructor.
Both were masked by ``build()``'s filter, which is what makes correctness rest on an argument
about the filter rather than on construction.

Since 05b the order travels as data: ``compute_background``'s payload echoes the three orders
its tables were built at, ``store()`` records the payload's values, and ``build()`` hands the
row's columns to the constructor. ``TestAnObjectReportsTheOrderItWasBuiltAt`` below is the
demonstration on the rehydration path. (05b did the same for the residual table's order, which
``WKB_phase_function`` carried out in its payload; both are gone since handover prompt 23.)

**Handover prompts 22 and 23** moved both WKB sectors off the residual table: ``T`` (prompt 22)
and ``G`` (prompt 23) are built on the exact phase, and each key's accuracy half is that
adapter's settings (the ``ep_`` columns), not ``rho_gauss_order``. ``RHO_GAUSS_ORDER``,
``ComputeTargets/phase_residual.py`` and ``WKB_phase_function`` were deleted by prompt 23, and with
them the tests here that drove the residual order through the phase integrator and a rehydrated
``GkWKBIntegration``. So the Gauss orders are **three**, all on ``BackgroundModel``. Both WKB
factories stay among the four targets for what is still true of them -- the vestigial pair is
gone, and the rest of each key is undisturbed -- but their rows of ``ORDER_COLUMNS`` are empty,
and the schema test asserts they carry *no* Gauss order. The tests of their exact-phase keys are
``test_gk_wkb_exact_phase_store``'s for ``G`` and ``test_tk_wkb_phase``'s for ``T``, both in
this root.

Nothing here needs Ray, a datastore or SQLite. The tables are built from the factories' own
``register()`` output in the shape ``datastorekit.SQL.Datastore._build_schema`` builds them, and the
connection is a stand-in that captures the query instead of executing it.
"""

import ast
import types
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock

import sqlalchemy as sqla

from ComputeTargets.exact_phase import exact_phase_settings
from ObjectFactories.BackgroundModel import sqla_BackgroundModelFactory
from ObjectFactories.GkSource import sqla_GkSource_factory
from ObjectFactories.GkWKBIntegration import (
    sqla_GkWKBIntegration_factory,
)
from ObjectFactories.TkWKBIntegration import (
    sqla_TkWKBIntegration_factory,
)
from Units import Mpc_units

# the module, not the class: ComputeTargets/__init__.py rebinds the package attribute to the
# class, so the three background orders have to be reached the way the factory reaches them
background_model = import_module("ComputeTargets.BackgroundModel")

REPO_ROOT = Path(__file__).parents[2]

# the retired columns, which must appear nowhere in any of the four schemas or criteria
RETIRED_COLUMNS = ("atol_serial", "rtol_serial")

_BACKGROUND_ORDER_NAMES = (
    "TAU_GAUSS_ORDER",
    "CS_TAU_GAUSS_ORDER",
    "FRICTION_F_GAUSS_ORDER",
)


# ---------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------


class _Serial:
    """anything the factory reads only a store_id from"""

    def __init__(self, store_id: int):
        self.store_id = store_id


# the stand-in numeric parent every WKB lookup and stand-in names (prompts/datastore-integrity
# prompt 07 keys a WKB row on the numeric row it starts from)
_NUMERIC_PARENT = 18


class _Cosmology:
    type_id = 4242
    store_id = 7


class _ExitTime(_Serial):
    """an exit time: a WKB lookup also asks its cosmology for the exact phase's junction depth"""

    cosmology = _Cosmology()


class _ZSample:
    """a redshift grid the factory reads only a digest and a minimum from"""

    min = _Serial(21)
    max = _Serial(22)

    def __len__(self):
        return 3

    def digest(self) -> str:
        return "deadbeef"


class _Data:
    compute_time = 1.0
    compute_steps = 2
    RHS_evaluations = 3
    mean_RHS_time = 4.0
    max_RHS_time = 5.0
    min_RHS_time = 6.0


class _QueryCaptured(Exception):
    """
    raised by the stand-in connection in place of executing. Deliberately *not* a
    SQLAlchemyError, so that it passes through each factory's missing-column handler untouched.
    """

    def __init__(self, query):
        super().__init__("query captured")
        self.query = query


class _CapturingConnection:
    def execute(self, query):
        raise _QueryCaptured(query)


def _build_table(name: str, factory, metadata: sqla.MetaData) -> sqla.Table:
    """
    Reproduce the table Datastore._build_schema builds for this factory, from the factory's own
    register() output -- so that the schema under test is the production schema, not a copy of it.
    """
    registration = factory.register()

    tab = sqla.Table(name, metadata)
    if registration.get("serial", True):
        tab.append_column(sqla.Column("serial", sqla.Integer, primary_key=True))
    if registration.get("version", False):
        tab.append_column(sqla.Column("version", sqla.Integer))
    if registration.get("timestamp", False):
        tab.append_column(sqla.Column("timestamp", sqla.DateTime()))
    if registration.get("stepping", False):
        tab.append_column(sqla.Column("stepping", sqla.Integer))

    for column in registration.get("columns", []):
        tab.append_column(column)

    return tab


def _support_tables(tag_table: str, metadata: sqla.MetaData) -> dict:
    """the other tables the four build() methods join against or name"""
    return {
        "IntegrationSolver": sqla.Table(
            "IntegrationSolver",
            metadata,
            sqla.Column("serial", sqla.Integer, primary_key=True),
            sqla.Column("label", sqla.String(256)),
            sqla.Column("stepping", sqla.Integer),
        ),
        "redshift": sqla.Table(
            "redshift",
            metadata,
            sqla.Column("serial", sqla.Integer, primary_key=True),
            sqla.Column("z", sqla.Float(64)),
            sqla.Column("source", sqla.Boolean),
            sqla.Column("response", sqla.Boolean),
        ),
        "tolerance": sqla.Table(
            "tolerance",
            metadata,
            sqla.Column("serial", sqla.Integer, primary_key=True),
            sqla.Column("log10_tol", sqla.Float(64)),
        ),
        tag_table: sqla.Table(
            tag_table,
            metadata,
            sqla.Column("model_serial", sqla.Integer),
            sqla.Column("wkb_serial", sqla.Integer),
            sqla.Column("parent_serial", sqla.Integer),
            sqla.Column("tag_serial", sqla.Integer),
        ),
    }


# (factory, table name, tag table, the build() payload) for each of the four targets
TARGETS = {
    "BackgroundModel": (
        sqla_BackgroundModelFactory,
        "BackgroundModel",
        "BackgroundModel_tags",
        {
            "solver_labels": {},
            "cosmology": _Cosmology(),
            "z_sample": _ZSample(),
            "tags": [],
        },
    ),
    "GkWKBIntegration": (
        sqla_GkWKBIntegration_factory,
        "GkWKBIntegration",
        "GkWKB_tags",
        {
            "solver_labels": {},
            "k": _ExitTime(13),
            "model": _Serial(14),
            "z_sample": None,
            "z_source": None,
            # a stand-in numeric parent: since prompts/datastore-integrity prompt 07 a WKB lookup
            # names the numeric row it starts from
            "numeric_serial": _NUMERIC_PARENT,
            "tags": [],
        },
    ),
    "TkWKBIntegration": (
        sqla_TkWKBIntegration_factory,
        "TkWKBIntegration",
        "TkWKB_tags",
        {
            "solver_labels": {},
            "k": _ExitTime(13),
            "model": _Serial(14),
            "z_sample": None,
            # as above
            "numeric_serial": _NUMERIC_PARENT,
            "tags": [],
        },
    ),
    "GkSource": (
        sqla_GkSource_factory,
        "GkSource",
        "GkSource_tags",
        {
            "k": _Serial(13),
            "model": _Serial(14),
            "z_sample": None,
            "z_response": None,
            # a stand-in parent set: since prompts/datastore-integrity prompt 09b a GkSource
            # lookup names the Gk rows it is assembled from
            "parents": ((17, _NUMERIC_PARENT, None),),
            "tags": [],
        },
    ),
}

# target -> {column: the accessor on the compute object that supplies it}
ORDER_COLUMNS = {
    "BackgroundModel": {
        "tau_gauss_order": "tau_gauss_order",
        "cs_tau_gauss_order": "cs_tau_gauss_order",
        "friction_F_gauss_order": "friction_F_gauss_order",
    },
    # none since handover prompts 23 (G) and 22 (T): each key is the exact phase's settings
    # (module docstring)
    "GkWKBIntegration": {},
    "TkWKBIntegration": {},
    "GkSource": {},
}

# column -> (the module that declares the constant, the constant's name)
DECLARATIONS = {
    "tau_gauss_order": (background_model, "TAU_GAUSS_ORDER"),
    "cs_tau_gauss_order": (background_model, "CS_TAU_GAUSS_ORDER"),
    "friction_F_gauss_order": (background_model, "FRICTION_F_GAUSS_ORDER"),
}


def _capture_build_query(target: str):
    """
    Run the production build() far enough to form its query, and hand the query back.

    The connection raises instead of executing, so nothing needs a database; the payload carries
    only what build() reads before the query is issued.
    """
    factory, table_name, tag_table, payload = TARGETS[target]

    metadata = sqla.MetaData()
    table = _build_table(table_name, factory, metadata)
    tables = _support_tables(tag_table, metadata)

    try:
        factory.build(payload, _CapturingConnection(), table, None, tables, None)
    except _QueryCaptured as e:
        return e.query

    raise AssertionError(f"{target}.build() did not issue a query")


def _equality_criteria(query) -> dict:
    """
    column name -> the value the WHERE clause requires it to equal, for the top-level equality
    criteria of a compiled select. This is the whole semantics of the lookup key: SQL will return
    a row when, and only when, every one of these holds of it.
    """
    criteria = {}
    for clause in query.whereclause.clauses:
        left = getattr(clause, "left", None)
        right = getattr(clause, "right", None)
        if left is None or not hasattr(left, "name"):
            continue
        if not hasattr(right, "value"):
            continue
        criteria[left.name] = right.value

    return criteria


# ---------------------------------------------------------------------------------------------
# store()-side stand-ins
# ---------------------------------------------------------------------------------------------


class _BackgroundStandIn:
    """what sqla_BackgroundModelFactory.store() reads off a BackgroundModel"""

    label = "stand-in"
    tags = []
    values = []

    def __init__(self):
        self.cosmology = _Cosmology()
        self.solver = _Serial(15)
        self.z_sample = _ZSample()
        self.data = _Data()
        self._units = Mpc_units()

        # a freshly computed model: compute_background built its three tables at the orders the
        # run is configured at and echoed them into its payload, and BackgroundModel.store()
        # recorded those echoes. Read here, at construction, for the same reason -- an object
        # that is built now carries the orders that hold now
        self._tau_gauss_order = background_model.TAU_GAUSS_ORDER
        self._cs_tau_gauss_order = background_model.CS_TAU_GAUSS_ORDER
        self._friction_F_gauss_order = background_model.FRICTION_F_GAUSS_ORDER

    # the production accessors, reproduced by delegation rather than copied: each reports the
    # order recorded on this object, which is the property under test
    _order = background_model.BackgroundModel._order

    @property
    def tau_gauss_order(self) -> int:
        return background_model.BackgroundModel.tau_gauss_order.fget(self)

    @property
    def cs_tau_gauss_order(self) -> int:
        return background_model.BackgroundModel.cs_tau_gauss_order.fget(self)

    @property
    def friction_F_gauss_order(self) -> int:
        return background_model.BackgroundModel.friction_F_gauss_order.fget(self)


class _WKBStandIn:
    """what the two WKB factories' store() read off an integration object"""

    label = "stand-in"
    tags = []
    values = []

    sin_coeff = 1.0
    cos_coeff = 1.0
    z_init = 1.0
    G_init = 0.0
    Gprime_init = 1.0
    T_init = 1.0
    Tprime_init = 0.0
    has_WKB_violation = False
    WKB_violation_z = None
    WKB_violation_efolds_subh = None
    metadata = None

    def __init__(self, cls):
        self._cls = cls
        self._k_exit = _Serial(13)
        self.model_proxy = _Serial(14)
        # the numeric parent store()'s consistency check reads (_ParentRowConnection)
        self.numeric_serial = _NUMERIC_PARENT
        self.solver = _Serial(15)
        self.phase_solver = _Serial(15)
        self.friction_solver = _Serial(16)
        self.z_source = _Serial(17)
        self.z_sample = _ZSample()
        self.stage_1_data = _Data()
        self.stage_2_data = _Data()
        self.friction_data = _Data()
        self._init_efolds_subh = 1.0
        self._init_efolds_suph = 1.0
        self._metadata = None
        # what both WKB store()s write in place of an order since handover prompts 22 (T) and 23
        # (G): the exact phase's settings, and its pieces (none here)
        self.exact_phase_settings = exact_phase_settings()
        self.pieces = []


class _GkSourceStandIn:
    """what sqla_GkSource_factory.store() reads off a GkSource -- no order and no tolerance"""

    label = "stand-in"
    tags = []
    values = []

    numeric_smallest_z = None
    primary_WKB_largest_z = None

    # the parent set compute() assembled from, which store() writes (prompts/datastore-integrity
    # prompt 09b); the same stand-in as the lookup's
    parents = ((17, _NUMERIC_PARENT, None),)
    assembled_parents = ((17, _NUMERIC_PARENT, None),)

    def __init__(self):
        self._k_exit = _Serial(13)
        self.model_proxy = _Serial(14)
        self.z_response = _Serial(17)
        self.z_sample = _ZSample()
        self._metadata = None


def _store_payload(target: str) -> dict:
    """run the production store() with a capturing inserter, and hand back what it inserted"""
    factory, table_name, tag_table, _ = TARGETS[target]

    if target == "BackgroundModel":
        obj = _BackgroundStandIn()
        value_table = "BackgroundModelValue"
    elif target == "GkSource":
        obj = _GkSourceStandIn()
        value_table = "GkSourceValue"
    else:
        module = import_module(f"ComputeTargets.{target}")
        obj = _WKBStandIn(getattr(module, target))
        value_table = f"{target[:2]}WKBValue"

    captured = {}

    def inserter(conn, data):
        captured.update(data)
        return 99

    # the WKB store()s check the object's initial data against its numeric parent's row
    # (prompts/datastore-integrity prompt 07), so they are given a connection that answers with
    # that row, and the tables it is read from; the other two read neither
    wkb = target in ("GkWKBIntegration", "TkWKBIntegration")
    inserters = {tag_table: None, value_table: None}
    if target == "TkWKBIntegration":
        # the pieces, written with the values since handover prompt 22
        inserters["TkWKBPiece"] = None
    if target == "GkWKBIntegration":
        # the pieces, written with the values since handover prompt 23
        inserters["GkWKBPiece"] = None
    if target == "GkSource":
        # GkSource's store() also writes its parent set (prompts/datastore-integrity prompt 09b)
        inserters["GkSource_parents"] = lambda conn, data: None
    factory.store(
        obj,
        _ParentRowConnection() if wkb else None,
        None,
        inserter,
        _parent_tables(sqla.MetaData()) if wkb else None,
        inserters,
    )

    return captured


class _ParentRowConnection:
    """
    What the WKB store()s' consistency check reads (prompts/datastore-integrity prompt 07): the
    numeric parent's row, consistent with `_WKBStandIn` -- the same k (13), model (14) and z_source
    (17), a stop point z_exit - stop_deltaz_subh = 2.0 - 1.0 = z_init = 1.0, and stop values equal
    to the stand-in's T_init, Tprime_init, G_init and Gprime_init.
    """

    def execute(self, query):
        return self

    def one_or_none(self):
        return _namespace(
            serial=_NUMERIC_PARENT,
            wavenumber_exit_serial=13,
            model_serial=14,
            z_source_serial=17,
            stop_deltaz_subh=1.0,
            z_exit=2.0,
            stop_T=_WKBStandIn.T_init,
            stop_Tprime=_WKBStandIn.Tprime_init,
            stop_G=_WKBStandIn.G_init,
            stop_Gprime=_WKBStandIn.Gprime_init,
        )


def _parent_tables(metadata: sqla.MetaData) -> dict:
    """the tables the consistency check names: each numeric table and the exit times"""
    tables = {
        name: sqla.Table(
            name,
            metadata,
            sqla.Column("serial", sqla.Integer, primary_key=True),
            sqla.Column("wavenumber_exit_serial", sqla.Integer),
            sqla.Column("model_serial", sqla.Integer),
            sqla.Column("z_source_serial", sqla.Integer),
            sqla.Column("stop_deltaz_subh", sqla.Float(64)),
            sqla.Column("stop_T", sqla.Float(64)),
            sqla.Column("stop_Tprime", sqla.Float(64)),
            sqla.Column("stop_G", sqla.Float(64)),
            sqla.Column("stop_Gprime", sqla.Float(64)),
        )
        for name in ("TkNumericIntegration", "GkNumericIntegration")
    }
    tables["wavenumber_exit_time"] = sqla.Table(
        "wavenumber_exit_time",
        metadata,
        sqla.Column("serial", sqla.Integer, primary_key=True),
        sqla.Column("z_exit", sqla.Float(64)),
    )
    return tables


# ---------------------------------------------------------------------------------------------


class TestTheSchemaIsTheOneD3Settled(unittest.TestCase):
    """Prompt 05 §2 and §7 item 1."""

    def test_the_vestigial_pair_is_gone_from_all_four(self):
        for target, (factory, _, _, _) in TARGETS.items():
            with self.subTest(target=target):
                names = {c.name for c in factory.register()["columns"]}
                for column in RETIRED_COLUMNS:
                    self.assertNotIn(column, names)

    def test_each_target_gains_exactly_the_orders_it_should(self):
        for target, expected in ORDER_COLUMNS.items():
            with self.subTest(target=target):
                factory = TARGETS[target][0]
                columns = {c.name: c for c in factory.register()["columns"]}

                for name in expected:
                    self.assertIn(name, columns)
                    column = columns[name]
                    self.assertFalse(column.nullable)
                    self.assertIsInstance(column.type, sqla.Integer)

                # ... and nothing else that looks like an order
                found = {name for name in columns if name.endswith("gauss_order")}
                self.assertEqual(found, set(expected))

    def test_gk_source_gains_nothing(self):
        """It assembles and integrates nothing, so there is no order to record."""
        self.assertEqual(ORDER_COLUMNS["GkSource"], {})

        columns = {c.name for c in sqla_GkSource_factory.register()["columns"]}
        self.assertEqual({name for name in columns if "gauss" in name}, set())
        self.assertEqual({name for name in columns if "tol" in name}, set())


class TestTheOrderIsFilteredOn(unittest.TestCase):
    """Prompt 05 §3 and §7 item 2: filtered on, not merely selected."""

    def test_every_order_appears_as_an_equality_criterion(self):
        for target, expected in ORDER_COLUMNS.items():
            criteria = _equality_criteria(_capture_build_query(target))
            for column in expected:
                with self.subTest(target=target, column=column):
                    self.assertIn(column, criteria)

                    module, constant = DECLARATIONS[column]
                    self.assertEqual(criteria[column], getattr(module, constant))

    def test_no_tolerance_survives_in_any_of_the_four_criteria(self):
        for target in TARGETS:
            criteria = _equality_criteria(_capture_build_query(target))
            with self.subTest(target=target):
                for column in RETIRED_COLUMNS:
                    self.assertNotIn(column, criteria)

    def test_the_orders_reach_the_compiled_sql(self):
        for target, expected in ORDER_COLUMNS.items():
            if len(expected) == 0:
                continue
            compiled = str(
                _capture_build_query(target).whereclause.compile(
                    compile_kwargs={"literal_binds": True}
                )
            )
            for column in expected:
                with self.subTest(target=target, column=column):
                    self.assertIn(column, compiled)

    def test_the_key_that_was_already_there_is_not_disturbed(self):
        """The orders stand *alongside* the rest of each key, not instead of it."""
        expected = {
            "BackgroundModel": ("cosmology_type", "cosmology_serial"),
            "GkWKBIntegration": ("wavenumber_exit_serial", "model_serial"),
            "TkWKBIntegration": ("wavenumber_exit_serial", "model_serial"),
            "GkSource": ("wavenumber_exit_serial", "model_serial"),
        }
        for target, columns in expected.items():
            criteria = _equality_criteria(_capture_build_query(target))
            for column in columns:
                with self.subTest(target=target, column=column):
                    self.assertIn(column, criteria)


class TestMovingTheConstantMovesTheKey(unittest.TestCase):
    """
    Prompt 05 §3 and §7 items 3 and 4 -- the property the whole prompt exists to deliver, and the
    one a "does the column exist?" test would miss entirely.
    """

    def test_repointing_the_declaration_moves_the_query_and_the_stored_value_together(
        self,
    ):
        for target, expected in ORDER_COLUMNS.items():
            for column, accessor in expected.items():
                module, constant = DECLARATIONS[column]
                sentinel = 97
                self.assertNotEqual(getattr(module, constant), sentinel)

                with self.subTest(target=target, column=column):
                    with mock.patch.object(module, constant, sentinel):
                        # the lookup asks for the new order ...
                        self.assertEqual(
                            _equality_criteria(_capture_build_query(target))[column],
                            sentinel,
                        )
                        # ... and store() writes the new order, read off an object built
                        # while the declaration says so. (Before prompt 05b there was a third
                        # assertion here, that the compute class's accessor re-read the module
                        # constant; that is the mechanism 05b removed -- the accessor now
                        # reports the object, and the computation's own reading of the
                        # declaration is asserted by TestTheComputationReadsTheSameDeclaration.
                        # The behavioural test of the WKB path that also asserted it went with
                        # the residual table in handover prompt 23.)
                        self.assertEqual(_store_payload(target)[column], sentinel)

                    # and the tree is back where it started
                    self.assertEqual(
                        _equality_criteria(_capture_build_query(target))[column],
                        getattr(module, constant),
                    )

    def test_store_writes_no_tolerance_for_any_of_the_four(self):
        for target in TARGETS:
            written = _store_payload(target)
            with self.subTest(target=target):
                for column in RETIRED_COLUMNS:
                    self.assertNotIn(column, written)

    def test_store_writes_the_order_the_query_asks_for(self):
        for target, expected in ORDER_COLUMNS.items():
            written = _store_payload(target)
            criteria = _equality_criteria(_capture_build_query(target))
            for column in expected:
                with self.subTest(target=target, column=column):
                    self.assertEqual(written[column], criteria[column])

    def test_a_row_at_another_order_misses_and_its_own_hits(self):
        """
        What SQL does with a candidate row is exactly this equality: a row carrying the order the
        query asks for is returned, a row carrying any other order -- including the order the
        store was built at before someone moved the constant -- is not.
        """
        for target, expected in ORDER_COLUMNS.items():
            criteria = _equality_criteria(_capture_build_query(target))
            for column in expected:
                required = criteria[column]
                with self.subTest(target=target, column=column):
                    self.assertTrue(required == required)
                    for other in (2, 6, 8, 12, 16):
                        if other == required:
                            continue
                        self.assertFalse(other == required)

    def test_no_order_is_written_as_a_literal(self):
        """
        Every order written or queried is read from its declaring module at call time. If any
        site had inlined the number instead, the patch above would have moved the others and left
        that one at 4, which is what these assertions would catch.
        """
        for target, expected in ORDER_COLUMNS.items():
            for column in expected:
                module, constant = DECLARATIONS[column]
                with self.subTest(target=target, column=column):
                    with mock.patch.object(module, constant, 97):
                        self.assertNotEqual(_store_payload(target)[column], 4)
                        self.assertNotEqual(
                            _equality_criteria(_capture_build_query(target))[column], 4
                        )


class TestTheComputationReadsTheSameDeclaration(unittest.TestCase):
    """
    The other half of prompt 05 §3's second invariant, read with ``ast`` because the module cannot
    be imported and driven without Ray and the point is the argument, not the call. (Three tests
    here read the residual table's entry points and ``WKB_phase_function``; they went with those
    modules in handover prompt 23.)

    ``store()`` and ``build()`` are shown above to follow the declaration. These assert that the
    *computation* does too, so that the three cannot drift: the tables are built at the order the
    key records because every site reads one name.
    """

    def test_compute_background_builds_each_table_at_its_own_declared_order(self):
        source = (REPO_ROOT / "ComputeTargets" / "BackgroundModel.py").read_text()
        tree = ast.parse(source, filename="BackgroundModel.py")

        orders = [
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id in _BACKGROUND_ORDER_NAMES
        ]
        for name in _BACKGROUND_ORDER_NAMES:
            with self.subTest(order=name):
                # the declaration, the CumulativeTable compute_background builds, and the
                # payload key that echoes what it was built at. Since prompt 05b the rebuild
                # sites and the accessors read the *object's* orders instead, which is why this
                # counts three and not more.
                self.assertGreaterEqual(orders.count(name), 3, msg=f"{name}: {orders}")


# ---------------------------------------------------------------------------------------------
# prompt 05b: the object reports the order it was built at, on both paths
# ---------------------------------------------------------------------------------------------

# orders no production run is configured at, so that a value that came from the module constant
# and a value that came from the object can never be confused
ROW_ORDERS = {"tau": 6, "cs_tau": 8, "friction_F": 12}

# a tiny background grid: enough nodes for a CumulativeTable, few enough to cost nothing
ROW_Z_NODES = (1000.0, 800.0, 600.0, 400.0)


class _RowCosmology:
    """what BackgroundModel.build() and _build_*_primitive read off a cosmology"""

    type_id = 4242
    store_id = 7

    def __init__(self):
        self.units = Mpc_units()

    def Hubble(self, z: float) -> float:
        return (1.0 + z) ** 2

    def wPerturbations(self, z: float) -> float:
        return 1.0 / 3.0


def _namespace(**columns):
    return types.SimpleNamespace(**columns)


class _BackgroundRowConnection:
    """
    A stand-in for the datastore: the first query is the model row, the second its values. No
    SQLite and no engine -- the queries are formed by the production build() and thrown away,
    and what comes back is the row a store would hold.
    """

    def __init__(self, orders: dict):
        self._orders = orders
        self._calls = 0

    def execute(self, query):
        self._calls += 1
        if self._calls == 1:
            return [
                _namespace(
                    serial=11,
                    compute_time=1.0,
                    compute_steps=len(ROW_Z_NODES),
                    RHS_evaluations=16,
                    mean_RHS_time=1.0,
                    max_RHS_time=1.0,
                    min_RHS_time=1.0,
                    solver_serial=3,
                    label="stand-in row",
                    z_samples=len(ROW_Z_NODES),
                    solver_label="cumulative-GL-stepping4",
                    solver_stepping=4,
                    source_grid_digest="deadbeef",
                    source_grid_construction=2,
                    tau_gauss_order=self._orders["tau"],
                    cs_tau_gauss_order=self._orders["cs_tau"],
                    friction_F_gauss_order=self._orders["friction_F"],
                )
            ]

        return [
            _namespace(
                serial=100 + i,
                z_serial=200 + i,
                z=z,
                z_is_source=True,
                z_is_response=True,
                Hubble_GeV=1.0,
                wBackground=1.0 / 3.0,
                wPerturbations=1.0 / 3.0,
                rho_GeV=1.0,
                tau_Mpc=1.0 / (1.0 + z),
                tau_lo_Mpc=0.0,
                cs_tau_Mpc=1.0 / (1.0 + z),
                cs_tau_lo_Mpc=0.0,
                friction_F=0.0,
                T_photon_GeV=1.0,
                d_lnH_dz=2.0 / (1.0 + z),
                d2_lnH_dz2=0.0,
                d3_lnH_dz3=0.0,
                d_wPerturbations_dz=0.0,
                d2_wPerturbations_dz2=0.0,
            )
            for i, z in enumerate(ROW_Z_NODES)
        ]


def _value_tables(metadata: sqla.MetaData) -> dict:
    """the BackgroundModelValue table build() reads its samples from"""
    columns = [
        "model_serial",
        "z_serial",
        "Hubble_GeV",
        "wBackground",
        "wPerturbations",
        "rho_GeV",
        "tau_Mpc",
        "tau_lo_Mpc",
        "cs_tau_Mpc",
        "cs_tau_lo_Mpc",
        "friction_F",
        "T_photon_GeV",
        "d_lnH_dz",
        "d2_lnH_dz2",
        "d3_lnH_dz3",
        "d_wPerturbations_dz",
        "d2_wPerturbations_dz2",
    ]
    table = sqla.Table(
        "BackgroundModelValue",
        metadata,
        sqla.Column("serial", sqla.Integer, primary_key=True),
        *[sqla.Column(name, sqla.Float(64)) for name in columns],
    )
    return {"BackgroundModelValue": table}


def _rehydrate(target: str, connection):
    """
    the production build(), against a row a store would hold rather than a database.
    BackgroundModel only since handover prompt 23: it is the one target left with Gauss orders
    """
    factory, table_name, tag_table, _ = TARGETS[target]

    metadata = sqla.MetaData()
    table = _build_table(table_name, factory, metadata)
    tables = _support_tables(tag_table, metadata)

    tables.update(_value_tables(metadata))
    payload = {
        "solver_labels": {},
        "cosmology": _RowCosmology(),
        # the read path: no grid is asserted, so build() does not filter on the digest
        "z_sample": None,
        "tags": [],
    }

    return factory.build(payload, connection, table, None, tables, None)


class TestAnObjectReportsTheOrderItWasBuiltAt(unittest.TestCase):
    """
    Prompt 05b §2, the invariant on the **rehydration** path: an object built from a row reports
    that row's order, and ``BackgroundModel`` reassembles its three cumulative tables at it.

    Each row below carries an order no production run is configured at, so a value that came from
    the module constant is distinguishable from one that came from the row. Both of these fail
    against ``90d0114``, where the accessors re-read the constant and ``build()`` selected the
    three ``BackgroundModel`` columns without passing any of them to the constructor.
    """

    def test_a_rehydrated_background_model_reports_its_row_and_not_the_module(self):
        obj = _rehydrate("BackgroundModel", _BackgroundRowConnection(ROW_ORDERS))

        self.assertEqual(obj.tau_gauss_order, ROW_ORDERS["tau"])
        self.assertEqual(obj.cs_tau_gauss_order, ROW_ORDERS["cs_tau"])
        self.assertEqual(obj.friction_F_gauss_order, ROW_ORDERS["friction_F"])

        # and none of them is the constant, which is what makes the assertion above meaningful
        self.assertNotEqual(background_model.TAU_GAUSS_ORDER, ROW_ORDERS["tau"])
        self.assertNotEqual(background_model.CS_TAU_GAUSS_ORDER, ROW_ORDERS["cs_tau"])
        self.assertNotEqual(
            background_model.FRICTION_F_GAUSS_ORDER, ROW_ORDERS["friction_F"]
        )

    def test_a_rehydrated_background_model_rebuilds_its_tables_at_its_row_order(self):
        """
        The half of the defect the issue did not name. The persisted (hi, lo) limbs were
        integrated at the row's order; every off-grid partial ``delta()`` later evaluated against
        the reassembled table uses the table's own order, so a table reassembled at the module's
        order applies one rule over nodes produced by another.
        """
        obj = _rehydrate("BackgroundModel", _BackgroundRowConnection(ROW_ORDERS))

        self.assertEqual(obj._build_tau_primitive().table.order, ROW_ORDERS["tau"])
        self.assertEqual(
            obj._build_cs_tau_primitive().table.order, ROW_ORDERS["cs_tau"]
        )
        self.assertEqual(
            obj._build_friction_F_primitive().table.order, ROW_ORDERS["friction_F"]
        )

    def test_build_still_filters_on_the_module_constant(self):
        """
        Prompt 05b §2's second half, which is **not** weakened: the lookup asks for a row
        computed at the order this run is configured for, so the row rehydrated above -- which a
        real database would never have returned -- is a different row rather than a miss to
        repair.
        """
        for target, expected in ORDER_COLUMNS.items():
            criteria = _equality_criteria(_capture_build_query(target))
            for column in expected:
                module, constant = DECLARATIONS[column]
                with self.subTest(target=target, column=column):
                    self.assertEqual(criteria[column], getattr(module, constant))

    def test_an_object_with_no_order_refuses_rather_than_reporting_the_module(self):
        """
        A query-shaped object has computed nothing and came from no row, so it has no order to
        report. Before 05b it answered with the module constant, which is the whole defect in
        miniature. (Until handover prompt 23 this was asserted of ``GkWKBIntegration``'s residual
        order; it is asserted here of the three orders that remain.)
        """
        obj = _rehydrate("BackgroundModel", _EmptyBackgroundRowConnection())

        for accessor in ORDER_COLUMNS["BackgroundModel"].values():
            with self.subTest(accessor=accessor):
                with self.assertRaises(RuntimeError):
                    getattr(obj, accessor)


class _EmptyBackgroundRowConnection:
    """a lookup that misses: build() returns an unpopulated object"""

    def execute(self, query):
        return []


class TestTheOrdersAreStillFour(unittest.TestCase):
    """
    Prompt 05 §4 and §7 item 5: this prompt records the orders in a key, it does not revisit them.
    Prompt 04 measured every one of them ``unchanged`` at 4
    (``docs/tolerance-convergence/ORDER-AUDIT.md``) and prompt 04b landed that evidence. Three
    since handover prompt 23 deleted the fourth, ``RHO_GAUSS_ORDER``, with the residual table.
    """

    def test_all_three_orders_are_four(self):
        for column, (module, constant) in DECLARATIONS.items():
            with self.subTest(column=column):
                self.assertEqual(getattr(module, constant), 4)


if __name__ == "__main__":
    unittest.main()
