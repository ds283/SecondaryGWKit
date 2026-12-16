"""
The store of G on the exact phase (handover prompt 23 §2.3, Q9).

Since prompt 23 a ``GkWKBIntegration`` is keyed on the exact phase's settings
(``ComputeTargets.exact_phase.exact_phase_settings()``, read at call time) in place of the residual
table's Gauss order; it writes one ``GkWKBPiece`` row per piece of its representation in its own
transaction; its ``GkWKBValue`` rows carry ``amplitude``, ``omega`` and ``piece_index``; and a
``GkSource`` assembled from those values carries the three on its own value rows. These tests write
through the real factories and read back:

- ``TestTheGkWKBRoundTrip``: a ``GkWKBIntegration`` with three pieces, built from a hand-made
  rehydration payload (no exact-phase solve), written by the factory's ``store()`` to a SQLite file
  and read back by ``build()`` on a fresh engine: every value column, every piece field and the
  object's own fields identical in ``float.hex``. The three value reads (``read_batch``, the keyed
  ``build`` and the serial ``build``) hand back ``amplitude``, ``omega`` and ``piece_index`` bit for
  bit. The piece table's columns are ``GK_PIECE_FIELDS``, its ``index`` as ``piece_index``.
- ``TestTheGkSourceRoundTrip``: pure-WKB ``GkWKBIntegration`` rows at three source redshifts,
  read back by ``GkWKBValue.read_batch``, assembled by ``assemble_GkSource_values``' own body,
  written by the ``GkSource`` factory and read back: ``amplitude``, ``omega`` and ``piece_index``
  identical bit for bit to the ``GkWKBValue`` rows they came from, through ``GkSource.build`` and
  through both ``GkSourceValue`` reads.
- ``TestOtherSettingsMiss``: with one of the adapter's settings changed (``KC_DEGREE`` patched, as
  ``ComputeTargets/tests/test_tk_wkb_phase.py`` patches it for T), ``build()`` and the two keyed
  value reads miss the row written at the current settings; at the current settings they find it.
- ``TestTheConsumerFunctionsRoundTrip``: the functions half of Q9, on *real* producer objects.
  Pure-WKB ``GkWKBIntegration`` objects on the jump stand-in (``ComputeTargets/tests/
  gk_exact_phase_standin.py``; two declared points, so two or three pieces each), computed by
  ``Gk_WKB_payload`` and the shipped ``store()`` through a fake Ray, written by the factory and
  read back. ``GkSourcePolicyData``'s functions built from the objects in memory, from the objects
  read back by ``build()``, and from a ``GkSource`` assembled from ``read_batch``'s values and
  written and read back through its own factory, agree in ``float.hex`` at every source node and
  every log-midpoint between them (``WKB_Gk``, ``sin_amplitude``, ``phase.theta_mod_2pi``,
  ``phase.theta_deriv``), and their ``break_points`` are equal.

No Ray (``assemble_GkSource_values`` is called through ``._function``), nothing under ``var/``:
the schema is ``build_schema`` over ``config.datastore.factories`` in a file in a temporary
directory, with the stand-in parents of ``test_wkb_numeric_parent_key``.

The module lives in ``ComputeTargets/tests``, beside ``test_tk_wkb_phase.TestStoreRoundTrip``, T's
store round trip: both drive a producer object through a real store, and the stand-ins are this
root's. It was ``ObjectFactories/tests/test_gk_wkb_exact_phase_store.py`` until a follow-up to
prompt 23, which moved it so that no ``ObjectFactories`` test imports this root's stand-ins.
"""

import contextlib
import io
import tempfile
import unittest
from math import pi, sin, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import ComputeTargets.exact_phase as xp
from ComputeTargets import GkSource, GkWKBIntegration, GkWKBValue
from ComputeTargets.GkSource import assemble_GkSource_values
from ComputeTargets.GkWKBIntegration import GK_PIECE_FIELDS, GkWKBPiece
from ComputeTargets.exact_phase import exact_phase_settings
from CosmologyConcepts import redshift, redshift_array
from ObjectFactories.GkSource import sqla_GkSource_factory, sqla_GkSourceValue_factory
from ObjectFactories.GkWKBIntegration import (
    sqla_GkWKBIntegration_factory,
    sqla_GkWKBValue_factory,
)
from ObjectFactories.tests import test_wkb_numeric_parent_key as wkb_keys
from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData
from ComputeTargets.tests import gk_exact_phase_standin as gs
from Quadrature.integration_metadata import IntegrationData

MODEL = wkb_keys.MODEL
K_EXIT = wkb_keys.K_EXIT
SOLVER = wkb_keys.SOLVER
Z_SOURCE_OBJ = wkb_keys.Z_SOURCE_OBJ
Z_RESPONSES = wkb_keys.Z_RESPONSES

# two more source redshifts for the GkSource, below Z_SOURCE_OBJ and above every response redshift
EXTRA_Z_SOURCES = [
    redshift(store_id=4, z=2.0e9, is_source=True, is_response=False),
    redshift(store_id=5, z=1.0e9, is_source=True, is_response=False),
]
SOURCE_SAMPLE = [Z_SOURCE_OBJ] + EXTRA_Z_SOURCES

# the columns of a GkWKBValue the round trip compares, every one the row holds
VALUE_FLOATS = (
    "H_ratio",
    "theta_mod_2pi",
    "theta_residual",
    "omega_WKB_sq",
    "WKB_criterion",
    "G_WKB",
    "analytic_G_rad",
    "analytic_Gprime_rad",
    "analytic_G_w",
    "analytic_Gprime_w",
    "amplitude",
    "omega",
    "sin_coeff",
    "cos_coeff",
    "z_init",
)
VALUE_INTS = ("theta_div_2pi", "piece_index")
PIECE_FLOATS = tuple(f for f in GK_PIECE_FIELDS if f != "index")
STAGE_FIELDS = IntegrationData._fields


def _same_hex(mismatches, label, a, b):
    """Record ``label`` when ``a`` and ``b`` are not the same float, bit for bit."""
    if a is None or b is None:
        if a is not b:
            mismatches.append(f"{label}: {a!r} != {b!r}")
        return
    if float.hex(float(a)) != float.hex(float(b)):
        mismatches.append(f"{label}: {float.hex(float(a))} != {float.hex(float(b))}")


def _pieces(scale: float):
    """Three pieces, each field a distinct float with a full mantissa: piece 0 anchored at z_init,
    pieces 1 and 2 at two declared points below it."""
    out = []
    for i in range(3):
        f = scale * (1.0 + i / 7.0)
        out.append(
            GkWKBPiece(
                None,
                i,
                f * 1.1,  # t_top
                f * sqrt(2.0),  # z_top
                f / 3.0,  # t_bottom
                f * pi / 9.0,  # z_bottom
                f * 1.3,  # t_anchor
                f * sqrt(3.0),  # z_anchor
                f / 7.0 + 0.123,  # B
                -f / 11.0,  # delta
                f / 13.0,  # c
                f * 1.0e-3 / 17.0,  # R_anchor
                f * 1.0e5 / 19.0,  # H_anchor
            )
        )
    return out


def _value(z: redshift, piece_index: int, seed: float, sin_coeff: float, z_init):
    """A GkWKBValue whose every column is a distinct float, with G_WKB = amplitude sin(theta), as
    the producer writes it and assemble_GkSource_values checks."""
    theta_mod_2pi = -seed / 5.0
    amplitude = seed * sqrt(5.0)
    return GkWKBValue(
        None,
        z,
        H_ratio=seed / 3.0,
        theta_mod_2pi=theta_mod_2pi,
        theta_div_2pi=-int(seed * 10.0),
        theta_residual=seed / 23.0,
        omega_WKB_sq=seed * pi,
        WKB_criterion=seed / 29.0,
        G_WKB=amplitude * sin(theta_mod_2pi),
        analytic_G_rad=seed / 31.0,
        analytic_Gprime_rad=-seed / 37.0,
        analytic_G_w=seed / 41.0,
        analytic_Gprime_w=-seed / 43.0,
        sin_coeff=sin_coeff,
        cos_coeff=0.0,
        z_init=z_init,
        amplitude=amplitude,
        omega=seed * sqrt(7.0),
        piece_index=piece_index,
    )


def _object(z_source, numeric_serial, z_init, G_init, Gprime_init, scale, piece_of):
    """A GkWKBIntegration built from a hand-made rehydration payload (store_id None, so that the
    factory's store() writes it), with three pieces and one value per response redshift, value i on
    piece ``piece_of[i]``."""
    pieces = _pieces(scale)
    sin_coeff = pieces[0].B
    values = [
        _value(z, piece_of[i], scale * (0.37 + i / 3.0), sin_coeff, z_init)
        for i, z in enumerate(Z_RESPONSES)
    ]
    payload = {
        "store_id": None,
        "stage_1_data": IntegrationData(
            compute_time=scale * 0.011,
            compute_steps=17,
            RHS_evaluations=1234,
            mean_RHS_time=None,
            max_RHS_time=None,
            min_RHS_time=None,
        ),
        "stage_2_data": IntegrationData(
            compute_time=scale * 0.0013,
            compute_steps=len(values),
            RHS_evaluations=None,
            mean_RHS_time=None,
            max_RHS_time=None,
            min_RHS_time=None,
        ),
        "has_WKB_violation": True,
        "WKB_violation_z": scale * 7.123,
        "WKB_violation_efolds_subh": scale / 3.7,
        "init_efolds_subh": scale * 2.345,
        "metadata": {"solver": "exact-phase", "sector": "Gk", "pieces": len(pieces)},
        "exact_phase_settings": exact_phase_settings(),
        "pieces": pieces,
        "solver": SOLVER,
        "sin_coeff": sin_coeff,
        "cos_coeff": 0.0,
        "values": values,
    }
    return GkWKBIntegration(
        payload=payload,
        solver_labels={},
        model=MODEL,
        k=K_EXIT,
        z_source=z_source,
        numeric_serial=numeric_serial,
        z_init=z_init,
        G_init=G_init,
        Gprime_init=Gprime_init,
        z_sample=redshift_array(Z_RESPONSES),
        label=f"p23-gkwkb-{z_source.store_id}",
        tags=[],
    )


class _FileStore(unittest.TestCase):
    """``test_wkb_numeric_parent_key``'s base store in a SQLite file, reopened on a fresh engine."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.url = f"sqlite:///{Path(self._tmp.name) / 'gk-wkb.sqlite'}"
        self.s = wkb_keys._base_store(self.url)
        for z in EXTRA_Z_SOURCES:
            self.s.insert("redshift", serial=z.store_id, z=z.z, source=True)
        self.s.conn.commit()

    def tearDown(self):
        self.s.close()

    def reopen(self):
        """A fresh engine on the same file: what was written, read back."""
        self.s.close()
        self.s = wkb_keys.Store(self.url)

    def write_gk(self, obj):
        wkb_keys._call(
            self.s, sqla_GkWKBIntegration_factory, "GkWKBIntegration", "store", obj
        )
        validated = wkb_keys._call(
            self.s, sqla_GkWKBIntegration_factory, "GkWKBIntegration", "validate", obj
        )
        self.assertTrue(validated)
        self.s.conn.commit()

    def gk_lookup(self, z_source, numeric_serial, **extra):
        return wkb_keys._call(
            self.s,
            sqla_GkWKBIntegration_factory,
            "GkWKBIntegration",
            "build",
            {
                "solver_labels": {},
                "model": MODEL,
                "k": K_EXIT,
                "z_source": z_source,
                "z_sample": None,
                "tags": [],
                "numeric_serial": numeric_serial,
                **extra,
            },
        )


class TestTheGkWKBRoundTrip(_FileStore):
    def setUp(self):
        super().setUp()
        z_init, G_init, Gprime_init = wkb_keys._gk_seed(1)
        # the two response redshifts on pieces 1 and 2: neither on piece 0, so that a piece index
        # read back as anything else is seen
        self.obj = _object(
            Z_SOURCE_OBJ, 1, z_init, G_init, Gprime_init, 1.0, piece_of=(1, 2)
        )
        self.write_gk(self.obj)
        self.reopen()

    def test_every_column_every_piece_and_the_object_are_identical(self):
        obj = self.obj
        back = self.gk_lookup(Z_SOURCE_OBJ, 1)
        self.assertTrue(back.available)
        self.assertEqual(back.store_id, obj.store_id)

        mismatches = []
        readings = 0

        # the object's own fields
        self.assertEqual(back.exact_phase_settings, obj.exact_phase_settings)
        self.assertEqual(
            {k: type(v) for k, v in back.exact_phase_settings.items()},
            {k: type(v) for k, v in obj.exact_phase_settings.items()},
        )
        for name in (
            "z_init",
            "G_init",
            "Gprime_init",
            "sin_coeff",
            "cos_coeff",
            "WKB_violation_z",
            "WKB_violation_efolds_subh",
            "init_efolds_subh",
        ):
            _same_hex(
                mismatches,
                f"object {name}",
                getattr(obj, name),
                getattr(back, name),
            )
            readings += 1
        for stage in ("stage_1_data", "stage_2_data"):
            for name in STAGE_FIELDS:
                _same_hex(
                    mismatches,
                    f"object {stage}.{name}",
                    getattr(getattr(obj, stage), name),
                    getattr(getattr(back, stage), name),
                )
                readings += 1
        self.assertEqual(back.has_WKB_violation, obj.has_WKB_violation)
        self.assertEqual(back.metadata, obj.metadata)
        self.assertEqual(back.numeric_serial, obj.numeric_serial)
        self.assertEqual(back.solver.store_id, obj.solver.store_id)
        self.assertEqual(back.z_source.store_id, obj.z_source.store_id)

        # every piece field
        self.assertEqual(len(back.pieces), len(obj.pieces))
        for p, q in zip(obj.pieces, back.pieces):
            self.assertIsInstance(q, GkWKBPiece)
            self.assertEqual(q.index, p.index)
            self.assertIsNotNone(q.store_id)
            for name in PIECE_FLOATS:
                _same_hex(
                    mismatches,
                    f"piece {p.index} {name}",
                    getattr(p, name),
                    getattr(q, name),
                )
                readings += 1

        # every value column
        by_z = {v.z.store_id: v for v in back.values}
        self.assertEqual(sorted(by_z), sorted(z.store_id for z in Z_RESPONSES))
        for v in obj.values:
            w = by_z[v.z.store_id]
            for name in VALUE_INTS:
                self.assertEqual(getattr(w, name), getattr(v, name), name)
                self.assertIsInstance(getattr(w, name), int, name)
            for name in VALUE_FLOATS:
                _same_hex(
                    mismatches,
                    f"value {name} at z={v.z.z!r}",
                    getattr(v, name),
                    getattr(w, name),
                )
                readings += 1

        print(
            f"\n[GkWKB round trip] {len(obj.values)} values, {len(obj.pieces)} pieces: "
            f"{readings} float.hex readings, {len(mismatches)} differ"
        )
        self.assertEqual(mismatches, [])

    def test_the_value_reads_hand_back_the_new_columns(self):
        expected = {
            v.z.store_id: (v.amplitude, v.omega, v.piece_index) for v in self.obj.values
        }

        def got(v):
            return (v.amplitude, v.omega, v.piece_index)

        def check(label, v):
            a, o, i = expected[v.z.store_id]
            amplitude, omega, piece_index = got(v)
            self.assertEqual(float.hex(amplitude), float.hex(a), label)
            self.assertEqual(float.hex(omega), float.hex(o), label)
            self.assertEqual(piece_index, i, label)

        batch = sqla_GkWKBValue_factory.read_batch(
            {
                "model": MODEL,
                "k": K_EXIT,
                "z_source": Z_SOURCE_OBJ,
                "numeric_serial": 1,
            },
            self.s.conn,
            self.s.tables["GkWKBValue"],
            self.s.tables,
        )
        self.assertEqual(len(batch), len(Z_RESPONSES))
        for v in batch:
            check("read_batch", v)

        for z in Z_RESPONSES:
            keyed = wkb_keys._call(
                self.s,
                sqla_GkWKBValue_factory,
                "GkWKBValue",
                "build",
                {
                    "model": MODEL,
                    "k": K_EXIT,
                    "z_source": Z_SOURCE_OBJ,
                    "z": z,
                    "numeric_serial": 1,
                },
            )
            self.assertTrue(keyed.available)
            check("keyed build", keyed)
            by_serial = wkb_keys._call(
                self.s,
                sqla_GkWKBValue_factory,
                "GkWKBValue",
                "build",
                {"wkb_serial": self.obj.store_id, "z": z},
            )
            self.assertTrue(by_serial.available)
            check("serial build", by_serial)

    def test_the_piece_table_holds_the_piece_fields(self):
        table = self.s.tables["GkWKBPiece"]
        own = {c.name for c in table.columns} - {"serial", "wkb_serial"}
        self.assertEqual(
            own, {"piece_index" if f == "index" else f for f in GK_PIECE_FIELDS}
        )
        rows = self.s.conn.execute(
            table.select().where(table.c.wkb_serial == self.obj.store_id)
        ).all()
        self.assertEqual(sorted(r.piece_index for r in rows), [0, 1, 2])


class TestTheGkSourceRoundTrip(_FileStore):
    def setUp(self):
        super().setUp()
        # one pure-WKB GkWKBIntegration per source redshift (z_init = z_source, G = 0, G' = 1),
        # each with its values on pieces of its own
        self.objs = {}
        for n, z_source in enumerate(SOURCE_SAMPLE):
            obj = _object(
                z_source,
                None,
                z_source.z,
                0.0,
                1.0,
                1.0 + n / 3.0,
                piece_of=((n + 1) % 3, n % 3),
            )
            self.write_gk(obj)
            self.objs[z_source.store_id] = obj
        self.reopen()

    def _assembled(self, z_response):
        values = sqla_GkWKBValue_factory.read_batch(
            {
                "model": MODEL,
                "k": K_EXIT,
                "z": z_response,
                "numeric_serial": GkWKBIntegration.PURE_WKB,
            },
            self.s.conn,
            self.s.tables["GkWKBValue"],
            self.s.tables,
        )
        WKB_data = {v._z_source.store_id: v for v in values}
        self.assertEqual(sorted(WKB_data), sorted(z.store_id for z in SOURCE_SAMPLE))
        k_exit = SimpleNamespace(
            k=K_EXIT.k,
            store_id=K_EXIT.store_id,
            z_exit_subh_e3=K_EXIT.z_exit_subh_e3,
            z_exit_subh_e4=K_EXIT.z_exit_subh_e4,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            out = assemble_GkSource_values._function(
                k_exit, z_response, redshift_array(SOURCE_SAMPLE), {}, WKB_data
            )
        return WKB_data, out

    def test_amplitude_omega_and_piece_index_survive_bit_for_bit(self):
        z_response = Z_RESPONSES[0]
        WKB_data, out = self._assembled(z_response)

        source = GkSource(
            payload=None,
            model=MODEL,
            k=K_EXIT,
            z_response=z_response,
            z_sample=redshift_array(SOURCE_SAMPLE),
            tags=[],
            parents=out["parents"],
        )
        source._values = out["values"]
        source._numeric_smallest_z = out["numeric_smallest_z"]
        source._primary_WKB_largest_z = out["primary_WKB_largest_z"]
        source._assembled_parents = out["parents"]
        table = self.s.tables["GkSource"]
        sqla_GkSource_factory.store(
            source,
            self.s.conn,
            table,
            self.s.inserters["GkSource"],
            self.s.tables,
            self.s.inserters,
        )
        self.assertTrue(
            sqla_GkSource_factory.validate(source, self.s.conn, table, self.s.tables)
        )
        self.s.conn.commit()
        self.reopen()

        back = sqla_GkSource_factory.build(
            {
                "model": MODEL,
                "k": K_EXIT,
                "z_response": z_response,
                "z_sample": redshift_array(SOURCE_SAMPLE),
                "tags": [],
                "parents": out["parents"],
            },
            self.s.conn,
            self.s.tables["GkSource"],
            self.s.inserters["GkSource"],
            self.s.tables,
            self.s.inserters,
        )
        self.assertTrue(back.available)

        mismatches = []
        readings = 0
        written = {v.z_source.store_id: v for v in out["values"]}
        read = {v.z_source.store_id: v for v in back.values}
        self.assertEqual(sorted(read), sorted(written))
        for serial, wkb in WKB_data.items():
            for label, v in (("assembled", written[serial]), ("read", read[serial])):
                self.assertTrue(v.has_WKB, label)
                self.assertEqual(v.WKB.piece_index, wkb.piece_index, label)
                self.assertIsInstance(v.WKB.piece_index, int, label)
                for name in ("amplitude", "omega"):
                    _same_hex(
                        mismatches,
                        f"{label} {name} at z_source serial {serial}",
                        getattr(wkb, name),
                        getattr(v.WKB, name),
                    )
                    readings += 1
            # and the rest of the WKB data, through the store
            for name in (
                "theta_mod_2pi",
                "theta_residual",
                "H_ratio",
                "sin_coeff",
                "cos_coeff",
                "z_init",
                "G_WKB",
                "new_G_WKB",
            ):
                _same_hex(
                    mismatches,
                    f"read {name} at z_source serial {serial}",
                    getattr(written[serial].WKB, name),
                    getattr(read[serial].WKB, name),
                )
                readings += 1

        # the two GkSourceValue reads
        for z_source in SOURCE_SAMPLE:
            wkb = WKB_data[z_source.store_id]
            for label, payload in (
                ("serial", {"parent_serial": back.store_id, "z_source": z_source}),
                (
                    "model",
                    {
                        "model": MODEL,
                        "k": K_EXIT,
                        "z_response": z_response,
                        "z_source": z_source,
                    },
                ),
            ):
                v = sqla_GkSourceValue_factory.build(
                    payload,
                    self.s.conn,
                    self.s.tables["GkSourceValue"],
                    self.s.inserters["GkSourceValue"],
                    self.s.tables,
                    self.s.inserters,
                )
                self.assertTrue(v.available, label)
                self.assertEqual(v.WKB.piece_index, wkb.piece_index, label)
                for name in ("amplitude", "omega"):
                    _same_hex(
                        mismatches,
                        f"GkSourceValue {label} {name} at {z_source.store_id}",
                        getattr(wkb, name),
                        getattr(v.WKB, name),
                    )
                    readings += 1

        print(
            f"\n[GkSource round trip] {len(read)} values: {readings} float.hex readings, "
            f"{len(mismatches)} differ"
        )
        self.assertEqual(mismatches, [])


class TestOtherSettingsMiss(_FileStore):
    def setUp(self):
        super().setUp()
        z_init, G_init, Gprime_init = wkb_keys._gk_seed(1)
        self.obj = _object(
            Z_SOURCE_OBJ, 1, z_init, G_init, Gprime_init, 1.0, piece_of=(0, 1)
        )
        self.write_gk(self.obj)
        self.reopen()

    def _reads(self):
        """build(), the keyed value build and read_batch, at the settings the adapter reads now."""
        obj = self.gk_lookup(Z_SOURCE_OBJ, 1)
        keyed = wkb_keys._call(
            self.s,
            sqla_GkWKBValue_factory,
            "GkWKBValue",
            "build",
            {
                "model": MODEL,
                "k": K_EXIT,
                "z_source": Z_SOURCE_OBJ,
                "z": Z_RESPONSES[0],
                "numeric_serial": 1,
            },
        )
        batch = sqla_GkWKBValue_factory.read_batch(
            {
                "model": MODEL,
                "k": K_EXIT,
                "z_source": Z_SOURCE_OBJ,
                "numeric_serial": 1,
            },
            self.s.conn,
            self.s.tables["GkWKBValue"],
            self.s.tables,
        )
        return obj.available, keyed.available, len(batch)

    def test_the_current_settings_find_the_row(self):
        self.assertEqual(self._reads(), (True, True, len(Z_RESPONSES)))

    def test_another_kc_degree_misses(self):
        with mock.patch.object(xp, "KC_DEGREE", xp.KC_DEGREE + 1):
            self.assertEqual(self._reads(), (False, False, 0))

    def test_another_k_tol_misses(self):
        with mock.patch.object(xp, "K_TOL", xp.K_TOL * 2.0):
            self.assertEqual(self._reads(), (False, False, 0))


# the functions half (TestTheConsumerFunctionsRoundTrip): sources at grid nodes with x = k tau in
# [X_SOURCE_LO, X_SOURCE_HI], every N_SOURCE_STRIDE-th node, each sampled at the nodes below it
# down to the response node nearest X_RESPONSE. Pure-WKB objects need x_s above ~19.8, where the
# stand-in's z_exit_subh_e3 lies; the jump stand-in's declared points are at x ~ 33.7 and ~280
X_SOURCE_LO, X_SOURCE_HI, N_SOURCE_STRIDE = 25.0, 400.0, 15
X_RESPONSE = 600.0


def _policy_functions(source, kx):
    """``GkSourcePolicyData.functions`` of type "WKB" on an assembled ``GkSource``, as
    ``gk_exact_phase_standin.g_functions`` builds them."""
    policy_data = GkSourcePolicyData(
        payload={
            "store_id": 1,
            "type": "WKB",
            "quality": "complete",
            "crossover_z": None,
            "Levin_z": None,
            "metadata": {},
        },
        source=gs._SourceProxy(source),
        policy=gs._Policy(),
        k=kx,
    )
    return policy_data.functions


class TestTheConsumerFunctionsRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = gs.jump_model()
        kx = gs.Exit(m)
        nodes = [float(z) for z in m.z_nodes]
        # every node a redshift row, serial = its place in the grid, plus one
        cls.z = {
            z: redshift(store_id=i + 1, z=z, is_source=True, is_response=True)
            for i, z in enumerate(nodes)
        }
        z_R = min(nodes, key=lambda z: abs(gs.x_of(m, z) - X_RESPONSE))
        candidates = [z for z in nodes if X_SOURCE_LO <= gs.x_of(m, z) <= X_SOURCE_HI]
        sources = candidates[::N_SOURCE_STRIDE]
        cls.model, cls.kx, cls.nodes, cls.z_R, cls.sources = m, kx, nodes, z_R, sources

        # the producer's objects, as main.py constructs them (pure WKB) and as the stand-in's
        # prepare_G runs them, with redshifts whose serials are the store's rows
        cls.objs = []
        for z_s in sources:
            samples = [cls.z[z] for z in nodes if z_R <= z < z_s]
            obj = GkWKBIntegration(
                payload=None,
                solver_labels=gs.Labels(),
                model=gs.Proxy(m, 1),
                k=kx,
                z_source=cls.z[z_s],
                numeric_serial=None,
                z_init=None,
                G_init=0.0,
                Gprime_init=1.0,
                z_sample=redshift_array(samples),
                label=f"p23-functions-{cls.z[z_s].store_id}",
                tags=[],
            )
            proxy = obj._model_proxy
            obj._compute_ref = (
                lambda proxy=proxy, z_s=z_s, obj=obj: gs.GK_MODULE.Gk_WKB_payload(
                    proxy, kx, z_s, 0.0, 1.0, obj._z_sample
                )
            )
            with mock.patch.object(gs.GK_MODULE, "ray", gs.FakeRay):
                assert obj.store() is True
            cls.objs.append(obj)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.url = f"sqlite:///{Path(self._tmp.name) / 'gk-functions.sqlite'}"
        self.s = wkb_keys.Store(self.url)
        self.addCleanup(lambda: self.s.close())
        s = self.s
        s.insert("version", serial=1, label="test_gk_wkb_exact_phase_store")
        for z in self.z.values():
            s.insert("redshift", serial=z.store_id, z=z.z, source=True, response=True)
        s.insert("IntegrationSolver", serial=1, label="solver", stepping=0)
        s.insert("wavenumber", serial=1, k_inv_Mpc=self.kx.k.k_inv_Mpc)
        s.insert(
            "BackgroundModel",
            serial=1,
            cosmology_type=1,
            cosmology_serial=1,
            tau_gauss_order=4,
            cs_tau_gauss_order=4,
            friction_F_gauss_order=4,
            solver_serial=1,
            z_init_serial=1,
            z_samples=0,
            source_grid_digest="fixture",
            source_grid_construction="fixture",
            validated=True,
        )
        s.insert(
            "wavenumber_exit_time",
            serial=self.kx.store_id,
            wavenumber_serial=1,
            cosmology_type=1,
            cosmology_serial=1,
            atol_serial=1,
            rtol_serial=2,
            z_exit=self.kx.z_exit,
        )
        s.conn.commit()

    def reopen(self):
        self.s.close()
        self.s = wkb_keys.Store(self.url)

    def _payload(self, **extra):
        return {"model": gs.Proxy(self.model, 1), "k": self.kx, **extra}

    def test_the_functions_are_identical_through_the_store(self):
        m, kx, z_R = self.model, self.kx, self.z_R
        self.assertGreaterEqual(len(self.objs), 8)
        self.assertGreater(max(len(o.pieces) for o in self.objs), 2)
        self.assertGreater(len({o.values[-1].piece_index for o in self.objs}), 1)

        # write every object through the factory, pieces included
        table = self.s.tables["GkWKBIntegration"]
        for obj in self.objs:
            sqla_GkWKBIntegration_factory.store(
                obj,
                self.s.conn,
                table,
                self.s.inserters["GkWKBIntegration"],
                self.s.tables,
                self.s.inserters,
            )
            self.assertTrue(
                sqla_GkWKBIntegration_factory.validate(
                    obj, self.s.conn, table, self.s.tables
                )
            )
        self.s.conn.commit()
        self.reopen()

        # read back by build(), one per source
        back = []
        for obj in self.objs:
            b = sqla_GkWKBIntegration_factory.build(
                self._payload(
                    solver_labels={},
                    z_source=self.z[obj.z_source.z],
                    z_sample=None,
                    tags=[],
                    numeric_serial=GkWKBIntegration.PURE_WKB,
                ),
                self.s.conn,
                self.s.tables["GkWKBIntegration"],
                self.s.inserters["GkWKBIntegration"],
                self.s.tables,
                self.s.inserters,
            )
            self.assertTrue(b.available)
            self.assertEqual(len(b.pieces), len(obj.pieces))
            back.append(b)

        # the GkSource path: read_batch's values at z_R, assembled, written and read back
        values = sqla_GkWKBValue_factory.read_batch(
            self._payload(z=self.z[z_R], numeric_serial=GkWKBIntegration.PURE_WKB),
            self.s.conn,
            self.s.tables["GkWKBValue"],
            self.s.tables,
        )
        WKB_data = {v._z_source.store_id: v for v in values}
        self.assertEqual(len(WKB_data), len(self.objs))
        z_sample = redshift_array(
            sorted((self.z[z] for z in self.sources), key=lambda z: -z.z)
        )
        with contextlib.redirect_stdout(io.StringIO()):
            out = assemble_GkSource_values._function(
                kx, self.z[z_R], z_sample, {}, WKB_data
            )
        source = GkSource(
            payload=None,
            model=gs.Proxy(m, 1),
            k=kx,
            z_response=self.z[z_R],
            z_sample=z_sample,
            tags=[],
            parents=out["parents"],
        )
        source._values = out["values"]
        source._numeric_smallest_z = out["numeric_smallest_z"]
        source._primary_WKB_largest_z = out["primary_WKB_largest_z"]
        source._assembled_parents = out["parents"]
        table = self.s.tables["GkSource"]
        sqla_GkSource_factory.store(
            source,
            self.s.conn,
            table,
            self.s.inserters["GkSource"],
            self.s.tables,
            self.s.inserters,
        )
        self.assertTrue(
            sqla_GkSource_factory.validate(source, self.s.conn, table, self.s.tables)
        )
        self.s.conn.commit()
        self.reopen()
        source_back = sqla_GkSource_factory.build(
            self._payload(
                z_response=self.z[z_R],
                z_sample=z_sample,
                tags=[],
                parents=out["parents"],
            ),
            self.s.conn,
            self.s.tables["GkSource"],
            self.s.inserters["GkSource"],
            self.s.tables,
            self.s.inserters,
        )
        self.assertTrue(source_back.available)

        with contextlib.redirect_stdout(io.StringIO()):
            f_mem, _ = gs.g_functions(m, self.objs, z_R, kx)
            f_back, _ = gs.g_functions(m, back, z_R, kx)
            f_source = _policy_functions(source_back, kx)
        self.assertIsNotNone(f_mem.WKB_Gk)
        self.assertGreater(len(f_mem.break_points), 0)

        zs = sorted(self.sources)
        points = zs + [gs.log_mid(a, b) for a, b in zip(zs, zs[1:])]
        readings = 0
        mismatches = []
        for label, f in (("build()", f_back), ("GkSource", f_source)):
            self.assertEqual(f.break_points, f_mem.break_points, label)
            self.assertEqual(f.WKB_region, f_mem.WKB_region, label)
            for z in points:
                for name, a, b in (
                    ("WKB_Gk", f_mem.WKB_Gk(z), f.WKB_Gk(z)),
                    ("sin_amplitude", f_mem.sin_amplitude(z), f.sin_amplitude(z)),
                    (
                        "theta_mod_2pi",
                        f_mem.phase.theta_mod_2pi(z),
                        f.phase.theta_mod_2pi(z),
                    ),
                    ("theta_deriv", f_mem.phase.theta_deriv(z), f.phase.theta_deriv(z)),
                ):
                    _same_hex(mismatches, f"{label} {name}({z!r})", a, b)
                    readings += 1
        print(
            f"\n[functions round trip] {len(self.objs)} sources on the jump stand-in "
            f"({sorted({len(o.pieces) for o in self.objs})} pieces), z_R at x="
            f"{gs.x_of(m, z_R):.4g}: {readings} float.hex readings over {len(points)} points, "
            f"{len(mismatches)} differ; break points {len(f_mem.break_points)}"
        )
        self.assertEqual(mismatches, [], mismatches[:5])


if __name__ == "__main__":
    unittest.main()
