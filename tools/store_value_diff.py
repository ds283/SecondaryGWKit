"""
Compare the **values** of two closed stores, row by row, matched by physical identity
(``prompts/levin-phase-floor`` prompt 05 §3A; ``CLAUDE.md``, campaign conventions rule 7).

    PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff A.sqlite B.sqlite
        [--json | --json-summary] [--classes NAME ...] [--max-rows N] [--no-volatile]
    PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --read STORE.sqlite --out READING
    PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --compare READING_A READING_B
        [--pair SPEC ...] [--json | --json-summary] [--classes NAME ...] [--max-rows N]
        [--no-volatile]

**Why.** A store fingerprint (``datastorekit.store_fingerprint``) certifies what a store holds --
identities, tags, value-row counts -- and never a computed value. A change to how values are
computed is certified by a rehearsal pair, one before and one after, compared by this tool: every
value outside the classes the change is meant to touch must be bit-identical, and the differences
inside them are what it reports.

**Identity, never serials.** Each store is read as ``datastorekit.store_inventory.read_inventory``
reads it -- ``open_read_only`` (every file ``mode=ro``, no Ray), the classes in
``inventory_classes`` order, each through its factory's ``inventory_spec`` with ``read_records`` --
and the serial of every row is mapped to the identity the inventory gives it: its record's key and
tag set (``Record.identity``), in which every reference to another row is that row's own reference
digest. Two stores' rows are matched by that identity alone. A serial is never compared and never
used to match. This is the inventory's public reading, driven here so that each row's serial can
be kept beside its identity; nothing in ``datastorekit`` is changed or patched.

**What is compared, per class** (every class of the inventory, or those named by ``--classes``):

- **the row's own columns**, all of them except ``serial``, ``timestamp`` and the columns that name
  another row. A column naming a row that is one of the class's key parents is already compared
  through the key. Any other column naming a row (a foreign key outside the key, such as
  ``z_min_serial`` or ``solver_serial``) is compared through the identity of the row it names: its
  reference digest, never its serial;
- **every row of each value table** of the class (``InventorySpec.values`` and ``extra_values``),
  matched by its parent's identity and by the identity of every other row it names (a value row's
  redshift, for example), and by the columns its factory declares as its ordinals
  (``VALUE_ORDINAL_COLUMNS``: a ``TkWKBPiece``'s ``piece_index``, since handover prompt 22, and a
  ``GkWKBPiece``'s, since prompt 23). Its other columns are compared as a row's are.

**Volatile columns are reported apart** (``[05-store-value-diff-compares-volatile-columns]``). A
factory may declare columns of its table whose values depend on when or where a row was computed,
not on what was computed: ``VOLATILE_COLUMNS`` (a wall-clock timing, a label holding
``datetime.now()``, ``GkSource.parents_digest``, a hash of serials) and ``VOLATILE_JSON_KEYS``
(a key of a JSON column, matched by its last component, such as ``compute_time`` at any depth of
a ``metadata``). Their differences are counted per column under ``volatile``, and a row that
differs only there is identical (``volatile_only`` counts them), so two builds of the same code are
value-identical. ``--no-volatile`` compares them as computed values. The declarations are this
tree's, in both modes; the report lists them (``volatile_declared``).

A replicated class, and a replicated value table, is compared on its lowest-serial shard, which is
the shard whose records the inventory reports for it (the inventory names any divergence between
shards as a problem; ``store fingerprint`` reports it).

**How values are compared.** Floats bit for bit, by ``float.hex``: ``NaN`` equals ``NaN``, ``+inf``
equals ``+inf``, ``0.0`` differs from ``-0.0``. A string that holds a JSON object or array in both
stores (the ``metadata`` columns) is compared as JSON: parsed, objects compared key by key whatever
their order, arrays index by index, leaves as above. Anything else by ``==``.

**What cannot be matched is said, by name, and never compared by serial instead.** A row is
unmatchable when it is not a record (a parent that does not resolve, an empty parent set), or when
two rows of its class in one store share an identity; a value row when its parent is not a record,
when a row it names does not resolve, or when two value rows in one store share a match key. A
column that looks like a reference (``*_serial``) but declares no target cannot be compared by
identity, and is named. A table that is neither a class of the inventory nor one of their value,
tag or member tables is named as not compared. Each makes the result "not value-identical".

**What it reports.** Per class: rows identical, rows that differ, rows only in one store, rows that
cannot be matched; per differing column the count and, for floats, the largest ``|Δ|`` and
``|Δ|/|a|`` (``a`` the first store's value); for a JSON column, the keys that differ; the same for
each value table. Then the differing rows, each by its identity (its reference digest and its key
resolved to physical values), with each differing column's two values and ``Δ``. Text for a person
by default (at most ``--max-rows`` rows per class); with ``--json``, the whole of it as JSON; with
``--json-summary``, the JSON with each table's lists of rows cut to ``--max-rows`` and every count
kept (``[24-store-value-diffs-json-report-writes-every-differing-value-row]``: the whole report of
prompt 24's QCD pair was 2.3 GB). Each table carries ``n_only_in_a``, ``n_only_in_b`` and
``n_unmatched`` beside its lists.

**A column one store's files do not hold** (``prompts/levin-phase-floor`` prompt 06 §1.5). The
code declares the tables this tool reads; a store written by an earlier commit can lack a column the
code has since added (06's ``theta_residual``), and ``open_read_only`` refuses such a store whole.
When that is the only way a store differs from the declared tables -- declared columns its files
lack, and nothing else -- it is read without those columns, and each is reported, per table, as
present in one store only. Every other column is compared as before. Any other schema difference
(a table absent or undeclared, a column the code does not declare) is still a refusal, exit 2. A
column present in one store only makes the result "not value-identical".

**Two trees whose schemas differ: readings** (handover prompt 24 §0.1 item 2, §1.4). No tree reads
another's schema, and an old store is read at its own SHA. So ``--read STORE --out READING``, run
at the tree that wrote the store, writes its *reading*:
- what the two-store mode reads, as JSON lines: every class's records and their reference digests;
- the resolved members of each parent set;
- every row's compared values, and every value row by its parent's digest, the digests of the rows
  it names and its ordinals.

Its properties:
- **It is gzip-compressed** if READING ends in ``.gz``.
- **It is canonical.** Floats are written by ``float.hex``, the lines are sorted, and there are no
  serials and no gzip timestamp. The same store gives the same bytes, and two stores with the same
  rows differ only in the header line, which names the store.
- **It needs nothing beyond what the reading names.** This module imports only ``datastorekit``'s
  public functions, so it runs unchanged at a tree as old as ``261f53eb0``.

``--compare READING_A READING_B`` compares two readings as the two-store mode compares two stores,
with the same report, ``--json`` and exit status. A class or value table held by one reading only
is reported as such (``class_only_in``, ``table_only_in``), and its rows as in one reading only.

**Declared pairings** (``--pair``, with ``--compare`` only). Across a replaced identity leaf every
row, and every row that names it, is "only in one store". A spec declares an exact substitution,
applied to reading A:
- ``key:CLASS:A_LEAVES->B_LEAVES`` replaces key leaves that one reading has and the other has not.
  Either side may be empty, so a column can be dropped or added. The replaced columns are then
  compared through the identity, not as columns;
- ``row:CLASS:A_LEAVES->B_LEAVES`` makes every reference to A's one row with those leaves a
  reference to B's one row with its leaves, such as a solver row by another. The two rows keep
  their own identities.

LEAVES is ``column=value,…``. Each value is parsed by its column's kind in its own reading, a float
by ``float()``.

How a substitution is made:
- **Bottom-up.** Every reference digest is recomputed in A's class order through the public
  ``reference_digest`` and ``canonical_json``, so a substitution reaches every descendant: key
  parents, parent-set members, other reference columns and the rows a value row names.
- **A check first.** Both readings' digests are recomputed with no substitution, and must equal
  the stored ones.

What is refused, and what is reported:
- **Refused, exit 2.** A spec that pairs no row, a row spec that does not name exactly one row on
  each side, a column that is not a leaf where the spec says it is, or a key spec on a column both
  readings have.
- **Collisions.** Records of A that collide on one identity after the substitution are named
  (``pairings``' ``collisions``), their rows cannot be matched, and the result is not
  value-identical.
- **The report.** Each spec is listed with the classes it touched and the rows and value rows it
  paired. Nothing is ever matched fuzzily.

**Exit status.** 0 when the stores are value-identical in every class compared; 1 otherwise,
including when anything could not be matched. 2 for a usage error or a store that cannot be opened,
and with ``--read`` or ``--compare`` for a reading that exists already or cannot be read, or for a
``--pair`` refused as above.
"""

import argparse
import gzip
import json
import re
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import sqlalchemy as sqla

from datastorekit.SQL.schema import StoreSchemaMismatch
from datastorekit.contract import TAG_TABLE
from datastorekit.store_reader import open_read_only
from datastorekit.store_inventory import (
    ShardContext,
    canonical_json,
    inventory_classes,
    inventory_specs,
    read_records,
    reference_digest,
)

# the columns of a row that are never compared: its own serial and its write time
_NOT_COMPARED = ("serial", "timestamp")

# the default number of differing rows printed per class (all are in --json)
DEFAULT_MAX_ROWS = 20


# ---------------------------------------------------------------------------------------------
# reading one store
# ---------------------------------------------------------------------------------------------


@dataclass
class _Row:
    """One row or value row, by its match key: where it is (for a message only) and its values."""

    shard: int
    serial: int
    values: Dict[str, Any]


@dataclass
class _TableRead:
    """A class's rows, or one of its value tables' rows, read from one store."""

    # match key -> the rows that have it (more than one is a duplicate, and unmatchable)
    rows: Dict[Any, List[_Row]] = field(default_factory=dict)
    # rows that could not be given a match key, each with the reason
    unmatched: List[str] = field(default_factory=list)
    # the columns compared, as this store holds them (a column its files lack is not among them)
    columns: Tuple[str, ...] = ()


@dataclass
class _ClassRead:
    name: str
    replicated: bool
    rows: _TableRead
    # value table -> its rows, keyed by (parent identity, ((column, class, identity) of each row
    # it names, ...))
    values: Dict[str, _TableRead]
    # columns that look like references but cannot be resolved to an identity, by table
    unresolvable_columns: Dict[str, List[str]]
    # identity -> (reference digest, key) for each record, for display
    records: Dict[str, Tuple[str, Mapping[str, Any]]]


@dataclass
class _StoreRead:
    primary: Path
    classes: Dict[str, _ClassRead]
    # (class, reference digest) -> (key, tags), for resolving a key for display
    by_digest: Dict[Tuple[str, str], Tuple[Mapping[str, Any], Tuple[str, ...]]]
    # class -> its parent fields' classes (None for a polymorphic one) and type maps
    parents: Dict[str, Dict[str, Any]]
    # tables that no class accounts for, never compared
    not_compared: List[str]
    # class -> {leaf column -> True if it is a Float column}
    float_leaves: Dict[str, Dict[str, bool]]
    # table -> the declared columns this store's files do not hold, read without them (prompt 06)
    absent_columns: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    # what a reading needs beside the above to recompute identities under a --pair substitution
    # (handover prompt 24): the inventory's class order; per class, whether it is tagged, its
    # parent sets' member fields with the class each names, in the spec's order, the resolved
    # members of each set digest, and each leaf's kind ("float", "integer", "boolean", "string")
    order: Tuple[str, ...] = ()
    tagged: Dict[str, bool] = field(default_factory=dict)
    parent_sets: Dict[str, Dict[str, Tuple[Tuple[str, str], ...]]] = field(
        default_factory=dict
    )
    members: Dict[str, Dict[str, Dict[str, Tuple[Tuple[Optional[str], ...], ...]]]] = (
        field(default_factory=dict)
    )
    leaf_kinds: Dict[str, Dict[str, str]] = field(default_factory=dict)


def _reference_columns(
    table: sqla.Table, exclude: Set[str]
) -> Tuple[Dict[str, str], List[str]]:
    """
    ``(resolvable, unresolvable)``: the columns of ``table`` outside ``exclude`` that name another
    row. A foreign key names its target table; a column called ``*_serial`` with no foreign key
    names a row this tool cannot identify.
    """
    resolvable: Dict[str, str] = {}
    unresolvable: List[str] = []
    for column in table.columns:
        if column.name in exclude or column.name in _NOT_COMPARED:
            continue
        targets = sorted({fk.column.table.name for fk in column.foreign_keys})
        if len(targets) == 1:
            resolvable[column.name] = targets[0]
        elif len(targets) > 1 or column.name.endswith("_serial"):
            unresolvable.append(column.name)
    return resolvable, unresolvable


def _identity_of(
    target: str,
    serial: Optional[int],
    shard: int,
    digests: Mapping[int, Mapping[str, Mapping[int, str]]],
    all_digests: Mapping[str, Mapping[int, str]],
) -> Tuple[bool, Optional[str]]:
    """``(resolved, reference digest)`` of row ``serial`` of ``target``: on this shard first, then
    on every shard (a row a sharded class names may be on another shard). ``None`` stays ``None``.
    """
    if serial is None:
        return True, None
    found = digests.get(shard, {}).get(target, {}).get(serial)
    if found is None:
        found = all_digests.get(target, {}).get(serial)
    return found is not None, found


class _WithoutColumns:
    """
    A factory whose table omits the declared columns a store's files do not hold, so that
    ``open_read_only`` can read that store; every other attribute is the factory's own.
    """

    def __init__(self, factory, absent: Set[str]):
        self._factory = factory
        self._absent = set(absent)

    def register(self):
        declared = self._factory.register()
        if declared is None:
            return None
        out = dict(declared)
        out["columns"] = [c for c in declared["columns"] if c.name not in self._absent]
        return out

    def __getattr__(self, name):
        return getattr(self._factory, name)


def _without_columns(
    factories: Mapping[str, Any], absent: Mapping[str, Set[str]]
) -> Dict[str, Any]:
    return {
        name: (_WithoutColumns(f, absent[name]) if name in absent else f)
        for name, f in factories.items()
    }


def _absent_columns(primary, factories: Mapping[str, Any]) -> Dict[str, Set[str]]:
    """
    The declared columns ``primary``'s files lack, by table, when that is the only way they differ
    from the declared tables; ``{}`` when they hold exactly the declared tables. Any other
    difference is ``open_read_only``'s refusal, re-raised as it was raised. The store is opened
    read-only and closed again, once per table found short.
    """
    absent: Dict[str, Set[str]] = {}
    while True:
        try:
            with open_read_only(primary, _without_columns(factories, absent)):
                return absent
        except StoreSchemaMismatch as e:
            d = e.differences
            if (
                len(d.absent_tables) > 0
                or len(d.extra_tables) > 0
                or len(d.extra_columns) > 0
                or len(d.absent_columns) == 0
                or any(table not in factories for table in d.absent_columns)
            ):
                raise
            grew = False
            for table, columns in d.absent_columns.items():
                before = len(absent.get(table, ()))
                absent.setdefault(table, set()).update(columns)
                grew = grew or len(absent[table]) > before
            if not grew:
                raise


def read_store(
    primary, factories: Mapping[str, Any], classes: Optional[Sequence[str]] = None
) -> _StoreRead:
    """
    Read the closed store ``primary``, read-only and with no Ray, into rows matched by identity.
    Every class of the inventory is read for its identities (a child names its parents by them);
    the values of ``classes`` (all, by default) are kept for comparison.
    """
    # a store written before a column was added is read without it (module docstring)
    absent = _absent_columns(primary, factories)
    factories = _without_columns(factories, absent)

    names = inventory_classes(factories)
    specs = inventory_specs(factories)
    wanted = set(names if classes is None else classes)

    # a value table whose rows under one parent are told apart by a column of their own (an
    # ordinal) rather than by a row they name declares it on its factory, VALUE_ORDINAL_COLUMNS
    # (handover prompt 22's TkWKBPiece and prompt 23's GkWKBPiece, by piece_index)
    ordinals = {
        table: tuple(getattr(f, "VALUE_ORDINAL_COLUMNS", ()))
        for table, f in factories.items()
    }

    with open_read_only(primary, factories) as store:
        replicated = set(store.replicated_tables)
        shard_serials = [shard.serial for shard in store.shards]
        lowest = min(shard_serials)
        conns = {}
        try:
            for shard in store.shards:
                conns[shard.serial] = shard.engine.connect()

            keys: Dict[int, Dict[str, Dict[int, Mapping[str, Any]]]] = {
                s: {} for s in shard_serials
            }
            digests: Dict[int, Dict[str, Dict[int, str]]] = {
                s: {} for s in shard_serials
            }
            all_digests: Dict[str, Dict[int, str]] = {}
            # shard -> class -> serial -> identity (Record.identity), for every class
            identities: Dict[int, Dict[str, Dict[int, str]]] = {
                s: {} for s in shard_serials
            }
            by_digest: Dict[
                Tuple[str, str], Tuple[Mapping[str, Any], Tuple[str, ...]]
            ] = {}
            parents_of: Dict[str, Dict[str, Any]] = {}
            float_leaves: Dict[str, Dict[str, bool]] = {}
            tagged_of: Dict[str, bool] = {}
            parent_sets_of: Dict[str, Dict[str, Tuple[Tuple[str, str], ...]]] = {}
            members_of: Dict[
                str, Dict[str, Dict[str, Tuple[Tuple[Optional[str], ...], ...]]]
            ] = {}
            leaf_kinds: Dict[str, Dict[str, str]] = {}
            out: Dict[str, _ClassRead] = {}

            # the inventory's reading, in its order (read_inventory's driver, with the serials kept)
            for name in names:
                spec = specs[name]
                keywords = spec.keywords()
                tagged = spec.tags is not None
                records_by_identity: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
                for shard in store.shards:
                    context = ShardContext(
                        shard=shard.serial,
                        keys=keys[shard.serial],
                        digests=digests[shard.serial],
                        all_digests=all_digests,
                    )
                    read = read_records(
                        conns[shard.serial],
                        shard.tables[name],
                        shard.tables,
                        context,
                        **keywords,
                    )
                    keys[shard.serial][name] = {s: r.key for s, r, _ in read.rows}
                    digests[shard.serial][name] = {
                        s: reference_digest(r.key, r.tags, tagged)
                        for s, r, _ in read.rows
                    }
                    identities[shard.serial][name] = {
                        s: r.identity() for s, r, _ in read.rows
                    }
                    for s, r, _ in read.rows:
                        d = reference_digest(r.key, r.tags, tagged)
                        by_digest[(name, d)] = (r.key, tuple(r.tags))
                        records_by_identity[r.identity()] = (d, r.key)
                    for f, sets in read.members.items():
                        members_of.setdefault(name, {}).setdefault(f, {}).update(sets)
                merged: Dict[int, str] = {}
                ambiguous = set()
                for s in shard_serials:
                    for serial, d in digests[s][name].items():
                        if serial in merged and merged[serial] != d:
                            ambiguous.add(serial)
                        merged.setdefault(serial, d)
                all_digests[name] = {
                    s: d for s, d in merged.items() if s not in ambiguous
                }

                parents_of[name] = {
                    f: (p.of, p.type_column, dict(p.types) if p.types else None)
                    for f, p in spec.parents.items()
                }
                table = store.tables[name]
                float_leaves[name] = {
                    leaf: isinstance(table.c[leaf].type, sqla.Float)
                    for leaf in spec.leaves
                }
                tagged_of[name] = tagged
                parent_sets_of[name] = {
                    f: tuple((m, p.of) for m, p in ps.members.items())
                    for f, ps in spec.parent_sets.items()
                }
                leaf_kinds[name] = {
                    leaf: _leaf_kind(table.c[leaf].type) for leaf in spec.leaves
                }

                if name not in wanted:
                    continue
                out[name] = _read_class(
                    name,
                    spec,
                    store,
                    conns,
                    replicated,
                    lowest,
                    identities,
                    digests,
                    all_digests,
                    records_by_identity,
                    ordinals,
                )

            not_compared = _tables_not_accounted_for(store.tables, specs)
        finally:
            for conn in conns.values():
                conn.close()

        return _StoreRead(
            primary=store.primary,
            classes=out,
            by_digest=by_digest,
            parents=parents_of,
            not_compared=not_compared,
            float_leaves=float_leaves,
            absent_columns={t: tuple(sorted(c)) for t, c in absent.items()},
            order=tuple(names),
            tagged=tagged_of,
            parent_sets=parent_sets_of,
            members=members_of,
            leaf_kinds=leaf_kinds,
        )


def _leaf_kind(kind) -> str:
    """A leaf column's kind, as a --pair spec's values are parsed for it."""
    if isinstance(kind, sqla.Boolean):
        return "boolean"
    if isinstance(kind, sqla.Integer):
        return "integer"
    if isinstance(kind, sqla.Float):
        return "float"
    if isinstance(kind, sqla.String):
        return "string"
    return "other"


def _tables_not_accounted_for(tables: Mapping[str, sqla.Table], specs) -> List[str]:
    """Tables that are neither a class of the inventory nor one of its value, tag or member tables."""
    accounted = set(specs) | {TAG_TABLE}
    for spec in specs.values():
        if spec.values is not None:
            accounted.add(spec.values[0])
        accounted.update(spec.extra_values)
        if spec.tags is not None:
            accounted.add(spec.tags[0])
        for ps in spec.parent_sets.values():
            accounted.add(ps.table)
    return sorted(t for t in tables if t not in accounted)


def _read_class(
    name,
    spec,
    store,
    conns,
    replicated,
    lowest,
    identities,
    digests,
    all_digests,
    records_by_identity,
    ordinals: Optional[Mapping[str, Tuple[str, ...]]] = None,
) -> _ClassRead:
    table = store.tables[name]
    shards = [s for s in store.shards if name not in replicated or s.serial == lowest]

    # the row's own columns: everything but serial, timestamp and the key's parent references;
    # any other column naming a row is compared through that row's identity
    parent_columns = {p.column for p in spec.parents.values()}
    refs, unresolvable = _reference_columns(table, parent_columns)
    unresolvable_columns: Dict[str, List[str]] = {}
    if len(unresolvable) > 0:
        unresolvable_columns[name] = unresolvable
    compared = [
        c.name
        for c in table.columns
        if c.name not in _NOT_COMPARED
        and c.name not in parent_columns
        and c.name not in unresolvable
    ]

    rows = _TableRead(columns=tuple(compared))
    for shard in shards:
        serial_identity = identities[shard.serial][name]
        for row in conns[shard.serial].execute(
            sqla.select(*[shard.tables[name].c[c] for c in ["serial"] + compared])
        ):
            mapping = row._mapping
            identity = serial_identity.get(mapping["serial"])
            if identity is None:
                rows.unmatched.append(
                    f"shard #{shard.serial} serial {mapping['serial']}: not a record of the "
                    f"inventory (a parent that does not resolve, or an empty parent set)"
                )
                continue
            values, problem = _resolve_values(
                mapping, compared, refs, shard.serial, digests, all_digests
            )
            if problem is not None:
                rows.unmatched.append(
                    f"shard #{shard.serial} serial {mapping['serial']}: {problem}"
                )
                continue
            rows.rows.setdefault(identity, []).append(
                _Row(shard.serial, mapping["serial"], values)
            )

    value_tables: Dict[str, str] = {}
    if spec.values is not None:
        value_tables[spec.values[0]] = spec.values[1]
    value_tables.update(spec.extra_values)

    values_read: Dict[str, _TableRead] = {}
    for value_table, parent_column in sorted(value_tables.items()):
        vt = store.tables[value_table]
        v_refs, v_unresolvable = _reference_columns(vt, {parent_column})
        if len(v_unresolvable) > 0:
            unresolvable_columns[value_table] = v_unresolvable
        ref_names = sorted(v_refs)
        v_ordinals = list((ordinals or {}).get(value_table, ()))
        v_compared = [
            c.name
            for c in vt.columns
            if c.name not in _NOT_COMPARED
            and c.name != parent_column
            and c.name not in v_refs
            and c.name not in v_unresolvable
            and c.name not in v_ordinals
        ]
        v_shards = [
            s
            for s in store.shards
            if value_table not in replicated or s.serial == lowest
        ]
        read = _TableRead(columns=tuple(v_compared))
        for shard in v_shards:
            serial_identity = identities[shard.serial][name]
            columns = ["serial", parent_column] + ref_names + v_ordinals + v_compared
            for row in conns[shard.serial].execute(
                sqla.select(*[shard.tables[value_table].c[c] for c in columns])
            ):
                mapping = row._mapping
                parent = serial_identity.get(mapping[parent_column])
                where = f"shard #{shard.serial} serial {mapping['serial']}"
                if parent is None:
                    read.unmatched.append(
                        f"{where}: its {name} row (serial {mapping[parent_column]}) is not a "
                        f"record of the inventory on this shard"
                    )
                    continue
                named = []
                problem = None
                for column in ref_names:
                    ok, identity = _identity_of(
                        v_refs[column],
                        mapping[column],
                        shard.serial,
                        digests,
                        all_digests,
                    )
                    if not ok:
                        problem = (
                            f"{where}: {column} names {v_refs[column]} serial "
                            f"{mapping[column]}, which does not resolve to an identity"
                        )
                        break
                    named.append((column, v_refs[column], identity))
                if problem is not None:
                    read.unmatched.append(problem)
                    continue
                key = (
                    (parent, tuple(named))
                    if len(v_ordinals) == 0
                    else (
                        parent,
                        tuple(named),
                        tuple((c, mapping[c]) for c in v_ordinals),
                    )
                )
                read.rows.setdefault(key, []).append(
                    _Row(
                        shard.serial,
                        mapping["serial"],
                        {c: mapping[c] for c in v_compared},
                    )
                )
        values_read[value_table] = read

    return _ClassRead(
        name=name,
        replicated=name in replicated,
        rows=rows,
        values=values_read,
        unresolvable_columns=unresolvable_columns,
        records=records_by_identity,
    )


def _resolve_values(mapping, compared, refs, shard, digests, all_digests):
    """A row's compared values, with each non-key reference replaced by the named row's identity."""
    values: Dict[str, Any] = {}
    for column in compared:
        value = mapping[column]
        if column in refs:
            ok, identity = _identity_of(
                refs[column], value, shard, digests, all_digests
            )
            if not ok:
                return None, (
                    f"{column} names {refs[column]} serial {value}, which does not resolve to "
                    f"an identity"
                )
            value = _Reference(refs[column], identity)
        values[column] = value
    return values, None


@dataclass(frozen=True)
class _Reference:
    """A non-key column naming a row, by the named row's identity (its reference digest)."""

    target: str
    digest: Optional[str]


# ---------------------------------------------------------------------------------------------
# comparing values
# ---------------------------------------------------------------------------------------------

_NOT_JSON = object()


def _as_json(value: Any) -> Any:
    """``value`` parsed, if it is a string holding a JSON object or array; else ``_NOT_JSON``."""
    if not isinstance(value, str):
        return _NOT_JSON
    text = value.strip()
    if not text or text[0] not in "{[":
        return _NOT_JSON
    try:
        parsed = json.loads(text)
    except ValueError:
        return _NOT_JSON
    return parsed if isinstance(parsed, (dict, list)) else _NOT_JSON


def _leaf_equal(a: Any, b: Any) -> bool:
    """Floats bit for bit (``float.hex``), with an integer compared as the float it equals; else
    ``==`` and the same kind (so that ``True`` and ``1`` differ)."""
    a_float = isinstance(a, float)
    b_float = isinstance(b, float)
    if a_float or b_float:
        numeric = (int, float)
        if not (
            isinstance(a, numeric)
            and isinstance(b, numeric)
            and not isinstance(a, bool)
            and not isinstance(b, bool)
        ):
            return False
        return float.hex(float(a)) == float.hex(float(b))
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _json_differences(a: Any, b: Any, path: str = "") -> List[str]:
    """The keys (dotted paths, ``[i]`` for an array index) at which two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for key in sorted(set(a) | set(b)):
            sub = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                out.append(sub)
            else:
                out.extend(_json_differences(a[key], b[key], sub))
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = []
        for i in range(max(len(a), len(b))):
            sub = f"{path}[{i}]"
            if i >= len(a) or i >= len(b):
                out.append(sub)
            else:
                out.extend(_json_differences(a[i], b[i], sub))
        return out
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return [path or "(top)"]
    return [] if _leaf_equal(a, b) else [path or "(top)"]


def _json_safe_float(x: float) -> Any:
    """A float for the JSON report: itself when finite, else its name."""
    if math.isfinite(x):
        return x
    return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")


def compare_values(a: Any, b: Any) -> Optional[Dict[str, Any]]:
    """
    ``None`` when ``a`` and ``b`` are the same value under this tool's rules (module docstring);
    otherwise a description of the difference: ``kind`` (``float``, ``json``, ``reference`` or
    ``value``), and for a float ``a``, ``b`` (as ``float.hex`` and as numbers), ``delta = b - a``
    and ``rel = |delta|/|a|``; for JSON the ``keys`` that differ.
    """
    if isinstance(a, _Reference) or isinstance(b, _Reference):
        if a == b:
            return None
        return {
            "kind": "reference",
            "a": None if not isinstance(a, _Reference) else a.digest,
            "b": None if not isinstance(b, _Reference) else b.digest,
        }

    ja = _as_json(a)
    jb = _as_json(b)
    if ja is not _NOT_JSON and jb is not _NOT_JSON:
        keys = _json_differences(ja, jb)
        if len(keys) == 0:
            return None
        return {"kind": "json", "keys": keys}

    if _leaf_equal(a, b):
        return None

    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
        and (isinstance(a, float) or isinstance(b, float))
    ):
        fa = float(a)
        fb = float(b)
        if math.isfinite(fa) and math.isfinite(fb):
            delta = fb - fa
            rel = abs(delta) / abs(fa) if fa != 0.0 else math.inf
        else:
            delta = math.inf
            rel = math.inf
        return {
            "kind": "float",
            "a": float.hex(fa),
            "b": float.hex(fb),
            "a_value": _json_safe_float(fa),
            "b_value": _json_safe_float(fb),
            "delta": _json_safe_float(delta),
            "rel": _json_safe_float(rel),
        }

    return {"kind": "value", "a": _plain(a), "b": _plain(b)}


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return _json_safe_float(value) if isinstance(value, float) else value
    return str(value)


@dataclass
class _ColumnSummary:
    count: int = 0
    max_abs_delta: Optional[float] = None
    max_rel_delta: Optional[float] = None
    json_keys: Dict[str, int] = field(default_factory=dict)

    def add(self, diff: Dict[str, Any]) -> None:
        self.count += 1
        if diff["kind"] == "float":
            d = diff["delta"]
            r = diff["rel"]
            d = math.inf if isinstance(d, str) else abs(d)
            r = math.inf if isinstance(r, str) else r
            self.max_abs_delta = (
                d if self.max_abs_delta is None else max(self.max_abs_delta, d)
            )
            self.max_rel_delta = (
                r if self.max_rel_delta is None else max(self.max_rel_delta, r)
            )
        elif diff["kind"] == "json":
            for key in diff["keys"]:
                self.json_keys[key] = self.json_keys.get(key, 0) + 1

    def as_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"count": self.count}
        if self.max_abs_delta is not None:
            out["max_abs_delta"] = _json_safe_float(self.max_abs_delta)
            out["max_rel_delta"] = _json_safe_float(self.max_rel_delta)
        if len(self.json_keys) > 0:
            out["json_keys"] = dict(sorted(self.json_keys.items()))
        return out


_NO_VOLATILE: Tuple[frozenset, frozenset] = (frozenset(), frozenset())


def volatile_declarations(factories) -> Dict[str, Tuple[frozenset, frozenset]]:
    """
    Each table's volatile columns and volatile JSON keys, as its factory declares them
    (``VOLATILE_COLUMNS``, ``VOLATILE_JSON_KEYS``): values that depend on when or where a row was
    computed and not on what was computed, such as a wall-clock timing or a label holding
    ``datetime.now()`` (``[05-store-value-diff-compares-volatile-columns]``). Keyed by the
    factory's name, which is the class's or value table's name in the report.
    """
    out = {}
    for table, f in factories.items():
        columns = frozenset(getattr(f, "VOLATILE_COLUMNS", ()))
        keys = frozenset(getattr(f, "VOLATILE_JSON_KEYS", ()))
        if len(columns) > 0 or len(keys) > 0:
            out[table] = (columns, keys)
    return out


def _json_leaf(path: str) -> str:
    """The last key of a dotted JSON path, without an array index: ``a.b[2].c`` gives ``c``."""
    leaf = path.rsplit(".", 1)[-1]
    return re.sub(r"(\[\d+\])+$", "", leaf)


def _split_volatile(
    column: str, diff: Dict[str, Any], volatile: Tuple[frozenset, frozenset]
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """A difference split into its computed part and its volatile part; either may be None."""
    columns, keys = volatile
    if column in columns:
        return None, diff
    if diff["kind"] == "json" and len(keys) > 0:
        kept = [k for k in diff["keys"] if _json_leaf(k) not in keys]
        dropped = [k for k in diff["keys"] if _json_leaf(k) in keys]
        return (
            {"kind": "json", "keys": kept} if len(kept) > 0 else None,
            {"kind": "json", "keys": dropped} if len(dropped) > 0 else None,
        )
    return diff, None


def _compare_tables(
    a: _TableRead,
    b: _TableRead,
    describe,
    volatile: Tuple[frozenset, frozenset] = _NO_VOLATILE,
) -> Dict[str, Any]:
    """
    Match two reads of one table by key and compare every matched pair. A difference in a
    ``volatile`` column or JSON key is counted apart (``volatile``, ``volatile_only``) and does not
    make its row differ.
    """
    duplicated = sorted(
        {k for k, v in a.rows.items() if len(v) > 1}
        | {k for k, v in b.rows.items() if len(v) > 1},
        key=repr,
    )
    dup = set(duplicated)
    keys_a = {k for k in a.rows if k not in dup}
    keys_b = {k for k in b.rows if k not in dup}

    # a column one store does not hold is reported as such, and not compared row by row
    columns_a = set(a.columns)
    columns_b = set(b.columns)
    common = sorted(columns_a & columns_b)

    identical = 0
    volatile_only = 0
    columns: Dict[str, _ColumnSummary] = {}
    volatile_columns: Dict[str, _ColumnSummary] = {}
    differing: List[Dict[str, Any]] = []
    for key in sorted(keys_a & keys_b, key=repr):
        va = a.rows[key][0].values
        vb = b.rows[key][0].values
        diffs = {}
        any_volatile = False
        for column in common:
            diff = compare_values(va.get(column), vb.get(column))
            if diff is None:
                continue
            computed, vol = _split_volatile(column, diff, volatile)
            if vol is not None:
                any_volatile = True
                volatile_columns.setdefault(column, _ColumnSummary()).add(vol)
            if computed is not None:
                diffs[column] = computed
                columns.setdefault(column, _ColumnSummary()).add(computed)
        if len(diffs) == 0:
            identical += 1
            if any_volatile:
                volatile_only += 1
        else:
            entry = describe(key)
            entry["columns"] = diffs
            differing.append(entry)

    unmatched = [f"A: {m}" for m in a.unmatched] + [f"B: {m}" for m in b.unmatched]
    for key in duplicated:
        unmatched.append(
            f"{len(a.rows.get(key, []))} row(s) in A and {len(b.rows.get(key, []))} in B "
            f"share one identity: {describe(key)['identity']}"
        )

    only_in_a = [describe(k) for k in sorted(keys_a - keys_b, key=repr)]
    only_in_b = [describe(k) for k in sorted(keys_b - keys_a, key=repr)]
    return {
        "identical": identical,
        "volatile_only": volatile_only,
        "differ": len(differing),
        "n_only_in_a": len(only_in_a),
        "n_only_in_b": len(only_in_b),
        "n_unmatched": len(unmatched),
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "unmatched": unmatched,
        "columns_only_in_a": sorted(columns_a - columns_b),
        "columns_only_in_b": sorted(columns_b - columns_a),
        "columns": {c: s.as_json() for c, s in sorted(columns.items())},
        "volatile": {c: s.as_json() for c, s in sorted(volatile_columns.items())},
        "rows": differing,
    }


# ---------------------------------------------------------------------------------------------
# identities for display
# ---------------------------------------------------------------------------------------------


class _Describer:
    """Resolves a key to physical values, recursively and memoised, from either store."""

    def __init__(self, stores: Sequence[_StoreRead]):
        self._by_digest: Dict[
            Tuple[str, str], Tuple[Mapping[str, Any], Tuple[str, ...]]
        ] = {}
        self._parents: Dict[str, Dict[str, Any]] = {}
        self._floats: Dict[str, Dict[str, bool]] = {}
        for store in stores:
            self._by_digest.update(store.by_digest)
            self._parents.update(store.parents)
            self._floats.update(store.float_leaves)
        self._memo: Dict[Tuple[str, str], Any] = {}

    def key(self, name: str, key: Mapping[str, Any]) -> Dict[str, Any]:
        parents = self._parents.get(name, {})
        floats = self._floats.get(name, {})
        out: Dict[str, Any] = {}
        for f, value in key.items():
            if f in parents:
                of, type_column, types = parents[f]
                if types is not None:
                    of = types.get(key.get(type_column))
                out[f] = self.reference(of, value)
            elif floats.get(f) and isinstance(value, str):
                out[f] = _json_safe_float(float.fromhex(value))
            else:
                out[f] = value
        return out

    def reference(self, of: Optional[str], digest: Optional[str]) -> Any:
        if digest is None or of is None:
            return None
        memo_key = (of, digest)
        if memo_key not in self._memo:
            found = self._by_digest.get(memo_key)
            if found is None:
                self._memo[memo_key] = {"class": of, "digest": digest}
            else:
                key, tags = found
                resolved = {"class": of, **self.key(of, key)}
                if len(tags) > 0:
                    resolved["tags"] = list(tags)
                self._memo[memo_key] = resolved
        return self._memo[memo_key]


def _compact(value: Any, depth: int = 0, max_depth: int = 2) -> str:
    """One line for a person: a resolved key as ``Class(f=v, ...)``, nested to ``max_depth``."""
    if isinstance(value, dict) and "class" in value:
        name = value["class"]
        if depth >= max_depth:
            return f"{name}(...)"
        inner = ", ".join(
            f"{k}={_compact(v, depth + 1, max_depth)}"
            for k, v in value.items()
            if k != "class"
        )
        return f"{name}({inner})"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                f"{k}={_compact(v, depth, max_depth)}" for k, v in value.items()
            )
            + "}"
        )
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_compact(v, depth, max_depth) for v in value) + "]"
    if isinstance(value, str) and len(value) == 64:
        return value[:12] + "..."
    return str(value)


# ---------------------------------------------------------------------------------------------
# the comparison
# ---------------------------------------------------------------------------------------------


def compare_stores(
    primary_a, primary_b, factories: Mapping[str, Any], classes=None, volatile=True
) -> Dict[str, Any]:
    """
    Compare the values of two closed stores, matched by identity. Returns the report as a plain
    (JSON-safe) dict; ``report["identical"]`` is whether they are value-identical in every class
    compared.
    """
    all_names = inventory_classes(factories)
    if classes is not None:
        unknown = [c for c in classes if c not in all_names]
        if len(unknown) > 0:
            raise ValueError(
                f"store_value_diff: {', '.join(unknown)} "
                f"{'is not a class' if len(unknown) == 1 else 'are not classes'} of the "
                f"inventory; the classes are {', '.join(all_names)}"
            )
    names = [n for n in all_names if classes is None or n in classes]

    a = read_store(primary_a, factories, names)
    b = read_store(primary_b, factories, names)
    return _compare_reads(
        a, b, names, volatile_declarations(factories) if volatile else {}
    )


def _empty_class(name: str, replicated: bool) -> _ClassRead:
    """A class one reading does not hold: no rows, no value tables (``--compare`` only)."""
    return _ClassRead(
        name=name,
        replicated=replicated,
        rows=_TableRead(),
        values={},
        unresolvable_columns={},
        records={},
    )


def _compare_reads(
    a: _StoreRead,
    b: _StoreRead,
    names: Sequence[str],
    volatile: Optional[Mapping[str, Tuple[frozenset, frozenset]]] = None,
) -> Dict[str, Any]:
    """
    The comparison of two reads, class by class in ``names``: the two-store mode's, and
    ``--compare``'s on two loaded readings. Only ``--compare`` can meet a class or a value table
    that one side does not hold (the two trees' schemas differ there, handover prompt 24 §0.1
    item 2); its rows are then all in one reading only, and the report says which side holds it
    (``class_only_in`` / ``table_only_in``), keys the two-store mode never writes.
    """
    describer = _Describer([a, b])
    volatile = {} if volatile is None else volatile

    report_classes: Dict[str, Any] = {}
    for name in names:
        only_in = None
        if name not in a.classes:
            only_in = "b"
        elif name not in b.classes:
            only_in = "a"
        ca = a.classes.get(name) or _empty_class(name, b.classes[name].replicated)
        cb = b.classes.get(name) or _empty_class(name, ca.replicated)

        def describe_row(identity, _name=name, _ca=ca, _cb=cb):
            found = _ca.records.get(identity) or _cb.records.get(identity)
            if found is None:
                return {"identity": identity}
            digest, key = found
            return {"identity": digest, "key": describer.key(_name, key)}

        def describe_value(match_key, _describe_row=describe_row):
            parent, named = match_key[0], match_key[1]
            own = match_key[2] if len(match_key) > 2 else ()
            out = {"parent": _describe_row(parent)}
            for column, target, digest in named:
                out[column] = describer.reference(target, digest)
            for column, value in own:
                out[column] = value
            # the value row's own identity: its parent's, those of the rows it names, and its
            # declared ordinals (VALUE_ORDINAL_COLUMNS), where it has any
            identity = {
                "parent": out["parent"].get("identity"),
                "named": [[column, digest] for column, _target, digest in named],
            }
            if len(own) > 0:
                identity["ordinals"] = [[column, value] for column, value in own]
            out["identity"] = canonical_json(identity)
            return out

        rows = _compare_tables(
            ca.rows, cb.rows, describe_row, volatile.get(name, _NO_VOLATILE)
        )
        values = {}
        for vt in sorted(set(ca.values) | set(cb.values)):
            values[vt] = _compare_tables(
                ca.values.get(vt, _TableRead()),
                cb.values.get(vt, _TableRead()),
                describe_value,
                volatile.get(vt, _NO_VOLATILE),
            )
            if vt not in ca.values:
                values[vt]["table_only_in"] = "b"
            elif vt not in cb.values:
                values[vt]["table_only_in"] = "a"
        unresolvable = sorted(
            {
                f"{table}.{column}"
                for read in (ca, cb)
                for table, cols in read.unresolvable_columns.items()
                for column in cols
            }
        )
        identical = (
            all(
                t["differ"] == 0
                and len(t["only_in_a"]) == 0
                and len(t["only_in_b"]) == 0
                and len(t["unmatched"]) == 0
                and len(t["columns_only_in_a"]) == 0
                and len(t["columns_only_in_b"]) == 0
                for t in [rows, *values.values()]
            )
            and len(unresolvable) == 0
        )
        report_classes[name] = {
            "identical": identical and only_in is None,
            "replicated": ca.replicated,
            "rows": rows,
            "values": values,
            "unresolvable_columns": unresolvable,
        }
        if only_in is not None:
            report_classes[name]["class_only_in"] = only_in

    not_compared = sorted(set(a.not_compared) | set(b.not_compared))
    return {
        "a": str(a.primary),
        "b": str(b.primary),
        "volatile_declared": {
            table: {"columns": sorted(cols), "json_keys": sorted(keys)}
            for table, (cols, keys) in sorted(volatile.items())
        },
        "classes": report_classes,
        "not_compared": not_compared,
        "identical": all(c["identical"] for c in report_classes.values())
        and len(not_compared) == 0,
    }


# ---------------------------------------------------------------------------------------------
# a reading of one store (--read), and loading one back (--compare)
# ---------------------------------------------------------------------------------------------
#
# Two trees whose schemas differ cannot read each other's stores, and no reader learns an old
# schema: an old store is read at its own SHA (handover prompt 24 §0.1 item 2). So each store is
# read, at the tree that wrote it, into a reading: what read_store reads, written out so that a
# reader needing no factory can compare two of them. The reading holds every class's records
# (key, tags and reference digest), the resolved members of each parent set, every row's compared
# values by its record's digest, and every value row by its parent's digest, the digests of the
# rows it names and its ordinals. Floats are written as float.hex, so nothing is rounded.
#
# It is canonical: every section's lines are sorted, so two stores holding the same rows under
# other serials give the same reading but for the header, which names the store.

READING_FORMAT = "tools.store_value_diff reading"
READING_VERSION = 1


def _encode_value(value: Any) -> Any:
    """A compared value as JSON, losslessly: a float as its float.hex string, a string as
    ``["s", text]``, a reference as ``["r", class, digest]``; an int, a bool and None as
    themselves. Anything else is refused rather than written as something it is not."""
    if isinstance(value, _Reference):
        return ["r", value.target, value.digest]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return float.hex(value)
    if isinstance(value, str):
        return ["s", value]
    raise ValueError(
        f"store_value_diff: a value of type {type(value).__name__} ({value!r}) has no "
        f"lossless form in a reading"
    )


def _decode_value(value: Any) -> Any:
    if isinstance(value, str):
        return float.fromhex(value)
    if isinstance(value, list):
        if value[0] == "r":
            return _Reference(value[1], value[2])
        return value[1]
    return value


def _line(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(key: Mapping[str, Any], tags: Sequence[str]) -> str:
    """A record's identity as ``Record.identity`` forms it: its key and tag set, canonical."""
    return canonical_json({"key": key, "tags": list(tags)})


def reading_lines(read: _StoreRead) -> List[str]:
    """The reading of ``read`` (every class read), as its lines, header first."""
    lines = [
        _line(
            {
                "t": "reading",
                "format": READING_FORMAT,
                "version": READING_VERSION,
                "store": str(read.primary),
                "order": list(read.order),
                "not_compared": list(read.not_compared),
                "absent_columns": {t: list(c) for t, c in read.absent_columns.items()},
            }
        )
    ]
    records: Dict[str, List[Tuple[str, Mapping[str, Any], Tuple[str, ...]]]] = {}
    for (name, digest_), (key, tags) in read.by_digest.items():
        records.setdefault(name, []).append((digest_, key, tags))

    for name in read.order:
        c = read.classes[name]
        parents = {
            f: [of, type_column, None if types is None else sorted(types.items())]
            for f, (of, type_column, types) in read.parents[name].items()
        }
        lines.append(
            _line(
                {
                    "t": "class",
                    "c": name,
                    "replicated": c.replicated,
                    "tagged": read.tagged[name],
                    "parents": parents,
                    "parent_sets": {
                        f: [list(m) for m in members]
                        for f, members in read.parent_sets[name].items()
                    },
                    "leaf_kinds": read.leaf_kinds[name],
                    "columns": list(c.rows.columns),
                    "unmatched": list(c.rows.unmatched),
                    "unresolvable": c.unresolvable_columns,
                    "values": {
                        vt: {"columns": list(t.columns), "unmatched": list(t.unmatched)}
                        for vt, t in c.values.items()
                    },
                }
            )
        )
        digest_of = {identity: d for identity, (d, _key) in c.records.items()}
        section = [
            _line(
                {
                    "t": "rec",
                    "c": name,
                    "d": d,
                    "k": [[f, v] for f, v in key.items()],
                    "g": list(tags),
                }
            )
            for d, key, tags in records.get(name, [])
        ]
        for f, sets in read.members.get(name, {}).items():
            section.extend(
                _line(
                    {"t": "mem", "c": name, "f": f, "d": d, "m": [list(m) for m in ms]}
                )
                for d, ms in sets.items()
            )
        for identity, rows in c.rows.rows.items():
            for row in rows:
                section.append(
                    _line(
                        {
                            "t": "row",
                            "c": name,
                            "d": digest_of[identity],
                            "v": [_encode_value(row.values[k]) for k in c.rows.columns],
                        }
                    )
                )
        for vt, table in c.values.items():
            for key, rows in table.rows.items():
                entry: Dict[str, Any] = {
                    "t": "val",
                    "c": name,
                    "vt": vt,
                    "p": digest_of[key[0]],
                    "n": [list(n) for n in key[1]],
                }
                if len(key) > 2:
                    entry["o"] = [[col, _encode_value(v)] for col, v in key[2]]
                for row in rows:
                    entry["v"] = [_encode_value(row.values[k]) for k in table.columns]
                    section.append(_line(entry))
        lines.extend(sorted(section))
    return lines


def write_reading(primary, out, factories: Mapping[str, Any]) -> Dict[str, int]:
    """
    Read the closed store ``primary`` (read-only, no Ray) and write its reading to ``out``: JSON
    lines, gzip-compressed when ``out`` ends in ``.gz`` (with no name or time in the gzip header,
    so that one store's reading is the same bytes each time). Refuses an ``out`` that exists.
    Returns the number of lines of each kind.
    """
    out = Path(out)
    if out.exists():
        raise ValueError(
            f"store_value_diff: {out} exists; a reading is never overwritten"
        )
    read = read_store(primary, factories)
    lines = reading_lines(read)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if out.name.endswith(".gz"):
        with open(out, "xb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
            ) as f:
                f.write(payload)
    else:
        with open(out, "xb") as f:
            f.write(payload)
    counts: Dict[str, int] = {}
    for line in lines:
        kind = json.loads(line)["t"]
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def _reading_text(path) -> List[str]:
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8").splitlines()


def load_reading(path) -> _StoreRead:
    """A reading written by ``write_reading``, as the read it was written from."""
    lines = _reading_text(path)
    if len(lines) == 0:
        raise ValueError(f"store_value_diff: {path} is empty, not a reading")
    try:
        header = json.loads(lines[0])
    except ValueError:
        header = None
    if (
        not isinstance(header, dict)
        or header.get("t") != "reading"
        or header.get("format") != READING_FORMAT
    ):
        raise ValueError(f"store_value_diff: {path} is not a store_value_diff reading")
    if header.get("version") != READING_VERSION:
        raise ValueError(
            f"store_value_diff: {path} is a reading of version {header.get('version')}; this "
            f"tool reads version {READING_VERSION}"
        )

    read = _StoreRead(
        primary=Path(header["store"]),
        classes={},
        by_digest={},
        parents={},
        not_compared=list(header["not_compared"]),
        float_leaves={},
        absent_columns={t: tuple(c) for t, c in header["absent_columns"].items()},
        order=tuple(header["order"]),
    )
    # (class, digest) -> identity, for the row and value lines that name a record by its digest
    identities: Dict[Tuple[str, str], str] = {}
    for text in lines[1:]:
        obj = json.loads(text)
        kind = obj["t"]
        name = obj["c"]
        if kind == "class":
            read.parents[name] = {
                f: (of, type_column, None if types is None else dict(map(tuple, types)))
                for f, (of, type_column, types) in obj["parents"].items()
            }
            read.tagged[name] = obj["tagged"]
            read.parent_sets[name] = {
                f: tuple(tuple(m) for m in members)
                for f, members in obj["parent_sets"].items()
            }
            read.leaf_kinds[name] = dict(obj["leaf_kinds"])
            read.float_leaves[name] = {
                leaf: kind_ == "float" for leaf, kind_ in obj["leaf_kinds"].items()
            }
            read.classes[name] = _ClassRead(
                name=name,
                replicated=obj["replicated"],
                rows=_TableRead(
                    columns=tuple(obj["columns"]), unmatched=list(obj["unmatched"])
                ),
                values={
                    vt: _TableRead(
                        columns=tuple(t["columns"]), unmatched=list(t["unmatched"])
                    )
                    for vt, t in obj["values"].items()
                },
                unresolvable_columns={
                    t: list(c) for t, c in obj["unresolvable"].items()
                },
                records={},
            )
        elif kind == "rec":
            # in the spec's field order, as read_records gives it: the report describes a key in it
            key = {f: v for f, v in obj["k"]}
            tags = tuple(obj["g"])
            identity = _identity(key, tags)
            read.by_digest[(name, obj["d"])] = (key, tags)
            read.classes[name].records[identity] = (obj["d"], key)
            identities[(name, obj["d"])] = identity
        elif kind == "mem":
            read.members.setdefault(name, {}).setdefault(obj["f"], {})[obj["d"]] = (
                tuple(tuple(m) for m in obj["m"])
            )
        elif kind == "row":
            table = read.classes[name].rows
            values = dict(zip(table.columns, map(_decode_value, obj["v"])))
            table.rows.setdefault(identities[(name, obj["d"])], []).append(
                _Row(-1, -1, values)
            )
        elif kind == "val":
            table = read.classes[name].values[obj["vt"]]
            parent = identities[(name, obj["p"])]
            named = tuple(tuple(n) for n in obj["n"])
            key = (
                (parent, named)
                if "o" not in obj
                else (
                    parent,
                    named,
                    tuple((col, _decode_value(v)) for col, v in obj["o"]),
                )
            )
            values = dict(zip(table.columns, map(_decode_value, obj["v"])))
            table.rows.setdefault(key, []).append(_Row(-1, -1, values))
        else:
            raise ValueError(
                f"store_value_diff: {path}: a line of unknown kind {kind!r}"
            )
    return read


# ---------------------------------------------------------------------------------------------
# declared pairings across a replaced identity leaf (--pair)
# ---------------------------------------------------------------------------------------------
#
# The two trees' WKB rows are keyed on different leaves, and their solver rows are different rows,
# so without a pairing every WKB row and every row that names one, directly or through its
# parents, is "only in one store" (handover prompt 24 §0.1 item 3). A --pair spec declares an
# exact substitution, applied to reading A so that it speaks reading B's identities:
#
#   key:CLASS:A_LEAVES->B_LEAVES   every record of CLASS in A whose key holds A_LEAVES exactly has
#                                  them replaced by B_LEAVES. Each column of A_LEAVES is a leaf of
#                                  CLASS in A and not in B, and each of B_LEAVES one in B and not
#                                  in A; either side may be empty (a column dropped or added). The
#                                  columns are then compared through the identity, as a key's
#                                  parent columns are, and leave the compared columns.
#   row:CLASS:A_LEAVES->B_LEAVES   the one record of CLASS in A whose key holds A_LEAVES, and the
#                                  one in B holding B_LEAVES: every reference to the first, as a
#                                  key parent, a parent-set member, a non-key reference column or
#                                  a row a value row names, becomes a reference to the second.
#                                  The two rows themselves keep their identities.
#
# LEAVES is a comma-separated list of column=value, each value parsed by its column's kind in its
# own reading (a float by float(), exactly). The reference digests are then recomputed bottom-up,
# in A's class order, through datastorekit's public reference_digest and canonical_json, so the
# substitution reaches every descendant. Before that, both readings' digests are recomputed with
# no substitution and must equal the stored ones, or nothing is compared. Nothing is matched
# fuzzily; a spec that pairs no row is an error; a record whose identity collides with another's
# after substitution is named, and its rows cannot be matched.


@dataclass
class _PairSpec:
    text: str
    kind: str
    cls: str
    a: Dict[str, str]
    b: Dict[str, str]
    # the specs' leaf values in each reading's canonical form, once resolved
    a_values: Dict[str, Any] = field(default_factory=dict)
    b_values: Dict[str, Any] = field(default_factory=dict)
    # a row spec's two records, by reference digest
    a_digest: Optional[str] = None
    b_digest: Optional[str] = None


def _parse_leaves(text: str, spec: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if text.strip() in ("", "-"):
        return out
    for item in text.split(","):
        column, sep, value = item.partition("=")
        column = column.strip()
        if sep != "=" or column == "":
            raise ValueError(
                f"store_value_diff: --pair {spec!r}: {item!r} is not column=value"
            )
        if column in out:
            raise ValueError(f"store_value_diff: --pair {spec!r}: {column} given twice")
        out[column] = value
    return out


def parse_pair(text: str) -> _PairSpec:
    """A --pair spec, ``KIND:CLASS:A_LEAVES->B_LEAVES``, parsed but not yet resolved."""
    kind, sep1, rest = text.partition(":")
    cls, sep2, leaves = rest.partition(":")
    left, arrow, right = leaves.partition("->")
    if sep1 != ":" or sep2 != ":" or arrow != "->" or kind not in ("key", "row"):
        raise ValueError(
            f"store_value_diff: --pair {text!r} is not key:CLASS:A_LEAVES->B_LEAVES or "
            f"row:CLASS:A_LEAVES->B_LEAVES"
        )
    spec = _PairSpec(
        text=text,
        kind=kind,
        cls=cls.strip(),
        a=_parse_leaves(left, text),
        b=_parse_leaves(right, text),
    )
    if len(spec.a) == 0 and len(spec.b) == 0:
        raise ValueError(f"store_value_diff: --pair {text!r} substitutes nothing")
    if kind == "row" and (len(spec.a) == 0 or len(spec.b) == 0):
        raise ValueError(
            f"store_value_diff: --pair {text!r}: a row spec names its row on both sides"
        )
    return spec


def _leaf_value(text: str, kind: str, column: str, spec: str) -> Any:
    """A spec's value for a leaf of this kind, in a key's canonical form (canonical_json's)."""
    try:
        if kind == "float":
            value: Any = float(text)
        elif kind == "integer":
            value = int(text)
        elif kind == "boolean":
            if text not in ("true", "false", "True", "False", "1", "0"):
                raise ValueError(text)
            value = text in ("true", "True", "1")
        elif kind == "string":
            value = text
        else:
            raise ValueError(kind)
    except ValueError:
        raise ValueError(
            f"store_value_diff: --pair {spec!r}: {text!r} is not a value of {column}, a leaf of "
            f"kind {kind}"
        ) from None
    return json.loads(canonical_json(value))


def _records_of(
    read: _StoreRead, name: str
) -> Dict[str, Tuple[Mapping[str, Any], Tuple[str, ...]]]:
    return {d: kt for (n, d), kt in read.by_digest.items() if n == name}


def _resolve_pair(spec: _PairSpec, a: _StoreRead, b: _StoreRead) -> None:
    for side, read in (("A", a), ("B", b)):
        if spec.cls not in read.order:
            raise ValueError(
                f"store_value_diff: --pair {spec.text!r}: {spec.cls} is not a class of reading "
                f"{side}"
            )
    a_leaves = a.leaf_kinds[spec.cls]
    b_leaves = b.leaf_kinds[spec.cls]
    for column in spec.a:
        if column not in a_leaves:
            raise ValueError(
                f"store_value_diff: --pair {spec.text!r}: {column} is not a leaf of {spec.cls} "
                f"in reading A (its leaves: {', '.join(a_leaves) or 'none'})"
            )
    for column in spec.b:
        if column not in b_leaves:
            raise ValueError(
                f"store_value_diff: --pair {spec.text!r}: {column} is not a leaf of {spec.cls} "
                f"in reading B (its leaves: {', '.join(b_leaves) or 'none'})"
            )
    if spec.kind == "key":
        # a key spec replaces a column one reading has and the other has not; one present in
        # both is a value of the identity, and is never substituted
        both = sorted((set(spec.a) & set(b_leaves)) | (set(spec.b) & set(a_leaves)))
        if len(both) > 0:
            raise ValueError(
                f"store_value_diff: --pair {spec.text!r}: {', '.join(both)} "
                f"{'is a leaf' if len(both) == 1 else 'are leaves'} of {spec.cls} in both "
                f"readings; a key spec substitutes only a column one reading lacks"
            )
    spec.a_values = {
        c: _leaf_value(v, a_leaves[c], c, spec.text) for c, v in spec.a.items()
    }
    spec.b_values = {
        c: _leaf_value(v, b_leaves[c], c, spec.text) for c, v in spec.b.items()
    }
    if spec.kind == "row":
        for side, read, values in (("A", a, spec.a_values), ("B", b, spec.b_values)):
            found = [
                d
                for d, (key, _tags) in _records_of(read, spec.cls).items()
                if all(c in key and key[c] == v for c, v in values.items())
            ]
            if len(found) != 1:
                raise ValueError(
                    f"store_value_diff: --pair {spec.text!r}: {len(found)} records of "
                    f"{spec.cls} in reading {side} hold those leaves; a row spec names exactly "
                    f"one"
                )
            if side == "A":
                spec.a_digest = found[0]
            else:
                spec.b_digest = found[0]


def _set_digest(member_fields: Sequence[str], members) -> Tuple[str, list]:
    """A parent set's key value from its resolved members, as read_records forms it: the members
    sorted with None as "", and the digest of the member fields' names and that list. For an
    untagged mapping reference_digest is the digest of it, which is the digest read_records takes.
    """
    ordered = sorted(members, key=lambda m: tuple("" if r is None else r for r in m))
    return (
        reference_digest(
            {"fields": list(member_fields), "members": [list(m) for m in ordered]},
            (),
            False,
        ),
        ordered,
    )


@dataclass
class _Recomputed:
    # class -> old digest -> (new key, tags, new digest), every record
    records: Dict[str, Dict[str, Tuple[Dict[str, Any], Tuple[str, ...], str]]]
    # class -> old digest -> the digest a reference to it becomes, only where it changes
    ref_map: Dict[str, Dict[str, str]]
    # class -> old digest -> the indices of the specs that changed its own digest / a reference
    touch_self: Dict[str, Dict[str, frozenset]]
    touch_ref: Dict[str, Dict[str, frozenset]]
    # class -> field -> new set digest -> its members
    members: Dict[str, Dict[str, Dict[str, list]]]
    # spec index -> the records a key spec substituted
    substituted: Dict[int, int]


def _recompute(read: _StoreRead, specs: Sequence[_PairSpec]) -> _Recomputed:
    """Every record's key and reference digest, recomputed bottom-up in the reading's class
    order under ``specs`` (none: what the reading holds, if its digests are sound)."""
    out = _Recomputed({}, {}, {}, {}, {}, {i: 0 for i in range(len(specs))})
    for name in read.order:
        recs = _records_of(read, name)
        key_specs = [
            (i, s) for i, s in enumerate(specs) if s.kind == "key" and s.cls == name
        ]
        parents = read.parents.get(name, {})
        parent_sets = read.parent_sets.get(name, {})
        new_records: Dict[str, Tuple[Dict[str, Any], Tuple[str, ...], str]] = {}
        ref_map: Dict[str, str] = {}
        touch_self: Dict[str, frozenset] = {}
        for old, (key, tags) in recs.items():
            new = dict(key)
            touched: Set[int] = set()
            for i, s in key_specs:
                if all(c in new and new[c] == v for c, v in s.a_values.items()) and all(
                    c not in new for c in s.b_values
                ):
                    for c in s.a_values:
                        del new[c]
                    new.update(s.b_values)
                    touched.add(i)
                    out.substituted[i] += 1
            for f, (of, type_column, types) in parents.items():
                value = new.get(f)
                target = of if types is None else types.get(key.get(type_column))
                if value is None or target is None:
                    continue
                mapped = out.ref_map.get(target, {}).get(value)
                if mapped is not None:
                    new[f] = mapped
                    touched |= out.touch_ref[target][value]
            for f, member_classes in parent_sets.items():
                members = read.members.get(name, {}).get(f, {}).get(key[f])
                if members is None:
                    raise ValueError(
                        f"store_value_diff: the reading holds no members for {name}.{f} "
                        f"{key[f]}, so its identity cannot be recomputed"
                    )
                resolved = []
                for member in members:
                    row = []
                    for (_mf, mc), d in zip(member_classes, member):
                        mapped = None if d is None else out.ref_map.get(mc, {}).get(d)
                        if mapped is not None:
                            touched |= out.touch_ref[mc][d]
                            row.append(mapped)
                        else:
                            row.append(d)
                    resolved.append(tuple(row))
                new[f], ordered = _set_digest([m for m, _ in member_classes], resolved)
                out.members.setdefault(name, {}).setdefault(f, {})[new[f]] = ordered
            new_digest = reference_digest(new, tags, read.tagged[name])
            new_records[old] = (new, tags, new_digest)
            if new_digest != old:
                ref_map[old] = new_digest
                touch_self[old] = frozenset(touched)
        out.records[name] = new_records
        out.touch_self[name] = touch_self
        out.ref_map[name] = ref_map
        out.touch_ref[name] = dict(touch_self)
        # a row spec redirects references to its A row, and leaves the row's own identity
        for i, s in enumerate(specs):
            if s.kind == "row" and s.cls == name:
                out.ref_map[name][s.a_digest] = s.b_digest
                out.touch_ref[name][s.a_digest] = touch_self.get(
                    s.a_digest, frozenset()
                ) | {i}
    return out


def _check_digests(read: _StoreRead, side: str) -> None:
    """Recompute every reference digest with no substitution: each must be the one stored. This
    shows, on the readings themselves, that the recomputation forms digests as the layer does.
    """
    recomputed = _recompute(read, [])
    for name, recs in recomputed.records.items():
        for old, (_key, _tags, new) in recs.items():
            if new != old:
                raise ValueError(
                    f"store_value_diff: reading {side}'s {name} record {old[:16]} recomputes to "
                    f"{new[:16]} through datastorekit's public reference_digest; its identities "
                    f"cannot be substituted, and nothing is compared"
                )


def _map_value(value: Any, ref_map, touch_ref, touched: Set[int]) -> Any:
    if isinstance(value, _Reference) and value.digest is not None:
        mapped = ref_map.get(value.target, {}).get(value.digest)
        if mapped is not None:
            touched |= touch_ref[value.target][value.digest]
            return _Reference(value.target, mapped)
    return value


def substitute(
    a: _StoreRead, b: _StoreRead, specs: Sequence[_PairSpec]
) -> Tuple[_StoreRead, _StoreRead, List[Dict[str, Any]]]:
    """
    Reading A with ``specs`` applied, reading B with the key specs' columns taken out of its
    compared columns, and the report of each spec: the classes it touched and the rows it paired,
    and the collisions it made.
    """
    for spec in specs:
        _resolve_pair(spec, a, b)
    _check_digests(a, "A")
    _check_digests(b, "B")
    r = _recompute(a, specs)

    # each spec's own columns leave the compared columns, on both sides: they are compared
    # through the substituted identity
    dropped_a: Dict[str, Set[str]] = {}
    dropped_b: Dict[str, Set[str]] = {}
    for spec in specs:
        if spec.kind == "key":
            dropped_a.setdefault(spec.cls, set()).update(spec.a)
            dropped_b.setdefault(spec.cls, set()).update(spec.b)

    stats = [dict() for _ in specs]

    def count(i, name, what, paired):
        entry = stats[i].setdefault(
            name, {"rows": 0, "rows_paired": 0, "value_rows": 0, "value_rows_paired": 0}
        )
        entry[what] += 1
        if paired:
            entry[what + "_paired"] += 1

    collisions: List[Dict[str, Any]] = []
    new_classes: Dict[str, _ClassRead] = {}
    by_digest: Dict[Tuple[str, str], Tuple[Mapping[str, Any], Tuple[str, ...]]] = {}
    for name in a.order:
        recs = r.records[name]
        c = a.classes[name]
        cb = b.classes.get(name)
        identity_map: Dict[str, str] = {}
        records: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
        sources: Dict[str, List[str]] = {}
        for old, (key, tags, new) in recs.items():
            old_key, old_tags = a.by_digest[(name, old)]
            identity = _identity(key, tags)
            identity_map[_identity(old_key, old_tags)] = identity
            records[identity] = (new, key)
            by_digest[(name, new)] = (key, tags)
            sources.setdefault(new, []).append(old)
        unmatched = list(c.rows.unmatched)
        for new, olds in sorted(sources.items()):
            if len(olds) > 1:
                collisions.append(
                    {"class": name, "identity": new, "records_of_a": sorted(olds)}
                )
                unmatched.append(
                    f"after the --pair substitution, {len(olds)} records of A share identity "
                    f"{new[:16]} (before it {', '.join(o[:16] for o in sorted(olds))}): their "
                    f"rows cannot be matched"
                )

        columns = tuple(x for x in c.rows.columns if x not in dropped_a.get(name, ()))
        rows = _TableRead(columns=columns, unmatched=unmatched)
        b_rows = cb.rows.rows if cb is not None else {}
        for identity, row_list in c.rows.rows.items():
            new_identity = identity_map.get(identity, identity)
            old_digest = c.records[identity][0]
            for row in row_list:
                touched: Set[int] = set(r.touch_self[name].get(old_digest, frozenset()))
                values = {
                    k: _map_value(row.values[k], r.ref_map, r.touch_ref, touched)
                    for k in columns
                }
                rows.rows.setdefault(new_identity, []).append(
                    _Row(row.shard, row.serial, values)
                )
                for i in touched:
                    count(i, name, "rows", new_identity in b_rows)

        values_read: Dict[str, _TableRead] = {}
        for vt, table in c.values.items():
            out_table = _TableRead(
                columns=table.columns, unmatched=list(table.unmatched)
            )
            b_table = cb.values[vt].rows if cb is not None and vt in cb.values else {}
            for key, row_list in table.rows.items():
                touched = set(r.touch_self[name].get(c.records[key[0]][0], frozenset()))
                named = []
                for column, target, d in key[1]:
                    mapped = None if d is None else r.ref_map.get(target, {}).get(d)
                    if mapped is not None:
                        touched |= r.touch_ref[target][d]
                    named.append((column, target, d if mapped is None else mapped))
                new_key = (identity_map.get(key[0], key[0]), tuple(named)) + tuple(
                    key[2:]
                )
                for row in row_list:
                    values = {
                        k: _map_value(row.values[k], r.ref_map, r.touch_ref, touched)
                        for k in table.columns
                    }
                    out_table.rows.setdefault(new_key, []).append(
                        _Row(row.shard, row.serial, values)
                    )
                for i in touched:
                    for _ in row_list:
                        count(i, name, "value_rows", new_key in b_table)
            values_read[vt] = out_table

        new_classes[name] = _ClassRead(
            name=name,
            replicated=c.replicated,
            rows=rows,
            values=values_read,
            unresolvable_columns=c.unresolvable_columns,
            records=records,
        )

    new_a = _StoreRead(
        primary=a.primary,
        classes=new_classes,
        by_digest=by_digest,
        parents=a.parents,
        not_compared=a.not_compared,
        float_leaves=a.float_leaves,
        absent_columns=a.absent_columns,
        order=a.order,
        tagged=a.tagged,
        parent_sets=a.parent_sets,
        members=r.members,
        leaf_kinds=a.leaf_kinds,
    )

    new_b_classes = dict(b.classes)
    for name, columns in dropped_b.items():
        cb = b.classes[name]
        new_b_classes[name] = _ClassRead(
            name=cb.name,
            replicated=cb.replicated,
            rows=_TableRead(
                rows=cb.rows.rows,
                unmatched=cb.rows.unmatched,
                columns=tuple(x for x in cb.rows.columns if x not in columns),
            ),
            values=cb.values,
            unresolvable_columns=cb.unresolvable_columns,
            records=cb.records,
        )
    new_b = _StoreRead(
        primary=b.primary,
        classes=new_b_classes,
        by_digest=b.by_digest,
        parents=b.parents,
        not_compared=b.not_compared,
        float_leaves=b.float_leaves,
        absent_columns=b.absent_columns,
        order=b.order,
        tagged=b.tagged,
        parent_sets=b.parent_sets,
        members=b.members,
        leaf_kinds=b.leaf_kinds,
    )

    report: List[Dict[str, Any]] = []
    for i, spec in enumerate(specs):
        touched_classes = {name: stats[i][name] for name in a.order if name in stats[i]}
        paired = sum(
            e["rows_paired"] + e["value_rows_paired"] for e in touched_classes.values()
        )
        entry: Dict[str, Any] = {
            "spec": spec.text,
            "kind": spec.kind,
            "class": spec.cls,
            "a": spec.a_values,
            "b": spec.b_values,
            "classes": touched_classes,
            "rows_paired": paired,
        }
        if spec.kind == "key":
            entry["records_substituted"] = r.substituted[i]
            entry["columns_compared_through_identity"] = {
                "a": sorted(spec.a),
                "b": sorted(spec.b),
            }
        else:
            entry["row_of_a"] = spec.a_digest
            entry["row_of_b"] = spec.b_digest
        if paired == 0:
            raise ValueError(
                f"store_value_diff: --pair {spec.text!r} pairs no row: nothing it substitutes "
                f"reaches a row whose identity reading B holds"
            )
        report.append(entry)
    if len(collisions) > 0:
        report.append({"collisions": collisions})
    return new_a, new_b, report


def compare_readings(
    reading_a, reading_b, pairs: Sequence[str] = (), classes=None, volatile=None
) -> Dict[str, Any]:
    """
    Compare two readings as ``compare_stores`` compares two stores, with the same report; with
    ``pairs``, reading A is first substituted by those specs (``substitute``), and the report
    gains ``pairings``. ``volatile`` is a ``volatile_declarations`` mapping, ``{}`` to compare
    every column; None (the default) takes this tree's factories' declarations, as
    ``compare_stores`` does. Raises ``ValueError`` for a bad spec, a spec that pairs nothing,
    or a reading whose digests cannot be recomputed.
    """
    a = load_reading(reading_a)
    b = load_reading(reading_b)
    specs = [parse_pair(text) for text in pairs]
    pairings = None
    if len(specs) > 0:
        a, b, pairings = substitute(a, b, specs)
    all_names = list(a.order) + [n for n in b.order if n not in a.order]
    if classes is not None:
        unknown = [c for c in classes if c not in all_names]
        if len(unknown) > 0:
            raise ValueError(
                f"store_value_diff: {', '.join(unknown)} "
                f"{'is not a class' if len(unknown) == 1 else 'are not classes'} of either "
                f"reading; the classes are {', '.join(all_names)}"
            )
    names = [n for n in all_names if classes is None or n in classes]
    if volatile is None:
        from config.datastore import factories

        volatile = volatile_declarations(factories)
    report = _compare_reads(a, b, names, volatile)
    if pairings is not None:
        report["pairings"] = pairings
        if any("collisions" in p for p in pairings):
            report["identical"] = False
    return report


# ---------------------------------------------------------------------------------------------
# the text report
# ---------------------------------------------------------------------------------------------


def _fmt(x) -> str:
    if isinstance(x, str):
        return x
    return f"{x:.6g}"


def _format_table(lines, label, table, max_rows, indent) -> None:
    pad = " " * indent
    volatile_only = table.get("volatile_only", 0)
    lines.append(
        f"{pad}{label}: {table['identical']} identical"
        + (
            f" ({volatile_only} of them differing in volatile columns only)"
            if volatile_only > 0
            else ""
        )
        + f", {table['differ']} differ, "
        f"{table['n_only_in_a']} only in A, {table['n_only_in_b']} only in B, "
        f"{table['n_unmatched']} cannot be matched by identity"
    )
    for side, key in (("A", "columns_only_in_a"), ("B", "columns_only_in_b")):
        for column in table[key]:
            lines.append(
                f"{pad}  column {column}: present in {side} only, not compared (the other "
                f"store's files do not hold it)"
            )
    for column, summary in table["columns"].items():
        text = f"{pad}  column {column}: {summary['count']} differ"
        if "max_abs_delta" in summary:
            text += (
                f"; max |delta| {_fmt(summary['max_abs_delta'])}, "
                f"max |delta|/|a| {_fmt(summary['max_rel_delta'])}"
            )
        if "json_keys" in summary:
            keys = list(summary["json_keys"].items())
            shown = ", ".join(f"{k} ({n})" for k, n in keys[:20])
            more = f", and {len(keys) - 20} more" if len(keys) > 20 else ""
            text += f"; JSON keys that differ: {shown}{more}"
        lines.append(text)
    for column, summary in table.get("volatile", {}).items():
        text = f"{pad}  volatile column {column}: {summary['count']} differ"
        if "json_keys" in summary:
            text += f"; JSON keys {', '.join(summary['json_keys'])}"
        lines.append(text + " (not a computed value; does not make the row differ)")
    for message in table["unmatched"][:max_rows]:
        lines.append(f"{pad}  cannot be matched: {message}")
    for side, entries in (("A", table["only_in_a"]), ("B", table["only_in_b"])):
        for entry in entries[:max_rows]:
            lines.append(f"{pad}  only in {side}: {_describe_text(entry)}")
    for entry in table["rows"][:max_rows]:
        lines.append(f"{pad}  differs: {_describe_text(entry)}")
        for column, diff in entry["columns"].items():
            if diff["kind"] == "float":
                lines.append(
                    f"{pad}    {column}: A {diff['a']} ({_fmt(diff['a_value'])}), "
                    f"B {diff['b']} ({_fmt(diff['b_value'])}), delta {_fmt(diff['delta'])}, "
                    f"|delta|/|a| {_fmt(diff['rel'])}"
                )
            elif diff["kind"] == "json":
                lines.append(
                    f"{pad}    {column} (JSON): keys {', '.join(diff['keys'])}"
                )
            else:
                lines.append(f"{pad}    {column}: A {diff['a']!r}, B {diff['b']!r}")
    hidden = len(table["rows"]) - max_rows
    if hidden > 0:
        lines.append(
            f"{pad}  ... and {hidden} more differing rows (--json has them all)"
        )


def _describe_text(entry: Mapping[str, Any]) -> str:
    if "parent" in entry:
        named = ", ".join(
            f"{k}={_compact(v)}"
            for k, v in entry.items()
            if k not in ("parent", "identity", "columns")
        )
        return f"value row of {_describe_text(entry['parent'])}" + (
            f" at {named}" if named else ""
        )
    identity = str(entry.get("identity", ""))
    key = entry.get("key")
    if key is None:
        return f"identity {identity[:16]}"
    return f"identity {identity[:16]} {_compact({'class': '', **key})}"


def summarise_report(report: Mapping[str, Any], max_rows: int) -> Dict[str, Any]:
    """
    The report with each table's lists of rows (``rows``, ``only_in_a``, ``only_in_b``,
    ``unmatched``) cut to their first ``max_rows`` entries; every count is kept
    (``[24-store-value-diffs-json-report-writes-every-differing-value-row]``: the whole report of
    prompt 24's QCD pair was 2.3 GB).
    """

    def cut(table):
        out = dict(table)
        for key in ("rows", "only_in_a", "only_in_b", "unmatched"):
            out[key] = table[key][:max_rows]
        return out

    out = dict(report)
    out["classes"] = {}
    for name, c in report["classes"].items():
        cc = dict(c)
        cc["rows"] = cut(c["rows"])
        cc["values"] = {vt: cut(t) for vt, t in c["values"].items()}
        out["classes"][name] = cc
    out["summary_max_rows"] = max_rows
    return out


def format_report(report: Mapping[str, Any], max_rows: int = DEFAULT_MAX_ROWS) -> str:
    lines = [
        f"store_value_diff: A = {report['a']}",
        f"                  B = {report['b']}",
    ]
    classes = report["classes"]
    differ = [n for n, c in classes.items() if not c["identical"]]
    lines.append(
        f"{len(classes)} classes compared by identity: {len(classes) - len(differ)} "
        f"value-identical, {len(differ)} not"
    )
    for name, c in classes.items():
        state = "value-identical" if c["identical"] else "NOT value-identical"
        lines.append("")
        lines.append(f"{name}{' (replicated)' if c['replicated'] else ''}: {state}")
        if "class_only_in" in c:
            lines.append(
                f"  class present in reading {c['class_only_in'].upper()} only: every row is "
                f"in one reading only"
            )
        _format_table(lines, "rows", c["rows"], max_rows, 2)
        for vt, table in c["values"].items():
            if "table_only_in" in table:
                lines.append(
                    f"  value table {vt}: present in reading "
                    f"{table['table_only_in'].upper()} only"
                )
            _format_table(lines, f"value table {vt}", table, max_rows, 2)
        for column in c["unresolvable_columns"]:
            lines.append(
                f"  column {column} names another row but declares no target: it cannot be "
                f"compared by identity, and is not compared by serial"
            )
    if len(report["not_compared"]) > 0:
        lines.append("")
        lines.append(
            f"tables not compared (no class of the inventory accounts for them): "
            f"{', '.join(report['not_compared'])}"
        )
    if "pairings" in report:
        lines.append("")
        lines.append(
            "pairings (--pair), each an exact substitution applied to reading A, its digests "
            "recomputed bottom-up:"
        )
        for p in report["pairings"]:
            if "collisions" in p:
                for collision in p["collisions"]:
                    lines.append(
                        f"  COLLISION in {collision['class']}: "
                        f"{len(collision['records_of_a'])} records of A share identity "
                        f"{collision['identity'][:16]} after substitution (before it "
                        f"{', '.join(d[:16] for d in collision['records_of_a'])}); their rows "
                        f"cannot be matched"
                    )
                continue
            head = f"  {p['spec']}: "
            if p["kind"] == "key":
                head += f"{p['records_substituted']} record(s) of A substituted"
            else:
                head += (
                    f"references to A's row {p['row_of_a'][:16]} redirected to B's row "
                    f"{p['row_of_b'][:16]}"
                )
            lines.append(f"{head}; {p['rows_paired']} row(s) paired")
            for name, e in p["classes"].items():
                lines.append(
                    f"    {name}: {e['rows']} row(s) touched, {e['rows_paired']} paired; "
                    f"{e['value_rows']} value row(s) touched, {e['value_rows_paired']} paired"
                )
    lines.append("")
    lines.append(
        "RESULT: the stores are value-identical"
        if report["identical"]
        else "RESULT: the stores are NOT value-identical"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None, factories=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.store_value_diff",
        description="Compare the values of two closed stores, matched by physical identity; or "
        "write one store's reading (--read), or compare two readings (--compare).",
    )
    parser.add_argument(
        "stores",
        nargs="*",
        metavar="STORE",
        help="the two stores' primaries (.sqlite), A then B",
    )
    parser.add_argument(
        "--read",
        metavar="STORE",
        help="write the reading of this store's primary to --out, at this tree",
    )
    parser.add_argument(
        "--out", metavar="READING", help="the reading --read writes (gzip if .gz)"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("READING_A", "READING_B"),
        help="compare two readings, as two stores are compared",
    )
    parser.add_argument(
        "--pair",
        action="append",
        default=[],
        metavar="SPEC",
        help="with --compare: an exact substitution applied to reading A, "
        "key:CLASS:A_LEAVES->B_LEAVES or row:CLASS:A_LEAVES->B_LEAVES (module docstring)",
    )
    parser.add_argument(
        "--json", action="store_true", help="write the report as JSON instead of text"
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="write the report as JSON with each table's lists of rows cut to --max-rows "
        "entries; every count is kept",
    )
    parser.add_argument(
        "--no-volatile",
        action="store_true",
        help="compare the columns the factories declare volatile (VOLATILE_COLUMNS, "
        "VOLATILE_JSON_KEYS) as computed values, so that a difference in one makes its row differ",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        metavar="NAME",
        help="compare only these classes of the inventory (all of them by default)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help=f"differing rows printed per table in the text report (default {DEFAULT_MAX_ROWS})",
    )
    args = parser.parse_args(argv)

    if args.read is not None:
        if (
            args.out is None
            or len(args.stores) > 0
            or args.compare is not None
            or len(args.pair) > 0
            or args.classes is not None
            or args.json
            or args.json_summary
            or args.no_volatile
        ):
            parser.error("--read STORE takes --out READING, and nothing else")
    elif args.compare is not None:
        if len(args.stores) > 0 or args.out is not None:
            parser.error("--compare READING_A READING_B takes no stores and no --out")
    else:
        if len(args.stores) != 2 or args.out is not None or len(args.pair) > 0:
            parser.error(
                "give two stores, or --read STORE --out READING, or --compare READING_A "
                "READING_B (--pair only with --compare)"
            )

    if args.json and args.json_summary:
        parser.error("give one of --json and --json-summary")

    if factories is None:
        # --compare reads no store, but the volatile declarations are this tree's factories'
        from config.datastore import factories

    try:
        if args.read is not None:
            counts = write_reading(args.read, args.out, factories)
            print(
                f"store_value_diff: wrote the reading of {args.read} to {args.out}: "
                + ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))
            )
            return 0
        if args.compare is not None:
            report = compare_readings(
                args.compare[0],
                args.compare[1],
                args.pair,
                classes=args.classes,
                volatile={} if args.no_volatile else volatile_declarations(factories),
            )
        else:
            report = compare_stores(
                args.stores[0],
                args.stores[1],
                factories,
                classes=args.classes,
                volatile=not args.no_volatile,
            )
    except (RuntimeError, ValueError) as e:
        print(f"store_value_diff: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        # a reading that cannot be written or read; the two-store mode is left as it was
        if args.read is None and args.compare is None:
            raise
        print(f"store_value_diff: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=1, sort_keys=False, allow_nan=False))
    elif args.json_summary:
        print(
            json.dumps(
                summarise_report(report, args.max_rows),
                indent=1,
                sort_keys=False,
                allow_nan=False,
            )
        )
    else:
        print(format_report(report, max_rows=args.max_rows))
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
