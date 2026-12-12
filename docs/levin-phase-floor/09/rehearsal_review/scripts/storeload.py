"""
Independent reader for the levin-phase-floor 09 Part C review (R34 vs R35).

Reads a sharded SQLite store read-only (sqlite3 URI mode=ro), with no tree code imported.
Every row of every table is given a store-independent identity: its key columns, with every
reference to another row replaced by that row's identity (recursively). Identities are interned
in one table shared by both stores, so the same physical object gets the same integer in each.
"""

import hashlib
import json
import os
import re
import sqlite3
import struct

DS = os.path.expanduser("~/Documents/Code/SecondaryGWKit/var/datastores")

# references not declared as FOREIGN KEYs in the schema, from the factories' Parent(...)
# declarations (ObjectFactories/QuadSource.py, ObjectFactories/QuadSourceIntegral.py)
EXTRA_FK = {
    "QuadSource": {"Tr_serial": "TkNumericIntegration"},
    "QuadSourceIntegral": {
        "source_serial": "QuadSource",
        "Tq_numeric_serial": "TkNumericIntegration",
        "Tq_WKB_serial": "TkWKBIntegration",
        "Tr_numeric_serial": "TkNumericIntegration",
        "Tr_WKB_serial": "TkWKBIntegration",
    },
}
# cosmology_serial is polymorphic on cosmology_type (ObjectFactories/cosmology_types.py,
# CosmologyModels/model_ids.py: 0 LambdaCDM, 1 QCD_Cosmology)
COSMO = {0: "LambdaCDM", 1: "QCD_Cosmology"}

# identity keys: the columns that say which physical object a row is (not what was computed)
KEY = {
    "version": ["label"],
    "store_tag": ["label"],
    "redshift": ["z"],
    "wavenumber": ["k_inv_Mpc"],
    "tolerance": ["log10_tol"],
    "LambdaCDM": ["name"],
    "QCD_Cosmology": ["name"],
    "IntegrationSolver": ["label"],
    "wavenumber_exit_time": [
        "wavenumber_serial",
        "cosmology_type",
        "cosmology_serial",
        "atol_serial",
        "rtol_serial",
    ],
    "BackgroundModel": [
        "cosmology_type",
        "cosmology_serial",
        "tau_gauss_order",
        "cs_tau_gauss_order",
        "friction_F_gauss_order",
        "solver_serial",
        "z_init_serial",
        "z_samples",
        "source_grid_digest",
        "source_grid_construction",
    ],
    "BackgroundModelValue": ["model_serial", "z_serial"],
    "BackgroundModel_tags": ["model_serial", "tag_serial"],
    "GkSourcePolicy": ["Levin_threshold", "numeric_policy"],
    "QuadSourcePolicy": ["Levin_threshold", "numeric_policy"],
    "TkNumericIntegration": [
        "wavenumber_exit_serial",
        "model_serial",
        "atol_serial",
        "rtol_serial",
        "z_init_serial",
    ],
    "TkNumericValue": ["integration_serial", "z_serial"],
    "TkNumeric_tags": ["integration_serial", "tag_serial"],
    "TkWKBIntegration": ["wavenumber_exit_serial", "model_serial", "numeric_serial"],
    "TkWKBValue": ["wkb_serial", "z_serial"],
    "TkWKB_tags": ["wkb_serial", "tag_serial"],
    "GkNumericIntegration": [
        "wavenumber_exit_serial",
        "model_serial",
        "atol_serial",
        "rtol_serial",
        "z_source_serial",
    ],
    "GkNumericValue": ["integration_serial", "z_serial"],
    "GkNumeric_tags": ["integration_serial", "tag_serial"],
    "GkWKBIntegration": ["wavenumber_exit_serial", "model_serial", "z_source_serial"],
    "GkWKBValue": ["wkb_serial", "z_serial"],
    "GkWKB_tags": ["wkb_serial", "tag_serial"],
    "GkSource": ["wavenumber_exit_serial", "model_serial", "z_response_serial"],
    "GkSourceValue": ["parent_serial", "z_source_serial"],
    "GkSource_parents": ["gk_source_serial", "z_source_serial"],
    "GkSource_tags": ["parent_serial", "tag_serial"],
    "GkSourcePolicyData": ["source_serial", "policy_serial"],
    "QuadSource": [
        "model_serial",
        "q_wavenumber_exit_serial",
        "r_wavenumber_exit_serial",
        "Tq_serial",
        "Tr_serial",
    ],
    "QuadSourceValue": ["parent_serial", "z_serial"],
    "QuadSource_tags": ["parent_serial", "tag_serial"],
    "QuadSourceIntegral": [
        "model_serial",
        "k_wavenumber_exit_serial",
        "q_wavenumber_exit_serial",
        "r_wavenumber_exit_serial",
        "atol_serial",
        "rtol_serial",
        "policy_serial",
        "quad_policy_serial",
        "z_response_serial",
    ],
    "QuadSourceIntegral_tags": ["parent_serial", "tag_serial"],
    "OneLoopIntegral": [
        "model_serial",
        "wavenumber_exit_serial",
        "atol_serial",
        "rtol_serial",
        "z_response_serial",
    ],
    "OneLoopIntegral_tags": ["parent_serial", "tag_serial"],
}

# auxiliary tables (neither in sharded_tables nor in replicated_tables) live with this parent
AUX_PARENT = {
    "BackgroundModel_tags": "BackgroundModel",
    "TkNumeric_tags": "TkNumericIntegration",
    "TkWKB_tags": "TkWKBIntegration",
    "GkNumeric_tags": "GkNumericIntegration",
    "GkWKB_tags": "GkWKBIntegration",
    "GkSource_tags": "GkSource",
    "GkSource_parents": "GkSource",
    "QuadSource_tags": "QuadSource",
    "QuadSourceIntegral_tags": "QuadSourceIntegral",
    "OneLoopIntegral_tags": "OneLoopIntegral",
}


def ro(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    return con


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(v):
    """A bit-exact, type-tagged form of a stored value."""
    if v is None:
        return None
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, float):
        return ("f", struct.pack("<d", v))
    if isinstance(v, int):
        return ("i", v)
    if isinstance(v, str):
        return ("s", v)
    if isinstance(v, bytes):
        return ("x", v)
    raise TypeError(type(v))


def json_leaves(obj, path=""):
    """Flatten a parsed JSON payload to {path: leaf}; list indices are kept in the path."""
    out = {}
    if isinstance(obj, dict):
        if not obj:
            out[path + "{}"] = "{}"
        for k, v in obj.items():
            out.update(json_leaves(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        if not obj:
            out[path + "[]"] = "[]"
        for i, v in enumerate(obj):
            out.update(json_leaves(v, f"{path}[{i}]"))
    else:
        out[path] = obj
    return out


def generic_path(p):
    return re.sub(r"\[\d+\]", "[i]", p)


class Store:
    def __init__(self, prefix):
        self.prefix = prefix
        self.primary = os.path.join(DS, prefix + ".sqlite")
        con = ro(self.primary)
        self.shards = con.execute(
            "select serial, filename from shards order by serial"
        ).fetchall()
        self.sharded = dict(
            con.execute('select "table", key_attr from sharded_tables').fetchall()
        )
        self.replicated = [
            r[0] for r in con.execute('select "table" from replicated_tables')
        ]
        con.close()
        self.files = [self.primary] + [os.path.join(DS, f) for _, f in self.shards]
        self.cols = {}
        self.fks = {}
        self.rows = {}  # table -> list of dict (each with "_shard")
        self.by_serial = {}  # table -> {serial: row}
        self.problems = []
        self._load()

    def _load(self):
        per_shard = []
        for sid, fname in self.shards:
            con = ro(os.path.join(DS, fname))
            tables = [
                r[0]
                for r in con.execute(
                    "select name from sqlite_master where type='table' order by name"
                )
            ]
            data = {}
            for t in tables:
                info = con.execute(f'pragma table_info("{t}")').fetchall()
                cols = [c[1] for c in info]
                if t not in self.cols:
                    self.cols[t] = cols
                    fk = {}
                    for r in con.execute(f'pragma foreign_key_list("{t}")'):
                        fk[r[3]] = r[2]
                    fk.update(EXTRA_FK.get(t, {}))
                    self.fks[t] = fk
                elif self.cols[t] != cols:
                    self.problems.append(f"{t}: columns differ between shards")
                cur = con.execute(f'select * from "{t}"')
                data[t] = [dict(zip(cols, r)) for r in cur.fetchall()]
            con.close()
            per_shard.append((sid, data))

        def placement(t):
            if t in self.replicated:
                return "replicated"
            if t in self.sharded:
                return "sharded"
            p = AUX_PARENT.get(t)
            if p is None:
                raise RuntimeError(f"no placement for {t}")
            return placement(p)

        self.placement = {t: placement(t) for t in self.cols}
        for t in self.cols:
            if self.placement[t] == "replicated":
                first = None
                for sid, data in per_shard:
                    rows = sorted(
                        (tuple(canon(r[c]) for c in self.cols[t]) for r in data[t]),
                        key=repr,
                    )
                    if first is None:
                        first = rows
                    elif rows != first:
                        self.problems.append(
                            f"{t}: replicated copy in shard {sid} differs from shard {per_shard[0][0]}"
                        )
                rows = [dict(r, _shard=None) for r in per_shard[0][1][t]]
            else:
                rows = []
                for sid, data in per_shard:
                    rows.extend(dict(r, _shard=sid) for r in data[t])
            self.rows[t] = rows
            if "serial" in self.cols[t]:
                m = {}
                for r in rows:
                    if r["serial"] in m:
                        self.problems.append(f"{t}: serial {r['serial']} repeated")
                    m[r["serial"]] = r
                self.by_serial[t] = m

    def unresolved_serial_columns(self):
        """Integer columns that look like references but are neither FK nor key-handled."""
        out = []
        for t, cols in self.cols.items():
            for c in cols:
                if c == "serial":
                    continue
                if (c.endswith("_serial") or c == "version") and c not in self.fks[t]:
                    if c == "cosmology_serial":
                        continue
                    out.append((t, c))
        return out


class Identity:
    """Interned identities shared by the stores compared."""

    def __init__(self):
        self.intern = {}
        self.memo = {}  # (store prefix, table, serial) -> id
        self.missing = []

    def _id(self, key):
        v = self.intern.get(key)
        if v is None:
            v = len(self.intern)
            self.intern[key] = v
        return v

    def ref(self, store, table, serial):
        if serial is None:
            return None
        m = (store.prefix, table, serial)
        if m in self.memo:
            return self.memo[m]
        row = store.by_serial[table].get(serial)
        if row is None:
            self.missing.append(m)
            v = ("MISSING", table, serial)
        else:
            v = self._id((table, self.key_tuple(store, table, row)))
        self.memo[m] = v
        return v

    def resolve(self, store, table, row, col):
        """A column's value with references replaced by identities."""
        v = row[col]
        fk = store.fks[table]
        if col in fk:
            return ("ref", fk[col], self.ref(store, fk[col], v))
        if col == "cosmology_serial":
            target = COSMO[row["cosmology_type"]]
            return ("ref", target, self.ref(store, target, v))
        return canon(v)

    def key_tuple(self, store, table, row):
        return tuple(self.resolve(store, table, row, c) for c in KEY[table])

    def row_id(self, store, table, row):
        return self._id((table, self.key_tuple(store, table, row)))


def index_rows(ident, store, table):
    """identity -> row, and the identities that occur more than once."""
    out, dup = {}, []
    for r in store.rows[table]:
        i = ident.row_id(store, table, r)
        if i in out:
            dup.append(i)
        out[i] = r
    return out, dup
