"""phase-arrays prompt 02: each pair of stores compared again, straight from their own files. It shares no code
with tools/store_value_diff.py: plain SQL on each shard, opened read-only and immutable. Every table is a
multiset of rows. A serial that names a redshift or a wavenumber is replaced by its value and a parent's serial
by the parent's k and z; other serials, times, labels, time stamps and the parents' digest are left out. In JSON
the keys `elapsed`, `compute_time` and `reused` are left out. Floats are compared by every bit. Then the sums.
Standard library only.

Usage: python -I recompare_stores.py STORES_DIR BEFORE_STEM AFTER_STEM
"""

import json
import sqlite3
import sys
from collections import Counter
from math import fsum
from pathlib import Path

LEFT_OUT_KEYS = {"elapsed", "compute_time", "reused"}
PARENT = {
    ("GkWKBValue", "wkb_serial"): "GkWKBIntegration",
    ("GkWKBPiece", "wkb_serial"): "GkWKBIntegration",
    ("TkWKBValue", "wkb_serial"): "TkWKBIntegration",
    ("TkWKBPiece", "wkb_serial"): "TkWKBIntegration",
    ("GkNumericValue", "integration_serial"): "GkNumericIntegration",
    ("TkNumericValue", "integration_serial"): "TkNumericIntegration",
    ("GkSourceValue", "parent_serial"): "GkSource",
    ("GkSourcePolicyData", "source_serial"): "GkSource",
    ("QuadSourceValue", "parent_serial"): "QuadSource",
}
SUMS = (
    "WKB_Levin_evaluations",
    "WKB_Levin_num_regions",
    "compute_time",
    "WKB_Levin_elapsed",
    "analytic_compute_time",
    "numeric_quad_compute_time",
)


def bits(x):
    return x.hex() if isinstance(x, float) else x


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in LEFT_OUT_KEYS}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return bits(x)


def is_time(c):
    return c.endswith("_time") or c.endswith("elapsed") or c == "timestamp"


def read(stores, stem):
    tables, columns, quad = {}, {}, []
    shards = sorted(Path(stores).glob(f"{stem}-shard*.sqlite"))
    assert len(shards) == 4, shards
    for shard in shards:
        db = sqlite3.connect(f"file:{shard}?mode=ro&immutable=1", uri=True)
        zs = dict(db.execute("select serial, z from redshift"))
        ks = dict(
            db.execute(
                "select e.serial, w.k_inv_Mpc from wavenumber_exit_time e "
                "join wavenumber w on w.serial = e.wavenumber_serial"
            )
        )
        names = [
            r[0]
            for r in db.execute("select name from sqlite_master where type='table'")
            if not r[0].startswith("sqlite_")
        ]
        cols = {
            t: [r[1] for r in db.execute(f"pragma table_info('{t}')")] for t in names
        }

        def value(c, x):
            if x is None:
                return None
            if c.startswith("z_") and c.endswith("serial") and "exit" not in c:
                return bits(zs[x])
            if c.endswith("_z_serial"):
                return bits(zs[x])
            if c.endswith("wavenumber_exit_serial"):
                return bits(ks[x])
            return None

        ident = {}
        for t in set(PARENT.values()):
            keep = [c for c in cols[t] if c.endswith("serial") and c != "serial"]
            ident[t] = {
                r[0]: tuple(value(c, x) for c, x in zip(keep, r[1:]))
                for r in db.execute(f"select serial, {', '.join(keep)} from {t}")
            }
        for t in names:
            out = tables.setdefault(t, Counter())
            kept = columns.setdefault(t, set())
            for row in db.execute(f'select * from "{t}"'):
                new = []
                for c, x in zip(cols[t], row):
                    if (t, c) in PARENT:
                        new.append(ident[PARENT[t, c]][x])
                    elif c.endswith("serial"):
                        v = value(c, x)
                        if v is None:
                            continue
                        new.append((c, v))
                    elif (
                        is_time(c)
                        or c == "parents_digest"
                        or (c == "label" and "version" in cols[t])
                    ):
                        continue
                    elif c == "metadata" and x is not None:
                        new.append(json.dumps(strip(json.loads(x)), sort_keys=True))
                    else:
                        new.append(bits(x))
                    kept.add(c)
                out[tuple(new)] += 1
        quad += db.execute(
            f"select {', '.join(SUMS)} from QuadSourceIntegral"
        ).fetchall()
        db.close()
    return tables, columns, quad


stores, before, after = sys.argv[1:]
(a, ca, qa), (b, cb, qb) = read(stores, before), read(stores, after)
assert set(a) == set(b) and ca == cb, "the tables or their columns differ"
print(f"# {before} against {after}")
print("table | rows before | rows after | distinct | only before | only after")
bad = 0
for t in sorted(a):
    x, y = (a[t] - b[t]).total(), (b[t] - a[t]).total()
    bad += x + y
    print(t, a[t].total(), b[t].total(), len(a[t]), x, y, sep=" | ")
print(f"rows on one side only, all tables: {bad}")
for i, c in enumerate(SUMS):
    x, y = (fsum(r[i] or 0 for r in q) for q in (qa, qb))
    print(f"sum {c}: {x:.10g} {y:.10g}  ratio {x / y:.4f}")
sys.exit(1 if bad else 0)
