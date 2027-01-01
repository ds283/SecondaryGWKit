"""phase-arrays prompt 02: the QuadSourceIntegral rows with and without a Levin part, before and after, straight
from the stores' files (read-only and immutable). Standard library only.

Usage: python -I rows_by_kind.py STORES_DIR NAME...   (NAME: consistent, lcdm, qcd)
"""

import sqlite3
import sys
from math import fsum
from pathlib import Path
from statistics import median

KEY = ", ".join(
    f"(select w.k_inv_Mpc from wavenumber_exit_time e join wavenumber w on w.serial = e.wavenumber_serial "
    f"where e.serial = i.{x}_wavenumber_exit_serial)"
    for x in "kqr"
)
SQL = f"""select {KEY}, (select z from redshift where serial = i.z_response_serial),
i.compute_time, i.WKB_Levin_elapsed, i.analytic_compute_time from QuadSourceIntegral i"""


def read(stem):
    rows = {}
    for shard in sorted(Path(sys.argv[1]).glob(f"{stem}-shard*.sqlite")):
        db = sqlite3.connect(f"file:{shard}?mode=ro&immutable=1", uri=True)
        for *key, total, levin, analytic in db.execute(SQL):
            assert tuple(key) not in rows
            rows[tuple(key)] = (total, levin, analytic or 0.0)
        db.close()
    return rows


for name in sys.argv[2:]:
    a, b = read(f"consistent-eos-04-{name}"), read(f"phase-arrays-02-{name}")
    assert set(a) == set(b)
    print(name)
    for kind, has in (("with a Levin part", True), ("without", False)):
        keys = [k for k in a if (a[k][1] is not None) == has]
        assert all((b[k][1] is not None) == has for k in keys)
        ratio = [a[k][0] / b[k][0] for k in keys]
        excess = [b[k][0] - a[k][0] for k in keys if b[k][0] > a[k][0]]
        print(
            f"  {kind}: {len(keys)} rows; compute_time {fsum(a[k][0] for k in keys):.2f} -> "
            f"{fsum(b[k][0] for k in keys):.2f} s; analytic {fsum(a[k][2] for k in keys):.2f} -> "
            f"{fsum(b[k][2] for k in keys):.2f} s; longest {max(a[k][0] for k in keys):.3f} -> "
            f"{max(b[k][0] for k in keys):.3f} s; before/after min {min(ratio):.2f} median "
            f"{median(ratio):.2f} max {max(ratio):.2f}; slower {len(excess)}, by {fsum(excess):.2f} s in all "
            f"and {max(excess, default=0):.3f} at most"
        )
