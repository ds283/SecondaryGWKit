"""How much stored time do the rows of one (k, q, r) share out? rows_per_triple.py SHARD.sqlite ..., read only."""

import sqlite3
import sys
from collections import defaultdict

times = defaultdict(list)
for path in sys.argv[1:]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    for k, q, r, t in db.execute(
        "SELECT k_wavenumber_exit_serial, q_wavenumber_exit_serial, r_wavenumber_exit_serial, compute_time"
        " FROM QuadSourceIntegral"
    ):
        times[(k, q, r)].append(t)
total = sum(map(sum, times.values()))
longest = sum(map(max, times.values()))
print(
    f"{len(times)} triples, {sum(map(len, times.values()))} rows, {total / 3600:.1f} h of work; "
    f"the longest row of each triple adds up to {longest / 3600:.2f} h, 1/{total / longest:.0f} of it"
)
