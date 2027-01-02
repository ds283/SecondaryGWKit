"""
handover prompt 29a, Q11: a missed call made again with T handed over at another depth, by c29a_refs.py unedited (same readings, same
stretches). Only the depth in c29a_row.PLACES["new"] is changed; G stays at N = 0. The row at today's places is not made again.

    python -B c29a_depth.py --depth N|today --case CASE.json --out OUT.json
"""

import sys

import c29a_refs as F
import c29a_row as R

i = sys.argv.index("--depth")
depth = sys.argv[i + 1]
del sys.argv[i : i + 2]
R.PLACES["new"] = ("today" if depth == "today" else float(depth), "joined(0)", "N")
real = R.row
R.row = lambda m, k, q, r, z, place, stored=None: real(m, k, q, r, z, "new") if place == "new" else (dict(not_made=f"c29a_depth.py, T at {depth}"), None, None)
F.main()
