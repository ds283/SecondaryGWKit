"""handover prompt 29, Part B: what each cell will score (rows, midpoints, quarter points), by g29_prod.py's own `choose`;
nothing is solved for G at a scored point.   python -B g29_counts.py MODEL OUT.json"""

import json
import sys

import g29_common as G
import g29_prod as B

out = {}
for k in G.KS:
    c = B.Cell(sys.argv[1], k)
    c.choose()
    out[repr(k)] = dict(rows=len(c.rows), midpoints=len(c.mi), quarters=len(c.quarter), sources=len(c.src),
                        pairs=sum(z > r for r in c.rows for z in c.mid), tops=sorted(c.phases))
    print(k, out[repr(k)], flush=True)
json.dump(out, open(sys.argv[2], "w"))
