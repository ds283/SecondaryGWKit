"""handover prompt 15, step 3: the shape of one A3 v2 QuadSourceIntegral row's metadata (a seam-band row with the most
sub-intervals in shard 0), and the table's columns. Read-only (sqlite3 mode=ro); stdlib only.
usage: ./venv/bin/python -I peek_metadata.py SHARD0.sqlite"""
import json
import sqlite3
import sys

c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print("columns:", [r[1] for r in c.execute("pragma table_info(QuadSourceIntegral)")])
best = None
for serial, md in c.execute("select serial, metadata from QuadSourceIntegral"):
    m = json.loads(md)
    n = len(m["partition"]["subintervals"])
    if best is None or n > best[0]:
        best = (n, serial, m)
n, serial, m = best
print(f"serial {serial}: {n} sub-intervals; metadata keys {sorted(m)}")
for k, v in m.items():
    if k == "partition":
        print(f"-- partition keys {sorted(v)}")
        for kk, vv in v.items():
            if kk != "subintervals":
                print(f"   {kk}: {json.dumps(vv)[:600]}")
        print(f"   subintervals[-1]: {json.dumps(v['subintervals'][-1])[:1500]}")
    else:
        print(f"-- {k}: {json.dumps(v)[:800]}")
