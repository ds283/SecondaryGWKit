"""handover prompt 29: is a cell of the re-run bit-identical to the original, timings and provenance apart?   python -B g29_same_cell.py A.json B.json"""

import gzip
import json
import sys
from pathlib import Path


def cell(p):
    p = Path(p)
    h = json.loads(p.read_text())
    raw = gzip.decompress(p.with_name(h["data"]).read_bytes())
    return h, raw


(a, x), (b, y) = map(cell, sys.argv[1:3])
print("data, uncompressed:", len(x), len(y), "bytes, identical" if x == y else "DIFFERENT")
keys = sorted(set(a) | set(b))
print("header keys that differ:", [k for k in keys if a.get(k) != b.get(k)], "(seconds, provenance and rerun may)")
print("replaced:", b.get("rerun", {}).get("replaced"))
