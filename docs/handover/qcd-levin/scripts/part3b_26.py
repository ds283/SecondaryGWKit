"""handover prompt 26: the converged and failing groups of the sub-intervals just below P4.253e+07 in the replayed
rows, by max_depth and phase_limited (replay26.py's call records). Usage: python -B part3b_26.py"""
import json, math
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
z_p = 42533685.4
c = Counter()
for p in sorted((ROOT / "out" / "replay").glob("*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        for x in r["calls"]:
            if x["kind"] != "group":
                continue
            ub = float.fromhex(x["x_span"][1])
            if abs(ub - math.log1p(z_p)) > 1e-6:
                continue
            c[(x["converged"], x["phase_limited"], x["max_depth"] == 20)] += 1
print("sub-intervals just below P4.253e+07 (span's top within 1e-6 of log1p(4.2533685e7)), group calls by")
print("(converged, phase_limited, max_depth == 20): count")
for k, v in sorted(c.items()):
    print(" ", k, v)
