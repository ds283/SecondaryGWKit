"""What does a point cost in arrays of different lengths? array_size.py CALL.pkl, one captured Levin call."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

r = load("harness26").load_record(Path(sys.argv[1]))
lo, hi = r["x_span"]
rng = np.random.default_rng(3)
for size in (1, 12, 44, 176, 1000, 10000):
    cost = []
    for f in (r["f"][0], *r["theta"].values()):
        repeats = max(3, 4000 // size)
        grids = [rng.uniform(lo, hi, size) for _ in range(repeats)]
        t = time.perf_counter()
        for x in grids:
            f(x)
        cost.append(1e6 * (time.perf_counter() - t) / size / repeats)
    print(f"arrays of {size:5d}: " + ", ".join(f"{n} {c:.1f}" for n, c in zip(("f", *r["theta"]), cost)) + " us a point")  # fmt: skip
