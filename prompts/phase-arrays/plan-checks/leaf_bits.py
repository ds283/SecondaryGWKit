"""Every callable the Levin solver is handed: the same bits on an array as point by point? Needs prototype.patch.

leaf_bits.py FOLDER, a folder of Levin calls saved by docs/one-loop-planning/levin-profile/profile_levin.py capture.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

import AdaptiveLevin.levin_quadrature as LQ

H = load("harness26")
rng = np.random.default_rng(2)
for path in sorted(Path(sys.argv[1]).glob("c*.pkl")):
    r = H.load_record(path)
    a, b = r["x_span"]
    knots = [v for v in (r["kw"].get("knots") or []) if a < v < b]
    x = np.unique(np.concatenate([[a, b], knots[:200], rng.uniform(a, b, 1500)]))
    print(r["kw"]["notify_label"].rsplit(" ", 1)[1], x.size, "points")
    for name, f in [("f_sin", r["f"][0]), ("f_cos", r["f"][1]), *r["theta"].items()]:
        t0 = time.perf_counter()
        scalar = np.array([f(v) for v in x.tolist()])
        t1 = time.perf_counter()
        array = f(x)
        t2 = time.perf_counter()
        for n in range(20):
            f(x[:44] + 1e-9 * n)
        t3 = time.perf_counter()
        print(
            f"   {name:13s} {int((scalar != array).sum())} differ; {1e6 * (t1 - t0) / x.size:.0f} us a point,"
            f" {1e6 * (t3 - t2) / 20 / 44:.1f} in arrays of 44; passes the solver's check: {LQ._detect_vectorized(f, x[5:20])}"
        )
