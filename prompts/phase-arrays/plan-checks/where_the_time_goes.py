"""What is each Levin call's time spent on, with arrays? Needs prototype.patch. where_the_time_goes.py CALL.pkl ..."""

import collections
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

H = load("harness26")
from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

for path in sys.argv[1:]:
    r = H.load_record(Path(path))
    count, spent = collections.Counter(), collections.Counter()

    def timed(name, g):
        def h(x):
            t = time.perf_counter()
            v = g(x)
            key = name + (" array" if isinstance(x, np.ndarray) else " point")
            count[key] += np.size(x)
            spent[key] += time.perf_counter() - t
            return v

        return h

    theta = {n: timed(n, g) for n, g in r["theta"].items()}
    f = [timed("f", g) for g in r["f"]]
    t = time.perf_counter()
    data = adaptive_levin_sincos(r["x_span"], f, theta=theta, **r["kw"])
    t = time.perf_counter() - t
    print(
        f"{r['kw']['notify_label'].rsplit(' ', 1)[1]}: {t:.2f} s, same value {data['value'] == r['value']}; the solver itself {t - sum(spent.values()):.2f} s; "
        + ", ".join(f"{k} {count[k]} in {spent[k]:.2f} s" for k in sorted(spent))
    )
