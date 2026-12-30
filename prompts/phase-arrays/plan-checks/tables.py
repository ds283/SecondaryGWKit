"""The same Levin calls on 11-point interpolation tables built from the array functions. Needs prototype.patch. tables.py FOLDER"""

import sys
import time
from pathlib import Path

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
import tabulated
from profile_levin import load

H = load("harness26")
from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

tabulated.Table.sample = lambda self, f: f(self.x.ravel()).reshape(self.x.shape)
built = solved = 0.0
for path in sorted(Path(sys.argv[1]).glob("c00[2-5].pkl")):
    r = H.load_record(path)
    t0 = time.perf_counter()
    f, theta, n = tabulated.tabulate(r, 11)
    t1 = time.perf_counter()
    data = adaptive_levin_sincos(r["x_span"], f, theta=theta, **r["kw"])
    t2 = time.perf_counter()
    built, solved = built + t1 - t0, solved + t2 - t1
    print(f"{r['kw']['notify_label'].rsplit(' ', 1)[1]}: {n} points; tables {t1 - t0:.2f} s, solver {t2 - t1:.2f} s, relative change {data['value'] / r['value'] - 1:+.1e}")  # fmt: skip
print(f"all four: tables {built:.2f} s, solver {solved:.1f} s")
