"""Can the rows of one (k, q, r) at different response redshifts share work? other_rows.py FOLDER_A FOLDER_B, the
captured Levin calls of two such rows. If G(z', z) = A(z') sin(theta(z') + d(z)) B(z), then at the same z' the ratio of
the two rows' amplitudes and the difference of their phases do not depend on z'. Prints how far each is from constant.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

H = load("harness26")
found = []
for folder in sys.argv[1:3]:
    for path in sorted(Path(folder).glob("c*.pkl")):
        r = H.load_record(path)
        active = r["theta"]["theta"].__closure__[0].cell_contents
        if len(active) == 3:
            found.append((r["x_span"], dict(zip("Gqr", (f for _, f in active)))))
            break
(span_a, a), (span_b, b) = found
lo, hi = max(min(span_a), min(span_b)), min(max(span_a), max(span_b))
x = np.linspace(lo, hi, 4001)
print(f"log(1+z') from {lo:.3f} to {hi:.3f}; the two rows' spans {span_a}, {span_b}")
ratio = a["G"].value(x) / b["G"].value(x)
print(
    f"A_G ratio {np.median(ratio):.6g}, spread {np.ptp(ratio) / abs(np.median(ratio)):.1e} of it"
)
for name in "Gqr":
    d = a[name].phase.theta_mod_2pi(x, x_is_log=True) - b[name].phase.theta_mod_2pi(x, x_is_log=True)  # fmt: skip
    d = np.angle(np.exp(1j * (d - d[0])))
    size = np.ptp(a[name].phase.raw_theta(x, x_is_log=True))
    print(f"theta_{name}: difference of the rows constant to {np.ptp(d):.1e} rad, while theta_{name} runs through {size:.3g} rad")  # fmt: skip
