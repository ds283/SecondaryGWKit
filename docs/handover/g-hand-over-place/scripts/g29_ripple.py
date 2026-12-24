"""
handover prompt 29, an off-list check: is the consumer's error on QCD rows below a declared discontinuity of H the
2 theta ripple of the exact amplitude, unresolved by the source grid? For sources above the discontinuity, ln A at a row
below it less ln A at a row above it is fitted by a + b cos(2 theta) + c sin(2 theta), theta the phase at the
row above. References only (numerical down to the row nearest 6, then the exact phase).  python -B g29_ripple.py CELL.json...
"""

import sys

import numpy as np

import g29_read as R

for path in sys.argv[1:]:
    d = R.load(path)
    z = np.array(d["mid"]["z"])
    rows = d["rows"]
    for u, ratio in d["head"]["jumps"]:
        zu = np.expm1(u)
        below = [r for r, q in enumerate(rows) if q["z"] < zu]
        above = [r for r, q in enumerate(rows) if q["z"] > zu and q["N"] > 1]
        if not below or not above:
            continue
        b, a = below[-1], above[-1]
        m = (z > rows[a]["z"]) & np.isfinite(d["ref"][str(a)]["A"]) & np.isfinite(d["ref"][str(b)]["A"])
        y = np.log(d["ref"][str(b)]["A"][m] / d["ref"][str(a)]["A"][m])
        t = R.theta_ref(d, a)[m]
        X = np.column_stack([np.ones(m.sum()), np.cos(2 * t), np.sin(2 * t)])
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        print(f"{d['model']} k={d['k_inv']:.3e} discontinuity z={zu:.4e} H ratio-1 {ratio - 1:.3e}; rows N={rows[a]['N']:.2f}, {rows[b]['N']:.2f}: "
              f"ln A ratio varies by +-{np.ptp(y) / 2:.3e}, 2 theta amplitude {np.hypot(*c[1:]):.3e}, left after the fit {np.abs(y - X @ c).max():.1e} ({m.sum()} sources)")
