"""Condition 2 of the ruling on deviation 16: the corrected function against the shipped one and against an independent unwrapping. -> out/turns_test.txt"""
import numpy as np
from math import pi
from scipy.special import jv, yv
import g29_fix_turns as T

rng = np.random.default_rng(29)
for nu in (0.5, 0.7, 0.5 + (1 - 3 * T.X.TQ.w_of_b(0.2)) / (1 + 3 * T.X.TQ.w_of_b(0.2)), 1.5, 1.7):
    x = np.sort(np.concatenate([10 ** rng.uniform(-5, 6, 200000), np.linspace(0.05, 1.0, 20001), 0.5 + np.arange(-50, 51) * 2.0**-53]))
    g = np.concatenate([np.geomspace(1e-5, 60, 400001), x[x < 60]]); g.sort()
    true = np.unwrap(np.arctan2(jv(nu, g), -yv(nu, g)))
    ref = lambda v: np.interp(v, g, true)
    right = wrong = raises = differ = corr_bad = 0
    hi_wrong = 0.0; hi_raise = 0.0; other = 0
    for v in map(float, x):
        try:
            s = T.shipped(nu, v)
        except AssertionError:
            s = None; raises += 1; hi_raise = max(hi_raise, v)
        try:
            c = T.corrected(nu, v)
        except AssertionError:
            c = None
        if s is not None:
            ok = v >= 60 or abs(s[1] - ref(v)) < 1
            if ok:
                right += 1
                differ += c is None or any(float(p).hex() != float(q).hex() for p, q in zip(s, c))
            else:
                wrong += 1; hi_wrong = max(hi_wrong, v)
            if c is not None:  # amplitude, rate and dln m/dx, right count or not
                other += any(float(s[i]).hex() != float(c[i]).hex() for i in (0, 2, 3))
        if c is not None and v < 60:
            corr_bad += abs(c[1] - ref(v)) >= 1e-6
    print(f"nu={nu:.17g}: {len(x)} x from 1e-5 to 1e6; shipped: count right {right}, silently wrong {wrong} (largest x {hi_wrong:.5g}), raises {raises} (largest x {hi_raise:.5g})")
    print(f"    corrected against shipped where the count is right: {differ} differ in any of the four values; amplitude, rate, dln m/dx differ at {other} of all points shipped returns; corrected phase off the unwrapped one at {corr_bad}")
nu = 0.7
v = 0.5 + np.arange(-2000, 2001) * 2.0**-53
p = np.array([T.corrected(nu, float(q))[1] for q in v])
print("nu=0.7 through x=0.5, 4001 neighbouring doubles: largest step", np.abs(np.diff(p)).max(), "end to end", p[-1] - p[0], "expected", T.corrected(nu, .5)[2] * (v[-1] - v[0]))
v = np.geomspace(1e-5, 60, 200001)
p = np.array([T.corrected(nu, float(q))[1] for q in v])
print("nu=0.7 from 1e-5 to 60, 200001 points: smallest step", np.diff(p).min(), "(increasing)" if (np.diff(p) > 0).all() else "NOT INCREASING", "largest step over rate*dx", (np.diff(p) / np.diff(v) / np.array([T.corrected(nu, float(q))[2] for q in v])[:-1]).max())
