"""qcd-consistent-eos prompt 05, added after it: is the ripple in G, or in how G is split into an amplitude and a phase?

G = A sin(theta) leaves G's partner A cos(theta) free. Production's is smooth on the response's side of the step in H.
Here the partner C of every stored row is replaced by p C + q G, which leaves G as it is, with p and q the two constants
that make ln A differ from the row just above the step by a constant. splined_g.py's test then runs again, unchanged.
Last, production's own phase is rebuilt between the nodes from the smooth pair.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/certification-05/laptop_recheck/smooth_pair.py FOLDER N
FOLDER is splined_g.py's, after its first step; N is 0, 1 or 2.
"""

import sys
from math import log1p, pi, remainder

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.optimize import least_squares

FOLDER, N = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", FOLDER, str(N)]
print("## production's pair")
import splined_g as G  # runs case N with the stored values

ABOVE = 42781589.6624478  # the response just above the step
title, z_r, qi, lo, hi, store = G.CASES[N]
key, above = (min(G.Gs, key=lambda q: abs(q - z)) for z in (z_r, ABOVE))
smooth = {z: v["amplitude"] for z, v in G.Gs[above] if v["amplitude"] is not None}
rows = sorted((z, v) for z, v in G.Gs[key] if v["amplitude"] is not None and G.ZS < z < 1.187e10)  # fmt: skip
z = np.array([a for a, _ in rows])
A = np.array([v["amplitude"] for _, v in rows])
th = np.array([v["theta_mod_2pi"] for _, v in rows])
g, c = A * np.sin(th), A * np.cos(th)
both = np.array([a in smooth for a in z])
ref = np.log([smooth[a] for a in z[both]])


def off(x):
    d = 0.5 * np.log(g**2 + ((1 + x[0]) * c + x[1] * g) ** 2)[both] - ref
    return d - d.mean()


p, q = least_squares(lambda x: 1e6 * off(x), [0.0, 0.0], x_scale=1e-3, xtol=1e-15, ftol=1e-15, gtol=1e-15).x  # fmt: skip
c1 = (1 + p) * c + q * g
A1, th1 = np.hypot(g, c1), np.arctan2(g, c1)
print(f"\n## the pair that is smooth above the step: p = 1 {p:+.3e}, q = {q:+.3e}, from {both.sum()} nodes")  # fmt: skip
print(f"  ln A less that of the row just above the step, largest: production's pair {abs(off([0, 0])).max():.2e}, this one {abs(off([p, q])).max():.1e}")  # fmt: skip
print(f"  G at the nodes moves by {np.abs(A1 * np.sin(th1) - g).max() / A.max():.1e} of its largest")  # fmt: skip
G.Gs[key] = [(a, {"amplitude": x, "theta_mod_2pi": y}) for a, x, y in zip(z, A1, th1)]
G.case(z_r, qi, lo, hi)

print("\n## production's phase between the nodes, from the smooth pair")
a, b = log1p(lo), log1p(hi)
u = np.log1p(z)
use = (u >= a) & (u <= b)
u, th, th1 = u[use], th[use], th1[use]
fine = np.linspace(u[0], u[-1], 240001)
out = G.run(np.array([0.0, 0, 0, 0, 1, 0, 0]), -1.0, G.lk, G.lk, -1, -1, b, [*fine])
kt = np.array([out[v][6] for v in fine])
ktn = CubicSpline(fine, kt)(u)


def residual(t):
    r = t - ktn
    return np.unwrap([r[0] + remainder(x - r[0], 2 * pi) for x in r])


r, r1 = residual(th), residual(th1)
r += 2 * pi * round((r1[0] - r[0]) / (2 * pi))
smooth_phase = make_interp_spline(u, r1, k=3)(fine) + kt
s, co = np.sin(smooth_phase), np.cos(smooth_phase)
wiggle = np.arctan2(s, (co - q * s) / (1 + p)) - np.arctan2(s, co)
wiggle -= 2 * pi * np.round(wiggle / (2 * pi))
phase = smooth_phase + wiggle
splined = make_interp_spline(u, r, k=3)(fine) + kt
print(f"  at the nodes the rebuilt phase is production's to {abs(CubicSpline(fine, phase - kt)(u) - r).max():.1e} rad")  # fmt: skip
print(
    "  z            rate of the phase [rad per e-fold]                rad between     its wiggle     production's spline"
)
print(
    "               smooth pair   production's, least and greatest    nodes, median   [rad]          is wrong by [rad]"
)
rate, rate1 = (np.gradient(x, fine) for x in (phase, smooth_phase))
sign = np.sign(rate1[0])
for z0, z1 in ((lo, 5e7), (5e7, 1e8), (1e8, 2e8), (2e8, 4e8), (4e8, 1.83e9)):
    m = (fine > log1p(z0)) & (fine < log1p(z1))
    m[:3] = m[-3:] = False
    if m.sum() < 10:
        continue
    n = (u > log1p(z0)) & (u < log1p(z1))
    ratio = rate[m] / rate1[m]
    w = wiggle[m]
    gap = np.median(np.abs(np.diff((r + ktn)[n])))
    print(f"  {z0:.2e} to {z1:.2e}  {abs(rate1[m]).mean():8.1f}   {ratio.min():.5f} to {ratio.max():.5f} of that {gap:18.2f} {np.ptp(w) / 2:16.2e} {abs(splined - phase)[m].max():18.2e}")  # fmt: skip
print(
    f"  it never turns back: {bool((sign * rate[3:-3] > 0).all())}; total growth {abs(phase[-1] - phase[0]):.0f} rad"
)
