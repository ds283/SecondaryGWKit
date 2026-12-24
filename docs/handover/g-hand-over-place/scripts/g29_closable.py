"""
handover prompt 29: how deep a stationary point of G-q+r can be when (k, q, r) closes a triangle (`T-first`, k = 1, q = 10, r = 12, does not). Exact Bessel rates, no fixture.
k = 1; r = q + d, 0 <= d <= 1, q + r >= 1. Sign as in review/r6: rate_G + c_s q f(x_q) - c_s r f(x_r).  -> out/closable.txt
"""

from math import log, sqrt

import numpy as np
from scipy.special import jv, yv

rate = lambda nu, x: 2 / (np.pi * x * (jv(nu, x) ** 2 + yv(nu, x) ** 2))


def deepest(b, d, q, T):
    cs = sqrt((1 - b) / (3 * (1 + b)))
    r = q + d

    def f3(x):  # beyond 1e4 the rate is 1 - (nu^2 - 1/4)... /(2 x^2), written out to keep q f - r f accurate
        nu, big = 1.5 + b, x > 1e3
        return np.where(big, 1 - (4 * nu * nu - 1) / (8 * x * x), rate(nu, np.minimum(x, 1e3)))

    v = rate(0.5 + b, T) + cs * (q * f3(cs * q * T) - r * f3(cs * r * T))
    i = np.where(np.sign(v[1:]) != np.sign(v[:-1]))[0]
    if not len(i):
        return None
    t = T[i[-1]]
    return log(t / (1 + b)), log(q * t / (1 + b)), len(i)


if __name__ == "__main__":
    T = np.geomspace(1e-8, 1e3, 12001)
    out = ["control, T-first (d = 2, q = 10): b = 0.2 -> N_G, N_q, zeros: " + str(deepest(0.2, 2.0, 10.0, T))]
    for b in (0.0, 0.05, 0.1, 0.2, 0.3):
        hit = [(h[0], d, q, h[1], h[2]) for d in np.linspace(0, 1, 21) for q in np.geomspace(max(1e-2, (1 - d) / 2), 1e5, 71) if (h := deepest(b, d, q, T))]
        # the same with T's phase already on at its hand-over, N_q >= 1
        on = [h for h in hit if h[3] >= 1.0]
        for name, s in (("any depth of T", hit), ("N_q >= 1", on)):
            out.append(f"b = {b:g}, {name}: " + (f"{len(s)} of 1491 triples have a point; the deepest is at N_G = {max(s)[0]:.3f} (r - q)/k = {max(s)[1]:.2f}, q/k = {max(s)[2]:.4g}, N_q = {max(s)[3]:.2f}" if s else "none of 1491 triples"))
    print("\n".join(out))
    open("../out/closable.txt", "w").write("\n".join(out) + "\n")
