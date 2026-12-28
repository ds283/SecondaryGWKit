"""Prompt 01's prototype of the fit (imported by prototype_knots.py and prototype_cosmology.py; argv[1] is the table)."""

import sys, numpy as np, time
from math import log, exp
from bisect import bisect_right
from scipy.interpolate import BSpline, PPoly

T, g, eg, s, es = np.loadtxt(sys.argv[1]).T
X = np.log(T)
TJ = 1e-2
G0, S0 = g[0], s[0]
dep = np.argmax((abs(g / G0 - 1) > 0) | (abs(s / S0 - 1) > 0))
TC = T[dep - 1]
f = lambda a, b, h: np.linspace(log(a), log(b), max(2, int(round(log(b / a) / h)) + 1))[
    :-1
]


def dlog(v):  # two one-sided pieces, split where the table changes treatment
    lo = T < TJ
    o = np.empty_like(v)
    o[lo] = np.gradient(np.log(v[lo]), X[lo], edge_order=2)
    o[~lo] = np.gradient(np.log(v[~lo]), X[~lo], edge_order=2)
    return o


rg, rs = dlog(g), dlog(s)
wH = (4 + rg) / (3 + rs) - 1
lo_ = (T < TJ) & (X > log(TC))
cH = wH + np.gradient(np.where(lo_, wH, np.nan), X) / (4 + rg)


def fit(
    hl=0.25, hq=0.1, he=0.2, mu=0.03, k=6, hr=0.4, h1=0.35, h2=0.35, nu=1e-4, off=0.0
):
    mid = np.r_[
        f(TC, 8e-4, hl),
        f(8e-4, 0.02, h1),
        f(0.02, 0.08, hr),
        f(0.08, 0.5, hq),
        f(0.5, 20, hr),
        f(20, 400, he),
        f(400, 1e4, 0.6),
        f(1e4, T[-1], 2.5),
    ]
    if off:
        mid[1:] = mid[1:] + off * np.diff(np.r_[mid, X[-1]])[1:] * (mid[1:] > log(0.02))
    t = np.r_[log(TC) - np.arange(k, 0, -1) * 0.3, mid, [X[-1]] * (k + 1)]
    n = len(t) - k - 1
    m = X >= log(TC)
    x = X[m]
    B = BSpline(t, np.eye(n), k)
    B0, B1, B2 = B(x), B.derivative()(x), B.derivative(2)(x)
    th = np.r_[
        log(TC) - np.arange(k, 0, -1) * 0.3,
        f(TC, 8e-4, hl),
        f(8e-4, TJ, h2),
        log(TJ) + np.arange(0, k + 1) * 0.3,
    ]
    nh = len(th) - k - 1
    Hb = BSpline(th, np.eye(nh), k, extrapolate=False)
    H = np.nan_to_num(Hb(x))
    H1 = np.nan_to_num(Hb.derivative()(x))
    keep = [j for j in range(nh) if th[j + k + 1] <= log(TJ) + 1e-12]
    cp = np.r_[np.full(k, G0), np.zeros(n - k)]
    ch = np.r_[np.full(k, S0 - G0), np.zeros(nh - k)]
    vp = np.arange(k, n)
    vh = [j for j in keep if j >= k]
    a, b, ea, eb, wt = g[m], s[m], eg[m], es[m], wH[m]
    up = x >= log(TJ)
    Z = np.zeros_like(H)
    gP, sP, sH = B0 + B1 / 3, B0 + B1 / 4, H
    g1, s1, s1H = B1 + B2 / 3, B1 + B2 / 4, H1
    R = [
        (gP / ea[:, None], Z, a / ea),
        (sP / eb[:, None], sH / eb[:, None], b / eb),
        ((B1 / (mu * a)[:, None])[up], Z[up], (12 * (a - b) / (mu * a))[up]),
    ]
    if nu:
        # (4+g'/g)=(1+w)(3+gs'/gs), linear in g',gs' with the table's g, gs: error 3 nu in it is nu in w
        d = ~up
        W = (1 + wt)[:, None]
        R.append(
            (
                ((g1 / a[:, None] - W * s1 / b[:, None]) / (3 * nu))[d],
                ((-W * s1H / b[:, None]) / (3 * nu))[d],
                ((3 * (1 + wt) - 4) / (3 * nu))[d],
            )
        )
    AP = np.vstack([r[0] for r in R])
    AH = np.vstack([r[1] for r in R])
    y = np.concatenate([r[2] for r in R]) - AP @ cp - AH @ ch
    c, *_ = np.linalg.lstsq(np.c_[AP[:, vp], AH[:, vh]], y, rcond=None)
    cp[vp] = c[: len(vp)]
    ch[vh] = c[len(vp) :]
    return BSpline(t, cp, k), BSpline(th, ch, k, extrapolate=False), len(c)


def ev(P, H, x):
    d = [(P.derivative(i) if i else P)(x) for i in range(4)]
    e = [np.nan_to_num((H.derivative(i) if i else H)(x)) for i in range(3)]
    G = d[0] + d[1] / 3
    G1 = d[1] + d[2] / 3
    G2 = d[2] + d[3] / 3
    S = d[0] + d[1] / 4 + e[0]
    S1 = d[1] + d[2] / 4 + e[1]
    S2 = d[2] + d[3] / 4 + e[2]
    r, q = G1 / G, S1 / S
    r1 = G2 / G - r * r
    q1 = S2 / S - q * q
    w = (4 + r) / (3 + q) - 1
    w1 = (r1 * (3 + q) - (4 + r) * q1) / (3 + q) ** 2
    return G, S, w, w + w1 / (4 + r)
