"""The electroweak region: does the pressure fit get w right, and what does weighting the trace anomaly cost?
Unknown g_p; targets g_rho, g_s (relative) and D = 12(g_rho - g_s) = g_p' (relative to g_rho, weight lam).
"""

import sys, numpy as np
from math import log
from scipy.interpolate import BSpline
from scipy.integrate import cumulative_trapezoid

LMF = "/Users/ds283/Documents/Code/ChamPBH/.documents/peakewsurf-kicking-function/data/laine_meyer_eos15_standardmodel.dat"
T, g, eg, s, es = np.loadtxt(sys.argv[1]).T
i0, i1 = np.searchsorted(T, [1.01e-2, 1e7])
T, g, eg, s = [a[i0:i1] for a in (T, g, eg, s)]
X = np.log(T)
D = 12 * (g - s)
LM = np.genfromtxt(LMF)
LM = LM[np.r_[True, np.diff(LM[:, 0]) > 0]]
lT = LM[:, 0] * 1e-3
lx = np.log(lT)
lG, lS, lw, lc = LM[:, 7], LM[:, 8], LM[:, 5], LM[:, 6]
print(
    "Laine-Meyer's own consistency: rho rebuilt from g_s with d rho = T ds, from 10 MeV"
)
q = lT > 1e-2
a = lx[q]
S = lS[q] * np.exp(3 * a)
rho = lG[q][0] * np.exp(4 * a[0]) + (4 / 3) * (
    S * np.exp(a)
    - S[0] * np.exp(a[0])
    - cumulative_trapezoid(S * np.exp(a), a, initial=0)
)
r = rho / np.exp(4 * a) / lG[q] - 1
for t in (0.1, 0.2, 1, 10, 30, 50, 80, 100, 160, 300, 1000):
    i = int(np.argmin(abs(lT[q] - t)))
    print("   %6.4g %+.1e" % (lT[q][i], r[i]))
k = 6
f = lambda a, b, h: np.linspace(log(a), log(b), max(2, int(round(log(b / a) / h)) + 1))[
    :-1
]
t = np.r_[
    f(T[0], 0.08, 0.4)[1:],
    f(0.08, 0.5, 0.1),
    f(0.5, 20, 0.4),
    f(20, 400, 0.2),
    f(400, 1e4, 0.6),
    f(1e4, T[-1], 2.5),
]
t = np.r_[[X[0]] * (k + 1), t, [X[-1]] * (k + 1)]
B = BSpline(t, np.eye(len(t) - k - 1), k)
B0, B1 = B(X), B.derivative()(X)
wT = 4 * s / 3 / g - 1
R = {}
print(
    "\nlam: largest |g_rho/table-1|, in quoted errors; largest |w - w_table| 0.13-1 GeV, 5-1000 GeV"
)
for lam in (0, 0.1, 0.3, 1, 3, 10):
    A = np.r_[
        (B0 + B1 / 3) / g[:, None], (B0 + B1 / 4) / s[:, None], lam * B1 / g[:, None]
    ]
    c, *_ = np.linalg.lstsq(A, np.r_[np.ones(2 * len(X)), lam * D / g], rcond=None)
    P = BSpline(t, c, k)
    p, d, d2 = P(X), P.derivative()(X), P.derivative(2)(X)
    G, Sx = p + d / 3, p + d / 4
    w = p / G / 3
    cs = 1 / (3 + (d + d2 / 4) / Sx)
    R[lam] = (w, cs, G)
    e = abs(G / g - 1)
    q1, q2 = (T > 0.13) & (T < 1), (T > 5) & (T < 1000)
    print(
        "%5.3g  g %.2e @%.3g, %.2f err | w %.4f, %.4f @%.3g | rms g %.1e"
        % (
            lam,
            e.max(),
            T[e.argmax()],
            (abs(G - g) / eg)[T < 1e4].max(),
            abs(w - wT)[q1].max(),
            abs(w - wT)[q2].max(),
            T[q2][abs(w - wT)[q2].argmax()],
            np.sqrt((e**2).mean()),
        )
    )
print(
    "\n T      w: table  LM  | lam="
    + " ".join("%6.3g" % l for l in R)
    + " | cs2: LM | lam=... | g/table-1"
)
for x in (
    0.144,
    0.18,
    0.2,
    0.3,
    1,
    10,
    20,
    30,
    40,
    50,
    60,
    80,
    100,
    135,
    160,
    200,
    300,
):
    i = int(np.argmin(abs(T - x)))
    print(
        "%6.3g %.4f %.4f | " % (T[i], wT[i], np.interp(X[i], lx, lw))
        + " ".join("%.4f" % v[0][i] for v in R.values())
        + " | %.4f | " % np.interp(X[i], lx, lc)
        + " ".join("%.4f" % v[1][i] for v in R.values())
        + " | "
        + " ".join("%+.4f" % (v[2][i] / g[i] - 1) for v in R.values())
    )

print(
    "\nWEIGHTED BY WHAT IS KNOWN: g_rho and g_s by the table's quoted errors, D/g_rho by mu (dw = mu/9)"
)
R = {}
for mu in (0.1, 0.03, 0.01, 0.003):
    A = np.r_[
        (B0 + B1 / 3) / eg[:, None],
        (B0 + B1 / 4) / (es_ := eg * s / g)[:, None],
        B1 / (mu * g)[:, None],
    ]
    c, *_ = np.linalg.lstsq(A, np.r_[g / eg, s / es_, D / (mu * g)], rcond=None)
    P = BSpline(t, c, k)
    p, d, d2 = P(X), P.derivative()(X), P.derivative(2)(X)
    G, Sx = p + d / 3, p + d / 4
    w, cs = p / G / 3, 1 / (3 + (d + d2 / 4) / Sx)
    R[mu] = (w, cs, G)
    e = abs(G / g - 1)
    v = abs(G - g) / eg
    q1, q2, q3 = (T > 0.13) & (T < 1), (T > 5) & (T < 1000), (T > 0.05) & (T < 1e4)
    print(
        "mu %.3g  g %.2e @%.3g; largest in quoted errors %.2f @%.3g | |w-w_table| %.4f, %.4f @%.3g | |w-w_LM| 5-1000 GeV %.4f | min cs2 %.4f | cs2 turning pts %d"
        % (
            mu,
            e.max(),
            T[e.argmax()],
            v.max(),
            T[v.argmax()],
            abs(w - wT)[q1].max(),
            abs(w - wT)[q2].max(),
            T[q2][abs(w - wT)[q2].argmax()],
            abs(w - np.interp(X, lx, lw))[q2].max(),
            cs[q3].min(),
            (np.diff(np.sign(np.diff(cs[q3]))) != 0).sum(),
        )
    )
print(
    " T      w: table  LM | mu="
    + " ".join("%6.3g" % l for l in R)
    + " | cs2 LM | mu=... | g/table-1"
)
for x in (
    0.0102,
    0.05,
    0.144,
    0.18,
    0.3,
    1,
    10,
    20,
    30,
    50,
    80,
    135,
    160,
    300,
    1000,
    1e5,
    9e6,
):
    i = int(np.argmin(abs(T - x)))
    print(
        "%6.3g %.4f %.4f | " % (T[i], wT[i], np.interp(X[i], lx, lw))
        + " ".join("%.4f" % v[0][i] for v in R.values())
        + " | %.4f | " % np.interp(X[i], lx, lc)
        + " ".join("%.4f" % v[1][i] for v in R.values())
        + " | "
        + " ".join("%+.4f" % (v[2][i] / g[i] - 1) for v in R.values())
    )
