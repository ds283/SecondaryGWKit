"""The whole range. g_rho=P+P'/3, g_s=P+P'/4+h; h (B-splines supported only below 10 MeV) is the departure from
d rho=T ds once neutrinos decouple. w:=w_H and c^2:=dp/drho along the background, both from energy+entropy conservation.
"""

import sys, numpy as np
from math import log
from scipy.interpolate import BSpline
from scipy.integrate import cumulative_simpson
from CosmologyModels.GenericEOS import QCD_EOS as Q
from Units.Mpc_units import Mpc_units

U = Mpc_units()
E = Q.QCD_EOS(U)
GeV = U.GeV
T, g, eg, s, es = np.loadtxt(sys.argv[1]).T
m = T < 1e13
T, g, eg, s, es = [a[m] for a in (T, g, eg, s, es)]
MU = 0.03  # weight of D = 12(g_rho - g_s) relative to g_rho, above 10 MeV: dw = MU/9
X = np.log(T)
k = 6
TJ = 1.0e-2
f = lambda a, b, h: np.linspace(log(a), log(b), max(2, int(round(log(b / a) / h)) + 1))[
    :-1
]


def model(hl, src=(g, s), hq=0.1, he=0.2, mu=MU, eg=eg, es=es):
    mid = np.r_[
        f(1.2e-5, 8e-4, hl),
        f(8e-4, 0.02, 0.5),
        f(0.02, 0.08, 0.4),
        f(0.08, 0.5, hq),
        f(0.5, 20, 0.4),
        f(20, 400, he),
        f(400, 1e4, 0.6),
        f(1e4, T[-1], 2.5),
    ]
    t = np.r_[[X[0]] * (k + 1), mid, [X[-1]] * (k + 1)]
    n = len(t) - k - 1
    I = np.eye(n)
    B = BSpline(t, I, k)
    B0, B1 = B(X), B.derivative()(X)
    th = np.r_[
        [X[0]] * (k + 1), f(1.2e-5, 8e-4, hl), f(8e-4, TJ, 0.5), [log(TJ)] * 1
    ]  # last knot at the join; keep only splines vanishing there C^(k-1)
    th = np.r_[th, log(TJ) + np.arange(1, k + 1) * 0.3]
    nh = len(th) - k - 1
    H = BSpline(th, np.eye(nh), k, extrapolate=False)
    H0 = np.nan_to_num(H(X))
    keep = [j for j in range(nh) if th[j + k + 1] <= log(TJ) + 1e-12]
    H0 = H0[:, keep]
    a, b = src
    # g_rho and g_s weighted by the table's quoted errors; above 10 MeV D = g_p' as well
    up = T > 1.01e-2
    A = np.r_[
        np.c_[(B0 + B1 / 3) / eg[:, None], 0 * H0],
        np.c_[(B0 + B1 / 4) / es[:, None], H0 / es[:, None]],
        np.c_[B1[up] / (mu * a[up])[:, None], 0 * H0[up]],
    ]
    y = np.r_[a / eg, b / es, 12 * (a - b)[up] / (mu * a[up])]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    P = BSpline(t, c[:n], k)
    ch = np.zeros(nh)
    ch[keep] = c[n:]
    Hs = BSpline(th, ch, k, extrapolate=False)
    d = [P.derivative(i) if i else P for i in range(5)]
    e = [Hs.derivative(i) if i else Hs for i in range(4)]
    z = lambda q, x: np.nan_to_num(q(x))

    def ev(x):
        G = d[0](x) + d[1](x) / 3
        G1 = d[1](x) + d[2](x) / 3
        G2 = d[2](x) + d[3](x) / 3
        S = d[0](x) + d[1](x) / 4 + z(e[0], x)
        S1 = d[1](x) + d[2](x) / 4 + z(e[1], x)
        S2 = d[2](x) + d[3](x) / 4 + z(e[2], x)
        r, q = G1 / G, S1 / S
        r1 = G2 / G - r * r
        q1 = S2 / S - q * q
        w = (4 + r) / (3 + q) - 1
        w1 = (r1 * (3 + q) - (4 + r) * q1) / (3 + q) ** 2
        return G, S, w, w + w1 / (4 + r), 1 / (3 + q), 4 * S / 3 / G - 1

    return ev, n, len(keep)


import warnings

warnings.filterwarnings("ignore")
for hl in (0.15, 0.25, 0.35):
    ev, n, nk = model(hl)
    G, S, w, c2, cs, wn = ev(X)
    lo = T < TJ
    print(
        "low knots %.2f (%d+%d): T<10 MeV g %.1e gs %.1e | whole g %.2e@%.3g gs %.2e@%.3g | above 10 MeV max|w_H-p/rho| %.1e, |dp/drho-1/(3+dlngs)| %.1e | below 20 keV w-1/3 max %.1e, c2-1/3 %.1e | c2 max %.4f"
        % (
            hl,
            n,
            nk,
            abs(G / g - 1)[lo].max(),
            abs(S / s - 1)[lo].max(),
            abs(G / g - 1).max(),
            T[abs(G / g - 1).argmax()],
            abs(S / s - 1).max(),
            T[abs(S / s - 1).argmax()],
            abs(w - wn)[T > 1.02e-2].max(),
            abs(c2 - cs)[T > 1.02e-2].max(),
            abs(w - 1 / 3)[T < 2e-5].max(),
            abs(c2 - 1 / 3)[T < 2e-5].max(),
            c2.max(),
        )
    )
print(
    "knot spacing at QCD, EW: departures from the table, above 10 MeV and below 1e4 GeV"
)
for hq, he in ((0.05, 0.1), (0.1, 0.2), (0.15, 0.3), (0.2, 0.3), (0.35, 0.6)):
    ev, _, _ = model(0.25, hq=hq, he=he)
    G, S, w, c2, cs, wn = ev(X)
    q = (T > 1.02e-2) & (T < 1e4)
    j = (T > 0.05) & (T < 1e4)
    a, b, v = abs(G / g - 1) * q, abs(S / s - 1) * q, abs(G - g) / eg * q
    print(
        "  %.2f %.2f: g %.2e@%.3g gs %.2e@%.3g, quoted errors %.2f@%.3g | w-w_table %.4f@%.3g | min w %.4f min cs2 %.4f | cs2 turning points %d"
        % (
            hq,
            he,
            a.max(),
            T[a.argmax()],
            b.max(),
            T[b.argmax()],
            v.max(),
            T[v.argmax()],
            (abs(w - 4 * s / 3 / g + 1) * q).max(),
            T[(abs(w - 4 * s / 3 / g + 1) * q).argmax()],
            w[j].min(),
            c2[j].min(),
            (np.diff(np.sign(np.diff(c2[j]))) != 0).sum(),
        )
    )
# from here on: prompt 01's prototype, which below 10 MeV also fits the w that energy conservation implies
import prototype_eos

_P, _H, _ = prototype_eos.fit()


def ev(x):
    Gx, Sx, wx, c2x = [np.asarray(v, dtype=float) for v in prototype_eos.ev(_P, _H, x)]
    c = x < log(prototype_eos.TC)
    Gx[c], Sx[c], wx[c], c2x[c] = g[0], s[0], 1 / 3, 1 / 3
    d = _P.derivative()(x) + _P.derivative(2)(x) / 4 + np.nan_to_num(_H.derivative()(x))
    return Gx, Sx, wx, c2x, 1 / (3 + np.where(c, 0, d) / Sx), 4 * Sx / 3 / Gx - 1


LM = np.genfromtxt(
    "/Users/ds283/Documents/Code/ChamPBH/.documents/peakewsurf-kicking-function/data/laine_meyer_eos15_standardmodel.dat"
)
lx = np.log(LM[:, 0] * 1e-3)
print("   T      w new   w LM    QCD w  | c2=dp/drho  1/(3+dlngs)  QCD c2  LM c2")
for t in (
    3e-5,
    6e-5,
    1e-4,
    1.6e-4,
    3e-4,
    6e-4,
    1e-3,
    2e-3,
    5e-3,
    8e-3,
    0.0099,
    0.0105,
    0.02,
):
    x = log(t)
    a = ev(np.array([x]))
    print(
        "%8.2g %.5f %.5f %.5f | %.5f %.5f %.5f %.5f"
        % (
            t,
            a[2][0],
            np.interp(x, lx, LM[:, 5]),
            E.w(t * GeV),
            a[3][0],
            a[4][0],
            E.cs2(t * GeV),
            np.interp(x, lx, LM[:, 6]),
        )
    )
# at fixed z: T from entropy, rho_r; today's anchor
T0 = 2.7255 * U.Kelvin / GeV


def zof(Gs, Gs0, Ts):
    return Ts / T0 * (Gs / Gs0) ** (1 / 3)


# the smallest repair of the two fits: equal relative weights on both, and none on D
_F = [np.array([h(t * GeV) for t in T]) for h in (E.G, E.Gs)]
evF, _, _ = model(0.25, src=_F, mu=1e9, eg=_F[0], es=_F[1])
_f = [np.array([h(t * GeV) for t in T]) for h in (E.G, E.Gs)]
_q = (T > 1.02e-2) & (T < 1e4)
_a = evF(X)
print(
    "the fits made consistent: largest move of g_rho %.2e, g_s %.2e"
    % tuple((abs(_a[i] / _f[i] - 1) * _q).max() for i in (0, 1))
)
xs = np.linspace(log(5e-6), log(1e4), 30001)
Ts = np.exp(xs)
GQ = np.array([E.G(t * GeV) for t in Ts])
SQ = np.array([E.Gs(t * GeV) for t in Ts])
aN = ev(xs)
aF = evF(xs)
lzQ = np.log(zof(SQ, E.Gs(T0 * GeV), Ts))
lrQ = np.log(GQ * Ts**4)


def cmp(a, S0, lab):
    lz = np.log(zof(a[1], S0, Ts))
    lr = np.log(a[0] * Ts**4)
    d = lr - np.interp(lz, lzQ, lrQ)
    print(
        lab,
        "ln rho_r(z) - QCD's:",
        ", ".join(
            "T=%.3g:%+.4f" % (Ts[i], d[i])
            for i in [
                int(np.argmin(abs(Ts - t)))
                for t in (
                    1e-5,
                    1e-4,
                    1e-3,
                    1e-2,
                    0.05,
                    0.1,
                    0.144,
                    0.18,
                    0.3,
                    1,
                    10,
                    50,
                    135,
                    1e3,
                    9e3,
                )
            ]
        ),
    )
    return lz, lr


lzN, lrN = cmp(aN, s[0], "table, its own anchor")
cmp(aN, E.Gs(T0 * GeV) * s[0] / s[0], "table, QCD's anchor ")
cmp(aF, aF[1][0], "fits made consistent ")
# sound phase k int cs deta from z(1 GeV..) with only radiation; k=1e6/Mpc
H0 = 100 * 0.6766 / 299792.458
Or = None
rho0 = np.pi**2 / 30 * T0**4
rhoc = 8.0992e-47 * 0.6766**2  # GeV^4 h^2


def phase(lz, lr, c2, k=1e6):
    keep = lz > np.r_[-np.inf, np.maximum.accumulate(lz)[:-1]]
    full = lz
    lz, lr, c2 = lz[keep], lr[keep], c2[keep]
    z = np.exp(lz)
    H = H0 * np.sqrt(np.pi**2 / 30 * np.exp(lr) / rhoc + 0.311 * z**3)
    f = k * np.sqrt(np.clip(c2, 0, 1)) * z / H
    I = cumulative_simpson(f, x=lz, initial=0)
    return np.interp(full, lz, I[-1] - I)


cQ = np.array([E.cs2(t * GeV) for t in Ts])
wclQ = np.array([E.w(t * GeV) for t in Ts])
P = {
    "new, dp/drho": phase(lzN, lrN, aN[3]),
    "new, 1/(3+dlngs)": phase(lzN, lrN, aN[4]),
    "QCD now": phase(lzQ, lrQ, cQ),
}
print("sound phase, k=1e6/Mpc, rad, at z:")
aLM = np.interp(xs, lx, LM[:, 6])
P["new H, QCD c2"] = phase(lzN, lrN, cQ)
for z in (1e12, 1e11, 1e10, 3e9, 1e9, 1e8, 1e7):
    print(
        "  %.0e " % z,
        " ".join(
            "%s %.3f" % (n, np.interp(log(z), lzQ if n == "QCD now" else lzN, p))
            for n, p in P.items()
        ),
    )
# conservation residual on each: w vs w_H
lzq = lzQ + 1e-13 * np.arange(len(lzQ))
wHQ = np.gradient(lrQ, lzq) / 3 - 1
print(
    "QCD: max |wBackground-w_H| above 10 keV off joins %.4f; new %.1e"
    % (
        np.nanmax(
            abs(wclQ - wHQ)[
                (Ts > 1.1e-5) & (abs(np.log(Ts / 0.12)) > 0.01) & np.isfinite(wHQ)
            ]
        ),
        abs(aN[2] - (np.gradient(lrN, lzN) / 3 - 1))[5:-5].max(),
    )
)
