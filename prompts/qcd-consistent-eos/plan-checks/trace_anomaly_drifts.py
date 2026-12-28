"""Prototype: one function D(lnT)=12(g_rho-g_s)=d g_p/dlnT, g_p=4g_s-3g_rho. g_s=g_p+D/4, g_rho=g_p+D/3."""

import sys, numpy as np
from math import log
from scipy.integrate import cumulative_simpson
from scipy.interpolate import make_lsq_spline, make_interp_spline
from CosmologyModels.GenericEOS import QCD_EOS as Q
from Units.Mpc_units import Mpc_units
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

U = Mpc_units()
E = Q.QCD_EOS(U)
T, g, eg, s, es = np.loadtxt(sys.argv[1]).T
x = np.log(T)
D = 12 * (g - s)
gp = 4 * s - 3 * g
r = np.gradient(gp, x) - D
print(
    "local residual  d(4gs-3g)/dlnT - 12(g-gs), integrated over bands, as a fraction of g:"
)
for a, b in (
    (5e-3, 9.9e-3),
    (9.9e-3, 1.02e-2),
    (1.02e-2, 0.1),
    (0.1, 0.125),
    (0.125, 0.3),
    (0.3, 5),
    (5, 20),
    (20, 30),
    (30, 35),
    (35, 40),
    (40, 45),
    (45, 50),
    (50, 60),
    (60, 80),
    (80, 100),
    (100, 130),
    (130, 140),
    (140, 150),
    (150, 200),
    (200, 1e4),
    (1e4, 1e16),
):
    m = (T >= a) & (T < b)
    print(
        "  %8.4g-%-8.4g %+.2e   max |res| %.2e at %.4g"
        % (
            a,
            b,
            np.trapezoid(r[m], x[m]) / g[m].mean(),
            abs(r[m]).max(),
            T[m][np.argmax(abs(r[m]))],
        )
    )
for t in (0.119, 0.1198, 0.1204, 0.174, 0.1755, 0.18, 0.1845, 0.186, 0.2, 0.2584):
    i = int(np.argmin(abs(T - t)))
    print(
        "   T %.4f D %.3f  gp %.3f  D' %.2f" % (T[i], D[i], gp[i], np.gradient(D, x)[i])
    )
# prototype above 10 MeV, up to 1e17
i0 = np.searchsorted(T, 1.0e-2)
X = x[i0:]
TT = T[i0:]
Dd = D[i0:]
kn = lambda a, b, h: list(np.arange(log(a), log(b), h))


def proto(h_q, h_e, k=5):
    t = (
        kn(0.02, 0.08, 0.3)
        + kn(0.08, 0.6, h_q)
        + kn(0.6, 20, 0.35)
        + kn(20, 400, h_e)
        + kn(400, 1e4, 0.6)
        + kn(1e4, 5e16, 3.0)
    )
    t = np.r_[[X[0]] * (k + 1), t, [X[-1]] * (k + 1)]
    c = make_lsq_spline(X, Dd, t, k=k)
    P = c.antiderivative()
    p = gp[i0] + P(X) - P(X[0])
    return c, p, p + c(X) / 4, p + c(X) / 3


fg = np.array([E.G(t * U.GeV) for t in TT])
fs = np.array([E.Gs(t * U.GeV) for t in TT])


def report(lab, c, p, S, G):
    w = p / G / 3
    cs = 1 / (3 + (c(X) + c.derivative()(X) / 4) / S)
    m = TT < 1e4
    dc = np.diff(np.sign(np.diff(cs[m])))
    n = int((dc != 0).sum())
    a = abs(G / g[i0:] - 1)
    b = abs(S / s[i0:] - 1)
    e = abs(G - g[i0:]) / eg[i0:]
    aa = abs(G / fg - 1) * m
    bb = abs(S / fs - 1) * m
    q = (TT > 0.05) & (TT < 1)
    print(
        "%-26s vs table g %.2e@%.3g gs %.2e@%.3g, %.2f of quoted err | vs fits g %.3f@%.3g gs %.3f@%.3g | min w %.4f@%.4g min cs2 %.4f@%.4g | cs2 turning pts %d"
        % (
            lab,
            a.max(),
            TT[a.argmax()],
            b.max(),
            TT[b.argmax()],
            e.max(),
            aa.max(),
            TT[aa.argmax()],
            bb.max(),
            TT[bb.argmax()],
            np.where(q, w, 1).min(),
            TT[np.where(q, w, 1).argmin()],
            np.where(q, cs, 1).min(),
            TT[np.where(q, cs, 1).argmin()],
            n,
        )
    )
    return w, cs


print("\nsingle-function prototypes (LSQ spline of D; knot spacing in ln T: QCD, EW)")
out = {}
for h in ((0.05, 0.1), (0.1, 0.2), (0.15, 0.25), (0.2, 0.3), (0.3, 0.4)):
    r_ = proto(*h)
    out[h] = (report("table, %s" % (h,), *r_), r_)
# from the fits' own trace anomaly
f = make_interp_spline(X, 12 * (fg - fs), k=3)
P = f.antiderivative()
p = 4 * fs[0] - 3 * fg[0] + P(X) - P(X[0])
wf = report("fits' trace anomaly", f, p, p + f(X) / 4, p + f(X) / 3)
# anchor
Gs0 = E.Gs(2.7255 * U.Kelvin)
G0 = E.G(2.7255 * U.Kelvin)
print(
    "\nanchor today: ours G %.4f Gs %.4f; table %.4f %.4f -> at fixed z, rho_r shifts by %+.2e (T by %+.2e) from Gs0 alone; rho_r today %+.2e"
    % (
        G0,
        Gs0,
        g[0],
        s[0],
        (s[0] / Gs0) ** (4 / 3) - 1,
        (s[0] / Gs0) ** (1 / 3) - 1,
        g[0] / G0 - 1,
    )
)
# low T: two temperatures. plasma= total - neutrinos; nu: rho_nu a^-4, s_nu a^-3, with (Tnu/T)^3 = (gs/gs0)*(4/11)... from entropy a^-3 ~ gs T^3
m = T < 1.0e-2
y = (s[m] / s[0]) * (4 / 11) if False else None
wH = (4 + np.gradient(np.log(g), x)) / (3 + np.gradient(np.log(s), x)) - 1
q = (T > 1e-5) & (T < 0.02)
for t in (9e-3, 9.7e-3, 9.9e-3, 1.0e-2, 1.01e-2, 1.05e-2, 1.2e-2):
    i = int(np.argmin(abs(T - t)))
    print(
        "  T %.4g g %.5f gs %.5f naive w %.5f w_H %.5f"
        % (T[i], g[i], s[i], 4 * s[i] / 3 / g[i] - 1, wH[i])
    )
F, A = plt.subplots(3, 2, figsize=(13, 11))
m = (TT > 0.05) & (TT < 1)
e = (TT > 10) & (TT < 500)
for j, q in enumerate((m, e)):
    A[0, j].plot(TT[q], Dd[q], "k.", ms=2, label="table")
    A[0, j].plot(TT[q], 12 * (fg - fs)[q], "C3", lw=0.8, label="fits")
    rawcs = 1 / (3 + np.gradient(np.log(s[i0:]), X))
    A[2, j].plot(TT[q], rawcs[q], "k.", ms=2)
    A[1, j].plot(TT[q], (4 * s / 3 / g - 1)[i0:][q], "k.", ms=2)
    for h, (wc, r_) in out.items():
        A[0, j].plot(TT[q], r_[0](X)[q], lw=0.8, label=str(h))
        A[1, j].plot(TT[q], wc[0][q], lw=0.8)
        A[2, j].plot(TT[q], wc[1][q], lw=0.8)
    A[0, j].legend(fontsize=7)
    for r in range(3):
        A[r, j].set_xscale("log")
    A[2, j].set_ylim((0.1, 0.35) if j == 0 else (0.30, 0.345))
for r, l in enumerate(("D = 12(g_rho-g_s)", "w", "c_s^2")):
    A[r, 0].set_ylabel(l)
F.tight_layout()
F.savefig(sys.argv[2], dpi=80)
