"""Prototype 2: one smooth g_p(lnT) [p=pi^2/90 g_p T^4]; g_s=g_p+g_p'/4, g_rho=g_p+g_p'/3. Linear least squares on BOTH columns."""

import sys, numpy as np
from math import log
from scipy.interpolate import BSpline
from scipy.sparse import vstack, diags
from scipy.sparse.linalg import splu
from CosmologyModels.GenericEOS import QCD_EOS as Q
from Units.Mpc_units import Mpc_units
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

U = Mpc_units()
E = Q.QCD_EOS(U)
T, g, eg, s, es = np.loadtxt(sys.argv[1]).T
i0 = np.searchsorted(T, 1.01e-2)
T, g, eg, s, es = [a[i0:] for a in (T, g, eg, s, es)]
X = np.log(T)
fg = np.array([E.G(t * U.GeV) for t in T])
fs = np.array([E.Gs(t * U.GeV) for t in T])
wf = 4 * fs / 3 / fg - 1


def knots(hq, he, k):
    f = lambda a, b, h: np.linspace(
        log(a), log(b), max(2, int(round(log(b / a) / h)) + 1)
    )[:-1]
    t = np.r_[
        f(T[0], 0.08, 0.4)[1:],
        f(0.08, 0.5, hq),
        f(0.5, 20, 0.4),
        f(20, 400, he),
        f(400, 1e4, 0.6),
        f(1e4, T[-1], 2.5),
    ]
    return np.r_[[X[0]] * (k + 1), t, [X[-1]] * (k + 1)]


def dm(t, k, nu):
    n = len(t) - k - 1
    return (
        BSpline(t, np.eye(n), k, extrapolate=False).derivative(nu)(X)
        if nu
        else BSpline(t, np.eye(n), k)(X)
    )


def fit(hq, he, a, b, k=6):
    t = knots(hq, he, k)
    B0, B1 = dm(t, k, 0), dm(t, k, 1)
    A = np.r_[(B0 + B1 / 3) / a[:, None], (B0 + B1 / 4) / b[:, None]]
    c, *_ = np.linalg.lstsq(A, np.ones(2 * len(X)), rcond=None)
    P = BSpline(t, c, k)
    p, d, d2 = P(X), P.derivative()(X), P.derivative(2)(X)
    G, S = p + d / 3, p + d / 4
    return p / G / 3, 1 / (3 + (d + d2 / 4) / S), G, S, len(c)


def rep(lab, r, refs):
    w, cs, G, S, n = r
    lo = T < 1e4
    q = (T > 0.05) & (T < 1)
    out = lab + " n=%d " % n
    for nm, (rg, rs) in refs.items():
        a, b = abs(G / rg - 1) * lo, abs(S / rs - 1) * lo
        out += "| vs %s: g %.2e@%.3g rms %.1e, gs %.2e@%.3g " % (
            nm,
            a.max(),
            T[a.argmax()],
            np.sqrt((a[lo] ** 2).mean()),
            b.max(),
            T[b.argmax()],
        )
    out += "| err-units %.2f " % ((abs(G - g) / eg)[lo].max())
    i, j = [int(np.where(q, v, 1).argmin()) for v in (w, cs)]
    tp = int((np.diff(np.sign(np.diff(cs[lo]))) != 0).sum())
    print(
        out
        + "| min w %.4f@%.3f cs2 %.4f@%.3f, max cs2 %.4f, cs2 turning pts %d"
        % (w[i], T[i], cs[j], T[j], cs[lo].max(), tp)
    )
    return r


refs = {"table": (g, s), "fits": (fg, fs)}
R = {}
for h in ((0.05, 0.1), (0.1, 0.2), (0.15, 0.3), (0.2, 0.3), (0.25, 0.4), (0.35, 0.6)):
    R["T", h] = rep("TABLE %s" % (h,), fit(*h, g, s), refs)
for h in ((0.1, 0.2), (0.2, 0.3), (0.35, 0.6)):
    R["F", h] = rep("FITS  %s" % (h,), fit(*h, fg, fs), refs)
print(
    "\nT      g: table  consT  fits  consF | w: table consT fits consF | cs2: consT  ours(fits)  consF"
)
a, b = R["T", (0.2, 0.3)], R["F", (0.2, 0.3)]
dls = np.array([E.dlnGs_dlnT(t * U.GeV) for t in T])
for t in (
    0.02,
    0.05,
    0.1,
    0.12,
    0.144,
    0.165,
    0.18,
    0.2,
    0.25,
    0.3,
    0.5,
    1,
    3,
    10,
    30,
    50,
    80,
    100,
    135,
    160,
    200,
    300,
    1e3,
):
    i = int(np.argmin(abs(T - t)))
    print(
        "%7.3g %8.3f %8.3f %8.3f %8.3f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f"
        % (
            T[i],
            g[i],
            a[2][i],
            fg[i],
            b[2][i],
            4 * s[i] / 3 / g[i] - 1,
            a[0][i],
            wf[i],
            b[0][i],
            a[1][i],
            1 / (3 + dls[i]),
            b[1][i],
        )
    )
F, A = plt.subplots(3, 2, figsize=(13, 11))
for j, q in enumerate(((T > 0.05) & (T < 1), (T > 5) & (T < 500))):
    A[0, j].plot(T[q], (g / fg - 1)[q], "k.", ms=2, label="table/fits")
    A[1, j].plot(T[q], (4 * s / 3 / g - 1)[q], "k.", ms=2)
    A[1, j].plot(T[q], wf[q], "C3:")
    A[2, j].plot(T[q], 1 / (3 + np.gradient(np.log(s), X))[q], "k.", ms=2)
    A[2, j].plot(T[q], 1 / (3 + dls)[q], "C3:")
    for (c, h), r in R.items():
        if h not in ((0.1, 0.2), (0.2, 0.3), (0.35, 0.6)):
            continue
        for m, v in enumerate((r[2] / fg - 1, r[0], r[1])):
            A[m, j].plot(
                T[q], v[q], "--" if c == "F" else "-", lw=0.9, label=c + str(h)
            )
    A[0, j].legend(fontsize=6)
    A[2, j].set_ylim((0.15, 0.35) if j == 0 else (0.31, 0.345))
    for r in A[:, j]:
        r.set_xscale("log")
F.tight_layout()
F.savefig(sys.argv[2], dpi=80)
