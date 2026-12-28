"""Compare descriptions of the plasma: our S&S fits, a rebuild from g_s, ChamPBH's w table, and thermodynamics
rebuilt from that table. Ray-free, read-only."""

import numpy as np
from math import log, exp
from scipy.interpolate import make_interp_spline
from scipy.integrate import cumulative_simpson
from CosmologyModels.GenericEOS import QCD_EOS as Q
from Units.Mpc_units import Mpc_units

U = Mpc_units()
GeV = U.GeV
E = Q.QCD_EOS(U)
J = 0.12
CH = "/Users/ds283/Documents/Code/ChamPBH/CosmologyModels/GenericEOS/Xav_EOS_data.csv"
OLD = "/Users/ds283/Documents/Code/ChamPBH/prompts/electroweak-eos/data/pipeline_w_table_ec6bca8.csv"


def table(p):
    d = np.genfromtxt(p, delimiter=",", skip_header=1)
    s = make_interp_spline(np.log(d[:, 0]), d[:, 1])
    ds = s.derivative()
    lo, hi = np.log(d[0, 0]), np.log(d[-1, 0])
    return (lambda x: np.where((x <= lo) | (x >= hi), 1 / 3, s(np.clip(x, lo, hi)))), (
        lambda x: np.where((x <= lo) | (x >= hi), 0, ds(np.clip(x, lo, hi)))
    )


wt, dwt = table(CH)
wo, dwo = table(OLD)


def pieces(x):
    """S&S lng, lngs and two derivatives by differences on one side of each join"""
    return (lambda y: log(E.G(exp(y) * GeV))), (lambda y: log(E.Gs(exp(y) * GeV)))


G, S = pieces(0)
LM = np.genfromtxt(
    "/Users/ds283/Documents/Code/ChamPBH/.documents/peakewsurf-kicking-function/data/laine_meyer_eos15_standardmodel.dat"
)
LM = LM[np.concatenate([[True], np.diff(LM[:, 0]) > 0])]
lx = np.log(LM[:, 0] * 1e-3)


def lm(c, x):
    return float(np.interp(x, lx, LM[:, c]))


def der(f, x, h=2e-3):
    a, b = (x - 2 * h, x + 2 * h)
    for e in (log(1e-5), log(J)):
        if a < e <= x:
            return (-3 * f(x + 1e-9) + 4 * f(x + h) - f(x + 2 * h)) / (2 * h)
        if x < e <= b:
            return (3 * f(x) - 4 * f(x - h) + f(x - 2 * h)) / (2 * h)
    return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)


def row(T):
    x = log(T)
    g, s = exp(G(x)), exp(S(x))
    dg, ds = der(G, x), der(S, x)
    fit = 4 * s / (3 * g) - 1
    code = E.w(T * GeV)
    wH = (4 + dg) / (3 + ds) - 1
    cs = 1 / (3 + ds)
    lit = (4 * s * (4 + ds)) / (
        3 * g * (4 + dg)
    ) - 1  # dp/drho with p=Ts-rho  (Abe et al. eq 4)
    w = float(wt(x))
    wp = float(dwt(x))
    # table: energy conservation d ln rho/dN=-3(1+w), entropy law for T from S&S g_s (what ChamPBH does)
    wHf = lambda y: (4 + der(G, y)) / (3 + der(S, y)) - 1
    cH = wH + (
        der(wHf, x, 4e-3)
        if all(abs(x - log(e)) > 0.03 for e in (1e-5, J))
        else float("nan")
    ) / (4 + dg)
    return fit, code, wH, w, cs, lit, float(wo(x)), cH


print(
    "w:  T[GeV]   4gs/3g-1    code     w_H(S&S)  ChamPBH  ChamPBH-old   Laine-M | cs2: 1/(3+dlngs)  dp/drho(lit)  c_H   LM"
)
for T in (
    2e-5,
    5e-5,
    1.3e-4,
    1.6e-4,
    3e-4,
    1e-3,
    2e-3,
    5e-3,
    0.02,
    0.05,
    0.1,
    0.119,
    0.121,
    0.13,
    0.144,
    0.155,
    0.17,
    0.182,
    0.2,
    0.25,
    0.3,
    0.5,
    1,
    3,
    10,
    30,
    47,
    54,
    80,
    100,
    130,
    160,
    200,
    300,
    500,
    1000,
    3000,
):
    a = row(T)
    print(
        "%10.3g %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f | %9.4f %9.4f %9.4f %9.4f"
        % (
            T,
            a[0],
            a[1],
            a[2],
            a[3],
            a[6],
            lm(5, log(T)),
            a[4],
            a[5],
            a[7],
            lm(6, log(T)),
        )
    )


def trap(f, x):
    return cumulative_simpson(f, x=x, initial=0)


# rebuild 1: from g_s, dp = s dT from 5 MeV up;  rebuild 2: from ChamPBH w(T): dln rho/dlnT=(1+w-w')/w
def build(x0, x1, n=12001):
    x = np.linspace(x0, x1, n)
    return x


xs = np.concatenate(
    [
        np.linspace(log(5e-3), log(J) - 1e-9, 6001),
        np.linspace(log(J) + 1e-9, log(3e3), 12001),
    ]
)
g = np.exp([G(v) for v in xs])
s = np.exp([S(v) for v in xs])
T = np.exp(xs)


def cum(f):
    a = cumulative_simpson(f[:6001], x=xs[:6001], initial=0)
    b = cumulative_simpson(f[6001:], x=xs[6001:], initial=0)
    return np.concatenate([a, a[-1] + b])


ent = 2 / 45 * s * T**3
rho = g * T**4 / 30
p = (T[0] * ent[0] - rho[0]) + cum(ent * T)
rs = T * ent - p
w_s = p / rs
w = wt(xs)
wp = dwt(xs)
lnr = log(rho[0]) + cum((1 + w - wp) / w)
rt = np.exp(lnr)
st = (1 + w) * rt / T
gt = 30 * rt / T**4
gst = 45 * st / (2 * T**3)
cs_s = np.gradient(p, xs) / np.gradient(rs, xs)
cs_t = np.gradient(w * rt, xs) / np.gradient(rt, xs)
print("\nconsistent rebuilds from 5 MeV: A = from S&S g_s;  B = from ChamPBH w(T)")
print(
    "T[GeV]   w_A     w_B    cs2_A   cs2_B | rho_A/rho_fit-1  rho_B/rho_fit-1  s_B/s_fit-1"
)
for t in (
    0.01,
    0.05,
    0.1,
    0.115,
    0.13,
    0.144,
    0.155,
    0.17,
    0.182,
    0.2,
    0.25,
    0.3,
    0.5,
    1,
    3,
    10,
    30,
    54,
    100,
    160,
    300,
    1000,
    2900,
):
    i = int(np.argmin(abs(T - t)))
    print(
        "%8.3g %7.4f %7.4f %7.4f %7.4f | %+.4f %+.4f %+.4f"
        % (
            T[i],
            w_s[i],
            w[i],
            cs_s[i],
            cs_t[i],
            rs[i] / rho[i] - 1,
            rt[i] / rho[i] - 1,
            st[i] / ent[i] - 1,
        )
    )
for n, a, m in (
    ("rho_A", rs / rho - 1, None),
    ("rho_B", rt / rho - 1, None),
    ("s_B", st / ent - 1, None),
):
    i = int(np.argmax(abs(a)))
    print("largest", n, "%.4f at %.3g GeV" % (a[i], T[i]))
for n, a in (("w_A", w_s), ("w_B", w)):
    q = (T < 1) & (T > 0.05)
    i = np.argmin(np.where(q, a, 1))
    print("QCD minimum", n, "%.4f at %.4g GeV" % (a[i], T[i]))

d = np.abs(w_s - w)
for lab, m in (
    ("5-110 MeV", T < 0.11),
    ("0.11-1 GeV", (T > 0.11) & (T < 1)),
    ("1-3000 GeV", T > 1),
):
    fitw = 4 * s / (3 * g) - 1
    L = np.array([lm(5, v) for v in xs])
    for n, a in (("fit", fitw), ("A", w_s), ("ChamPBH", w), ("Laine-M", L)):
        i = int(np.argmax(np.where(m, abs(a - fitw), 0)))
        j = int(np.argmax(np.where(m, abs(a - w_s), 0)))
        print(
            lab,
            n,
            "max|w-w_fit| %.4f at %.3g; max|w-w_A| %.4f at %.3g"
            % (abs(a - fitw)[i], T[i], abs(a - w_s)[j], T[j]),
        )
print("g_rho LM/fit-1, g_s LM/fit-1:")
for t in (1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.15, 0.2, 0.3, 1, 10, 50, 100, 160, 1000):
    x = log(t)
    print(
        "%8.2g %+.4f %+.4f   LM own check w-(4h/3g-1): %+.5f"
        % (
            t,
            lm(7, x) / exp(G(x + 1e-9)) - 1,
            lm(8, x) / exp(S(x + 1e-9)) - 1,
            lm(5, x) - (4 * lm(8, x) / (3 * lm(7, x)) - 1),
        )
    )
