"""
Measurements behind AUDIT.md §9: the g_rho and g_s fits do not satisfy d rho = T ds together, and what
that leaves behind once c_s^2 = 1/(3 + d ln g_s/d ln T) replaces p/rho.

Run from the repository root (about ten seconds; no Ray, no datastore):

    PYTHONPATH=. ./venv/bin/python prompts/perturbation-sound-speed/measure_fit_mismatch.py

Four descriptions of the plasma are compared. In each, T(z) follows from g_s T^3 ~ (1+z)^3, as in the code,
and epsilon is d ln H/d ln(1+z) of that description's own rho, as in the code.

  today       c_s^2 = w_fit = 4 g_s/(3 g_rho) - 1        rho from the g_rho fit
  switch      c_s^2 = 1/(3 + d ln g_s/d ln T)            rho from the g_rho fit
  from H      c_s^2 = d p_H/d rho, p_H from rho's own    rho from the g_rho fit
              conservation law
  consistent  c_s^2 = 1/(3 + d ln g_s/d ln T)            rho = rho(2 MeV) + int T ds, from the g_s fit

`consistent` is a reference in the sense that it obeys d rho = T ds. It is one choice of repair and not an
independent truth. Matter is left out (below 1e-6 of rho here).
"""

import contextlib
import io
from math import exp, log, sqrt

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

from CosmologyModels.GenericEOS import QCD_EOS as Q
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import Planck2018
from Units.Mpc_units import Mpc_units

UNITS = Mpc_units()
GeV = UNITS.GeV
EOS = Q.QCD_EOS(UNITS)
JOIN = Q.QCD_EOS.T_120_MEV
T_LO = Q.QCD_EOS.EOS_T_LO
K = (5e5, 1e6, 2e6, 3e6, 5e6, 1e7)
T_END = 0.02
DEEP = 11

with contextlib.redirect_stdout(io.StringIO()):
    COSMO = QCD_Cosmology(store_id=0, units=UNITS, params=Planck2018(), max_z=1e20)


def g_high(T):
    """(g_rho, g_s) from the fit above the join, continued below it so that no difference straddles it."""
    x = log(T)
    g = Q.polynomial_sum(Q.a_coeffs, x) / Q.polynomial_sum(Q.b_coeffs, x)
    return g, g / (
        1 + Q.polynomial_sum(Q.c_coeffs, x) / Q.polynomial_sum(Q.d_coeffs, x)
    )


def g_low(T):
    """(g_rho, g_s) from the fit below the join, continued above it."""
    Q.QCD_EOS.T_120_MEV = 2 * JOIN
    try:
        return EOS.G(T * GeV), EOS.Gs(T * GeV)
    finally:
        Q.QCD_EOS.T_120_MEV = JOIN


def ddx(f, x, h=2e-3):
    return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)


def point(T, piece):
    """w_fit, w_H, c_s^2 from g_s, c_s^2 from H."""
    x = log(T)
    g, gs = piece(T)

    def dg(y):
        return ddx(lambda t: log(piece(exp(t))[0]), y)

    def ds(y):
        return ddx(lambda t: log(piece(exp(t))[1]), y)

    def w_H(y):
        return (4 + dg(y)) / (3 + ds(y)) - 1

    return (
        4 * gs / (3 * g) - 1,
        w_H(x),
        1 / (3 + ds(x)),
        w_H(x) + ddx(w_H, x) / (4 + dg(x)),
    )


def build_pieces():
    out, p_end = [], None
    for a, b, piece in ((T_LO, JOIN, g_low), (JOIN, 3e5, g_high)):
        x = np.linspace(log(a), log(b), 6001)
        T = np.exp(x)
        g, gs = np.array([piece(t) for t in T]).T
        w, wH, cs, cH = np.array([point(t, piece) for t in T]).T
        s, rho = 2 / 45 * gs * T**3, g * T**4 / 30
        if p_end is None:
            p_end = T[0] * s[0] - rho[0]
        p = p_end + cumulative_simpson(s * T, x=x, initial=0)
        p_end = p[-1]
        rho_s = T * s - p
        out.append(
            dict(
                x=x, T=T, u=x + np.log(gs) / 3, w=w, wH=wH, cs=cs, cH=cH, rho=rho,
                rho_s=rho_s, w_s=p / rho_s,
            )
        )  # fmt: skip
    # put u = ln(1+z) and H on the code's own values at 1 GeV
    hi = out[1]
    u1 = brentq(lambda u: log(COSMO.T_photon(np.expm1(u)) / GeV), 20, 45)
    shift = u1 - np.interp(0, hi["x"], hi["u"])
    H1 = COSMO.Hubble(np.expm1(u1)) / sqrt(np.interp(0, hi["x"], hi["rho"]))
    for p in out:
        p["u"] = p["u"] + shift
        p["lnH"], p["lnH_s"] = (0.5 * np.log(p[n]) + log(H1) for n in ("rho", "rho_s"))
    return out


PIECES = build_pieces()
VERSIONS = {
    "today": ("w", "wH", "lnH"),
    "switch": ("cs", "wH", "lnH"),
    "from H": ("cH", "wH", "lnH"),
    "consistent": ("cs", "w_s", "lnH_s"),
}
SPLINES = {
    name: [[make_interp_spline(p["u"], p[c]) for c in columns] for p in PIECES]
    for name, columns in VERSIONS.items()
}
U_JOIN = PIECES[1]["u"][0]


def solve(k, name, start):
    """(amplitude, phase, e-folds inside) of T at T_END, started `start` e-folds outside at unit zeta."""
    lo, hi = SPLINES[name]

    def depth(u):
        return log(k) + u - float((hi if u >= U_JOIN else lo)[2](u))

    u0 = brentq(lambda u: depth(u) + start, PIECES[0]["u"][0], PIECES[1]["u"][-1])
    u1 = float(np.interp(log(T_END), PIECES[0]["x"], PIECES[0]["u"]))
    w0 = float((hi if u0 >= U_JOIN else lo)[1](u0))
    y = [1.0, 0.0]
    for a, b, (c_, w_, h_) in ((u0, max(u1, U_JOIN), hi), (min(u0, U_JOIN), u1, lo)):
        if a <= b:
            continue

        def rhs(N, y, c_=c_, w_=w_, h_=h_):
            u = -N
            c, eps = float(c_(u)), 1.5 * (1 + float(w_(u)))
            grad = c * exp(2 * (log(k) + u - float(h_(u))))
            return [
                y[1],
                -(4 - eps + 3 * c) * y[1] - (3 * (1 + c) - 2 * eps + grad) * y[0],
            ]

        y = solve_ivp(
            rhs, (-a, -b), y, method="DOP853", rtol=1e-9, atol=1e-13, max_step=0.1
        ).y[:, -1]
    c_star = 1.5 * (3 + 3 * w0) / (5 + 3 * w0)
    omega = sqrt(float(lo[0](u1))) * exp(depth(u1))
    a, b = y[0] * c_star, -y[1] * c_star / omega
    return sqrt(a * a + b * b), np.arctan2(b, a), depth(u1)


def main():
    print("## 1. Two values of w on the same background\n")
    print("| T [GeV] | eos.w | wBackground | w from the code's H | difference |")
    print("|---|---|---|---|---|")
    for T in (0.01, 0.05, 0.11, 0.13, 0.144, 0.15, 0.17, 0.2, 0.3, 1.0, 30.0, 300.0):
        u = brentq(lambda v: log(COSMO.T_photon(np.expm1(v)) / GeV / T), 18, 45)
        eps = ddx(lambda v: log(COSMO.Hubble(np.expm1(v))), u, 1e-3)
        w, wH = EOS.w(T * GeV), 2 * eps / 3 - 1
        print(
            f"| {T:g} | {w:.5f} | {COSMO.wBackground(np.expm1(u)):.5f} | {wH:.5f} | {wH - w:+.1e} |"
        )
    x, T, w, wH, rho, rho_s, w_s = (
        np.concatenate([p[c] for p in PIECES])
        for c in ("x", "T", "w", "wH", "rho", "rho_s", "w_s")
    )
    i, j, m = abs(wH - w).argmax(), abs(rho_s / rho - 1).argmax(), w_s.argmin()
    print(f"\nlargest |w_H - w| {abs(wH - w)[i]:.4f} at T = {T[i]:.4f} GeV")
    r = (1 + w[i]) / (1 + wH[i]) - 1
    print(f"there, 1/(1 + w) from wBackground is off by {-r / (1 + r):.2%}")
    print(
        f"rho rebuilt from g_s against the g_rho fit: {(rho_s / rho - 1)[j]:+.2%} at T = {T[j]:.4f} GeV"
    )
    print(f"least w after the rebuild {w_s[m]:.4f} at T = {T[m]:.4f} GeV")

    print("\n## 2. The mass term 3(1 + c_s^2) - 2 epsilon\n")
    print("| T [GeV] | today | switch | consistent |\n|---|---|---|---|")
    p = PIECES[1]
    for T in (0.13, 0.144, 0.15, 0.17, 0.2, 0.3):
        i = abs(p["x"] - log(T)).argmin()
        cells = [
            3 * (p[c][i] - p[w][i]) for c, w in (("w", "wH"), ("cs", "wH"), ("cs", "w_s"))
        ]  # fmt: skip
        print(f"| {T:g} | " + " | ".join(f"{v:+.4f}" for v in cells) + " |")

    print("\n## 3. c_s^2 just below and above the join at 0.12 GeV\n")
    for name, c in (("today", "w"), ("switch", "cs"), ("from H", "cH")):
        print(f"{name:8s} {PIECES[0][c][-1]:.4f} -> {PIECES[1][c][0]:.4f}")

    deep = {(k, n): solve(k / UNITS.Mpc, n, DEEP) for k in K for n in VERSIONS}
    print(
        f"\n## 4. T at {T_END} GeV against `consistent`, from {DEEP} e-folds outside\n"
    )
    print("amplitude ratio - 1, and phase difference [rad]\n")
    print(
        "| k [1/Mpc] | e-folds inside | today | switch | from H |\n|---|---|---|---|---|"
    )
    for k in K:
        ref = deep[k, "consistent"]
        cells = []
        for n in ("today", "switch", "from H"):
            a, ph, _ = deep[k, n]
            d = (ph - ref[1] + np.pi) % (2 * np.pi) - np.pi
            cells.append(f"{a / ref[0] - 1:+.1e}, {d:+.4f}")
        print(f"| {k:.0e} | {ref[2]:.2f} | " + " | ".join(cells) + " |")

    print(f"\n## 5. A start 5 e-folds outside against {DEEP}: amplitude ratio - 1\n")
    print("| k [1/Mpc] | today | switch | from H | consistent |\n|---|---|---|---|---|")
    for k in K:
        cells = [
            f"{solve(k / UNITS.Mpc, n, 5)[0] / deep[k, n][0] - 1:+.1e}"
            for n in VERSIONS
        ]
        print(f"| {k:.0e} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
