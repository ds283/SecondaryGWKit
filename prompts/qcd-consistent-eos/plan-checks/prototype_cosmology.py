"""The prototype inside the real LambdaCDM_GenericEOS: break points, T(z), implied w, cost."""

from prototype_eos import *
from CosmologyModels.GenericEOS.GenericEOS import GenericEOSBase
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import Planck2018
from Units import Mpc_units

P, H, _ = fit()
# one table of polynomial pieces for G and Gs on the union of the knots
kn = np.unique(np.r_[np.unique(P.t), np.unique(H.t)])
kn = kn[(kn >= log(TC) - 1e-12) & (kn <= X[-1])]
import math


def taylor(fn, n):
    return np.array([[fn(i, a) / math.factorial(i) for i in range(n)] for a in kn[:-1]])


Pd = [P] + [P.derivative(i) for i in range(1, 7)]
Hd = [H] + [H.derivative(i) for i in range(1, 7)]


def at(D, i, a):
    return float(np.nan_to_num(D[i](a))) if i < 7 else 0.0


g_t = taylor(lambda i, a: at(Pd, i, a) + at(Pd, i + 1, a) / 3, 7)
s_t = taylor(
    lambda i, a: at(Pd, i, a)
    + at(Pd, i + 1, a) / 4
    + (at(Hd, i, a) if a < log(TJ) - 1e-9 else 0.0),
    7,
)
KN = kn.tolist()
GT = g_t.tolist()
ST = s_t.tolist()


def horner(c, d, m):
    v = v1 = v2 = 0.0
    for a in reversed(c):
        v2 = v2 * d + v1
        v1 = v1 * d + v
        v = v * d + a
    return (v, v1, 2 * v2)[:m]


class E(GenericEOSBase):
    name = "proto"
    type_id = 2

    def _p(self, tab, T, m):
        x = log(T / self._units.GeV)
        if x <= KN[0]:
            return ((G0 if tab is GT else S0), 0.0, 0.0)[:m]
        i = bisect_right(KN, x) - 1
        return horner(tab[min(i, len(tab) - 1)], x - KN[min(i, len(tab) - 1)], m)

    def G(self, T):
        return self._p(GT, T, 1)[0]

    def Gs(self, T):
        return self._p(ST, T, 1)[0]

    def dlnGs_dlnT(self, T):
        a = self._p(ST, T, 2)
        return a[1] / a[0]

    def _wc(self, T):
        a, b, c = self._p(GT, T, 3)
        d, e, f_ = self._p(ST, T, 3)
        r = b / a
        q = e / d
        r1 = c / a - r * r
        q1 = f_ / d - q * q
        w = (4 + r) / (3 + q) - 1
        return w, w + (r1 * (3 + q) - (4 + r) * q1) / (3 + q) ** 2 / (4 + r)

    def w(self, T):
        return self._wc(T)[0]

    def cs2(self, T):
        return self._wc(T)[1]


U = Mpc_units()
e = E(U)
t = np.exp(np.linspace(log(2.1e-5), log(9e6), 4000))
a = ev(P, H, np.log(t))
print(
    "pieces vs B-splines: ",
    [
        max(abs(getattr(e, n)(v * U.GeV) / q - 1) for v, q in zip(t, a[i]))
        for i, n in enumerate(("G", "Gs", "w", "cs2"))
    ],
)
c = LambdaCDM_GenericEOS(0, e, U, Planck2018(), max_z=1e20)
Q = QCD_Cosmology(0, U, Planck2018(), max_z=1e20)
print("break points", c.integration_break_points(1e-1, 1e16))
u = np.random.default_rng(1).uniform(log(1.1), log(0.9e20), 6000)
dT = np.array([c.T_photon(exp(v) - 1) / c._solve_T_z(exp(v) - 1) - 1 for v in u])
i = abs(dT).argmax()
print(
    "T(z) spline error max %.1e at T=%.3g GeV"
    % (dT[i], c.T_photon(exp(u[i]) - 1) / U.GeV)
)
# implied w from H at radiation domination, h=1e-3 in u
h = 2e-3
us = np.linspace(log(1e7), log(1e19), 4000)
L = lambda v: 2 * log(c.Hubble(exp(v) - 1))
wH = np.array(
    [
        (L(v - 2 * h) - 8 * L(v - h) + 8 * L(v + h) - L(v + 2 * h)) / (12 * h) / 3 - 1
        for v in us
    ]
)
wb = np.array([c.wBackground(exp(v) - 1) for v in us])
d = abs(wH - wb)
print(
    "|w_H-wBackground| max %.1e at T %.3g"
    % (d.max(), c.T_photon(exp(us[d.argmax()]) - 1) / U.GeV)
)
print(
    "z_eq new/QCD-1: %.2e"
    % (c.z_matter_radiation_equality / Q.z_matter_radiation_equality - 1)
)
for n in ("G", "Gs", "w", "cs2"):
    for lab, o in (("new", e), ("QCD", Q._eos)):
        s0 = time.perf_counter()
        [getattr(o, n)(v * U.GeV) for v in t]
        print(n, lab, "%.2f us" % ((time.perf_counter() - s0) / len(t) * 1e6), end="; ")
print()
dq = np.array([Q.T_photon(exp(v) - 1) / Q._solve_T_z(exp(v) - 1) - 1 for v in u])
i = abs(dq).argmax()
print(
    "QCD T(z) error max %.1e at T=%.3g; rms %.1e; new rms %.1e"
    % (
        dq[i],
        Q.T_photon(exp(u[i]) - 1) / U.GeV,
        np.sqrt((dq**2).mean()),
        np.sqrt((dT**2).mean()),
    )
)
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import (
    DEFAULT_T_Z_SPLINE_SAMPLES as NS,
    DEFAULT_T_Z_SPLINE_ORDER as OR,
)
import CosmologyModels.GenericEOS.LambdaCDM_GenericEOS as M

print("samples, order", NS, OR)
for n in (1000, 2000, 4000):
    r = c._build_T_z_spline(-0.2, 1e20, samples=n)
    d = np.array([r(exp(v) - 1) / c._solve_T_z(exp(v) - 1) - 1 for v in u])
    print(
        n, "new T(z) error max %.1e rms %.1e" % (abs(d).max(), np.sqrt((d**2).mean()))
    )
