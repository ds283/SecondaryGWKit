"""How accurate is arXiv:2609.29078's published kernel table, on its own thermal history?

Their table (github.com/gfranciolini/QCD-SIGW, kernels_data/, commit e9898f15) is scored against
an accurate calculation of the same quantity: the same background, source term, starting times and
averaging window as their code, so that only the numerical method differs. Their background and
source are taken as they are; whether they are right is not asked here (the review's section 4.1).

  reference   the modes solved to x = k eta = 400 by DOP853 at rtol 1e-11 and read from its dense
              output; Gauss-Legendre, 4 panels of 16 nodes a period
  predicted   their route, re-implemented: mode samples read by linear interpolation, WKB beyond
              the matching point, the trapezoid rule at 45 points a period
  table       their published I2bar

E_power = value / reference - 1. If `predicted` follows `table` point by point, the
re-implementation is right and so is what it says about where the error comes from.

DIRECTORY holds the .npz nodes and core/lattice_gstar_table.txt, fetched from their repository.
Their code is not run; the g* fits below are Saikawa and Shirai's (arXiv:1803.01038, App. C).

    PYTHONPATH=. ./venv/bin/python docs/one-loop-planning/accuracy_fpt_published_table.py \\
        DIRECTORY --nodes 0.001 3.40494 65.5411 [--thin-t 8] [--json OUT.json]
"""

import argparse
import hashlib
import json
from math import log, pi, sqrt
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import accuracy_fpt_pipeline as F

MPL, TO_INV_MPC = 2.435e18, 3.0856775814913673e24 / 1.973269804e-14
T0 = 2.725 * 8.617333262e-14
K_PER_HZ = 6.313e14
X_C, ETA_IN = 400.0, 0.01

# ---- their g*(T): Saikawa-Shirai, cross-faded with the lattice table -------------------------
HIGH = [
    [1.0, 1.11724, 3.12672e-01, -4.68049e-02, -2.65004e-02, -1.19760e-03]
    + [1.82812e-04, 1.36436e-04, 8.55051e-05, 1.22840e-05, 3.82259e-07, -6.87035e-09],
    [1.43382e-02, 1.37559e-02, 2.92108e-03, -5.38533e-04, -1.62496e-04, -2.87906e-05]
    + [-3.84278e-06, 2.78776e-06, 7.40342e-07, 1.17210e-07, 3.72499e-09, -6.74107e-11],
    [1.0, 6.07869e-01, -1.54485e-01, -2.24034e-01, -2.82147e-02, 2.90620e-02]
    + [6.86778e-03, -1.00005e-03, -1.69104e-04, 1.06301e-05, 1.69528e-06, -9.33311e-08],
    [7.07388e01, 9.18011e01, 3.31892e01, -1.39779, -1.52558, -1.97857e-02]
    + [-1.60146e-01, 8.22615e-05, 2.02651e-02, -1.82134e-05, 7.83943e-05, 7.13518e-05],
]


def fit(r, c1, c2, c3):
    return lambda x: np.exp(-r * x) * (1 + c1 * x + c2 * x**2 + c3 * x**3)


F_RHO = fit(1.04855, 1.03757, 0.508630, 0.0893988)
B_RHO = fit(1.03149, 1.03317, 0.398264, 0.0648056)
F_S = fit(1.04190, 1.03400, 0.456426, 0.0595248)
B_S = fit(1.03365, 1.03397, 0.342548, 0.0506182)
S_NU = lambda x: 1 + 1.75 * fit(1.0419, 1.034, 0.456426, 0.0595249)(x)
M_E = 511e-6
HEAVY = np.array([0.1056, 0.135, 0.140, 0.5, 0.77, 1.2, 2.0])
G_RHO = np.array([3.446, 1.05, 2.08, 4.165, 30.55, 89.4, 8209])
G_S = np.array([3.468, 1.034, 2.068, 4.16, 30.55, 90, 6209])


def ss_high(T):
    a, b, c, d = (np.polyval(p[::-1], np.log(T)) for p in HIGH)
    return a / b, a / b / (1 + c / d)


def ss_low(T):
    """(g_rho, g_s, p/[pi^2 T^4/30]) below 120 MeV, neutrinos apart."""
    xe = M_E / T
    x = HEAVY[:, None] / T
    rho = 2.030 + 3.495 * F_RHO(xe) + G_RHO[0] * F_RHO(x[0])
    s = 2.008 + 3.442 * F_S(xe) + G_S[0] * F_S(x[0])
    rho = rho + G_RHO[1:] @ B_RHO(x[1:])
    s = s + G_S[1:] @ B_S(x[1:])
    rho_nu, s_nu = 1.353 * S_NU(xe) ** (4 / 3), 1.923 * S_NU(xe)
    T_nu = (4 / 11) ** (1 / 3) * S_NU(xe) ** (1 / 3)
    P = 4 / 3 * s - rho + 4 / 3 * T_nu * s_nu - rho_nu
    return rho + rho_nu, s + s_nu, P


def thermodynamics(T, table):
    """g_rho, g_s, w, cs^2 as their lattice_gstar.py defines them."""
    h = 1e-30
    hi = T >= 0.120
    Tl, Th = np.minimum(T, 0.120), np.maximum(T, 0.120)
    rl, sl, Pl = ss_low(Tl)
    drl, _, dPl = (np.imag(q) / h for q in ss_low(Tl * (1 + 1j * h)))  # T d/dT
    rh, sh = ss_high(Th)
    drh, dsh = (np.imag(q) / h for q in ss_high(Th * (1 + 1j * h)))
    rho, s = np.where(hi, rh, rl), np.where(hi, sh, sl)
    w = np.where(hi, np.minimum(4 * sh / (3 * rh) - 1, 1 / 3), Pl / rl)
    cs2_h = np.minimum(4 * (dsh + 4 * sh) / (3 * (drh + 4 * rh)) - 1, 1 / 3)
    cs2 = np.where(hi, cs2_h, (4 * Pl + dPl) / (4 * rl + drl))
    b = 0.5 * (1 + np.tanh(np.log(T / 1.5e-5) / 0.3))
    w, cs2 = b * w + (1 - b) / 3, b * cs2 + (1 - b) / 3

    Tt, rt, st = table
    l = np.log10(np.clip(T, Tt[0], Tt[-1]))
    inside = (T > Tt[0]) & (T < Tt[-1])
    spline = [CubicSpline(np.log10(Tt), q) for q in (rt, st)]
    r1, s1 = (q(l) for q in spline)
    dr1, ds1 = (np.where(inside, q(l, 1) / log(10), 0.0) for q in spline)
    w1 = np.minimum(4 * s1 / (3 * r1) - 1, 1 / 3)
    c1 = np.minimum(4 * (ds1 + 4 * s1) / (3 * (dr1 + 4 * r1)) - 1, 1 / 3)
    m = 0.25 * (1 + np.tanh(np.log(T / Tt[0]) / 0.5))
    m = m * (1 - np.tanh(np.log(T / Tt[-1]) / 0.5))
    mix = lambda inner, outer: m * inner + (1 - m) * outer
    return mix(r1, rho), mix(s1, s), mix(w1, w), mix(c1, cs2)


class Background:
    """w, cs2, H = a'/a and a against ln(eta / Mpc), from their continuity equation."""

    def __init__(self, table):
        lnT = np.linspace(log(1e-15), log(1e15), 80000)
        r, s, w, _ = thermodynamics(np.exp(lnT), table)
        ln_r, w_T = CubicSpline(lnT, np.log(r)), CubicSpline(lnT, w)
        d_ln_r = ln_r.derivative()
        calH = lambda lT, la: (
            np.exp(la + 2 * lT)
            * np.sqrt(pi**2 / 90 * np.exp(ln_r(lT)))
            / MPL
            * TO_INV_MPC
        )
        lT0 = log(1e13)
        gs = lambda T: thermodynamics(np.array([T]), table)[1][0]
        la0 = log((gs(T0) / gs(1e13)) ** (1 / 3) * T0 / 1e13)
        ends = (-log(calH(lT0, la0)), log(1e4))

        def rhs(lneta, y):
            eH = np.exp(lneta) * calH(*y)
            return [-3 * (1 + w_T(y[0])) * eH / (d_ln_r(y[0]) + 4), eH]

        grid = np.linspace(*ends, 20000)
        sol = solve_ivp(rhs, ends, [lT0, la0], "DOP853", grid, rtol=1e-11, atol=1e-12)
        lT, la = sol.y
        norm = np.exp(lT[-1] + la[-1]) / T0
        self.norm = norm
        self.ln_eta, la = grid + log(norm), la - log(norm)
        self.lnT = lT
        _, _, w, c = thermodynamics(np.exp(lT), table)
        self.dense = np.array([w, c, calH(lT, la), la])  # what their code tabulates
        self.smooth = CubicSpline(self.ln_eta, [w, c, np.log(calH(lT, la)), la], axis=1)
        eta = np.exp(self.ln_eta)
        yz = CubicSpline(
            self.ln_eta, [3 * eta * self.dense[2] * (1 + c), eta * np.sqrt(c)], axis=1
        )
        self.yz = yz.antiderivative()

    def linear(self, eta):
        """w, cs2, H, a as their `_lookup` reads them."""
        l = np.log(eta)
        w, c, H, la = (np.interp(l, self.ln_eta, q) for q in self.dense)
        return w, c, H, np.exp(la)


class Node:
    """One k. Everything is in x = k eta."""

    def __init__(self, bg, k, rtol=1e-11, panels=4):
        self.bg, self.k, self.rtol, self.panels = bg, k, rtol, panels
        self.l0 = log(ETA_IN / 1501 / 2)
        n = 200000
        self.dl = (log(X_C * 1.001) - self.l0) / (n - 1)
        l = self.l0 + self.dl * np.arange(n)
        w, c, lH, _ = bg.smooth(l - log(k))
        xH = np.exp(lH + l) / k  # x H/k
        # scalar: 3(1+cs2) xH, 3 xH^2 (cs2 - w), cs2; tensor: -(1-3w)/2 xH^2; all smooth in ln x
        self.co = np.array(
            [3 * xH * (1 + c), 3 * xH**2 * (c - w), c, -(1 - 3 * w) / 2 * xH**2]
        )
        self.rows = self.co.T.tolist()
        self.x_t = ETA_IN / 1501.0
        self.g = [
            self.solve(1.0, self.x_t, y0, True) for y0 in ([0.0, 1.0], [1.0, 0.0])
        ]

    def solve(self, q, x_in, y0, tensor=False):
        rows, l0, dl, q2 = self.rows, self.l0, self.dl, q * q

        def rhs(x, y):
            p = (log(x) - l0) / dl
            i = int(p)
            p -= i
            A, B = rows[i], rows[i + 1]
            if tensor:
                return [y[1], -(q2 + (A[3] + p * (B[3] - A[3])) / x / x) * y[0]]
            f1 = (A[0] + p * (B[0] - A[0])) / x
            f2 = (A[1] + p * (B[1] - A[1])) / x / x
            return [y[1], -f1 * y[1] - (q2 * (A[2] + p * (B[2] - A[2])) + f2) * y[0]]

        atol = [1e-15, 1e-15] if tensor else [1e-14, 1e-14]
        return solve_ivp(
            rhs, (x_in, X_C), y0, "DOP853", dense_output=True, rtol=self.rtol, atol=atol
        ).sol

    def match(self, q, x_in, tensor):
        """Their find_eta_wkb: eps 1e-3, safety 2, on 8000 points."""
        x = np.geomspace(x_in, X_C, 8000)
        w, c, H, _ = self.bg.linear(x / self.k)
        h = H / self.k
        if tensor:
            sub, dominant = 0.5 * (1 - 3 * w) * h**2, q * q
        else:
            f1 = 3 * h * (1 + c)
            slope = np.gradient(f1, x)
            sub = np.abs(3 * h**2 * (c - w)) + 0.5 * np.abs(slope) + 0.25 * f1**2
            dominant = q * q * c
        stays = np.logical_and.accumulate((sub / dominant < 1e-3)[::-1])[::-1]
        return min(max(2 * x[np.argmax(stays)], x_in), X_C) if stays.any() else X_C

    def brute(self, sol, q, x_in, x_m, x):
        n = int(np.clip(25 * q * (x_m - x_in) / (2 * pi), 1000, 20000))
        n = F.BUCKETS[min(np.searchsorted(F.BUCKETS, n), len(F.BUCKETS) - 1)]
        g = np.geomspace(x_in, x_m, n)
        X, D = sol(g)
        return np.interp(x, g, X), np.interp(x, g, D)

    def their_scalar(self, sol, q, x_in, x):
        x_m = self.match(q, x_in, False)
        P, D = self.brute(sol, q, x_in, x_m, x)
        late = x > x_m
        if late.any():
            k = self.k
            y, z = (
                np.interp(x[late] / k, F.BG, t) - np.interp(x_m / k, F.BG, t)
                for t in self.YZ
            )
            f1, f3, f3p = (np.interp(x[late] / k, F.BG, t) for t in self.f)
            f1, f3p = f1 / k, f3p / k
            X0, D0 = sol(x_m)
            c0 = np.interp(x_m / k, F.BG, self.f[1])
            A0, w0 = c0**-0.25, q * sqrt(c0)
            C, Sn = np.cos(q * k * z), np.sin(q * k * z)
            A = np.exp(-y / 2) * f3**-0.25
            osc = X0 / A0 * C + D0 / (w0 * A0) * Sn
            P[late] = A * osc
            dA = A * (-f1 / 2 - f3p / f3 / 4)
            D[late] = dA * osc + A * q * np.sqrt(f3) * (
                -X0 / A0 * Sn + D0 / (w0 * A0) * C
            )
        return P, D

    def their_tensor(self, sol, x):
        x_m = self.match(1.0, self.x_t, True)
        g, _ = self.brute(sol, 1.0, self.x_t, x_m, x)
        late = x > x_m
        X0, D0 = sol(x_m)
        g[late] = X0 * np.cos(x[late] - x_m) + D0 * np.sin(x[late] - x_m)
        return g

    def tables(self):
        bg, eta = self.bg, F.BG
        l = np.clip(np.log(eta), bg.ln_eta[0], bg.ln_eta[-1])
        self.YZ = bg.yz(l)
        w, c, H, _ = bg.linear(np.exp(l))
        self.f = (3 * H * (1 + c), c, np.gradient(c, eta))

    def source(self, x, P1, D1, P2, D2, smooth):
        if smooth:
            w, _, lH, la = self.bg.smooth(np.log(x / self.k))
            H, a = np.exp(lH), np.exp(la)
        else:
            w, _, H, a = self.bg.linear(x / self.k)
        i = self.k / H
        d = 3 * w + 5
        c1, c2 = 6 * (w + 1) / d, 6 * (1 + 3 * w) * (w + 1) / d**2
        c3 = 3 * (1 + 3 * w) ** 2 * (1 + w) / d**2
        return a * (c1 * P1 * P2 + c2 * i * (D1 * P2 + D2 * P1) + c3 * i * i * D1 * D2)

    def averaged(self, J, g):
        """<x^2 I^2> over their last eight periods, at their 160 points."""
        x = np.linspace(X_C - 16 * pi, X_C, 160)
        _, _, _, a = self.bg.linear(x / self.k)
        I = (g[0](x) * J[1] - g[1](x) * J[0]) / a
        return np.trapezoid(x * x * I * I, x) / (x[-1] - x[0])

    def panels_to_400(self, x_in, top):
        """Gauss-Legendre: geometric panels while the source is smooth, then uniform ones."""
        edges = np.concatenate(
            [np.geomspace(x_in, 1 / top, 40)[:-1]]
            + [np.linspace(1 / top, X_C, int(X_C * top / (2 * pi) * self.panels) + 8)]
        )
        n, wt = np.polynomial.legendre.leggauss(16)
        h = 0.5 * np.diff(edges)
        x = ((edges[:-1] + h)[:, None] + h[:, None] * n).ravel()
        return x, np.outer(h, wt).ravel()

    def kernel(self, t, s):
        u, v = (t + s + 1) / 2, (t - s + 1) / 2
        x_in = ETA_IN / max(u, v, 1.0)
        sol = {q: self.solve(q, x_in, [1.0, 0.0]) for q in {u, v}}
        exact_g = [lambda x, y=y: y(x)[0] for y in self.g]

        top = max(u, v, 1.0)
        x, wt = self.panels_to_400(x_in, top)
        f = wt * self.source(x, *sol[u](x), *sol[v](x), True)
        J = [f @ g(x) for g in exact_g]
        ref = self.averaged(J, exact_g)

        N = int(np.clip(45 * top * X_C / (2 * pi), 800, 200000))
        x = np.geomspace(x_in, X_C, N)
        their_g = [lambda x, y=y: self.their_tensor(y, x) for y in self.g]
        gx = [g(x) for g in their_g]
        f = self.source(
            x,
            *self.their_scalar(sol[u], u, x_in, x),
            *self.their_scalar(sol[v], v, x_in, x),
            False,
        )
        pred = self.averaged([np.trapezoid(f * g, x) for g in gx], their_g)
        # the same with their scalar samples read exactly: every other error of theirs kept
        f = self.source(
            x,
            *self.dense_scalar(sol[u], u, x_in, x),
            *self.dense_scalar(sol[v], v, x_in, x),
            False,
        )
        rest = self.averaged([np.trapezoid(f * g, x) for g in gx], their_g)
        return ref, pred, rest

    def dense_scalar(self, sol, q, x_in, x):
        P, D = self.their_scalar(sol, q, x_in, x)
        early = x <= self.match(q, x_in, False)
        P[early], D[early] = sol(x[early])
        return P, D


NODE = None


def start(k, directory):
    global NODE
    table = np.loadtxt(Path(directory) / "lattice_gstar_table.txt", unpack=True)
    NODE = Node(Background(table), k)
    NODE.tables()


def job(ts):
    return NODE.kernel(*ts)


def check(ts):
    """The reference against itself: rtol 1e-13 and twice the panels."""
    tight = Node(NODE.bg, NODE.k, 1e-13, 8)
    tight.tables()
    return tight.kernel(*ts)[0] / NODE.kernel(*ts)[0] - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--nodes", nargs="+", default=["0.001", "3.40494", "65.5411"])
    ap.add_argument("--thin-t", type=int, default=8)
    ap.add_argument("--thin-s", type=int, default=3)
    ap.add_argument("--t-max", type=float, default=30.0)
    ap.add_argument("--processes", type=int, default=9)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    result = {}
    for name in a.nodes:
        path = a.directory / f"kernel_f{name}nHz.npz"
        with np.load(path, allow_pickle=False) as d:
            k, t, s, K = (d[q] for q in ("k", "t", "s", "I2bar"))
        k = float(k)
        i = np.arange(0, np.searchsorted(t, a.t_max), a.thin_t)
        j = np.arange(0, len(s) - 1, a.thin_s)
        t, s, K = t[i], s[j], K[np.ix_(i, j)]
        with Pool(a.processes, start, (k, str(a.directory))) as pool:
            out = pool.map(job, [(x, y) for x in t for y in s], chunksize=8)
            checks = pool.map(
                check, [(x, 0.5) for x in (0.1, 0.5, 1.0, 1.6, 3.0, 10.0)], 1
            )
        ref, pred, rest = np.moveaxis(np.array(out).reshape(len(t), len(s), 3), 2, 0)
        E = {
            "table": K / ref - 1,
            "predicted": pred / ref - 1,
            "all but interp": rest / ref - 1,
        }
        E["table - predicted"] = K / pred - 1
        W = (t[:, None] * (t[:, None] + 2) * (1 - s**2)) ** 2
        W = W / ((1 - s + t[:, None]) * (1 + s + t[:, None])) ** 2
        flat = lambda q: 4 * np.trapezoid(np.trapezoid(W * q, s, axis=1), t)
        share = W * ref * np.gradient(t)[:, None]
        share = share.ravel() / share.sum()
        largest = float(np.max(np.abs(checks)))
        print(f"\nf = {name} nHz, {K.size} kernels, t = {t[0]:g} to {t[-1]:.3g}")
        print(f"reference against a tighter one, six kernels: {largest:.0e} at most")
        print("| E_power | median | 90 % | weighted median | flat spectrum |")
        print("|---|---|---|---|---|")
        res = dict(
            reference_check=largest,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            kernels=K.size,
        )
        for key, e in E.items():
            order = np.argsort(np.abs(e).ravel())
            cum = np.cumsum(share[order])
            row = dict(
                median=float(np.median(np.abs(e))),
                p90=float(np.quantile(np.abs(e), 0.9)),
                weighted=float(np.abs(e).ravel()[order][np.searchsorted(cum, 0.5)]),
                flat=float(flat(e * ref) / flat(ref)),
            )
            if key == "table - predicted":
                row["flat"] = float(flat(K) / flat(pred) - 1)
            res[key] = row
            print(
                f"| {key} | {row['median']:.1e} | {row['p90']:.1e} | {row['weighted']:.1e} | "
                f"{row['flat']:+.1e} |"
            )
        near = np.abs(E["predicted"]) < 0.3
        res["correlation"] = float(
            np.corrcoef(E["table"][near], E["predicted"][near])[0, 1]
        )
        print(
            f"correlation of table with predicted: {res['correlation']:.4f}", flush=True
        )
        res.update(t=t.tolist(), s=s.tolist(), ref=ref.tolist(), table_value=K.tolist())
        res["predicted_value"] = pred.tolist()
        result[name] = res
    if a.json:
        a.json.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
