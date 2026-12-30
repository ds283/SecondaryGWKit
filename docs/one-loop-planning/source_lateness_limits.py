"""
What limits the accuracy of P_h? Follow-up to source_lateness.py, for SOURCE-LATENESS.md section 5.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_limits.py radiation | ripple | convergence | start | bumps | transfer | kernels

radiation: Kohri and Terada's closed form, so the momentum integral and the stopping time are the only errors.
ripple: |w|^2 along q = r, and how fast it varies with Sigma. convergence: a flat spectrum, nodes doubled repeatedly.
start: whether |w|^2 depends on where T starts, with and without the prefactor c_*(w*) of spec 03 section 0.3, both legs
starting together. bumps: narrow spectra on the resonance, nodes doubled twice.
transfer: T's amplitude and phase against ln k, and the error of a cubic through 14 to 500 points a decade.
kernels: source_lateness.py's |w|^2 against Kohri and Terada at several settings, and what stopping at a largest Sigma costs.
"""

import contextlib
import io
import sys
import time
from math import exp, expm1, log
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import sici

sys.path.insert(0, str(Path(__file__).parent))
import source_lateness as L

s3 = np.sqrt(3)
G = np.euler_gamma


def Cin(z):
    z = np.abs(z)
    out = np.zeros_like(z)
    big = z >= 1
    out[big] = G + np.log(z[big]) - sici(z[big])[1]
    w = z[~big] ** 2
    t = np.zeros_like(w)
    f = 1.0
    term = np.ones_like(w)
    import math

    for n in range(1, 13):
        t += (-1) ** (n + 1) * w**n / (2 * n * math.factorial(2 * n))
    out[~big] = t
    return out


def parts(u, v, c, x):
    d = u * u + v * v - 3
    a = 1 - (v - u) / s3
    b = 1 + (v - u) / s3
    e = 1 + (u + v) / s3
    cu, su, cv, sv = (
        np.cos(u * x / s3),
        np.sin(u * x / s3),
        np.cos(v * x / s3),
        np.sin(v * x / s3),
    )
    R = (
        -4
        / x**3
        * (
            u * v * d * x**3 * np.sin(x)
            - 6 * u * v * x * x * cu * cv
            + 6 * s3 * u * x * cu * sv
            + 6 * s3 * v * x * su * cv
            - 3 * (6 + d * x * x) * su * sv
        )
    )
    P = (
        sici(a * x)[1]
        + sici(b * x)[1]
        - sici(e * x)[1]
        + Cin(c * x)
        - G
        - np.log(x)
        + np.log(e)
        - np.log(np.abs(a * b))
    )
    Q = -sici(a * x)[0] - sici(b * x)[0] + sici(c * x)[0] + sici(e * x)[0]
    return R + d * d * (np.sin(x) * P + np.cos(x) * Q)


def w2(S, D, c, x):
    u, v = (S + D) / 2, (S - D) / 2
    f = 3 / (4 * u**3 * v**3)
    h = 1e-3
    F = lambda y: parts(u, v, c, y)
    d1 = (8 * (F(x + h) - F(x - h)) - (F(x + 2 * h) - F(x - 2 * h))) / (12 * h)
    return f * f * (F(x) ** 2 + d1**2)


def late(S, D, c):
    u, v = (S + D) / 2, (S - D) / 2
    d = u * u + v * v - 3
    L = np.log(np.abs((-c) * (1 + S / s3) * 3 / (3 - D * D)))
    return (3 * d / (4 * u**3 * v**3)) ** 2 * (
        (-4 * u * v + d * L) ** 2 + np.pi**2 * d * d * (S > s3)
    )


def nodes(n, g=10, lo=1e-13, top=400):
    x, w = np.polynomial.legendre.leggauss(g)
    out = []

    def pan(e, sg):
        for a, b in zip(e, e[1:]):
            y = np.exp((a + b) / 2 + (b - a) / 2 * x)
            out.append((sg * y, (b - a) / 2 * w * y))

    pan(np.linspace(np.log(lo), np.log(s3 - 1), 6 * n), -1)
    pan(np.linspace(np.log(lo), np.log(top), 10 * n), 1)
    t = np.concatenate([o[0] for o in out])
    wt = np.concatenate([o[1] for o in out])
    y, h = np.polynomial.legendre.leggauss(12 * n)
    D = (1 + y) / 2
    h = h / 2
    T, DD = np.meshgrid(t, D, indexing="ij")
    W = np.outer(wt, h)
    return s3 + T.ravel(), DD.ravel(), -(T / s3).ravel(), W.ravel()  # c=1-S/s3


def P(S, D, c, W, k2, F):
    J = ((S * S - 1) * (1 - D * D) / (S * S - D * D)) ** 2
    return (2 * W * J * F * k2).sum() * (8 / 9) ** 2 * 81 / 64


def radiation():
    for n in (2, 4, 8):
        S, D, c, W = nodes(n)
        print(
            "late limit, flat, n",
            n,
            len(S),
            "%.10f" % (P(S, D, c, W, late(S, D, c), 1.0) / 24),
        )
    S, D, c, W = nodes(8)
    bump = lambda s, r: np.exp(
        -(np.log((S + D) / 2 / r) ** 2 + np.log((S - D) / 2 / r) ** 2) / (2 * s * s)
    )
    for nm, F in (
        ("flat", 1.0),
        ("bump 0.5 at peak", bump(0.5, s3 / 2)),
        ("bump 0.1 at peak", bump(0.1, s3 / 2)),
        ("bump 0.01 at peak", bump(0.01, s3 / 2)),
    ):
        L = P(S, D, c, W, late(S, D, c), F)
        print(
            nm,
            "x*(P/late-1):",
            [
                f"{x:.0e}: {x*(P(S,D,c,W,w2(S,D,c,x),F)/L-1):.2f}"
                for x in (400.0, 1e3, 3e3, 1e4)
            ],
        )


def ripple():
    pool = get_context("spawn").Pool(
        8, initializer=L._warm, initargs=(("LambdaCDM", "QCD_Consistent"),)
    )
    for m, k, lo, hi, n in (
        ("LambdaCDM", 2e6, 1.74, 1.80, 3000),
        ("QCD_Consistent", 2e6, 1.74, 1.80, 3000),
        ("QCD_Consistent", 2e6, 1.750, 1.7502, 800),
        ("QCD_Consistent", 3e8, 1.75, 1.7506, 1500),
    ):
        s = np.linspace(lo, hi, n)
        W, _ = L.kernels(m, k, np.c_[s, 0 * s, 0 * s], pool)
        W = W**2
        for x in (400.0, 1e3, 1e4, 1e5, 1e6):
            y = W[:, L.XS.index(x)]
            c = np.polyfit(s - lo, y, 3)
            r = y / np.polyval(c, s - lo) - 1
            f = np.abs(np.fft.rfft(r * np.hanning(n)))
            q = 1 + f[1:].argmax()
            print(
                f"{m} {k:.0e} Sigma {lo}-{hi} x={x:.0e}: mean {y.mean():.3e}, rms ripple {r.std():.3f}, sign changes {(np.diff(np.sign(r))!=0).sum()}, strongest period {(hi-lo)/q:.1e}"
            )


def convergence():
    pool = get_context("spawn").Pool(
        8, initializer=L._warm, initargs=(("QCD_Consistent",),)
    )
    flat = lambda p: np.ones_like(p)
    for k, fs in ((2e6, (1, 2, 4, 8)), (3e8, (2, 4))):
        prev = None
        for f in fs:
            N = L.nodes(f)
            t = time.time()
            v = L.spectrum(N, k, L.kernels("QCD_Consistent", k, N, pool)[0], flat)
            v = np.append(v[[L.XS.index(x) for x in (1e3, 2e3, 1e4, 1e5, 1e6)]], v[-1])
            print(
                "%.0e" % k,
                len(N),
                "final %.6e" % v[-1],
                "change on doubling" if prev is not None else "",
                [] if prev is None else ["%+.1e" % g for g in v / prev - 1],
                "late err",
                ["%+.1e" % g for g in v[:-1] / v[-1] - 1],
                "%.0fs" % (time.time() - t),
                flush=True,
            )
            prev = v


def wbg():
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    with contextlib.redirect_stdout(io.StringIO()):
        return QCD_Consistent_Cosmology(0, Mpc_units(), Planck2018(), max_z=1e20)


def narrow(sigma, p):
    x, w = np.polynomial.legendre.leggauss(6)
    y, h = np.polynomial.legendre.leggauss(8)
    top = 6 * sigma * L.R3
    half = min(1, top) / 2
    out = []
    for j, (d, wd) in enumerate(zip(half * (1 + y), half * h)):
        e = np.linspace(log(min(1e-7, sigma * 1e-3)), log(top), p + j)
        for a, b in zip(e, e[1:]):
            v = np.exp((a + b) / 2 + (b - a) / 2 * x)
            for s in (1, -1):
                out.extend(zip(L.R3 + s * v, [d] * 6, (b - a) / 2 * w * v * wd))
    return np.array(out)


def start():
    c = wbg()
    u, t = L.background("QCD_Consistent")
    print(
        "start: |w|^2 raw, and times [c*(w*)]^4, over the value at 9 e-folds, less one"
    )
    for k, q, r in (
        (1e5,) * 3,
        (2e6,) * 3,
        (3e7,) * 3,
        (3e8,) * 3,
        (2e6, 2.449e7, 2.449e7),
        (1e5, 9e4, 8.5e4),
    ):
        raw, cor = [], []
        for n in (5, 6, 7, 8, 9):
            L.START = exp(-n)
            a = abs(L.running("QCD_Consistent", k, q, r, [1e3])[0][-1]) ** 2
            ub = float(
                np.interp(
                    -(log(L.START) + log(k) - log(max(q, r))),
                    -(log(k) + u - t[:, 0]),
                    u,
                )
            )
            w = c.wBackground(expm1(ub))
            raw.append(a)
            cor.append(a * ((1 + w) / (5 + 3 * w)) ** 4)
        print(
            "%.1e %.1e %.1e" % (k, q, r),
            ["%+.1e" % (v / raw[-1] - 1) for v in raw],
            "|",
            ["%+.1e" % (v / cor[-1] - 1) for v in cor],
        )


def bumps():
    pool = get_context("spawn").Pool(
        8, initializer=L._warm, initargs=(("QCD_Consistent",),)
    )
    print(
        "narrow bumps at 2k*/k = sqrt3: change of P_h on doubling, at x=1e4,1e5,1e6,stop"
    )
    for k in (2e6, 3e7):
        for sg in (1e-2, 1e-3):
            prev = None
            for p in (31, 61, 121):
                N = narrow(sg, p)
                tt = time.time()
                v = L.spectrum(
                    N,
                    k,
                    L.kernels("QCD_Consistent", k, N, pool)[0],
                    L.bump(k * L.R3 / 2, sg),
                )
                v = np.append(v[[L.XS.index(x) for x in (1e4, 1e5, 1e6)]], v[-1])
                if prev is not None:
                    print(
                        "  %.0e sigma %g" % (k, sg),
                        len(N),
                        ["%+.1e" % g for g in v / prev - 1],
                        "late err",
                        ["%+.1e" % g for g in v[:-1] / v[-1] - 1],
                        "%.0fs" % (time.time() - tt),
                        flush=True,
                    )
                prev = v


ZS = (1e6, 1e8)


def fine(names):
    """A worker's start: the settings first, since the tables are cached at the step they were made with."""
    L.MATCH, L.DU_LATE = 1000.0, 1e-4
    L._warm(names)


def one(a):
    """ln A and theta - p X at each z of ZS below the match, and the redshift where this T starts."""
    m, p = a
    u, t = L.background(m)
    lp = log(p)
    lx = lp + u - t[:, 0]
    at = lambda v: float(np.interp(-v, -lx, u))
    T = L.late_tables(m)
    b = at(-7.0)
    i = int(np.searchsorted(-T["u"], -at(log(L.MATCH))))
    y = np.array([1.0, 0, 1, 0, 0, 0])
    L.library().run(
        L._pointer(t), u[0], L.DU, len(u), lp, lp, lp, b, T["u"][i], L._pointer(y), 60
    )
    n = int(np.searchsorted(-T["u"], -log(ZS[0]))) + 2
    s = slice(i, max(n, i + 3))
    A, _, rate = L._leg(T, s, lp, y[0], y[1])
    X = np.concatenate(
        (
            [0],
            np.cumsum(
                (lambda f: (f[1:] + f[:-1]) / 2 * L.DU_LATE)(
                    np.sqrt(T["a"]) * np.exp(T["u"] - T["lnH"])
                )
            ),
        )
    )
    th = L._phase(rate) + np.angle(A[0])
    out = []
    for z in ZS:
        j = int(np.searchsorted(-T["u"], -log(z))) - i
        out.append(
            (np.log(abs(A[j])), th[j] - p * X[i + j])
            if 0 <= j < len(A)
            else (np.nan, np.nan)
        )
    return out, expm1(b)


def transfer():
    ps = np.geomspace(1e5, 3e8, 3479)  # 1000 a decade
    for m in L.MODELS:
        t = time.time()
        with get_context("spawn").Pool(8, initializer=fine, initargs=((m,),)) as pool:
            R = pool.map(one, [(m, p) for p in ps], chunksize=32)
        v = np.array([r[0] for r in R])
        zb = np.array([r[1] for r in R])
        from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
            QCD_Consistent_Cosmology,
        )
        from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
        from Units import Mpc_units
        import io, contextlib

        with contextlib.redirect_stdout(io.StringIO()):
            c = (
                LambdaCDM(0, Mpc_units(), Planck2018())
                if m == "LambdaCDM"
                else QCD_Consistent_Cosmology(0, Mpc_units(), Planck2018(), max_z=1e20)
            )
        w = np.array([c.wBackground(z) for z in zb])
        lc = np.log((1 + w) / (5 + 3 * w))
        x = np.log(ps)
        for iz, z in enumerate(ZS):
            ok = np.isfinite(v[:, iz, 0])
            if ok.sum() < 1500:
                continue
            la = (v[:, iz, 0] + lc)[ok]
            ph = np.unwrap(v[ok, iz, 1])
            xx = x[ok]
            print(
                f"{m} z={z:.0e} k>{np.exp(xx[0]):.1e}: ln A range {np.ptp(la-np.polyval(np.polyfit(xx,la,1),xx)):.2e}, residual phase range {np.ptp(ph):.2e} rad"
            )
            for step, lab in (
                (70, "14"),
                (40, "25"),
                (20, "50"),
                (10, "100"),
                (5, "200"),
                (2, "500"),
            ):
                n = np.arange(0, len(xx), step)
                e = slice(3 * step, n[-1] - 3 * step)
                ea = abs(CubicSpline(xx[n], la[n])(xx) - la)[e]
                ep = abs(CubicSpline(xx[n], ph[n])(xx) - ph)[e]
                print(
                    f"   {lab:>4} a decade: ln A max {ea.max():.1e} median {np.median(ea):.1e}; phase max {ep.max():.1e} median {np.median(ep):.1e} rad"
                )
        print("%.0f s" % (time.time() - t), flush=True)


def kernels():
    sh = [
        (1.05, 0.0),
        (1.5, 0.3),
        (1.7, 0.0),
        (1.73, 0.0),
        (1.735, 0.0),
        (1.8, 0.5),
        (2.0, 0.0),
        (3.0, 0.9),
        (8.0, 0.2),
    ]
    ref = {}
    for S, D in sh:
        a = np.array([S]), np.array([D]), np.array([1 - S / np.sqrt(3)])
        ref[S] = [float(w2(*a, x)[0]) for x in (400.0, 1e4)]
    for m, du, dl in (
        (100, 4e-4, 3e-4),
        (100, 4e-4, 1e-4),
        (300, 4e-4, 1e-4),
        (1000, 4e-4, 1e-4),
        (1000, 4e-4, 3e-5),
    ):
        L.MATCH = m
        L.DU_LATE = dl
        L.late_tables.cache_clear()
        L.late_tables("radiation")
        t = time.time()
        g = []
        for S, D in sh:
            w = (
                abs(
                    L.running(
                        "radiation",
                        1.0,
                        (S + D) / 2,
                        (S - D) / 2,
                        [400.0, 1e4],
                        z_stop=251.0,
                        x_stop=1e6,
                    )[0]
                )
                ** 2
            )
            g.append([w[0] / ref[S][0], w[1] / ref[S][1]])
        g = np.array(g) / 1e-18
        n = 81 / 64
        print(
            m,
            dl,
            "err at x=400",
            ["%+.0e" % v for v in g[:, 0] / n - 1],
            "at 1e4",
            ["%+.0e" % v for v in g[:, 1] / n - 1],
            "%.3f s each" % ((time.time() - t) / len(sh)),
        )
    for top in (60, 400, 4000):
        S, D, c, W = nodes(4, top=top)
        print(
            "flat late, Sigma to",
            top,
            "%.7f" % (24 * P(S, D, c, W, late(S, D, c), 1.0) / 24),
        )


if __name__ == "__main__":
    globals()[sys.argv[1]]()
