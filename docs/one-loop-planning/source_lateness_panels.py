"""
Can the averaged kernel be interpolated on panels in (Sigma, Delta)? For SOURCE-LATENESS.md section 5a. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_panels.py kernel 2e6 1e5 1e-3 25000
    ... delta | entry

kernel K X TOL CAP: |w|^2 on QCD_Consistent, normalised by c_*(w*)^4, on panels of 10 Gauss nodes in Sigma by 14 in Delta
(7 by symmetry). A panel is halved until its last two Legendre coefficients are below TOL of its largest value, or CAP
kernels are spent. The interpolant is then compared with fresh kernels at random points; points outside kept panels are left out.
delta: how many nodes in Delta are needed. entry: T interpolated in ln p at fixed p X through horizon entry.
"""

import sys, time

sys.path.insert(0, "docs/one-loop-planning")
import numpy as np, source_lateness as L
from multiprocessing import get_context
from math import expm1, log
from scipy.interpolate import CubicSpline
import contextlib, io
from numpy.polynomial.legendre import leggauss, legvander

m = "QCD_Consistent"
P = 10


def setup(n):
    global WB
    L.MATCH, L.DU_LATE = 300.0, 1e-4
    L._warm(n)
    import io, contextlib
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    with contextlib.redirect_stdout(io.StringIO()):
        c = QCD_Consistent_Cosmology(0, Mpc_units(), Planck2018(), max_z=1e20)
    v = np.arange(np.log(1e6), np.log(1e19), 2e-3)
    WB = v, np.array([c.wBackground(np.expm1(a)) for a in v])


def norm(k, s, d):
    u, t = L.background(m)
    lx = np.log(k * (s + d) / 2) + u - t[:, 0]
    b = np.interp(7.0, -lx, u)
    w = np.interp(b, *WB)
    return ((1 + w) / (5 + 3 * w)) ** 4 * 81 / 16 * 1.0


def ker(a):
    return abs(
        L.running(
            m,
            a[0],
            a[0] * (a[1] + a[2]) / 2,
            a[0] * (a[1] - a[2]) / 2,
            [],
            x_stop=a[3],
            z_stop=300.0,
        )[0][-1]
    ) ** 2 * norm(*a[:3])


gx, gw = leggauss(P)
V = np.linalg.inv(legvander(gx, P - 1))
dx, _ = leggauss(14)
D = dx[7:]  # even in Delta: seven nodes on [0,1]
VD = np.linalg.inv(legvander(dx, 13))


def kernel(k, x, tol, cap):
    t0 = time.time()
    with get_context("spawn").Pool(8, initializer=setup, initargs=((m,),)) as pool:
        go = lambda pts: np.array(
            pool.map(ker, [(k, s, d, x) for s, d in pts], chunksize=16)
        )
        todo = [
            *zip(
                *(lambda e: (e[:-1], e[1:]))(
                    np.array([1, 1.3, 1.6, 1.9, 2.2, 2.6, 3.2])
                )
            )
        ]
        done = []
        n = 0
        while todo and n < cap:
            S = [(a + b) / 2 + (b - a) / 2 * gx for a, b in todo]
            K = go([(s, d) for p in S for s in p for d in D]).reshape(len(todo), P, 7)
            n += K.size
            nxt = []
            for (a, b), v in zip(todo, K):
                c = V @ v
                tail = (abs(c[-2:]).max(0) / abs(v).max(0)).max()
                if tail < tol or b - a < 1e-6:
                    done.append((a, b, v))
                else:
                    nxt += [(a, (a + b) / 2), ((a + b) / 2, b)]
            todo = nxt
        print(
            f"k={k:.0e} x={x:.0e} tol {tol:.0e}: {n} kernels made, {len(done)} panels kept = {len(done)*P*7} kernels, left over {len(todo)} panels, {time.time()-t0:.0f}s",
            flush=True,
        )
        done.sort(key=lambda t: t[0])
        A = np.array([d[0] for d in done])
        B = np.array([d[1] for d in done])
        W = np.array([V @ d[2] for d in done])
        print(
            "  narrowest panel %.1e; panels by Sigma:" % (B - A).min(),
            {
                f"{a}-{b}": int(((A >= a) & (A < b)).sum())
                for a, b in (
                    (1, 1.6),
                    (1.6, 1.72),
                    (1.72, 1.74),
                    (1.74, 1.9),
                    (1.9, 2.2),
                    (2.2, 3.2),
                )
            },
        )

        def interp(s, d):
            i = np.clip(np.searchsorted(A, s, side="right") - 1, 0, len(A) - 1)
            ok = s <= B[i]
            y = (2 * s - A[i] - B[i]) / (B[i] - A[i])
            full = np.concatenate((W[i][:, :, ::-1], W[i]), axis=2)  # Delta -> -Delta
            return (
                np.einsum(
                    "ni,nij,jk,nk->n", legvander(y, P - 1), full, VD.T, legvander(d, 13)
                ),
                ok,
            )

        rng = np.random.default_rng(1)
        for lab, s, d in (
            ("anywhere 1.05-3", rng.uniform(1.05, 3, 300), rng.uniform(0, 0.95, 300)),
            (
                "near resonance 1.7-1.8",
                rng.uniform(1.7, 1.8, 300),
                rng.uniform(0, 0.95, 300),
            ),
            (
                "bump 0.01 at sqrt3",
                3**0.5 * np.exp(0.007 * rng.normal(size=300)),
                abs(0.0122 * rng.normal(size=300)),
            ),
            (
                "bump 0.001 at sqrt3",
                3**0.5 * np.exp(0.0007 * rng.normal(size=300)),
                abs(0.00122 * rng.normal(size=300)),
            ),
        ):
            v = go(zip(s, d))
            i, ok = interp(s, d)
            e = (i / v - 1)[ok]
            print(
                f"  {lab:24s} interpolated/direct-1: mean {(i[ok].sum()/v[ok].sum()-1):+.1e}, median {np.median(abs(e)):.1e}, 95% {np.quantile(abs(e),.95):.1e}, max {abs(e).max():.1e}  ({ok.sum()} points)",
                flush=True,
            )
        print("  %.0fs" % (time.time() - t0))


def delta():
    with get_context("spawn").Pool(8, initializer=setup, initargs=((m,),)) as pool:
        d = np.linspace(0, 0.98, 50)
        for k, x in ((2e6, 1e5), (3e7, 1e6)):
            for s in (3**0.5, 1.735, 1.8):
                v = np.array(pool.map(ker, [(k, s, a, x) for a in d]))
                out = []
                for n in (14, 20, 28, 40):
                    g = leggauss(n)[0]
                    f = np.array(pool.map(ker, [(k, s, abs(a), x) for a in g]))
                    out.append(
                        "%d: %.1e"
                        % (
                            n,
                            abs(
                                legvander(d, n - 1)
                                @ np.linalg.solve(legvander(g, n - 1), f)
                                / v
                                - 1
                            ).max(),
                        )
                    )
                print(
                    f"k={k:.0e} x={x:.0e} Sigma={s:.4f}: largest error by nodes over (-1,1):",
                    out,
                )


Y = np.geomspace(0.03, 100, 160)


def one(p):
    u, t = L.background(m)
    lp = log(p)
    lx = lp + u - t[:, 0]
    f = np.sqrt(t[:, 2]) * np.exp(u - t[:, 0])
    X = np.zeros_like(f)
    X[:-1] = np.cumsum(((f[1:] + f[:-1]) / 2)[::-1])[::-1] * L.DU
    b = float(np.interp(7.0, -lx, u))
    us = np.interp(-np.log(Y / p), -np.log(X[:-1] + 1e-300), u[:-1])
    y = np.array([1.0, 0, 1, 0, 0, 0])
    here = b
    T = []
    for to in us:
        L.library().run(
            L._pointer(t), u[0], L.DU, len(u), lp, lp, lp, here, to, L._pointer(y), 80
        )
        here = to
        T.append((y[0], y[1]))
    return T, expm1(b)


def entry():
    t0 = time.time()
    ps = np.geomspace(1e5, 3e8, 3479)
    with get_context("spawn").Pool(8, initializer=L._warm, initargs=((m,),)) as pool:
        R = pool.map(one, ps, chunksize=32)
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    with contextlib.redirect_stdout(io.StringIO()):
        c = QCD_Consistent_Cosmology(0, Mpc_units(), Planck2018(), max_z=1e20)
    w = np.array([c.wBackground(r[1]) for r in R])
    T = np.array([r[0] for r in R]) * ((1 + w) / (5 + 3 * w))[:, None, None]
    env = np.sqrt(T[:, :, 0] ** 2 + (T[:, :, 1] / np.maximum(Y, 1)[None]) ** 2)
    x = np.log(ps)
    print(
        "error of T at fixed p X, over the local envelope, by p X range: max / median"
    )
    for step, lab in ((70, "14"), (40, "25"), (20, "50"), (10, "100"), (5, "200")):
        n = np.arange(0, len(x), step)
        e = slice(3 * step, n[-1] - 3 * step)
        er = (abs(CubicSpline(x[n], T[n, :, 0])(x) - T[:, :, 0]) / env)[e]
        print(
            lab,
            [
                f"{a}-{b}: {er[:,(Y>=a)&(Y<=b)].max():.1e}/{np.median(er[:,(Y>=a)&(Y<=b)]):.0e}"
                for a, b in ((0.03, 0.3), (0.3, 3), (3, 30), (30, 100))
            ],
        )
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv[1:]
    (
        kernel(float(a[1]), float(a[2]), float(a[3]), int(a[4]))
        if a[0] == "kernel"
        else {"delta": delta, "entry": entry}[a[0]]()
    )
