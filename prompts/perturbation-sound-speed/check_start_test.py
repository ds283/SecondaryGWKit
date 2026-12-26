"""
Prompt 01, Q4: a check of docs/one-loop-planning/accuracy_t_start.py that shares no code with it, and
why its result is so much better than AUDIT.md section 9.3 expected.

T at horizon crossing from starts 5 and 8 e-folds outside against 11, on the real QCD_Cosmology, with the
start's normalisation g(w) = (3 + 3w)/(5 + 3w) divided out, for two choices of the start's w:

  wBackground   4 g_s/(3 g_rho) - 1 of the plasma, which accuracy_t_start.py uses
  w_H           2 epsilon/3 - 1 from the code's own H, which measure_fit_mismatch.py uses

Why they differ. Let X = H^2 (1 + w). With w = wBackground, X is proportional to T s, and d ln X/dN =
-3(1 + c_s^2) holds exactly for c_s^2 = 1/(3 + d ln g_s/d ln T), whatever g_rho is. With R = Phi +
(2/3)(Phi + Phi')/(1 + w), the T equation then gives, outside the horizon,

    R' = Phi' (w - w_H)/(1 + w),

a product of two small numbers. With w_H in g(w) the error is of first order in w - w_H instead.

epsilon is differenced from ln H and no BackgroundModel is built. No Ray, no datastore; ten seconds.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/perturbation-sound-speed/check_start_test.py
"""

import contextlib
import io
from math import exp, expm1, log
from multiprocessing import get_context

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

STARTS = (5, 8)
DEEP = 11


def g(w):
    return (3 + 3 * w) / (5 + 3 * w)


def work(k_inv):
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    with contextlib.redirect_stdout(io.StringIO()):
        c = QCD_Cosmology(store_id=0, units=units, params=Planck2018(), max_z=1e20)
    lnk = log(k_inv / units.Mpc)
    cuts = sorted(map(float, c.integration_break_points(1e5, 1e19, kind="all")))

    def lnH(u):
        return log(c.Hubble(expm1(u)))

    def eps(u, h=1e-3):
        for cut in cuts:
            if abs(u - cut) < 2 * h:
                # one-sided, on u's own side of a declared break
                s = 1 if u >= cut else -1
                f = [lnH(u + s * i * h) for i in range(5)]
                return s * (-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / (12 * h)  # fmt: skip
        return (lnH(u - 2 * h) - 8 * lnH(u - h) + 8 * lnH(u + h) - lnH(u + 2 * h)) / (12 * h)  # fmt: skip

    def depth(u):
        return lnk + u - lnH(u)

    def rhs(N, y):
        cs2, e = c.wPerturbations(expm1(-N)), eps(-N)
        mass = 3 * (1 + cs2) - 2 * e + cs2 * exp(2 * depth(-N))
        return [y[1], -(4 - e + 3 * cs2) * y[1] - mass * y[0]]

    u_exit = brentq(depth, 18, 45)
    out = {}
    for n in STARTS + (DEEP,):
        u0 = brentq(lambda u: depth(u) + n, 18, 45)
        edges = [u0] + [q for q in reversed(cuts) if u_exit < q < u0] + [u_exit]
        y = [1.0, 0.0]
        for a, b in zip(edges[:-1], edges[1:]):
            y = solve_ivp(
                rhs, (-a, -b), y, method="DOP853", rtol=1e-10, atol=1e-13, max_step=0.1
            ).y[:, -1]
        w = c.wBackground(expm1(u0)), 2 * eps(u0) / 3 - 1
        out[n] = [y[0] * g(v) for v in w]
    return k_inv, [
        out[n][i] / out[DEEP][i] - 1 for n in STARTS for i in (0, 1)
    ]  # fmt: skip


def main():
    with get_context("spawn").Pool(6) as pool:
        rows = pool.map(work, np.logspace(5, np.log10(3e8), 50), chunksize=1)
    v = np.abs([r for _, r in rows])
    print("| start | wBackground: median / largest | w_H: median / largest |\n|---|---|---|")  # fmt: skip
    for i, n in enumerate(STARTS):
        cells = [f"{np.median(v[:, j]):.1e} / {v[:, j].max():.1e}" for j in (2 * i, 2 * i + 1)]  # fmt: skip
        print(f"| {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
