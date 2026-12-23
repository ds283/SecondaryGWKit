"""How accurate is arXiv:2609.29078's kernel, end to end, in exact radiation domination?

`fpt_rd_quadrature.py` scored their trapezoid rule alone, fed exact transfer functions. This scores
the whole of their table path (github.com/gfranciolini/QCD-SIGW: core/modes.py, kernel_table.py,
export_kernels.py, read 2026-12-23): the scalar mode from Phi = 1, Phi' = 0 at a finite time; its
samples read by linear interpolation; the leading-order WKB continuation, with their matching; and
the trapezoid rule. It is this project's re-implementation, not their code. The background is exact
radiation, so their interpolation of H, w and a is not charged to them, and nor is their ODE
solver's own error (rtol 1e-9): `check_against_an_ode` shows the closed form used here for their
numerical solution agrees with a solve at their tolerances.

The score. With J = (Js, Jc) = int_0^x xb f(xb) (sin xb, cos xb) dxb the kernel is
x I = Jc sin x - Js cos x, and the averaged kernel is (Js^2 + Jc^2)/2.
  E_kernel = |J - J_ref| / |J_ref|            the kernel, over its oscillation envelope
  E_power  = | |J|^2/|J_ref|^2 - 1 |          the averaged kernel they tabulate
J_ref is Gauss-Legendre from xb = 0, exact ingredients.

    PYTHONPATH=. ./venv/bin/python docs/one-loop-planning/accuracy_fpt_pipeline.py [--grid]

--grid also runs their whole (t, s) table (about 35,000 kernels, some two minutes on nine processes) and
integrates it for a scale-invariant spectrum.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

CS = 1.0 / np.sqrt(3.0)
X_C = 400.0
BUCKETS = np.unique(np.round(np.geomspace(500, 100000, 40)).astype(int))
BG = np.geomspace(1e-20, 2.0, 8000)  # their global grid for the friction integral
LAYERS = ("initial", "interp", "wkb", "trapezoid", "all", "all but interp")
# which of their approximations each layer switches on
SWITCH = {
    "initial": dict(ic=1, interp=0, wkb=0, trap=0),
    "interp": dict(ic=0, interp=1, wkb=0, trap=0),
    "wkb": dict(ic=0, interp=0, wkb=1, trap=0),
    "trapezoid": dict(ic=0, interp=0, wkb=0, trap=1),
    "all": dict(ic=1, interp=1, wkb=1, trap=1),
    "all but interp": dict(ic=1, interp=0, wkb=1, trap=1),
}


def phi(x):
    """Phi(x) and dPhi/dx, exact, Phi -> 1."""
    y = CS * np.asarray(x, dtype=float)
    small = y < 0.05
    ys = np.where(small, 1.0, y)
    s, c = np.sin(ys), np.cos(ys)
    F = 3 * (s - ys * c) / ys**3
    dF = 3 * s / ys**2 - 3 * F / ys
    y2 = y * y
    Fs = 1 - y2 / 10 * (1 - y2 / 28 * (1 - y2 / 54 * (1 - y2 / 88)))
    dFs = -y / 5 * (1 - y2 / 14 * (1 - y2 / 36 * (1 - y2 / 66)))
    return np.where(small, Fs, F), CS * np.where(small, dFs, dF)


def chi(x):
    """The decaying solution, 3 (cos y + y sin y)/y^3 (-> 3/y^3), and its derivative in x."""
    y = CS * x
    C = 3 * (np.cos(y) + y * np.sin(y)) / y**3
    return C, CS * (3 * np.cos(y) / y**2 - 3 * C / y)


def their_solution(x, x_in, ic):
    """What their ODE solves: exact Phi, or the solution with Phi = 1, Phi' = 0 at x_in."""
    p, d = phi(x)
    if not ic:
        return p, d
    p0, d0 = phi(np.array([x_in]))
    c0, e0 = chi(np.array([x_in]))
    det = (p0 * e0 - c0 * d0)[0]
    A, B = e0[0] / det, -d0[0] / det
    c, e = chi(x)
    return A * p + B * c, A * d + B * e


def their_leg(q, eta, eta_in, sw):
    """Phi and dPhi/deta of one leg on the grid `eta` (k = 1), by their route."""
    if not (sw["interp"] or sw["wkb"]):
        p, d = their_solution(q * eta, q * eta_in, sw["ic"])
        return p, q * d
    # matching: first point of an 8000-point grid after which 6/x^2 < 1e-3 cs^2, times safety 2
    scan = np.geomspace(eta_in, X_C, 8000)
    ok = 6.0 / scan**2 < 1e-3 * (CS * q) ** 2
    eta_m = min(2.0 * scan[np.argmax(ok)], X_C) if ok.any() else X_C
    P, D = their_solution(q * eta, q * eta_in, sw["ic"])
    D = q * D
    if sw["interp"]:
        n = int(np.clip(25 * q * (eta_m - eta_in) / (2 * np.pi), 1000, 20000))
        n = BUCKETS[min(np.searchsorted(BUCKETS, n), len(BUCKETS) - 1)]
        g = np.geomspace(eta_in, eta_m, n)
        X, dX = their_solution(q * g, q * eta_in, sw["ic"])
        early = eta <= eta_m
        P[early] = np.interp(eta[early], g, X)
        D[early] = np.interp(eta[early], g, q * dX)
    if sw["wkb"]:
        late = eta > eta_m
        e = eta[late]
        X0, dX0 = their_solution(np.array([q * eta_m]), q * eta_in, sw["ic"])
        X0, dX0 = X0[0], q * dX0[0]
        # their match_C drops the amplitude's derivative, 2 X0/eta_m here, from X0'
        # y = int f1 = 4 ln(eta), read by linear interpolation; z = cs (eta - eta_m)
        lnBG = 4 * np.log(BG)
        y = np.interp(e / 1e4, BG, lnBG) - np.interp(eta_m / 1e4, BG, lnBG)
        A = np.exp(-y / 2)
        w = q * CS
        th = w * (e - eta_m)
        C, S = np.cos(th), np.sin(th)
        P[late] = A * (X0 * C + dX0 / w * S)
        D[late] = -2 / e * P[late] + A * (-X0 * w * S + dX0 * C)
    return P, D


def source_times_a(eta, P1, D1, P2, D2):
    f = 4 / 3 * P1 * P2 + 4 / 9 * eta * (D1 * P2 + P1 * D2) + 4 / 9 * eta**2 * D1 * D2
    return eta * f


def gauss_grid(lo, hi, fastest, panels=4, nodes=16):
    """Composite Gauss-Legendre: `panels` panels per period of the fastest leg."""
    n = max(4, int(np.ceil((hi - lo) * fastest / (2 * np.pi) * panels)))
    edges = np.linspace(lo, hi, n + 1)
    x, w = np.polynomial.legendre.leggauss(nodes)
    h = 0.5 * np.diff(edges)
    return ((edges[:-1] + h)[:, None] + h[:, None] * x).ravel(), np.outer(h, w).ravel()


def reference(u, v, panels=4):
    eta, w = gauss_grid(0.0, X_C, max(1.0, CS * max(u, v)), panels)
    P1, D1 = phi(u * eta)
    P2, D2 = phi(v * eta)
    g = w * source_times_a(eta, P1, u * D1, P2, v * D2)
    return np.array([np.dot(g, np.sin(eta)), np.dot(g, np.cos(eta))])


def theirs(u, v, layer):
    sw = SWITCH[layer]
    eta_in = 1e-2 / max(u, v, 1.0)
    if sw["trap"]:
        n = int(np.clip(45 * max(u, v, 1.0) * X_C / (2 * np.pi), 800, 200000))
        eta = np.geomspace(eta_in, X_C, n)
    else:
        eta, w = gauss_grid(eta_in, X_C, max(1.0, CS * max(u, v)), 6)
    P1, D1 = their_leg(u, eta, eta_in, sw)
    P2, D2 = their_leg(v, eta, eta_in, sw)
    g = source_times_a(eta, P1, D1, P2, D2)
    if sw["trap"]:
        J = np.array(
            [np.trapezoid(g * np.sin(eta), eta), np.trapezoid(g * np.cos(eta), eta)]
        )
    else:
        J = np.array([np.dot(w * g, np.sin(eta)), np.dot(w * g, np.cos(eta))])
    return J


def score(J, R):
    n = np.hypot(*R)
    return np.hypot(*(J - R)) / n, abs((J @ J) / (R @ R) - 1)


def check_against_an_ode():
    """their_solution against an 8th-order Dormand-Prince solve at their tolerances, q = 1."""
    x_in, x_m = 1e-2, 268.0
    x = np.geomspace(x_in, x_m, 1130)
    sol = solve_ivp(
        lambda e, s: [s[1], -4 / e * s[1] - CS**2 * s[0]],
        (x_in, x_m),
        [1.0, 0.0],
        method="DOP853",
        t_eval=x,
        rtol=1e-9,
        atol=1e-11,
    )
    p, _ = their_solution(x, x_in, 1)
    env = np.minimum(1.0, 9 / x**2)
    e, _ = phi(x)
    print(
        f"their ODE at rtol 1e-9 against the closed form for it: {np.max(abs(sol.y[0]-p)/env):.1e} "
        f"of the envelope; that closed form against the exact Phi: {np.max(abs(p-e)/env):.1e}"
    )


def table():
    rows = []
    print("\nE_kernel, one of their approximations at a time, then all together")
    print("| t | s | u | v | " + " | ".join(LAYERS) + " | all: E_power | ref check |")
    print("|---" * (len(LAYERS) + 6) + "|")
    for s in (0.0, 0.5):
        for t in (0.1, 0.3, 0.7, 1.0, 1.5, 3.0, 10.0, 30.0, 100.0, 1000.0):
            u, v = (t + s + 1) / 2, (t - s + 1) / 2
            R = reference(u, v)
            chk = score(reference(u, v, 6), R)[0]
            sc = {name: score(theirs(u, v, name), R) for name in LAYERS}
            rows.append(
                dict(t=t, s=s, u=u, v=v, J_ref=list(R), scores=sc, ref_check=chk)
            )
            print(
                f"| {t:g} | {s:g} | {u:.3g} | {v:.3g} | "
                + " | ".join(f"{sc[n][0]:.1e}" for n in LAYERS)
                + f" | {sc['all'][1]:.1e} | {chk:.0e} |",
                flush=True,
            )
    return rows


GRID_LAYERS = ("trapezoid", "all but interp", "all")


def late_time(t, s):
    """Kohri-Terada eq. (27): the averaged kernel at x -> infinity."""
    A = -5 + s**2 + t * (2 + t)
    d = (1 - s + t) * (1 + s + t)
    log = -d + 0.5 * A * np.log(np.abs((-2 + t * (2 + t)) / (3 - s**2)))
    above = np.heaviside(t - np.sqrt(3.0) + 1, 0.5)
    return 288 * A**2 / d**6 * (np.pi**2 / 4 * A**2 * above + log**2)


def t_grid():
    tr = np.sqrt(3.0) - 1
    d = np.geomspace(1e-6, 0.2, 520)
    a = np.geomspace(1e-3, tr - 0.2, 177)
    b = np.geomspace(tr + 0.2, 3000.0, 228)
    return np.unique(np.concatenate([a, tr - d, tr + d, b]))


def one(ts):
    t, s = ts
    u, v = (t + s + 1) / 2, (t - s + 1) / 2
    R = reference(u, v)
    out = [R @ R]
    for name in GRID_LAYERS:
        J = theirs(u, v, name)
        out += [J @ J, np.hypot(*(J - R)) / np.hypot(*R)]
    return out


def grid(processes, thin):
    T, S = t_grid()[::thin], np.linspace(0, 1 - 1e-9, 24)
    pts = [(t, s) for t in T for s in S]
    with Pool(processes) as pool:
        out = np.array(pool.map(one, pts, chunksize=20)).reshape(len(T), len(S), -1)
    W = (T[:, None] * (T[:, None] + 2) * (1 - S**2)) ** 2
    W = W / ((1 - S + T[:, None]) * (1 + S + T[:, None])) ** 2

    def integral(K):  # x_c^2 P_h / A^2 for a scale-invariant spectrum, K = |J|^2
        return 4 * np.trapezoid(np.trapezoid(W * K / 2, S, axis=1), T)

    ref = integral(out[..., 0])
    late = integral(2 * late_time(T[:, None], S[None, :]))
    print(
        f"\nScale-invariant spectrum on their (t, s) grid ({len(T)} x {len(S)}), x_c^2 P_h/A^2:"
        f"\n  late-time closed form {late:.4f} (Kohri-Terada: 24 x 0.8222 = {24*0.8222:.4f})"
        f"\n  exact kernel at x_c = 400 {ref:.4f} ({ref/late-1:+.1e} of the late-time value)"
    )
    result = dict(late=late, exact=ref)
    share = W * out[..., 0] * np.gradient(T)[:, None] * np.gradient(S)[None, :]
    share = share.ravel() / share.sum()
    for i, name in enumerate(GRID_LAYERS):
        total = integral(out[..., 1 + 2 * i])
        e = out[..., 2 + 2 * i].ravel()
        order = np.argsort(e)
        cum = np.cumsum(share[order])
        q = [e[order][np.searchsorted(cum, p)] for p in (0.1, 0.5, 0.9)]
        result[name] = dict(integral=total, relative=total / ref - 1, E_kernel=q)
        print(
            f"  {name}: {total:.4f} ({total/ref-1:+.1e} of the exact kernel's); E_kernel at the "
            "10/50/90 % points, weighted by contribution to the integral: "
            + " / ".join(f"{x:.1e}" for x in q)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--thin", type=int, default=1, help="keep every n-th t")
    parser.add_argument("--json")
    args = parser.parse_args()
    check_against_an_ode()
    result = dict(table=table())
    if args.grid:
        result["grid"] = grid(args.processes, args.thin)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=float))
