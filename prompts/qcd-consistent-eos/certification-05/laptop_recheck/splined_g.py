"""qcd-consistent-eos prompt 05: is the ripple in G what makes the interval above the step wrong? The exact G of the direct solution is
replaced by one splined as production splines it (ln A and phi, cubic in ln (1 + z)) through the store's own nodes, and
nothing else is changed. "where the difference builds" is its running part, from below.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/certification-05/laptop_recheck/splined_g.py FOLDER READING     then with 0, 1, 2 and 3 for READING
FOLDER is measure_low_k.py's, with its `modes` done.
"""

import sys, pickle, ctypes
import gzip, json
from pathlib import Path

W, WHICH = sys.argv[1] + "/", sys.argv[2]
sys.argv = ["x", "modes"]  # low_k.py reads it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, measure_low_k as M
from math import *
from scipy.interpolate import make_interp_spline, CubicSpline


def extract(path):
    f = lambda x: float.fromhex(x) if isinstance(x, str) else x
    want = (4.228578e7, 4.278159e7, 2.491428e6, 1.915250e7)
    z, k, ke, par = {}, {}, {}, {}
    tau = []
    out = {}
    cols = None
    for l in gzip.open(path, "rt"):
        h = l[:60]
        if '"c":"redshift"' in h and '"t":"rec"' in l[-14:]:
            o = json.loads(l)
            z[o["d"]] = f(dict(o["k"])["z"])
        elif '"c":"wavenumber"' in h and '"t":"rec"' in l[-14:]:
            o = json.loads(l)
            k[o["d"]] = f(dict(o["k"])["k_inv_Mpc"])
        elif '"c":"wavenumber_exit_time"' in h and '"t":"rec"' in l[-14:]:
            o = json.loads(l)
            ke[o["d"]] = dict(o["k"])["k"]
        elif '"c":"BackgroundModel"' in h:
            if '"t":"class"' in l:
                bc = json.loads(l)["values"]["BackgroundModelValue"]["columns"]
            elif '"t":"val"' in l:
                o = json.loads(l)
                d = dict(zip(bc, o["v"]))
                tau.append((z[o["n"][0][2]], f(d["tau_Mpc"]), f(d["tau_lo_Mpc"])))
        elif '"c":"GkSource"' in h:
            if '"t":"class"' in l:
                cols = json.loads(l)["values"]["GkSourceValue"]["columns"]
            elif '"t":"rec"' in l[-14:]:
                o = json.loads(l)
                d = dict(o["k"])
                zr = z[d["z_response"]]
                kk = k[ke.get(d["k"], d["k"])]
                if (
                    abs(kk / 1e5 - 1) < 1e-6
                    and min(abs(zr / w - 1) for w in want) < 1e-4
                ):
                    par[o["d"]] = zr
                    out[zr] = []
            elif '"t":"val"' in l:
                i = l.find('"p":"') + 5
                q = l[i : i + 64]
                if q in par:
                    o = json.loads(l)
                    out[par[q]].append(
                        (z[o["n"][0][2]], dict(zip(cols, map(f, o["v"]))))
                    )
    pickle.dump((tau, out), open(W + "G.pkl", "wb"))


if not WHICH.isdigit():
    extract(WHICH)
    sys.exit()
made, _ = pickle.load(open(W + "modes.pkl", "rb"))
tau, Gs = pickle.load(open(W + "G.pkl", "rb"))
segs, starts, facts = made[M.Q]
Mpc = facts["units"]
ZS = 42533685.43220589
D_, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
lib = ctypes.CDLL(W + "direct.so")
lib.run.argtypes = [P, P, P, D_, D_, ctypes.c_long, *[D_] * 8, P, D_]
lib.run.restype = None
p = lambda a: a.ctypes.data_as(P)
lk = log(1e5 / Mpc)


def run(y, us, lq, lr, sq, sr, u, targets):
    out = {}
    low = min(targets)
    ts = set(targets)
    for g, h, e, c in segs:
        for v in sorted(
            (t for t in ts | {max(g[0], low)} if g[0] <= t < u and t >= low),
            reverse=True,
        ):
            lib.run(
                p(h),
                p(e),
                p(c),
                g[0],
                g[1] - g[0],
                len(g),
                lk,
                lq,
                lr,
                sq,
                sr,
                us,
                u,
                v,
                p(y),
                120,
            )
            u = v
            out[v] = y.copy()
        if u <= low:
            break
    return out


def case(z_r, qi, zlo, zhi):
    ur = log1p(z_r)
    a, b = log1p(zlo), log1p(zhi)
    fine = np.linspace(a, b, 120001)
    lq = log(M.KS[qi] / Mpc)
    g, h, e, c = next(s for s in segs if s[0][0] <= a + 1e-12 and s[0][-1] >= b)
    T = run(
        np.array([1.0, 0, 1, 0, 0, 0, 0]),
        -1.0,
        lq,
        lk,
        starts[qi],
        starts[4],
        segs[0][0][-1],
        [*fine[1:-1], a, b],
    )
    Y = np.array([T[v] for v in [a, *fine[1:-1], b]])
    # two homogeneous solutions of G's equation from the top of the interval to z_r
    H = []
    for y0 in ((1.0, 0.0), (0.0, 1.0)):
        r = run(
            np.array([0, 0, 0, 0, *y0, 0.0]),
            -1.0,
            lq,
            lk,
            -1,
            -1,
            b,
            [*fine[1:-1], a, ur],
        )
        H.append(
            (
                np.array([[r[v][4], r[v][5]] for v in [a, *fine[1:-1]]] + [list(y0)]),
                r[ur][4],
            )
        )
    (g1, e1), (g2, e2) = H
    K = (g1[:, 0] * e2 - g2[:, 0] * e1) / (g1[:, 0] * g2[:, 1] - g1[:, 1] * g2[:, 0])
    hh = np.interp(fine, g, h)
    C = c.reshape(-1, 3)
    al, be = (np.interp(fine, g, C[:, i]) for i in (1, 2))
    f = al * Y[:, 0] * Y[:, 2] + be * (
        Y[:, 1] * Y[:, 2] + Y[:, 3] * Y[:, 0] + Y[:, 1] * Y[:, 3]
    )
    s = -f * np.exp(fine - 2 * hh)
    w = np.full(len(fine), 2.0)
    w[1::2] = 4
    w[[0, -1]] = 1
    w *= (b - a) / (len(fine) - 1) / 3
    I = lambda k: (w * k * s).sum() * (1 + z_r) / Mpc**2
    key = min(Gs, key=lambda q: abs(q - z_r))
    rows = sorted(
        (z, v)
        for z, v in Gs[key]
        if v["amplitude"] is not None and (ZS if z_r < ZS else 0) < z < 1.187e10
    )
    un = np.log1p([z for z, _ in rows])
    A = np.array([v["amplitude"] for _, v in rows])
    th = np.array([v["theta_mod_2pi"] for _, v in rows])
    # k tau from y[6], the solver's own k dtau
    kt = np.array([T[v][6] for v in [a, *fine[1:-1], b]])
    inside = (un >= a) & (un <= b)
    ktn = CubicSpline(fine, kt)(np.clip(un, a, b))
    un, A, th, ktn = un[inside], A[inside], th[inside], ktn[inside]
    # phi = theta + k (tau_r - tau_s): remove a constant k tau_r
    phi = th - ktn
    phi = phi[0] + np.array([remainder(x - phi[0], 2 * pi) for x in phi])
    phi = np.unwrap(phi)
    lnA = make_interp_spline(un, np.log(A), k=3)
    ph = make_interp_spline(un, phi, k=3)
    m = (fine >= un[0]) & (fine <= un[-1])
    Gsp = np.zeros_like(fine)
    Gsp[m] = np.exp(lnA(fine[m])) * np.sin(ph(fine[m]) + kt[m])
    Kn = CubicSpline(fine, K)(un)
    Gn = A * np.sin(th)
    big = abs(np.sin(th)) > 0.3
    q = Gn[big] / Kn[big]
    pw = np.polyfit(un[big], np.log(abs(q)), 1)
    q0 = np.exp(np.polyval(np.polyfit(un[big], np.log(abs(q)), 1), un)) * np.sign(
        np.median(q)
    )
    print(
        f"  stored G at nodes / exact G: scatter {np.std(q/q0[big]):.1e} about a power {pw[0]:.4f}, nodes {len(un)}"
    )
    # the exact normalisation: ratio is a smooth function of z_s; use a smooth low-order fit
    rat = np.sign(np.median(q)) * np.exp(
        np.polynomial.Polynomial.fit(un[big], np.log(abs(q)), 1)(fine)
    )
    Ks = np.where(m, Gsp / rat, K)
    env = np.abs(K).max()
    E = np.array(
        [abs(K[max(0, i - 3000) : i + 3000]).max() for i in range(0, len(K), 3000)]
    ).repeat(3000)[: len(K)]
    mm = slice(6000, -6000)
    print(
        f"  splined G against exact, largest over envelope {(abs(Ks-K)/E)[mm].max():.1e}"
    )
    d = np.cumsum(w * (Ks - K) * s) * (1 + z_r) / Mpc**2
    print(
        "  exact G: %+.5e   G splined through the store's nodes: %+.5e" % (I(K), I(Ks))
    )
    tot = d[-1]
    print(
        "  where the difference builds, from below:",
        " ".join(
            f"z<{zz:.1e} {d[np.searchsorted(fine,log1p(zz))-1]/tot:+.2f}"
            for zz in (6e7, 1e8, 2e8, 4e8, 8e8, 1.2e9, 1.8e9)
            if a < log1p(zz) < b
        ),
    )


CASES = (
    (
        "q=1e3, response below the step",
        42285781.20196398,
        0,
        ZS * (1 + 1e-9),
        1836386956.0,
        8.78052e-14,
    ),
    (
        "q=1e3, response well below",
        2491427.5667259493,
        0,
        ZS * (1 + 1e-9),
        1836386956.0,
        -5.15421e-15,
    ),
    ("q=3162, to 5.378e7", 42285781.20196398, 1, 53780000.0, 1836386956.0, 1.22090e-13),
    (
        "q=1e3, response above the step",
        42781589.6624478,
        0,
        42781589.7,
        1836386956.0,
        1.60830e-13,
    ),
)
for title, zr, qi, lo, hi, store in [CASES[int(WHICH)]]:
    print(title, "store's value %+.5e" % store)
    case(zr, qi, lo, hi)
