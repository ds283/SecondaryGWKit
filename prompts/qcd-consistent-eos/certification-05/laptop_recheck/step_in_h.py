"""qcd-consistent-eos prompt 05: the step in H at 10 keV, in the triangle (1e5, 1e3, 1e5) on QCD_Cosmology. The late wave of store
and direct solution before and after it; and total / (1 + z) below it by the solver as used, at four times its steps, by
scipy's DOP853 on splines of the same tables, and with the delta function that a step puts into d ln H / d ln (1 + z).

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/certification-05/laptop_recheck/step_in_h.py FOLDER
FOLDER is measure_low_k.py's, with its `modes` done and both stores read.
"""

import sys, pickle, ctypes
from pathlib import Path

W = sys.argv[1] + "/"
sys.argv = ["x", "modes"]  # low_k.py reads it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, measure_low_k as M
from math import *
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

made, R = pickle.load(open(W + "modes.pkl", "rb"))
S = M.S
for n in (M.Q, M.C):
    t = pickle.load(open(W + n + ".pkl", "rb"))[1]
    for m in ((4, 0, 4), (4, 1, 4)):
        o = R[n, m][0]
        r = t[m]
        for lo, hi in ((4.3e7, 2e8), (1e6, 4.2e7), (2.1e4, 1e6), (240, 5e3)):
            a = o[(o[:, 0] >= lo) & (o[:, 0] < hi)]
            b = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
            s = (
                " direct A %.5e phi %+.5f res %.0e" % S.fit(a[:, 2], a[:, 1])
                if len(a) > 4
                else ""
            )
            print(
                n,
                m,
                "%.1e-%.1e" % (lo, hi),
                "store A %.5e phi %+.5f res %.0e" % S.fit(b[:, 3], b[:, 1]),
                s,
            )
segs, starts, facts = made[M.Q]
Mpc = facts["units"]
print(
    "segments (z):",
    [(round(expm1(s[0][0]), 1), round(expm1(s[0][-1]), 1)) for s in segs],
)
i = [
    j
    for j, s in enumerate(segs)
    if s[0][0] < log1p(4.253e7 + 1e5) and s[0][0] > log1p(4.2e7)
]
print("step segment", i)
j = i[0]
up, dn = segs[j], segs[j + 1]
print(
    "ln H step %.6e, e %.5f -> %.5f, cs2,alpha,beta"
    % (up[1][0] - dn[1][-1], up[2][0], dn[2][-1]),
    up[3][:3],
    dn[3][-3:],
)
lk, lq, lr = (log(M.KS[a] / Mpc) for a in (4, 0, 4))
lib = ctypes.CDLL(W + "direct.so")
D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
lib.run.argtypes = [P, P, P, D, D, ctypes.c_long, *[D] * 8, P, D]
lib.run.restype = None
p = lambda a: a.ctypes.data_as(P)
Z0 = 6e7
tz = np.array([4.2286e7, 3.8829e7, 3.3685e7, 2.8667e7, 2.2505e7])
r = pickle.load(open(W + M.Q + ".pkl", "rb"))[1][4, 0, 4]
tz = np.array([r[np.argmin(abs(r[:, 0] / z - 1)), 0] for z in tz])


def crun(per, targets, jump=0.0):
    y = np.array([1.0, 0, 1, 0, 0, 0, 0])
    out = {}
    u = segs[0][0][-1]
    for a, (g, h, e, c) in enumerate(segs):
        end = max(g[0], min(map(log1p, targets)))
        for v in sorted(
            [t for t in {*map(log1p, targets), end} if end <= t < u], reverse=True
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
                starts[0],
                starts[4],
                starts[5],
                u,
                v,
                p(y),
                per,
            )
            u = v
            out[v] = y.copy()
        if a == j and jump:  # delta function in e = dlnH/du: D = -d/du
            L = dn[1][-1] - up[1][0]  # ln H below less above
            y[5] = jumpf(y[4], y[5], L)
            y[1] = jumpT(y[0], y[1], L)
            y[3] = jumpT(y[2], y[3], L)
        if u <= min(map(log1p, targets)):
            break
    return out


# D^2 I+(1-e)DI+(..+e)I=0, e=-D lnH, delta only: Y=DI: DY=-(DlnH)Y+(DlnH) I  -> d(Y-I)/dlnH=-(Y-I)
jumpf = lambda I, Y, L: I + (Y - I) * exp(-L)
# T: D^2T+(4-e+3a)DT+(3(1+a)-2e+..)T=0: DY=-(DlnH)Y-2(DlnH)T
jumpT = lambda T, Y, L: -2 * T + (Y + 2 * T) * exp(-L)
base = crun(120, [Z0, *tz])
fine = crun(480, [Z0, *tz])
dl = crun(120, [Z0, *tz], 1)
# DOP853 on cubic splines of each side's table
y = base[log1p(Z0)].copy()[:6]
res = {}
u0 = log1p(Z0)
for (g, h, e, c), lo in ((up, up[0][0]), (dn, log1p(min(tz)))):
    sh = CubicSpline(g, h)
    se = sh.derivative()
    sc = [CubicSpline(g, c.reshape(-1, 3)[:, q]) for q in range(3)]

    def rhs(N, y):
        u = -N
        H = sh(u)
        E = se(u)
        a, al, be = (s(u) for s in sc)
        m = 3 * (1 + a) - 2 * E
        G = 4 - E + 3 * a
        xk, xq, xr = (exp(l + u - H) for l in (lk, lq, lr))
        f = al * y[0] * y[2] + be * (y[1] * y[2] + y[3] * y[0] + y[1] * y[3])
        return [
            y[1],
            -G * y[1] - (m + a * xq * xq) * y[0],
            y[3],
            -G * y[3] - (m + a * xr * xr) * y[2],
            y[5],
            -(1 - E) * y[5] - (xk * xk + E - 2) * y[4] - f * exp(u - 2 * H),
        ]

    ts = [-log1p(z) for z in tz if lo <= log1p(z) < u0]
    scale = np.maximum(abs(y), 1e-30)
    o = solve_ivp(
        rhs,
        (-u0, -lo),
        y,
        method="DOP853",
        rtol=1e-9,
        atol=1e-9 * np.array([2e-3, 1, 1e-4, 1e-1, abs(y[4]), 1e3 * abs(y[4])]),
        t_eval=sorted({*ts, -lo}),
    )
    for tt, yy in zip(o.t, o.y.T):
        res[-tt] = yy
    y = o.y[:, -1]
    u0 = lo
print(
    "z, store, direct, direct at 4x its steps, DOP853, direct with the delta function in e   [Mpc^2/(1+z)]"
)
for z in tz:
    v = log1p(z)
    s = r[np.argmin(abs(r[:, 0] - z)), 1]
    kk = min(res, key=lambda q: abs(q - v))
    print(
        "%.4e %+.5e %+.5e %+.5e %+.5e %+.5e"
        % (z, s, *(q[4] / Mpc**2 for q in (base[v], fine[v], res[kk], dl[v])))
    )
