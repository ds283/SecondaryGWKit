"""Is S&S's standardmodel2018.dat thermodynamically consistent, and how rough is it? Read-only."""

import sys, numpy as np
from math import log
from scipy.integrate import cumulative_trapezoid
from CosmologyModels.GenericEOS import QCD_EOS as Q
from Units.Mpc_units import Mpc_units

U = Mpc_units()
E = Q.QCD_EOS(U)
d = np.loadtxt(sys.argv[1])
T, g, eg, s, es = d.T
x = np.log(T)
print(
    "rows",
    len(T),
    "range",
    T[0],
    T[-1],
    "rows/decade %.1f" % ((len(T) - 1) / np.log10(T[-1] / T[0])),
    "monotone T",
    bool((np.diff(T) > 0).all()),
    "step ln T min/max %.6f %.6f" % (np.diff(x).min(), np.diff(x).max()),
)
print(
    "repeated-value rows (dg=0): below 20 keV %d, above %d"
    % ((np.diff(g)[T[1:] < 2e-5] == 0).sum(), (np.diff(g)[T[1:] >= 2e-5] == 0).sum())
)
# --- steps: second difference against local scale
for n, f in (("g_rho", g), ("g_s", s)):
    l = np.log(f)
    dl = np.diff(l)
    med = np.array([np.median(dl[max(0, i - 5) : i + 6]) for i in range(len(dl))])
    r = dl - med
    order = np.argsort(-abs(r))[:14]
    print(
        n,
        "largest isolated steps (T, d ln g beyond the local median):",
        ", ".join("%.4g:%+.1e" % (T[i], r[i]) for i in sorted(order)),
    )
w = 4 * s / (3 * g) - 1


# --- identity in integral form: d ln rho/dlnT = (T ds/dT)/rho => with rho=pi^2/30 g T^4, s=2pi^2/45 gs T^3:
# d(g T^4)= (4/3) T d(gs T^3)  -> integrate by parts, exact for piecewise-linear interpolation error O(h^2)
def rebuild(i0, i1):
    X = x[i0:i1]
    S = s[i0:i1] * np.exp(3 * X)
    I = cumulative_trapezoid(S * np.exp(X), X, initial=0)
    rho = (
        g[i0] * np.exp(4 * X[0])
        + (4 / 3) * (S * np.exp(X) - S[0] * np.exp(X[0]))
        - (4 / 3) * I
    )
    return rho / np.exp(4 * X) / g[i0:i1] - 1


print(
    "\nrho rebuilt from the table's g_s with d rho = T ds, against the table's g_rho; and the table's quoted error"
)
for a, b in ((5e-3, 1e17), (5e-3, 0.12), (0.2, 1e17), (1.0, 1e17), (200.0, 1e17)):
    i0, i1 = np.searchsorted(T, [a, b])
    r = rebuild(i0, i1)
    TT = T[i0:i1]
    j = np.argmax(abs(r))
    print("from %.3g GeV: max %+.2e at %.4g GeV" % (a, r[j], TT[j]))
i0 = np.searchsorted(T, 5e-3)
r = rebuild(i0, len(T))
print("  T      rebuilt-1   err(g_rho)/g  table/fit-1 g_rho  g_s     w_table  w_fit")
for t in (
    0.01,
    0.05,
    0.1,
    0.12,
    0.144,
    0.165,
    0.18,
    0.2,
    0.3,
    0.5,
    1,
    3,
    10,
    30,
    54,
    100,
    130,
    150,
    160,
    170,
    200,
    300,
    1000,
    1e5,
    1e10,
    1e16,
):
    i = int(np.argmin(abs(T - t)))
    G = E.G(T[i] * U.GeV)
    S = E.Gs(T[i] * U.GeV)
    print(
        "%8.3g %+.2e %.1e  %+.4f %+.4f  %.4f %.4f"
        % (
            T[i],
            r[i - i0],
            eg[i] / g[i],
            g[i] / G - 1,
            s[i] / S - 1,
            w[i],
            E.w(T[i] * U.GeV),
        )
    )
m = (T > 5e-3) & (T < 1e4)
fg = np.array([E.G(t * U.GeV) for t in T])
fs = np.array([E.Gs(t * U.GeV) for t in T])
for n, a, b in (
    ("g_rho", g, fg),
    ("g_s", s, fs),
    ("w", w + 1, np.array([E.w(t * U.GeV) for t in T]) + 1),
):
    for lab, mm in (
        ("<120 MeV", (T < 0.12) & (T > 1.05e-5)),
        ("0.12-1", (T > 0.12) & (T < 1)),
        ("1-1e4", (T > 1) & (T < 1e4)),
    ):
        q = np.where(mm, abs(a / b - 1), 0)
        j = np.argmax(q)
        print("table vs fit", n, lab, "max %.2e at %.4g" % (q[j], T[j]))
print(
    "table: min w %.4f at %.4g; max quoted rel err g_rho %.3f at %.3g, g_s %.3f at %.3g"
    % (
        (np.where((T > 0.05) & (T < 1), w, 1)).min(),
        T[np.argmin(np.where((T > 0.05) & (T < 1), w, 1))],
        (eg / g).max(),
        T[np.argmax(eg / g)],
        (es / s).max(),
        T[np.argmax(es / s)],
    )
)
# --- below decoupling: energy conservation with entropy conserved, w_H=(4+dg)/(3+dgs)-1 vs what?
q = (T > 1e-5) & (T < 5e-3)
dg = np.gradient(np.log(g), x)
ds = np.gradient(np.log(s), x)
wH = (4 + dg) / (3 + ds) - 1
print("low T w_H min %.5f at %.4g" % (wH[q].min(), T[q][np.argmin(wH[q])]))
for t in (3e-5, 1.6e-4, 1e-3, 2e-3, 5e-3):
    i = int(np.argmin(abs(T - t)))
    print("  %.3g wH %.5f naive %.5f" % (t, wH[i], w[i]))
