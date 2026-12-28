"""How far the fit depends on its knots, degree and weight, away from the table's three steps."""

from prototype_eos import *
from prototype_eos import wH, cH

print("constant below TC = %.4g GeV; G0 %.7f S0 %.7f" % (TC, G0, S0))
x = np.linspace(log(TC), log(1e8), 60001)
t = np.exp(x)
steps = (0.1198, 134.8, 145.0)
away = np.all([abs(x - log(v)) > 0.15 for v in steps], axis=0)
Xa = np.all([abs(X - log(v)) > 0.15 for v in steps], axis=0) & (X > log(TC))
wT = 4 * s / 3 / g - 1
base = dict(hl=0.25, hq=0.1, he=0.2)
R = {}


def go(lab, **kw):
    P, H, n = fit(**{**base, **kw})
    r = ev(P, H, x)
    R[lab] = r
    Y = ev(P, H, X[X >= log(TC)])
    m = X >= log(TC)
    lo = (X < log(TJ)) & m
    hi = (X > log(1.02e-2)) & Xa
    G = np.zeros_like(g)
    W = G.copy()
    SS = G.copy()
    G[m], SS[m], W[m] = Y[0], Y[1], Y[2]
    Y2 = np.full_like(X, np.nan)
    Y2[m] = Y[3]
    j = (t > 0.05) & (t < 1e4)
    d = [np.where(away, abs(r[i] - R["base"][i]), 0) for i in (2, 3)]
    print(
        "%-22s n %3d | T<10MeV g %.1e gs %.1e | away from steps: %.2f quoted err @%.3g, w-w_tab %.4f @%.3g | vs base dw %.1e @%.3g dcs2 %.1e @%.3g | cs2 turning %d; |w-1/3|,|c2-1/3| at TC %.0e %.0e | max c2 %.5f; |w-w_H| <9.9 MeV %.1e, |c2-c_H| <9 MeV %.1e"
        % (
            lab,
            n,
            abs(G / g - 1)[lo].max(),
            abs(SS / s - 1)[lo].max(),
            (abs(G - g) / eg)[hi].max(),
            T[hi][(abs(G - g) / eg)[hi].argmax()],
            abs(W - wT)[hi].max(),
            T[hi][abs(W - wT)[hi].argmax()],
            d[0].max(),
            t[d[0].argmax()],
            d[1].max(),
            t[d[1].argmax()],
            (np.diff(np.sign(np.diff(r[3][j]))) != 0).sum(),
            abs(r[2][0] - 1 / 3),
            abs(r[3][0] - 1 / 3),
            r[3].max(),
            np.nanmax(abs(W - wH)[(T > 2.2e-5) & (T < 9.9e-3)]),
            np.nanmax(abs(Y2 - cH)[(T > 2.5e-5) & (T < 9e-3)]),
        )
    )


go("base")
for k_ in (5, 7):
    go("degree %d" % k_, k=k_)
go("knots shifted half", off=0.5)
for a, b in (
    (0.05, 0.1),
    (0.07, 0.14),
    (0.14, 0.28),
    (0.2, 0.3),
    (0.2, 0.4),
    (0.28, 0.4),
):
    go("hq %.2f he %.2f" % (a, b), hq=a, he=b)
go("hq .1 he .1", he=0.1)
go("hq .05 he .2", hq=0.05)
go("hr .2", hr=0.2)
go("hl .15", hl=0.15)
go("hl .35", hl=0.35)
go("mu .02", mu=0.02)
go("mu .05", mu=0.05)

go("nu 0 (g only below 10 MeV)", nu=0)
for v in (1e-3, 3e-4, 3e-5, 1e-5):
    go("nu %.0e" % v, nu=v)
go("1-20 MeV spacing .5", h1=0.5, h2=0.5)
go("1-20 MeV spacing .25", h1=0.25, h2=0.25)
print(
    "the ladder: QCD spacing h, electroweak 2h; largest |w_h - w_(h/2)| and |cs2_h - cs2_(h/2)| above 10 MeV, away from the steps"
)
for h in (0.05, 0.1, 0.2, 0.4):
    r = ev(*fit(hq=h, he=2 * h)[:2], x)
    q = ev(*fit(hq=h / 2, he=h)[:2], x)
    m = away & (x > log(TJ))
    print(
        "  h %.2f: w %.1e  cs2 %.1e"
        % (h, abs(r[2] - q[2])[m].max(), abs(r[3] - q[3])[m].max())
    )
r = R["base"]
i = r[3].argmax()
print(
    "largest cs2 %.5f at %.3g GeV; largest w %.5f at %.3g GeV"
    % (r[3][i], t[i], r[2].max(), t[r[2].argmax()])
)
