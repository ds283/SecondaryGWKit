"""handover prompt 29: where the solve of g29_diag_1922.py stops, and how the doubled tolerances compare with the original at
sources where both succeed.   python -B g29_diag_1922b.py"""

import numpy as np

import g29_diag_1922 as D
import g29_prod as B

c = B.Cell("QCD", D.K)
c.choose()
i = min(c.mi, key=lambda j: abs(c.mids[j] - 151176487.16088128))
seen = []
orig = B.NP.solve_ivp


def spy(fun, **kw):
    seen.clear()

    def f(t, y, *a):
        d = fun(t, y, *a)
        seen.append((t, *y, *d))
        return d

    return orig(f, **kw)


B.NP.solve_ivp = spy
print("fails:", D.attempt(c, c.mids[i], D.LV["carry G2"]))
B.NP.solve_ivp = orig
s = np.array(seen)
print("evaluations in the segment", len(s), "z from", repr(s[0, 0]), "to", repr(s[:, 0].min()))
last = s[-1]
print("last evaluation z, G, G', dG/dz, dG'/dz:", [repr(float(v)) for v in last])
om = c.k / c.f.Hubble(last[0])
A = np.hypot(last[1], last[2] / om)
print("|G|/A", abs(last[1]) / A, "|G'|/(omega A)", abs(last[2] / om) / A, "spacing of z", np.spacing(last[0]),
      "last distinct |dz|", np.unique(np.abs(np.diff(s[-60:, 0])))[:6])
scale = np.array([1e-15 + 1e-13 * abs(last[1]), 1e-15 + 1e-13 * abs(last[2])])
print("tolerance scale (G, G')", scale, "one ulp (G, G')", np.spacing(abs(last[1])), np.spacing(abs(last[2])),
      "ratio", scale / np.array([np.spacing(abs(last[1])), np.spacing(abs(last[2]))]))
n = [j for j in c.mi if c.z8 < c.mids[j] <= c.z6 and abs(j - i) <= 6 and j != i]
lv = D.LV
print("source | carry G - G2 | (2e-15, 2e-13) - G2 | over the amplitude")
w = c.phases[2].read(c.z8)
val = lambda z, l: c.num.plain(z, [c.z8], l)[c.z8]
amp = lambda y: np.hypot(y[0], (y[1] - w.dlnM_dz * y[0]) / w.omega)
for j in n:
    a, b, d = val(c.mids[j], lv["carry G"]), val(c.mids[j], lv["carry G2"]), val(c.mids[j], (2e-15, 2e-13))
    print(j, f"{(a[0] - b[0]) / amp(a):+.2e} {(d[0] - b[0]) / amp(a):+.2e}", flush=True)
a, d = val(c.mids[i], lv["carry G"]), val(c.mids[i], (2e-15, 2e-13))
print("the failing source, carry G - (2e-15, 2e-13):", f"{(a[0] - d[0]) / amp(a):+.2e}")
