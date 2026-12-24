"""handover prompt 29: the one Part B solve that raised (QCD, k = 1.922413e5/Mpc), repeated beside its neighbours in source,
in tolerance and in k. Solves only; no error of a cell is read.   python -B g29_diag_1922.py"""

import time

import g29_common as G
import g29_prod as B

K = next(k for k in G.KS if abs(k - 192241.27) < 1)
LV = {"prod": (1e-10, 1e-8), "tight": (1e-12, 1e-10), "tightest": (1e-13, 1e-11), "carry G": B.CARRY[0][1:], "carry G2": B.CARRY[1][1:]}


def attempt(c, z, level):
    t = time.perf_counter()
    try:
        g = c.num.plain(z, [c.z8], level)[c.z8]
        return f"ok {g[0]!r} {time.perf_counter() - t:.2f} s"
    except RuntimeError as e:
        return "RAISED " + str(e).split("error at ")[-1][:110]


def main():
    c = B.Cell("QCD", K)
    c.choose()
    i = min(c.mi, key=lambda j: abs(c.mids[j] - 151176487.16088128))
    z = c.mids[i]
    print("source", repr(z), "interval", i, "below row nearest 6:", z <= c.z6, repr(c.z6), "row nearest 8:", repr(c.z8), "N_s", c.N(z))
    for n, lv in LV.items():
        print(f"{n:9s} {lv}", attempt(c, z, lv), flush=True)
    print("again    ", attempt(c, z, LV["carry G2"]), flush=True)
    a, r = LV["carry G2"]
    for fa, fr in ((1.1, 1.1), (0.9, 0.9), (1.01, 1.01), (0.99, 0.99), (1.1, 1), (1, 1.1), (0.9, 1), (1, 0.9), (2, 2), (3, 3)):
        print(f"atol x {fa} rtol x {fr}", attempt(c, z, (a * fa, r * fr)), flush=True)
    for d in (-1e-12, 1e-12, -1e-9, 1e-9, -1e-6, 1e-6):
        print(f"source x (1 + {d})", attempt(c, z * (1 + d), LV["carry G2"]), flush=True)
    for j in [j for j in c.mi if c.z8 < c.mids[j] <= c.z6]:
        if abs(j - i) <= 6:
            print("midpoint", j, repr(c.mids[j]), attempt(c, c.mids[j], LV["carry G2"]), flush=True)


if __name__ == "__main__":
    main()
