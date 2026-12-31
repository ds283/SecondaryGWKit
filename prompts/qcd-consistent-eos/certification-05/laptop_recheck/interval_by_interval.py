"""qcd-consistent-eos prompt 05: each Levin interval that a stored row records, against the same interval of the direct solution,
with the source switched off outside it.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/certification-05/laptop_recheck/interval_by_interval.py FOLDER READING NAME
FOLDER is measure_low_k.py's, with its `modes` done.
"""

import sys, pickle, ctypes, gzip, json, re
from pathlib import Path

W, READING, NAME = sys.argv[1] + "/", *sys.argv[2:4]
sys.argv = ["x", "modes"]  # low_k.py reads it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, measure_low_k as M
from math import *

made, R = pickle.load(open(W + "modes.pkl", "rb"))
f = lambda x: float.fromhex(x) if isinstance(x, str) else x
near = [4.2286e7, 3.8829e7, 1.9152e7, 2.4914e6]
want = {
    (4, 0, 4): near,
    (4, 1, 4): [4.2286e7, 2.4914e6],
    (4, 2, 4): [4.2286e7],
    (3, 0, 3): [4.2286e7],
    (1, 0, 1): [4.2286e7],
}


def rows(name, path):
    for l in gzip.open(path, "rt"):
        if not l.startswith('{"c":"QuadSourceIntegral"') or '"t":"row"' not in l[:160]:
            continue
        m = re.search(
            r"-k([\d.e+-]+)-q([\d.e+-]+)-r([\d.e+-]+)-zresponse([\d.e+-]+?)-20", l
        )
        k, q, r, z = map(float, m.groups())
        t = tuple(int(np.argmin(abs(np.log(M.KS / x)))) for x in (k, q, r))
        tol = 2e-4 if name == M.Q else 6e-2
        if t in want and min(abs(z / w - 1) for w in want[t]) < tol:
            yield t, z, json.loads(l)["v"]


D_, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
lib = ctypes.CDLL(W + "direct.so")
lib.run.argtypes = [P, P, P, D_, D_, ctypes.c_long, *[D_] * 8, P, D_]
lib.run.restype = None
p = lambda a: a.ctypes.data_as(P)


def interval(name, mode, hi, lo, z):
    segs, starts, facts = made[name]
    Mpc = facts["units"]
    lk, lq, lr = (log(M.KS[a] / Mpc) for a in mode)
    y = np.array([1.0, 0, 1, 0, 0, 0, 0])
    u = segs[0][0][-1]
    hi, lo, end = log1p(hi), log1p(lo), log1p(z)
    for g, h, e, c in segs:
        for v in sorted(
            {t for t in (g[0], lo, end) if max(g[0], end) <= t < u}, reverse=True
        ):
            us = hi if u > lo else -1.0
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
                starts[mode[1]],
                starts[mode[2]],
                us,
                u,
                v,
                p(y),
                120,
            )
            u = v
        if u <= end:
            break
    return y[4] * (1 + z) / Mpc**2


name = NAME
for t, z, v in sorted(rows(name, READING)):
    md = json.loads(v[31][1])["WKB_Levin"]["subintervals"]
    zr = json.loads(v[31][1])["partition"]["z_response"]
    print(f"\n{name} {M.name_of(t)} z={zr:.6e} total {f(v[3]):+.5e}")
    a = 0
    for s in md:
        d = interval(name, t, s["z_max"], s["z_min"], zr)
        a += d
        print(
            f"   {s['z_max']:.4e} to {s['z_min']:.4e} regime {''.join('W' if q else 'n' for q in s['regime'])} store {s['value']:+.5e} direct {d:+.5e} diff/total {(s['value']-d)/f(v[3]):+.1e} conv {s['converged']}"
        )
    print(f"   direct, sum of Levin intervals {a:+.5e}")
