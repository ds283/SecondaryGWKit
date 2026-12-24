"""handover prompt 29: which of Part B's core rows lie below QCD's step of H at z = 4.253e7, per k, and how many phase
midpoints inside the horizon the "away" reading of g29_tables.py keeps, per (k, joined(N)). Geometry only; G is not solved.
    python -B g29_below_step.py MODEL OUT.json I OF"""

import json
import sys
from math import log1p

import numpy as np

import g29_common as G
import g29_prod as B
import g29_tables as T

out = {}
for model in (sys.argv[1],):
    for k in G.KS[int(sys.argv[3]) :: int(sys.argv[4])]:
        c = B.Cell(model, k)
        c.choose()
        jumps = [list(j) for j in c.jumps]
        d = dict(
            src=c.src, mid=dict(z=c.mid, i=c.mi, N=[float(c.N(z)) for z in c.mid]), head=dict(u_points=c.u_points, jumps=jumps)
        )
        z, N = np.array(c.mid), np.array(d["mid"]["N"])
        core = [(r, n, kd) for r, n, kd in zip(c.rows, c.row_N, c.row_kind) if r != c.rows[-1]]
        rec = dict(N_step=[float(c.N(np.expm1(u))) for u, _ in jumps], below=[], kept={}, near={})
        for r, n, kd in core:
            if jumps and log1p(r) < min(u for u, _ in jumps):
                rec["below"].append([r, float(n), kd])
        far = {r: T.away_mask(d, r, True) for r, _, _ in core}
        for x in T.JOINED:
            rows = [r for r, _, _ in core if r < c.zN[x]]
            u = np.any([far[r] & (z > r) & (N >= 0) for r in rows], axis=0)
            rec["kept"][str(x)] = [int(u.sum()), int(((z > min(rows)) & (N >= 0)).sum())]
            rec["near"][str(x)] = max(T.near_place(d, r, x, far[r]) for r in rows)
        out[f"{model}|{k!r}"] = rec
        print(
            model,
            f"{k:.4e}",
            "N at steps",
            np.round(rec["N_step"], 2),
            "below",
            [(f"{a:.3g}", round(b, 2), q) for a, b, q in rec["below"]],
            "kept inside the horizon",
            rec["kept"]["0"],
            "near place",
            list(rec["near"].values()),
            flush=True,
        )
json.dump(out, open(sys.argv[2], "w"))
