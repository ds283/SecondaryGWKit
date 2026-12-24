"""
handover prompt 29, terms.md C.2: the ripple below QCD's step of H at z = 4.253e7, from Part B's saved points.
Origin: ln A at the row nearest 8, formed from the numerical (G, G') in the exact phase's frame and in the frame omega = k/H,
dlnM/dz = 0, less ln A at the deepest row above the step (same frame, theta too), fitted by a + b cos 2 theta + c sin 2 theta over the
sources above the row above; and, for sources between the step and the row below, the scatter of ln(A^2 rate_s), which is constant
if nothing ripples. Size: the consumer's worst error at rows below the step.
    python -B g29_ripple_all.py CELL.json...
"""

import json
import sys
from pathlib import Path

import numpy as np

import g29_read as R


def lnA(d, r, frame):
    q, ref = d["rows"][r], d["ref"][str(r)]
    om, dl = (q["omega"], q["dlnM"]) if frame == "exact" else (np.exp(q["N"]) / (1 + q["z"]), 0.0)
    return 0.5 * np.log(ref["G"] ** 2 + ((ref["Gp"] - dl * ref["G"]) / om) ** 2)


res = []
for p in sys.argv[1:]:
    d = R.load(p)
    if d["model"] != "QCD":
        continue
    z, src = np.array(d["mid"]["z"]), np.array(d["src"])
    N, i = np.array(d["mid"]["N"]), np.array(d["mid"]["i"])
    u, ratio = min(d["head"]["jumps"])
    zu = np.expm1(u)
    rows = d["rows"]
    lo = len(rows) - 1
    below = [r for r in range(lo) if rows[r]["z"] < zu]
    a = max(r for r in range(lo) if rows[r]["z"] > zu)
    rec = dict(k=d["k_inv"])
    if below:
        b = below[0]
        m = (z > rows[a]["z"]) & np.isfinite(d["ref"][str(b)]["G"])
        for f in ("exact", "k/H"):
            q, g = rows[a], d["ref"][str(a)]
            t = R.theta_ref(d, a)[m] if f == "exact" else np.arctan2(g["G"], g["Gp"] * (1 + q["z"]) / np.exp(q["N"]))[m]
            X = np.column_stack([np.ones(m.sum()), np.cos(2 * t), np.sin(2 * t)])
            y = lnA(d, b, f)[m] - lnA(d, a, f)[m]
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            w = (z < zu) & (z > rows[b]["z"])
            # below the step the amplitude of a source is (omega_s omega_r)^-1/2 times H's ratio: divide its trend out
            v = 2 * lnA(d, b, f)[w] + np.log(np.exp(N[w])) - 2 * np.log(1 + 0 * z[w])
            trend = np.polyval(np.polyfit(np.log1p(z[w]), v, 3), np.log1p(z[w])) if w.sum() > 8 else v
            rec[f] = dict(ripple=float(np.hypot(*c[1:])), left=float(np.abs(y - X @ c).max()), sources=int(m.sum()),
                          below=float(np.abs(v - trend).max() / 2) if w.any() else None, sources_below=int(w.sum()))
        rec["row"] = (rows[b]["z"], rows[b]["N"])
    for e in R.errors(d):
        if e["row"] in below + [lo] and e.get("rep") is not None and any(x in e["arrangements"] for x in ("today/6", "joined(1.5)/N")):
            j = int(np.nanargmax(e["rep"]))
            name = "lowest" if e["row"] == lo else "nearest 8"
            q = dict(v=float(e["rep"][j]), z_s=float(z[j]), N_s=float(N[j]), interval=[float(src[i[j]]), float(src[i[j] + 1])],
                     stored=float(np.nanmax(e["stored"])))
            for x in ("today/6", "joined(1.5)/N"):
                if x in e["arrangements"]:
                    rec[f"{name} {x}"] = q
    res.append(rec)
res.sort(key=lambda r: r["k"])
for r in res:
    if "row" in r:
        print(f"{r['k']:.4e} row z={r['row'][0]:.3e} N={r['row'][1]:.2f}", {f: {k: (f'{v:.2e}' if isinstance(v, float) else v) for k, v in r[f].items()} for f in ("exact", "k/H")},
              "consumer", f"{r['nearest 8 joined(1.5)/N']['v']:.2e} today {r['nearest 8 today/6']['v']:.2e} stored {r['nearest 8 joined(1.5)/N']['stored']:.1e}")
for n in ("lowest today/6", "lowest joined(1.5)/N", "nearest 8 today/6", "nearest 8 joined(1.5)/N"):
    v = [(r[n]["v"], r["k"], r[n]) for r in res if n in r]
    print(n, len(v), "k: least %.2e median %.2e largest %.2e" % (min(v)[0], np.median([x[0] for x in v]), max(v)[0]), "at k=%.4e" % max(v)[1], max(v)[2])
Path(__file__).resolve().parent.parent.joinpath("out/ripple.json").write_text(json.dumps(res))
