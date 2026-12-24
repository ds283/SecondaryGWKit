"""
handover prompt 29: where QCD's plain represented error is worst at the highest k, from the saved Part B cells; no solve.
    python -B g29_upper_ripple.py CELLS_DIR      -> out/upper_ripple.txt
E_rep as terms.md B.3 (plain; core rows, the lowest left out). Per k and arrangement: the worst, its z_s, its distance above the step of H at z = 8.645e11 in log(1+z_s) and in source intervals, the stored rows' own error
and the splines' at that point, and the worst over midpoints within 5 intervals of a declared point ("beside"). "estimate" is terms.md's size of a cubic spline's error on the ripple, step x (2 r)^4 / 384 (r the radians per interval).
"""

import sys
from pathlib import Path

import numpy as np

import g29_read as R

OUT = Path(__file__).resolve().parent.parent / "out"
SHOW = ["today/6", "joined(-1)/N", "joined(1.5)/N", "joined(3)/N"]
L = [
    "| k | arrangement | worst E_rep | z_s | above the step, log(1+z_s) | intervals | N_s | N_r | stored rows there | splines, ln A | splines, phase | radians per interval | estimate | worst beside a declared point |",
    "|" + "---|" * 14,
]
for p in sorted(
    Path(sys.argv[1]).glob("QCD__*[0-9].json"),
    key=lambda q: float(q.stem.split("__")[1]),
):
    if float(p.stem.split("__")[1]) < 5e7:
        continue
    d = R.load(p)
    z, i, N, us = (
        np.array(d["mid"]["z"]),
        np.array(d["mid"]["i"]),
        np.array(d["mid"]["N"]),
        np.log1p(np.array(d["src"])),
    )
    up, ratio = d["head"]["jumps"][-1]
    at = [int(np.searchsorted(-us, -u) - 1) for u in d["head"]["u_points"]]
    beside = np.min([np.abs(i - a) for a in at], axis=0) <= 5
    for a in SHOW:
        best, near = (-1.0,), 0.0
        for e in R.errors(d):
            r = e["row"]
            if (
                a not in e["arrangements"]
                or r == len(d["rows"]) - 1
                or e.get("rep") is None
                or e["type"] == "numeric"
            ):
                continue
            m = z > d["rows"][r]["z"]
            if e["type"] == "mixed":
                m &= z < e["cross"]
            v = np.where(m & np.isfinite(e["rep"]), e["rep"], -1.0)
            j = int(np.argmax(v))
            near = max(near, float(np.where(beside, v, -1.0).max()))
            if v[j] > best[0]:
                rad = np.exp(N[j]) * (us[i[j]] - us[i[j] + 1])
                best = (
                    v[j],
                    z[j],
                    np.log1p(z[j]) - up,
                    at[-1] - i[j],
                    N[j],
                    d["rows"][r]["N"],
                    e["stored"][j],
                    e["split_lnA"][j],
                    e["split_phi"][j],
                    rad,
                    abs(ratio - 1) * (2 * rad) ** 4 / 384,
                )
        b = best
        L.append(
            f"| {d['k_inv']:.4g} | `{a}` | {b[0]:.3e} | {b[1]:.4e} | {b[2]:+.3f} | {b[3]:+d} | {b[4]:.2f} | {b[5]:.2f} | {b[6]:.1e} | {b[7]:.1e} | {b[8]:.1e} | {b[9]:.2f} | {b[10]:.1e} | {near:.1e} |"
        )
(OUT / "upper_ripple.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))

# D7's bullet: the rows that storing to 6 changes, joined(1.5); where the plain worst consumed error of each lies
T = [
    "\nRows that storing to 6 changes at joined(1.5), plain: per stored depth, rows by where their worst consumed error lies, with the largest there",
    "",
]
where = {}
for p in sorted(Path(sys.argv[1]).glob("QCD__*[0-9].json")):
    d = R.load(p)
    z, i, us = (
        np.array(d["mid"]["z"]),
        np.array(d["mid"]["i"]),
        np.log1p(np.array(d["src"])),
    )
    at = [int(np.searchsorted(-us, -u) - 1) for u in d["head"]["u_points"]]
    by = {(e["row"], a): e for e in R.errors(d) for a in e["arrangements"]}
    for r in range(len(d["rows"]) - 1):
        e, f = by.get((r, "joined(1.5)/N")), by.get((r, "joined(1.5)/6"))
        if e is None or f is None or e is f:
            continue
        for lab, g in (("N", e), ("6", f)):
            v = np.where(
                (z > d["rows"][r]["z"]) & np.isfinite(R.consumed(g)),
                R.consumed(g),
                -1.0,
            )
            j = int(np.argmax(v))
            s = min((abs(i[j] - a), n) for n, a in enumerate(at))
            up = d["head"]["jumps"][-1][0]
            w = (
                f"within 5 intervals of {('4.253e7', '1.186e10', '8.645e11')[s[1]]}"
                if s[0] <= 5
                else (
                    "above 8.645e11, inside the horizon"
                    if us[i[j]] > up and d["mid"]["N"][j] > 0
                    else "elsewhere"
                )
            )
            n, m = where.get((lab, w), (0, 0.0))
            where[lab, w] = (n + 1, max(m, float(v[j])))
T += [
    f"  stored to {a}: {b}: {n} rows, largest {m:.1e}"
    for (a, b), (n, m) in sorted(where.items())
]
with open(OUT / "upper_ripple.txt", "a") as fh:
    fh.write("\n".join(T) + "\n")
print("\n".join(T))
