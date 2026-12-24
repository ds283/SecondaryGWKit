"""
handover prompt 29: the three readings of Part B that g29_tables.py and g29_partb_more.py do not make, from the same saved cells.
    python -B g29_partb_three.py CELLS_DIR      -> out/partB_three.txt, .json
1. Q5, near the diagonal: the represented side's worst error over midpoints within one e-fold of z_r in log(1+z), beside the rest of the row (core rows; the lowest row left out).
2. Q5, beside QCD's declared points (terms.md B.3: within one interval), in z_s and in z_r apart. In z_s: midpoints at most one source interval from the point's own interval. In z_r: the rows whose z_r is
   within one source interval of the point, read "away" in z_s, so that the two are not mixed; the other core rows of the same k are read the same way beside them.
3. Q6: G's phase at the stop. Each seeded source node's cell holds delta0, the phase (mod 2 pi) the match at its stop gives, and the stop itself. `today` and `shifted` stop at G's first maximum, `joined` at z_eN.
All errors over the envelope A. Median / largest are over k.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g29_read as R
import g29_tables as T

OUT = Path(__file__).resolve().parent.parent / "out"
SHOW = [
    "today/6",
    "joined(-1)/N",
    "joined(0)/N",
    "joined(1)/N",
    "joined(1.5)/N",
    "joined(2)/N",
    "joined(3)/N",
    "shifted(1.5)/N+3",
]


def worst(v, m):
    v = np.where(m, v, np.nan)
    return float(np.nanmax(v)) if np.isfinite(v).any() else None


top = lambda *v: max((x for x in v if x is not None), default=None)


def cell(path):
    d = R.load(path)
    z, idx, src = np.array(d["mid"]["z"]), np.array(d["mid"]["i"]), np.array(d["src"])
    u, us = np.log1p(z), np.log1p(src)
    step = float(np.median(us[:-1] - us[1:]))
    low = len(d["rows"]) - 1
    o = dict(k=d["k_inv"], step=step, diag={}, zs={}, zr={}, stop={})
    for e in R.errors(d):
        r = e["row"]
        zr = d["rows"][r]["z"]
        on = z > zr
        names = [a for a in e["arrangements"] if a in SHOW]
        if not names:
            continue
        phase = (
            on & (e["type"] == "WKB" or (e["type"] == "mixed" and z < e["cross"]))
            if e["type"] != "numeric"
            else on & False
        )
        num = on & ~phase
        for a in names:
            if r != low and e.get("rep") is not None and np.any(phase):
                near = u <= np.log1p(zr) + 1.0
                for lab, m in (
                    ("away", phase & T.away_mask(d, zr, True)),
                    ("plain", phase),
                ):
                    q = o["diag"].setdefault(a, {}).setdefault(lab, [None] * 4)
                    first = u <= u[phase].min() + 1e-12
                    for i, w in enumerate(
                        (
                            worst(e["rep"], m & near),
                            worst(e["rep"], m & ~near),
                            worst(e["split_lnA"], m & near),
                            worst(e["rep"], m & first),
                        )
                    ):
                        q[i] = top(q[i], w)
            for p, up in enumerate(d["head"]["u_points"]):
                at = int(np.searchsorted(-us, -up) - 1)
                beside = np.abs(idx - at) <= 1
                if r != low:
                    q = o["zs"].setdefault(a, {}).setdefault(str(p), [None] * 5)
                    vals = [
                        worst(e["num"], num & beside) if e["num"] is not None else None
                    ]
                    vals += [
                        (
                            worst(e[n], phase & beside)
                            if e.get("rep") is not None
                            else None
                        )
                        for n in ("rep", "stored", "split_lnA", "split_phi")
                    ]
                    o["zs"][a][str(p)] = [top(x, y) for x, y in zip(q, vals)]
                    m = on & T.away_mask(d, zr, True) & T.away_mask(d, zr, False)
                    c = worst(R.consumed(e), m)
                    side = "at" if abs(np.log1p(zr) - up) <= step else "other"
                    q = o["zr"].setdefault(a, {}).setdefault(str(p), {})
                    if c is not None:
                        q.setdefault(side, []).append((c, d["rows"][r]["N"], e["type"]))
    N = np.array(d["src_N"])
    for a, s in d["stops"].items():
        i = np.array(sorted(map(int, s)))
        ph = np.array([s[str(j)][1] for j in i], float)
        zst = np.array([s[str(j)][0] for j in i], float)
        Nst = np.interp(-np.log1p(zst), -us, N)
        un, Ns = np.unwrap(ph), N[i]
        rng = lambda v, m: float(v[m].max() - v[m].min()) if m.any() else None
        out = Ns < 0
        o["stop"][a] = dict(
            n=len(i),
            all=rng(un, Ns > -99),
            outside=rng(un, out),
            inside=rng(un, ~out),
            beyond2=rng(un, Ns < -2),
            Nstop=(float(Nst.min()), float(Nst.max())),
            dev=float(np.max(np.abs(R.wrap(ph - np.pi / 2)))),
        )
    return d["model"], o


def main():
    cells = {}
    with ProcessPoolExecutor(5) as ex:
        for m, o in ex.map(cell, sorted(Path(sys.argv[1]).glob("*__*[0-9].json"))):
            cells.setdefault(m, []).append(o)
    L = []
    say = L.append
    f = lambda v: (
        "-"
        if not [x for x in v if x is not None]
        else (lambda w: f"{np.median(w):.1e} / {np.max(w):.1e}")(
            [x for x in v if x is not None]
        )
    )
    for m, cs in cells.items():
        cs.sort(key=lambda c: c["k"])
        say(
            f"\n# {m}, {len(cs)} k; the source interval is {np.median([c['step'] for c in cs]):.4f} in log(1+z)\n"
        )
        for lab in ("away", "plain") if m == "QCD" else ("plain",):
            use = [c for c in cs if m != "QCD" or lab == "plain" or c["k"] <= 5.9e7]
            say(
                f"\n## 1. Near the diagonal, {lab}, {len(use)} k: the represented side, median / largest over k\n\n| arrangement | within one e-fold of z_r | the rest of the row | splines, ln A, within one e-fold | the interval next to z_r | k where the near part is the larger |\n|---|---|---|---|---|---|"
            )
            for a in SHOW:
                v = [c["diag"].get(a, {}).get(lab, [None] * 4) for c in use]
                say(
                    f"| `{a}` | "
                    + " | ".join(f([x[i] for x in v]) for i in range(4))
                    + f" | {sum(x[0] is not None and x[1] is not None and x[0] > x[1] for x in v)} of {len(v)} |"
                )
        if m == "QCD":
            pts = [
                "4.253e7 (step of H, 1.97e-3)",
                "1.186e10 (no step of H)",
                "8.645e11 (step of H, 1.38e-4)",
            ]
            say(
                "\n## 2a. Beside a declared point in z_s (within one interval): median / largest over the k that read it\n\n| point | arrangement | numerical side | represented side | stored rows alone | splines, ln A | splines, phase | k (num, rep) |\n|---|---|---|---|---|---|---|---|"
            )
            for p in "012":
                for a in SHOW:
                    v = [c["zs"].get(a, {}).get(p, [None] * 5) for c in cs]
                    say(
                        f"| {pts[int(p)]} | `{a}` | "
                        + " | ".join(f([x[i] for x in v]) for i in range(5))
                        + f" | {sum(x[0] is not None for x in v)}, {sum(x[1] is not None for x in v)} |"
                    )
            say(
                "\n## 2b. Rows whose z_r is within one source interval of a declared point, away from the points in z_s: worst consumed error in the row\n\n| point | arrangement | rows at the point: number (numerical, phase, mixed), depth | error, median / largest over rows | the nearest other rows in depth (within 0.5) of the same k | at / other, median over rows |\n|---|---|---|---|---|---|"
            )
            for p in "012":
                for a in SHOW:
                    at, near, ratio = [], [], []
                    for c in cs:
                        q = c["zr"].get(a, {}).get(p, {})
                        for e, n, t in q.get("at", []):
                            at.append((e, n, t))
                            g = [
                                x
                                for x, nn, tt in q.get("other", [])
                                if tt == t and abs(nn - n) <= 0.5
                            ]
                            if g:
                                near.append(float(np.median(g)))
                                ratio.append(e / near[-1])
                    ty = [t for *_, t in at]
                    say(
                        f"| {pts[int(p)]} | `{a}` | {len(at)} ({ty.count('numeric')}, {ty.count('WKB')}, {ty.count('mixed')})"
                        + (
                            f", N = {min(n for _, n, _ in at):.2f} to {max(n for _, n, _ in at):.2f}"
                            if at
                            else ""
                        )
                        + f" | {f([e for e, *_ in at])} | {f(near)} | {f'{np.median(ratio):.2f}' if ratio else '-'} |"
                    )
        say(
            "\n## 3. G's phase at the stop, over the seeded sources of a k: its range in radians (unwrapped), median / largest over k\n\n| arrangement | seeded sources | all | sources outside the horizon | sources more than 2 e-folds outside | sources inside | the stop's depth N, least to most | furthest from pi/2 |\n|---|---|---|---|---|---|---|---|"
        )
        for a in cs[0]["stop"]:
            s = [c["stop"][a] for c in cs]
            say(
                f"| `{a}` | {min(x['n'] for x in s)} to {max(x['n'] for x in s)} | "
                + " | ".join(
                    f([x[k] for x in s])
                    for k in ("all", "outside", "beyond2", "inside")
                )
                + f" | {min(x['Nstop'][0] for x in s):.3f} to {max(x['Nstop'][1] for x in s):.3f} | {max(x['dev'] for x in s):.1e} |"
            )
    (OUT / "partB_three.txt").write_text("\n".join(L) + "\n")
    (OUT / "partB_three.json").write_text(json.dumps(cells))
    print("\n".join(L))


if __name__ == "__main__":
    main()
