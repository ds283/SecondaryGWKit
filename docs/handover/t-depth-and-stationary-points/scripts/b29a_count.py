"""
handover prompt 29a, Part B, second stage: the stationary points of every phase group of every Levin sub-interval, from the exact
phases' rates, for every production triangle and every response the source integral consumes. Reads b29a_k.py's 50 tables.

A GROUP'S RATE is s_G alpha_G + s_q alpha_q + s_r alpha_r. alpha is each factor's dtheta/dlog(1+z) > 0. In the integrand G's theta grows
as the source gets later and T's as it gets earlier, or the reverse: PARITY maps the group's label (phase_groups.signs_label) to the signs
of the rates, and Part C tests it on the consumer's own functions. With it `G+q+r` is stationary at alpha_G = alpha_q + alpha_r.

WHICH GROUPS, WHERE. T of a wavenumber is on its phase below its switch node; G's row at a response is numerical, on the phase, or mixed
with a crossover (today: b29a_k's rows; new, G joined at N = 0: on the phase where z_r < z_e0, else numerical, G-HAND-OVER-PLACE.md D7).
The regime at a source, the groups of it (phase_groups.group_signs) and the edges (the switches, the crossover, the top of the range,
the declared points, z_r) are build_partition's.

A POINT is a root of the rate, found as a change of sign between neighbours of a grid 16 times finer than the source grid, or as a minimum
of |rate| on that grid whose interpolant crosses zero (two roots in one interval), polished on a cubic spline of each factor's
ln(alpha). A NEAR-MISS is a minimum of |rate| that does not cross, strictly inside a sub-interval; its Airy parameter is the integrator's,
|rate|^(3/2) / sqrt(|rate''| / 2).

G's rate above its top at N = -1, where it is not solved, is carried up as 1/(1+z)'s law allows: k tau falls no faster. A point found there
would be reported as one on a continued rate (`continued`).

    python -B b29a_count.py --model M --tables DIR --out OUT.json.gz [--place today=today,today --place new=1.5,0] [--stride 1]
"""

import argparse
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import h29a_common as H
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

PREC = 1e-7  # main.py's closes_triangle: DEFAULT_FLOAT_PRECISION, asserted below
GL_X, GL_W = np.polynomial.legendre.leggauss(12)


def load(d, i, model):
    f = np.load(Path(d) / f"{model}__{i:02d}.npz", allow_pickle=False)
    t = {k: f[k] for k in f.files}
    t["meta"] = json.loads(str(t["meta"]))
    return t


class Alpha:
    """ln(alpha) splined on each piece between declared points."""

    def __init__(self, u, a, declared, top):
        self.top = top
        self.cuts = np.array(declared)
        self.sp = []
        edges = [-np.inf, *declared, np.inf]
        ok = np.isfinite(a)
        for p, q in zip(edges, edges[1:]):
            m = ok & (u > p) & (u < q)
            self.sp.append(CubicSpline(u[m], np.log(a[m])) if m.sum() > 3 else None)
        self.top_value = float(np.log(a[ok][-1]))

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        out = np.empty_like(x)
        j = np.searchsorted(self.cuts, x)
        for i in np.unique(j):
            m = j == i
            out[m] = self.sp[i](np.minimum(x[m], self.top)) if self.sp[i] is not None else np.nan
        return np.exp(out - np.maximum(x - self.top, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=H.MODELS, required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--place", action="append", default=[], help="NAME=T_DEPTH,G: e.g. today=today,today new=1.5,0")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th point of the fine grid (the density test)")
    ap.add_argument("--triangles", type=int, default=0, help="a seeded sample of this many triangles")
    a = ap.parse_args()
    from ComputeTargets.phase_groups import group_signs, signs_label
    from config.defaults import DEFAULT_FLOAT_PRECISION

    assert DEFAULT_FLOAT_PRECISION == PREC
    t0 = time.time()
    T = [load(a.tables, i, a.model) for i in range(50)]
    u = T[0]["u"]
    assert all(np.array_equal(t["u"], u) for t in T)
    declared = list(T[0]["declared"])
    K = np.array([t["meta"]["k"] for t in T])
    K_inv = np.array([t["meta"]["k_inv_Mpc"] for t in T])
    aT = [Alpha(u, t["alpha_Tk"], declared, t["meta"]["domains"]["Tk"][1]) for t in T]
    aG = [Alpha(u, t["alpha_Gk"], declared, t["meta"]["domains"]["Gk"][1]) for t in T]
    # the interpolants against the phases at held-out points
    held = {s: max(float(np.max(np.abs(f(t["held_u_" + s]) / t["held_alpha_" + s] - 1))) for f, t in zip(ff, T)) for s, ff in (("Tk", aT), ("Gk", aG))}
    # the fine grid: each piece of it apart, so that no interval straddles a declared point
    grid = u[:: a.stride] if a.stride > 1 else u
    keep = set(u[np.searchsorted(u, np.array([d + s for d in declared for s in (-2e-9, 2e-9)]))]) if declared else set()
    for d in declared:
        keep |= {u[np.searchsorted(u, d) - 1], u[np.searchsorted(u, d)]}
    grid = np.unique(np.concatenate([grid, np.array(sorted(keep))])) if keep else grid
    straddle = np.zeros(len(grid) - 1, bool)
    for d in declared:
        straddle[np.searchsorted(grid, d) - 1] = True
    AT = np.array([f(grid) for f in aT])
    AG = np.array([f(grid) for f in aG])
    topG = np.array([t["meta"]["domains"]["Gk"][1] for t in T])
    u_max = float(np.log1p(T[0]["meta"]["source_max"]))
    resp = np.array([r["z_r"] for r in T[0]["meta"]["rows"]])  # descending
    u_r = np.log1p(resp)
    Nof = [CubicSpline(u, t["N"]) if not declared else (lambda x, t=t: np.interp(x, u, t["N"])) for t in T]

    places = dict(p.split("=") for p in (a.place or ["today=today,today", "new=1.5,0"]))
    row = {}  # place -> (T's switch by k, G's crossover in u by (k, response): inf = on the phase, -inf = numerical)
    for p, v in places.items():
        tT, tG = v.split(",")
        sw = np.log1p(np.array([t["meta"]["stops"][tT][1] for t in T]))
        X = np.empty((50, len(resp)))
        for i, t in enumerate(T):
            if tG == "0":
                X[i] = np.where(resp < float(t["z_e0"]), np.inf, -np.inf)
            else:
                for j, r in enumerate(t["meta"]["rows"]):
                    X[i, j] = {"numeric": -np.inf, "WKB": np.inf}.get(r["type"], None if r["crossover"] is None else np.log1p(r["crossover"]))
        assert np.isfinite(X).sum() == sum(r["type"] == "mixed" for t in T for r in t["meta"]["rows"]) or tG == "0"
        row[p] = (sw, X)

    # production's triangles (main.py: closes_triangle; q <= r by combinations_with_replacement)
    tri = [(i, q, r) for q in range(50) for r in range(q, 50) for i in range(50)
           if abs(K[q] - K[r]) - PREC * max(K[i], K[q], K[r]) <= K[i] <= K[q] + K[r] + PREC * max(K[i], K[q], K[r])]  # fmt: skip
    n_tri = len(tri)
    if a.triangles:
        tri = [tri[j] for j in sorted(np.random.default_rng(29).choice(len(tri), a.triangles, replace=False))]

    regimes = [(g, q, r) for g in (0, 1) for q in (0, 1) for r in (0, 1) if g or q or r]
    groups = {reg: group_signs(reg) for reg in regimes}
    # parity: G's phase and T's run oppositely in the source's redshift, so rate = sG aG - sq aT - sr aT
    shapes = sorted({(s, "GT") for reg in regimes for s in groups[reg]})
    found, outside = [], []

    def roots(rate_on, f, lo, hi):
        """Roots and uncrossed minima of f between lo and hi, from its values on the grid."""
        m = np.nonzero((grid > lo) & (grid < hi))[0]
        xs, ys, bad = grid[m], rate_on[m], straddle[m[:-1]] if len(m) else []
        out_r, out_m = [], []
        # the ends themselves, when the grid does not hold them
        if len(m) < 3:
            return out_r, out_m
        if xs[0] > lo:
            xs, ys, bad = np.r_[lo, xs], np.r_[f(lo), ys], np.r_[False, bad]
        if xs[-1] < hi:
            xs, ys, bad = np.r_[xs, hi], np.r_[ys, f(hi)], np.r_[bad, False]
        s = np.sign(ys)
        for j in np.nonzero((s[:-1] * s[1:] < 0) & ~bad.astype(bool))[0]:
            out_r.append(brentq(f, xs[j], xs[j + 1], xtol=1e-14, rtol=1e-15))
        for j in np.nonzero(s[:-1] * s[1:] < 0)[0]:
            if bad[j]:
                out_r.append(("jump", float(xs[j]), float(xs[j + 1])))
        b = np.abs(ys)
        for j in np.nonzero((b[1:-1] < b[:-2]) & (b[1:-1] <= b[2:]) & (s[:-2] == s[1:-1]) & (s[1:-1] == s[2:]))[0] + 1:
            if bad[j - 1] or bad[j]:
                continue
            r = minimize_scalar(lambda x: s[j] * f(x), bounds=(xs[j - 1], xs[j + 1]), method="bounded", options=dict(xatol=1e-10))
            if r.fun < 0:  # two roots in one interval
                out_r += [brentq(f, xs[j - 1], r.x, xtol=1e-14), brentq(f, r.x, xs[j + 1], xtol=1e-14)]
            else:
                out_m.append(float(r.x))
        return out_r, out_m

    def theta(f, x0, x1):
        """The group's phase between two redshifts with no declared point between: panels of a quarter of a source interval."""
        cuts = [x0, *[d for d in declared if min(x0, x1) < d < max(x0, x1)][:: 1 if x1 > x0 else -1], x1]
        tot = 0.0
        for p, q in zip(cuts, cuts[1:]):
            n = max(1, int(abs(q - p) / 0.01) + 1)
            e = np.linspace(p, q, n + 1)
            h = 0.5 * np.diff(e)
            x = (0.5 * (e[1:] + e[:-1]))[:, None] + h[:, None] * GL_X
            tot += float(np.sum(h[:, None] * GL_W * f(x.ravel()).reshape(x.shape)))
        return tot

    least = {}  # per group label: the smallest |rate| anywhere a group lives, whatever its class
    sweep = sorted({(float(np.min(row[p][0][[q, r]])), float(np.max(row[p][0][[q, r]])), q, r) for p in places for (_, q, r) in tri})
    by_qr = defaultdict(list)
    for t in tri:
        by_qr[t[1], t[2]].append(t[0])
    del sweep
    for (q, r), ks in by_qr.items():
        for i in ks:
            per = {}
            for p in places:
                sw, X = row[p]
                lo_sw, hi_sw = (sw[q], sw[r]) if sw[q] <= sw[r] else (sw[r], sw[q])
                first = "r" if sw[r] >= sw[q] else "q"  # the one on its phase first, going down
                x = X[i]
                G_any, S_any = bool(np.any(x > -np.inf)), bool(np.any(x < np.inf))
                # segments of source redshift by T's regime, clipped to the range
                segs = [((1, 1), u_r[-1], min(lo_sw, u_max)), (((0, 1) if first == "r" else (1, 0)), max(lo_sw, u_r[-1]), min(hi_sw, u_max)), ((0, 0), max(hi_sw, u_r[-1]), u_max)]
                for (oq, or_), lo, hi in segs:
                    if hi <= lo:
                        continue
                    for g in (1, 0):
                        if not (G_any if g else S_any) or not (g or oq or or_):
                            continue
                        for sg in groups[(g, oq, or_)]:
                            key = (sg, lo, hi)
                            if key not in per:
                                sG, sq, sr = sg
                                lab = signs_label(sg)
                                fs = [(s, tab[j]) for s, tab, j in ((sG, aG, i), (-sq, aT, q), (-sr, aT, r)) if s]
                                zero = q == r and sG == 0 and sq == -sr and sq != 0
                                if zero:
                                    per[key] = None
                                    continue
                                f1 = lambda x, fs=fs: sum(s * fn(x) for s, fn in fs)
                                f = lambda x, f1=f1: float(f1(x)[0])
                                on = sG * AG[i] - sq * AT[q] - sr * AT[r]
                                if sum(map(abs, sg)) == 1:
                                    rr, mm = [], []
                                else:
                                    rr, mm = roots(on, f, lo, hi)
                                    # just outside: at an edge where T changes sides, a rate heading to zero beyond it, by the phase
                                    # rate^2 / (2 |rate'|) left to the zero its slope gives
                                    for e, way in ((lo, -1), (hi, 1)):
                                        if u_r[-1] < e < u_max:
                                            y, d = f(e - way * 1e-9), (f(e - way * 1e-9) - f(e - way * 1e-4)) / (way * (1e-4 - 1e-9))
                                            if y * d * way < 0 and y * y / (2 * abs(d)) < 10:
                                                n_r = int(np.sum((u_r < e) & ((x > e - 1e-9) if g else (x <= e - 1e-9))))
                                                outside.append(dict(place=p, k=i, q=q, r=r, group=lab, end="top" if way > 0 else "bottom", z=float(np.expm1(e)), rate=y, d1=d, phase=y * y / (2 * abs(d)), rows=n_r))
                                per[key] = (lab, f1, f, rr, mm)
                                m = (grid > lo) & (grid < hi)
                                if m.any():
                                    w = float(np.min(np.abs(on[m])))
                                    if w < least.get(lab, (np.inf,))[0]:
                                        least[lab] = (w, K_inv[i], K_inv[q], K_inv[r], float(np.expm1(grid[m][np.argmin(np.abs(on[m]))])), p)
                            hit = per[key]
                            if hit is None:
                                continue
                            lab, f1, f, rr, mm = hit
                            for kind, xs in (("root", rr), ("minimum", mm)):
                                for x0 in xs:
                                    jump = isinstance(x0, tuple)
                                    x_p = x0[1] if jump else x0
                                    # the responses whose row holds this group here: below the source, G in the regime g
                                    ok = (u_r < x_p) & ((x > x_p) if g else (x <= x_p))
                                    if not ok.any():
                                        continue
                                    found.append(dict(p=p, t=(i, q, r), g=lab, kind="jump" if jump else kind, u=x_p, lo=lo, hi=hi, ok=ok, f=f, f1=f1, x=x, reg=(g, oq, or_)))
    # measure each
    lines, pairs = [], 0
    by_call = defaultdict(list)
    for w in found:
        by_call[w["p"], w["t"], w["g"], w["lo"], w["hi"]].append(w)
    for key, ws in by_call.items():
        ws.sort(key=lambda w: w["u"])
        for a_, b_ in zip(ws, ws[1:] + [None]):
            i, q, r = a_["t"]
            f, f1, x = a_["f"], a_["f1"], a_["u"]
            h = 1e-4
            d1 = (f(x + h) - f(x - h)) / (2 * h)
            d2 = (f(x + h) - 2 * f(x) + f(x - h)) / h**2
            rate = f(x)
            j_ok = np.nonzero(a_["ok"])[0]
            # edges: above, the sub-interval's top for this row (a crossover makes one; taken for the earliest response and the latest)
            inside = [d for d in declared if d > x]
            X = a_["x"]
            top = lambda j: min([a_["hi"]] + inside[:1] + ([X[j]] if np.isfinite(X[j]) and X[j] > x else []))
            below = [d for d in declared if d < x]
            bot = lambda j: max([a_["lo"], u_r[j]] + below[-1:] + ([X[j]] if np.isfinite(X[j]) and X[j] < x else []))
            tops = sorted({top(j) for j in j_ok})
            to_top = {f"{v!r}": abs(theta(f1, x, v)) if v - x < 1.5 else None for v in tops}
            first, last = int(j_ok[0]), int(j_ok[-1])
            rec = dict(place=a_["p"], k=i, q=q, r=r, group=a_["g"], regime=a_["reg"], kind=a_["kind"], u=x, z=float(np.expm1(x)),
                       N_k=float(Nof[i](x)), N_q=float(Nof[q](x)), N_r=float(Nof[r](x)), rate=rate, d1=d1, d2=d2,
                       alpha_sum=float(sum(abs(fn(x)[0]) for fn in ((aG[i],) if a_["reg"][0] else ()) + ((aT[q],) if a_["reg"][1] else ()) + ((aT[r],) if a_["reg"][2] else ()))),
                       scale=None if a_["kind"] == "root" and d1 == 0 else float(abs(d1) ** -0.5) if d1 else None,
                       airy=float(abs(rate) ** 1.5 / np.sqrt(abs(d2) / 2)) if a_["kind"] == "minimum" and d2 else None,
                       rows=int(len(j_ok)), first_row=first, last_row=last, z_first=float(resp[first]),
                       to_top=[v for v in to_top.values()], top_u=tops,
                       to_bottom=abs(theta(f1, x, bot(first))) if x - bot(first) < 1.5 else None,
                       bottom_is="response" if bot(first) == u_r[first] else "edge",
                       continued=bool(a_["reg"][0] and x > topG[i]))  # fmt: skip
            if b_ is not None:
                split = any(x < d < b_["u"] for d in declared)
                rec["to_next"] = None if split else abs(theta(f1, x, b_["u"]))
                rec["next_kind"], rec["next_u"], rec["next_split"] = b_["kind"], b_["u"], split
            lines.append(rec)
    # rows: (k, q, r, z_r) by place: how many points each holds, by group; early and late are divided by the tables
    out = dict(model=a.model, places=places, stride=a.stride, triangles=len(tri), triangles_all=n_tri, responses=resp, rows_all=len(tri) * 0 + int(sum((u_r < u_max).sum() for _ in tri)),
               K=K_inv, declared=[float(np.expm1(d)) for d in declared], source_max=float(np.expm1(u_max)), interpolant=held, least=least,
               switches={p: np.expm1(row[p][0]) for p in places}, points=lines, outside=outside, seconds=time.time() - t0, provenance=H.provenance(__file__),
               tables_sha=sorted({t["meta"]["provenance"]["script_sha256"] for t in T}))  # fmt: skip
    with gzip.open(a.out, "wt") as f:
        json.dump(H.clean(out), f)
    n = defaultdict(int)
    for w in lines:
        n[w["place"], w["group"], w["kind"]] += 1
    print(a.model, f"stride {a.stride}: {len(tri)} triangles, {len(resp)} responses, {time.time() - t0:.0f} s; interpolants {held}", dict(n), flush=True)


if __name__ == "__main__":
    main()
