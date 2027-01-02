"""
handover prompt 29a, Part C: one sampled Levin call, its references and its rows.

The row is made at the new places (c29a_row.row), and the sampled group's call is taken from it with what the integrator returned. Then:
- READINGS. tools/filon_reference.py, route B, on the call's own knots: QAWO and FCC at resolutions 1 and 2. The reference is FCC at 2.
  A call that turns by more than QAWO_RAD has FCC at 1 and 2 again on halved segments in QAWO's place, and QAWO on the stretches.
- STRETCHES (29's additions 3 and 4). An event is a root of the consumed rate, or, in a call of class near-miss, its nearest approach. The six
  segments (of the graded edges) either side of an event, stretches that meet made one, are integrated alone: FCC at 2 on the edges, FCC at 2 with each segment
  halved, and a composite Gauss-Legendre rule on the captured amplitude and phase as they are, on panels of 2 and of 1 rad.
- THE CONSUMED AGAINST THE EXACT (section 2.2). The points the integrator located; the roots of the consumed rate found here on 32 points a
  segment; the points of Part B's list, passed in; and the consumed rate against the exact phases' at 400 places.
- THE SAME ROW AT TODAY'S PLACES, for its time and its evaluations.

    python -B c29a_refs.py --case CASE.json --out OUT.json       CASE: model, k, q, r, z_r, group, u (a source in the call), cls, exact (list of u)
"""

import argparse
import json
import time
import warnings
from math import ceil, cos, expm1, fsum, log1p, sin

import h29a_common as H
import numpy as np

import c29a_row as R

ORDER = (("qawo", 1), ("qawo", 2), ("fcc", 1), ("fcc", 2))
LONG = (("fcc", 1), ("fcc", 2), ("fcc halved", 1), ("fcc halved", 2))
QAWO_RAD = 1e7  # QAWO works on panels of at most 4,096 and 1,024 rad: beyond this it would take hours
HALF = 6
SUBDIV = 32
GRADE = 2000.0


def edges_of(c):
    lo, hi = sorted(float(v) for v in c["x_span"])
    kn = c["kw"].get("knots")
    if kn is None:
        raise RuntimeError("the call has no knots")
    return [lo] + sorted({float(v) for v in kn if lo < float(v) < hi}) + [hi]


def graded(c, edges, roots):
    """The call's edges, with more of them round a root whose segment, or a neighbour, turns by more than GRADE rad.

    filon_reference integrates a segment that holds a root, and a neighbour whose rate varies by more than 2, straight in its own variable on
    panels of a few rad. Late in the history one source interval is 1e6 rad and more, so that would never end. Edges are added at the root
    +- h 1.8^n, h being 10 rad from the root, out to three segments. Every knot stays an edge.
    """
    th, out, added = c["theta"], list(edges), []
    for x in roots:
        i = min(max(int(np.searchsorted(edges, x)) - 1, 0), len(edges) - 2)
        a, b = edges[max(0, i - 1)], edges[min(len(edges) - 1, i + 2)]
        turn = max(abs(th["theta"](a) - th["theta"](x)), abs(th["theta"](b) - th["theta"](x)))
        if turn <= GRADE:
            continue
        d = 1e-6
        slope = abs(th["theta_deriv"](x + d) - th["theta_deriv"](x - d)) / (2 * d)
        h = (20.0 / slope) ** 0.5
        a, b = edges[max(0, i - 3)], edges[min(len(edges) - 1, i + 4)]
        for s in (-1, 1):
            w = h
            while a < x + s * w < b:
                added.append(x + s * w)
                w *= 1.8
    for v in sorted(added):
        j = int(np.searchsorted(out, v))
        gap = out[j] - out[j - 1]
        if min(v - out[j - 1], out[j] - v) > 0.02 * gap:
            out.insert(j, v)
    return out, len(out) - len(edges)


def direct(c, edges, dphi, order=16):
    """g29_refs_stationary.direct: composite Gauss-Legendre on the captured amplitude and phase, no fit."""
    th, (fs, fc) = c["theta"], c["f"]
    s, w = np.polynomial.legendre.leggauss(order)
    parts, n = [], 0
    for a, b in zip(edges, edges[1:]):
        rate = max(abs(th["theta_deriv"](float(v))) for v in np.linspace(a, b, 41))
        m = max(2, int(ceil(1.1 * rate * (b - a) / dphi)))
        h = (b - a) / m
        for j in range(m):
            mid = a + (j + 0.5) * h
            for si, wi in zip(s, w):
                u = float(mid + 0.5 * h * si)
                t = th["theta_mod_2pi"](u)
                parts.append(0.5 * h * wi * (fs(u) * sin(t) + fc(u) * cos(t)))
        n += m
    return dict(value=fsum(parts), absolute=fsum(map(abs, parts)), panels=n)


def events(c, edges):
    """Every root of the consumed rate on SUBDIV points a segment, and the nearest approach of it."""
    from scipy.optimize import brentq

    rate = lambda x: float(c["theta"]["theta_deriv"](float(x)))
    xs = np.unique(np.concatenate([np.linspace(a, b, SUBDIV + 1) for a, b in zip(edges, edges[1:])]))
    v = np.array([rate(x) for x in xs])
    roots = [float(xs[i]) for i in np.nonzero(v == 0)[0]]
    roots += [brentq(rate, xs[i], xs[i + 1], xtol=1e-15) for i in np.nonzero(v[:-1] * v[1:] < 0)[0]]
    i = int(np.argmin(np.abs(v)))
    return sorted(roots), dict(u=float(xs[i]), rate=float(v[i]))


def exact_rate(made, label, n=400):
    """The consumed rate against the exact phases' over the call, as a fraction of the sum of the |rates| of its factors."""
    import d28a_common as C

    from ComputeTargets.exact_phase import build_exact_phase

    M = made["M"]
    sign = {"G": 0, "q": 0, "r": 0}
    s = "+" + label if label[0] not in "+-" else label
    for a, b in zip(s[::2], s[1::2]):
        sign[b] = 1 if a == "+" else -1
    parts = []
    if sign["G"]:
        ph = made["cell"].phases[made["cell"].top_max]
        parts.append((sign["G"], ph))
    for n_, T in (("q", made["Tq"]), ("r", made["Tr"])):
        if sign[n_]:
            with C.top_efolds(T["top"]):
                parts.append((-sign[n_], build_exact_phase(M["model"], T["kxs"], "Tk", M["model"].z_sample)))
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    case = json.loads(open(a.case).read())
    t0 = time.time()
    res, calls, made = R.row(case["model"], case["k"], case["q"], case["r"], case["z_r"], "new")
    hit = [c for c in calls if c["label"] == case["group"] and min(c["call"]["x_span"]) < case["u"] < max(c["call"]["x_span"])]
    if len(hit) != 1:
        raise RuntimeError(f"{len(hit)} calls of {case['group']} hold u = {case['u']}: {[(c['label'], c['call']['x_span']) for c in calls]}")
    c, got = hit[0]["call"], hit[0]["result"]
    edges = edges_of(c)
    wall = dict(row=time.time() - t0)
    print(f"row {wall['row']:.0f} s, {len(edges)} edges", flush=True)
    out = dict(case=case, row=res, group=dict(hit[0]["group"]), regime=hit[0]["regime"], scale=1 + case["z_r"], raw_value=float(got["value"]), raw_abserr=float(got["abserr"]),
               located=got["stationary_points"], windows=got.get("stationary_windows"), unlocated=got["unlocated_minima"], depth=got.get("max_depth"),
               span=sorted(map(float, c["x_span"])), n_edges=len(edges), atol=c["kw"]["atol"], rtol=c["kw"]["rtol"])  # fmt: skip
    t1 = time.time()
    roots, least = events(c, edges)
    th = c["theta"]["theta"]
    out.update(consumed_roots=roots, nearest=least, phase_to_ends=[[abs(th(x) - th(edges[0])), abs(th(x) - th(edges[-1]))] for x in roots],
               phase_between=[abs(th(x) - th(y)) for x, y in zip(roots, roots[1:])], total_phase=abs(th(edges[-1]) - th(edges[0])))  # fmt: skip
    edges, n_added = graded(c, edges, roots)
    out["edges_added"] = n_added
    parts = exact_rate(made, case["group"])
    xs = np.linspace(edges[0], edges[-1], 402)[1:-1]
    dev = []
    for x in xs:
        v = [(s, p.read_t(float(x)).alpha) for s, p in parts if p.domain_t[0] <= x <= p.domain_t[1]]
        if len(v) == len(parts):
            tot = sum(abs(y) for _, y in v)
            dev.append((abs(abs(sum(s * y for s, y in v)) - abs(c["theta"]["theta_deriv"](float(x)))) / tot, float(x)))
    out["rate_against_exact"] = dict(points=len(dev), worst=max(dev) if dev else None, median=float(np.median([d for d, _ in dev])) if dev else None)
    wall["rates"] = time.time() - t1
    print(f"rates {wall['rates']:.0f} s, roots {roots}, {n_added} edges added", flush=True)
    from tools import filon_reference as FR

    out["readings"], out["stretches"] = {}, []
    cuts = [edges[0], *roots, edges[-1]]
    turns = sum(abs(th(x) - th(y)) for x, y in zip(cuts, cuts[1:]))
    out["turns"], out["long"] = turns, bool(turns > QAWO_RAD)
    halve = lambda e: sorted({*e, *(0.5 * (p + q) for p, q in zip(e, e[1:]))})
    for impl, n in LONG if out["long"] else ORDER:
        t1 = time.time()
        r = FR.reading(c, impl.split()[0], n, route="B", edges=halve(edges) if "halved" in impl else edges, workers=1)
        r.pop("value_mp", None)
        out["readings"][f"{impl}|{n}"] = r
        wall[f"{impl}|{n}"] = time.time() - t1
        print(impl, n, len(edges), "edges", f"{wall[f'{impl}|{n}']:.0f} s", r["value_30"], flush=True)
    at = list(roots) + ([least["u"]] if case["cls"] == "near-miss" and not roots else [])
    t1 = time.time()
    spans = []
    for x in at:
        i = min(max(int(np.searchsorted(edges, x)) - 1, 0), len(edges) - 2)
        spans.append([max(0, i - HALF), min(len(edges) - 1, i + HALF + 1), [x]])
    merged = []
    for s in sorted(spans):
        if merged and s[0] <= merged[-1][1]:
            merged[-1] = [merged[-1][0], max(merged[-1][1], s[1]), merged[-1][2] + s[2]]
        else:
            merged.append(s)
    for i, j, held in merged:
        cut = edges[i : j + 1]
        fine = halve(cut)
        sub = dict(c, x_span=(cut[0], cut[-1]))
        s = dict(held=held, cut=[cut[0], cut[-1]], n_cut=len(cut) - 1)
        for name, e in (("edges", cut), ("halved", fine)):
            r = FR.reading(sub, "fcc", 2, route="B", edges=e, workers=1)
            s[name] = dict(value_30=r["value_30"], tmap=r["tmap"])
        if out["long"]:
            for n in (1, 2):
                s[f"qawo|{n}"] = dict(value_30=FR.reading(sub, "qawo", n, route="B", edges=cut, workers=1)["value_30"])
        for d in (2.0, 1.0):
            s[f"direct|{d:g}"] = direct(c, cut, d)
        out["stretches"].append(s)
    wall["stretches"] = time.time() - t1
    H.write_json(a.out + ".partial", dict(out, wall=wall))
    t1 = time.time()
    today, _, _ = R.row(case["model"], case["k"], case["q"], case["r"], case["z_r"], "today")
    wall["today"] = time.time() - t1
    out.update(today=today, wall=dict(wall, all=time.time() - t0), provenance=H.provenance(__file__))
    H.write_json(a.out, out)
    from pathlib import Path

    Path(a.out + ".partial").unlink()
    print(f"ok {case['model']} {case['group']} {len(roots)} roots, {len(got['stationary_points'])} located; {wall}", flush=True)


if __name__ == "__main__":
    main()
