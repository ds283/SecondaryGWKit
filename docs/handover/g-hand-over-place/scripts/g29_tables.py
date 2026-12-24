"""
handover prompt 29, Part B: the readings of `state/terms.md` section B, and the criteria of section C, from the
saved values of g29_prod.py's cells alone (through g29_read.py). Nothing here is measured.

    python -B g29_tables.py CELLS_DIR OUT_STEM     (writes OUT_STEM.json, OUT_STEM.md)
"""

import json
import sys
from pathlib import Path

import numpy as np

import g29_read as R

JOINED = (-1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5)
SHIFTED = (0.5, 1, 1.5, 2, 2.5)


def worst(v, mask, z, N, N_r, z_r):
    v = np.where(mask, v, np.nan) if v is not None else np.array([np.nan])
    if np.all(np.isnan(v)):
        return None
    j = int(np.nanargmax(v))
    return dict(v=float(v[j]), z_s=float(z[j]), N_s=float(N[j]), z_r=z_r, N_r=N_r)


def top(items):
    items = [i for i in items if i]
    return max(items, key=lambda i: i["v"]) if items else None


AWAY = 5  # terms.md B.3: intervals of a declared point left out of the "away" readings
RIPPLE_MAX = 3.0e-9  # terms.md B.3: the spline error a ripple may leave in a midpoint that is kept


def away_mask(d, zr, phase):
    """
    The midpoints kept at row zr. Both sides: more than AWAY intervals from a declared point. Phase side also: not
    where the ripple of a step of H is unresolved, i.e. where step x (2 radians per interval)^4 / 384 > RIPPLE_MAX for a source above
    the step, if the row is below it, or (N_u <= 6: z = 8.645e11 at every k, never z = 4.253e7) whatever the row,
    because alpha itself carries that one.
    """
    src, i = np.log1p(np.array(d["src"])), np.array(d["mid"]["i"])
    z, N = np.array(d["mid"]["z"]), np.array(d["mid"]["N"])
    ok = np.ones(len(z), bool)
    for u in d["head"]["u_points"]:
        ok &= np.abs(i - (np.searchsorted(-src, -u) - 1)) > AWAY
    if phase:
        rad = np.exp(N) * (src[i] - src[i + 1])
        for u, ratio in d["head"]["jumps"]:
            N_u = np.interp(u, np.log1p(z)[::-1], N[::-1])
            if np.log1p(zr) < u or N_u <= 6:
                ok &= ~((np.log1p(z) > u) & (abs(ratio - 1) * (2 * rad) ** 4 / 384 > RIPPLE_MAX))
    return ok


def near_place(d, zr, place, keep):
    """How many kept midpoints of the row lie inside the horizon and within one e-fold of the place."""
    z, N = np.array(d["mid"]["z"]), np.array(d["mid"]["N"])
    return int((keep & (z > zr) & (N >= 0) & (np.abs(N - max(place, 0)) <= 1)).sum())


def place_of(a):
    """The depth at which seeded and started sources meet: N, N + 0.5 under shifted(N), 3.5 today."""
    if a.startswith("today"):
        return 3.5
    return float(a[a.index("(") + 1 : a.index(")")]) + (0.5 if a.startswith("shifted") else 0.0)


def reduce_cell(d):
    """Per arrangement/storage depth: the readings of terms.md B.2 at this (model, k)."""
    z, N = np.array(d["mid"]["z"]), np.array(d["mid"]["N"])
    lowest = min(range(len(d["rows"])), key=lambda r: d["rows"][r]["z"])
    out = {}
    for e, b in zip(R.errors(d), d["builds"]):
        r = e["row"]
        zr = d["rows"][r]["z"]
        on = z > zr
        phase = on & (z < e["cross"]) if e["type"] == "mixed" else on & (e["type"] == "WKB")
        num = on & ~phase
        w = lambda v, m: worst(v, m, z, N, e["N_r"], zr)
        far, far_phase = away_mask(d, zr, False), away_mask(d, zr, True)
        A = d["ref"][str(r)]
        rec = dict(
            row=r,
            N_r=e["N_r"],
            type=e["type"],
            quality=e["quality"],
            lowest=r == lowest,
            num=w(e["num"], num),
            num_deep=w(e["num"], num & (z <= zr * np.e)),
            num_spline=w(e.get("num_spline"), num),
            solver_num=w(e["solver"], num),
            rep=w(e.get("rep"), phase),
            stored=w(e.get("stored"), phase),
            rate_in=w(e.get("rate"), phase & (N >= 0)),
            rate_abs=w(e["rate"] * A["rate"] if e.get("rate") is not None else None, phase),
            split_lnA=w(e.get("split_lnA"), phase),
            split_phi=w(e.get("split_phi"), phase),
            solver_rep=w(e["solver"], phase),
            ref=w(e["ref_own"], on),
            rep_outside=w(e.get("rep"), phase & (N < 0)),
            rep_seeded=w(e.get("rep"), phase & e["seeded"]) if e.get("rep") is not None else None,
            rep_started=w(e.get("rep"), phase & ~e["seeded"]) if e.get("rep") is not None else None,
            # both sides at the midpoints either side of a mixed row's crossover
            cross_num=None,
            cross_rep=None,
            ph_nodes=b["ph_nodes"],
            num_nodes=b["num_nodes"],
        )
        if e["type"] == "mixed":
            near = on & (np.abs(np.log(z / e["cross"])) < 0.1)
            rec["cross_num"], rec["cross_rep"] = w(e["num"], near), w(e["rep"], near)
        s, p = rec["solver_rep"], rec["rep"]
        rec["bar"] = None if not (s and p) else p["v"] <= 10 * s["v"]
        rec["num_away"], rec["rep_away"] = w(e["num"], num & far), w(e.get("rep"), phase & far_phase)
        sa = w(e["solver"], phase & far_phase)
        rec["bar_away"] = None if not (sa and rec["rep_away"]) else rec["rep_away"]["v"] <= 10 * sa["v"]
        rec["ratio"] = None if not (s and p) else dict(v=p["v"] / s["v"])
        rec["ratio_away"] = None if not (sa and rec["rep_away"]) else dict(v=rec["rep_away"]["v"] / sa["v"])
        rec["far_phase"] = far_phase
        for a in e["arrangements"]:
            out.setdefault(a, []).append(rec)
    res = {}
    for a, rows in out.items():
        core = [x for x in rows if not x["lowest"]]
        g = lambda key, sel=lambda x: True: top([x[key] for x in core if sel(x)])
        res[a] = dict(
            E_num=g("num", lambda x: x["type"] == "numeric"),
            E_mix=g("num", lambda x: x["type"] == "mixed"),
            E_rep=g("rep"),
            E_cons=top([g("num"), g("rep")]),
            E_num_deep=g("num_deep"),
            num_spline=g("num_spline"),
            solver_num=g("solver_num"),
            solver_rep=g("solver_rep"),
            stored=g("stored"),
            rate_in=g("rate_in"),
            rate_abs=g("rate_abs"),
            split_lnA=g("split_lnA"),
            split_phi=g("split_phi"),
            rep_outside=g("rep_outside"),
            rep_seeded=g("rep_seeded"),
            rep_started=g("rep_started"),
            cross_num=g("cross_num"),
            cross_rep=g("cross_rep"),
            bar_fail=sum(x["bar"] is False for x in core),
            bar_rows=sum(x["bar"] is not None for x in core),
            ratio=g("ratio"),
            pooled=None if not g("rep") or not g("solver_rep") else g("rep")["v"] <= 10 * g("solver_rep")["v"],
            away=dict(
                E_num=g("num_away", lambda x: x["type"] == "numeric"),
                E_mix=g("num_away", lambda x: x["type"] == "mixed"),
                E_rep=g("rep_away"),
                E_cons=top([g("num_away"), g("rep_away")]),
                rate_in=None,
                bar_fail=sum(x["bar_away"] is False for x in core),
                ratio=g("ratio_away"),
                near=max(
                    [
                        near_place(d, d["rows"][x["row"]]["z"], place_of(a), x["far_phase"])
                        for x in core
                        if x["type"] != "numeric"
                    ],
                    default=0,
                ),
            ),
            lowest_rep=top([x["rep"] for x in rows if x["lowest"]]),
            types={t: sum(x["type"] == t for x in core) for t in ("numeric", "mixed", "WKB")},
        )
    return res


V = lambda x: np.nan if x is None else x["v"]


TIE = 2.0  # terms.md C.0


def least(names, value):
    """The least value, every depth within TIE of it, and the shallowest of those."""
    lo = min(value(n) for n in names)
    tied = [n for n in names if value(n) <= TIE * lo]
    return dict(least_at=min(names, key=value), least=float(lo), tied=tied, named=tied[0])


def criteria(cells, family, store):
    """terms.md section C on one model: the picks among `family` at storage depth `store`, over the k judged."""
    names = [f"{family}({n:g})/{store}" for n in (JOINED if family == "joined" else SHIFTED)]
    names = [n for n in names if all(n in c for c in cells)]
    q = lambda name, key: np.array([V(c[name][key]) for c in cells])
    holds = lambda name, m=10: int(sum(V(c[name]["ratio"]) <= m for c in cells))
    S = {n: q(n, "E_cons") for n in names + ["today/6"]}
    first = lambda ok: next((names[i] for i in range(len(names)) if all(ok[i:])), None)
    side = {n: np.nanmedian(q(n, "E_rep")) / np.nanmedian(q(n, "E_num")) for n in names}
    return dict(
        k_judged=len(cells),
        bar={f"{m}x": next((n for n in names if holds(n, m) >= holds("today/6", m)), None) for m in (5, 10, 20)},
        bar_counts={n: {f"{m}x": holds(n, m) for m in (5, 10, 20)} for n in names + ["today/6"]},
        minimax_median=least(names, lambda n: np.nanmedian(S[n])),
        minimax_largest=least(names, lambda n: np.nanmax(S[n])),
        crossing={
            "strict": first([side[n] <= 1 for n in names]),
            "within_tie": first([side[n] <= TIE for n in names]),
            "clear": first([side[n] <= 1 / TIE for n in names]),
        },
        side_ratio={n: float(v) for n, v in side.items()},
        table={
            n: {
                t: (float(np.nanmedian(q(n, e))), float(np.nanmax(q(n, e))))
                for t, e in (("num", "E_num"), ("mix", "E_mix"), ("rep", "E_rep"), ("cons", "E_cons"), ("rate", "rate_in"))
            }
            for n in names + ["today/6"]
        },
    )


MIN_NEAR = 20


def judged(m):
    """The k that keep at least MIN_NEAR phase midpoints near the place at every joined N (terms.md C.0)."""
    return {k: all(c[f"joined({n:g})/N"]["away"]["near"] >= MIN_NEAR for n in JOINED) for k, c in m.items()}


def main():
    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    src, stem = Path(sys.argv[1]), Path(sys.argv[2])
    by = {}
    for p in sorted(src.glob("*.json")):
        if p.name.endswith(".data.json"):
            continue
        d = R.load(p)
        by.setdefault(d["model"], {})[d["k_inv"]] = reduce_cell(d)
    lines, res = [], {}
    for model, m in by.items():
        cells = [m[k] for k in sorted(m)]
        ok = judged(m)
        few = [k for k in sorted(m) if not ok[k]]
        lines += [
            f"## {model}: {len(cells)} k; {len(few)} not judged in the away reading: {', '.join(f'{k:.3e}' for k in few)}",
            "",
        ]
        for family, stores in (("joined", ("N", "6")), ("shifted", ("N+3", "6"))):
            for st in stores:
                for away in (True, "all k", False):
                    c = criteria(
                        (
                            [{n: x["away"] for n, x in m[k].items()} for k in sorted(m) if ok[k] or away == "all k"]
                            if away
                            else cells
                        ),
                        family,
                        st,
                    )
                    tag = {True: ", away from declared points (the pick)", "all k": ", away, all k", False: ", plain"}[away]
                    res[f"{model}/{family}/{st}{tag}"] = c
                    lines += [
                        f"### {family}, storage to {st}{tag}: medians and largest over k",
                        "",
                        "| arrangement | E_num | E_mix | E_rep | E_cons | rate, N_s >= 0 | k holding 5x / 10x / 20x |",
                        "|---|---|---|---|---|---|---|",
                    ]
                    for n, t in c["table"].items():
                        f = lambda x: "-" if np.isnan(x[0]) else f"{x[0]:.1e} / {x[1]:.1e}"
                        h = " / ".join(str(v) for v in c["bar_counts"][n].values())
                        lines.append(
                            f"| {n} | {f(t['num'])} | {f(t['mix'])} | {f(t['rep'])} | {f(t['cons'])} | {f(t['rate'])} | {h} |"
                        )
                    lines += [
                        "",
                        f"over {c['k_judged']} k. bar {c['bar']}; minimax median {c['minimax_median']}; minimax largest {c['minimax_largest']}; crossing {c['crossing']}",
                        "",
                    ]
    stem.with_suffix(".json").write_text(
        json.dumps(dict(criteria=res, cells={m: {repr(k): v for k, v in d.items()} for m, d in by.items()}))
    )
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
