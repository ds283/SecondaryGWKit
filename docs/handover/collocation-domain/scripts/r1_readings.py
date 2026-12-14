"""
Prompt 17, Part 1's readings and tables, from out/p1_domain.json (terms.md §3.1 and §4 readings
1-2). Writes out/r1_readings.txt (the readings, with every number they rest on) and
out/r1_tables.md (the tables the document quotes). Computes nothing new: it reads the JSON.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/r1_readings.py
"""

import json
import sys
from math import pi
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cd_common as cd  # noqa: E402

SCRIPT = Path(__file__).resolve()
BAND = 10.0
PHASE_TARGET = 1.0e-9
FLOOR_LIMIT = 8.0
WS = ("1/3", "2/9", "1/5", "1/9")


def rd(c, at):
    return next(r for r in c["readings"] if r["at"] == at)


def within(c):
    B = BAND * c["tol"]
    r = rd(c, 1.0)
    return abs(r["e_alpha"]) <= B and abs(r["e_dlnM"]) <= B


def floors(cells):
    """cells for one (sector, w, Lambda, degree, tol): (floor, smallest passing)."""
    cs = sorted(cells, key=lambda c: -c["x_top"])
    floor = None
    for c in cs:
        if within(c):
            floor = c["x_top"]
        else:
            break
    passing = [c["x_top"] for c in cs if within(c)]
    return floor, (min(passing) if passing else None)


def fmt_floor(f):
    return "none in the list" if f is None else f"{f:.4g}"


def handover_ok(c):
    """terms.md reading 1, for one cell: (holds, worst ratio)."""
    B = BAND * c["tol"]
    ratios = []
    for at in (1.0, 1.5, 2.0):
        r = rd(c, at)
        ratios += [abs(r["e_alpha"]) / B, abs(r["e_dlnM"]) / B]
    for at in (1.5, 2.0, 10.0, "x_prod"):
        ratios.append(abs(rd(c, at)["E"]) / PHASE_TARGET)
    ratios = [v if v == v else float("inf") for v in ratios]
    return all(v <= 1.0 for v in ratios), max(ratios)


def main():
    prov = cd.launch_provenance(SCRIPT)
    src = cd.OUT / "p1_domain.json"
    data = json.loads(src.read_text())
    prov["input"] = {"p1_domain.json": cd.sha256_of(src)}
    lines = [f"input p1_domain.json sha256 {prov['input']['p1_domain.json']}", ""]
    md = []
    res = data["results"]
    hx = data["handover_x"]
    lambdas = data["lambdas"]
    tols = data["tols"]
    degrees = data["degrees"]

    def sel(sector, w, **kw):
        out = []
        for c in res[f"{sector} w={w}"]:
            if all(c[k] == v for k, v in kw.items()):
                out.append(c)
        return out

    # hand-over points
    md.append("### Production's hand-over points in $x$, per $w$")
    md.append("")
    md.append(
        "| $w$ | $x_T(e^3)$ | $x_T(e^3)+2\\pi$ | $x_T(e^4)$ | $x_T(e^6)$ | $x_G(e^3)$ | $x_G(e^3)+2\\pi$ | $x_G(e^4)$ | $x_G(e^6)$ |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    for w in WS:
        h = hx[w]
        md.append(
            f"| {w} | {h['x_T(e3)']:.4f} | {h['x_T(e3)+2pi']:.4f} | {h['x_T(e4)']:.3f} | {h['x_T(e6)']:.2f} | "
            f"{h['x_G(e3)']:.4f} | {h['x_G(e3)+2pi']:.4f} | {h['x_G(e4)']:.3f} | {h['x_G(e6)']:.2f} |"
        )
    md.append("")

    # floors
    lines.append(
        "FLOORS (terms.md §3.1): per sector, w, nominal 2wL, degree, tol; 'floor' = smallest x_top such that it and every "
        "larger listed x_top is within tolerance at x_top; 'min pass' = smallest listed x_top within tolerance at all"
    )
    floor_tab = {}
    for sector in ("T", "G"):
        md.append(
            f"### Floor $x_f$, sector ${sector}$ (degree 24 · degree 32; each cell `1e-10` / `1e-11`)"
        )
        md.append("")
        md.append(
            "| $w$ | " + " | ".join(f"$2\\omega L$ = {L:g}" for L in lambdas) + " |"
        )
        md.append("|---|" + "---|" * len(lambdas))
        for w in WS:
            row = []
            for L in lambdas:
                parts = []
                for deg in degrees:
                    fs = []
                    for tol in tols:
                        f, mp_ = floors(sel(sector, w, Lambda=L, degree=deg, tol=tol))
                        floor_tab[(sector, w, L, deg, tol)] = (f, mp_)
                        fs.append(fmt_floor(f))
                        lines.append(
                            f"  {sector} w={w} 2wL={L:g} deg={deg} tol={tol:.0e}: floor {fmt_floor(f)}"
                            + ("" if mp_ == f else f"  (min pass {fmt_floor(mp_)})")
                        )
                    parts.append(" / ".join(fs))
                row.append(" · ".join(parts))
            md.append(f"| {w} | " + " | ".join(row) + " |")
        md.append("")

    # the actual top-interval 2wL, conditioning and acceptance against the nominal
    md.append(
        "### The top interval: actual $2\\int\\alpha\\,dt$, condition number and acceptance, over every $x_{\\rm top}$ and $w$"
    )
    md.append("")
    md.append(
        "| sector | nominal $2\\omega L$ | degree | actual $2\\int\\alpha dt$ (range) | $2\\min(\\alpha)L$ (range) | cond (min–max) | accepted (of cells, both tol) | Newton steps (accepted) |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for sector in ("T", "G"):
        for L in lambdas:
            for deg in degrees:
                cs = [c for w in WS for c in sel(sector, w, Lambda=L, degree=deg)]
                ph = [c["top"]["two_phase"] for c in cs]
                ml = [c["top"]["two_min_alpha_L"] for c in cs]
                co = [c["top"]["cond"] for c in cs if np.isfinite(c["top"]["cond"])]
                acc = [c for c in cs if c["top"]["accepted"]]
                ns = sorted({c["top"]["newton_steps"] for c in acc})
                md.append(
                    f"| {sector} | {L:g} | {deg} | {min(ph):.4g}–{max(ph):.4g} | {min(ml):.4g}–{max(ml):.4g} | "
                    f"{min(co):.2e}–{max(co):.2e} | {len(acc)}/{len(cs)} | {', '.join(str(n) for n in ns) or '—'} |"
                )
    md.append("")

    # turning points
    tp = [
        (k, c["x_top"], c["Lambda"])
        for k, cs in res.items()
        for c in cs
        if c["top"]["turning_point"]
    ]
    qzmin = min(c["top"]["Qz_min"] for cs in res.values() for c in cs)
    qxmin = min(c["top"]["Qx_min"] for cs in res.values() for c in cs)
    lines.append("")
    lines.append(
        f"TURNING POINTS: top intervals containing one: {len(tp)} of {sum(len(v) for v in res.values())}; "
        f"min Q_z over all top-interval nodes {qzmin:+.3e}, min Q_x-form {qxmin:+.3e}"
    )

    # the error at production's hand-over points
    lines.append("")
    lines.append(
        "ERROR AT PRODUCTION'S HAND-OVER: T at x_top = x_T(e3), G at x_top = x_G(e3); e_alpha and dlnM at x_top, E at x_prod"
    )
    for sector, key in (("T", "x_T(e3)"), ("G", "x_G(e3)")):
        md.append(
            f"### The error at production's ${sector}$ hand-over, $x_{{\\rm top}} = {key.replace('(e3)', '(e^3)')}$ "
            f"(degree 24; each cell `1e-10` / `1e-11`; $e_\\alpha$ · `dlnM_dz` · $E(x_{{\\rm prod}})$ rad)"
        )
        md.append("")
        md.append(
            "| $w$ | $x_{\\rm top}$ | "
            + " | ".join(f"$2\\omega L$ = {L:g}" for L in lambdas)
            + " |"
        )
        md.append("|---|---|" + "---|" * len(lambdas))
        for w in WS:
            xt = hx[w][key]
            row = []
            for L in lambdas:
                parts = []
                for tol in tols:
                    c = [
                        c
                        for c in sel(sector, w, Lambda=L, degree=24, tol=tol)
                        if c["x_top"] == xt
                    ][0]
                    r, rp = rd(c, 1.0), rd(c, "x_prod")
                    parts.append(
                        f"{r['e_alpha']:+.1e} · {r['e_dlnM']:+.1e} · {rp['E']:+.1e}"
                        + ("" if c["top"]["accepted"] else " (top not acc.)")
                    )
                    lines.append(
                        f"  {sector} w={w} x_top={xt:.6g} 2wL={L:g} tol={tol:.0e}: e_alpha {r['e_alpha']:+.3e} dlnM {r['e_dlnM']:+.3e} "
                        f"E(x_prod) {rp['E']:+.3e} top accepted {c['top']['accepted']} cond {c['top']['cond']:.3e}"
                    )
                row.append(" / ".join(parts))
            md.append(f"| {w} | {xt:.4f} | " + " | ".join(row) + " |")
        md.append("")

    # reading 1
    lines.append("")
    lines.append(
        "READING 1: K_c within tolerance at production's T hand-over (x_T(e3) <= x_top <= x_T(e3) + 2 pi), degree 24, both tol"
    )
    r1_rows = []
    for sector, key, holds_kind in (
        ("T", "x_T(e3)", "reading"),
        ("G", "x_G(e3)", "statement"),
    ):
        for deg in degrees:
            for L in lambdas:
                cells = []
                for w in WS:
                    lo = hx[w][key]
                    hi = hx[w][key + "+2pi"]
                    for tol in tols:
                        cells += [
                            c
                            for c in sel(sector, w, Lambda=L, degree=deg, tol=tol)
                            if lo <= c["x_top"] <= hi
                        ]
                oks = [handover_ok(c) for c in cells]
                holds = all(o for o, _ in oks)
                worst = max(r for _, r in oks)
                xts = sorted({round(c["x_top"], 4) for c in cells})
                kind = holds_kind if deg == 24 else "statement"
                lines.append(
                    f"  [{kind}] {sector} deg={deg} 2wL={L:g}: holds={holds} in {sum(o for o, _ in oks)}/{len(oks)} cells; worst ratio "
                    f"{worst:.3g}; x_top used {xts}"
                )
                r1_rows.append(
                    (sector, deg, L, holds, sum(o for o, _ in oks), len(oks), worst)
                )
    md.append(
        "### Reading 1: within tolerance at the hand-over ($x_{\\rm top}$ from $x(e^3)$ to $x(e^3)+2\\pi$, both tolerances, every $w$)"
    )
    md.append("")
    md.append(
        "| sector | degree | $2\\omega L$ | holds | cells holding | worst error/band |"
    )
    md.append("|---|---|---|---|---|---|")
    for s, d, L, h, n, N, wr in r1_rows:
        md.append(f"| {s} | {d} | {L:g} | {h} | {n}/{N} | {wr:.3g} |")
    md.append("")

    # reading 2
    lines.append("")
    lines.append(
        "READING 2: T's floor is set by the domain, not by the method: exists Lambda* with floor <= 8 for every w, both tol, "
        "degree 24, at every listed 2wL >= Lambda*"
    )
    ok_at = {}
    for L in lambdas:
        ok_at[L] = all(
            floor_tab[("T", w, L, 24, tol)][0] is not None
            and floor_tab[("T", w, L, 24, tol)][0] <= FLOOR_LIMIT
            for w in WS
            for tol in tols
        )
        lines.append(
            f"  2wL={L:g}: floor <= 8 at every w and both tol: {ok_at[L]}  (floors "
            + ", ".join(
                f"w={w}: {fmt_floor(floor_tab[('T', w, L, 24, tols[0])][0])}/{fmt_floor(floor_tab[('T', w, L, 24, tols[1])][0])}"
                for w in WS
            )
            + ")"
        )
    lam_star = None
    for i, L in enumerate(lambdas):
        if all(ok_at[L2] for L2 in lambdas[i:]):
            lam_star = L
            break
    lines.append(
        f"  READING 2 holds: {lam_star is not None}; smallest Lambda* = {lam_star}"
    )
    # degree 32 as a statement
    for L in lambdas:
        ok32 = all(
            floor_tab[("T", w, L, 32, tol)][0] is not None
            and floor_tab[("T", w, L, 32, tol)][0] <= FLOOR_LIMIT
            for w in WS
            for tol in tols
        )
        lines.append(
            f"  [statement] degree 32, 2wL={L:g}: floor <= 8 everywhere: {ok32}"
        )

    # side by side: the two tolerances, every reading that differs by more than the tighter band
    lines.append("")
    lines.append(
        "TOLERANCES SIDE BY SIDE: readings differing between 1e-10 and 1e-11 by more than 1e-10 (alpha, dlnM) or 1e-9 rad (E)"
    )
    nd = 0
    for key, cs in res.items():
        by = {}
        for c in cs:
            by.setdefault((c["x_top"], c["Lambda"], c["degree"]), {})[c["tol"]] = c
        for (xt, L, deg), pair in by.items():
            a, b = pair[tols[0]], pair[tols[1]]
            for ra, rb in zip(a["readings"], b["readings"]):
                for f, lim in (("e_alpha", 1e-10), ("e_dlnM", 1e-10), ("E", 1e-9)):
                    va, vb = ra[f], rb[f]
                    d = abs(va - vb) if (va == va and vb == vb) else float("inf")
                    if d > lim:
                        nd += 1
                        if nd <= 60:
                            lines.append(
                                f"  {key} x_top={xt:.6g} 2wL={L:g} deg={deg} at {ra['at']}: {f} {va:+.3e} vs {vb:+.3e}"
                            )
    lines.append(f"  total {nd}")

    cd.write_text("r1_readings.txt", lines, prov)
    (cd.OUT / "r1_tables.md").write_text(
        "\n".join(
            [
                "# Part 1 tables",
                "",
                f"Written by `scripts/r1_readings.py` (sha256 `{prov['script_sha256']}`) from `p1_domain.json` "
                f"(sha256 `{prov['input']['p1_domain.json']}`).",
                "",
            ]
            + md
        )
        + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
