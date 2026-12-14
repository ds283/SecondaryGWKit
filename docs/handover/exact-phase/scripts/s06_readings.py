"""
Prompt 16, step 6: terms.md's readings, and §3's tables, from the outputs of s02, s03 and s04.
Reads only out/*.json; computes nothing new from the models.

Run:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s06_readings.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ep_common as ep  # noqa: E402

SCRIPT = Path(__file__).resolve()
XS_ORDER = ("1e+02", "1e+03", "1e+04", "1e+06", "x_prod")
TABLE_X = (400.0, 19.0, 5.0)


def load(name):
    return json.loads((ep.OUT / name).read_text())


def fmt(v, p=2):
    if v is None:
        return "—"
    if v != v:
        return "nan"
    return f"{v:+.{p}e}"


def main():
    s02, s03, s04 = (
        load("s02_control_and_Lx.json"),
        load("s03_K.json"),
        load("s04_Kc.json"),
    )
    tols = s03["tols"]
    band = {t: s03["band_factor"] * t for t in tols}
    lines = [
        "inputs: "
        + ", ".join(
            f"{n} (script sha256 {d['provenance']['script_sha256']})"
            for n, d in (("s02", s02), ("s03", s03), ("s04", s04))
        ),
        "",
    ]
    md = []
    readings = {}

    # ---------------- reading 4: L_x is O(x^-4) ----------------
    lines.append("== terms.md reading 4: L_x is O(x^-4)")
    r4 = {}
    for key, r in s02["results"].items():
        c2 = r["fits_10_to_1000"]["Lx_omega"]["c2"]
        pred = r["c2_predicted"]
        slope = r["slope_30_300"]["Lx_omega"]
        lim = 1e-5 * pred if pred > 0 else 1e-6
        exact = key.startswith("G w=1/3")
        holds = (abs(c2) <= lim) and (abs(slope + 4.0) <= 0.1)
        r4[key] = {
            "c2": c2,
            "limit": lim,
            "slope": slope,
            "holds": holds,
            "exact": exact,
        }
        lines.append(
            f"   {key}: c2 {c2:+.3e} (limit {lim:.2e}) slope {slope:+.4f} -> "
            + (
                "exact, no power law"
                if exact
                else ("holds" if holds else "does not hold")
            )
        )
    readings["4_Lx_is_O(x^-4)"] = r4

    # ---------------- K readings 1-3 ----------------
    by = {}
    for key, cells in s03["results"].items():
        for c in cells:
            by[(key, c["start"], c["x_s_label"], c["tol"])] = c
    keys = list(s03["results"].keys())

    lines.append("")
    lines.append(
        "== terms.md reading 1: K is exact to tolerance at the hand-over (both tolerances)"
    )
    r1 = {}
    for key in keys:
        for st in ("Lz", "Lx"):
            for xs in XS_ORDER:
                cs = [by[(key, st, xs, t)] for t in tols]
                holds = all(c["exact_at_handover"] for c in cs)
                below = all(c["handover_below_1e-7"] for c in cs)
                worst = [c["worst_ratio_at_handover"] for c in cs]
                r1[f"{key} {st} {xs}"] = {
                    "holds": holds,
                    "worst_ratio": worst,
                    "below_1e-7": below,
                }
                lines.append(
                    f"   {key} start {st} x_s {xs}: {'holds' if holds else 'does not hold'}"
                    f" (worst error/band {worst[0]:.3g} at {tols[0]:.0e}, {worst[1]:.3g} at {tols[1]:.0e});"
                    f" all < 1e-7: {below}"
                )
    readings["1_K_exact_at_handover"] = r1

    lines.append("")
    lines.append("== terms.md reading 2: K is selected (per family)")
    r2 = {}
    for key in keys:
        for st in ("Lz", "Lx"):
            for t in tols:
                cs = [by[(key, st, xs, t)] for xs in XS_ORDER]
                a_ok = []
                for c in cs:
                    a = c["admixture"]
                    lim = max(c["delta_s"], band[t])
                    a_ok.append(None if a is None else a <= lim)
                spc = [c["cost"]["steps_per_cycle"] for c in cs]
                falls = all(b < a for a, b in zip(spc[:-1], spc[1:]))
                holds = all(v is True for v in a_ok if v is not None) and falls
                r2[f"{key} {st} {t:.0e}"] = {
                    "admixture": [c["admixture"] for c in cs],
                    "delta_s": [c["delta_s"] for c in cs],
                    "admixture_ok": a_ok,
                    "steps_per_cycle": spc,
                    "falls_strictly": falls,
                    "holds": holds,
                }
                lines.append(
                    f"   {key} start {st} tol {t:.0e}: {'holds' if holds else 'does not hold'};"
                    f" (a) per x_s: "
                    + " ".join(
                        (
                            "n/a"
                            if c["admixture"] is None
                            else f"{c['admixture']:.2e}/{max(c['delta_s'], band[t]):.2e}"
                        )
                        for c in cs
                    )
                    + f"; (b) steps/cycle "
                    + " > ".join(f"{v:.3g}" for v in spc)
                    + f" -> {'falls strictly' if falls else 'does not fall strictly'}"
                )
    readings["2_K_selected"] = r2

    lines.append("")
    lines.append("== terms.md reading 3: K has a floor in the hand-over window")
    r3 = {}
    for key in keys:
        for st in ("Lz", "Lx"):
            for xs in XS_ORDER:
                cs = [by[(key, st, xs, t)] for t in tols]
                fl = [(c["floor"], c["floor_note"], c["floor_in_window"]) for c in cs]
                holds = any(f[2] for f in fl)
                r3[f"{key} {st} {xs}"] = {"floors": fl, "holds": holds}
                lines.append(
                    f"   {key} start {st} x_s {xs}: {'holds' if holds else 'does not hold'};"
                    + " ".join(
                        f" {t:.0e}: {f[1] if (f[0] is None or f[1]) else f'{f[0]:.4g}'}"
                        for t, f in zip(tols, fl)
                    )
                )
    readings["3_K_floor_in_window"] = r3

    # ---------------- K_c readings 5-6 ----------------
    lines.append("")
    lines.append("== terms.md reading 5: K_c is exact to tolerance at the hand-over")
    r5, r6 = {}, {}
    for key, cells in s04["results"].items():
        holds = all(c["exact_at_handover"] for c in cells)
        worst = [c["worst_ratio_at_handover"] for c in cells]
        r5[key] = {"holds": holds, "worst_ratio": worst}
        lines.append(
            f"   {key}: {'holds' if holds else 'does not hold'} (worst error/band {worst[0]:.3g}, {worst[1]:.3g})"
        )
    lines.append("")
    lines.append(
        "== terms.md reading 6: K_c's conditioning floor lies below the hand-over window"
    )
    for key, cells in s04["results"].items():
        for c in cells:
            r6[f"{key} {c['tol']:.0e}"] = {
                "x_cond": c["x_cond"],
                "holds": c["cond_floor_below_window"],
            }
            xc = "none down to x = 1" if c["x_cond"] is None else f"{c['x_cond']:.4g}"
            lines.append(
                f"   {key} tol {c['tol']:.0e}: x_cond = {xc} -> {'holds' if c['cond_floor_below_window'] else 'does not hold'}"
            )
    readings["5_Kc_exact_at_handover"] = r5
    readings["6_Kc_cond_floor_below_window"] = r6

    # ---------------- §3 tables (markdown) ----------------
    for sector in ep.SECTORS:
        md.append(f"### {sector}: readings 1–3 at x = 400, 19, 5")
        md.append("")
        md.append(
            "| $w$ | arm | start | $x_s$ | tol | "
            + " | ".join(
                f"$e_\\omega$ ({x:g}) | dlnM ({x:g}) | $E$ ({x:g})" for x in TABLE_X
            )
            + " | admixture | $\\delta_s$ | steps/cycle | floor |"
        )
        md.append("|" + "---|" * (5 + 3 * len(TABLE_X) + 4))
        for label, _w in ep.W_CASES:
            key = f"{sector} w={label}"
            r = s02["results"][key]
            pts = {p["x"]: p for p in r["points"]}
            ph = r["phase_error_from_1e3"]
            for arm in ("Lz", "Lx"):
                cols = []
                for x in TABLE_X:
                    p = pts.get(x)
                    cols += [
                        fmt(p[f"{arm}_omega"]) if p else "—",
                        fmt(p[f"{arm}_dlnM"]) if p else "—",
                        fmt(ph[arm][str(x)]["E"]) if str(x) in ph[arm] else "—",
                    ]
                md.append(
                    f"| {label} | $L_{arm[1]}$ | — | $10^3$ (phase) | — | "
                    + " | ".join(cols)
                    + " | — | — | — | — |"
                )
            for st in ("Lz", "Lx"):
                for xs in XS_ORDER:
                    for t in tols:
                        c = by[(key, st, xs, t)]
                        rd = {q["x_nominal"]: q for q in c["readings"]}
                        cols = []
                        for x in TABLE_X:
                            q = rd.get(x)
                            cols += [
                                fmt(q["e_omega"]) if q else "—",
                                fmt(q["e_dlnM"]) if q else "—",
                                fmt(q["E"]) if q else "—",
                            ]
                        fl = (
                            c["floor_note"]
                            if (c["floor"] is None or c["floor_note"])
                            else f"{c['floor']:.4g}"
                        )
                        a = "n/a" if c["admixture"] is None else f"{c['admixture']:.2e}"
                        md.append(
                            f"| {label} | $K$ | $L_{st[1]}$ | {xs} | {t:.0e} | "
                            + " | ".join(cols)
                            + f" | {a} | {c['delta_s']:.2e} | {c['cost']['steps_per_cycle']:.3g} | {fl} |"
                        )
            for c in s04["results"][key]:
                rd = {q["x_nominal"]: q for q in c["readings"]}
                cols = []
                for x in TABLE_X:
                    q = rd.get(x)
                    cols += [
                        fmt(q["e_omega"]) if q else "—",
                        fmt(q["e_dlnM"]) if q else "—",
                        fmt(q["E"]) if q else "—",
                    ]
                fl = (
                    c["floor_note"]
                    if (c["floor"] is None or c["floor_note"])
                    else f"{c['floor']:.4g}"
                )
                a = "n/a" if c["admixture"] is None else f"{c['admixture']:.2e}"
                md.append(
                    f"| {label} | $K_c$ | — | x_prod | {c['tol']:.0e} | "
                    + " | ".join(cols)
                    + f" | {a} | — | — | {fl} |"
                )
        md.append("")

    # cost
    md.append(
        "### Cost against production's residual table, same span ($x_s$ to its bottom node)"
    )
    md.append("")
    md.append(
        "| sector, $w$ | $x_s$ | residual: evals, ms | $L_x$ residual / residual (wall) | "
        "$K$ ($L_z$ start) steps, RHS evals, wall/residual at 1e-10 · 1e-11 | "
        "$K$ ($L_x$ start) at 1e-10 · 1e-11 |"
    )
    md.append("|---|---|---|---|---|---|")
    for key in keys:
        for xs in XS_ORDER:
            c0 = by[(key, "Lz", xs, tols[0])]
            rc = c0["residual_cost"]
            lx = c0["Lx_residual_cost"]
            cell = []
            for st in ("Lz", "Lx"):
                parts = []
                for t in tols:
                    c = by[(key, st, xs, t)]
                    b = c["cost"]["to_x_bottom"]
                    parts.append(
                        f"{b['steps']}, {b['nfev']}, {c['ratio_wall_to_residual']:.3g}×"
                    )
                cell.append(" · ".join(parts))
            md.append(
                f"| {key} | {xs} | {rc['integrand_evaluations']}, {1e3 * rc['wall_seconds_best']:.3g} | "
                f"{lx['wall_seconds_best'] / rc['wall_seconds_best']:.3g}× | {cell[0]} | {cell[1]} |"
            )
    md.append("")
    md.append(
        "### $K_c$: intervals, Newton steps, conditioning and cost (one solve from $x_{\\rm prod}$ to $x = 1$)"
    )
    md.append("")
    md.append(
        "| sector, $w$ | tol | intervals (accepted) | accepted down to $x$ | Newton steps (accepted intervals) | "
        "max join mismatch | largest cond, accepted · $2\\omega L$ there | $x_{\\rm cond}$ | "
        "fixed point converged | $Q$ evals | wall/residual($x_{\\rm prod}$) |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, cells in s04["results"].items():
        for c in cells:
            acc = [v for v in c["per_interval"] if v["accepted"]]
            big = max(acc, key=lambda v: v["cond"])
            fp = sum(
                1
                for v in c["per_interval"]
                if v["fixed_point"]["outcome"] == "converged"
            )
            xl = c["x_lowest_accepted_run"]
            xc = "none" if c["x_cond"] is None else f"{c['x_cond']:.4g}"
            md.append(
                f"| {key} | {c['tol']:.0e} | {c['intervals']} ({c['intervals_accepted']}) | {xl:.4g} | "
                f"{sum(v['newton_steps'] for v in acc)} ({', '.join(str(v['newton_steps']) for v in acc)}) | "
                f"{c['max_join_mismatch_accepted']:.1e} | {big['cond']:.3g} · {big['two_omega_L']:.3g} | {xc} | "
                f"{fp}/{len(c['per_interval'])} | {c['q_evaluations']} | {c['ratio_wall_to_residual']:.3g}× |"
            )
    md.append("")

    # side by side: where the tolerances differ by more than the tighter one's band
    lines.append("")
    lines.append(
        "== both tolerances side by side: readings that differ by more than the tighter band (10 x 1e-11)"
    )
    nflag = 0
    for key in keys:
        for st in ("Lz", "Lx"):
            for xs in XS_ORDER:
                a, b = by[(key, st, xs, tols[0])], by[(key, st, xs, tols[1])]
                ra = {q["x_nominal"]: q for q in a["readings"]}
                rb = {q["x_nominal"]: q for q in b["readings"]}
                for x in ep.READ_X:
                    if x not in ra:
                        continue
                    for f in ("e_omega", "e_dlnM", "E"):
                        d = abs(ra[x][f] - rb[x][f])
                        if d > band[tols[1]]:
                            nflag += 1
                            lines.append(
                                f"   K {key} start {st} x_s {xs} x={x:g} {f}: {ra[x][f]:+.3e} vs {rb[x][f]:+.3e}"
                            )
    for key, cells in s04["results"].items():
        ra = {q["x_nominal"]: q for q in cells[0]["readings"]}
        rb = {q["x_nominal"]: q for q in cells[1]["readings"]}
        for x in ep.READ_X:
            for f in ("e_omega", "e_dlnM", "E"):
                d = abs(ra[x][f] - rb[x][f])
                if not d <= band[tols[1]]:
                    nflag += 1
                    lines.append(
                        f"   K_c {key} x={x:g} {f}: {ra[x][f]:+.3e} vs {rb[x][f]:+.3e}"
                    )
    lines.append(f"   {nflag} flagged")
    ep.write_json("s06_readings.json", {"readings": readings}, SCRIPT)
    ep.write_text("s06_readings.txt", lines, SCRIPT)
    ep.write_text("s06_tables.md", md, SCRIPT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
