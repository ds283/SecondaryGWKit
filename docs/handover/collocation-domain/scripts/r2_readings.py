"""
Prompt 17, Part 2's readings and tables, from out/p2_backgrounds.json (terms.md §3.2 and §4
readings 3-5, and §5's cost). Writes out/r2_readings.txt and out/r2_tables.md. Computes nothing
new: it reads the JSON.

A reading whose point lies in an interval that was not accepted, or whose phase R runs through
one, is counted as "solve failed": it does not hold, and it enters no maximum.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/r2_readings.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cd_common as cd  # noqa: E402

SCRIPT = Path(__file__).resolve()
BAND = 10.0
PHASE_TARGET = 1.0e-9
MATERIAL = 1.0e-6
NEGLIGIBLE = 1.0e-8
MODELS = ("LambdaCDM", "QCD")
SECTORS = ("T", "G")
ZTOPS = ("e3", "e2")
SOLVES24 = ("24:1e-10", "24:1e-11")
PAIR_TOL = "24:1e-10 vs 24:1e-11"
PAIR_DEG = "32:1e-11 vs 24:1e-11"


def e(v):
    return f"{v:.2e}"


def mx(vals):
    """The largest of the values that are numbers; nan when there are none."""
    vals = [v for v in vals if v == v]
    return max(vals) if vals else float("nan")


def table_safe(line):
    """A table row with every '|' inside $...$ written as \\vert, so that the row keeps its columns."""
    if not line.startswith("|"):
        return line
    parts = line.split("$")
    return "$".join(
        p.replace("|", "\\vert ") if i % 2 else p for i, p in enumerate(parts)
    )


def rng(v, f="{:.3g}"):
    return f"{f.format(min(v))}–{f.format(max(v))} ({f.format(float(np.median(v)))})"


def main():
    prov = cd.launch_provenance(SCRIPT)
    src = cd.OUT / "p2_backgrounds.json"
    data = json.loads(src.read_text())
    prov["input"] = {"p2_backgrounds.json": cd.sha256_of(src)}
    res = data["results"]
    facts = data["facts"]
    lines = [
        f"input p2_backgrounds.json sha256 {prov['input']['p2_backgrounds.json']}",
        "",
    ]
    md = []

    def cells(model, sector=None, zt=None):
        return [
            c
            for c in res
            if c["model"] == model
            and (sector is None or c["sector"] == sector)
            and (zt is None or c["z_top"] == zt)
        ]

    def fx(c):
        return facts[c["model"]][f"{c['k_inv_Mpc']:.6e}"]

    # ---------------------------------------------------------------- hand-over facts
    md.append("### Hand-over facts, per model and $k$")
    md.append("")
    md.append(
        "$T$'s stop is `numeric_with_phase_cut`'s own (run without Ray, as `main.py` sets it up); $G$'s is estimated one "
        "cycle below $z_{e3}$, at $x_G = x_G(e^3) + 2\\pi$. $w$ is `wBackground`, $c_s^2$ is `wPerturbations`; on both "
        "models they are equal at every stop."
    )
    md.append("")
    md.append(
        "| model | $k$ /Mpc | $z_{e3}$ | $x_T(e^3)$ | $x_G(e^3)$ | $x_T(e^4)$ | $x_T(e^6)$ | $T$ stop $z$ | $x_T$ | $x_G$ | $c_s^2$ | $1-3c_s^2$ | $G$ stop $z$ | $x_G$ | $w$ | $1-3w$ |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    weq = 0.0
    for m in MODELS:
        for ks, f in facts[m].items():
            ts, gs = f["T_stop"], f["G_stop"]
            weq = max(weq, abs(ts["wP"] - ts["wB"]))
            md.append(
                f"| {m} | {float(ks):.4e} | {f['z_e']['e3']:.4e} | {f['x_T']['e3']:.4f} | {f['x_G']['e3']:.4f} | "
                f"{f['x_T']['e4']:.3f} | {f['x_T']['e6']:.2f} | {ts['z']:.4e} | {ts['x_T']:.4f} | {ts['x_G']:.4f} | "
                f"{ts['wP']:.7f} | {ts['1-3wP']:+.3e} | {gs['z']:.4e} | {gs['x_G']:.4f} | {gs['wB']:.7f} | {gs['1-3wB']:+.3e} |"
            )
    md.append("")
    md.append(
        "### Hand-over facts on QCD, per $k$, with the break points' e-folds inside the horizon"
    )
    md.append("")
    md.append(
        "| $k$ /Mpc | $T$ stop $z$ | $x_T$ | $x_G$ | $1-3c_s^2$ | $G$ stop $z$ | $x_G$ | $1-3w$ | e-folds inside at the break points |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    for ks, f in facts["QCD"].items():
        t, g = f["T_stop"], f["G_stop"]
        bp = " ".join(f"{b['efolds_subh']:+.2f}" for b in f["bp_efolds"])
        md.append(
            f"| {float(ks):.3e} | {t['z']:.4e} | {t['x_T']:.4f} | {t['x_G']:.4f} | {t['1-3wP']:+.3e} | "
            f"{g['z']:.4e} | {g['x_G']:.4f} | {g['1-3wB']:+.3e} | {bp} |"
        )
    md.append("")
    lines.append(
        f"HAND-OVER FACTS (ranges over k); max |c_s^2 - w| at T's stop {weq:.1e}"
    )
    for m in MODELS:
        F = list(facts[m].values())
        for lab, get in (
            ("x_T(e3)", lambda f: f["x_T"]["e3"]),
            ("x_G(e3)", lambda f: f["x_G"]["e3"]),
            ("T stop x_T", lambda f: f["T_stop"]["x_T"]),
            ("T stop x_G", lambda f: f["T_stop"]["x_G"]),
            ("T stop 1-3c_s^2", lambda f: f["T_stop"]["1-3wP"]),
            ("T stop 1-3w", lambda f: f["T_stop"]["1-3wB"]),
            ("G stop x_G", lambda f: f["G_stop"]["x_G"]),
            ("G stop 1-3w", lambda f: f["G_stop"]["1-3wB"]),
        ):
            v = [get(f) for f in F]
            lines.append(f"  {m} {lab}: {min(v):.6g} .. {max(v):.6g}")
        bp = {}
        for ks, f in facts[m].items():
            for b in f["bp_efolds"]:
                bp.setdefault(f"{b['z']:.4g}", []).append((float(ks), b["efolds_subh"]))
        for z, rows in bp.items():
            lines.append(
                f"  {m} break point z={z}: ln(k/aH) from {rows[0][1]:+.3f} (k={rows[0][0]:.3e}) to "
                f"{rows[-1][1]:+.3f} (k={rows[-1][0]:.3e})"
            )

    # ---------------------------------------------------------------- failures
    lines.append("")
    lines.append(
        "SOLVES WITH INTERVALS NOT ACCEPTED: model k sector z_top solve: count, x range; x(z_top); break points' x "
        "inside the domain; 2(x_bp - x_top) for the nearest"
    )
    md.append("### Solves with intervals not accepted (every degree and tolerance)")
    md.append("")
    md.append(
        "$x$ is the sector's own ($x_T$ or $x_G$). The top segment runs from $x(z_{\\rm top})$ to the nearest break point; "
        "its phase span is about $2(x_{\\rm bp} - x_{\\rm top})$."
    )
    md.append("")
    md.append(
        "| model | sector | $z_{\\rm top}$ | solve | $k$ with failures | of | failed $x$, lowest–highest | stop's interval failed at |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    fail_rows = []
    for m in MODELS:
        for s in SECTORS:
            for zt in ZTOPS:
                cs = cells(m, s, zt)
                for sk in cs[0]["solves"]:
                    fk = [c for c in cs if c["solves"][sk]["summary"]["failed_x"]]
                    if not fk:
                        md.append(
                            f"| {m} | {s} | {zt} | {sk} | 0 | {len(cs)} | — | — |"
                        )
                        continue
                    lo = min(
                        b for c in fk for a, b in c["solves"][sk]["summary"]["failed_x"]
                    )
                    hi = max(
                        a for c in fk for a, b in c["solves"][sk]["summary"]["failed_x"]
                    )
                    sf = [
                        c["k_inv_Mpc"]
                        for c in fk
                        if c["solves"][sk]["reads"]["stop"]["failed"]
                    ]
                    md.append(
                        f"| {m} | {s} | {zt} | {sk} | {len(fk)} | {len(cs)} | {lo:.4g}–{hi:.4g} | "
                        f"{len(sf)} $k$ |"
                    )
                    for c in fk:
                        f = fx(c)
                        xt = (f["x_T"] if s == "T" else f["x_G"])[zt]
                        fl = c["solves"][sk]["summary"]["failed_x"]
                        bpx = sorted(j["x"] for j in c["solves"][sk]["jumps"])
                        near = (
                            f"{2 * (bpx[0] - xt):.3g}" if bpx and bpx[0] > xt else "—"
                        )
                        fail_rows.append(
                            f"  {m} k={c['k_inv_Mpc']:.4e} {s} {zt} {sk}: {len(fl)} intervals, x "
                            f"{min(b for a, b in fl):.4g}..{max(a for a, b in fl):.4g}; x_top {xt:.4g}; bp x "
                            f"{', '.join(f'{v:.4g}' for v in bpx) or 'none'}; 2(x_bp-x_top) {near}; stop failed "
                            f"{c['solves'][sk]['reads']['stop']['failed']}"
                        )
    lines.extend(fail_rows)
    lines.append(f"  total {len(fail_rows)} solves")
    md.append("")

    # ---------------------------------------------------------------- self-convergence
    lines.append("")
    lines.append(
        "SELF-CONVERGENCE: worst over k and points read from accepted intervals, per (model, sector, z_top) and pair; "
        "readings lost to a failed solve counted"
    )
    md.append(
        "### Self-convergence: worst over every $k$ and reading point read from accepted intervals"
    )
    md.append("")
    md.append(
        "| model | sector | $z_{\\rm top}$ | pair | $\\alpha$ rel | `dlnM_dz` | $R$ from the stop (rad) | $R$ at $z=0.1$ (rad) | readings failed ($\\alpha$ / $R$) |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for s in SECTORS:
            for zt in ZTOPS:
                cs = cells(m, s, zt)
                for pn in cs[0]["selfconv"]:
                    rows = [r for c in cs for r in c["selfconv"][pn].values()]
                    a = mx(abs(r["alpha"]) for r in rows if not r["failed"])
                    d = mx(abs(r["dlnM"]) for r in rows if not r["failed"])
                    R = mx(abs(r["R_from_stop"]) for r in rows if not r["R_failed"])
                    R0 = mx(
                        abs(c["selfconv"][pn]["z=0.1"]["R_from_stop"])
                        for c in cs
                        if not c["selfconv"][pn]["z=0.1"]["R_failed"]
                    )
                    nf = sum(r["failed"] for r in rows)
                    nR = sum(r["R_failed"] for r in rows)
                    lines.append(
                        f"  {m} {s} z_top={zt} {pn}: alpha {e(a)} dlnM {e(d)} R {e(R)} R(z=0.1) {e(R0)}; "
                        f"failed {nf}/{nR} of {len(rows)}"
                    )
                    md.append(
                        f"| {m} | {s} | {zt} | {pn} | {e(a)} | {e(d)} | {e(R)} | {e(R0)} | {nf} / {nR} of {len(rows)} |"
                    )
    md.append("")

    # ---------------------------------------------------------------- reading 3
    lines.append("")
    lines.append(
        "READING 3: the phase does not accumulate: |R(z_stop)-R(0.1)| differs <= 1e-9 rad between tolerances (deg 24) and "
        "between degrees (tol 1e-11)"
    )
    md.append(
        "### Reading 3: the phase at $z = 0.1$, between tolerances and between degrees"
    )
    md.append("")
    md.append(
        "| model | $z_{\\rm top}$ | sector | $k$ holding | beyond $10^{-9}$ | solve failed | worst, tolerances (deg 24) | worst, degrees (1e-11) |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    r3_all = True
    for m in MODELS:
        for zt in ZTOPS:
            for s in SECTORS:
                cs = cells(m, s, zt)
                hold = beyond = failed = 0
                tl, dg = [], []
                for c in cs:
                    a = c["selfconv"][PAIR_TOL]["z=0.1"]
                    b = c["selfconv"][PAIR_DEG]["z=0.1"]
                    if a["R_failed"] or b["R_failed"]:
                        failed += 1
                        continue
                    tl.append(abs(a["R_from_stop"]))
                    dg.append(abs(b["R_from_stop"]))
                    if tl[-1] <= PHASE_TARGET and dg[-1] <= PHASE_TARGET:
                        hold += 1
                    else:
                        beyond += 1
                r3_all &= hold == len(cs)
                lines.append(
                    f"  {m} z_top={zt} {s}: holds at {hold}/{len(cs)} k; beyond {beyond}; solve failed {failed}; "
                    f"worst tol {e(mx(tl))}, worst degree {e(mx(dg))}"
                )
                md.append(
                    f"| {m} | {zt} | {s} | {hold}/{len(cs)} | {beyond} | {failed} | {e(mx(tl))} | {e(mx(dg))} |"
                )
    lines.append(f"  READING 3 holds everywhere: {r3_all}")
    md.append("")

    # ---------------------------------------------------------------- independent check
    lines.append("")
    lines.append(
        "INDEPENDENT CHECK (LambdaCDM, L_x at x >= 1e3; R from the anchor x = 1e4; tol 1e-11, degree 24)"
    )
    md.append(
        "### Independent check on LambdaCDM: $K_c$ against $L_x$ at $x \\ge 10^3$ (degree 24, `tol` 1e-11)"
    )
    md.append("")
    md.append(
        "| sector | $z_{\\rm top}$ | worst $\\alpha$ rel | worst $|R - L_x|$ from $x=10^4$ (rad) | its range over $k$ | $L_x$'s own phase error, radiation | $L_x$ quadrature 16 vs 32 |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for s in SECTORS:
        for zt in ZTOPS:
            cs = cells("LambdaCDM", s, zt)
            a = max(
                abs(r["alpha_Kc_vs_Lx"]) for c in cs for r in c["independent_check"]
            )
            Rs = [
                r["R_Kc_minus_Lx_from_1e4"]
                for c in cs
                for r in c["independent_check"]
                if "R_Kc_minus_Lx_from_1e4" in r
            ]
            q = max(
                abs(r["Lx_quadrature_16_vs_32"])
                for c in cs
                for r in c["independent_check"]
                if "Lx_quadrature_16_vs_32" in r
            )
            own = "5.0e-13 ($0.5/x_a^3$)" if s == "T" else "0 (exact in radiation)"
            lines.append(
                f"  {s} z_top={zt}: alpha {e(a)}; R-L_x from 1e4 in [{min(Rs):+.3e}, {max(Rs):+.3e}]; quadrature {q:.1e}"
            )
            md.append(
                f"| {s} | {zt} | {e(a)} | {max(abs(v) for v in Rs):.2e} | {min(Rs):+.3e} … {max(Rs):+.3e} | {own} | {q:.1e} |"
            )
    md.append("")
    md.append(
        "On QCD no independent check whose own error is stated is available, and none is used (terms.md §3.2)."
    )
    md.append("")

    # ---------------------------------------------------------------- phase budget
    lines.append("")
    lines.append(
        "PHASE BUDGET: sum of int alpha_lead |dy| dt from the stop's interval to z=0.1, against the observed |R| "
        "self-convergence at z=0.1 (deg 24, tolerance pair); cells whose R path holds a failed interval left out"
    )
    md.append(
        "### Phase budget against the observed phase (degree 24; ranges over $k$ whose path from the stop is accepted)"
    )
    md.append("")
    md.append(
        "| model | sector | $z_{\\rm top}$ | $k$ | budget at 1e-10 | budget at 1e-11 | observed $|R|$ at $z=0.1$, tolerances | smallest budget / observed |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for s in SECTORS:
            for zt in ZTOPS:
                cs = [
                    c
                    for c in cells(m, s, zt)
                    if not c["selfconv"][PAIR_TOL]["z=0.1"]["R_failed"]
                ]
                b1 = [c["solves"]["24:1e-10"]["budget"] for c in cs]
                b2 = [c["solves"]["24:1e-11"]["budget"] for c in cs]
                ob = [abs(c["selfconv"][PAIR_TOL]["z=0.1"]["R_from_stop"]) for c in cs]
                rat = [min(x, y) / o for x, y, o in zip(b1, b2, ob) if o > 0]
                rs = f"{min(rat):.3g}" if rat else "— (observed 0 at every $k$)"
                lines.append(
                    f"  {m} {s} z_top={zt}: {len(cs)} k; budget 1e-10 {min(b1):.2e}..{max(b1):.2e}, 1e-11 "
                    f"{min(b2):.2e}..{max(b2):.2e}; observed {min(ob):.2e}..{max(ob):.2e}; smallest ratio "
                    f"{rs} ({len(rat)} k with observed > 0)"
                )
                md.append(
                    f"| {m} | {s} | {zt} | {len(cs)} | {min(b1):.2e}–{max(b1):.2e} | {min(b2):.2e}–{max(b2):.2e} | "
                    f"{min(ob):.2e}–{max(ob):.2e} | {rs} |"
                )
    md.append("")

    # ---------------------------------------------------------------- the repair (reading 5)
    lines.append("")
    lines.append(
        "REPAIR (z_top = e3, degree 24): per (model, sector, k), at both tolerances; size = largest of |dR|, |M matched|, "
        "|dlnM| over the points read from accepted intervals"
    )
    md.append(
        "### The repair's size, per $k$ ($z_{\\rm top} = z_{e3}$, degree 24; `1e-10` / `1e-11`)"
    )
    md.append("")
    md.append(
        "Largest over the Part 2 points. $\\Delta R = R.\\text{delta} - \\rho.\\text{delta}$ from the stop; $M$ = "
        "$M_{K_c}/M_{\\rm prod}-1$, matched; `dlnM` the `dlnM_dz` difference; $\\Delta(\\delta\\Theta)$ the matched phase "
        "offset's change. \"failed\": the stop's interval was not accepted."
    )
    md.append("")
    md.append(
        "| model | sector | $k$ /Mpc | $|\\Delta R|$ max | $\\Delta R$ at $z=0.1$ | $|M|$ max | $|$`dlnM`$|$ max (at) | $\\Delta(\\delta\\Theta)$ | class |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    counts = {}
    worst = {}
    worst_clean = {}
    for m in MODELS:
        for s in SECTORS:
            for c in cells(m, s, "e3"):
                cols = []
                for tol in ("1e-10", "1e-11"):
                    rr = c["repair"][tol]
                    rp = rr["points"]
                    key = (m, s, tol)
                    counts.setdefault(key, {})
                    if rr["stop_failed"]:
                        counts[key]["solve failed"] = (
                            counts[key].get("solve failed", 0) + 1
                        )
                        lines.append(
                            f"  {m} {s} k={c['k_inv_Mpc']:.4e} tol={tol}: the stop's interval failed"
                        )
                        cols.append(None)
                        continue
                    dRs = {
                        n: r["R_delta_minus_rho_delta"]
                        for n, r in rp.items()
                        if not r["R_failed"]
                    }
                    ok = {n: r for n, r in rp.items() if not r["failed"]}
                    dR = mx(abs(v) for v in dRs.values())
                    Mm = mx(abs(r["M_ratio_matched"]) for r in ok.values())
                    dl_at = max(ok, key=lambda n: abs(ok[n]["dlnM_diff"]))
                    dl = abs(ok[dl_at]["dlnM_diff"])
                    size = max(v for v in (dR, Mm, dl) if v == v)
                    nRf = sum(r["R_failed"] for r in rp.values())
                    k = (
                        "material"
                        if size >= MATERIAL
                        else ("negligible" if size <= NEGLIGIBLE else "below TLG")
                    )
                    nfp = len(rp) - len(ok)
                    counts[key][k] = counts[key].get(k, 0) + 1
                    if nRf:
                        counts[key]["R lost"] = counts[key].get("R lost", 0) + 1
                    w = worst.setdefault(key, {"dR": 0.0, "M": 0.0, "dlnM": 0.0})
                    w["dR"] = max(w["dR"], dR) if dR == dR else w["dR"]
                    w["M"] = max(w["M"], Mm)
                    z01 = dRs.get("z=0.1", float("nan"))
                    if not c["solves"][f"24:{tol}"]["summary"]["failed_x"]:
                        wc = worst_clean.setdefault(
                            key, {"n": 0, "dR": [], "z01": [], "M": [], "dlnM": []}
                        )
                        wc["n"] += 1
                        wc["dR"].append(dR)
                        wc["z01"].append(z01)
                        wc["M"].append(Mm)
                        wc["dlnM"].append(dl)
                    w["dlnM"] = max(w["dlnM"], dl)
                    lines.append(
                        f"  {m} {s} k={c['k_inv_Mpc']:.4e} tol={tol}: |dR| {e(dR)} (z=0.1 {z01:+.3e}) |M| {e(Mm)} "
                        f"|dlnM| {e(dl)} at {dl_at}; dTheta {rr['delta_theta_change']:+.3e}; B ratio {rr['B_ratio']:+.3e}; "
                        f"size {e(size)} -> {k}"
                        + (f"; {nfp} point(s) failed" if nfp else "")
                        + (f"; R lost at {nRf} point(s)" if nRf else "")
                    )
                    cols.append(
                        (dR, z01, Mm, dl, dl_at, rr["delta_theta_change"], size, k)
                    )

                def cell(i, f):
                    return " / ".join(
                        "failed" if col is None else f(col[i]) for col in cols
                    )

                md.append(
                    f"| {m} | {s} | {c['k_inv_Mpc']:.3e} | {cell(0, e)} | {cell(1, lambda v: f'{v:+.2e}')} | "
                    f"{cell(2, e)} | "
                    + " / ".join(
                        "failed" if col is None else f"{e(col[3])} ({col[4]})"
                        for col in cols
                    )
                    + f" | {cell(5, lambda v: f'{v:+.2e}')} | {cell(7, str)} |"
                )
    md.append("")
    lines.append("")
    lines.append("READING 5: the repair is material — counts per (model, sector, tol)")
    md.append("### Reading 5: the repair's class, counted over $k$")
    md.append("")
    md.append(
        "| model | sector | tol | material | below `TLG` | negligible | stop's interval failed | classified with $R$ lost at a point | worst $|\\Delta R|$ | worst $|M|$ | worst `dlnM` |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, s, tol), cnt in counts.items():
        w = worst.get(
            (m, s, tol), {"dR": float("nan"), "M": float("nan"), "dlnM": float("nan")}
        )
        lines.append(
            f"  {m} {s} tol={tol}: material {cnt.get('material', 0)}, below TLG {cnt.get('below TLG', 0)}, "
            f"negligible {cnt.get('negligible', 0)}, solve failed {cnt.get('solve failed', 0)}, R lost at a point in "
            f"{cnt.get('R lost', 0)}; worst dR {e(w['dR'])} "
            f"M {e(w['M'])} dlnM {e(w['dlnM'])}"
        )
        md.append(
            f"| {m} | {s} | {tol} | {cnt.get('material', 0)} | {cnt.get('below TLG', 0)} | {cnt.get('negligible', 0)} | "
            f"{cnt.get('solve failed', 0)} | {cnt.get('R lost', 0)} | {e(w['dR'])} | {e(w['M'])} | {e(w['dlnM'])} |"
        )
    md.append("")
    lines.append("")
    lines.append(
        "REPAIR OVER SOLVES WITH NO FAILED INTERVAL (z_top = e3, degree 24): ranges over k of |dR| max, dR at z=0.1, "
        "|M| max, |dlnM| max"
    )
    md.append(
        "### The repair's size over the solves with no interval failed ($z_{\\rm top} = z_{e3}$, degree 24; range over $k$)"
    )
    md.append("")
    md.append(
        "| model | sector | tol | $k$ | $|\\Delta R|$ max | $\\Delta R$ at $z = 0.1$ | $|M|$ max | $|$`dlnM`$|$ max |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for (m, s, tol), wc in worst_clean.items():
        lines.append(
            f"  {m} {s} tol={tol}: {wc['n']} k; |dR| {min(wc['dR']):.2e}..{max(wc['dR']):.2e}; dR(z=0.1) "
            f"{min(wc['z01']):+.2e}..{max(wc['z01']):+.2e}; |M| {min(wc['M']):.2e}..{max(wc['M']):.2e}; |dlnM| "
            f"{min(wc['dlnM']):.2e}..{max(wc['dlnM']):.2e}"
        )
        md.append(
            f"| {m} | {s} | {tol} | {wc['n']} | {min(wc['dR']):.2e}–{max(wc['dR']):.2e} | "
            f"{min(wc['z01']):+.2e} … {max(wc['z01']):+.2e} | {min(wc['M']):.2e}–{max(wc['M']):.2e} | "
            f"{min(wc['dlnM']):.2e}–{max(wc['dlnM']):.2e} |"
        )
    md.append("")

    # ---------------------------------------------------------------- break points (reading 4)
    lines.append("")
    lines.append(
        "READING 4: break points need no re-matching: every |alpha jump| <= B (QCD, deg 24, both tol, both z_top, both "
        "sectors); a jump with either side in a failed interval is counted apart"
    )
    md.append(
        "### Break points on QCD: the jumps in $\\alpha$ and $\\alpha'$ (degree 24; both $z_{\\rm top}$; jumps read from accepted intervals)"
    )
    md.append("")
    md.append(
        "| sector | break point $z$ | tol | jumps | within $B$ | beyond $B$ | a side failed | $\\alpha$ jump range | $|\\alpha'$ jump$|$ max |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    n_all = n_ok = n_fail = 0
    for s in SECTORS:
        cs = cells("QCD", s)
        bpz = sorted(
            {round(j["z"], 6) for c in cs for j in c["solves"]["24:1e-10"]["jumps"]}
        )
        for bz in bpz:
            for sk in SOLVES24:
                B = BAND * float(sk.split(":")[1])
                js = [
                    j
                    for c in cs
                    for j in c["solves"][sk]["jumps"]
                    if round(j["z"], 6) == bz
                ]
                good = [j for j in js if not j["failed"]]
                aj = [j["alpha_jump"] for j in good]
                dj = [abs(j["dalpha_jump"]) for j in good]
                within = sum(abs(v) <= B for v in aj)
                n_all += len(js)
                n_ok += within
                n_fail += len(js) - len(good)
                ar = f"{min(aj):+.3e} … {max(aj):+.3e}" if aj else "—"
                lines.append(
                    f"  {s} bp z={bz:.4e} {sk}: {len(js)} jumps; within B {within}; beyond {len(good) - within}; side failed "
                    f"{len(js) - len(good)}; alpha jump {ar}; |alpha'| jump max {mx(dj):.3e}"
                )
                md.append(
                    f"| {s} | {bz:.4e} | {sk.split(':')[1]} | {len(js)} | {within} | {len(good) - within} | "
                    f"{len(js) - len(good)} | {ar} | {mx(dj):.3e} |"
                )
    lines.append(
        f"  READING 4 holds: {n_ok == n_all} ({n_ok} of {n_all} jumps within B; {n_fail} with a side failed)"
    )
    md.append("")

    qc = data["q_continuity"]
    for m, q in qc.items():
        md.append(
            f"### $Q$'s continuity at the largest $\\alpha$ jump: {m}, $k$ = {q['k_inv_Mpc']:.4e}/Mpc, sector "
            f"{q['sector']}, $z$ = {q['z']:.6g} (jump {q['largest_alpha_jump']:.3e})"
        )
        md.append("")
        md.append(
            "One-sided extrapolations to $u_b$ from $u_b \\pm h$, $u = \\ln(1+z)$; each jump relative to the larger "
            "one-sided value. Value: $2F(u_b\\pm h) - F(u_b\\pm 2h)$; slope and curvature: one-sided first and second differences."
        )
        md.append("")
        md.append(
            "| $h$ | leading: value | slope | curvature | correction: value | slope | curvature |"
        )
        md.append("|---|---|---|---|---|---|---|")
        for r in q["rows"]:
            L, C = r["leading"], r["correction"]
            md.append(
                f"| {r['h']:.0e} | {L['value_jump_rel']:+.3e} | {L['slope_jump_rel']:+.3e} | {L['curv_jump_rel']:+.3e} | "
                f"{C['value_jump_rel']:+.3e} | {C['slope_jump_rel']:+.3e} | {C['curv_jump_rel']:+.3e} |"
            )
        md.append("")
        lines.append(
            f"Q CONTINUITY {m} (k={q['k_inv_Mpc']:.4e}, {q['sector']}, z={q['z']:.6g}, jump {q['largest_alpha_jump']:.3e}): "
            + "; ".join(
                f"h={r['h']:.0e} leading value {r['leading']['value_jump_rel']:+.3e} correction "
                f"{r['correction']['value_jump_rel']:+.3e}"
                for r in q["rows"]
            )
        )

    # ---------------------------------------------------------------- cost
    lines.append("")
    lines.append(
        "COST: K_c (degree 24) against production's cached_phase_residual, same (model, k, sector); wall best of three"
    )
    md.append(
        "### Cost: $K_c$ (degree 24) as a ratio to production's `cached_phase_residual` (ranges over $k$; median in brackets)"
    )
    md.append("")
    md.append(
        "| model | sector | $z_{\\rm top}$ | tol | $k$ with no failed interval | intervals | Newton / interval (max) | $Q$ evals | wall (ms) | production wall (ms) | production evals | wall ratio | evals ratio |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for s in SECTORS:
            for zt in ZTOPS:
                for sk in SOLVES24:
                    cs = [
                        c
                        for c in cells(m, s, zt)
                        if not c["solves"][sk]["summary"]["failed_x"]
                    ]
                    nall = len(cells(m, s, zt))
                    S = [c["solves"][sk]["summary"] for c in cs]
                    P = [c["production_rho_cost"] for c in cs]
                    iv = [x["intervals"] for x in S]
                    nmax = max(max(x["newton_per_interval"]) for x in S)
                    qe = [x["q_evaluations"] for x in S]
                    wl = [x["wall_best"] * 1e3 for x in S]
                    pw = [p["wall_best"] * 1e3 for p in P]
                    pe = [p["integrand_evaluations"] for p in P]
                    wr = [a / b for a, b in zip(wl, pw)]
                    er = [a / b for a, b in zip(qe, pe)]
                    lines.append(
                        f"  {m} {s} z_top={zt} {sk}: {len(cs)}/{nall} k; intervals {rng(iv)} newton/interval max {nmax} "
                        f"Q evals {rng(qe)} wall ms {rng(wl)} prod ms {rng(pw)} prod evals {rng(pe)} wall ratio {rng(wr)} "
                        f"evals ratio {rng(er)}"
                    )
                    md.append(
                        f"| {m} | {s} | {zt} | {sk.split(':')[1]} | {len(cs)}/{nall} | {rng(iv)} | {nmax} | {rng(qe)} | "
                        f"{rng(wl)} | {rng(pw)} | {rng(pe)} | {rng(wr)} | {rng(er)} |"
                    )
    md.append("")

    cd.write_text("r2_readings.txt", lines, prov)
    (cd.OUT / "r2_tables.md").write_text(
        "\n".join(
            [
                "# Part 2 tables",
                "",
                f"Written by `scripts/r2_readings.py` (sha256 `{prov['script_sha256']}`) from `p2_backgrounds.json` "
                f"(sha256 `{prov['input']['p2_backgrounds.json']}`).",
                "",
            ]
            + [table_safe(line) for line in md]
        )
        + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
