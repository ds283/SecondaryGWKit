"""
Prompt 19: the readings of terms.md §3 and §4, from Parts 1-4's JSON outputs, as they came out.
Nothing is computed here but counts, maxima and ratios of recorded numbers.

    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p5_readings.py [--part 1 2 3 4]

Writes out/p5_readings_part{N}.txt for each part read. No Ray, no store, no lock.
"""

import argparse
import json
import math
import sys
from math import log1p
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(SCRIPT, imports=())

REF = "24:1e-11:1e-11"
BAR = 10.0
MATERIAL, NEGLIGIBLE = 1.0e-6, 1.0e-8
PHASE_TARGET = 1.0e-9
BAND_REF = 1.0e-10
MIN_CYCLES = 1.0


def load(pattern):
    out = []
    for f in sorted(bc.OUT.glob(pattern)):
        out.append(json.loads(f.read_text()))
    return out


def p18_cells():
    cells = {}
    for f in sorted(bc.P18_OUT.glob("p2_hybrid_shard*of8.json")):
        for c in json.loads(f.read_text())["cells"]:
            cells[
                (c["model"], round(c["k_inv_Mpc"], -0), c["sector"], c["junction"]["n"])
            ] = c
    return cells


def p18_per_k():
    per = {}
    for f in sorted(bc.P18_OUT.glob("p2_hybrid_shard*of8.json")):
        for model, d in json.loads(f.read_text())["per_k"].items():
            for kk, rec in d.items():
                per[(model, round(float(kk), -0))] = rec
    return per


def f(v, fm=".2e"):
    return "—" if v is None else format(v, fm)


def mx(vals):
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


# ------------------------------------------------------------------------------------------
# Part 1
# ------------------------------------------------------------------------------------------


def part1(out):
    js = load("p1_treatments_shard*of*.json")
    cells = [c for j in js for c in j["cells"]]
    census = [c for j in js for c in j["census"]]
    p18 = p18_cells()
    out.append(
        f"Part 1: {len(cells)} affected cells (QCD, a point in K's band), census of {len(census)} cells"
    )
    # census
    for sec in ("T", "G"):
        for n in (4, 5, 6):
            cs = [c for c in census if c["sector"] == sec and c["n"] == n]
            band = [c for c in cs if c["band_z"]]
            kinds = {}
            for c in band:
                for kd in c["band_kind"]:
                    kinds[kd] = kinds.get(kd, 0) + 1
            kcw = [c for c in cs if c["kc_window_z"]]
            kinkw = [c for c in cs if "kink" in c["kc_window_kind"]]
            npts = {}
            for c in band:
                npts[len(c["band_z"])] = npts.get(len(c["band_z"]), 0) + 1
            out.append(
                f"census {sec} n={n}: {len(band)} of {len(cs)} k with a point in K's band (points per cell {dict(sorted(npts.items()))}; "
                f"by kind {kinds}); k range {f(min((c['k_inv_Mpc'] for c in band), default=None), '.4e')}..{f(max((c['k_inv_Mpc'] for c in band), default=None), '.4e')}; "
                f"{len(kcw)} with a point in K_c's part of the check window ({len(kinkw)} a kink); junction moved in {sum(1 for c in band if c['moved'])} of the band cells"
            )
    # reading 1: the check, per treatment, sector, n, at the reference setting
    for treat in ("R1", "R2", "R3"):
        for sec in ("T", "G"):
            for n in (4, 5, 6):
                cs = [c for c in cells if c["sector"] == sec and c["n"] == n]
                got = []
                for c in cs:
                    r = c["settings"][REF][treat]
                    ch = None if r is None else r["check"]
                    got.append((c, ch))
                read = [(c, ch) for c, ch in got if ch is not None]
                within = [
                    (c, ch)
                    for c, ch in read
                    if ch["prod"]["ratio"] is not None and ch["prod"]["ratio"] <= BAR
                ]
                within_t = [
                    (c, ch)
                    for c, ch in read
                    if ch["tight"]["ratio"] is not None and ch["tight"]["ratio"] <= BAR
                ]
                w = max(
                    read,
                    key=lambda t: t[1]["prod"]["ratio"] or 0.0,
                    default=(None, None),
                )
                wt = max(
                    read,
                    key=lambda t: t[1]["tight"]["ratio"] or 0.0,
                    default=(None, None),
                )
                out.append(
                    f"reading 1 {treat} {sec} n={n} ({REF}): within 10x own error at production level in {len(within)} of {len(cs)} cells "
                    f"({len(cs) - len(read)} not read); worst ratio {f(w[1] and w[1]['prod']['ratio'], '.3g')}"
                    + (
                        f" (worst |T_rep-T_num|/env {w[1]['prod']['worst']:.3e}, k={w[0]['k_inv_Mpc']:.4e})"
                        if w[0]
                        else ""
                    )
                    + f"; tight level within in {len(within_t)}, worst ratio {f(wt[1] and wt[1]['tight']['ratio'], '.3g')}"
                    + (f" (k={wt[0]['k_inv_Mpc']:.4e})" if wt[0] else "")
                )
    # every setting: counts within the bar
    for treat in ("R1", "R2", "R3"):
        tot = ok = 0
        worst = 0.0
        for c in cells:
            for sk, v in c["settings"].items():
                r = v[treat]
                if r is None or r["check"] is None:
                    continue
                tot += 1
                rr = r["check"]["prod"]["ratio"]
                if rr is not None and rr <= BAR:
                    ok += 1
                worst = max(worst, rr or 0.0)
        out.append(
            f"reading 1 {treat}, all eight settings: {ok} of {tot} (cell, setting) checks within 10x; worst ratio {worst:.3g}"
        )
    # Q2: the re-matched constants at the points in K's band, by kind; R1 against prompt 18's variant c
    for treat in ("R1", "R2"):
        for kind in ("discontinuity", "kink"):
            br_, dd_, aj_, hh_, pj_ = [], [], [], [], []
            for c in cells:
                r = c["settings"][REF][treat]
                if r is None or r["check"] is None:
                    continue
                kinds = {round(b["u"], 12): b["kind"] for b in c["band"]}
                for m in r["check"]["prod"]["rematches"]:
                    if kinds.get(round(m["u"], 12)) != kind:
                        continue
                    br_.append(m["B_ratio"] - m["H_jump_half"])
                    dd_.append(abs(m["delta_diff"]))
                    aj_.append(abs(m["alpha_jump"]))
                    hh_.append(abs(m["H_jump_half"]))
                    pj_.append(abs(m["p_over_2alpha_jump"]))
            if not br_:
                out.append(
                    f"Q2 {treat} at points of kind {kind} in K's band: none read"
                )
                continue
            out.append(
                f"Q2 {treat} at points of kind {kind} in K's band ({len(br_)} re-matches, {REF}): B'/B_equiv - 1 - 1/2 dH/H in "
                f"[{min(br_):+.2e}, {max(br_):+.2e}]; |1/2 dH/H| up to {max(hh_):.3e}; |delta' - phase above| up to {max(dd_):.2e} rad; "
                f"|alpha jump| up to {max(aj_):.2e}; |p/(2 alpha) jump| up to {max(pj_):.2e}"
            )
    # R1 against prompt 18's variant c at the same cells
    rows = []
    for c in cells:
        key = ("QCD", round(c["k_inv_Mpc"], -0), c["sector"], c["n"])
        q = p18.get(key)
        if q is None:
            continue
        vc = q["settings"].get(REF + ":c")
        if vc is None or not vc["tcheck"].get("prod"):
            continue
        r = c["settings"][REF]["R1"]
        if r is None or r["check"] is None:
            continue
        rows.append((c, vc["tcheck"]["prod"]["worst"], r["check"]["prod"]["worst"]))
    if rows:
        out.append(
            f"Q2 R1 vs prompt 18's variant c, same cells ({len(rows)}, {REF}, production level): p18 variant c worst in "
            f"[{min(r[1] for r in rows):.3e}, {max(r[1] for r in rows):.3e}]; R1 (re-matched) worst in [{min(r[2] for r in rows):.3e}, {max(r[2] for r in rows):.3e}]"
        )
    # reading 2: R2 available
    for sec in ("T", "G"):
        for n in (4, 5, 6):
            cs = [c for c in cells if c["sector"] == sec and c["n"] == n]
            av = [c for c in cs if c["R2_available"]]
            acc_all = [
                c for c in cs if all(v["failed"] == 0 for v in c["R2_upper"].values())
            ]
            spans = [
                c["R2_upper"]["24:1e-11"]["span_rad"]
                for c in cs
                if not c["R2_available"]
            ]
            fails = [c["R2_upper"]["24:1e-11"]["failed"] for c in cs]
            e1 = [c for c in cs if c["R2_upper_e1"]]
            e1_av = [
                c for c in e1 if all(v["available"] for v in c["R2_upper_e1"].values())
            ]
            out.append(
                f"reading 2 R2 {sec} n={n}: available in {len(av)} of {len(cs)} cells; every interval accepted at all four K_c settings in {len(acc_all)}; "
                f"spans of the unavailable {f(min(spans, default=None), '.1f')}..{f(max(spans, default=None), '.1f')} rad; failed intervals at (24, 1e-11) "
                f"{min(fails, default=0)}..{max(fails, default=0)}; with the top at z_e1, available in {len(e1_av)} of {len(e1)}"
            )
    # per-setting upper K_c acceptance
    for sk in ("24:1e-10", "24:1e-11", "32:1e-10", "32:1e-11"):
        acc = sum(1 for c in cells if c["R2_upper"][sk]["failed"] == 0)
        st = sum(
            1
            for c in cells
            if c["R2_upper"][sk]["failed"] == 0 and c["R2_upper"][sk]["strict"]["holds"]
        )
        out.append(
            f"reading 2 R2 upper K_c at {sk}: every interval accepted in {acc} of {len(cells)} cells; and strict test held in {st}"
        )
    # reading 3: the ripple
    # every fit, and the fits over at least MIN_CYCLES cycles (a shorter window is degenerate:
    # terms.md §3.1 reading 3)
    for treat, kind, mincyc in [
        (t, kd, mc)
        for t in ("R1", "R2")
        for kd in ("discontinuity", "kink")
        for mc in (0.0, MIN_CYCLES)
    ]:
        if True:
            ys, ms, mo, dy, pr, cyc = [], [], [], [], [], []
            for c in cells:
                if (
                    c["band"][0]["kind"] != kind
                ):  # the kind of u_low (the lowest point in the band)
                    continue
                r = c["settings"][REF][treat]
                rp = None if r is None else r["ripple"]
                if rp is None or (rp.get("cycles") or 0.0) < mincyc:
                    continue
                ys.append(rp.get("y"))
                ms.append(rp.get("dlnM"))
                mo.append(rp.get("dlnM_over_omega"))
                dy.append(rp.get("diff_y"))
                pr.append(rp.get("predicted"))
                cyc.append(rp.get("cycles"))
            ys_ = [v for v in ys if v is not None]
            if not ys_:
                out.append(
                    f"reading 3 ripple {treat} above a {kind} (u_low; windows of >= {mincyc:g} cycles): none fitted"
                )
                continue
            out.append(
                f"reading 3 ripple {treat} above a {kind} (u_low; {REF}; windows of >= {mincyc:g} cycles; {len(ys_)} cells fitted): y (alpha's relative ripple) "
                f"{min(ys_):.2e}..{max(ys_):.2e}; M's half of it; dlnM/scale up to {f(mx(ms))}; dlnM/omega up to {f(mx(mo))}; "
                f"vs R2's alpha {f(min((v for v in dy if v is not None), default=None))}..{f(mx(dy))}; predicted from the jump "
                f"{f(min((v for v in pr if v is not None), default=None))}..{f(mx(pr))}; window cycles {f(min((v for v in cyc if v is not None), default=None), '.3g')}..{f(mx(cyc), '.3g')}"
            )
    # reading 4: self-convergence over the eight settings, against the reference setting
    for treat in ("R1", "R2", "R3"):
        dw, db, dd, dy = 0.0, 0.0, 0.0, 0.0
        for c in cells:
            ref = c["settings"][REF][treat]
            if ref is None or ref["check"] is None:
                continue
            for sk, v in c["settings"].items():
                r = v[treat]
                if r is None or r["check"] is None:
                    continue
                dw = max(
                    dw, abs(r["check"]["prod"]["worst"] - ref["check"]["prod"]["worst"])
                )
                for m1, m0 in zip(
                    r["check"]["prod"]["rematches"], ref["check"]["prod"]["rematches"]
                ):
                    if "B_ratio" in m1 and "B_ratio" in m0:
                        db = max(db, abs(m1["B_ratio"] - m0["B_ratio"]))
                        dd = max(dd, abs(m1["delta_diff"] - m0["delta_diff"]))
                if (
                    r["ripple"]
                    and ref["ripple"]
                    and r["ripple"].get("y") is not None
                    and ref["ripple"].get("y") is not None
                    and (ref["ripple"].get("cycles") or 0.0) >= MIN_CYCLES
                ):
                    dy = max(dy, abs(r["ripple"]["y"] - ref["ripple"]["y"]))
        out.append(
            f"reading 4 self-convergence {treat} (largest difference from {REF} over the eight settings): check worst {dw:.2e}, "
            f"re-matched B ratio {db:.2e}, delta {dd:.2e} rad, ripple y (windows of >= {MIN_CYCLES:g} cycle) {dy:.2e}"
        )
    # reading 5: cost, against prompt 18's same cell and setting
    for sec in ("T", "G"):
        rq1, rq2, rkc, rw1 = [], [], [], []
        for c in cells:
            if c["sector"] != sec:
                continue
            q = p18.get(("QCD", round(c["k_inv_Mpc"], -0), sec, c["n"]))
            if q is None:
                continue
            v18 = q["settings"][REF]
            v = c["settings"][REF]
            if v["R1"]["K"] and v18["K"]["q_evals"]:
                rq1.append(v["R1"]["K"]["q_evals"] / v18["K"]["q_evals"])
                rw1.append(v["R1"]["K"]["wall"] / v18["K"]["wall"])
            if v["R2"] and v["R2"]["K"] and v["R2"]["upper"] and v18["K"]["q_evals"]:
                rq2.append(
                    (v["R2"]["K"]["q_evals"] + v["R2"]["upper"]["q_evals"])
                    / v18["K"]["q_evals"]
                )
            rkc.append(v["kc"]["q_evals"] / v18["kc"]["q_evals"])
        out.append(
            f"reading 5 cost {sec} ({REF}, ratios to prompt 18's same cell): R1's K Q evaluations {f(min(rq1, default=None), '.3g')}..{f(max(rq1, default=None), '.3g')} "
            f"(wall {f(min(rw1, default=None), '.3g')}..{f(max(rw1, default=None), '.3g')}); R2's K + upper K_c Q {f(min(rq2, default=None), '.3g')}..{f(max(rq2, default=None), '.3g')}; "
            f"K_c below the junction Q {f(min(rkc, default=None), '.3g')}..{f(max(rkc, default=None), '.3g')}"
        )
    # R3: the numerical side
    for sec in ("T", "G"):
        cs = [c for c in cells if c["sector"] == sec]
        d = [c for c in cs if c["R3"]]
        nd = [c for c in cs if not c["R3"]]
        err = [c for c in cs if c.get("R3_error")]
        if d:
            out.append(
                f"R3 {sec}: defined in {len(d)} of {len(cs)} cells ({len(nd) - len(err)} with the point below z_e6, {len(err)} failed); "
                f"phase per source-grid interval at the moved stop {min(c['R3']['dx_interval_new'] or 0 for c in d):.3f}..{max(c['R3']['dx_interval_new'] or 0 for c in d):.3f} rad "
                f"(today's {min(c['R3']['dx_interval_today'] or 0 for c in d):.3f}..{max(c['R3']['dx_interval_today'] or 0 for c in d):.3f}); extra samples "
                f"{min(c['R3']['extra_samples'] for c in d)}..{max(c['R3']['extra_samples'] for c in d)}; moved stop below the junction in "
                f"{sum(1 for c in d if c['R3']['stop_below_junction'])}"
            )
        else:
            out.append(f"R3 {sec}: defined in none of {len(cs)} cells")
    # per cell, compact
    out.append(
        "per cell (reference setting): k sector n | u_low kind | R1 ratio | R2 ratio | R3 ratio | R2 available | ripple y R1"
    )
    for c in sorted(cells, key=lambda c: (c["sector"], c["n"], c["k_inv_Mpc"])):
        v = c["settings"][REF]

        def rat(t):
            r = v[t]
            return (
                None
                if (r is None or r["check"] is None)
                else r["check"]["prod"]["ratio"]
            )

        rp = v["R1"]["ripple"]
        out.append(
            f"  k={c['k_inv_Mpc']:.4e} {c['sector']} n={c['n']} | z={c['band'][0]['z']:.4e} {c['band'][0]['kind']} ({len(c['band'])} in band) | "
            f"{f(rat('R1'), '.3g')} | {f(rat('R2'), '.3g')} | {f(rat('R3'), '.3g')} | {c['R2_available']} | {f(rp and rp.get('y'))}"
        )


# ------------------------------------------------------------------------------------------
# Part 2
# ------------------------------------------------------------------------------------------


def part2(out):
    js = load("p2_levin_shard*of*.json")
    cells = [c for j in js for c in j["cells"]]
    out.append(f"Part 2: {len(cells)} cells")
    cn = [c for c in cells if c["costs_nothing"]]
    out.append(
        f"reading 3 (ripple costs Levin nothing): {len(cn)} of {len(cells)} cells"
    )
    for lab in ("R1", "R1_knots", "R2", "R2_knots", "baseline"):
        rs = [c[lab] for c in cells if c.get(lab)]
        if not rs:
            continue
        w = [r["levin"]["within"] for r in rs]
        out.append(
            f"{lab}: {len(rs)} integrals; Levin within ref error + rtol|I| in {sum(w)}; |Levin-ref|/|ref| up to "
            f"{max(r['levin']['rel_error'] or 0 for r in rs):.2e}; ref's own error up to {max(r['ref']['error'] / abs(r['ref']['value']) if r['ref']['value'] else 0 for r in rs):.1e} relative; "
            f"regions {min(r['levin']['num_regions'] for r in rs)}..{max(r['levin']['num_regions'] for r in rs)}; f-evals "
            f"{min(r['levin']['f_evals'] for r in rs)}..{max(r['levin']['f_evals'] for r in rs)}; cycles {min(r['ref']['cycles'] for r in rs):.3g}..{max(r['ref']['cycles'] for r in rs):.3g}"
        )
    rr = [c["R1_over_baseline"] for c in cells]
    if rr:
        out.append(
            f"R1 / baseline: regions {min(r['num_regions'] for r in rr):.2f}..{max(r['num_regions'] for r in rr):.2f}, "
            f"subregion solves {min(r['evaluations'] for r in rr):.2f}..{max(r['evaluations'] for r in rr):.2f}, f-evals {min(r['f_evals'] for r in rr):.2f}..{max(r['f_evals'] for r in rr):.2f}"
        )
    r2 = [c for c in cells if c.get("R2")]
    if r2:
        rat = [c["R1"]["levin"]["f_evals"] / c["R2"]["levin"]["f_evals"] for c in r2]
        out.append(
            f"R1 / R2 f-evals where R2's upper K_c has no failed interval ({len(r2)} cells): {min(rat):.2f}..{max(rat):.2f}"
        )
    for kind in ("discontinuity", "kink"):
        cs = [c for c in cells if c["u_low_kind"] == kind]
        r1 = [c["R1_over_baseline"]["f_evals"] for c in cs]
        out.append(
            f"by kind of u_low, {kind}: costs nothing in {sum(1 for c in cs if c['costs_nothing'])} of {len(cs)}; R1/baseline f-evals "
            f"{min(r1, default=0):.2f}..{max(r1, default=0):.2f} (median {sorted(r1)[len(r1) // 2] if r1 else 0:.2f})"
        )
        r2 = [c for c in cs if c.get("R2")]
        if r2:
            q = [
                c["R2"]["levin"]["f_evals"] / c["baseline"]["levin"]["f_evals"]
                for c in r2
            ]
            q1 = [
                c["R1"]["levin"]["f_evals"] / c["baseline"]["levin"]["f_evals"]
                for c in r2
            ]
            out.append(
                f"   where R2 was read ({len(r2)} cells): R2/baseline f-evals {min(q):.2f}..{max(q):.2f} (median {sorted(q)[len(q) // 2]:.2f}); "
                f"R1/baseline in the same cells {min(q1):.2f}..{max(q1):.2f} (median {sorted(q1)[len(q1) // 2]:.2f}); within factor 2: R2 {sum(1 for v in q if v <= 2)}, R1 {sum(1 for v in q1 if v <= 2)}"
            )
    inside = [c for c in cells if c["inside_z"]]
    out.append(f"cells whose window holds a declared point inside: {len(inside)}")
    for c in sorted(cells, key=lambda c: (c["sector"], c["n"], c["k_inv_Mpc"])):
        r1, b = c["R1"]["levin"], c["baseline"]["levin"]
        out.append(
            f"  k={c['k_inv_Mpc']:.4e} {c['sector']} n={c['n']} u_low z={c['u_low_z']:.4e} ({c['u_low_kind']}) cycles {c['R1']['ref']['cycles']:.3g}: "
            f"R1 rel err {f(r1['rel_error'])} regions {r1['num_regions']} f {r1['f_evals']} | baseline rel err {f(b['rel_error'])} regions {b['num_regions']} f {b['f_evals']} | "
            f"R2 {'—' if not c.get('R2') else f(c['R2']['levin']['rel_error']) + ' regions ' + str(c['R2']['levin']['num_regions']) + ' f ' + str(c['R2']['levin']['f_evals'])}"
            f" | costs nothing {c['costs_nothing']}"
        )


# ------------------------------------------------------------------------------------------
# Part 3
# ------------------------------------------------------------------------------------------


def part3(out):
    js = load("p3_option_d_shard*of*.json")
    cells = [c for j in js for c in j["cells"]]
    per_k = {}
    for j in js:
        for model, d in j["per_k"].items():
            for kk, rec in d.items():
                per_k[(model, round(float(kk), -0))] = rec
    p18k = p18_per_k()
    out.append(
        f"Part 3: {len(cells)} cells; treatment in K's band {js[0]['treatment'] if js else '—'}"
    )
    # the fourth control
    for model in ("LambdaCDM", "QCD"):
        cs = [c for c in cells if c["model"] == model]
        h = [c for c in cs if c["control"]["holds"]]
        nocross = [c for c in cs if not c["crossed_u"]]
        hn = [c for c in nocross if c["control"]["holds"]]
        out.append(
            f"control 4 {model}: {len(h)} of {len(cs)} cells identical to prompt 18's lines for both settings, to the last printed digit; "
            f"of the {len(nocross)} where K crosses no point, {len(hn)}"
        )
        bad = [c for c in cs if not c["control"]["holds"] and not c["crossed_u"]]
        for c in bad[:5]:
            out.append(
                f"   differs: {c['control']['key']}: {c['control']['first_difference']}"
            )
    # reading 1
    for sk in ("24:1e-11:1e-11", "32:1e-10:1e-10"):
        for model in ("LambdaCDM", "QCD"):
            for sec in ("T", "G"):
                for n in (4, 5, 6):
                    cs = [
                        c
                        for c in cells
                        if c["model"] == model
                        and c["sector"] == sec
                        and c["junction"]["n"] == n
                    ]
                    rd = [c for c in cs if c["p19"].get(sk)]
                    ok = [
                        c
                        for c in rd
                        if (c["p19"][sk]["check"]["prod"]["ratio"] or 0) <= BAR
                    ]
                    w = max(
                        rd,
                        key=lambda c: c["p19"][sk]["check"]["prod"]["ratio"] or 0,
                        default=None,
                    )
                    out.append(
                        f"reading 1 {sk} {model} {sec} n={n}: within 10x in {len(ok)} of {len(cs)} ({len(cs) - len(rd)} not solved); worst ratio "
                        f"{f(w and w['p19'][sk]['check']['prod']['ratio'], '.3g')}"
                        + (f" (k={w['k_inv_Mpc']:.4e})" if w else "")
                    )
    # reading 2: across junction depths, at the reference setting
    for model in ("LambdaCDM", "QCD"):
        for sec in ("T", "G"):
            byk = {}
            for c in cells:
                if c["model"] == model and c["sector"] == sec:
                    byk.setdefault(round(c["k_inv_Mpc"], -0), {})[
                        c["junction"]["n"]
                    ] = c
            wa = wm = 0.0
            wr = {}
            wre = {}
            nk = 0
            for kk, d in byk.items():
                vs = [d[n] for n in (4, 5, 6) if n in d and d[n]["p19"].get(REF)]
                if len(vs) < 3:
                    continue
                nk += 1
                st = [v["settings"][REF]["reads"]["stop"] for v in vs]
                if any(s is None for s in st):
                    continue
                a = [s["alpha"] for s in st]
                m = [s["dlnM"] / s["dlnM_scale"] for s in st]
                wa = max(wa, (max(a) - min(a)) / min(a))
                wm = max(wm, max(m) - min(m))
                names = set.intersection(*[set(v["p19"][REF]["R_eff"]) for v in vs]) - {
                    "stop",
                    "junction",
                }
                for nm in names:
                    r = [v["p19"][REF]["R_eff"][nm]["R_from_stop"] for v in vs]
                    re_ = [v["p19"][REF]["R_eff"][nm]["R_eff_from_stop"] for v in vs]
                    lab = nm if not nm.startswith("bp") else nm
                    if max(r) - min(r) > wr.get(lab, (0.0, None))[0]:
                        wr[lab] = (max(r) - min(r), kk)
                    if max(re_) - min(re_) > wre.get(lab, (0.0, None))[0]:
                        wre[lab] = (max(re_) - min(re_), kk)
            out.append(
                f"reading 2 across n {model} {sec} ({REF}; {nk} k solved at n=4,5,6): alpha at stop {wa:.2e}; dlnM/scale at stop {wm:.2e}; "
                + "; ".join(
                    f"{nm}: R {wr[nm][0]:.2e} (k={wr[nm][1]:.4e}) R_eff {wre.get(nm, (0.0, None))[0]:.2e}"
                    for nm in sorted(wr)
                )
            )
    # reading 2, split: k whose points in K's band are the same at n = 4, 5, 6, and k where they differ
    for model in ("LambdaCDM", "QCD"):
        for sec in ("T", "G"):
            byk = {}
            for c in cells:
                if c["model"] == model and c["sector"] == sec:
                    byk.setdefault(round(c["k_inv_Mpc"], -0), {})[
                        c["junction"]["n"]
                    ] = c
            for same_wanted in (True, False):
                nk, wa, wr, wre, worst_k, wt, wb = 0, 0.0, 0.0, 0.0, None, 0.0, 0.0
                for kk, d in byk.items():
                    vs = [d[n] for n in (4, 5, 6) if n in d and d[n]["p19"].get(REF)]
                    if len(vs) < 3:
                        continue
                    same = (
                        len(set(tuple(round(u, 9) for u in v["band_u"]) for v in vs))
                        == 1
                    )
                    if same != same_wanted:
                        continue
                    nk += 1
                    a = [v["settings"][REF]["reads"]["stop"]["alpha"] for v in vs]
                    r = [v["p19"][REF]["R_eff"]["z=0.1"]["R_from_stop"] for v in vs]
                    re_ = [
                        v["p19"][REF]["R_eff"]["z=0.1"]["R_eff_from_stop"] for v in vs
                    ]
                    # the representation's whole phase from the stop: R_eff plus the stop's own
                    # matched delta (reduced against the first depth's, mod 2 pi)
                    tot = [
                        x + v["p19"][REF]["check"]["prod"]["delta"]
                        for x, v in zip(re_, vs)
                    ]
                    tot = [
                        tot[0] + ((x - tot[0] + math.pi) % (2.0 * math.pi) - math.pi)
                        for x in tot
                    ]
                    bs = [v["p19"][REF]["check"]["prod"]["B"] for v in vs]
                    wt = max(wt, max(tot) - min(tot))
                    wb = max(wb, (max(bs) - min(bs)) / min(bs))
                    wa = max(wa, (max(a) - min(a)) / min(a))
                    if max(r) - min(r) > wr:
                        wr, worst_k = max(r) - min(r), kk
                    wre = max(wre, max(re_) - min(re_))
                lab = (
                    "the same points in K's band at n=4,5,6"
                    if same_wanted
                    else "a point in K's band at some n only"
                )
                out.append(
                    f"reading 2 split {model} {sec}, {lab}: {nk} k; alpha at stop {wa:.2e}; R to z=0.1 {wr:.2e}"
                    + (f" (k={worst_k:.4e})" if worst_k else "")
                    + f"; R_eff {wre:.2e}; R_eff + the stop's matched delta {wt:.2e}; the stop's matched B {wb:.2e}"
                )
    # reading 3: re-matched constants below the junction
    for sec in ("T", "G"):
        for kind_disc in (True, False):
            vals, dds = [], []
            for c in cells:
                if c["model"] != "QCD" or c["sector"] != sec or not c["p19"].get(REF):
                    continue
                t_j = c["junction"]["t_j"]
                disc_u = set(
                    round(u, 12)
                    for u, kd in zip(c["band_u"], c["band_kind"])
                    if kd == "discontinuity"
                )
                for m in c["p19"][REF]["rematches"]:
                    if m["u"] > t_j:
                        continue
                    isdisc = abs(m["H_jump_half"]) > 1.0e-9
                    if isdisc != kind_disc:
                        continue
                    vals.append(m["B_ratio"] - m["H_jump_half"])
                    dds.append(abs(m["delta_diff"]))
            lab = "discontinuity (|1/2 dH/H| > 1e-9)" if kind_disc else "kink"
            out.append(
                f"reading 3 re-match below the junction QCD {sec} at a {lab} ({len(vals)}): B'/B_equiv - 1 - 1/2 dH/H "
                f"{f(min(vals, default=None), '+.2e')}..{f(max(vals, default=None), '+.2e')}; |delta diff| up to {f(max(dds, default=None))}"
            )
    # reading 4: repair size
    for model in ("LambdaCDM", "QCD"):
        for sec in ("T", "G"):
            cs = [
                c
                for c in cells
                if c["model"] == model and c["sector"] == sec and c["repair"]
            ]
            for q in ("R_eff_delta_minus_rho_delta", "M_ratio_rematched", "dlnM_diff"):
                vals = []
                for c in cs:
                    for nm, e in c["repair"]["points"].items():
                        if (
                            e is not None
                            and nm != "stop"
                            or (e is not None and q == "dlnM_diff")
                        ):
                            vals.append(abs(e[q]))
                mat = sum(1 for v in vals if v >= MATERIAL)
                neg = sum(1 for v in vals if v <= NEGLIGIBLE)
                out.append(
                    f"reading 4 repair {model} {sec} {q}: {len(vals)} readings; material (>=1e-6) {mat}, negligible (<=1e-8) {neg}, between {len(vals) - mat - neg}; largest {f(max(vals, default=None))}"
                )
    # reading 5: K_c spans a kink inside the check window
    kc = [c for c in cells if c["kink_in_window_u"]]
    out.append(
        f"reading 5 cells where K_c spans a kink inside the check window: {len(kc)}"
    )
    for c in kc:
        v = c["p19"].get(REF)
        out.append(
            f"   {c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} n={c['junction']['n']}: "
            + (
                "not solved"
                if not v
                else f"prod ratio {f(v['check']['prod']['ratio'], '.3g')} tight worst {v['check']['tight']['worst']:.2e} own {v['check']['tight']['num_error']:.2e} ratio {f(v['check']['tight']['ratio'], '.3g')}"
            )
        )
    # reading 6: cost against production's cached_phase_residual and prompt 18's clean K_c
    for model, sec, n_only in [
        (m, s_, n_)
        for m in ("LambdaCDM", "QCD")
        for s_ in ("T", "G")
        for n_ in (None, 4, 5, 6)
    ]:
        if True:
            rw, rq, rw3, rq3 = [], [], [], []
            for c in cells:
                if c["model"] != model or c["sector"] != sec:
                    continue
                if n_only is not None and c["junction"]["n"] != n_only:
                    continue
                v = c["settings"][REF]
                pk = per_k.get((model, round(c["k_inv_Mpc"], -0)))
                if pk is None:
                    continue
                prod = pk["production_rho_cost"][sec]
                tot_w = v["kc"]["wall"] + v["K"]["wall"]
                tot_q = v["kc"]["q_evals"] + v["K"]["q_evals"]
                rw.append(tot_w / prod["wall_best"])
                rq.append(tot_q / prod["integrand_evaluations"])
                k3 = p18k.get((model, round(c["k_inv_Mpc"], -0)))
                if k3 and k3["kc3"].get(sec):
                    c3 = k3["kc3"][sec]["24:1e-11"]
                    rw3.append(tot_w / c3["wall"])
                    rq3.append(tot_q / c3["q_evals"])
            out.append(
                f"reading 6 cost {model} {sec}{'' if n_only is None else f' n={n_only}'} ({REF}, K_c + K): wall / production {f(min(rw, default=None), '.3g')}..{f(max(rw, default=None), '.3g')} (median {f(median(rw), '.3g')}); "
                f"Q / production median {f(median(rq), '.3g')}; Q / clean K_c median {f(median(rq3), '.3g')}; "
                f"Q / production's integrand evaluations {f(min(rq, default=None), '.3g')}..{f(max(rq, default=None), '.3g')}; wall / prompt 18's clean K_c from z_e3 "
                f"{f(min(rw3, default=None), '.3g')}..{f(max(rw3, default=None), '.3g')}; Q / clean K_c {f(min(rq3, default=None), '.3g')}..{f(max(rq3, default=None), '.3g')}"
            )


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


# ------------------------------------------------------------------------------------------
# Part 4
# ------------------------------------------------------------------------------------------


def part4(out):
    js = load("p4_consumers_shard*of*.json")
    recs = []
    for j in js:
        for model, d in j["per_k"].items():
            for kk, rec in d.items():
                recs.append((model, float(kk), rec))
    recs.sort()
    out.append(f"Part 4: {len(recs)} (model, k)")
    # the discontinuities, as Part 1's census recorded them (QCD; read from the declaration there)
    disc = sorted(
        {
            round(z, -3)
            for j in load("p1_treatments_shard*of*.json")
            for c in j["census"]
            for z, kd in zip(c["band_z"], c["band_kind"])
            if kd == "discontinuity"
        }
    )
    for model in ("LambdaCDM", "QCD"):
        for sec, q in (("T", "T"), ("T", "dT"), ("G", None)):
            above, below, across = [], [], []
            for m, k, r in recs:
                if m != model or not r.get(sec):
                    continue
                for row in r[sec]["band"]:
                    v = row["d"][q] if q else row["d"]
                    if v is None:
                        continue
                    cut = [z for z in disc if row["z_lo"] < z < row["z_hi"]]
                    if cut:
                        across.append((v, k, row["dx"]))
                    elif any(row["z_lo"] >= z for z in disc):
                        above.append((v, k, row["dx"]))
                    else:
                        below.append((v, k, row["dx"]))
            parts = []
            for nm, rows in (
                ("above a discontinuity", above),
                ("holding one", across),
                ("below every one", below),
            ):
                if rows:
                    w = max(rows)
                    parts.append(
                        f"{nm}: {len(rows)} intervals, worst {w[0]:.2e} (k={w[1]:.4e}, interval phase {w[2]:.2f} rad); "
                        f"over 1e-6 in {sum(1 for v in rows if v[0] > 1e-6)}"
                    )
                else:
                    parts.append(f"{nm}: 0 intervals")
            out.append(
                f"(d) consumer by location, {model} {q or 'G'}: " + "; ".join(parts)
            )
    for model in ("LambdaCDM", "QCD"):
        for sec, q in (("T", "T"), ("T", "dT"), ("G", None)):
            n_below, tot = 0, 0
            for m, k, r in recs:
                if m != model or not r.get(sec):
                    continue
                w = r[sec]["worst"]
                dv = w["d"][q] if q else w["d"]
                tv = w["today"][q] if q else w["today"]
                tot += 1
                n_below += dv < tv
            out.append(
                f"(d) consumer below today's hand-over baseline, {model} {q or 'G'}: {n_below} of {tot} k"
            )
    for model in ("LambdaCDM", "QCD"):
        T = [(k, r["T"]) for m, k, r in recs if m == model and r.get("T")]
        for q in ("T", "dT"):
            dl = sum(
                1
                for _, t in T
                if t["worst"]["d"][q] is not None
                and t["worst"]["e5"][q] is not None
                and t["worst"]["d"][q] < t["worst"]["e5"][q]
            )
            out.append(
                f"reading 9 {model} {q}: (d) below the e5 hand-over at {dl} of {len(T)} k; worst e5 {f(mx(t['worst']['e5'][q] for _, t in T))}, "
                f"worst (d) consumer {f(mx(t['worst']['d'][q] for _, t in T))}, worst (d) exact {f(mx(t['worst']['d_exact'][q] for _, t in T))}, "
                f"worst today's baseline {f(mx(t['worst']['today'][q] for _, t in T))}"
            )
        if T:
            out.append(
                f"cost {model} T: extra T samples {min(t['extra_T_samples'] for _, t in T)}..{max(t['extra_T_samples'] for _, t in T)}; phase per interval at the e5 stop "
                f"{min(t['dx_interval_at_e5_stop'] for _, t in T):.3f}..{max(t['dx_interval_at_e5_stop'] for _, t in T):.3f} rad (today's {min(t['dx_interval_at_today_stop'] for _, t in T):.3f}..{max(t['dx_interval_at_today_stop'] for _, t in T):.3f})"
            )
        G = [(k, r["G"]) for m, k, r in recs if m == model and r.get("G")]
        if G:
            dl = sum(1 for _, g in G if g["worst"]["d"] < g["worst"]["e5"])
            out.append(
                f"reading 9 {model} G: (d) below the e5 hand-over at {dl} of {len(G)} k; worst e5 {f(mx(g['worst']['e5'] for _, g in G))}, worst (d) consumer "
                f"{f(mx(g['worst']['d'] for _, g in G))}, worst (d) exact {f(mx(g['worst']['d_exact'] for _, g in G))}, worst today's baseline {f(mx(g['worst']['today'] for _, g in G))}"
            )
            out.append(
                f"cost {model} G: extra numerical G solves below z_e4 {min(g['extra_G_solves_below_e4'] for _, g in G)}..{max(g['extra_G_solves_below_e4'] for _, g in G)} per (k, z_R); "
                f"band sources {min(g['band_source_nodes'] for _, g in G)}..{max(g['band_source_nodes'] for _, g in G)}; phase per interval at the band's bottom "
                f"{min(g['dx_interval_at_bottom'] for _, g in G):.3f}..{max(g['dx_interval_at_bottom'] for _, g in G):.3f} rad"
            )
        for k, t in T:
            g = next(
                (r["G"] for m, kk, r in recs if m == model and kk == k and r.get("G")),
                None,
            )
            w = t["worst"]
            out.append(
                f"  {model} k={k:.4e} T: e5 {f(w['e5']['T'])} (d) {f(w['d']['T'])} today {f(w['today']['T'])} | dT/dz: e5 {f(w['e5']['dT'])} (d) {f(w['d']['dT'])} today {f(w['today']['dT'])} | "
                f"dx at e5 stop {t['dx_interval_at_e5_stop']:.3f} +{t['extra_T_samples']} samples"
                + (
                    ""
                    if g is None
                    else f" || G: e5 {f(g['worst']['e5'])} (d) {f(g['worst']['d'])} today {f(g['worst']['today'])} dx bottom {g['dx_interval_at_bottom']:.3f} +{g['extra_G_solves_below_e4']} solves"
                )
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, nargs="*", default=[1, 2, 3, 4])
    args = ap.parse_args()
    for p in args.part:
        out = []
        {1: part1, 2: part2, 3: part3, 4: part4}[p](out)
        bc.write_text(f"p5_readings_part{p}.txt", out, PROV)
        print("\n".join(out))


if __name__ == "__main__":
    main()
