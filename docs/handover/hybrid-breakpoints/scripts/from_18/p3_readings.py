"""
Prompt 18: the readings of terms.md §4, and the tables of HYBRID-PHASE.md, from Part 1's and
Part 2's records. It computes nothing new from the models: it reads out/p1_standins.json, the Part 2
shards out/p2_hybrid_shard*of*.json (or out/p2_hybrid.json), prompt 17's
collocation-domain/out/p2_backgrounds.json (for its repair sizes), and writes
out/p3_readings.txt and out/p3_tables.md.

    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p3_readings.py
"""

import json
import sys
from math import hypot
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hp_common as hp  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = hp.launch_provenance(SCRIPT)

PHASE_TARGET = 1.0e-9
REF = "24:1e-11:1e-11"
REF_C = "24:1e-11:1e-11:c"
BASE = [hp.skey(s) for s in hp.SETTINGS]
MATERIAL, NEGLIGIBLE = 1.0e-6, 1.0e-8
NUM_BAR = 10.0
STEP_RATIO = 100.0


def band(sk):
    d, tc, tk = sk.split(":")[:3]
    return 10.0 * max(float(tc), float(tk))


def f(v, fmt=".2e"):
    return "—" if v is None else format(v, fmt)


def load_p2():
    shards = sorted(hp.OUT.glob("p2_hybrid_shard*of*.json"))
    files = shards or [hp.OUT / "p2_hybrid.json"]
    cells, per_k, provs = [], {}, []
    for p in files:
        d = json.loads(p.read_text())
        provs.append((p.name, d["provenance"]["script_sha256"], hp.sha256_of(p)))
        cells += d["cells"]
        for m, ks in d["per_k"].items():
            per_k.setdefault(m, {}).update(ks)
    cells.sort(
        key=lambda c: (c["model"], c["k_inv_Mpc"], c["sector"], c["junction"]["n"])
    )
    return cells, per_k, provs


def kkey(c):
    return f"{c['k_inv_Mpc']:.6e}"


# ------------------------------------------------------------------------------------------
# Part 1
# ------------------------------------------------------------------------------------------


def part1(out, md):
    d = json.loads((hp.OUT / "p1_standins.json").read_text())
    out.append(
        f"Part 1 record: p1_standins.json script sha256 {d['provenance']['script_sha256']}"
    )
    res = d["results"]
    md += ["## Part 1", ""]
    # reading 1
    md += [
        "### Reading 1: within B at the hand-over, x_j = x(e^5), degree 24",
        "",
        "| cell | setting | B | worst |e_alpha| | worst |e_dlnM| | worst/B | holds |",
        "|---|---|---|---|---|---|---|",
    ]
    r1_all, r1_worst = True, 0.0
    for key, r in res.items():
        for xl, c in r["cells"].items():
            for sk, v in c["settings"].items():
                ho = [v["rows"].get(f"e3+{i}/8") for i in range(9)]
                if any(h is None for h in ho):
                    wa = wm = float("inf")
                else:
                    wa = max(abs(h["e_alpha"]) for h in ho)
                    wm = max(abs(h["e_dlnM"]) for h in ho)
                B = band(sk)
                ratio = max(wa, wm) / B
                holds = ratio <= 1.0
                if xl == "e5" and sk.startswith("24:") and len(sk.split(":")) == 3:
                    r1_all &= holds
                    r1_worst = max(r1_worst, ratio)
                    md.append(
                        f"| {key} | {sk} | {B:.0e} | {wa:.2e} | {wm:.2e} | {ratio:.2e} | {holds} |"
                    )
    out.append(
        f"Reading 1 (Part 1, x_j = x(e5), degree 24, every w and sector): {'holds' if r1_all else 'does not hold'}; worst ratio to B {r1_worst:.3e}"
    )
    # the other x_j and degree 32, as statements
    md += ["", "### Every cell: worst hand-over error over B, and the rest", ""]
    md += [
        "| cell | x_j | setting | worst/B at hand-over | delta_j | admixture (s03 fit) | self-fit | max(delta_j,B) | E(e3->x_j) | E(e3->x_prod) | E(x_j->e3) | K steps | steps/cycle | strict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    r2_all, r2_worst, r2_n = True, 0.0, 0
    for key, r in res.items():
        for xl, c in r["cells"].items():
            for sk, v in c["settings"].items():
                ho = [v["rows"].get(f"e3+{i}/8") for i in range(9)]
                if any(h is None for h in ho):
                    worst = None
                else:
                    worst = max(
                        max(abs(h["e_alpha"]), abs(h["e_dlnM"])) for h in ho
                    ) / band(sk)
                dj = abs(v["delta_j"])
                lim = max(dj, band(sk))
                adm = v["admixture"]
                if xl == "e5" and sk.startswith("24:") and len(sk.split(":")) == 3:
                    r2_n += 1
                    if adm is None or adm > lim:
                        r2_all = False
                    if adm is not None:
                        r2_worst = max(r2_worst, adm / lim)
                ph = v["phase"]
                md.append(
                    f"| {key} | {xl} | {sk} | {f(worst)} | {dj:.1e} | {f(adm)} | {f(v['admixture_self'])} | {lim:.0e} | "
                    f"{f(ph['e3_to_xj'], '+.1e')} | {f(ph['e3_to_xprod'], '+.1e')} | {f(ph['xj_to_e3'], '+.1e')} | "
                    f"{v['K']['steps']} | {v['K']['steps_per_cycle']:.3g} | {v['kc']['strict']['holds']} |"
                )
    out.append(
        f"Reading 2 (Part 1 part, x_j = x(e5), degree 24): {'holds' if r2_all else 'does not hold'} in {r2_n} cells; worst admixture/max(delta_j,B) {r2_worst:.3e}"
    )
    # K's cost and the 100x test
    expl, capped, tested = 0, 0, 0
    ratios = []
    for key, r in res.items():
        for xl, c in r["cells"].items():
            S = c["settings"]
            for sk, v in S.items():
                if "capped" in v["K"]["status"]:
                    capped += 1
                parts = sk.split(":")
                if parts[2] == "1e-11":
                    lo = ":".join(parts[:2] + ["1e-10"] + parts[3:])
                    if lo in S:
                        tested += 1
                        rr = v["K"]["steps"] / S[lo]["K"]["steps"]
                        ratios.append(rr)
                        if rr > STEP_RATIO:
                            expl += 1
    out.append(
        f"Reading 7 (Part 1 part): {tested} pairs, {expl} over 100x, {capped} capped; steps ratio 1e-11/1e-10 from {min(ratios):.3g} to {max(ratios):.3g}"
    )
    # cost against K_c alone from x(e3) and the residual table
    md += [
        "",
        "### Part 1 cost, degree 24 (hybrid = K_c from x_j + K; ratios to K_c alone from x(e^3), and to prompt 16's residual table)",
        "",
        "| cell | x_j | setting | K_c wall (ms) | K wall (ms) | K Q evals | hybrid/K_c-alone wall | hybrid/K_c-alone Q | hybrid/residual wall | hybrid/residual Q |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, r in res.items():
        for xl, c in r["cells"].items():
            for sk, v in c["settings"].items():
                if not sk.startswith("24:"):
                    continue
                tc = sk.split(":")[1]
                al = r["kc_alone_e3"][f"24:{tc}"]
                co = v["cost"]
                md.append(
                    f"| {key} | {xl} | {sk} | {v['kc']['wall'] * 1e3:.2f} | {v['K']['wall'] * 1e3:.2f} | {v['K']['q_evals']} | "
                    f"{co['hybrid_wall'] / al['wall']:.3g} | {co['hybrid_q'] / al['q_evals']:.3g} | "
                    f"{co['hybrid_wall'] / co['residual_wall']:.3g} | {co['hybrid_q'] / co['residual_evals']:.3g} |"
                )
    md.append("")


# ------------------------------------------------------------------------------------------
# Part 2
# ------------------------------------------------------------------------------------------


def solved(v):
    return v["kc"]["failed"] == 0 and v["K"]["status"] == "ok"


def junction_tables(cells, out, md):
    md += ["## Part 2: the junctions", ""]
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                mv = [c for c in cs if c["junction"]["moved"]]
                mv100 = [c for c in cs if c["junction"]["moved_100"]]
                cross = [c for c in cs if c["crossed_u"]]
                out.append(
                    f"junctions n={n} {model} {sector}: {len(cs)} k; moved at 150 rad: {len(mv)}; at 100 rad: {len(mv100)}; K crosses a break point: {len(cross)}"
                )
                for c in mv:
                    J = c["junction"]
                    md.append(
                        f"- n={n} {model} {sector} k={c['k_inv_Mpc']:.4e}: z_en={J['z_en']:.4e} (x {J['x_en']:.1f}), first break point "
                        f"z={J['first_bp_below_z']:.4e} spans {J['top_span']:.2f} rad -> z_j={J['z_j']:.6e} (x {J['x_j']:.1f}); "
                        f"moved at 100 rad: {J['moved_100']}; next segment spans {f(J['top_span_after_move'], '.0f')} rad"
                    )
    md.append("")


def reading3(cells, out):
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                ok = [c for c in cs if all(solved(c["settings"][s]) for s in BASE)]
                bad = [c for c in cs if c not in ok]
                strict = [
                    c
                    for c in cs
                    if all(c["settings"][s]["kc"]["strict"]["holds"] for s in BASE)
                ]
                maxc = max(
                    (
                        c["settings"][s]["kc"]["strict"]["max_cond_accepted"] or 0.0
                        for c in cs
                        for s in BASE
                    ),
                    default=0.0,
                )
                out.append(
                    f"Reading 3 n={n} {model} {sector}: solved at all 8 settings {len(ok)}/{len(cs)}; stricter test holds at all 8 {len(strict)}/{len(cs)}; "
                    f"largest accepted cond {maxc:.2e}"
                    + (
                        "; not solved: "
                        + ", ".join(
                            f"k={c['k_inv_Mpc']:.4e} ("
                            + "; ".join(
                                f"{s}: Kc failed {c['settings'][s]['kc']['failed']}, K {c['settings'][s]['K']['status']}"
                                for s in BASE
                                if not solved(c["settings"][s])
                            )
                            + ")"
                            for c in bad
                        )
                        if bad
                        else ""
                    )
                )


def selfconv(c):
    """Largest difference of any base setting from the reference, per quantity."""
    S = c["settings"]
    ref = S[REF]["reads"]
    rs = ref["stop"]
    out = {"alpha": 0.0, "dlnM": 0.0, "R": {}, "R_0.1": 0.0, "all_solved": True}
    for s in BASE:
        v = S[s]
        if not solved(v):
            out["all_solved"] = False
            continue
        rd = v["reads"]
        st = rd["stop"]
        out["alpha"] = max(out["alpha"], abs(st["alpha"] / rs["alpha"] - 1.0))
        out["dlnM"] = max(
            out["dlnM"], abs(st["dlnM"] - rs["dlnM"]) / abs(rs["dlnM_scale"])
        )
        for nm in c["points"]:
            if not (nm.startswith("bp") or nm in ("z_eq", "z=0.1")):
                continue
            if rd.get(nm) is None or ref.get(nm) is None:
                continue
            dR = (st["R"] - rd[nm]["R"]) - (rs["R"] - ref[nm]["R"])
            out["R"][nm] = max(out["R"].get(nm, 0.0), abs(dR))
    out["R_0.1"] = out["R"].get("z=0.1", 0.0)
    return out


def reading4(cells, out, md):
    md += [
        "## Part 2: self-convergence over the eight settings (largest difference from (24, 1e-11, 1e-11))",
        "",
        "| model | sector | n | k solved at all 8 | worst alpha at stop | worst dlnM at stop | worst R(stop)-R(0.1) | R within 1e-9 | worst R at any point |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                scs = [(c, selfconv(c)) for c in cs]
                ok = [(c, s) for c, s in scs if s["all_solved"]]
                within = [(c, s) for c, s in ok if s["R_0.1"] <= PHASE_TARGET]
                wa = max((s["alpha"] for _, s in ok), default=None)
                wm = max((s["dlnM"] for _, s in ok), default=None)
                wr = max(ok, key=lambda cs_: cs_[1]["R_0.1"], default=(None, None))
                wany = max(
                    (max(s["R"].values(), default=0.0) for _, s in ok), default=None
                )
                md.append(
                    f"| {model} | {sector} | {n} | {len(ok)}/{len(cs)} | {f(wa)} | {f(wm)} | "
                    f"{f(wr[1]['R_0.1'] if wr[1] else None)}"
                    + (f" (k={wr[0]['k_inv_Mpc']:.3e})" if wr[0] else "")
                    + f" | {len(within)}/{len(ok)} | {f(wany)} |"
                )
                if n == 5:
                    out.append(
                        f"Reading 4 n=5 {model} {sector}: R(stop)-R(0.1) within 1e-9 rad over the 8 settings at {len(within)} of {len(ok)} k solved at all 8 "
                        f"({len(cs) - len(ok)} not solved at all 8); worst {f(wr[1]['R_0.1'] if wr[1] else None)}"
                        + (f" at k={wr[0]['k_inv_Mpc']:.4e}" if wr[0] else "")
                    )
    md.append("")
    # across n, at the reference setting
    md += [
        "### Across junction depths, at (24, 1e-11, 1e-11): largest |difference| between n = 4, 5, 6",
        "",
        "| model | sector | k compared | worst alpha at stop | worst R(stop)-R(0.1) | at k |",
        "|---|---|---|---|---|---|",
    ]
    for model in ("LambdaCDM", "QCD"):
        for sector in ("T", "G"):
            byk = {}
            for c in cells:
                if c["model"] == model and c["sector"] == sector:
                    byk.setdefault(kkey(c), {})[c["junction"]["n"]] = c
            wa, wr, kw, nk = 0.0, 0.0, None, 0
            for kk, d in byk.items():
                vs = [d[n]["settings"][REF] for n in (4, 5, 6) if n in d]
                if len(vs) < 3 or not all(solved(v) for v in vs):
                    continue
                nk += 1
                a = [v["reads"]["stop"]["alpha"] for v in vs]
                r = [v["reads"]["stop"]["R"] - v["reads"]["z=0.1"]["R"] for v in vs]
                wa = max(wa, (max(a) - min(a)) / min(a))
                if max(r) - min(r) > wr:
                    wr, kw = max(r) - min(r), kk
            md.append(
                f"| {model} | {sector} | {nk} | {wa:.2e} | {wr:.2e} | {kw or '—'} |"
            )
            out.append(
                f"across n {model} {sector}: {nk} k solved at n=4,5,6; worst alpha {wa:.2e}, worst R(stop)-R(0.1) {wr:.2e} rad (k={kw})"
            )
    md.append("")


def reading5(cells, per_k, out, md):
    md += [
        "## Part 2: against the clean K_c from z_e3 (hybrid (24,1e-11,1e-11) vs clean (24,1e-11))",
        "",
        "| model | sector | n | cells compared | eligible | worst alpha at stop | worst R | R within 1e-9 | alpha within 1e-10 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                elig, rows = 0, []
                for c in cs:
                    k3 = per_k[model][kkey(c)]["kc3"][sector]
                    if model == "QCD":
                        ok3 = all(
                            v["failed"] == 0
                            and v["max_cond_accepted"] is not None
                            and v["max_cond_accepted"] <= 1.0e4
                            for v in k3.values()
                        )
                    else:
                        ok3 = all(v["failed"] == 0 for v in k3.values())
                    v = c["settings"][REF]
                    if not ok3 or not solved(v):
                        continue
                    elig += 1
                    r3 = k3["24:1e-11"]["reads"]
                    rd = v["reads"]
                    da = abs(rd["stop"]["alpha"] / r3["stop"]["alpha"] - 1.0)
                    dR = 0.0
                    for nm, p3 in r3.items():
                        if nm == "stop" or rd.get(nm) is None:
                            continue
                        dR = max(
                            dR,
                            abs(
                                (rd["stop"]["R"] - rd[nm]["R"])
                                - (r3["stop"]["R"] - p3["R"])
                            ),
                        )
                    rows.append((c, da, dR))
                wa = max((r[1] for r in rows), default=None)
                wR = max((r[2] for r in rows), default=None)
                nR = sum(1 for r in rows if r[2] <= PHASE_TARGET)
                na = sum(1 for r in rows if r[1] <= 1.0e-10)
                md.append(
                    f"| {model} | {sector} | {n} | {len(rows)} | {elig}/{len(cs)} | {f(wa)} | {f(wR)} | {nR}/{len(rows)} | {na}/{len(rows)} |"
                )
                if n == 5:
                    worst = max(rows, key=lambda r: r[2], default=None)
                    out.append(
                        f"Reading 5 n=5 {model} {sector}: {len(rows)} cells eligible of {len(cs)}; R within 1e-9 at {nR}, alpha within 1e-10 at {na}; "
                        f"worst R {f(wR)}"
                        + (f" (k={worst[0]['k_inv_Mpc']:.4e})" if worst else "")
                        + f", worst alpha {f(wa)}"
                    )
    md.append("")


def lx_summary(cells, out):
    for sector in ("T", "G"):
        wa, wr = 0.0, 0.0
        n = 0
        for c in cells:
            if (
                c["model"] != "LambdaCDM"
                or c["sector"] != sector
                or not c.get("lx_check")
            ):
                continue
            n += 1
            for r in c["lx_check"]:
                wa = max(wa, abs(r["alpha_vs_Lx"]))
                if "R_vs_Lx_from_1e4" in r:
                    wr = max(wr, abs(r["R_vs_Lx_from_1e4"]))
        out.append(
            f"L_x check LambdaCDM {sector}: {n} cells; worst alpha vs L_x at x >= 1e3 {wa:.2e}; worst R vs L_x from x=1e4 {wr:.2e} rad"
        )


def reading6(cells, out, md):
    md += [
        "## Part 2: the numerical check (production tolerances; worst |rep - num|/envelope from the numerical stop to z_e6)",
        "",
        "| model | sector | n | k | K crosses bp | hybrid | variant c | numerical own error | hybrid/own | production's present | tight level: hybrid / own |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                holds, held, worst = 0, 0, (0.0, None)
                holds_c = 0
                prod_worst = 0.0
                for c in cs:
                    t = c["settings"][REF]["tcheck"].get("prod")
                    if t is None:
                        continue
                    held += 1
                    ratio = (
                        t["worst"] / t["num_error"]
                        if t["num_error"] > 0
                        else float("inf")
                    )
                    ok = t["worst"] <= NUM_BAR * t["num_error"]
                    holds += ok
                    prod_worst = max(prod_worst, t["production_worst"])
                    tc = c["settings"].get(REF_C, {}).get("tcheck", {}).get("prod")
                    okc = tc is not None and tc["worst"] <= NUM_BAR * tc["num_error"]
                    holds_c += okc if tc is not None else ok
                    if ratio > worst[0]:
                        worst = (ratio, c)
                    tt = c["settings"][REF]["tcheck"].get("tight")
                    if not ok or (tc is not None) or n == 5:
                        md.append(
                            f"| {model} | {sector} | {n} | {c['k_inv_Mpc']:.4e} | {len(c['crossed_u'])} | {t['worst']:.2e} | "
                            f"{f(tc['worst']) if tc else '—'} | {t['num_error']:.2e} | {ratio:.2g} | {t['production_worst']:.2e} | "
                            + (
                                f"{tt['worst']:.2e} / {tt['num_error']:.2e}"
                                if tt
                                else "—"
                            )
                            + " |"
                        )
                line = (
                    f"Reading 6 n={n} {model} {sector}: within 10x the numerical solution's own error at {holds}/{held}"
                    f" (with variant c where run: {holds_c}/{held}); worst hybrid/own {worst[0]:.3g}"
                    + (f" at k={worst[1]['k_inv_Mpc']:.4e}" if worst[1] else "")
                    + f"; production's present representation worst {prod_worst:.2e}"
                )
                out.append(line)
    md.append("")


def windows_of(c, sk):
    v = c["settings"][sk]
    ws = [w for w in v["windows"] if w["points"] or w["vs_clean_kc"]["points"]]
    return ws


def reading2(cells, per_k, out, md):
    md += [
        "## Part 2: the admixture above the junction and above each break point",
        "",
        "Self-fit (terms.md §3.2) and, beside it, the fit against the clean K_c (log addendum 1). "
        "Window 0 is the junction's (for a moved junction, the window above the break point it moved past).",
        "",
        "| model | sector | n | k | setting | window | cycles | self-fit | rms | vs clean K_c | rms | delta_j | B | clean K_c jumps there (alpha, y, p/2alpha) | predicted |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (4, 5, 6):
        for model in ("LambdaCDM", "QCD"):
            for sector in ("T", "G"):
                cs = [
                    c
                    for c in cells
                    if c["model"] == model
                    and c["sector"] == sector
                    and c["junction"]["n"] == n
                ]
                cnt, held, worst, unres = 0, 0, (0.0, None, None), 0
                cnt2, held2, cntc, heldc, worstc = 0, 0, 0, 0, (0.0, None, None)
                for c in cs:
                    k3 = per_k[model][kkey(c)]["kc3"][sector]["24:1e-11"]["jumps"]
                    by_u = {round(j["u"], 12): j for j in k3.values()}
                    for sk in BASE + [s for s in c["settings"] if s not in BASE]:
                        v = c["settings"][sk]
                        if not solved(v):
                            continue
                        ws = windows_of(c, sk)
                        if not ws:
                            continue
                        w0 = ws[0]
                        B = band(sk)
                        lim = max(c["delta_j"], B)
                        if sk in BASE and n == 5:
                            cnt += 1
                            a = w0["admixture"]
                            if a is not None and a <= lim:
                                held += 1
                            if (
                                a is not None
                                and w0["rms"] is not None
                                and w0["rms"] > a
                            ):
                                unres += 1
                            if a is not None and a / lim > worst[0]:
                                worst = (a / lim, c, sk)
                            if w0["cycles"] >= 2.0:
                                cnt2 += 1
                                held2 += a is not None and a <= lim
                            vc = w0["vs_clean_kc"]
                            if vc["admixture"] is not None and not vc["clean_failed"]:
                                cntc += 1
                                heldc += vc["admixture"] <= lim
                                if vc["admixture"] / lim > worstc[0]:
                                    worstc = (vc["admixture"] / lim, c, sk)
                        if (
                            sk == REF
                            or sk == REF_C
                            or (
                                sk in BASE
                                and w0["admixture"] is not None
                                and w0["admixture"] > lim
                            )
                        ):
                            for w in ws:
                                j = None
                                if w["from"] != "junction":
                                    j = by_u.get(round(w["u_from"], 12))
                                pred = None
                                if j is not None:
                                    pred = hypot(j["dy"], j["dp"] / (2.0 * j["alpha"]))
                                md.append(
                                    f"| {model} | {sector} | {n} | {c['k_inv_Mpc']:.4e} | {sk} | {w['from']} | {w['cycles']:.3g} | "
                                    f"{f(w['admixture'])} | {f(w['rms'], '.1e')} | {f(w['vs_clean_kc']['admixture'])} | "
                                    f"{f(w['vs_clean_kc']['rms'], '.1e')} | {c['delta_j']:.1e} | {B:.0e} | "
                                    + (
                                        f"{j['alpha_jump']:+.2e}, {j['dy']:+.2e}, {j['dp'] / (2 * j['alpha']):+.2e}"
                                        if j
                                        else "—"
                                    )
                                    + f" | {f(pred)} |"
                                )
                if n == 5:
                    out.append(
                        f"Reading 2 n=5 {model} {sector}: admixture <= max(delta_j, B) in {held} of {cnt} (cell, setting) pairs; "
                        f"self-fit rms above its amplitude in {unres}; worst ratio {worst[0]:.3g}"
                        + (
                            f" at k={worst[1]['k_inv_Mpc']:.4e} {worst[2]}"
                            if worst[1]
                            else ""
                        )
                    )
                    out.append(
                        f"    beside it (log addendum 1): windows of >= 2 cycles, self-fit within in {held2} of {cnt2}; "
                        f"fit against the clean K_c within in {heldc} of {cntc}, worst ratio {worstc[0]:.3g}"
                        + (
                            f" at k={worstc[1]['k_inv_Mpc']:.4e} {worstc[2]}"
                            if worstc[1]
                            else ""
                        )
                    )
    md.append("")


def carried_table(cells, md):
    md += [
        "## Part 2: what K carries across a break point",
        "",
        "| model | sector | n | k | setting | z_b | alpha jump | alpha_lead jump | dy | dp |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        for sk in (REF, REF_C):
            v = c["settings"].get(sk)
            if v is None:
                continue
            for cc in v["carried"]:
                if cc.get("read"):
                    md.append(
                        f"| {c['model']} | {c['sector']} | {c['junction']['n']} | {c['k_inv_Mpc']:.4e} | {sk} | {cc['z']:.4e} | "
                        f"{cc['alpha_jump']:+.2e} | {cc['alpha_lead_jump']:+.2e} | {cc['dy']:+.2e} | {cc['dp']:+.2e} |"
                    )
    md.append("")


def reading7(cells, out):
    for model in ("LambdaCDM", "QCD"):
        for sector in ("T", "G"):
            cs = [c for c in cells if c["model"] == model and c["sector"] == sector]
            tested, over, capped, ratios = 0, [], 0, []
            spc = []
            for c in cs:
                S = c["settings"]
                for sk, v in S.items():
                    if "capped" in v["K"]["status"]:
                        capped += 1
                    if v["K"]["steps_per_cycle"]:
                        spc.append(v["K"]["steps_per_cycle"])
                    parts = sk.split(":")
                    if parts[2] != "1e-11":
                        continue
                    lo = ":".join(parts[:2] + ["1e-10"] + parts[3:])
                    if lo not in S or not S[lo]["K"]["steps"]:
                        continue
                    tested += 1
                    rr = v["K"]["steps"] / S[lo]["K"]["steps"]
                    ratios.append(rr)
                    if rr > STEP_RATIO:
                        over.append((c, sk, rr))
            out.append(
                f"Reading 7 {model} {sector}: {tested} pairs, {len(over)} over 100x, {capped} runs capped; steps ratio 1e-11/1e-10 {min(ratios):.3g}..{max(ratios):.3g}; "
                f"steps per cycle {min(spc):.3g}..{max(spc):.3g} (median {median(spc):.3g})"
            )


def p17_repair():
    p = hp.COLLOCATION_OUT / "p2_backgrounds.json"
    d = json.loads(p.read_text())
    res = {}
    for c in d["results"]:
        if c["z_top"] != "e3":
            continue
        for tol, r in c["repair"].items():
            # a point read on, or through, an interval not accepted is not used; a cell with
            # none left (or whose stop failed) has no size
            size = None
            for nm, pt in r["points"].items():
                if r["stop_failed"] or pt is None or pt["failed"] or pt["R_failed"]:
                    continue
                size = max(
                    size or 0.0,
                    abs(pt["R_delta_minus_rho_delta"]),
                    abs(pt["M_ratio_matched"]),
                    abs(pt["dlnM_diff"]),
                )
            if size is not None:
                res[(c["model"], c["sector"], f"{c['k_inv_Mpc']:.6e}", tol)] = size
    return res, hp.sha256_of(p)


def cls(s):
    return (
        "material"
        if s >= MATERIAL
        else ("negligible" if s <= NEGLIGIBLE else "below TLG")
    )


def reading8(cells, out, md):
    p17, sha17 = p17_repair()
    out.append(
        f"prompt 17's repair sizes from collocation-domain/out/p2_backgrounds.json sha256 {sha17}"
    )
    md += [
        "## Part 2: the repair's size at n = 5 (largest of |R.delta - rho.delta|, |M_h/M_prod - 1|, dlnM difference)",
        "",
        "| model | sector | tol | material | below TLG | negligible | smallest | largest | prompt 17 (z_e3): material / below / negligible, largest |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ("LambdaCDM", "QCD"):
        for sector in ("T", "G"):
            for tol in ("1e-10", "1e-11"):
                sizes, s17 = [], []
                for c in cells:
                    if (
                        c["model"] != model
                        or c["sector"] != sector
                        or c["junction"]["n"] != 5
                    ):
                        continue
                    r = c["repair"].get(tol)
                    if r is None:
                        continue
                    # as prompt 17: the points production's representation is used at, the stop
                    # and below it (the hybrid also reads break points above the stop)
                    z_s = r["points"]["stop"]["z"]
                    size = 0.0
                    for nm, pt in r["points"].items():
                        if pt is None or pt["z"] > z_s:
                            continue
                        size = max(
                            size,
                            abs(pt["R_delta_minus_rho_delta"]),
                            abs(pt["M_ratio_matched"]),
                            abs(pt["dlnM_diff"]),
                        )
                    sizes.append(size)
                    q = p17.get((model, sector, kkey(c), tol))
                    if q is not None:
                        s17.append(q)
                cl = [cls(s) for s in sizes]
                c17 = [cls(s) for s in s17]
                md.append(
                    f"| {model} | {sector} | {tol} | {cl.count('material')} | {cl.count('below TLG')} | {cl.count('negligible')} | "
                    f"{min(sizes):.2e} | {max(sizes):.2e} | {c17.count('material')} / {c17.count('below TLG')} / {c17.count('negligible')} of {len(c17)}, {max(s17):.2e} |"
                )
                out.append(
                    f"Reading 8 n=5 {model} {sector} tol {tol}: material {cl.count('material')}, below TLG {cl.count('below TLG')}, negligible {cl.count('negligible')} "
                    f"(sizes {min(sizes):.2e}..{max(sizes):.2e}); prompt 17 {c17.count('material')}/{c17.count('below TLG')}/{c17.count('negligible')} of {len(c17)} with a size, largest {max(s17):.2e}"
                )
    md.append("")


def cost(cells, per_k, out, md):
    md += [
        "## Part 2: cost at (24, 1e-11, 1e-11), as ratios",
        "",
        "Hybrid = K_c below the junction + K above it (wall best of three). Clean K_c = prompt 17's from z_e3, re-solved here (24, 1e-11). "
        "Residual = production's cached_phase_residual (best of three, cache cleared).",
        "",
        "| model | sector | n | K_c wall median (ms) | K wall median (ms) | K steps median | hybrid/clean K_c wall (median, max) | hybrid/residual wall (median, max) | hybrid/clean Q (median) | hybrid/residual Q (median) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ("LambdaCDM", "QCD"):
        for sector in ("T", "G"):
            for n in (4, 5, 6):
                rows = []
                for c in cells:
                    if (
                        c["model"] != model
                        or c["sector"] != sector
                        or c["junction"]["n"] != n
                    ):
                        continue
                    v = c["settings"][REF]
                    pk = per_k[model][kkey(c)]
                    k3 = pk["kc3"][sector]["24:1e-11"]
                    rho = pk["production_rho_cost"][sector]
                    hw = v["kc"]["wall"] + v["K"]["wall"]
                    hq = v["kc"]["q_evals"] + v["K"]["q_evals"]
                    rows.append(
                        (
                            v["kc"]["wall"],
                            v["K"]["wall"],
                            v["K"]["steps"],
                            hw / k3["wall"],
                            hw / rho["wall_best"],
                            hq / k3["q_evals"],
                            hq / rho["integrand_evaluations"],
                        )
                    )
                if not rows:
                    continue
                col = list(zip(*rows))
                md.append(
                    f"| {model} | {sector} | {n} | {median(col[0]) * 1e3:.2f} | {median(col[1]) * 1e3:.1f} | {median(col[2]):.0f} | "
                    f"{median(col[3]):.3g}, {max(col[3]):.3g} | {median(col[4]):.3g}, {max(col[4]):.3g} | {median(col[5]):.3g} | {median(col[6]):.3g} |"
                )
                out.append(
                    f"cost {model} {sector} n={n}: hybrid/clean K_c wall median {median(col[3]):.3g} (max {max(col[3]):.3g}), "
                    f"hybrid/residual wall median {median(col[4]):.3g} (max {max(col[4]):.3g}); Q ratios {median(col[5]):.3g}, {median(col[6]):.3g}"
                )
    md.append("")


def main():
    out, md = [], ["# Prompt 18 — tables", ""]
    part1(out, md)
    cells, per_k, provs = load_p2()
    for name, ssha, fsha in provs:
        out.append(f"Part 2 record: {name} (script sha256 {ssha}; file sha256 {fsha})")
    out.append(f"Part 2 cells: {len(cells)}")
    junction_tables(cells, out, md)
    reading3(cells, out)
    reading4(cells, out, md)
    reading5(cells, per_k, out, md)
    lx_summary(cells, out)
    reading6(cells, out, md)
    reading2(cells, per_k, out, md)
    carried_table(cells, md)
    reading7(cells, out)
    reading8(cells, out, md)
    cost(cells, per_k, out, md)
    hp.write_text("p3_readings.txt", out, PROV)
    hp.write_text("p3_tables.md", md, PROV)
    print("\n".join(out))


if __name__ == "__main__":
    main()
