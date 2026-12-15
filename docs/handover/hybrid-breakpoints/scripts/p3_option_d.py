"""
Prompt 19, Part 3 (§2.5; terms.md §3.3): option (d) whole, with the re-match at every declared
point and, in K's band, the treatment of terms.md §6 (the addendum).

LambdaCDM and QCD, all 50 k, both sectors, n = 4, 5, 6, at (24, 1e-11, 1e-11) and
(32, 1e-10, 1e-10). Each cell is computed as prompt 18's ``p2_hybrid.run_cell`` computes it, for
those two settings, with the same K_c segments, the same K stops and the same reading points; the
one change is how K crosses a declared point in K's band, which is the addendum's treatment. Its
lines in prompt 18's own format (``p2_hybrid.cell_lines``) are compared with prompt 18's
records for the same cell and setting (the fourth control): every LambdaCDM cell must agree to the
last printed digit; the QCD cells where K crosses no point agree too, and are counted.

Then the readings of terms.md §3.3: the numerical check of the re-matched representation
(``bp_rep.Rep``), across junction depths (raw R and R_eff), the re-matched constants below the
junction, the repair's size, the cells where K_c spans a kink inside the check window, and the
cost. The harness reads the declaration (``p1_treatments.declared``); the solver functions take
the points as a list.

Run one of N shards (writes out/p3_option_d_shard{i}of{N}.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p3_option_d.py --shard i --nshards N
Re-run one cell (prints, writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p3_option_d.py \
        --model QCD --k 2.1637e+08 --sector T --n 5

No Ray, no store, no lock.
"""

import argparse
import sys
import time
from math import expm1, log1p, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

import bp_rep as br  # noqa: E402
import ep_common as ep  # noqa: E402
import hp_common as hp  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p1_treatments as p1  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(
    SCRIPT,
    imports=(
        "p1_treatments.py",
        "bp_rep.py",
        "p2_hybrid.py",
        "hybrid.py",
        "p2_backgrounds.py",
        "kc_solver.py",
        "s03_K.py",
        "ep_common.py",
        "s04_Kc.py",
        "cd_common.py",
    ),
)

MODELS = ("LambdaCDM", "QCD")
NS = (4, 5, 6)
REPS = 3
#: the treatment in K's band, from terms.md §6 (the addendum)
TREATMENT = "R1"
RESTART = {"R1": "continuous"}[TREATMENT]


def best_of(fn, reps):
    return p2h.best_of(fn, reps)


def kc3_ref(M, S, sector):
    """Prompt 18's clean K_c from z_e3 at (24, 1e-11): the admixture fit's comparator only."""
    model, cosmo, so = M["model"], M["cosmo"], M["standoff"]
    segs, _ = p2.segments_for(
        model, cosmo, sector, S["k"], M["z_bot"], S["F"]["z_e"]["e3"], so
    )
    ivs, att, qe, log_ = hy.solve_kc(model, sector, S["k"], segs, 1.0e-11, 24)
    return {"24:1e-11": {"sol": kc.Solution(ivs)}}


# ------------------------------------------------------------------------------------------
# one cell: prompt 18's run_cell for two settings, K crossing by the addendum's treatment
# ------------------------------------------------------------------------------------------


def run_cell(M, S, sector, n, kc3, prod_rep, bps, disc):
    model, cosmo, so = M["model"], M["cosmo"], M["standoff"]
    k, F = S["k"], S["F"]
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    t_bot = log1p(M["z_bot"])
    J = p2h.junction(M, S, sector, n)
    t_j = J["t_j"]
    t_e2 = log1p(F["z_e"]["e2"])
    t_e3 = log1p(F["z_e"]["e3"])
    if J["moved"]:
        segs, _ = p2h.own_segments(model, sector, k, t_bot, t_j, bps, so)
    else:
        segs, _ = p2.segments_for(model, cosmo, sector, k, M["z_bot"], J["z_en"], so)
        own, _ = p2h.own_segments(model, sector, k, t_bot, t_j, bps, so)
        assert own == segs
    assert abs(segs[-1][1] - t_j) == 0.0
    num = S["num"][sector]
    stop_z = F["T_stop"]["z"] if sector == "T" else F["G_stop"]["z"]
    pts = [("stop", log1p(stop_z), None)]
    pts.append(("num_stop", log1p(num["prod"]["z_stop"]), None))
    pts.append(("num_stop_tight", log1p(num["tight"]["z_stop"]), None))
    pts.append(("junction", t_j, None))
    pts.append(("e3", t_e3, None))
    pts.append(("e2", t_e2, None))
    for i, u in enumerate(bps):
        if t_bot < u < t_e2:
            pts.append((f"bp{i}", u - so, "lo"))
    z_eq = float(cosmo.z_matter_radiation_equality)
    if t_bot < log1p(z_eq) < t_e2:
        pts.append(("z_eq", log1p(z_eq), None))
    pts.append(("z=0.1", t_bot, None))
    names = [p[0] for p in pts]
    z_e6 = F["z_e"]["e6"]
    t_e6 = log1p(z_e6)
    samp_z = [z for z in num["prod"]["z"] if z_e6 <= z <= num["prod"]["z_stop"]]
    samp_zt = [z for z in num["tight"]["z"] if z_e6 <= z <= num["tight"]["z_stop"]]
    samp_t = sorted(set(log1p(z) for z in samp_z + samp_zt))
    segsK, crossed = hy.k_segments(t_j, t_e2, bps, so)
    k_stops = sorted(
        set(
            hy.stop_t(t, segsK) for t in [p[1] for p in pts] + samp_t if t_j < t <= t_e2
        )
    )
    t_numstop = log1p(num["prod"]["z_stop"])
    band = [u for u in bps if t_j < u < t_numstop]
    kcwin = [u for u in bps if t_e6 < u <= t_j]
    kink_in_window = [u for u in kcwin if u not in disc]
    kc_res = {}
    used = {(st[0], st[1]) for st in bc.P3_SETTINGS}
    for d in hp.KC_DEGREES:
        for tc in hp.KC_TOLS:
            reps = REPS if (d == 24 and (d, tc) in used) else 1
            (res, wall) = best_of(
                lambda: hy.solve_kc(model, sector, k, segs, tc, d), reps
            )
            ivs, att, qe, log_ = res
            sol = kc.Solution(ivs)
            failed = [iv for iv in ivs if iv.failed]
            kc_res[(d, tc)] = {
                "sol": sol,
                "summary": {
                    "intervals": len(ivs),
                    "attempts": att,
                    "failed": len(failed),
                    "failed_t": [(iv.ta, iv.tb) for iv in failed],
                    "q_evals": qe,
                    "wall": wall,
                    "strict": hy.strict_test(ivs, log_),
                },
            }
    aj = [
        hy.reading(model, sector, k, t_j, *kc_res[key]["sol"].state(t_j)[1:])["alpha"]
        for key in kc_res
    ]
    delta_j = (max(aj) - min(aj)) / min(aj)
    out = {
        "model": M["name"],
        "k_inv_Mpc": F["k_inv"],
        "sector": sector,
        "junction": J,
        "points": names,
        "crossed_u": crossed,
        "band_u": band,
        "band_kind": ["discontinuity" if u in disc else "kink" for u in band],
        "kc_window_u": kcwin,
        "kink_in_window_u": kink_in_window,
        "delta_j": delta_j,
        "treatment": TREATMENT if band else None,
        "settings": {},
        "p19": {},
    }
    bg = br.Bg(model, sector, k)
    for st in bc.P3_SETTINGS:
        d, tc, tk = st
        kr = kc_res[(d, tc)]
        sol = kr["sol"]
        kc_failed = kr["summary"]["failed"] > 0
        iv_j, y_j, p_j, R_j = sol.state(t_j)
        assert iv_j.tb == t_j
        restart = RESTART if crossed else "same"
        args = (model, sector, k, t_j, y_j, p_j, R_j, t_e2, bps, so, tk)
        K = hy.run_K(*args, stops=k_stops, restart=restart)
        reps = REPS if d == 24 else 1
        Kcost, Kwall = best_of(
            lambda: hy.run_K(*args, record_steps=False, restart=restart), reps
        )
        Jn = hy.Joined(model, sector, k, t_j, sol, K)
        reads = {}
        for nm, t, sd in pts:
            tt = hy.stop_t(t, segsK) if t > t_j else t
            if t > t_j and K["status"] != "ok":
                reads[nm] = None
                continue
            r = Jn.read(tt, sd)
            lo, hi = min(tt, log1p(stop_z)), max(tt, log1p(stop_z))
            r["R_path_failed"] = any(
                iv.failed and iv.tb >= lo and iv.ta <= hi for iv in sol.ivs
            )
            reads[nm] = r
        rj = reads["junction"]
        re2 = reads["e2"]
        cycles = (
            (J["x_j"] - k * float(xs(F["z_e"]["e2"])) + re2["R"] - rj["R"]) / (2 * pi)
            if re2 is not None
            else None
        )
        windows = []
        edges = [t_j] + [u for u in crossed] + [t_e2]
        for wi, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            a0 = a if wi == 0 else a + so
            b0 = b - so if wi < len(edges) - 2 else b
            pts_w = [s for s in K["steps"] if a0 <= s[0] <= b0]
            if pts_w:
                t0w, y0w, p0w, R0w = pts_w[0]
                ths = [
                    hy.phase_of(model, sector, k, s[0], t0w, s[3], R0w) for s in pts_w
                ]
                adm, rms, npts = hy.fit_2theta(
                    [s[0] for s in pts_w], [s[1] for s in pts_w], ths
                )
            else:
                adm, rms, npts, ths = None, None, 0, [0.0]
            sol3 = kc3["24:1e-11"]["sol"]
            pts_d = [s_ for s_ in pts_w if s_[0] < t_e3]
            d_adm, d_rms, d_n, d_failed = None, None, len(pts_d), None
            if pts_d:
                st3 = [sol3.state(s_[0]) for s_ in pts_d]
                d_failed = any(v[0].failed for v in st3)
                t0w, R0w = pts_d[0][0], pts_d[0][3]
                d_adm, d_rms, d_n = hy.fit_2theta(
                    [s_[0] for s_ in pts_d],
                    [s_[1] - v[1] for s_, v in zip(pts_d, st3)],
                    [
                        hy.phase_of(model, sector, k, s_[0], t0w, s_[3], R0w)
                        for s_ in pts_d
                    ],
                    degree=p2h.DIFF_FIT_DEGREE,
                    min_points=p2h.DIFF_FIT_MIN_POINTS,
                )
            windows.append(
                {
                    "vs_clean_kc": {
                        "admixture": d_adm,
                        "rms": d_rms,
                        "points": d_n,
                        "clean_failed": d_failed,
                    },
                    "cycles": abs(ths[-1]) / (2 * pi),
                    "from": "junction" if wi == 0 else f"bp z={expm1(a):.4e}",
                    "u_from": a,
                    "u_to": b,
                    "admixture": adm,
                    "rms": rms,
                    "points": npts,
                }
            )
        carried = []
        for u in crossed:
            lo_s = K["states"].get(u - so)
            hi_s = K["states"].get(u + so)
            if lo_s is None or hi_s is None:
                carried.append({"u": u, "z": expm1(u), "read": False})
                continue
            rl = hy.reading(model, sector, k, u - so, *lo_s)
            rh = hy.reading(model, sector, k, u + so, *hi_s)
            carried.append(
                {
                    "u": u,
                    "z": expm1(u),
                    "read": True,
                    "dy": hi_s[0] - lo_s[0],
                    "dp": hi_s[1] - lo_s[1],
                    "dR": hi_s[2] - lo_s[2],
                    "alpha_jump": rh["alpha"] / rl["alpha"] - 1.0,
                    "alpha_lead_jump": hy.alpha_lead(model, sector, k, u + so)
                    / hy.alpha_lead(model, sector, k, u - so)
                    - 1.0,
                }
            )
        # prompt 18's check (its representation, no re-match), for its line
        tcheck = {}
        for lev, lev_next, stop_nm in (
            ("prod", "tight", "num_stop"),
            ("tight", "tightest", "num_stop_tight"),
        ):
            nr = num[lev]
            rs = reads[stop_nm]
            if rs is None or kc_failed or K["status"] != "ok":
                tcheck[lev] = None
                continue
            zl = [(i, z) for i, z in enumerate(nr["z"]) if z_e6 <= z <= nr["z_stop"]]
            hp_pts = []
            for i, z in zl:
                t = log1p(z)
                rr = Jn.read(hy.stop_t(t, segsK) if t > t_j else t)
                hp_pts.append((z, rr["omega"], rs["R"] - rr["R"]))
            B, dT, vals = p2h.represent(
                model,
                sector,
                k,
                nr["z_stop"],
                nr["v"],
                nr["vp"],
                rs["omega"],
                rs["dln_omega_dz"],
                hp_pts,
            )

            def env_of(z, _m={z: e for (z, _, _), (_, e) in zip(hp_pts, vals)}):
                return _m[z]

            e_num, z_num, cnt = p2h.num_error(
                S["num"], sector, lev, lev_next, z_e6, nr["z_stop"], env_of
            )
            worst, zw = 0.0, None
            for (i, z), (vh, env) in zip(zl, vals):
                e = abs(vh - nr["val"][i]) / env
                if e > worst:
                    worst, zw = e, z
            tcheck[lev] = {
                "B": B,
                "delta": dT,
                "samples": len(zl),
                "worst": worst,
                "z_worst": zw,
                "num_error": e_num,
                "num_error_samples": cnt,
                "ratio_to_num_error": worst / e_num if e_num > 0 else None,
                "production_worst": prod_rep[lev]["worst"],
            }
        sk = hp.skey(st)
        out["settings"][sk] = {
            "kc": kr["summary"],
            "K": {
                "status": K["status"],
                "steps": Kcost["nsteps"],
                "steps_readings_run": K["nsteps"],
                "seg_steps": Kcost["seg_steps"],
                "nfev": Kcost["nfev"],
                "q_evals": Kcost["q_evals"],
                "wall": Kwall,
                "cycles": cycles,
                "steps_per_cycle": (Kcost["nsteps"] / cycles) if cycles else None,
            },
            "reads": {
                nm: (
                    None
                    if r is None
                    else {
                        kk: r[kk]
                        for kk in (
                            "z",
                            "alpha",
                            "omega",
                            "p",
                            "dlnM",
                            "dlnM_scale",
                            "dln_omega_dz",
                            "R",
                            "failed",
                            "R_path_failed",
                        )
                    }
                )
                for nm, r in reads.items()
            },
            "windows": windows,
            "carried": carried,
            "tcheck": tcheck,
        }
        # option (d): the re-matched representation
        if kc_failed or K["status"] != "ok":
            out["p19"][sk] = None
            continue
        src = br.Src(t_j, K, sol)
        chk = p1.check(bg, src, num, sector, bps, so, z_e6)
        rm = chk["prod"]["rematches"]
        reff = {}
        for nm, t, sd in pts:
            r = reads.get(nm)
            if r is None or nm in ("num_stop", "num_stop_tight", "e2", "e3"):
                continue
            dd = sum(m["delta_diff"] for m in rm if t < m["u"] < t_numstop)
            reff[nm] = {
                "R_from_stop": r["R"] - reads["stop"]["R"],
                "R_eff_from_stop": r["R"] - reads["stop"]["R"] + dd,
                "delta_sum": dd,
            }
        out["p19"][sk] = {
            "check": {
                lev: {kk: vv for kk, vv in chk[lev].items() if kk != "rematches"}
                for lev in chk
            },
            "rematches": rm,
            "rematches_tight": chk["tight"]["rematches"],
            "R_eff": reff,
            "check_vs_p18": {
                lev: (
                    None
                    if tcheck[lev] is None
                    else chk[lev]["worst"] - tcheck[lev]["worst"]
                )
                for lev in ("prod", "tight")
            },
        }
    out["lx_check"] = None
    if M["name"] == "LambdaCDM" and kc_res[(24, 1.0e-11)]["summary"]["failed"] == 0:
        out["lx_check"] = p2h.lx_check(M, S, sector, kc_res[(24, 1.0e-11)]["sol"], t_j)
    out["repair"] = repair(M, S, sector, out, stop_z, t_numstop)
    return out


def repair(M, S, sector, c, stop_z, t_numstop):
    """
    Prompt 18 §2.4 reading 6 (``p2_hybrid.repair``) at the reference setting, without and with
    the re-match: R_eff.delta - rho.delta from the stop, the re-matched M ratio, d ln M/dz.
    """
    model, k = M["model"], S["k"]
    rho_tab = S["rho"][sector][0]
    F = S["F"]
    v, vp = (F["T_stop"]["T"], F["T_stop"]["Tprime"]) if sector == "T" else (1.0, 0.0)
    om_p_s, _ = ep.Lz_omega_dlnM(model, sector, k, stop_z)
    dlo_p_s = ep.dln_omega(model, sector, k, stop_z)
    B_p, dT_p = p2.match(model, sector, stop_z, om_p_s, dlo_p_s, v, vp)
    sk = hp.skey(bc.REF_SETTING)
    rd = c["settings"][sk]["reads"]
    p19 = c["p19"].get(sk)
    st = rd["stop"]
    if st is None or p19 is None:
        return None
    B_k, dT_k = p2.match(model, sector, stop_z, st["omega"], st["dln_omega_dz"], v, vp)
    rm = p19["rematches"]
    row = {}
    for nm in c["points"]:
        if not (nm.startswith("bp") or nm in ("stop", "z_eq", "z=0.1")):
            continue
        pk = rd[nm]
        if pk is None:
            row[nm] = None
            continue
        t = log1p(pk["z"])
        below = [m for m in rm if t < m["u"] < t_numstop]
        dd = sum(m["delta_diff"] for m in below)
        bfac = 1.0
        for m in below:
            bfac *= 1.0 + m["B_ratio"]
        om_p, dlnM_p = ep.Lz_omega_dlnM(model, sector, k, pk["z"])
        rho_delta = float(rho_tab.delta(stop_z, pk["z"]))
        scale = abs(dlnM_p) if sector == "T" else pk["dlnM_scale"]
        m_ratio = (B_k / B_p) * sqrt(om_p / pk["omega"])
        row[nm] = {
            "z": pk["z"],
            "R_delta_minus_rho_delta": (st["R"] - pk["R"]) - rho_delta,
            "R_eff_delta_minus_rho_delta": (st["R"] - pk["R"] - dd) - rho_delta,
            "M_ratio_matched": m_ratio - 1.0,
            "M_ratio_rematched": m_ratio * bfac - 1.0,
            "dlnM_diff": (pk["dlnM"] - dlnM_p) / scale,
            "failed": pk["failed"] or st["failed"],
            "R_failed": pk["R_path_failed"],
        }
    return {
        "points": row,
        "delta_theta_change": dT_k - dT_p,
        "B_ratio": B_k / B_p - 1.0,
    }


# ------------------------------------------------------------------------------------------
# the fourth control: prompt 18's lines for the same cells and settings
# ------------------------------------------------------------------------------------------


def p18_blocks():
    """Prompt 18's p2_hybrid lines, per cell key, as {key: [lines]}."""
    blocks, cur = {}, None
    for f in sorted(bc.P18_OUT.glob("p2_hybrid_shard*of8.txt")):
        for ln in f.read_text().splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            if not ln.startswith(" "):
                key = ln.split(":")[0]
                if " n=" in key:
                    cur = key
                    blocks[cur] = [ln]
                else:
                    cur = None
            elif cur is not None:
                blocks[cur].append(ln)
    return blocks


def p18_view(lines):
    """The header, the two settings' three lines each, and the L_x line, from a cell's lines."""
    keep = [lines[0]]
    sks = [hp.skey(s) for s in bc.P3_SETTINGS]
    for i, ln in enumerate(lines):
        if any(ln.startswith(f"    {sk}: ") for sk in sks):
            keep += lines[i : i + 3]
        if ln.startswith("    check L_x"):
            keep.append(ln)
    return keep


def control(c, blocks):
    ls = p2h.cell_lines(c)
    if c.get("lx_check"):
        ls.append(
            "    check L_x (24:1e-11): "
            + " | ".join(
                f"{r['at']}: a {r['alpha_vs_Lx']:+.2e}"
                + (
                    f" R {r['R_vs_Lx_from_1e4']:+.2e} (q {r['Lx_quadrature_16_vs_32']:+.1e})"
                    if "R_vs_Lx_from_1e4" in r
                    else ""
                )
                for r in c["lx_check"]
            )
        )
    key = ls[0].split(":")[0]
    mine = p18_view(ls)
    theirs = p18_view(blocks.get(key, [""]))
    same = sum(1 for a, b in zip(mine, theirs) if a == b)
    diff = [(a, b) for a, b in zip(mine, theirs) if a != b]
    return {
        "key": key,
        "lines": len(mine),
        "p18_lines": len(theirs),
        "identical": same,
        "holds": same == len(mine) == len(theirs),
        "first_difference": diff[0] if diff else None,
    }


# ------------------------------------------------------------------------------------------
# lines
# ------------------------------------------------------------------------------------------


def fmt(v, f=".2e"):
    return "—" if v is None else format(v, f)


def cell_lines(c):
    J = c["junction"]
    key = f"{c['model']} k={c['k_inv_Mpc']:.4e} {c['sector']} n={J['n']}"
    ctl = c["control"]
    band = " ".join(
        f"[z={expm1(u):.4e} {kd}]" for u, kd in zip(c["band_u"], c["band_kind"])
    )
    out = [
        f"{key}: z_j={J['z_j']:.6e} moved {J['moved']} | K's band {band or '—'} (treatment {c['treatment'] or '—'}) | "
        f"K_c's window {len(c['kc_window_u'])} point(s), kink {len(c['kink_in_window_u'])} | "
        f"control vs prompt 18: {ctl['identical']} of {ctl['lines']} lines identical (p18 {ctl['p18_lines']}) holds {ctl['holds']}"
    ]
    for sk, v in c["p19"].items():
        if v is None:
            out.append(f"    {sk}: not solved")
            continue
        p, t = v["check"]["prod"], v["check"]["tight"]
        rd = c["settings"][sk]["reads"]
        rms = " ".join(
            f"(z={m['z']:.4e} Bratio {m['B_ratio']:+.3e} ddelta {m['delta_diff']:+.2e} 1/2dH/H {m['H_jump_half']:+.3e} da {m['alpha_jump']:+.2e})"
            for m in v["rematches"]
        )
        rr = " ".join(
            f"{nm}: R {e['R_from_stop']:+.12e} Reff {e['R_eff_from_stop']:+.12e}"
            for nm, e in v["R_eff"].items()
        )
        stp = rd.get("stop")
        out.append(
            f"    {sk}: check prod worst {p['worst']:.3e} own {p['num_error']:.2e} ratio {fmt(p['ratio'], '.3g')} | "
            f"tight worst {t['worst']:.3e} own {t['num_error']:.2e} ratio {fmt(t['ratio'], '.3g')} | n={p['samples']} | "
            f"vs p18 rep {fmt(v['check_vs_p18']['prod'], '+.1e')} | stop a {fmt(stp and stp['alpha'], '.12e')} dlnM {fmt(stp and stp['dlnM'], '+.6e')}"
        )
        out.append(f"        rematches {rms or '—'}")
        out.append(f"        {rr}")
    rp = c["repair"]
    if rp:
        out.append(
            "    repair (24:1e-11): "
            + " | ".join(
                f"{nm}: dR {fmt(e and e['R_delta_minus_rho_delta'], '+.2e')} dReff {fmt(e and e['R_eff_delta_minus_rho_delta'], '+.2e')} "
                f"M {fmt(e and e['M_ratio_matched'], '+.2e')} Mre {fmt(e and e['M_ratio_rematched'], '+.2e')} dlnM {fmt(e and e['dlnM_diff'], '+.2e')}"
                for nm, e in rp["points"].items()
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--n", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tag = "" if args.nshards == 1 else f"_shard{args.shard}of{args.nshards}"
    filtered = any(v is not None for v in (args.model, args.k, args.sector, args.n))
    t_start = time.perf_counter()
    blocks = p18_blocks()
    lines, cells, per_k = [], [], {}
    for name in MODELS:
        if args.model is not None and args.model != name:
            continue
        M = p2.model_bundle(name)
        per_k[name] = {}
        for ik, k_inv in enumerate(p2.K_INV_MPC):
            if args.k is not None and abs(k_inv / args.k - 1.0) > 1e-3:
                continue
            if (
                MODELS.index(name) * len(p2.K_INV_MPC) + ik
            ) % args.nshards != args.shard:
                continue
            S = p2h.k_setup(M, k_inv)
            S["F"]["k_inv"] = k_inv
            bps, disc = p1.declared(M)
            assert bps == S["bps"]
            per_k[name][f"{k_inv:.6e}"] = {
                "production_rho_cost": {sec: S["rho"][sec][1] for sec in ("T", "G")}
            }
            for sector in ("T", "G"):
                if args.sector is not None and args.sector != sector:
                    continue
                kc3 = kc3_ref(M, S, sector)
                prod_rep = p2h.production_representation(
                    M, S, sector, S["rho"][sector][0]
                )
                for n in NS:
                    if args.n is not None and args.n != n:
                        continue
                    c = run_cell(M, S, sector, n, kc3, prod_rep, bps, disc)
                    c["control"] = control(c, blocks)
                    ls = cell_lines(c)
                    lines.extend(ls)
                    if filtered:
                        print("\n".join(ls), flush=True)
                        if c["control"]["first_difference"]:
                            print("first difference:")
                            print("  mine:", c["control"]["first_difference"][0])
                            print("  p18: ", c["control"]["first_difference"][1])
                    cells.append(c)
            if not filtered:
                print(
                    f"{name} k={k_inv:.4e} done, {time.perf_counter() - t_start:.1f} s",
                    flush=True,
                )
    if filtered:
        return
    wall = time.perf_counter() - t_start
    lines.append(f"wall time {wall:.1f} s")
    bc.write_json(
        f"p3_option_d{tag}.json",
        {
            "shard": [args.shard, args.nshards],
            "settings": [hp.skey(s) for s in bc.P3_SETTINGS],
            "treatment": TREATMENT,
            "per_k": per_k,
            "cells": cells,
            "wall_seconds": wall,
        },
        PROV,
    )
    bc.write_text(f"p3_option_d{tag}.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
