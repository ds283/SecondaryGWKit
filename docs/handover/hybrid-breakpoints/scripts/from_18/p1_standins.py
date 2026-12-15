"""
Prompt 18, Part 1 (§2.3): the hybrid on prompt 16's constant-w stand-ins, against its mpmath
Bessel-modulus references, for T and G (terms.md §2).

Per (sector, w, x_j) with x_j in {x(e4), x(e5), x(e6), 1e3}: K_c from x_j down to x_prod with
prompt 16's partition (one interval per decade of x, uniform in t, halved to 6 levels), and K from
x_j up to x = 2, started from K_c's (y, p, R) at x_j. At every setting (K_c degree, K_c tol, K tol),
and the variant (K in (y, q, R), at (24, 1e-11)). There is no break point.

Readings (terms.md §3.1): alpha's relative error and the dlnM_dz error at x(e2), at nine points
x(e3) + 2 pi i/8 (i = 0..8), at x_j and at x = 2; the phase error anchored at x(e3) read at x_j and
x_prod, and anchored at x_j read at x(e3); the junction error delta_j; K's 2 theta admixture
(fitted as s03_K.admixture fits it, over x(e2) <= x <= x_j, and by the self-fit of hybrid.fit_2theta
beside it); K's steps, cycles, steps per cycle; the cost against K_c alone from x(e3) (prompt 17's
Part 1 domain, top interval 2 omega L = 100) and against prompt 16's residual table.

Run everything (writes out/p1_standins.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p1_standins.py
Re-run a selection (prints its lines; writes nothing; the lines carry no wall time):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/p1_standins.py --sector T --w 2/9 --xj e5

No Ray, no store, no lock.
"""

import argparse
import json
import sys
import time
from math import exp, expm1, log1p, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hp_common as hp  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = hp.launch_provenance(
    SCRIPT,
    imports=("hybrid.py", "kc_solver.py", "s03_K.py", "ep_common.py", "s04_Kc.py"),
)

XJ_LABELS = ("e4", "e5", "e6", "1e3")
REPS = 3
ADMIX_MAX_POINTS = 600
ADMIX_S03_MIN = 12
X_TOP_KC_ALONE_LAMBDA = 100.0


def x_en(sector, w, n):
    """x_G(e^n) = 2 e^n/(1+3w), x_T = sqrt(w) x_G (prompt 17's p1_domain.handover_x)."""
    wf = float(w)
    xg = 2.0 * exp(n) / (1.0 + 3.0 * wf)
    return sqrt(wf) * xg if sector == "T" else xg


def t_of_x(sector, w, x):
    return log1p(ep.z_of_x(sector, w, x))


def x_exact(sector, w, t):
    return float(ep.x_of_z_mp(sector, w, expm1(t)))


def best_of(fn, reps):
    best, out = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def admixture_s03(ref, pts):
    """s03_K.admixture's model (x^{-2j}, j = 0..4, cos 2 vartheta, sin 2 vartheta), on pts."""
    if len(pts) < ADMIX_S03_MIN:
        return None, len(pts)
    xs = np.array([v[0] for v in pts])
    es = np.array([v[1] for v in pts])
    c2t = np.array([float(mp.cos(2 * v[2])) for v in pts])
    s2t = np.array([float(mp.sin(2 * v[2])) for v in pts])
    cols = [xs ** (-2.0 * j) for j in range(5)] + [c2t, s2t]
    M = np.stack(cols, axis=1)
    scale = np.max(np.abs(M), axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(M / scale, es, rcond=None)
    coef = coef / scale
    return float(np.hypot(coef[5], coef[6])), len(pts)


def kc_alone_from_e3(model, sector, w, k, x_prod, degree, tol):
    """Prompt 17's Part 1 domain from x(e3): top interval 2 omega L = 100, then decades."""
    x_top = x_en(sector, w, 3)
    t_top = t_of_x(sector, w, x_top)
    x_1 = x_top + 0.5 * X_TOP_KC_ALONE_LAMBDA
    t_1 = t_of_x(sector, w, x_1)
    t_prod = t_of_x(sector, w, x_prod)
    n0 = kc.n_decades(x_1, x_prod)
    segs = [(t_prod, t_1, n0, True), (t_1, t_top, 1, False)]
    (ivs, att, qe), wall = best_of(
        lambda: kc.solve_segments(model, sector, k, segs, tol, degree), REPS
    )
    return {
        "intervals": len(ivs),
        "failed": sum(1 for v in ivs if v.failed),
        "q_evals": qe,
        "wall": wall,
    }


def run_xj(model, ref, sector, w, k, x_j, x_prod, residual):
    t_j = t_of_x(sector, w, x_j)
    t_prod = t_of_x(sector, w, x_prod)
    t_top = t_of_x(sector, w, 2.0)
    x3 = x_en(sector, w, 3)
    x2 = x_en(sector, w, 2)
    cyc = [(f"e3+{i}/8", x3 + 2.0 * pi * i / 8.0) for i in range(9)]
    k_points = [("e2", x2)] + cyc
    k_stops = {lab: t_of_x(sector, w, x) for lab, x in k_points}
    k_stops["x=2"] = t_top
    out = {"x_j": x_j, "settings": {}}
    kc_cache = {}
    for d in hp.KC_DEGREES:
        for tc in hp.KC_TOLS:
            n0 = kc.n_decades(x_j, x_prod)
            segs = [(t_prod, t_j, n0, True)]
            (res, wall) = best_of(
                lambda: hy.solve_kc(model, sector, k, segs, tc, d), REPS
            )
            ivs, att, qe, log = res
            sol = kc.Solution(ivs)
            kc_cache[(d, tc)] = {
                "sol": sol,
                "summary": {
                    "intervals": len(ivs),
                    "attempts": att,
                    "failed": sum(1 for v in ivs if v.failed),
                    "q_evals": qe,
                    "wall": wall,
                    "strict": hy.strict_test(ivs, log),
                },
            }
    settings = list(hp.SETTINGS) + list(hp.VARIANT_SETTINGS)
    for st in settings:
        d, tc, tk = st[:3]
        variant = st[3] if len(st) == 4 else None
        kcd = kc_cache[(d, tc)]
        sol = kcd["sol"]
        iv_j, y_j, p_j, R_j = sol.state(t_j)
        assert abs(iv_j.tb - t_j) < 1e-15
        # the readings run: stopped at every reading point
        K = hy.run_K(
            model,
            sector,
            k,
            t_j,
            y_j,
            p_j,
            R_j,
            t_top,
            [],
            0.0,
            tk,
            stops=sorted(k_stops.values()),
            variant=variant,
        )
        # the cost run: no reading stops
        Kc_run, Kwall = best_of(
            lambda: hy.run_K(
                model,
                sector,
                k,
                t_j,
                y_j,
                p_j,
                R_j,
                t_top,
                [],
                0.0,
                tk,
                variant=variant,
                record_steps=False,
            ),
            REPS,
        )
        J = hy.Joined(model, sector, k, t_j, sol, K)

        def read_x(t):
            r = J.read(t)
            rr = ref.at_z(expm1(t))
            return r, rr

        rows = {}
        for lab, x in k_points + [("x_j", x_j), ("x=2", 2.0)]:
            t = t_j if lab == "x_j" else (t_top if lab == "x=2" else k_stops[lab])
            if K["status"] != "ok" and t > t_j:
                rows[lab] = None
                continue
            r, rr = read_x(t)
            rows[lab] = {
                "x": float(rr["x"]),
                "e_alpha": ep.rel_err(r["omega"], rr["omega"]),
                "e_dlnM": ep.dlnM_err(r["dlnM"], rr),
                "R": r["R"],
                "rho_ref": rr["rho"],
            }
        # the phase errors
        r3, rr3 = read_x(k_stops["e3+0/8"]) if K["status"] == "ok" else (None, None)
        rj, rrj = read_x(t_j)
        rp, rrp = read_x(t_prod)

        def E(ra, rra, rb, rrb):
            return float(mp.mpf(rb["R"] - ra["R"]) - (rra["rho"] - rrb["rho"]))

        phase = {
            "e3_to_xj": E(r3, rr3, rj, rrj) if r3 else None,
            "e3_to_xprod": E(r3, rr3, rp, rrp) if r3 else None,
            "xj_to_e3": E(rj, rrj, r3, rr3) if r3 else None,
        }
        # the admixture over x(e2) <= x <= x_j, on K's genuine steps
        win = [s for s in K["steps"] if t_j <= s[0] <= k_stops["e2"]]
        stride = max(1, -(-len(win) // ADMIX_MAX_POINTS))
        pts, ts, ys, ths = [], [], [], []
        for t, y, p, R in win[::stride]:
            r = hy.reading(model, sector, k, t, y, p, R)
            rr = ref.at_z(expm1(t))
            pts.append(
                (
                    float(rr["x"]),
                    ep.rel_err(r["omega"], rr["omega"]),
                    rr["x"] + rr["rho"],
                )
            )
            ts.append(t)
            ys.append(y)
            ths.append((x_j - x_exact(sector, w, t)) + (R - R_j))
        adm, npts = admixture_s03(ref, pts)
        adm_self, rms_self, _ = hy.fit_2theta(ts, ys, ths)
        # cycles and steps per cycle, x_j -> 2 (prompt 16's measure)
        r_end = ref.at_z(expm1(t_top))
        cycles = float(
            (rrj["x"] + rrj["rho"] - r_end["x"] - r_end["rho"]) / (2 * mp.pi)
        )
        out["settings"][hp.skey(st)] = {
            "kc": kcd["summary"],
            "K": {
                "status": K["status"],
                "steps": Kc_run["nsteps"],
                "steps_readings_run": K["nsteps"],
                "nfev": Kc_run["nfev"],
                "njev": Kc_run["njev"],
                "q_evals": Kc_run["q_evals"],
                "wall": Kwall,
                "cycles": cycles,
                "steps_per_cycle": Kc_run["nsteps"] / cycles,
            },
            "rows": rows,
            "phase": phase,
            "delta_j": rows["x_j"]["e_alpha"],
            "admixture": adm,
            "admixture_points": npts,
            "admixture_self": adm_self,
            "admixture_self_rms": rms_self,
            "cost": {
                "hybrid_wall": kcd["summary"]["wall"] + Kwall,
                "hybrid_q": kcd["summary"]["q_evals"] + Kc_run["q_evals"],
                "residual_wall": residual["wall_seconds_best"],
                "residual_evals": residual["integrand_evaluations"],
            },
        }
    return out


def cell_lines(key, xj_lab, c):
    out = []
    for sk, v in c["settings"].items():
        K = v["K"]
        rows = v["rows"]

        def f(lab):
            r = rows.get(lab)
            if r is None:
                return f"{lab}: K failed"
            return f"{lab}: a {r['e_alpha']:+.2e} M {r['e_dlnM']:+.2e}"

        ho = [rows[f"e3+{i}/8"] for i in range(9) if rows.get(f"e3+{i}/8")]
        worst_a = max((abs(r["e_alpha"]) for r in ho), default=float("nan"))
        worst_m = max((abs(r["e_dlnM"]) for r in ho), default=float("nan"))
        ph = v["phase"]
        adm = "n/a" if v["admixture"] is None else f"{v['admixture']:.3e}"
        ads = "n/a" if v["admixture_self"] is None else f"{v['admixture_self']:.3e}"
        st = v["kc"]["strict"]
        out.append(
            f"{key} xj={xj_lab} ({c['x_j']:.6g}) {sk}: Kc {v['kc']['intervals']} iv ({v['kc']['attempts']} att, {v['kc']['failed']} failed, "
            f"maxcond {st['max_cond_accepted']:.2e}, strict {st['holds']}) | K {K['status']} steps {K['steps']} cycles {K['cycles']:.4g} "
            f"steps/cycle {K['steps_per_cycle']:.4g} Q {K['q_evals']} | delta_j {v['delta_j']:+.3e} admixture {adm} (n={v['admixture_points']}) "
            f"self-fit {ads} | hand-over worst |a| {worst_a:.2e} |M| {worst_m:.2e}"
        )
        out.append(
            "    "
            + " | ".join(f(lab) for lab in ("e2", "e3+0/8", "e3+8/8", "x_j", "x=2"))
            + " | E(e3->xj) "
            + ("—" if ph["e3_to_xj"] is None else f"{ph['e3_to_xj']:+.2e}")
            + " E(e3->xprod) "
            + ("—" if ph["e3_to_xprod"] is None else f"{ph['e3_to_xprod']:+.2e}")
            + " E(xj->e3) "
            + ("—" if ph["xj_to_e3"] is None else f"{ph['xj_to_e3']:+.2e}")
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector")
    ap.add_argument("--w")
    ap.add_argument("--xj")
    args = ap.parse_args()
    filtered = any(v is not None for v in (args.sector, args.w, args.xj))
    s01 = json.loads((hp.EXACT_PHASE_OUT / "s01_references.json").read_text())
    s02 = json.loads((hp.EXACT_PHASE_OUT / "s02_control_and_Lx.json").read_text())
    xp = s01["x_prod"]["k=1e+05/Mpc"]
    x_prod = {"T": float(xp["x_prod_T"]), "G": float(xp["x_prod_G"])}
    t0 = time.perf_counter()
    lines, results = [], {}
    for label, w in ep.W_CASES:
        if args.w is not None and args.w != label:
            continue
        for sector in ep.SECTORS:
            if args.sector is not None and args.sector != sector:
                continue
            key = f"{sector} w={label}"
            model = ep.ConstWModel(w)
            k = ep.k_for(sector, w)
            ref = ep.Reference(sector, w)
            residual = s02["results"][key]["cost"]["x_prod"]["production_residual"]
            hand = {f"x(e{n})": x_en(sector, w, n) for n in (2, 3, 4, 5, 6)}
            alone = {}
            for d in hp.KC_DEGREES:
                for tc in hp.KC_TOLS:
                    alone[f"{d}:{tc:g}"] = kc_alone_from_e3(
                        model, sector, w, k, x_prod[sector], d, tc
                    )
            cells = {}
            for xl in XJ_LABELS:
                if args.xj is not None and args.xj != xl:
                    continue
                x_j = 1.0e3 if xl == "1e3" else x_en(sector, w, int(xl[1]))
                c = run_xj(model, ref, sector, w, k, x_j, x_prod[sector], residual)
                cells[xl] = c
                ls = cell_lines(key, xl, c)
                lines.extend(ls)
                print("\n".join(ls), flush=True)
            results[key] = {"hand_over_x": hand, "kc_alone_e3": alone, "cells": cells}
            if not filtered:
                print(f"{key}: {time.perf_counter() - t0:.1f} s", flush=True)
    if filtered:
        return
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    hp.write_json(
        "p1_standins.json",
        {
            "x_prod": x_prod,
            "settings": [hp.skey(s) for s in hp.SETTINGS + hp.VARIANT_SETTINGS],
            "results": results,
            "wall_seconds": wall,
        },
        PROV,
    )
    hp.write_text("p1_standins.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
