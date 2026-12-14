"""
Prompt 17, Part 1 (§2.2): where the K_c solve can start, on prompt 16's constant-w stand-ins.

Per cell (sector x w x x_top x nominal top-interval 2 omega L x degree x tolerance), one solve over
[x_top, x_prod] (terms.md §1.1):
- the top interval [x_top, x_top + Lambda/2], solved once and never bisected;
- the rest, [x_1, x_prod], one interval per decade of x, uniform in t, bisected to 6 levels.
The readings are terms.md §3.1's: e_alpha and the dlnM_dz error at x_top, 1.5, 2 and 10 x_top; the
phase error E in production's form (R anchored at x_top against the reference's) at the same points
and at x_prod; the top interval's acceptance, conditioning, Newton steps, actual 2 omega L, and its
normal-form coefficient.

Also: production's hand-over points in x at each w (x_T, x_G at e^3, e^4, e^6 and one cycle below
e^3).

Run everything (writes out/p1_domain.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p1_domain.py
Re-run a selection (prints its lines; writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/p1_domain.py \
        --sector T --w 2/9 --xtop xT3 --L 100 --degree 24
"""

import argparse
import json
import sys
import time
from math import exp, expm1, log1p, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import cd_common as cd  # noqa: E402
import kc_solver as kc  # noqa: E402
import ep_common as ep  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = cd.launch_provenance(
    SCRIPT, imports=("kc_solver.py", "ep_common.py", "s04_Kc.py")
)

X_TOP_BASE = (2.0, 4.0, 6.0, 8.0, 9.4, 10.0, 11.6, 13.0, 15.0, 18.0, 20.0, 25.0)
LAMBDAS = (10.0, 30.0, 100.0, 300.0, 1000.0)
DEGREES = (24, 32)
READ_MULT = (1.0, 1.5, 2.0, 10.0)


def handover_x(w):
    """x_G(e^n) = 2 e^n/(1+3w), x_T = c_s x_G; and one cycle (2 pi) below e^3."""
    wf = float(w)
    out = {}
    for n in (3, 4, 6):
        xg = 2.0 * exp(n) / (1.0 + 3.0 * wf)
        out[f"x_G(e{n})"] = xg
        out[f"x_T(e{n})"] = sqrt(wf) * xg
    out["x_G(e3)+2pi"] = out["x_G(e3)"] + 2.0 * pi
    out["x_T(e3)+2pi"] = out["x_T(e3)"] + 2.0 * pi
    return out


def x_top_list(w):
    h = handover_x(w)
    xs = set(X_TOP_BASE) | {h["x_T(e3)"], h["x_G(e3)"]}
    return sorted(xs, reverse=True), h


def x_prod_values():
    s01 = json.loads((cd.EXACT_PHASE_OUT / "s01_references.json").read_text())
    xp = s01["x_prod"]["k=1e+05/Mpc"]
    return {"T": float(xp["x_prod_T"]), "G": float(xp["x_prod_G"])}


def run_cell(model, ref, sector, w, k, x_top, Lam, degree, tol, x_prod):
    t_top = log1p(ep.z_of_x(sector, w, x_top))
    x_1 = x_top + 0.5 * Lam
    t_1 = log1p(ep.z_of_x(sector, w, x_1))
    t_prod = log1p(ep.z_of_x(sector, w, x_prod))
    n0 = kc.n_decades(x_1, x_prod)
    ivs, attempts, q_evals = kc.solve_segments(
        model,
        sector,
        k,
        [(t_prod, t_1, n0, True), (t_1, t_top, 1, False)],
        tol,
        degree,
    )
    sol = kc.Solution(ivs)
    top = ivs[-1]
    assert abs(top.tb - t_top) < 1e-15 and abs(top.ta - t_1) < 1e-15
    f = model.functions

    def read(t):
        z = expm1(t)
        s = exp(t)
        iv, y, p, R = sol.state(t)
        A = ep.leading(model, sector, k, z)
        eps = f.epsilon(z)
        if sector == "T":
            dlnM = (
                -eps / (2.0 * s)
                + 1.5 * (1.0 + f.wPerturbations(z)) / s
                - 0.5 * (p - 1.0) / s
            )
        else:
            dlnM = -eps / (2.0 * s) - 0.5 * (p - 1.0) / s
        return iv, sqrt(A) * float(np.exp(y)), dlnM, R

    r_top = ref.at_z(expm1(t_top))
    _, _, _, R_top = read(t_top)
    pts = [(m, m * x_top) for m in READ_MULT] + [("x_prod", x_prod)]
    readings = []
    for lab, x in pts:
        t = t_top if lab == 1.0 else log1p(ep.z_of_x(sector, w, x))
        z = expm1(t)
        r = ref.at_z(z)
        iv, om, dM, R = read(t)
        E = float(mp.mpf(R - R_top) - (r_top["rho"] - r["rho"]))
        readings.append(
            {
                "at": lab,
                "x": float(r["x"]),
                "e_alpha": ep.rel_err(om, r["omega"]),
                "e_dlnM": ep.dlnM_err(dM, r),
                "E": E,
                "in_top_interval": iv is top,
                "interval_failed": bool(iv.failed),
            }
        )
    # the normal-form coefficient on the top interval's nodes: Q_z = A + C, and Q_x ~ Q_z - {x,z}/2
    qz = np.array([A + C for A, C in top.QA])
    qx = np.array(
        [
            A + C - 0.5 * ep.schwarzian_x_z_only(model, sector, expm1(t))
            for (A, C), t in zip(top.QA, top.t)
        ]
    )
    rest = ivs[:-1]
    return {
        "sector": sector,
        "x_top": x_top,
        "Lambda": Lam,
        "degree": degree,
        "tol": tol,
        "x_1": x_1,
        "top": {
            "accepted": top.accepted,
            "converged": top.converged,
            "newton_steps": top.newton_steps,
            "cond": top.cond,
            "residual": top.res,
            "trailing": top.trailing,
            "two_phase": top.two_phase,
            "two_min_alpha_L": top.two_omega_L,
            "L_t": top.L,
            "Qz_min": float(np.min(qz)),
            "Qz_max": float(np.max(qz)),
            "Qx_min": float(np.min(qx)),
            "turning_point": bool(np.min(qz) <= 0.0 or np.min(qx) <= 0.0),
        },
        "rest": {
            "intervals": len(rest),
            "accepted": sum(1 for v in rest if v.accepted),
            "attempts": attempts - 1,
            "newton_steps": [v.newton_steps for v in rest],
            "max_cond": max((v.cond for v in rest), default=0.0),
        },
        "q_evaluations": q_evals,
        "readings": readings,
    }


def cell_line(key, c):
    tp = c["top"]
    rs = c["rest"]
    head = (
        f"{key} x_top={c['x_top']:.6g} 2wL={c['Lambda']:g} deg={c['degree']} tol={c['tol']:.0e}: "
        f"top x {c['x_top']:.4g}..{c['x_1']:.4g} acc={tp['accepted']} newton={tp['newton_steps']} "
        f"cond={tp['cond']:.3e} trail={tp['trailing']:.1e} 2phase={tp['two_phase']:.4g} 2minaL={tp['two_min_alpha_L']:.4g} "
        f"Qz_min={tp['Qz_min']:+.3e} Qx_min={tp['Qx_min']:+.3e} turning={tp['turning_point']} "
        f"| rest {rs['accepted']}/{rs['intervals']} accepted ({rs['attempts']} attempts) maxcond={rs['max_cond']:.2e}"
    )
    cols = []
    for r in c["readings"]:
        lab = "x_prod" if r["at"] == "x_prod" else f"{r['at']:g}x"
        cols.append(
            f"{lab}: a {r['e_alpha']:+.3e} M {r['e_dlnM']:+.3e} E {r['E']:+.3e}"
        )
    return [head, "    " + " | ".join(cols)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector")
    ap.add_argument("--w")
    ap.add_argument("--xtop", help="a number, or xT3 / xG3 for x_T(e^3) / x_G(e^3)")
    ap.add_argument("--L", type=float)
    ap.add_argument("--degree", type=int)
    args = ap.parse_args()
    filtered = any(
        v is not None for v in (args.sector, args.w, args.xtop, args.L, args.degree)
    )
    x_prod = x_prod_values()
    t0 = time.perf_counter()
    lines, results, hand = [], {}, {}
    for label, w in ep.W_CASES:
        if args.w is not None and args.w != label:
            continue
        xs, h = x_top_list(w)
        hand[label] = h
        if not filtered:
            lines.append(
                f"hand-over w={label}: "
                + "  ".join(f"{n}={v:.6g}" for n, v in h.items())
            )
        for sector in ep.SECTORS:
            if args.sector is not None and args.sector != sector:
                continue
            key = f"{sector} w={label}"
            model = ep.ConstWModel(w)
            k = ep.k_for(sector, w)
            ref = ep.Reference(sector, w)
            cells = []
            for x_top in xs:
                if args.xtop is not None:
                    want = {"xT3": h["x_T(e3)"], "xG3": h["x_G(e3)"]}.get(
                        args.xtop, None
                    )
                    want = float(args.xtop) if want is None else want
                    if x_top != want:
                        continue
                for Lam in LAMBDAS:
                    if args.L is not None and Lam != args.L:
                        continue
                    for degree in DEGREES:
                        if args.degree is not None and degree != args.degree:
                            continue
                        for tol in cd.TOLS:
                            c = run_cell(
                                model,
                                ref,
                                sector,
                                w,
                                k,
                                x_top,
                                Lam,
                                degree,
                                tol,
                                x_prod[sector],
                            )
                            cells.append(c)
                            ls = cell_line(key, c)
                            lines.extend(ls)
                            if filtered:
                                print("\n".join(ls), flush=True)
            results[key] = cells
            if not filtered:
                print(
                    f"{key}: {len(cells)} cells, {time.perf_counter() - t0:.1f} s",
                    flush=True,
                )
    if filtered:
        return
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    cd.write_json(
        "p1_domain.json",
        {
            "x_prod": x_prod,
            "x_top_base": X_TOP_BASE,
            "lambdas": LAMBDAS,
            "degrees": DEGREES,
            "tols": cd.TOLS,
            "handover_x": hand,
            "results": results,
            "wall_seconds": wall,
        },
        PROV,
    )
    cd.write_text("p1_domain.txt", lines, PROV)
    print(lines[-1])


if __name__ == "__main__":
    main()
