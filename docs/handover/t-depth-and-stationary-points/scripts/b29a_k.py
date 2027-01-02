"""
handover prompt 29a, Part B, first stage: one (cosmology, k). What the count needs from a k, and nothing of a triangle.

1. The exact phases' rates alpha = dtheta/dlog(1+z), T's with its top at 1 and G's with its top at -1, on the source grid's nodes
   and FINE - 1 points between each two, at both sides of every declared break point.
2. T's hand-overs: today's stop (p2_backgrounds.numeric_T_stop) and its switch node, and z_eN for N = 1 to 3.5 in steps of 0.25
   (and 1.5), each with its switch node (ComputeTargets.handover).
3. Every response's row of G today: numerical, on the phase, or mixed with its crossover; prompt 27's q2q3_geometry.run_k,
   unedited, which runs production's numerical G for every source above z_e4 and production's own assembly and classifier.

    python -B b29a_k.py --model LambdaCDM|QCD_Cosmology|QCD_Consistent --k-index I --out PATH.npz
"""

import argparse
import contextlib
import io
import json
import sys
import time
from math import expm1, log, log1p
from pathlib import Path

import h29a_common as H
import numpy as np

FINE = 16
SIDE = 1e-9  # in log(1+z), the reading point on each side of a declared point
DEPTHS = tuple(round(1 + 0.25 * i, 2) for i in range(11))
Q_SHA = "7c6c0d36b44e0ac37b99b238b96412019e734141933e61d7d157b7d90d7caa03"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=H.MODELS, required=True)
    ap.add_argument("--k-index", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-rows", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    name = H.seam(a.model)
    import d28a_common as C
    import p2_backgrounds as p2

    from ComputeTargets.BackgroundModel import BREAK_POINT_ALL, _cosmology_break_points
    from ComputeTargets.exact_phase import build_exact_phase
    from ComputeTargets.handover import handover_switch_node

    k_inv = float(p2.K_INV_MPC[a.k_index])
    M = p2.model_bundle(name)
    junction = H.check_junction(a.model, M["cosmo"])
    kw, kx, _ = p2.exit_times(M["cosmo"], M["units"], k_inv)
    kxs = C.ExitTimes(kx, M["cosmo"])
    k = kw.k
    src = sorted((float(z.z) for z in M["grid"]), reverse=True)
    points = sorted(float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL))
    un = np.array([log1p(z) for z in reversed(src)])
    u = np.unique(np.concatenate([un[:-1] + (un[1:] - un[:-1]) * j / FINE for j in range(FINE)] + [un[-1:]] + [np.array([p - SIDE, p + SIDE]) for p in points]))
    rec = dict(u=u, declared=np.array(points), src=np.array(src))
    dom = {}
    for sector, top in (("Tk", 1), ("Gk", -1)):
        with C.top_efolds(top):
            phase = build_exact_phase(M["model"], kxs, sector, M["model"].z_sample)
        lo, hi = phase.domain_t
        dom[sector] = [lo, hi]
        out = np.full(len(u), np.nan)
        for j, x in enumerate(u):
            if lo <= x <= hi:
                out[j] = phase.read_t(float(x)).alpha
        rec["alpha_" + sector] = out
        rng = np.random.default_rng(29)  # held out of the table, for the count's check of its interpolant
        xs = np.sort(rng.uniform(max(lo, u[0]), hi, 400))
        rec["held_u_" + sector] = xs
        rec["held_alpha_" + sector] = np.array([phase.read_t(float(x)).alpha for x in xs])
    rec["N"] = np.array([log((1 + expm1(x)) * k / M["model"].functions.Hubble(expm1(x))) for x in u])
    with contextlib.redirect_stdout(io.StringIO()):
        today = float(p2.numeric_T_stop(M["model"], M["grid"], kx)["z"])
    nodes = list(M["grid"])
    switch = lambda z: float(getattr(handover_switch_node(z, nodes), "z"))
    stops = {"today": (today, switch(today))}
    for n in DEPTHS:
        z = kx.z_exit - (kx.z_exit - kxs.depth(n))
        stops[f"{n:g}"] = (float(z), switch(z))
    rec["z_e0"] = np.array(float(kx.z_exit))
    t1 = time.time()
    meta = dict(model=a.model, k_index=a.k_index, k_inv_Mpc=k_inv, k=float(k), junction=junction, stops=stops, domains=dom, FINE=FINE, seconds_tables=t1 - t0)
    if not a.no_rows:
        geom = H.REPO / "docs/handover/g-policy/scripts"
        assert H.sha(geom / "q2q3_geometry.py") == Q_SHA
        sys.path.insert(0, str(geom))
        import q2q3_geometry as Q

        Q.check_rule_constants()
        Q._build_state("prod-lcdm" if name == "LambdaCDM" else "prod-qcd")
        H.check_junction(a.model, Q._STATE["cosmology"])
        mine = np.array([z.z for z in sorted(Q._STATE["src"], key=lambda z: -z.z)])
        assert len(mine) == len(src), (len(mine), len(src))
        meta["grid_difference"] = float(np.max(np.abs(mine / np.array(src) - 1)))
        with contextlib.redirect_stdout(io.StringIO()):
            res = Q.run_k((a.k_index, k_inv))
        rows = [r for r in res["rows"]]
        assert all((r["type"], r["quality"], r["crossover"]) == (r["rule_type"], r["rule_quality"], r["rule_crossover"]) for r in rows)
        consumed = [r for r in rows if r["z_r"].z < mine[10]]
        meta["rows"] = [dict(z_r=float(r["z_r"].z), type=r["type"], quality=r["quality"], crossover=r["crossover"]) for r in consumed]
        meta["source_max"] = float(mine[10])
        meta["seconds_rows"] = time.time() - t1
    meta["provenance"] = H.provenance(__file__)
    rec["meta"] = np.array(json.dumps(H.clean(meta)))
    out = Path(a.out)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.replace(out)
    print(f"{a.model} {k_inv:.4e}: ok {len(u)} points, tables {t1 - t0:.0f} s, all {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
