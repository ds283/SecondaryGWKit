"""
handover prompt 29a, Part A: one (cosmology, k). Prompt 28a's d28a_prod.run_cell, unedited, with its points, tops, tolerances,
envelopes and readings; and, added round it in this process:

1. on the two QCD cosmologies, 26 further fixed depths (Q3): 8 across the one grid interval that holds N = 1.5, at (j + 1/2)/8 of it in
   log(1+z), and N = 1.275, 1.3, ..., 1.725 (18, without 1.5). Depths are rounded to five decimals, which is what ExitTimes can name.
   28a's reading on a refined grid (density) is not taken at them;
2. the rows that 28a's `worst` reduces to one number, kept whole, for the worst in any band of redshift (Q5, Q6): OUT.rows.npz;
3. on QCD_Cosmology (Q6), (a) and (b) read a second time with the three numerical-side splines (f, T, dT/dz) built piece by piece between
   the cosmology's declared points: the same make_interp_spline on the same samples, cut at the points. The interval that holds a point
   is read by extending the piece on the reading's own side of the point.

No value of 28a's readings is changed: `worst`, `readings_a_b` and `density` are wrapped and call the originals.

    python -B a29a_cell.py --model LambdaCDM|QCD_Cosmology|QCD_Consistent --k K_INV --out PATH.json [--offlist] [--no-fine]
"""

import argparse
import sys
import time
import traceback
import warnings
from math import expm1, log, log1p
from pathlib import Path

import h29a_common as H
import numpy as np

N0 = 1.5
ACROSS = 8
SCAN = tuple(round(1.275 + 0.025 * j, 3) for j in range(19) if j != 9)
KEEP = {  # rows kept: name -> (the key whose unfiltered `worst` marks them, a key only they have, columns)
    "a": ("err", "err", ("z", "N", "err", "ref_own")),
    "solver": ("T", "above_switch", ("z", "N", "T", "dT")),
    "consumer": ("T", "spline_only_T", ("z", "N", "T", "dT", "ref_T", "ref_dT")),
    "c": ("T", "own_T", ("z", "T", "dT", "own_T", "own_dT", "ref_T", "ref_dT")),
    "split": ("lnM", "rep_T", ("z", "N", "lnM", "dlnM", "phi", "omega", "rep_T", "rep_dT")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=H.MODELS, required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offlist", action="store_true")
    ap.add_argument("--no-fine", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    t0 = time.time()
    name = H.seam(a.model)
    import d28a_prod as A
    from scipy.interpolate import make_interp_spline

    from ComputeTargets.BackgroundModel import BREAK_POINT_ALL, BREAK_POINT_DISCONTINUITY, _cosmology_break_points
    from ComputeTargets.QuadSource import source_function

    P, p2, C = A.P, A.p2, A.C
    if a.offlist == (a.k in p2.K_INV_MPC):
        raise SystemExit("a k of production's list needs no --offlist; any other k needs it")
    bundles = {}
    real_bundle = p2.model_bundle
    p2.model_bundle = lambda n: bundles.setdefault(n, real_bundle(n))
    M = p2.model_bundle(name)
    junction = H.check_junction(a.model, M["cosmo"])
    nodes = sorted((float(z.z) for z in M["grid"]), reverse=True)
    kw, kx, _ = p2.exit_times(M["cosmo"], M["units"], a.k)
    kxs = C.ExitTimes(kx, M["cosmo"])
    depth = lambda z: A.efolds(M["model"], kw.k, z)
    z_mid = kxs.depth(N0)
    i = next(j for j, z in enumerate(nodes) if z < z_mid)
    hi, lo = log1p(nodes[i - 1]), log1p(nodes[i])
    fine = []
    if a.model != "LambdaCDM" and not a.no_fine:
        fine = [round(depth(expm1(hi + (lo - hi) * (j + 0.5) / ACROSS)), 5) for j in range(ACROSS)] + list(SCAN)
        fine = [n for n in fine if n not in A.FIXED_N]
        assert len(set(fine)) == ACROSS + len(SCAN) and all(float(C.depth_name(n)[len(C.SUBH):]) == n for n in fine)
    first = A.FIXED_N
    A.FIXED_N = tuple(sorted({*first, *fine}))

    rows, state = {}, dict(density=False, key=None)
    real_worst, real_ab, real_density, real_c = P.worst, P.readings_a_b, A.density, A.read_c_at_top
    u_all = sorted(float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL))
    u_disc = {float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_DISCONTINUITY)}

    def worst(rs, key, where=None):
        if where is None and not state["density"] and rs:
            for what, (mark, only, cols) in KEEP.items():
                if key == mark and only in rs[0]:
                    rows[f"{state['key']}|{what}"] = np.array([[r[c] for c in cols] for r in rs], dtype=float)
        return real_worst(rs, key, where)

    def pieces(us, ys):
        """The consumer's own spline on each run of samples between declared points, and its largest relative reach past its ends."""
        cuts = [-np.inf, *u_all, np.inf]
        us, ys = np.array(us), np.array(ys)
        order = np.argsort(us)
        us, ys = us[order], ys[order]
        out = []
        for p, q in zip(cuts, cuts[1:]):
            m = (us > p) & (us < q)
            k = min(3, int(m.sum()) - 1)
            out.append((p, q, make_interp_spline(us[m], ys[m], k=k) if k >= 1 else None, int(m.sum())))
        return out

    def read(ps, u):
        for p, q, s, n in ps:
            if p < u <= q:
                return float(s(u)) if s is not None else float("nan")

    def split(M, k, nn, reps, env, fns, qs):
        """(a) and (b) with the numerical-side splines cut at the declared points, at 28a's own readings."""
        model, f = M["model"], M["model"].functions
        i_sw, top = nn.index(fns.crossover_z), nn[0]
        region = sorted(((float(v.z.z), float(v.source)) for v in qs.values), reverse=True)
        src = pieces([log1p(z) for z, _ in region], [s for _, s in region])
        held = nn[: i_sw + 1 + A.HANDOVER_OVERLAP_NODES]
        T = pieces([log1p(z) for z in held], [reps["prod"].at(z)[0] for z in held])
        dT = pieces([log1p(z) for z in held], [reps["prod"].at(z)[1] for z in held])
        ra, rb = [], []
        above = [z for z, _ in region if z >= fns.crossover_z]
        for za, zb in zip(above[:-1], above[1:]):
            z = P.log_mid(za, zb)
            Tt, Pt = reps["tight"].at(z) if z <= top else (1.0, 0.0)
            ref = source_function(Tt, Tt, Pt, Pt, z, f.wBackground(z))["source"]
            e = env(z, "f", ref)
            inside = [u for u in u_all if log1p(zb) < u < log1p(za)]
            ra.append((z, abs(read(src, log1p(z)) - ref) / e, abs(float(qs.functions.source(z)) - ref) / e, len(inside)))
        for za, zb in zip(nn[:i_sw], nn[1 : i_sw + 1]):
            z = P.log_mid(za, zb)
            Tt, Pt = reps["tight"].at(z)
            eT, eP = env(z, "T", Tt), env(z, "P", (1.0 + z) * Pt)
            inside = [u for u in u_all if log1p(zb) < u < log1p(za)]
            rb.append((z, abs(read(T, log1p(z)) - Tt) / eT, (1.0 + z) * abs(read(dT, log1p(z)) - Pt) / eP,
                       abs(float(fns.T(z)) - Tt) / eT, (1.0 + z) * abs(float(fns.dT_dz(z)) - Pt) / eP, len(inside)))
        rows[f"{state['key']}|split_a"] = np.array(ra)
        rows[f"{state['key']}|split_b"] = np.array(rb)
        rows[f"{state['key']}|split_sizes"] = np.array([[p, q, n] for p, q, _, n in src] + [[p, q, n] for p, q, _, n in T])

    def readings_a_b(M, k, kx, stop, grid_desc, nn, reps, env, fns, qs):
        if not state["density"]:
            state["key"] = repr(float(stop))
        out = real_ab(M, k, kx, stop, grid_desc, nn, reps, env, fns, qs)
        if not state["density"] and a.model == "QCD_Cosmology":
            split(M, k, nn, reps, env, fns, qs)
        return out

    def read_c(M, proxy, kx, kxs, kw, k, z, T, Tp, num, nn, reps, today_z, info, z_e, top, keep_intervals):
        state["key"] = f"{float(z)!r}@{top}"
        try:
            return real_c(M, proxy, kx, kxs, kw, k, z, T, Tp, num, nn, reps, today_z, info, z_e, top, keep_intervals)
        finally:
            state["key"] = repr(float(z))

    z_fine = {float(kx.z_exit - (kx.z_exit - kxs.depth(n))) for n in fine}

    def density(*args):
        if float(args[6]) in z_fine:
            return {"not_taken": "a depth of the fine scan"}
        state["density"] = True
        try:
            return real_density(*args)
        finally:
            state["density"] = False

    P.worst, P.readings_a_b, A.density, A.read_c_at_top = worst, readings_a_b, density, read_c
    try:
        rec = A.run_cell(name, a.k)
    except Exception as exc:  # noqa: BLE001
        rec = dict(model=name, k_inv_Mpc=a.k, status="raised", error=f"{type(exc).__name__}: {exc}", notes=list(getattr(exc, "__notes__", [])), traceback=traceback.format_exc())
    rec["offlist"] = a.offlist
    rec["added_29a"] = dict(
        cosmology=a.model, junction=junction, grid_nodes=len(nodes), grid_top=nodes[0], fine=sorted(fine),
        interval_of_1p5=dict(z_above=nodes[i - 1], z_below=nodes[i], N_above=depth(nodes[i - 1]), N_below=depth(nodes[i])),
        intervals_from_1p25_to_1p75=sum(kxs.depth(1.75) < z < kxs.depth(1.25) for z in nodes) + 1,
        declared=[dict(u=u, z=expm1(u), discontinuity=u in u_disc, N=depth(expm1(u))) for u in u_all],
        columns={k: v[2] for k, v in KEEP.items()} | dict(
            split_a=("z", "split", "as today", "points inside"), split_b=("z", "split T", "split dT", "T as today", "dT as today", "points inside"),
            split_sizes=("from u", "to u", "samples")),
        provenance=H.provenance(__file__), wall=time.time() - t0)
    if rec["status"] == "ok":
        place = {}
        for p in rec["points"]:
            s = p["switch"]
            up, dn = log1p(s["z_above_sw"]), log1p(s["z_sw"])
            place[repr(p["z"])] = (up - log1p(p["z"])) / (up - dn)
        rec["added_29a"]["place_in_interval_from_above"] = place
    out = Path(a.out)
    np.savez_compressed(out.with_suffix(".rows.npz"), **{k: v.astype(np.float64) for k, v in rows.items()})
    C.write_json(out, rec)
    print(f"{a.model} k={a.k:.6e}: {rec['status']} {rec.get('error', '')} {len(rec.get('points', []))} points, {time.time() - t0:.0f} s", flush=True)
    sys.exit(0 if rec["status"] == "ok" else 3)


if __name__ == "__main__":
    main()
