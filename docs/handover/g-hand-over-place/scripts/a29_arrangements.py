"""
handover prompt 29, Part A item 2: which representation each (k, z_response) row uses under today's
arrangement and under the candidates of the prompt's section 0.3. Ray-free, no datastore.

The successor of docs/handover/g-policy/scripts/q2q3_geometry.py (a record, imported unchanged and
hash-checked): its scopes, grids, exit times and policy-free rule. One production-level numerical
run per (k, z_source), made by numeric_with_phase_cut's undecorated function exactly as q2q3 makes
it, serves every arrangement; its dense solution is the run's own, taken where the production stop
search receives it.

THE SETTINGS. The prompt lists four (stop, switch, cut, sample limit). The code has a fifth, which
the prompt's table folds into the first: how deep a numerical run is SAMPLED. In "stop" mode the
run does not end at its stop. It ends on an event at z_e6 (numeric_with_phase_cut.stop_event), and
its samples down to there are stored and assembled. So each candidate is formed in two readings:

  joined(N)/6      the four settings at N; runs stored to z_e6, as the code does today
  joined(N)/N      the same, and the runs end at z_eN (event at z_eN, the event's own formula)
  shifted(N)/6     stop: first maximum below N; switch N+0.5; cut N+1; limit min(N, stop); to z_e6
  shifted(N)/N+3   the same, runs stored to N+3 (today's 3 to 6 window, moved whole)
  today/6          today; shifted(3) must equal it at both storage depths, node by node
Ending the stored samples at N or N+3 is a stand-in approved for Part A by the laptop session,
2026-12-22, because the prompt's section 0.1 takes a run to end at its stop.

SENSITIVITY CONTROLS, at every N and every k, from joined(N)/N:
  ctl-overlap(N)   the runs' end moved below the next response node under z_eN: exactly one row per
                   k must become `mixed`
  ctl-hole(N)      the runs' end moved above the next response node over z_eN: exactly one row per
                   k must lose all data at every source that had only numerical data (the
                   production assembly raises)
  ctl-tie(N)       the hand-over put exactly on the next response node under z_eN: shows what the
                   inclusive comparisons do with a node AT the depth

Assembly is assemble_GkSource_values._function and the crossover _classify_crossover. Both depend
on a row's coverage alone, so arrangements with one coverage for a row share one call.

Output: <out>.jsonl.gz and <out>.json (per-k summary).
The .jsonl.gz can be recounted without this script. Line 1 is the header, with the grids: `source_z`
and `response_z`, descending, and `consumed_below`. Then one line per (k, arrangement, row): `r`, the
index into response_z; `z_r`; `consumed`; `last`, so that the row's sources are source_z[0..last]; and
`num` and `ph`, the inclusive ranges [i, j] into source_z holding numerical and phase values. The
rest is what production's assembly and classifier returned (type, quality, cross) and counts.
"""

import argparse
import contextlib
import gzip
import hashlib
import importlib
import io
import json
import multiprocessing
import sys
import time
from collections import Counter, defaultdict
from math import expm1, log, log1p, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GEOM_DIR = REPO / "docs/handover/g-policy/scripts"
GEOM_SHA = "7c6c0d36b44e0ac37b99b238b96412019e734141933e61d7d157b7d90d7caa03"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(GEOM_DIR / "q2q3_geometry.py") == GEOM_SHA
sys.path[:0] = [str(REPO), str(GEOM_DIR)]
import q2q3_geometry as Q  # noqa: E402

DEPTHS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
PREC = 1e-7  # config.defaults.DEFAULT_FLOAT_PRECISION, asserted in run_k
SCAN_DLOG = 2.0e-3
STOP_AGREE = 1e-3  # production's stop against the scan's: relative difference in 1+z


def dense_vec(sol, zs):
    """The derivative of the run's dense solution at descending zs, by the segment rule of
    _SegmentedDenseOutput.__call__ (the first segment whose floor is at or below z)."""
    if not hasattr(sol, "_segments"):
        return np.asarray(sol(zs))[1]
    out = np.full(len(zs), np.nan)
    todo = np.ones(len(zs), dtype=bool)
    for _, z_end, dense in sol._segments:
        m = todo & (zs >= z_end)
        if m.any():
            out[m] = np.asarray(dense(zs[m]))[1]
            todo &= ~m
    if todo.any():
        out[todo] = [sol(z)[1] for z in zs[todo]]
    return out


def scan_maxima(sol, z_hi, z_lo):
    """Every maximum of G between z_hi and z_lo: G' from negative to positive as z falls."""
    from scipy.optimize import brentq

    n = int((log1p(z_hi) - log1p(z_lo)) / SCAN_DLOG) + 2
    zs = np.expm1(np.linspace(log1p(z_hi), log1p(z_lo), n))
    zs[0], zs[-1] = z_hi, z_lo
    d = dense_vec(sol, zs)
    return [
        brentq(lambda z: float(sol(z)[1]), zs[i + 1], zs[i], xtol=1e-9, rtol=1e-13)
        for i in np.nonzero((d[:-1] < 0) & (d[1:] > 0))[0]
    ]


def ranges(mask):
    """Inclusive index ranges of a boolean mask over source_z[0..last]."""
    e = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [[int(i), int(j) - 1] for i, j in zip(e[::2], e[1::2])]


def beside(zs, z):
    """The nodes either side of z in a descending grid, a node equal to z apart, with their distance in
    log(1+z) and in units of the last place of z."""
    out = {}
    for side, pick in (("above", zs[zs > z]), ("at", zs[zs == z]), ("below", zs[zs < z])):
        if len(pick):
            v = float(pick[-1] if side == "above" else pick[0])
            out[side] = dict(z=v, dlog=log1p(v) - log1p(z), ulps=(v - z) / float(np.spacing(z)))
    return out


def run_k(args):
    k_index, k = args
    from ComputeTargets.GkNumericIntegration import (
        RHS,
        GkNumericIntegration,
        GkNumericValue,
    )
    from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
    from ComputeTargets.GkSourcePolicyData import (
        MIN_SPLINE_DATA_POINTS,
        _classify_crossover,
    )
    from ComputeTargets.GkWKBIntegration import GkWKBValue
    from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
    from config.defaults import (
        DEFAULT_FLOAT_PRECISION,
        DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_GK_NUMERIC_REL_TOLERANCE,
    )
    from MetadataConcepts import GkSourcePolicy

    assert DEFAULT_FLOAT_PRECISION == PREC
    P = importlib.import_module("Quadrature.integrators.numeric_with_phase_cut")

    t0 = time.time()
    S = Q._STATE
    src, resp, proxy, cosmology = S["src"], S["resp"], S["proxy"], S["cosmology"]
    model = proxy.get()
    kx = Q.kexit_standin(cosmology, float(k), k_index + 1, S["units"])
    zN = {
        n / 2: Q.exit_z(cosmology, float(k), n / 2) for n in range(0, 13)
    }  # 0, .5, ..., 6
    # the stored depths come from the same solver at the same arguments
    assert (zN[0], zN[3], zN[4], zN[6]) == (
        kx.z_exit,
        kx.z_exit_subh_e3,
        kx.z_exit_subh_e4,
        kx.z_exit_subh_e6,
    )
    e6 = zN[6]
    k_float = kx.k.k
    omega_sq = lambda z: Gk_omegaEff_sq(model, k_float, z)

    src_l, resp_l = list(src), list(resp)
    ns, nr = len(src_l), len(resp_l)
    r_index = {z.store_id: i for i, z in enumerate(resp_l)}
    rz = np.array([z.z for z in resp_l])

    # --- one production run per source above z_e4 (today's deepest cut, and shifted(3)'s) ---
    held = {}
    original = P.find_phase_extremum

    def capture(sol, **kw):
        held["sol"] = sol
        return original(sol, **kw)

    P.find_phase_extremum = capture
    values = {}  # source index -> {response index: (G, G')}
    stop = {}  # (source index, "today" | N) -> z_init
    walk = {N: Counter() for N in DEPTHS}
    walk_bad = []
    try:
        for i, z_s in enumerate(src_l):
            if not z_s.z > zN[4] - PREC:
                continue
            response_zs = resp.truncate(z_s, keep="lower").truncate(
                0.85 * e6, keep="higher-include"
            )
            if len(response_zs) == 0:
                continue
            out = P.numeric_with_phase_cut._function(
                proxy,
                kx,
                z_s,
                response_zs,
                initial_value=0.0,
                initial_deriv=1.0,
                RHS=RHS,
                omega_sq=Gk_omegaEff_sq,
                atol=DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
                rtol=DEFAULT_GK_NUMERIC_REL_TOLERANCE,
                delta_logz=None,
                mode="stop",
                stop_search_window_z_begin=min(zN[3], z_s.z),
                stop_search_window_z_end=e6,
                task_label="a29",
                object_label="G",
                warn_unresolved_osc=False,
                break_point_kind=GkNumericIntegration.BREAK_POINT_KIND,
            )
            values[i] = {
                r_index[z.store_id]: (out["value_sample"][j], out["deriv_sample"][j])
                for j, z in enumerate(list(response_zs)[: len(out["value_sample"])])
            }
            stop[i, "today"] = kx.z_exit - out["stop_deltaz_subh"]
            sol = held.pop("sol")
            maxima = scan_maxima(sol, min(zN[0], z_s.z), zN[4.5])
            for N in DEPTHS:
                if not z_s.z > zN[N + 1] - PREC:
                    continue
                begin = min(zN[N], z_s.z)
                scan = next((z for z in maxima if z < begin), None)
                try:
                    z = original(
                        sol,
                        start_z=begin,
                        stop_z=e6,
                        value_index=P.VALUE_INDEX,
                        deriv_index=P.DERIV_INDEX,
                        omega_sq=omega_sq,
                    )["z"]
                    how = "production"
                    if scan is None or abs((1 + z) / (1 + scan) - 1) > STOP_AGREE:
                        how = "production returned another maximum"
                except (RuntimeError, TypeError) as exc:
                    z, how = None, f"production raised {type(exc).__name__}"
                walk[N][how] += 1
                if how != "production":
                    walk_bad.append((N, z_s.z, begin, z, scan, how))
                    z = scan
                if z is None:
                    raise RuntimeError(f"no maximum: k={k} z_s={z_s.z} N={N}")
                stop[i, N] = kx.z_exit - (kx.z_exit - z)
    finally:
        P.find_phase_extremum = original

    # --- the arrangements: (cut, switch, sample limit, stop key or None for z_eN, run's end) ---
    node_below = lambda z: rz[rz < z - PREC].max()  # the next response node under z
    node_above = lambda z: rz[rz >= z - PREC].min()
    arrs = {"today/6": (zN[4], sqrt(zN[3] * zN[4]), zN[3], "today", e6)}
    for N in DEPTHS:
        z = zN[N]
        arrs[f"joined({N:g})/6"] = (z, z, z, None, e6)
        arrs[f"joined({N:g})/N"] = (z, z, z, None, z)
        s = (zN[N + 1], sqrt(zN[N] * zN[N + 1]), z, N)
        arrs[f"shifted({N:g})/6"] = (*s, e6)
        arrs[f"shifted({N:g})/N+3"] = (*s, zN[N + 3])
        arrs[f"ctl-overlap({N:g})"] = (z, z, z, None, node_below(z))
        # all four settings and the end exactly at a response node: every comparison is a tie
        t = float(node_below(z))
        arrs[f"ctl-tie({N:g})"] = (t, t, t, None, t)
        # an end strictly above the next node over z_eN: halfway to the one above that
        up = node_above(z)
        arrs[f"ctl-hole({N:g})"] = (z, z, z, None, 0.5 * (up + node_above(up * (1 + 1e-9) + 1)))

    pools = [resp.truncate(z, keep="lower") for z in src_l]
    cover, edges = {}, []
    for name, (cut, switch, limit, key, end) in arrs.items():
        num = np.zeros((ns, nr), dtype=bool)
        wkb = np.zeros((ns, nr), dtype=bool)
        for i, z_s in enumerate(src_l):
            has_run = z_s.z > cut - PREC and i in values
            if has_run:
                # the run's terminal event: integration stops at end - PREC, inclusive
                for r in values[i]:
                    if rz[r] >= end - PREC:
                        num[i, r] = True
            pool = pools[i]
            if len(pool) == 0:
                continue
            if z_s.z >= switch and has_run:
                if key is None:
                    # main.py's round trip through stop_deltaz_subh
                    z_init = kx.z_exit - (kx.z_exit - limit)
                    if z_init > z_s.z:
                        edges.append((name, "stop above its source", z_s.z, z_init))
                else:
                    z_init = stop[i, key]
                lim = min(limit, z_init)
                pool = pool.truncate(lim, keep="lower")
                for z in pool:
                    # GkWKBIntegration's two refusals, with z_exit_subh_e3 = the limit
                    if z.z > limit - PREC or z.z > z_init:
                        edges.append((name, "sample refused by GkWKBIntegration", z_s.z, z.z))
            elif z_s.z >= switch:
                edges.append((name, "above the switch with no run", z_s.z, None))
            for z in pool:
                wkb[i, r_index[z.store_id]] = True
        cover[name] = (num, wkb)

    # --- assembly and classification, one call per distinct coverage of a row ---
    policy = GkSourcePolicy(
        store_id=1, label="a29", Levin_threshold=1.0, numeric_policy="maximize-WKB"
    )
    consumed_limit = src[10].z
    rows, calls, rule_bad = [], 0, 0
    for r, z_r in enumerate(resp_l):
        z_sample = src.truncate(z_r, keep="higher")
        idx = [i for i, z in enumerate(src_l) if z.z >= z_r.z - PREC]
        assert [src_l[i].store_id for i in idx] == [z.store_id for z in z_sample]
        consumed = bool(z_r.z < consumed_limit - PREC)
        nv, wv = {}, {}
        for i in idx:
            if i in values and r in values[i]:
                G, Gp = values[i][r]
                v = GkNumericValue(
                    None, z_r, G, Gp, analytic_G_rad=0.0, analytic_Gprime_rad=0.0
                )
                v._parent_serial = 10**6 + src_l[i].store_id
                nv[i] = v
            v = GkWKBValue(
                None, z_r, H_ratio=1.0, theta_mod_2pi=1.0, theta_div_2pi=0,
                G_WKB=float(np.sin(1.0)), sin_coeff=1.0, cos_coeff=0.0, analytic_G_rad=0.0,
                analytic_Gprime_rad=0.0, theta_residual=0.0, amplitude=1.0, omega=1.0,
                piece_index=0,
            )
            v._parent_serial = 2 * 10**6 + src_l[i].store_id
            wv[i] = v
        done = {}
        for name, (num, wkb) in cover.items():
            n, w = num[idx, r], wkb[idx, r]
            sig = n.tobytes() + w.tobytes()
            if sig not in done:
                calls += 1
                res = dict(type=None, quality=None, cross=None, band=None)
                nd = {src_l[i].store_id: nv[i] for i, f in zip(idx, n) if f}
                wd = {src_l[i].store_id: wv[i] for i, f in zip(idx, w) if f}
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        payload = assemble_GkSource_values._function(
                            kx, z_r, z_sample, nd, wd
                        )
                    payload["store_id"] = 1
                    payload.setdefault("metadata", {})
                    source = GkSource(
                        payload, model=proxy, k=kx, z_response=z_r, z_sample=z_sample,
                        parents=payload["parents"],
                    )
                    c = _classify_crossover(source, policy)
                    nodes = [
                        (v.z_source, v.has_numeric, v.has_WKB)
                        for v in sorted(source.values, key=lambda v: v.z_source.z)
                    ]
                    rt, rq, rc, diag = Q.policy_free_crossover(nodes)
                    cz = c.get("crossover_z")
                    rule_bad += (rt, rq, None if rc is None else rc.z) != (
                        c["type"], c["quality"], cz,
                    )
                    res.update(type=c["type"], quality=c["quality"], cross=cz,
                               band=diag.get("band"))
                except RuntimeError as exc:
                    if "no data supplied" not in str(exc):
                        raise
                    res.update(type="raised", quality="hole")
                # from the coverage alone, idx descends in z
                both = n & w
                res["n"], res["w"], res["both"] = int(n.sum()), int(w.sum()), int(both.sum())
                res["last"] = idx[-1]
                res["num"], res["ph"] = ranges(n), ranges(w)
                res["nodata"] = int((~n & ~w).sum())
                top = int(np.argmax(w)) if w.any() else len(w)
                res["wkb_gaps"] = int((~w[top:]).sum())
                asc = w[::-1]
                run = len(asc) if asc.all() else int(np.argmin(asc))
                res["primary"] = run
                # overlap: numerical nodes from its lowest to the top of the primary WKB run
                res["ov"] = int((n[::-1][:run] & asc[:run]).sum())
                done[sig] = res
            rows.append((name, r, float(z_r.z), consumed, done[sig]))

    srcz = np.array([z.z for z in src_l])
    return dict(
        k=float(k),
        zN=zN,
        rows=rows,
        edges=edges,
        walk={str(N): dict(c) for N, c in walk.items()},
        walk_bad=walk_bad,
        runs=len(values),
        calls=calls,
        rule_bad=rule_bad,
        min_points=MIN_SPLINE_DATA_POINTS,
        beside={
            str(N): dict(
                source=beside(srcz, z),
                response=beside(rz, z),
                # nodes caught between z_eN and main.py's round trip of it through stop_deltaz_subh
                between=int(
                    sum(
                        ((g - z) * (g - (kx.z_exit - (kx.z_exit - z))) <= 0).sum()
                        for g in (srcz, rz)
                    )
                ),
            )
            for N, z in zN.items()
        },
        omega_sq_1pz2={
            str(N): (1 + zN[N]) ** 2 * omega_sq(zN[N]) for N in DEPTHS
        },
        seconds=time.time() - t0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scope", choices=sorted(Q.SCOPES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-index", type=int, nargs="*")
    a = ap.parse_args()
    Q.check_rule_constants()
    t0 = time.time()
    ks = list(enumerate(Q.SCOPES[a.scope][1]()))
    if a.k_index is not None:
        ks = [ks[i] for i in a.k_index]
    Q._build_state(a.scope)
    if a.workers == 0:
        results = [run_k(x) for x in ks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(a.workers, initializer=Q._init_worker, initargs=(a.scope,)) as pool:
            results = pool.map(run_k, ks, chunksize=1)
    head = dict(
        script_sha256=sha(__file__),
        q2q3_sha256=GEOM_SHA,
        argv=sys.argv[1:],
        scope=a.scope,
        wall=time.time() - t0,
        source_z=[float(z.z) for z in Q._STATE["src"]],
        response_z=[float(z.z) for z in Q._STATE["resp"]],
        consumed_below=float(Q._STATE["src"][10].z),
    )
    with gzip.open(a.out + ".jsonl.gz", "wt") as f:
        f.write(json.dumps(head) + "\n")
        for res in results:
            for name, r, z_r, consumed, d in res["rows"]:
                f.write(json.dumps(dict(k=res["k"], arr=name, r=r, z_r=z_r, consumed=consumed,
                                        **{q: (v.z if hasattr(v, "z") else v) for q, v in d.items()})) + "\n")
    keep = [{q: v for q, v in res.items() if q != "rows"} for res in results]
    with open(a.out + ".json", "w") as f:
        json.dump(dict(head=head, results=keep), f)
    print(f"{a.scope}: {len(results)} k, wall {head['wall']:.1f} s, per k "
          f"{[round(r['seconds'], 1) for r in results]}")


if __name__ == "__main__":
    main()
