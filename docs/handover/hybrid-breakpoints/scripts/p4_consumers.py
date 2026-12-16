"""
Prompt 19, Part 4 (§2.6; terms.md §3.4): what the consumers see in the band from the hand-over at
e^5 up to today's numerical stop, under a hand-over at e^5 with rules (b)+(c) and under option (d).

Per model and k:
- T (all 50 k): production's numerical T at production's tolerances with its stop window begun at
  the n = 5 junction (prompt 18's per-k rule), splined as ``TkSourceFunctions._build_numeric``
  splines it (make_interp_spline in log(1+z) of T, and separately of the stored dT/dz, from z_init
  down to the switch node and HANDOVER_OVERLAP_NODES below it); today's run, splined the same way,
  over the 5 intervals above its own switch node; option (d) at n = 5 and the reference setting,
  consumed by cubic splines in log(1+z) of phi = Theta + k cs_tau.delta(z_stop, z), of the
  amplitude's logarithm and of (1+z) d ln M/dz, split at every declared point (with one sample 2 standoffs either
  side of each, ``side_samples``), with omega = sqrt(leading) + phi'.
- G (indices G_K_INDICES): numerical G from each source node of the band down to z_R (the largest
  node at or below the band's bottom), splined in log(1+z_s) as ``GkSourcePolicyData`` splines
  it; today's numerical sources (from z_e4 up) the same way over the 5 intervals above the lowest;
  option (d) matched at each source to (0, 1), re-matched at every declared point down to z_R,
  consumed as ``GkSourcePolicyData`` consumes a WKB G: cubic splines in log(1+z_s) of the
  amplitude's logarithm and of phi_G = Theta_R + k tau.delta(z_s, z_R), split at every declared
  point.
- **Changed after prompt 19 ran, in place** (handover prompts 22 and 23, on the user's decisions):
  T's d ln M/dz is splined as (1+z) d ln M/dz (2026-12-15), and both amplitudes as their
  logarithms, exponentiated on reading (2026-12-16), as production's consumers do. The shards in
  out/ were written before these changes; the logs of prompts 22 and 23 say how far a re-run cell
  moved.
- The reference: the same numerical solutions at the tight level, at the midpoint and the two
  quarter points in log(1+z) of every interval read: for T one tight run sampled there (the
  solver's own dense output); for G one tight solve per off-node source.

The harness reads the declaration (``p1_treatments.declared``); the solver functions take the
points as a list.

Run one of N shards (writes out/p4_consumers_shard{i}of{N}.txt and .json):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p4_consumers.py --shard i --nshards N
Re-run one (model, k) (prints, writes nothing):
    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/p4_consumers.py --model QCD --k 6.8939e+07

No Ray, no store, no lock.
"""

import argparse
import sys
import time
from bisect import bisect_left
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

import bp_rep as br  # noqa: E402
import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p1_treatments as p1  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402
import p3_option_d as p3  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(
    SCRIPT,
    imports=(
        "p3_option_d.py",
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
N_HANDOVER = 5
G_K_INDICES = (0, 10, 22, 30, 40, 49)
BASELINE_INTERVALS = 5
SPLINE_MARGIN = 10
FRACTIONS = (0.25, 0.5, 0.75)


def overlap_nodes():
    from ComputeTargets.handover import HANDOVER_OVERLAP_NODES

    return HANDOVER_OVERLAP_NODES


def off_points(intervals):
    """Midpoint and quarter points in log(1+z) of each (z_lo, z_hi) interval."""
    out = []
    for zl, zh in intervals:
        a, b = log1p(zl), log1p(zh)
        out.append([expm1(a + f * (b - a)) for f in FRACTIONS])
    return out


# ------------------------------------------------------------------------------------------
# production's numerical solutions, plain mode, at given points
# ------------------------------------------------------------------------------------------


def numeric_at(M, kx, sector, z_init, z_points, atol, rtol):
    """
    numeric_with_phase_cut's undecorated function in plain mode from ``z_init`` (a redshift),
    sampled at ``z_points`` (floats): the sector's right-hand side, initial data, omega and
    break-point kind, as ``p2_hybrid.numeric_run``.
    """
    from ComputeTargets.GkNumericIntegration import RHS as G_RHS
    from ComputeTargets.GkNumericIntegration import GkNumericIntegration
    from ComputeTargets.TkNumericIntegration import RHS as T_RHS
    from ComputeTargets.TkNumericIntegration import TkNumericIntegration
    from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
    from ComputeTargets.WKB_Tk import Tk_omegaEff_sq
    from ComputeTargets.tests.wkb_reference import to_redshift_array
    from Quadrature.integrators.numeric_with_phase_cut import numeric_with_phase_cut

    if sector == "T":
        v0, d0, RHS, om, kind = (
            1.0,
            0.0,
            T_RHS,
            Tk_omegaEff_sq,
            TkNumericIntegration.BREAK_POINT_KIND,
        )
    else:
        v0, d0, RHS, om, kind = (
            0.0,
            1.0,
            G_RHS,
            Gk_omegaEff_sq,
            GkNumericIntegration.BREAK_POINT_KIND,
        )
    zs = to_redshift_array(sorted(z_points, reverse=True))
    out = numeric_with_phase_cut._function(
        p2._Proxy(M["model"]),
        kx,
        z_init,
        zs,
        initial_value=v0,
        initial_deriv=d0,
        RHS=RHS,
        omega_sq=om,
        atol=atol,
        rtol=rtol,
        delta_logz=None,
        mode=None,
        task_label="p19",
        object_label=f"{sector}k(z)",
        warn_unresolved_osc=False,
        break_point_kind=kind,
    )
    return {
        float(zs[i].z): (float(out["value_sample"][i]), float(out["deriv_sample"][i]))
        for i in range(len(out["value_sample"]))
    }


def redshift_of(z):
    from ComputeTargets.tests.wkb_reference import to_redshift_array

    return to_redshift_array([z])[0]


# ------------------------------------------------------------------------------------------
# splines
# ------------------------------------------------------------------------------------------


def spline(xs, ys):
    xs = np.asarray(xs, dtype=float)
    order = np.argsort(xs)
    return make_interp_spline(xs[order], np.asarray(ys, dtype=float)[order])


def unwrapped(xs, ph):
    """The phase samples moved by whole 2 pi to be continuous in ascending x, as production
    unwraps phi (``GkSourcePolicyData._build_phase``)."""
    xs = np.asarray(xs, dtype=float)
    order = np.argsort(xs)
    out = np.empty(len(ph))
    out[order] = np.unwrap(np.asarray(ph, dtype=float)[order])
    return list(out)


def split_splines(xs, cols, cuts):
    """
    Cubic interpolating splines in x of each column of ``cols``, one per run of nodes between
    consecutive ``cuts`` (declared points in the same x): (x_lo, x_hi, [splines]).
    """
    xs = np.asarray(xs, dtype=float)
    order = np.argsort(xs)
    xs = xs[order]
    cols = [np.asarray(c, dtype=float)[order] for c in cols]
    edges = [-np.inf] + sorted(c for c in cuts if xs[0] < c < xs[-1]) + [np.inf]
    pieces = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (xs > a) & (xs < b)
        if sel.sum() < 2:
            continue
        kk = min(3, int(sel.sum()) - 1)
        pieces.append(
            (
                a,
                b,
                [make_interp_spline(xs[sel], c[sel], k=kk) for c in cols],
            )
        )
    return pieces


def side_samples(bps, z_lo, z_hi, standoff):
    """
    One sample each side of every declared point inside [z_lo, z_hi], at u -/+ 2 standoffs, so
    that every piece between two points has samples to its ends (a piece may hold fewer than two
    source-grid nodes). K is stopped at these t, as log1p gives them.
    """
    a, b = log1p(z_lo), log1p(z_hi)
    return [
        expm1(u + s * 2.0 * standoff) for u in bps if a < u < b for s in (-1.0, 1.0)
    ]


def eval_split(pieces, x, deriv=False):
    for a, b, sp in pieces:
        if a < x < b:
            return [float(s(x, nu=1 if deriv else 0)) for s in sp]
    raise ValueError(f"x={x!r} outside every piece")


# ------------------------------------------------------------------------------------------
# option (d): the representation at n = 5 and the reference setting
# ------------------------------------------------------------------------------------------


def option_d(M, S, sector, bps, stops_t):
    """K_c below the n = 5 junction and K above it (the addendum's restart), stopped at
    ``stops_t`` and at prompt 18's reading points; returns (Src, junction)."""
    model, so = M["model"], M["standoff"]
    k = S["k"]
    d, tc, tk = bc.REF_SETTING
    t_bot = log1p(M["z_bot"])
    J = p2h.junction(M, S, sector, N_HANDOVER)
    t_j = J["t_j"]
    t_e2 = log1p(S["F"]["z_e"]["e2"])
    segs, _ = p2h.own_segments(model, sector, k, t_bot, t_j, bps, so)
    ivs, _, _, _ = hy.solve_kc(model, sector, k, segs, tc, d)
    sol = kc.Solution(ivs)
    _, y_j, p_j, R_j = sol.state(t_j)
    segsK, crossed = hy.k_segments(t_j, t_e2, bps, so)
    stops = sorted(set(hy.stop_t(t, segsK) for t in stops_t if t_j < t <= t_e2))
    K = hy.run_K(
        model,
        sector,
        k,
        t_j,
        y_j,
        p_j,
        R_j,
        t_e2,
        bps,
        so,
        tk,
        stops=stops,
        restart=p3.RESTART if crossed else "same",
    )
    failed = any(iv.failed for iv in ivs) or K["status"] != "ok"
    return br.Src(t_j, K, sol), J, failed


# ------------------------------------------------------------------------------------------
# T
# ------------------------------------------------------------------------------------------


def T_part(M, S, bps):
    model, so = M["model"], M["standoff"]
    k, kx = S["k"], S["kx"]
    f = model.functions
    sector = "T"
    lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["T"]}
    today = S["num"]["T"]["prod"]
    J5 = p2h.junction(M, S, "T", N_HANDOVER)
    z_b = expm1(J5["t_j"])
    e5 = p1.numeric_run_window(M, kx, "T", *lev["prod"], begin_cap=z_b)
    nodes = list(today["z"])  # descending, the same list for both runs
    assert (
        nodes == list(e5["z"])[: len(nodes)] or list(e5["z"]) == nodes[: len(e5["z"])]
    )
    ov = overlap_nodes()

    def handover_spline(run):
        zs = run["z"]
        i_sw = next(i for i, z in enumerate(zs) if z < run["z_stop"])
        data = list(range(0, i_sw + 1 + ov))
        xs = [log1p(zs[i]) for i in data]
        return (
            i_sw,
            spline(xs, [run["val"][i] for i in data]),
            spline(xs, [run["der"][i] for i in data]),
        )

    i_sw_e5, Ts_e5, dTs_e5 = handover_spline(e5)
    i_sw_t, Ts_t, dTs_t = handover_spline(today)
    z_sw_e5, z_sw_t = nodes[i_sw_e5], nodes[i_sw_t]
    band = [(nodes[i + 1], nodes[i]) for i in range(i_sw_t, i_sw_e5)]
    base = [
        (nodes[i + 1], nodes[i])
        for i in range(max(0, i_sw_t - BASELINE_INTERVALS), i_sw_t)
    ]
    offs_band = off_points(band)
    offs_base = off_points(base)
    all_off = [z for row in offs_band + offs_base for z in row]
    # the reference: one tight run from production's z_init, sampled at the off-node points
    z_init = redshift_of(today["z_init"])
    ref = numeric_at(M, kx, "T", z_init, all_off, *lev["tight"])
    # the hand-over's own error at the nodes: production's level against tight, at the nodes
    # (S's tight run is today's window; its node values are the same solve)
    # option (d)
    z_stop = today["z_stop"]
    lo_node = min(len(nodes) - 1, i_sw_e5 + SPLINE_MARGIN)
    d_nodes = [nodes[i] for i in range(i_sw_t, lo_node + 1)]
    d_samples = d_nodes + side_samples(bps, d_nodes[-1], d_nodes[0], so)
    stops_t = [log1p(z) for z in d_samples + all_off] + [log1p(z_stop)]
    src, Jd, failed = option_d(M, S, "T", bps, stops_t)
    bg = br.Bg(model, "T", k)
    t_e6 = log1p(S["F"]["z_e"]["e6"])
    rep = br.Rep(bg, src, z_stop, today["v"], today["vp"], bps, so, t_e6)

    def exact(z):
        T, Tp, env, om, dlnM, ph = rep.at(z)
        return T, Tp, env, om, dlnM, ph

    # d ln M/dz is splined as (1+z) d ln M/dz, nearly constant in u, and divided by 1+z on
    # reading, as production's TkSourceFunctions does (handover prompt 22, the user's decision of
    # 2026-12-15): a spline of d ln M/dz ~ e^-u itself is wrong by h^4/384 at mid-interval.
    # The amplitude is splined as its logarithm and exponentiated on reading, as production does
    # since handover prompt 23 (the user's decision of 2026-12-16): the amplitude goes like e^{pu},
    # so a cubic spline of it is wrong by h^4 p^4/384 relative at mid-interval, and a spline of its
    # logarithm, nearly linear in u, is not. It is positive (|a|), so no sign is carried
    cols = {"phi": [], "A": [], "dlnM": []}
    for z in d_samples:
        T, Tp, env, om, dlnM, ph = exact(z)
        cols["phi"].append(ph + bg.lead_delta(z_stop, z))
        cols["A"].append(log(env))
        cols["dlnM"].append((1.0 + z) * dlnM)
    xd = [log1p(z) for z in d_samples]
    pieces = split_splines(
        xd, [unwrapped(xd, cols["phi"]), cols["A"], cols["dlnM"]], bps
    )

    def consumer_d(z):
        x = log1p(z)
        phi, lnA, dlnM_scaled = eval_split(pieces, x)
        A = exp(lnA)
        dlnM = dlnM_scaled / (1.0 + z)
        dphi = eval_split(pieces, x, deriv=True)[0]
        th = phi - bg.lead_delta(z_stop, z)
        om = sqrt(ep.leading(model, "T", k, z)) + dphi / (1.0 + z)
        T = A * np.sin(th)
        Tp = A * (dlnM * np.sin(th) + om * np.cos(th))
        return float(T), float(Tp)

    def read(intervals, offs, consumers):
        rows = []
        for (zl, zh), pts_ in zip(intervals, offs):
            dx = k * (float(f.cs_tau(zl)) - float(f.cs_tau(zh)))
            row = {"z_lo": zl, "z_hi": zh, "dx": dx}
            for lab, fn in consumers.items():
                eT = eP = 0.0
                for z in pts_:
                    T_ex, Tp_ex, env, om, *_ = exact(z)
                    v, vp = fn(z)
                    rv, rvp = ref[z]
                    eT = max(eT, abs(v - rv) / env)
                    eP = max(eP, abs(vp - rvp) / (env * om))
                row[lab] = {"T": eT, "dT": eP}
            eTx = eT_ = 0.0
            for z in pts_:
                T_ex, Tp_ex, env, om, *_ = exact(z)
                rv, rvp = ref[z]
                eTx = max(eTx, abs(T_ex - rv) / env)
                eT_ = max(eT_, abs(Tp_ex - rvp) / (env * om))
            row["d_exact"] = {"T": eTx, "dT": eT_}
            rows.append(row)
        return rows

    def num_spline(Ts, dTs):
        def fn(z):
            x = log1p(z)
            return float(Ts(x)), float(dTs(x))

        return fn

    band_rows = read(
        band,
        offs_band,
        {"e5": num_spline(Ts_e5, dTs_e5), "d": consumer_d},
    )
    base_rows = read(base, offs_base, {"today": num_spline(Ts_t, dTs_t)})
    # the node values' own error, production against tight, at the band nodes (e5's run) and
    # today's (from S)
    e5_tight = p1.numeric_run_window(M, kx, "T", *lev["tight"], begin_cap=z_b)
    own_e5 = 0.0
    for i in range(i_sw_t, min(i_sw_e5 + 1, len(e5_tight["val"]))):
        env = exact(nodes[i])[2]
        own_e5 = max(own_e5, abs(e5["val"][i] - e5_tight["val"][i]) / env)

    def i_of(z):
        return next(i for i, zz in enumerate(nodes) if zz < z)

    dx_e5 = k * (
        float(f.cs_tau(nodes[i_of(e5["z_stop"])]))
        - float(f.cs_tau(nodes[i_of(e5["z_stop"]) - 1]))
    )
    dx_today = k * (
        float(f.cs_tau(nodes[i_of(z_stop)])) - float(f.cs_tau(nodes[i_of(z_stop) - 1]))
    )
    return {
        "z_band_bottom": z_b,
        "junction_moved": J5["moved"],
        "z_stop_e5": e5["z_stop"],
        "z_stop_today": z_stop,
        "z_switch_e5": z_sw_e5,
        "z_switch_today": z_sw_t,
        "band_intervals": len(band),
        "extra_T_samples": i_sw_e5 - i_sw_t,
        "dx_interval_at_e5_stop": dx_e5,
        "dx_interval_at_today_stop": dx_today,
        "own_error_e5_nodes": own_e5,
        "d_failed": failed,
        "band": band_rows,
        "baseline": base_rows,
        "worst": {
            "e5": {
                q: max((r["e5"][q] for r in band_rows), default=None)
                for q in ("T", "dT")
            },
            "d": {
                q: max((r["d"][q] for r in band_rows), default=None)
                for q in ("T", "dT")
            },
            "d_exact": {
                q: max((r["d_exact"][q] for r in band_rows), default=None)
                for q in ("T", "dT")
            },
            "today": {
                q: max((r["today"][q] for r in base_rows), default=None)
                for q in ("T", "dT")
            },
        },
    }


# ------------------------------------------------------------------------------------------
# G
# ------------------------------------------------------------------------------------------


def G_part(M, S, bps):
    model, so = M["model"], M["standoff"]
    k, kx = S["k"], S["kx"]
    f = model.functions
    lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["G"]}
    F = S["F"]
    J5 = p2h.junction(M, S, "G", N_HANDOVER)
    z_b = expm1(J5["t_j"])
    nodes = sorted((float(z) for z in M["z_nodes"]), reverse=True)
    z_R = max(z for z in nodes if z <= z_b)
    i_R = nodes.index(z_R)
    z_top = F["G_stop"]["z"]
    z_e4 = F["z_e"]["e4"]
    # the band's source nodes, z_R < z_s <= the node at or above the top
    i_top = max(i for i, z in enumerate(nodes) if z >= z_top)
    band_nodes_i = list(range(i_top, i_R))  # descending z, excluding z_R
    band = [(nodes[i + 1], nodes[i]) for i in range(i_top, i_R - 1)]
    # today's numerical sources begin at the lowest node >= z_e4
    i_e4 = max(i for i, z in enumerate(nodes) if z >= z_e4)
    base = [
        (nodes[i + 1], nodes[i]) for i in range(max(0, i_e4 - BASELINE_INTERVALS), i_e4)
    ]
    offs_band = off_points(band)
    offs_base = off_points(base)
    # the e5 design's numerical sources: the band's nodes and SPLINE_MARGIN above
    src_e5_i = list(range(max(0, i_top - SPLINE_MARGIN), i_R))
    src_today_i = list(
        range(max(0, i_e4 - BASELINE_INTERVALS - SPLINE_MARGIN), i_e4 + 1)
    )

    def G_num(z_s, level):
        return numeric_at(M, kx, "G", redshift_of(z_s), [z_R], *lev[level])[z_R][0]

    node_G = {}
    for i in sorted(set(src_e5_i) | set(src_today_i)):
        node_G[nodes[i]] = G_num(nodes[i], "prod")
    sp_e5 = spline(
        [log1p(nodes[i]) for i in src_e5_i], [node_G[nodes[i]] for i in src_e5_i]
    )
    sp_t = spline(
        [log1p(nodes[i]) for i in src_today_i], [node_G[nodes[i]] for i in src_today_i]
    )
    all_off = [z for row in offs_band + offs_base for z in row]
    ref = {z: G_num(z, "tight") for z in all_off}
    # option (d): at each source node and off-node source, matched to (0, 1), read at z_R
    d_nodes = [nodes[i] for i in src_e5_i]
    d_samples = d_nodes + side_samples(bps, d_nodes[-1], d_nodes[0], so)
    stops_t = [log1p(z) for z in d_samples + all_off + [z_R]]
    src, Jd, failed = option_d(M, S, "G", bps, stops_t)
    bg = br.Bg(model, "G", k)
    t_R = log1p(z_R)

    def exact(z_s):
        rep = br.Rep(bg, src, z_s, 0.0, 1.0, bps, so, t_R - 1.0e-9)
        G, Gp, env, om, dlnM, ph = rep.at(z_R)
        return G, env, ph

    # The amplitude is splined as its logarithm and exponentiated on reading, as production's
    # GkSourcePolicyData does since handover prompt 23 (the user's decision of 2026-12-16): it
    # goes like e^{p log(1+z_s)}, so a cubic spline of it is wrong by h^4 p^4/384 relative at
    # mid-interval, and a spline of its logarithm is not. It is positive (|a|), so no sign is
    # carried
    amp, phi = [], []
    for z_s in d_samples:
        G, env, ph = exact(z_s)
        amp.append(log(env))
        phi.append(ph + bg.lead_delta(z_s, z_R))
    xd = [log1p(z) for z in d_samples]
    pieces = split_splines(xd, [amp, unwrapped(xd, phi)], bps)

    def consumer_d(z_s):
        lnA, ph = eval_split(pieces, log1p(z_s))
        return exp(lnA) * np.sin(-bg.lead_delta(z_s, z_R) + ph)

    def read(intervals, offs, consumers):
        rows = []
        for (zl, zh), pts_ in zip(intervals, offs):
            dx = k * (float(f.tau(zl)) - float(f.tau(zh)))
            row = {"z_lo": zl, "z_hi": zh, "dx": dx}
            ex = {z: exact(z) for z in pts_}
            for lab, fn in consumers.items():
                row[lab] = max(abs(fn(z) - ref[z]) / ex[z][1] for z in pts_)
            row["d_exact"] = max(abs(ex[z][0] - ref[z]) / ex[z][1] for z in pts_)
            rows.append(row)
        return rows

    band_rows = read(
        band,
        offs_band,
        {"e5": lambda z: float(sp_e5(log1p(z))), "d": consumer_d},
    )
    base_rows = read(base, offs_base, {"today": lambda z: float(sp_t(log1p(z)))})
    # the node values' own error, production against tight, at the band's nodes
    own = 0.0
    for i in band_nodes_i:
        z = nodes[i]
        own = max(own, abs(node_G[z] - G_num(z, "tight")) / exact(z)[1])
    n_below_e4 = sum(1 for i in band_nodes_i if nodes[i] < z_e4)
    dx_bottom = k * (float(f.tau(nodes[i_R])) - float(f.tau(nodes[i_R - 1])))
    return {
        "z_band_bottom": z_b,
        "junction_moved": J5["moved"],
        "z_R": z_R,
        "z_top": z_top,
        "z_e4": z_e4,
        "band_intervals": len(band),
        "band_source_nodes": len(band_nodes_i),
        "extra_G_solves_below_e4": n_below_e4,
        "dx_interval_at_bottom": dx_bottom,
        "own_error_nodes": own,
        "d_failed": failed,
        "band": band_rows,
        "baseline": base_rows,
        "worst": {
            "e5": max((r["e5"] for r in band_rows), default=None),
            "d": max((r["d"] for r in band_rows), default=None),
            "d_exact": max((r["d_exact"] for r in band_rows), default=None),
            "today": max((r["today"] for r in base_rows), default=None),
        },
    }


def fmt(v, f=".2e"):
    return "—" if v is None else format(v, f)


def lines_of(name, k_inv, rec):
    out = []
    T = rec.get("T")
    if T:
        w = T["worst"]
        out.append(
            f"{name} k={k_inv:.4e} T: band z {T['z_switch_e5']:.4e}..{T['z_switch_today']:.4e} ({T['band_intervals']} intervals, junction moved {T['junction_moved']}); "
            f"stop today {T['z_stop_today']:.4e} e5 {T['z_stop_e5']:.4e}; +{T['extra_T_samples']} T samples; dx/interval at stop today {T['dx_interval_at_today_stop']:.3f} e5 {T['dx_interval_at_e5_stop']:.3f} | "
            f"worst T: e5 {fmt(w['e5']['T'])} (d) {fmt(w['d']['T'])} [(d) exact {fmt(w['d_exact']['T'])}] today {fmt(w['today']['T'])} | "
            f"worst dT/dz: e5 {fmt(w['e5']['dT'])} (d) {fmt(w['d']['dT'])} [(d) exact {fmt(w['d_exact']['dT'])}] today {fmt(w['today']['dT'])} | "
            f"node own error e5 {fmt(T['own_error_e5_nodes'])} | (d) failed {T['d_failed']}"
        )
    G = rec.get("G")
    if G:
        w = G["worst"]
        out.append(
            f"{name} k={k_inv:.4e} G: z_R {G['z_R']:.4e} band sources {G['band_source_nodes']} ({G['band_intervals']} intervals, top {G['z_top']:.4e}, junction moved {G['junction_moved']}); "
            f"extra G solves below z_e4 {G['extra_G_solves_below_e4']}; dx/interval at bottom {G['dx_interval_at_bottom']:.3f} | "
            f"worst G: e5 {fmt(w['e5'])} (d) {fmt(w['d'])} [(d) exact {fmt(w['d_exact'])}] today {fmt(w['today'])} | node own error {fmt(G['own_error_nodes'])} | (d) failed {G['d_failed']}"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tag = "" if args.nshards == 1 else f"_shard{args.shard}of{args.nshards}"
    filtered = any(v is not None for v in (args.model, args.k))
    t_start = time.perf_counter()
    lines, out = [], {}
    for name in MODELS:
        if args.model is not None and args.model != name:
            continue
        M = p2.model_bundle(name)
        out[name] = {}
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
            rec = {}
            if args.sector in (None, "T"):
                rec["T"] = T_part(M, S, bps)
            if args.sector in (None, "G") and ik in G_K_INDICES:
                rec["G"] = G_part(M, S, bps)
            ls = lines_of(name, k_inv, rec)
            lines.extend(ls)
            out[name][f"{k_inv:.6e}"] = rec
            print("\n".join(ls), flush=True)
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
        f"p4_consumers{tag}.json",
        {"g_k_indices": G_K_INDICES, "per_k": out, "wall_seconds": wall},
        PROV,
    )
    bc.write_text(f"p4_consumers{tag}.txt", lines, PROV)


if __name__ == "__main__":
    main()
