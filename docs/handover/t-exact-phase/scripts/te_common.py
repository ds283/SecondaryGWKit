"""
Shared pieces of `handover` prompt 22's records: the paths, the provenance every output names, the
shards of prompt 19's Part 4, Part 4's T inputs recomputed live, and Part 4's option (d) consumer in
either arrangement of end samples (``state/rules.md`` §1).

The harness copies in ``docs/handover/hybrid-breakpoints/scripts/`` are imported read-only, through
prompt 19's ``bp_common.py`` (which puts ``from_18/``, ``from_16/`` and ``from_17/`` on ``sys.path``),
as prompt 21's ``ea_common.py`` imports them. They are never edited, and no bytecode is written
beside them.

No Ray, no store beyond ``StoreFixtures/``, no lock.
"""

import hashlib
import json
import platform
import subprocess
import sys
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPTS = Path(__file__).resolve().parent
RECORDS = SCRIPTS.parent
OUT = RECORDS / "out"
REPO = SCRIPTS.parents[3]
HARNESS = REPO / "docs" / "handover" / "hybrid-breakpoints" / "scripts"
P19_OUT = REPO / "docs" / "handover" / "hybrid-breakpoints" / "out"
RULES = RECORDS / "state" / "rules.md"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import bp_common as bc  # noqa: E402  (sets the copies' paths)

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import bp_rep as br  # noqa: E402
import ep_common as ep  # noqa: E402
import p1_treatments as p1  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402
import p4_consumers as p4  # noqa: E402

from ComputeTargets.BackgroundModel import (  # noqa: E402
    BREAK_POINT_ALL,
    BREAK_POINT_DISCONTINUITY,
    _cosmology_break_points,
)

MODELS = ("LambdaCDM", "QCD")

COPIES = (
    "bp_common.py",
    "bp_rep.py",
    "p1_treatments.py",
    "p3_option_d.py",
    "p4_consumers.py",
    "from_18/hp_common.py",
    "from_18/hybrid.py",
    "from_18/p2_hybrid.py",
    "from_18/from_17/kc_solver.py",
    "from_18/from_17/p2_backgrounds.py",
    "from_18/from_17/cd_common.py",
    "from_18/from_16/ep_common.py",
    "from_18/from_16/s03_K.py",
    "from_18/from_16/s04_Kc.py",
)

#: production files whose SHA-256 every output names
PRODUCTION = (
    "ComputeTargets/exact_phase.py",
    "ComputeTargets/TkWKBIntegration.py",
    "ComputeTargets/TkSourceFunctions.py",
    "ComputeTargets/primitive_phase.py",
    "Quadrature/integrators/WKB_phase_function.py",
)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(script) -> dict:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True
    ).stdout
    return {
        "script": str(Path(script).resolve().relative_to(REPO)),
        "script_sha256": sha256_of(script),
        "te_common_sha256": sha256_of(__file__),
        "rules_md_sha256": sha256_of(RULES),
        "production_sha256": {
            p: sha256_of(REPO / p) for p in PRODUCTION if (REPO / p).exists()
        },
        "harness_copies_sha256": {c: sha256_of(HARNESS / c) for c in COPIES},
        "git_head": head,
        "tree_dirty": bool(status.strip()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def header_lines(name, prov):
    out = [
        f"# {name}",
        f"# script {prov['script']} sha256 {prov['script_sha256']}",
        f"# te_common.py sha256 {prov['te_common_sha256']}",
        f"# state/rules.md sha256 {prov['rules_md_sha256']}",
        f"# git HEAD {prov['git_head']} (tree dirty: {prov['tree_dirty']})",
    ]
    for c, s in prov["production_sha256"].items():
        out.append(f"# {c} sha256 {s}")
    for c, s in prov["harness_copies_sha256"].items():
        out.append(f"# harness {c} sha256 {s}")
    out.append(
        f"# python {prov['python']} numpy {prov['numpy']} scipy {prov['scipy']} "
        f"{prov['platform']}"
    )
    out.append("")
    return out


def _default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serialisable: {type(o)}")


def write_outputs(name, prov, payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps({"provenance": prov} | payload, indent=1, default=_default) + "\n"
    )
    (OUT / f"{name}.txt").write_text(
        "\n".join(header_lines(f"{name}.txt", prov) + list(lines)) + "\n"
    )


def hx(v):
    return None if v is None else float(v).hex()


def shard_of(model, ik, nshards):
    """Prompt 19's assignment of a (model, k) cell to a shard (``p4_consumers.main``)."""
    return (MODELS.index(model) * len(p2.K_INV_MPC) + ik) % nshards


# ---------------------------------------------------------------------------------------------
# prompt 19's Part 4 shards
# ---------------------------------------------------------------------------------------------


def load_p4_T():
    """Every T cell of out/p4_consumers_shard{0..4}of5.json, keyed (model, k index)."""
    cells = {}
    for i in range(5):
        body = json.loads((P19_OUT / f"p4_consumers_shard{i}of5.json").read_text())
        for model, d in body["per_k"].items():
            for kk, rec in d.items():
                if not rec.get("T"):
                    continue
                ik = k_index(float(kk))
                assert (model, ik) not in cells
                cells[(model, ik)] = rec["T"]
    return cells


def k_index(k_inv):
    hits = [i for i, kk in enumerate(p2.K_INV_MPC) if abs(k_inv / kk - 1.0) <= 1e-3]
    assert len(hits) == 1, (k_inv, hits)
    return hits[0]


# ---------------------------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------------------------


def declared_points(M):
    return [
        float(u)
        for u in _cosmology_break_points(
            M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL
        )
    ]


def discontinuities_z(M):
    return [
        expm1(float(u))
        for u in _cosmology_break_points(
            M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_DISCONTINUITY
        )
    ]


def location(z_lo, z_hi, disc):
    """p5_readings.py Part 4's classification of an interval against the discontinuities."""
    if any(z_lo < z < z_hi for z in disc):
        return "holding one"
    if any(z_lo >= z for z in disc):
        return "above a discontinuity"
    return "below every one"


# ---------------------------------------------------------------------------------------------
# Part 4's T inputs, recomputed live
# ---------------------------------------------------------------------------------------------


def k_setup_T(M, k_inv):
    """
    ``p2_hybrid.k_setup``'s facts for Part 4's T part: ``p2.k_facts``, the exit times and today's
    numerical T run at the ``prod`` level (the only level ``T_part`` reads from ``S["num"]``).
    """
    F = p2.k_facts(M, k_inv)
    F["k_inv"] = k_inv
    kw, kx, pl = p2.exit_times(M["cosmo"], M["units"], k_inv)
    lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["T"]}
    today = p2h.numeric_run(M, kx, "T", *lev["prod"])
    assert today["z_stop"] == F["T_stop"]["z"]
    assert today["v"] == F["T_stop"]["T"]
    bps = [float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"])]
    assert bps == declared_points(M)
    return {"F": F, "kx": kx, "k": kw.k, "num": {"T": {"prod": today}}, "bps": bps}


def T_inputs(M, S):
    """
    The part of ``p4_consumers.T_part`` that does not depend on the arrangement of end samples,
    line for line: today's run, the e5 run, the nodes, the band, the off-node points and the tight
    reference. Computed once per cell and shared by both arrangements.
    """
    model = M["model"]
    kx = S["kx"]
    lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["T"]}
    today = S["num"]["T"]["prod"]
    J5 = p2h.junction(M, S, "T", p4.N_HANDOVER)
    z_b = expm1(J5["t_j"])
    e5 = p1.numeric_run_window(M, kx, "T", *lev["prod"], begin_cap=z_b)
    nodes = list(today["z"])
    assert (
        nodes == list(e5["z"])[: len(nodes)] or list(e5["z"]) == nodes[: len(e5["z"])]
    )

    def i_switch(run):
        zs = run["z"]
        return next(i for i, z in enumerate(zs) if z < run["z_stop"])

    i_sw_e5, i_sw_t = i_switch(e5), i_switch(today)
    band = [(nodes[i + 1], nodes[i]) for i in range(i_sw_t, i_sw_e5)]
    base = [
        (nodes[i + 1], nodes[i])
        for i in range(max(0, i_sw_t - p4.BASELINE_INTERVALS), i_sw_t)
    ]
    offs_band = p4.off_points(band)
    offs_base = p4.off_points(base)
    all_off = [z for row in offs_band + offs_base for z in row]
    z_init = p4.redshift_of(today["z_init"])
    ref = p4.numeric_at(M, kx, "T", z_init, all_off, *lev["tight"])
    lo_node = min(len(nodes) - 1, i_sw_e5 + p4.SPLINE_MARGIN)
    d_nodes = [nodes[i] for i in range(i_sw_t, lo_node + 1)]
    return {
        "today": today,
        "J5": J5,
        "nodes": nodes,
        "i_sw_t": i_sw_t,
        "i_sw_e5": i_sw_e5,
        "band": band,
        "offs_band": offs_band,
        "all_off": all_off,
        "ref": ref,
        "d_nodes": d_nodes,
        "model": model,
    }


def T_part_d(M, S, bps, inp, arrangement, t_bottom=None, lead_delta=None):
    """
    ``p4_consumers.T_part``'s option (d), line for line, in one of rules.md §1's arrangements:
    ``"side"`` (Part 4 as it ran) or ``"pair"`` (``side_samples`` removed from the samples and
    from K's stops), from ``T_inputs``. Only the (d) consumer and its exact representation are
    read; the e5 and today splines are not built. ``t_bottom`` and ``lead_delta`` build a second
    ``Rep`` on the same ``Src`` (rules.md §3, Q1): to below the lowest stored sample, with the
    exactly reduced leading phase. Returns the band's rows and everything the reproduction
    compares with.
    """
    assert arrangement in ("side", "pair")
    model, so = M["model"], M["standoff"]
    k = S["k"]
    f = model.functions
    today = inp["today"]
    band, offs_band, all_off, ref = (
        inp["band"],
        inp["offs_band"],
        inp["all_off"],
        inp["ref"],
    )
    d_nodes = inp["d_nodes"]
    z_stop = today["z_stop"]
    if arrangement == "side":
        d_samples = d_nodes + p4.side_samples(bps, d_nodes[-1], d_nodes[0], so)
    else:
        d_samples = list(d_nodes)
    stops_t = [log1p(z) for z in d_samples + all_off] + [log1p(z_stop)]
    src, Jd, failed = p4.option_d(M, S, "T", bps, stops_t)
    bg = br.Bg(model, "T", k)
    t_e6 = log1p(S["F"]["z_e"]["e6"])
    rep = br.Rep(bg, src, z_stop, today["v"], today["vp"], bps, so, t_e6)
    rep_full = None
    if t_bottom is not None:
        bg_x = br.Bg(model, "T", k, lead_delta=lead_delta)
        rep_full = br.Rep(bg_x, src, z_stop, today["v"], today["vp"], bps, so, t_bottom)

    # (1+z) d ln M/dz, as p4_consumers.T_part splines it since the user's decision after prompt
    # 22's Q2 stop (2026-12-15), and as production does. The amplitude as its logarithm,
    # exponentiated on reading, as T_part and production's TkSourceFunctions do since handover
    # prompt 23 (the user's decision of 2026-12-16): M goes like e^{pu}, so a cubic spline of M
    # is wrong by h^4 p^4/384 relative at mid-interval, and one of ln M is not
    cols = {"phi": [], "A": [], "dlnM": []}
    for z in d_samples:
        T, Tp, env, om, dlnM, ph = rep.at(z)
        cols["phi"].append(ph + bg.lead_delta(z_stop, z))
        cols["A"].append(log(env))
        cols["dlnM"].append((1.0 + z) * dlnM)
    xd = [log1p(z) for z in d_samples]
    pieces = p4.split_splines(
        xd, [p4.unwrapped(xd, cols["phi"]), cols["A"], cols["dlnM"]], bps
    )

    def consumer_d(z):
        x = log1p(z)
        phi, lnA, dlnM_scaled = p4.eval_split(pieces, x)
        A = exp(lnA)
        dlnM = dlnM_scaled / (1.0 + z)
        dphi = p4.eval_split(pieces, x, deriv=True)[0]
        th = phi - bg.lead_delta(z_stop, z)
        om = sqrt(ep.leading(model, "T", k, z)) + dphi / (1.0 + z)
        T = A * np.sin(th)
        Tp = A * (dlnM * np.sin(th) + om * np.cos(th))
        return float(T), float(Tp)

    rows = []
    for (zl, zh), pts_ in zip(band, offs_band):
        dx = k * (float(f.cs_tau(zl)) - float(f.cs_tau(zh)))
        eT = eP = 0.0
        eTx = eTx_ = 0.0
        unrepresented = []
        for z in pts_:
            T_ex, Tp_ex, env, om, *_ = rep.at(z)
            rv, rvp = ref[z]
            eTx = max(eTx, abs(T_ex - rv) / env)
            eTx_ = max(eTx_, abs(Tp_ex - rvp) / (env * om))
            try:
                v, vp = consumer_d(z)
            except ValueError:
                # the split splines hold no piece here: a run of samples between two cuts
                # held fewer than two samples, and split_splines builds no spline for it.
                # Only the "pair" arrangement can meet this (the side samples exist to
                # prevent it: p4_consumers.side_samples' docstring). Scored as infinite
                unrepresented.append(z)
                eT = eP = float("inf")
                continue
            eT = max(eT, abs(v - rv) / env)
            eP = max(eP, abs(vp - rvp) / (env * om))
        rows.append(
            {
                "z_lo": zl,
                "z_hi": zh,
                "dx": dx,
                "d": {"T": eT, "dT": eP},
                "d_exact": {"T": eTx, "dT": eTx_},
                "unrepresented": unrepresented,
            }
        )
    worst = {q: max((r["d"][q] for r in rows), default=None) for q in ("T", "dT")}
    return {
        "arrangement": arrangement,
        "rows": rows,
        "worst": worst,
        "d_failed": failed,
        "junction_moved": inp["J5"]["moved"],
        "z_stop": z_stop,
        "d_samples": d_samples,
        "src": src,
        "bg": bg,
        "rep": rep,
        "rep_full": rep_full,
        "consumer_d": consumer_d,
        "pieces": pieces,
        "Jd": Jd,
    }
