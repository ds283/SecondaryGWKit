"""
Shared pieces of `handover` prompt 23's records: the paths, the provenance every output names, the
shards of prompt 19's Parts 3 and 4, Part 4's G inputs recomputed live, and Part 4's option (d)
consumer of G in each of the three end arrangements of ``state/rules.md`` §1.

The harness copies in ``docs/handover/hybrid-breakpoints/scripts/`` are imported read-only,
through prompt 19's ``bp_common.py`` (which puts ``from_18/``, ``from_16/`` and ``from_17/`` on
``sys.path``), and prompt 22's ``te_common.py`` for its T inputs. Every function of the harness this
module can call, it calls (``option_d``, ``split_splines``, ``eval_split``, ``unwrapped``,
``side_samples``, ``off_points``, ``numeric_at``, ``br.Rep``); the one thing rebuilt here is
``G_part``'s ``consumer_d`` closure, in each arrangement, because ``G_part`` does not hand it out.
It splines what ``G_part`` splines since rules.md §0's change (the amplitude's logarithm), and
``q4_arrangements.py`` checks that its "side" arrangement equals ``G_part``'s own result, bit for
bit, on Part 4's 12 cells.

No Ray, no store beyond ``StoreFixtures/``, no lock.
"""

import hashlib
import json
import platform
import subprocess
import sys
from math import exp, expm1, log, log1p
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPTS = Path(__file__).resolve().parent
RECORDS = SCRIPTS.parent
OUT = RECORDS / "out"
REPO = SCRIPTS.parents[3]
HARNESS = REPO / "docs" / "handover" / "hybrid-breakpoints" / "scripts"
P19_OUT = REPO / "docs" / "handover" / "hybrid-breakpoints" / "out"
P22_SCRIPTS = REPO / "docs" / "handover" / "t-exact-phase" / "scripts"
RULES = RECORDS / "state" / "rules.md"

for _p in (REPO, HARNESS, P22_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import te_common as te  # noqa: E402  (prompt 22's; imports bp_common, which sets the copies' paths)

import numpy as np  # noqa: E402
import scipy  # noqa: E402

br, ep, p1, p2, p2h, p4 = te.br, te.ep, te.p1, te.p2, te.p2h, te.p4

from ComputeTargets.BackgroundModel import (  # noqa: E402
    BREAK_POINT_ALL,
    BREAK_POINT_DISCONTINUITY,
    _cosmology_break_points,
)

MODELS = ("LambdaCDM", "QCD")
G_K_INDICES = tuple(p4.G_K_INDICES)
ARRANGEMENTS = ("unsplit", "pair", "side")

COPIES = te.COPIES + ("../../t-exact-phase/scripts/te_common.py",)

#: production files whose SHA-256 every output names (those that exist in the tree it ran on)
PRODUCTION = (
    "ComputeTargets/exact_phase.py",
    "ComputeTargets/GkWKBIntegration.py",
    "ComputeTargets/GkSource.py",
    "ComputeTargets/GkSourcePolicyData.py",
    "ComputeTargets/spline_wrappers.py",
    "ComputeTargets/primitive_phase.py",
    "ComputeTargets/TkWKBIntegration.py",
    "ComputeTargets/TkSourceFunctions.py",
    "ComputeTargets/QuadSourceIntegral.py",
    "ComputeTargets/phase_residual.py",
    "ComputeTargets/source_grid_density.py",
    "Quadrature/integrators/WKB_phase_function.py",
    "ObjectFactories/GkWKBIntegration.py",
    "ObjectFactories/GkSource.py",
    "ObjectFactories/TkWKBIntegration.py",
    "config/datastore.py",
    "config/sharding.py",
    "config/fingerprint.py",
    "main.py",
)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(script, extra=()) -> dict:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True
    ).stdout
    scripts = {
        p.name: sha256_of(p)
        for p in sorted(SCRIPTS.glob("*.py"))
        if p.name in ("ge_common.py", "ge_prod.py") + tuple(extra)
    }
    return {
        "script": str(Path(script).resolve().relative_to(REPO)),
        "script_sha256": sha256_of(script),
        "shared_scripts_sha256": scripts,
        "rules_md_sha256": sha256_of(RULES),
        "production_sha256": {
            p: sha256_of(REPO / p) for p in PRODUCTION if (REPO / p).exists()
        },
        "harness_copies_sha256": {
            c: sha256_of(HARNESS / c) for c in COPIES if (HARNESS / c).exists()
        },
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
    ]
    for c, s in prov["shared_scripts_sha256"].items():
        out.append(f"# shared script {c} sha256 {s}")
    out.append(f"# state/rules.md sha256 {prov['rules_md_sha256']}")
    out.append(f"# git HEAD {prov['git_head']} (tree dirty: {prov['tree_dirty']})")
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


def sig3(v):
    """``v`` rounded to three significant figures (rules.md §1); inf stays inf."""
    if v is None or not np.isfinite(v) or v == 0.0:
        return v
    return float(f"{v:.2e}")


def no_larger(a, b):
    """rules.md §1: a is no larger than b at three significant figures (None means no figure)."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return sig3(a) <= sig3(b)


def shard_of(model, ik, nshards):
    """Prompt 19's assignment of a (model, k) cell to a shard (``p4_consumers.main``)."""
    return (MODELS.index(model) * len(p2.K_INV_MPC) + ik) % nshards


def k_index(k_inv):
    return te.k_index(k_inv)


# ---------------------------------------------------------------------------------------------
# prompt 19's shards
# ---------------------------------------------------------------------------------------------


def load_p4_G():
    """Every G cell of out/p4_consumers_shard{0..4}of5.json, keyed (model, k index)."""
    cells = {}
    for i in range(5):
        body = json.loads((P19_OUT / f"p4_consumers_shard{i}of5.json").read_text())
        for model, d in body["per_k"].items():
            for kk, rec in d.items():
                if not rec.get("G"):
                    continue
                ik = k_index(float(kk))
                assert (model, ik) not in cells
                cells[(model, ik)] = rec["G"]
    return cells


def load_p4_T():
    return te.load_p4_T()


def load_p3_G():
    """Part 3's G cells at n = 5, keyed (model, k index): a list per cell, one per setting."""
    cells = {}
    for path in sorted(P19_OUT.glob("p3_option_d_shard*of5.json")):
        body = json.loads(path.read_text())
        for c in body["cells"]:
            if c["sector"] != "G" or c["junction"]["n"] != 5:
                continue
            cells.setdefault((c["model"], k_index(float(c["k_inv_Mpc"]))), []).append(c)
    return cells


# ---------------------------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------------------------


def declared_points(M):
    return te.declared_points(M)


def discontinuities_z(M):
    return te.discontinuities_z(M)


def location(z_lo, z_hi, disc):
    return te.location(z_lo, z_hi, disc)


def near_point_intervals(intervals, bps):
    """rules.md §1: the indices of the intervals (z_lo, z_hi) that hold a declared point (u in t)
    or are next to one that does."""
    zp = [expm1(u) for u in bps]
    hold = [i for i, (zl, zh) in enumerate(intervals) if any(zl < z < zh for z in zp)]
    near = set()
    for i in hold:
        near.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(intervals))
    return sorted(near)


# ---------------------------------------------------------------------------------------------
# a cell: k's facts, and Part 4's G inputs recomputed live
# ---------------------------------------------------------------------------------------------


def k_setup(M, k_inv, num_G=False):
    """
    The facts ``p4_consumers.G_part`` reads from ``p2_hybrid.k_setup``'s result (``F``, ``k``,
    ``kx``, ``bps``); with ``num_G``, also production's numerical G for Part 3's source at the
    ``prod`` level (``p2h.numeric_run``), the only numerical run Part 3's G check needs here.
    """
    F = p2.k_facts(M, k_inv)
    F["k_inv"] = k_inv
    kw, kx, pl = p2.exit_times(M["cosmo"], M["units"], k_inv)
    bps = [float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"])]
    assert bps == declared_points(M)
    S = {"F": F, "kx": kx, "kw": kw, "k": kw.k, "pl": pl, "bps": bps, "num": {}}
    if num_G:
        lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["G"]}
        S["num"]["G"] = {"prod": p2h.numeric_run(M, kx, "G", *lev["prod"])}
    return S


def G_inputs(M, S, with_ref=True):
    """
    The part of ``p4_consumers.G_part`` that does not depend on the arrangement of end samples,
    line for line: the nodes, z_R, the band, the baseline's off-node sources (K is stopped at
    them, so they are kept), ``d_nodes`` and, with ``with_ref``, the tight reference at the band's
    off-node sources (the only ones the (d) consumer is scored at).
    """
    model = M["model"]
    kx = S["kx"]
    lev = {lab: (a, r) for lab, a, r in p2h.NUM_LEVELS["G"]}
    F = S["F"]
    J5 = p2h.junction(M, S, "G", p4.N_HANDOVER)
    z_b = expm1(J5["t_j"])
    nodes = sorted((float(z) for z in M["z_nodes"]), reverse=True)
    z_R = max(z for z in nodes if z <= z_b)
    i_R = nodes.index(z_R)
    z_top = F["G_stop"]["z"]
    z_e4 = F["z_e"]["e4"]
    i_top = max(i for i, z in enumerate(nodes) if z >= z_top)
    band_nodes_i = list(range(i_top, i_R))
    band = [(nodes[i + 1], nodes[i]) for i in range(i_top, i_R - 1)]
    i_e4 = max(i for i, z in enumerate(nodes) if z >= z_e4)
    base = [
        (nodes[i + 1], nodes[i])
        for i in range(max(0, i_e4 - p4.BASELINE_INTERVALS), i_e4)
    ]
    offs_band = p4.off_points(band)
    offs_base = p4.off_points(base)
    src_e5_i = list(range(max(0, i_top - p4.SPLINE_MARGIN), i_R))
    all_off = [z for row in offs_band + offs_base for z in row]
    ref = None
    if with_ref:
        ref = {}
        for row in offs_band:
            for z in row:
                ref[z] = p4.numeric_at(
                    M, kx, "G", p4.redshift_of(z), [z_R], *lev["tight"]
                )[z_R][0]
    d_nodes = [nodes[i] for i in src_e5_i]
    return {
        "model": model,
        "J5": J5,
        "nodes": nodes,
        "z_R": z_R,
        "i_R": i_R,
        "z_top": z_top,
        "i_top": i_top,
        "band_nodes_i": band_nodes_i,
        "band": band,
        "offs_band": offs_band,
        "all_off": all_off,
        "ref": ref,
        "d_nodes": d_nodes,
    }


def G_src(M, S, bps, inp):
    """``G_part``'s option (d) solve, stopped exactly as Part 4 stopped it (rules.md §1): one
    ``Src`` per cell, shared by the three arrangements. Returns (src, bg, failed, side).
    """
    so = M["standoff"]
    d_nodes = inp["d_nodes"]
    side = p4.side_samples(bps, d_nodes[-1], d_nodes[0], so)
    d_samples = d_nodes + side
    stops_t = [log1p(z) for z in d_samples + inp["all_off"] + [inp["z_R"]]]
    src, Jd, failed = p4.option_d(M, S, "G", bps, stops_t)
    bg = br.Bg(M["model"], "G", S["k"])
    return src, bg, failed, side


def G_exact(M, bps, src, bg, z_R):
    """``G_part``'s ``exact``: the representation matched to (0, 1) at z_s, read at z_R; returns
    (G, G', env, omega, dlnM, phase) as ``br.Rep.at``."""
    so = M["standoff"]
    t_R = log1p(z_R)

    def exact(z_s):
        rep = br.Rep(bg, src, z_s, 0.0, 1.0, bps, so, t_R - 1.0e-9)
        return rep.at(z_R)

    return exact


def G_part_d(M, bps, inp, src, bg, side, arrangement, exact=None):
    """
    ``p4_consumers.G_part``'s (d) consumer in one of rules.md §1's arrangements, from ``G_inputs``
    and ``G_src``: the samples, the split splines of the amplitude's logarithm and of the unwrapped
    phi_G, and ``consumer_d``. Returns a dict with ``consumer`` (z_s -> G, raising ``ValueError``
    where no piece holds z_s), ``pieces``, ``samples`` and the sampled columns.
    """
    assert arrangement in ARRANGEMENTS
    z_R = inp["z_R"]
    if exact is None:
        exact = G_exact(M, bps, src, bg, z_R)
    samples = list(inp["d_nodes"]) + (list(side) if arrangement == "side" else [])
    amp, phi = [], []
    for z_s in samples:
        G, Gp, env, om, dlnM, ph = exact(z_s)
        amp.append(env)
        phi.append(ph + bg.lead_delta(z_s, z_R))
    xd = [log1p(z) for z in samples]
    cuts = [] if arrangement == "unsplit" else bps
    # the amplitude is splined as its logarithm (rules.md §0, as G_part since the user's decision
    # of 2026-12-16)
    pieces = p4.split_splines(xd, [[log(a) for a in amp], p4.unwrapped(xd, phi)], cuts)

    def consumer(z_s):
        lnA, ph = p4.eval_split(pieces, log1p(z_s))
        return exp(lnA) * np.sin(-bg.lead_delta(z_s, z_R) + ph)

    return {
        "arrangement": arrangement,
        "consumer": consumer,
        "pieces": pieces,
        "samples": samples,
        "amp": amp,
        "phi": phi,
    }


def score_band(inp, consumer, exact, against="rep"):
    """
    rules.md §1's measure: per band interval, the largest |G_c - G_x|/env over its three off-node
    sources, with G_x the representation read directly (``against="rep"``) or the tight
    reference (``"tight"``), env the representation's. An unrepresented source scores +inf.
    Returns the rows.
    """
    rows = []
    for (zl, zh), pts_ in zip(inp["band"], inp["offs_band"]):
        e, unrep = 0.0, []
        for z in pts_:
            G_ex, _, env, *_ = exact(z)
            x = G_ex if against == "rep" else inp["ref"][z]
            try:
                v = float(consumer(z))
            except ValueError:
                unrep.append(z)
                e = float("inf")
                continue
            e = max(e, abs(v - x) / env)
        rows.append({"z_lo": zl, "z_hi": zh, "err": e, "unrepresented": unrep})
    return rows
