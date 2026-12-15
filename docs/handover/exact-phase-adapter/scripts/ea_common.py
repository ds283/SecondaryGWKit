"""
Shared pieces of `handover` prompt 21's records: the paths, the provenance every output names, the
JSON of prompt 19's Part 3, the harness's per-k facts and its cell, the harness's operators, and the
comparison formulas of ``state/rules.md`` §1.

The harness copies in ``docs/handover/hybrid-breakpoints/scripts/`` are imported read-only, through
prompt 19's ``bp_common.py`` (which puts ``from_18/``, ``from_16/`` and ``from_17/`` on
``sys.path``). They are never edited, and no bytecode is written beside them. The only patch is
``Collocation.kummer_collocation.interval_operators``, replaced inside one process by
``harness_operators`` for the decomposition, and restored.

No Ray, no store, no lock.
"""

import hashlib
import json
import platform
import subprocess
import sys
from math import expm1, log1p
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPTS = Path(__file__).resolve().parent
RECORDS = SCRIPTS.parent
OUT = RECORDS / "out"
REPO = SCRIPTS.parents[3]
HARNESS = REPO / "docs" / "handover" / "hybrid-breakpoints" / "scripts"
P19_OUT = REPO / "docs" / "handover" / "hybrid-breakpoints" / "out"
RULES = RECORDS / "state" / "rules.md"
ADAPTER = REPO / "ComputeTargets" / "exact_phase.py"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import bp_common as bc  # noqa: E402  (sets the copies' paths)

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402
import p2_hybrid as p2h  # noqa: E402

from Collocation import kummer_collocation as kcol  # noqa: E402
from ComputeTargets import exact_phase as xp  # noqa: E402
from ComputeTargets.BackgroundModel import (  # noqa: E402
    BREAK_POINT_ALL,
    _cosmology_break_points,
)

#: the harness's names for the sectors, and production's
SECT = {"T": "Tk", "G": "Gk"}
MODELS = ("LambdaCDM", "QCD")
REF = "24:1e-11:1e-11"
ALT = "32:1e-10:1e-10"
#: the reading fields compared bit for bit (rules.md §3), the JSON's name -> the adapter's
FIELDS = {
    "z": "z",
    "alpha": "alpha",
    "omega": "omega",
    "p": "p",
    "dlnM": "dlnM_dz",
    "dlnM_scale": "dlnM_scale",
    "dln_omega_dz": "dln_omega_dz",
    "R": "R",
}
#: the bars of rules.md §1
BARS = {"alpha": 1.0e-9, "p": 1.0e-9, "R": 1.0e-9, "dlnM": 1.0e-9}

COPIES = (
    "bp_common.py",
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
        "ea_common_sha256": sha256_of(__file__),
        "exact_phase_sha256": sha256_of(ADAPTER),
        "collocation_sha256": {
            str(p.relative_to(REPO)): sha256_of(p)
            for p in sorted((REPO / "Collocation").glob("*.py"))
        },
        "harness_copies_sha256": {c: sha256_of(HARNESS / c) for c in COPIES},
        "rules_md_sha256": sha256_of(RULES),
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
        f"# ea_common.py sha256 {prov['ea_common_sha256']}",
        f"# ComputeTargets/exact_phase.py sha256 {prov['exact_phase_sha256']}",
        f"# state/rules.md sha256 {prov['rules_md_sha256']}",
        f"# git HEAD {prov['git_head']} (tree dirty: {prov['tree_dirty']})",
    ]
    for c, s in prov["harness_copies_sha256"].items():
        out.append(f"# harness {c} sha256 {s}")
    for c, s in prov["collocation_sha256"].items():
        out.append(f"# {c} sha256 {s}")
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


def write_outputs(out_dir, name, prov, payload, lines):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps({"provenance": prov} | payload, indent=1, default=_default) + "\n"
    )
    (out_dir / f"{name}.txt").write_text(
        "\n".join(header_lines(f"{name}.txt", prov) + list(lines)) + "\n"
    )


def hx(v):
    return None if v is None else float(v).hex()


# ---------------------------------------------------------------------------------------------
# prompt 19's Part 3 JSON
# ---------------------------------------------------------------------------------------------


def load_p19_cells():
    """Every cell of out/p3_option_d_shard{0..4}of5.json, keyed (model, k index, sector, n)."""
    cells = {}
    for i in range(5):
        body = json.loads((P19_OUT / f"p3_option_d_shard{i}of5.json").read_text())
        for c in body["cells"]:
            ik = k_index(c["k_inv_Mpc"])
            key = (c["model"], ik, c["sector"], c["junction"]["n"])
            assert key not in cells
            cells[key] = c
    return cells


def k_index(k_inv):
    """The index of k_inv among production's 50 k, matched within 1e-3 (as p3_option_d)."""
    hits = [i for i, kk in enumerate(p2.K_INV_MPC) if abs(k_inv / kk - 1.0) <= 1e-3]
    assert len(hits) == 1, (k_inv, hits)
    return hits[0]


# ---------------------------------------------------------------------------------------------
# the harness's per-(model, k) facts and its cell at the reference setting
# ---------------------------------------------------------------------------------------------


def declared_points(M):
    """The declared points in t over the grid's range, as p2_hybrid.k_setup reads them."""
    return [
        float(u)
        for u in _cosmology_break_points(
            M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL
        )
    ]


def k_setup_live(M, k_inv):
    """
    ``p2_hybrid.k_setup``'s facts for one k, with the numerical runs at the ``prod`` and ``tight``
    levels only (the ``tightest`` level and production's rho enter no reading compared here).
    """
    F = p2.k_facts(M, k_inv)
    F["k_inv"] = k_inv
    kw, kx, pl = p2.exit_times(M["cosmo"], M["units"], k_inv)
    num = {}
    for sector in ("T", "G"):
        num[sector] = {}
        for lab, atol, rtol in p2h.NUM_LEVELS[sector][:2]:
            num[sector][lab] = p2h.numeric_run(M, kx, sector, atol, rtol)
    assert num["T"]["prod"]["z_stop"] == F["T_stop"]["z"]
    bps = [float(u) for u in _cosmology_break_points(M["cosmo"], M["z_bot"], M["z_hi"])]
    assert bps == declared_points(M)
    return {"F": F, "kx": kx, "k": kw.k, "num": num, "bps": bps}


def harness_cell(M, S, sector, n):
    """
    ``p3_option_d.run_cell`` at the reference setting, from its pieces: the junction, the
    segments, the reading points, the K stops, K_c, K (continuous restart where it crosses a
    point) and the readings, each formed exactly as ``run_cell`` forms it.
    """
    model, cosmo, so = M["model"], M["cosmo"], M["standoff"]
    k, F, bps = S["k"], S["F"], S["bps"]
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
    z_e6 = F["z_e"]["e6"]
    samp_z = [z for z in num["prod"]["z"] if z_e6 <= z <= num["prod"]["z_stop"]]
    samp_zt = [z for z in num["tight"]["z"] if z_e6 <= z <= num["tight"]["z_stop"]]
    samp_t = sorted(set(log1p(z) for z in samp_z + samp_zt))
    segsK, crossed = hy.k_segments(t_j, t_e2, bps, so)
    k_stops = sorted(
        set(
            hy.stop_t(t, segsK) for t in [p[1] for p in pts] + samp_t if t_j < t <= t_e2
        )
    )
    ivs, att, qe, log_ = hy.solve_kc(model, sector, k, segs, 1.0e-11, 24)
    sol = kc.Solution(ivs)
    failed = [iv for iv in ivs if iv.failed]
    summary = {
        "intervals": len(ivs),
        "attempts": att,
        "failed": len(failed),
        "failed_t": [(iv.ta, iv.tb) for iv in failed],
        "q_evals": qe,
        "strict": hy.strict_test(ivs, log_),
    }
    iv_j, y_j, p_j, R_j = sol.state(t_j)
    assert iv_j.tb == t_j
    restart = "continuous" if crossed else "same"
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
        1.0e-11,
        stops=k_stops,
        restart=restart,
    )
    Jn = hy.Joined(model, sector, k, t_j, sol, K)
    reads, where = {}, {}
    for nm, t, sd in pts:
        tt = hy.stop_t(t, segsK) if t > t_j else t
        where[nm] = (tt, sd)
        if t > t_j and K["status"] != "ok":
            reads[nm] = None
            continue
        r = Jn.read(tt, sd)
        lo, hi = min(tt, log1p(stop_z)), max(tt, log1p(stop_z))
        r["R_path_failed"] = any(
            iv.failed and iv.tb >= lo and iv.ta <= hi for iv in sol.ivs
        )
        reads[nm] = r
    return {
        "J": J,
        "segs": [(a, b, n0) for a, b, n0, _ in segs],
        "points": [p[0] for p in pts],
        "where": where,
        "k_stops": k_stops,
        "ivs": [(iv.ta, iv.tb, iv.depth) for iv in ivs],
        "attempts": att,
        "summary": summary,
        "K": K,
        "crossed": crossed,
        "reads": reads,
    }


# ---------------------------------------------------------------------------------------------
# the harness's operators, for the decomposition
# ---------------------------------------------------------------------------------------------


def harness_operators(t_a, t_b, degree):
    """kc_solver.Interval's operators, as it forms them: Trefethen's cheb_D and its affine map
    (prompt 20's ``harness_equivalence.harness_operators``)."""
    XI, DXI, D2XI, W = kc.operators(degree)
    L = t_b - t_a
    t = t_a + (XI + 1.0) * L / 2.0
    D1 = DXI * (2.0 / L)
    D2 = D2XI * (2.0 / L) ** 2
    return t, D1, D2, W * (L / 2.0)


class harness_ops:
    """Context: ``Collocation.kummer_collocation.interval_operators`` is the harness's inside it."""

    def __enter__(self):
        self.original = kcol.interval_operators
        kcol.interval_operators = harness_operators
        return self

    def __exit__(self, *exc):
        kcol.interval_operators = self.original
        return False


# ---------------------------------------------------------------------------------------------
# the comparison formulas (rules.md §1)
# ---------------------------------------------------------------------------------------------


def diffs(a, h):
    """
    rules.md §1 between two readings given as dicts in the JSON's names: relative alpha, absolute
    p, absolute R, d ln M/dz over the second's scale.
    """
    return {
        "alpha": abs(a["alpha"] / h["alpha"] - 1.0),
        "p": abs(a["p"] - h["p"]),
        "R": abs(a["R"] - h["R"]),
        "dlnM": abs(a["dlnM"] - h["dlnM"]) / h["dlnM_scale"],
    }


def adapter_read_dict(r):
    """A PhaseReading in the JSON's names."""
    return {jn: getattr(r, an) for jn, an in FIELDS.items()}


def gap_move(t, points, so):
    """hy.stop_t's rule for a t in K's band: a t inside a standoff gap goes to the nearer end."""
    for u in points:
        lo, hi = u - so, u + so
        if lo < t < hi:
            return lo if t - lo <= hi - t else hi
    return t


def z_of(t):
    return expm1(t)
