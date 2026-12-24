"""
handover prompt 29, section 2.3: Part B's controls, one (model, k) at a time, through g29_prod.py's own routes.

(a) today's stop: the numerical run of prompt 23's seeded source (the largest node at or below horizon
    exit), its stop against the recorded seeded anchor, bit for bit. Every k, both models.
(b) prompt 23's Q2 figure (production's consumer against the tight reference over Part 4's band), on
    its 6 k a model: its inputs and its references recomputed by its own ge_common.G_inputs (g29_q2_inputs.py), the objects,
    assembly and consumer by this harness. `started`: every source started at z_s, as prompt 23 had
    them. `today`: the same with the sources above today's switch seeded, as production has them.
(c) the table of [03-numeric-g-consumer-spline-...]: `sweep`, by gk_numeric_sweep.floor_for_subject unchanged;
    `harness`, the same rungs through this harness's numerical runs and GkSourcePolicyData's own numeric_Gk,
    on Part B's grid. The Radiation model is not a production one: `sweep` alone.

    python -B g29_controls.py --model LambdaCDM|QCD|Radiation --k K_INV --out PATH
"""

import argparse
import contextlib
import io
import json
import subprocess
import sys
import time
from math import expm1, log1p
from pathlib import Path
from unittest import mock

import numpy as np

import g29_common as G
from g29_common import HERE, REPO

sys.path[:0] = [str(REPO / "docs/tolerance-convergence")]
import gk_numeric_sweep as S  # noqa: E402

SWEEP = REPO / "docs/tolerance-convergence/gk_numeric_sweep.py"
P23 = REPO / "docs/handover/g-exact-phase/out"
NAMES = {"LambdaCDM": "LambdaCDMModel", "QCD": "QCDModel", "Radiation": "RadiationModel"}


def recorded(model, ik):
    for p in P23.glob("q123_reproduction_shard*of5.json"):
        for c in json.loads(p.read_text())["cells"]:
            if (c["model"], c["k_index"]) == (model, ik):
                return c
    raise RuntimeError("no record")


def sweep(name, k):
    subject = next(s for s in S.build_subjects() if s.name == NAMES[name])
    with mock.patch.object(S, "PRODUCTION_K_GRID_INV_MPC", (k,)):
        row = S.floor_for_subject(subject)["rows"][0]
    return row, subject


def harness_table(c, row):
    """(c) on the harness's route, at the rungs of the sweep's row."""
    src = np.array(c.src)
    nodes = src[src > c.zN[4.0]]
    z_r = min((z.z for z in c.M["resp"]), key=lambda z: abs(np.log(z) - np.log(c.zN[5.0])))
    knob = (S.REFERENCE.atol, S.REFERENCE.rtol)
    out = {}
    for w in row["rungs"]:
        i0 = w["start"]
        idx = list(range(i0, i0 + S.FLOOR_WINDOW_NODES))
        assert [c.src[i] for i in idx] == list(nodes[i0 : i0 + S.FLOOR_WINDOW_NODES])
        val = {i: c.num.plain(c.src[i], [z_r], knob)[z_r] for i in idx}
        # a row's sources must reach down to a node with data: the eleven nodes are the whole row here
        _, fns = c.build(z_r, [c.srcz[i] for i in idx], {c.srcz[i].store_id: v for i, v in val.items()}, {})
        skip = (len(idx) - 1 - S.FLOOR_WINDOW_SCORED) // 2
        rows = idx[::-1]
        errs, truths = [], []
        for j in range(skip, skip + S.FLOOR_WINDOW_SCORED):
            m = expm1(0.5 * (log1p(c.src[rows[j]]) + log1p(c.src[rows[j + 1]])))
            t = c.num.plain(m, [z_r], knob)[z_r][0]
            truths.append(t)
            errs.append(abs(float(fns.numeric_Gk(m)) - t))
        env = max(abs(v) for v in [v[0] for v in val.values()] + truths)
        out[w["efolds"]] = max(errs) / env
    return z_r, out


def q2(c, model_name, k_inv, rec):
    p = subprocess.run(
        [sys.executable, "-B", str(HERE / "g29_q2_inputs.py"), model_name, repr(k_inv)],
        cwd=str(REPO), capture_output=True, text=True, check=True,
    )
    inp = json.loads(p.stdout.strip().splitlines()[-1])
    inp["ref"] = {z: v for z, v in inp["ref"]}
    z_R = inp["z_R"]
    assert z_R == rec["pure"]["z_R"]
    by_z = {z.z: (i, z) for i, z in enumerate(c.srcz)}
    c.row_obj[z_R] = by_z[z_R][1]
    c.arr = c.settings()
    _, switch, limit, skey, _ = c.arr["today"]
    pts = [z for row in inp["offs_band"] for z in row]
    ends = set(inp["offs_band"][0]) | set(inp["offs_band"][-1])
    from CosmologyConcepts import redshift

    env = {z: c.wkb(redshift(store_id=5 * 10**6 + i, z=z, is_source=True), z, c.top_max, rows=[z_R])[z_R].amplitude
           for i, z in enumerate(pts)}
    out = {}
    for name in ("started", "today"):
        ph, seeded = {}, 0
        for z in inp["d_nodes"]:
            i, zo = by_z[z]
            if name == "today" and z >= switch:
                a = c.seed(skey, c.num.production(zo, c.resp_arr), z)
                ph[zo.store_id] = c.wkb(zo, limit, 2, a, rows=[z_R])[z_R]
                seeded += 1
            else:
                ph[zo.store_id] = c.wkb(zo, z, c.top_max if name == "started" else 2, rows=[z_R])[z_R]
        _, fns = c.build(z_R, [by_z[z][1] for z in sorted(inp["d_nodes"], reverse=True)], {}, ph)
        e = {z: abs(float(fns.WKB_Gk(z)) - inp["ref"][z]) / env[z] for z in pts}
        w = max(e, key=e.get)
        below = [z for z in pts if z < switch]
        out[name] = dict(worst=e[w], z=w, worst_ends=max(e[z] for z in ends), seeded=seeded, points=len(pts),
                         worst_below_switch=max(e[z] for z in below), points_below_switch=len(below))
    q = rec["pure"]["Q2"]
    out["recorded"] = dict(worst=q["ref_prod"]["value"], z=q["ref_prod"]["z"], worst_ends=q["ref_prod_ends"]["value"],
                           points=q["points"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(NAMES), required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = dict(model=a.model, k_inv=a.k, sweep_sha256=G.sha(SWEEP), provenance=G.provenance(Path(__file__).resolve()))
    row, _ = sweep(a.model, a.k)
    out["sweep"] = {str(w["efolds"]): w["max"] for w in row["rungs"]}
    if a.model != "Radiation":
        import g29_prod as B

        ik = G.KS.index(a.k)
        c = B.Cell(a.model, a.k)
        c.row_obj = {z.z: z for z in c.M["resp"]}
        c.builds_made = 0
        rec = recorded(a.model, ik)
        zo = next(z for z in c.srcz if z.z == rec["seeded"]["z_source"])
        stop = c.num.production(zo, c.resp_arr)[1]
        # prompt 23 sampled the run on the source grid; the anchor is a root on the dense solution
        out["stop"] = dict(mine=stop[0], recorded=rec["seeded"]["z_init"], equal=stop[0] == rec["seeded"]["z_init"],
                           z_source=zo.z)
        z_r, h = harness_table(c, row)
        out["harness"] = {str(n): v for n, v in h.items()}
        out["z_response"] = dict(sweep=row["z_response"], harness=z_r)
        if rec.get("pure"):
            with contextlib.redirect_stdout(io.StringIO()):
                out["q2"] = q2(c, a.model, a.k, rec)
    out["wall"] = time.perf_counter() - t0
    G.write_json(a.out, out)


if __name__ == "__main__":
    main()
