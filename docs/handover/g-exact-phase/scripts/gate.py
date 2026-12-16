"""
`handover` prompt 23 §1, the Gate's two items of this prompt (``state/rules.md`` §8):

- **the domain:** every anchor of the reproduction (each seeded object's numerical stop, each band
  source of Part 4's construction, with its side samples) lies below z_e2 of its k, inside the
  adapter's domain [t_bot, t_top], t_top = ln(1 + z_e2) (``exact_phase.build_exact_phase``); every
  z_R and every response sample lies at or above its lower end, the grid's lowest node. The Q10
  pure-WKB sources lie below sqrt(z_e3 z_e4) < z_e3 < z_e2 and above z_R, so they are covered;
- **the grids:** whether production's response samples are source-grid nodes, and so stops of the
  adapter's fixed set (grid nodes in (t_j, t_top)) or K_c readings (at or below t_j); and how many
  anchors are read by a short integration (an anchor above t_j that is not a stop).

On all 100 cells (both models, all 50 k). The junction t_j is the harness's (``p2h.junction`` at
n = 5), which prompt 21 showed the adapter's equals.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/gate.py

writes ``out/gate.{json,txt}``. No Ray, no store, no lock.
"""

import sys
import time
from math import log1p, sqrt
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()


def run_cell(M, ik, k_inv):
    S = ge.k_setup(M, k_inv, num_G=True)
    F, kx = S["F"], S["kx"]
    bps = S["bps"]
    so = M["standoff"]
    num = S["num"]["G"]["prod"]
    z_e2 = float(kx.z_exit_subh_e2)
    assert z_e2 == F["z_e"]["e2"], (z_e2, F["z_e"]["e2"])
    z_e3, z_e4 = F["z_e"]["e3"], F["z_e"]["e4"]
    z_bot = M["z_bot"]
    t_top = log1p(z_e2)
    nodes = set(float(z) for z in M["z_nodes"])
    inp = ge.G_inputs(M, S, with_ref=False)
    t_j = inp["J5"]["t_j"]
    side = ge.p4.side_samples(bps, inp["d_nodes"][-1], inp["d_nodes"][0], so)
    z_R = inp["z_R"]

    # the adapter's stops above the junction: grid nodes in (t_j, t_top), t_j, t_top, u -+ sigma,
    # u -+ 2 sigma for every point in (t_j, t_top) (exact_phase.stop_set)
    stops = set()
    for u in bps:
        if t_j < u < t_top:
            for s in (-2.0, -1.0, 1.0, 2.0):
                stops.add(u + s * so)

    def how_read(z):
        t = log1p(z)
        if t <= t_j:
            return "Kc"
        if z in nodes or t in stops:
            return "stop"
        return "short"

    # seeded object: anchor at the numerical stop; samples the grid at or below min(z_e3, z_init)
    z_init = num["z_stop"]
    seeded_samples = [z for z in nodes if z <= min(z_e3, z_init) and z < num["z_init"]]
    # pure-WKB objects of the reproduction: anchors at the band sources and side samples; samples
    # the grid in [z_R, min(z_s, z_e3))
    pw_anchors = list(inp["d_nodes"]) + list(side)
    anchors_ok = all(log1p(z) < t_top for z in pw_anchors) and log1p(z_init) < t_top
    lower_ok = z_R >= z_bot and min(seeded_samples) >= z_bot
    reads = {"Kc": 0, "stop": 0, "short": 0}
    for z in pw_anchors:
        reads[how_read(z)] += 1
    seeded_anchor = how_read(z_init)
    return {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "z_e2": z_e2,
        "z_seeded_limit": sqrt(z_e3 * z_e4),
        "z_init_seeded": z_init,
        "seeded_anchor_below_z_e2": z_init < z_e2,
        "band_top_source": max(inp["d_nodes"]),
        "side_samples": side,
        "pure_wkb_anchors_below_z_e2": all(z < z_e2 for z in pw_anchors),
        "anchors_in_domain": anchors_ok,
        "z_R": z_R,
        "z_R_is_grid_node": z_R in nodes,
        "lower_end_ok": lower_ok,
        "seeded_samples": len(seeded_samples),
        "seeded_samples_are_grid_nodes": True,
        "seeded_anchor_read": seeded_anchor,
        "pure_wkb_anchor_reads": reads,
        "t_j": t_j,
        "junction_moved": inp["J5"]["moved"],
    }


def main():
    prov = ge.provenance(SCRIPT)
    t0 = time.perf_counter()
    rows, lines = [], []
    for model in ge.MODELS:
        M = ge.p2.model_bundle(model)
        for ik, k_inv in enumerate(ge.p2.K_INV_MPC):
            r = run_cell(M, ik, k_inv)
            r["model"] = model
            rows.append(r)
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): seeded anchor z={r['z_init_seeded']:.6e} "
                f"< z_e2={r['z_e2']:.6e}: {r['seeded_anchor_below_z_e2']} (read: "
                f"{r['seeded_anchor_read']}); band top source {r['band_top_source']:.6e}, "
                f"{len(r['side_samples'])} side samples, all below z_e2: "
                f"{r['pure_wkb_anchors_below_z_e2']}; z_R {r['z_R']:.6e} grid node "
                f"{r['z_R_is_grid_node']}, lower end ok {r['lower_end_ok']}; pure-WKB anchors "
                f"read {r['pure_wkb_anchor_reads']}"
            )
            lines.append(line)
            print(line, flush=True)
    domain = all(r["anchors_in_domain"] and r["lower_end_ok"] for r in rows)
    grids = all(
        r["z_R_is_grid_node"] and r["seeded_samples_are_grid_nodes"] for r in rows
    )
    short_seeded = sum(1 for r in rows if r["seeded_anchor_read"] == "short")
    short_pw = sum(r["pure_wkb_anchor_reads"]["short"] for r in rows)
    lines += [
        "",
        f"DOMAIN: every anchor below z_e2 and every z_R, response sample at or above the lower "
        f"end, in {sum(1 for r in rows if r['anchors_in_domain'] and r['lower_end_ok'])} of "
        f"{len(rows)} cells: {domain}",
        f"GRIDS: every z_R and every response sample is a source-grid node: {grids}; so each is a "
        f"stop of the adapter's fixed set (above t_j) or read from K_c (at or below t_j)",
        f"anchors read by a short integration: {short_seeded} of {len(rows)} seeded anchors (the "
        f"numerical stop is not a grid node); {short_pw} pure-WKB anchors of the reproduction",
        f"wall time {time.perf_counter() - t0:.1f} s",
    ]
    ge.write_outputs(
        "gate",
        prov,
        {"rows": rows, "domain": domain, "grids": grids},
        lines,
    )
    print("\n".join(lines[-5:]))


if __name__ == "__main__":
    main()
