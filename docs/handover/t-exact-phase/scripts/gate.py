"""
`handover` prompt 22's Gate (prompt §1), the items the orchestrator left to this prompt:

1. the shards hold 100 T cells, 50 per model;
2. in every one, z_init (today's numerical stop, the shard's ``z_stop_today``) lies inside the
   adapter's domain [z_bot, z_e2] and below z_e2 (z_e2 from the cell's exit times, live);
3. Part 4's sample nodes (``nodes`` in ``T_part``: today's numerical run's samples) are production's
   source grid, a contiguous run of the model's grid, carrying the straddling pair at each declared
   point, checked on one QCD cell (C2, k = 2.1637e8) against ``CosmologyConcepts/wavenumber.py``'s
   construction: the pair at z_b -+ SOURCE_GRID_BREAK_STANDOFF (10^d - 1)(1 + z_b), d the base
   grid's step in log10 z. The pair need not be the nearest nodes to the point: a refinement or base
   node may lie between a member and the point (``build_z_sample``'s mesh guard keeps nodes clear of
   the members, not of the point); the script reports how many.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/gate.py

No Ray, no store, no lock.
"""

import sys
from math import expm1, log1p
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

from CosmologyConcepts.wavenumber import SOURCE_GRID_BREAK_STANDOFF  # noqa: E402

SCRIPT = Path(__file__).resolve()
CHECK_K_INDEX = 47


def main():
    prov = te.provenance(SCRIPT)
    lines, payload = [], {}
    cells = te.load_p4_T()
    per_model = {m: sum(1 for (mm, _) in cells if mm == m) for m in te.MODELS}
    lines.append(f"1. T cells in the shards: {len(cells)} ({per_model})")
    payload["cells"] = len(cells)
    payload["per_model"] = per_model
    ok_all = len(cells) == 100 and all(v == 50 for v in per_model.values())

    bad = []
    margins = {}
    for model in te.MODELS:
        M = te.p2.model_bundle(model)
        worst_margin = None
        for ik, k_inv in enumerate(te.p2.K_INV_MPC):
            rec = cells[(model, ik)]
            z_init = rec["z_stop_today"]
            kw, kx, pl = te.p2.exit_times(M["cosmo"], M["units"], k_inv)
            z_e2 = kx.z_exit_subh_e2
            inside = M["z_bot"] < z_init < z_e2
            if not inside:
                bad.append((model, ik, z_init, z_e2))
            m = log1p(z_e2) - log1p(z_init)
            worst_margin = m if worst_margin is None else min(worst_margin, m)
        margins[model] = worst_margin
        lines.append(
            f"2. {model}: z_init inside (z_bot, z_e2) in "
            f"{50 - sum(1 for b in bad if b[0] == model)} of 50 cells; smallest "
            f"log(1+z_e2) - log(1+z_init) = {worst_margin:.4f}"
        )
        if model == "QCD":
            S = te.k_setup_T(M, te.p2.K_INV_MPC[CHECK_K_INDEX])
            nodes = list(S["num"]["T"]["prod"]["z"])
            grid = [float(z) for z in M["z_nodes"]]
            i0 = grid.index(nodes[0])
            contiguous = grid[i0 : i0 + len(nodes)] == nodes
            lines.append(
                f"3. QCD k index {CHECK_K_INDEX}: Part 4's {len(nodes)} nodes are the grid's "
                f"nodes {i0}..{i0 + len(nodes) - 1}, contiguous and identical: {contiguous}"
            )
            payload["nodes_contiguous"] = contiguous
            ok_all = ok_all and contiguous
            # the base grid's step in log10 z, read off the grid far from any point: the
            # median of the log10 steps
            import numpy as np

            steps = np.abs(np.diff(np.log10(np.asarray(grid))))
            d = float(np.median(steps))
            standoff_rel = SOURCE_GRID_BREAK_STANDOFF * (10.0**d - 1.0)
            pts = []
            for u in te.declared_points(M):
                zb = expm1(u)
                # the pair members: grid nodes at z_b -+ standoff_rel (1 + z_b), to 1e-6 of the
                # standoff (the median step is the base grid's to that accuracy)
                want_a = zb + standoff_rel * (1.0 + zb)
                want_b = zb - standoff_rel * (1.0 + zb)
                tol = 1e-6 * standoff_rel * (1.0 + zb)
                above = [z for z in grid if abs(z - want_a) <= tol]
                below = [z for z in grid if abs(z - want_b) <= tol]
                nearest_a = min(z for z in grid if z > zb)
                nearest_b = max(z for z in grid if z < zb)
                pair = len(above) == 1 and len(below) == 1
                in_nodes = pair and above[0] in nodes and below[0] in nodes
                between = sorted(z for z in grid if want_b + tol < z < want_a - tol)
                pts.append(
                    {
                        "z_b": zb,
                        "expected_rel": standoff_rel,
                        "pair": pair,
                        "pair_z": [above[0], below[0]] if pair else None,
                        "nodes_between_pair": between,
                        "nearest_rel": [
                            (nearest_a - zb) / (1.0 + zb),
                            (zb - nearest_b) / (1.0 + zb),
                        ],
                        "in_part4_nodes": in_nodes,
                    }
                )
                ok_all = ok_all and pair
                lines.append(
                    f"   point z = {zb:.6e}: pair at -+{standoff_rel:.6e} relative in (1+z) "
                    f"(median base step {d:.6e} in log10 z) present: {pair}; other nodes between "
                    f"its members: {len(between)} (nearest nodes at +{(nearest_a - zb) / (1.0 + zb):.3e}"
                    f" / -{(zb - nearest_b) / (1.0 + zb):.3e}); pair among Part 4's nodes for this "
                    f"k: {in_nodes}"
                )
            payload["pairs"] = pts
    payload["z_init_outside"] = bad
    payload["margins"] = margins
    ok_all = ok_all and not bad
    lines.append(f"GATE (items 1-3): {'PASS' if ok_all else 'FAIL'}")
    payload["pass"] = ok_all
    te.write_outputs("gate", prov, payload, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
