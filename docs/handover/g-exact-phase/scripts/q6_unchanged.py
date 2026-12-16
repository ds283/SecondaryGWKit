"""
`handover` prompt 23 §2.8, Q6 (a), (d) and (e) (``state/rules.md`` §5): what lies outside G and must
not move.

- **(a) T's stored values,** on prompt 22's Q6 sample (QCD k indices 22 and 47, LambdaCDM 47): a
  ``TkWKBIntegration`` seeded at today's numerical stop as prompt 22's ``te_prod.tk_object``
  builds it ("new" path), ``compute()``'s task through its plain function and ``store()`` with a
  fake Ray. Every field of the object, of every stored value and of every piece (its end samples
  included) is written in ``float.hex`` (integers as integers), and the phase and friction solver
  labels beside them;
- **(d) the source grid,** both models, as ``main.py`` builds it
  (``ComputeTargets/tests/wkb_reference.source_grid`` at ``SOURCE_GRID_V2``, the generation
  ``p2_backgrounds.build_model`` uses, with its ``z_init``): every node in ``float.hex``;
- **(e) the background,** both models as ``p2_backgrounds.model_bundle`` builds them: ``tau``,
  ``cs_tau`` and ``friction_F`` at every grid node and their ``delta`` between consecutive nodes,
  and ``Hubble``, ``epsilon``, ``wBackground`` and ``wPerturbations`` at every grid node.

Run at the dispatch SHA (``--label before``, on a checkout of it with this prompt's final scripts)
and at the final tree (``--label after``); ``q6_compare.py`` sets the two side by side.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_unchanged.py --label before

writes ``out/q6_unchanged_{label}.{json,txt}``. No Ray, no store, no lock.
"""

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

te = ge.te
import te_prod as tp  # noqa: E402

from ComputeTargets.exact_phase import clear_exact_phase_cache  # noqa: E402
from ComputeTargets.tests.wkb_reference import (  # noqa: E402
    PRODUCTION_Z_INIT_QCD,
    SOURCE_GRID_V2,
    source_grid,
)

SCRIPT = Path(__file__).resolve()

#: prompt 22's Q6 sample (rules.md §5 (a))
SAMPLE = (("QCD", 22), ("QCD", 47), ("LambdaCDM", 47))

#: the object's attributes that are not stored fields: inputs (recorded through their own
#: identity), the payload handle, the stage records' timings, and the lists written separately
OBJECT_SKIP = (
    "_model_proxy",
    "_k_exit",
    "_solver_labels",
    "_tags",
    "_compute_ref",
    "_z_sample",
    "_values",
    "_pieces",
)


def _value(v):
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return v.hex()
    if isinstance(v, Fraction):
        return str(v)
    if isinstance(v, tp.Solver):
        return f"solver {v.label}"
    if isinstance(v, tuple) and hasattr(v, "_fields"):
        # a namedtuple (IntegrationData): by field name, so that its wall time is left out
        return _value(v._asdict())
    if isinstance(v, dict):
        return {str(k): _value(x) for k, x in sorted(v.items()) if "time" not in str(k)}
    if isinstance(v, (list, tuple)):
        return [_value(x) for x in v]
    if hasattr(v, "z") and hasattr(v, "store_id"):
        return [v.store_id, float(v.z).hex()]
    if hasattr(v, "__dict__"):
        return _record(v)
    try:
        return float(v).hex()
    except (TypeError, ValueError):
        return repr(v)


def _record(obj, skip=()):
    out = {}
    for key, v in sorted(vars(obj).items()):
        if key in skip or "time" in key:
            continue
        out[key] = _value(v)
    return out


def t_records():
    """rules.md §5 (a)."""
    records, lines = {}, []
    for model, ik in SAMPLE:
        clear_exact_phase_cache()
        M = te.p2.model_bundle(model)
        k_inv = te.p2.K_INV_MPC[ik]
        S = te.k_setup_T(M, k_inv)
        kx = S["kx"]
        today = S["num"]["T"]["prod"]
        obj, wall = tp.tk_object(M, kx, today, "new")
        key = f"{model} k index {ik} ({k_inv:.4e}/Mpc)"
        rec = {
            "object": _record(obj, skip=OBJECT_SKIP),
            "values": [_record(v) for v in obj._values],
            "pieces": [_record(p) for p in obj._pieces],
            # the labels the object records (rules.md §5 (a): the one allowed difference)
            "solver_labels": {
                "phase": obj._phase_solver.label,
                "friction": obj._friction_solver.label,
            },
        }
        records[key] = rec
        lines.append(
            f"{key}: z_init {today['z_stop']:.6e}, {len(obj._values)} values, "
            f"{len(obj._pieces)} pieces, phase label {rec['solver_labels']['phase']!r}, "
            f"friction label {rec['solver_labels']['friction']!r} ({wall:.2f} s)"
        )
    return records, lines


def grid_and_background():
    """rules.md §5 (d), (e)."""
    grids, backgrounds, lines = {}, {}, []
    for model in ge.MODELS:
        M = te.p2.model_bundle(model)
        kw = {"cosmology": M["cosmo"]}
        if model == "QCD":
            kw["z_init"] = PRODUCTION_Z_INIT_QCD
        g = source_grid(SOURCE_GRID_V2, **kw)
        nodes = [float(z) for z in g.z_values]
        bundle_nodes = [float(z) for z in M["z_nodes"]]
        grids[model] = {
            "source_grid": [z.hex() for z in nodes],
            "model_bundle_nodes": [z.hex() for z in bundle_nodes],
        }
        f = M["model"].functions
        bg = {}
        for name in ("tau", "cs_tau", "friction_F"):
            prim = getattr(f, name)
            bg[name] = [float(prim(z)).hex() for z in bundle_nodes]
            bg[f"{name}.delta"] = [
                float(prim.delta(a, b)).hex()
                for a, b in zip(bundle_nodes[:-1], bundle_nodes[1:])
            ]
        for name in ("Hubble", "epsilon", "wBackground", "wPerturbations"):
            fn = getattr(f, name)
            bg[name] = [float(fn(z)).hex() for z in bundle_nodes]
        backgrounds[model] = bg
        lines.append(
            f"{model}: source grid {len(nodes)} nodes (model bundle {len(bundle_nodes)}, "
            f"same nodes: {nodes == bundle_nodes}); background "
            + ", ".join(f"{k} {len(v)}" for k, v in bg.items())
        )
    return grids, backgrounds, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=("before", "after"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    prov = ge.provenance(SCRIPT)
    t_rec, lines = t_records()
    grids, backgrounds, more = grid_and_background()
    lines += more
    lines.append(f"wall time {time.perf_counter() - t0:.1f} s")
    payload = {
        "label": args.label,
        "T": t_rec,
        "grid": grids,
        "background": backgrounds,
    }
    name = f"q6_unchanged_{args.label}"
    ge.OUT.mkdir(parents=True, exist_ok=True)
    # compact JSON: ~1e5 values in float.hex
    (ge.OUT / f"{name}.json").write_text(
        json.dumps({"provenance": prov} | payload, separators=(",", ":")) + "\n"
    )
    (ge.OUT / f"{name}.txt").write_text(
        "\n".join(ge.header_lines(f"{name}.txt", prov) + list(lines)) + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
