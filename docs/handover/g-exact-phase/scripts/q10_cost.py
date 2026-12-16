"""
`handover` prompt 23 §2.8, Q10: the cost of a G object and of a ``GkSourcePolicyData`` build
(``state/rules.md`` §6).

The cells are rules.md §6's (k indices 0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49 of ``K_INV_MPC``,
both models). Per cell, in one process, outside every timing: production's numerical G from Part
3's source at the ``prod`` level (``ge_common.k_setup(num_G=True)``, rules.md §3 (a)), and Part 4's
inputs (``ge_common.G_inputs``, for its z_R and ``d_nodes``). Then the objects of the cell, in this
order:

  * **seeded:** ``GkWKBIntegration`` constructed as ``main.py`` constructs a seeded object
    (``z_source`` Part 3's source node, ``z_init`` the numerical stop, ``G_init``/``Gprime_init``
    its values, ``z_sample`` the grid truncated at ``min(z_e3, z_init)``, ``keep="lower"``);
  * **pure WKB:** the 1st, 11th, 21st and 31st grid nodes below sqrt(z_e3 z_e4), each with
    ``z_sample`` ``main.py``'s response pool for a pure-WKB source (the grid truncated at the
    source, ``keep="lower"``; then at z_e3, which removes nothing below sqrt(z_e3 z_e4)).

Three repetitions; in each the cache of the arm is cleared before the cell's first object (which
therefore pays the solve in every repetition), then every object's ``compute()`` task through its
plain function and ``store()`` under a fake Ray are timed (construction is not). Best of three per
object. The arm is the tree's:

  * ``--arm today`` (the dispatch SHA): ``clear_phase_residual_cache``, then
    ``WKB_phase_function._function(..., sector="Gk")``, as ``GkWKBIntegration.compute`` calls it;
  * ``--arm new`` (this prompt): ``clear_exact_phase_cache``, then ``Gk_WKB_payload``.

Then, per cell, **a ``GkSourcePolicyData`` build** at Part 4's z_R: a pure-WKB object at every
node of Part 4's ``d_nodes``, sampled at z_R alone (not timed), assembled by
``assemble_GkSource_values``' own body into a ``GkSource`` (WKB only), and
``GkSourcePolicyData._create_functions`` timed, best of three.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q10_cost.py --arm today
    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q10_cost.py --arm new

The today arm runs in a checkout of the dispatch SHA with this prompt's scripts and rules.md copied
into its ``docs/handover/g-exact-phase/``. Writes ``out/q10_cost_{arm}.{json,txt}`` (with
``--quick``, one cell per model, ``out/q10_cost_{arm}_quick``: a check that the script runs, not a
record). The machine's load (``uptime``) is recorded at the start and the end. No Ray, no store,
no lock.
"""

import argparse
import contextlib
import importlib
import io
import statistics
import subprocess
import sys
import time
from math import sqrt
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

from ComputeTargets.GkSource import GkSource, assemble_GkSource_values  # noqa: E402
from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData  # noqa: E402
from ComputeTargets.GkWKBIntegration import GkWKBIntegration  # noqa: E402
from CosmologyConcepts import redshift_array  # noqa: E402

# the module itself: the package re-exports the class under the module's name
gk_module = importlib.import_module("ComputeTargets.GkWKBIntegration")

SCRIPT = Path(__file__).resolve()
CELLS = (0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49)
QUICK_CELLS = (22,)
REPEATS = 3
PURE_OFFSETS = (0, 10, 20, 30)

#: the tree's arm: the dispatch SHA still has the residual path
TREE_ARM = (
    "today" if (ge.REPO / "ComputeTargets" / "phase_residual.py").exists() else "new"
)


class FakeRay:
    @staticmethod
    def wait(refs, timeout=0):
        return list(refs), []

    @staticmethod
    def get(ref):
        return ref


class Solver:
    def __init__(self, label):
        self.label = label
        self.store_id = 1


class Labels(dict):
    def __missing__(self, key):
        return Solver(key)


class SourceProxy:
    def __init__(self, source):
        self._source = source

    def get(self):
        return self._source


class Policy:
    """What ``GkSourcePolicyData`` reads of a ``GkSourcePolicy`` before ``functions``."""

    Levin_threshold = 1.0
    store_id = 1


def clear_cache(arm):
    if arm == "today":
        from ComputeTargets.phase_residual import clear_phase_residual_cache

        clear_phase_residual_cache()
    else:
        from ComputeTargets.exact_phase import clear_exact_phase_cache

        clear_exact_phase_cache()


def uptime():
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()


def g_object(M, kx, z_source, z_sample, z_init=None, G_init=0.0, Gp_init=1.0):
    proxy = ge.p2._Proxy(M["model"])
    return GkWKBIntegration(
        payload=None,
        solver_labels=Labels(),
        model=proxy,
        k=kx,
        z_source=z_source,
        numeric_serial=None if z_init is None else 1,
        z_init=z_init,
        G_init=G_init,
        Gprime_init=Gp_init,
        z_sample=z_sample,
    )


def compute_store(arm, obj):
    """The object's ``compute()`` task through its plain function, then ``store()``; the wall."""
    proxy, kx = obj._model_proxy, obj._k_exit
    initial_z = obj._z_init if obj._z_init is not None else obj._z_source.z
    t0 = time.perf_counter()
    if arm == "today":
        from Quadrature.integrators.WKB_phase_function import WKB_phase_function

        payload = WKB_phase_function._function(
            proxy,
            kx,
            initial_z,
            obj._z_sample,
            sector="Gk",
            omega_sq=gk_module.Gk_omegaEff_sq,
            d_ln_omega_dz=gk_module.Gk_d_ln_omegaEff_dz,
            task_label="q10",
            object_label="Gr_k(z, z')",
        )
    else:
        payload = gk_module.Gk_WKB_payload(
            proxy, kx, initial_z, obj._G_init, obj._Gprime_init, obj._z_sample
        )
    obj._compute_ref = payload
    with mock.patch.object(gk_module, "ray", FakeRay):
        assert obj.store() is True
    return time.perf_counter() - t0


def cell_objects(M, S):
    """The cell's objects, as (kind, constructor arguments), seeded first."""
    kx = S["kx"]
    grid = M["grid"]
    by_z = {float(z.z): z for z in grid}
    num = S["num"]["G"]["prod"]
    z_e3, z_e4 = kx.z_exit_subh_e3, kx.z_exit_subh_e4
    z_init = num["z_stop"]
    out = [
        (
            "seeded",
            dict(
                z_source=by_z[num["z_init"]],
                z_sample=grid.truncate(min(z_e3, z_init), keep="lower"),
                z_init=z_init,
                G_init=num["v"],
                Gp_init=num["vp"],
            ),
        )
    ]
    z_mid = sqrt(z_e3 * z_e4)
    below = sorted((z for z in grid if z.z < z_mid), key=lambda z: -z.z)
    for i in PURE_OFFSETS:
        zs = below[i]
        out.append(
            (
                f"pure WKB {i + 1}",
                dict(
                    z_source=zs,
                    z_sample=grid.truncate(zs, keep="lower").truncate(
                        z_e3, keep="lower"
                    ),
                ),
            )
        )
    return out


def build_functions(M, S, inp, arm):
    """Pure-WKB objects at Part 4's ``d_nodes`` sampled at z_R, assembled into a ``GkSource``;
    returns the ``GkSourcePolicyData`` (functions not yet built) and the object count.
    """
    kx = S["kx"]
    by_z = {float(z.z): z for z in M["grid"]}
    z_R = by_z[inp["z_R"]]
    sources, WKB_data = [], {}
    for i, z in enumerate(inp["d_nodes"]):
        z_s = by_z[z]
        obj = g_object(M, kx, z_s, redshift_array([z_R]))
        compute_store(arm, obj)
        v = obj._values[0]
        assert v.z.store_id == z_R.store_id
        v._parent_serial = 700 + i
        v._z_source = z_s
        sources.append(z_s)
        WKB_data[z_s.store_id] = v
    z_sample = redshift_array(sorted(sources, key=lambda z: -z.z))
    with contextlib.redirect_stdout(io.StringIO()):
        out = assemble_GkSource_values._function(kx, z_R, z_sample, {}, WKB_data)
    source = GkSource(
        payload=None,
        model=ge.p2._Proxy(M["model"]),
        k=kx,
        z_response=z_R,
        z_sample=z_sample,
        parents=out["parents"],
    )
    source._values = out["values"]
    source._numeric_smallest_z = out["numeric_smallest_z"]
    source._primary_WKB_largest_z = out["primary_WKB_largest_z"]
    policy_data = GkSourcePolicyData(
        payload={
            "store_id": 1,
            "type": "WKB",
            "quality": "complete",
            "crossover_z": None,
            "Levin_z": None,
            "metadata": {},
        },
        source=SourceProxy(source),
        policy=Policy(),
        k=kx,
    )
    return policy_data, len(sources)


def run_cell(name, M, ik, arm):
    k_inv = ge.p2.K_INV_MPC[ik]
    clear_cache(arm)
    S = ge.k_setup(M, k_inv, num_G=True)
    inp = ge.G_inputs(M, S, with_ref=False)
    specs = cell_objects(M, S)
    walls = [[] for _ in specs]
    objs = [None] * len(specs)
    for _ in range(REPEATS):
        clear_cache(arm)
        for j, (kind, kw) in enumerate(specs):
            obj = g_object(M, S["kx"], **kw)
            walls[j].append(compute_store(arm, obj))
            objs[j] = obj
    objects = []
    for j, (kind, kw) in enumerate(specs):
        obj = objs[j]
        rec = {
            "kind": kind,
            "first_of_k": j == 0,
            "z_source": float(kw["z_source"].z),
            "z_init": kw.get("z_init"),
            "samples": len(obj._values),
            "repeats": walls[j],
            "best": min(walls[j]),
        }
        if arm == "new":
            rec["pieces"] = len(obj.pieces)
        objects.append(rec)
    # the build: the cache is warm from the objects above, as in production
    policy_data, n_src = build_functions(M, S, inp, arm)
    bwalls = []
    for _ in range(REPEATS):
        policy_data._functions = None
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            policy_data._create_functions()
        bwalls.append(time.perf_counter() - t0)
    # the build did build the WKB functions: a region, a G and a phase
    fns = policy_data._functions
    assert fns.WKB_region is not None and fns.WKB_Gk is not None
    assert fns.phase is not None
    z_mid = sqrt(fns.WKB_region[0] * fns.WKB_region[1])
    clear_cache(arm)
    return {
        "model": name,
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "objects": objects,
        "build": {
            "z_R": inp["z_R"],
            "sources": n_src,
            "WKB_region": list(fns.WKB_region),
            "WKB_Gk_at_region_log_middle": float(fns.WKB_Gk(z_mid)),
            "repeats": bwalls,
            "best": min(bwalls),
        },
    }


def _stats(vs):
    if not vs:
        return None
    return {
        "n": len(vs),
        "median": statistics.median(vs),
        "min": min(vs),
        "max": max(vs),
    }


def _fmt(st):
    if st is None:
        return "none"
    return (
        f"median {st['median']:.4f} s, range {st['min']:.4f}..{st['max']:.4f} s "
        f"(n = {st['n']})"
    )


def summarise(cells):
    """Per model: first-of-k objects, the rest (seeded and pure WKB apart too), and the builds."""
    out = {}
    for model in ge.MODELS:
        mc = [c for c in cells if c["model"] == model]
        if not mc:
            continue
        objs = [o for c in mc for o in c["objects"]]
        out[model] = {
            "first_of_k": _stats([o["best"] for o in objs if o["first_of_k"]]),
            "rest": _stats([o["best"] for o in objs if not o["first_of_k"]]),
            "seeded": _stats([o["best"] for o in objs if o["kind"] == "seeded"]),
            "pure_wkb": _stats(
                [o["best"] for o in objs if o["kind"].startswith("pure")]
            ),
            "build": _stats([c["build"]["best"] for c in mc]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("today", "new"))
    ap.add_argument("--quick", action="store_true", help="one cell per model")
    args = ap.parse_args()
    if args.arm != TREE_ARM:
        raise SystemExit(
            f"--arm {args.arm} asked for, but this tree is the {TREE_ARM!r} arm's"
        )
    prov = ge.provenance(SCRIPT)
    load_start = uptime()
    t_start = time.perf_counter()
    cells_ik = QUICK_CELLS if args.quick else CELLS
    lines = [f"arm {args.arm}; load at the start: {load_start}", ""]
    cells = []
    for model in ge.MODELS:
        M = ge.p2.model_bundle(model)
        for ik in cells_ik:
            c = run_cell(model, M, ik, args.arm)
            cells.append(c)
            parts = [
                f"{o['kind']} {o['best']:.4f} s ({o['samples']} samples"
                + (f", {o['pieces']} pieces" if "pieces" in o else "")
                + ")"
                for o in c["objects"]
            ]
            line = (
                f"{model} k={c['k_inv_Mpc']:.4e} (index {ik}): "
                + "; ".join(parts)
                + f" | build at z_R = {c['build']['z_R']:.6e} from "
                f"{c['build']['sources']} sources {c['build']['best']:.4f} s"
            )
            lines.append(line)
            print(line, flush=True)
        # between models (rules.md, preamble)
        clear_cache(args.arm)
    summary = summarise(cells)
    lines.append("")
    for model, s in summary.items():
        lines.append(f"{model}, best of {REPEATS}, per object (compute and store):")
        lines.append(f"  first object of a k: {_fmt(s['first_of_k'])}")
        lines.append(f"  the rest:            {_fmt(s['rest'])}")
        lines.append(f"  seeded:              {_fmt(s['seeded'])}")
        lines.append(f"  pure WKB:            {_fmt(s['pure_wkb'])}")
        lines.append(f"  GkSourcePolicyData build: {_fmt(s['build'])}")
    load_end = uptime()
    wall = time.perf_counter() - t_start
    lines += ["", f"load at the end: {load_end}", f"wall time {wall:.1f} s"]
    name = f"q10_cost_{args.arm}" + ("_quick" if args.quick else "")
    ge.write_outputs(
        name,
        prov,
        {
            "arm": args.arm,
            "quick": args.quick,
            "repeats": REPEATS,
            "load_start": load_start,
            "load_end": load_end,
            "wall_s": wall,
            "cells": cells,
            "summary": summary,
        },
        lines,
    )


if __name__ == "__main__":
    main()
