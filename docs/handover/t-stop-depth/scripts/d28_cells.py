"""
handover prompt 28, Part B (§2): one cell of D against depth -- prompt 25's attribution on its
realistic fixture, with T's hand-over depth N and the background's b set by the harness.

The successor of prompt 25's `docs/handover/residue-25/scripts/r25_cells.py` (SHA-256 b280e560...,
a record that is not edited). It **imports** that module and uses, unchanged, its terms
(`TERMS`, `T_ACCESSORS`, `ACCESSORS`), its objects (`OBJECTS`, `delegated_terms`), its hybrids
(`HybridT`, `apply_hybrid`), its construction records and checks (`phase_objects`,
`construction_problems`, `part_A_rows`), and through it B2's `LADDER`, `GroupRecorder`,
`_group_summary`, `reference_of`, `scaled_shape`, `REF_ATOL` and `REF_RTOL`. The two changes of
substance are the two of prompt 28 §2.1, both at the harness level:

* **The depth N.** `Case._fixtures` is seeded with `Fixture(w, k=kk, x_max=fixture_x_max(...),
  efolds_subh=N)` for q and r, as A2's `seed_fixtures` seeds it with the default 3.5.
  `G_SEED_EFOLDS_SUBH` (G's depth) is not touched.
* **b.** `w = w_of_b(b)` and `Case(b=b, ...)` in place of r25's fixed b = 0.

**§0.1's exit-time object** (`d28_common.ExitAtStop`, z_exit_subh_e3 = max(z_e3, z_init), the user's
decision of 2026-12-18). The realistic T's producer is driven through
`tk_exact_phase_standin.prepare_T`, which builds its own `Exit`. While the realistic `Case` is
built, `tk_exact_phase_standin.Exit` is replaced **in this process only** (`mock.patch.object`, no
file changed; allowed by the user 2026-12-18) by a factory that returns the real `Exit` wrapped in
`ExitAtStop` at that k's z_init (the production fixture's `crossover_z`, the z_init `produce_T`
matches at). `gk_exact_phase_standin` binds its own name `Exit` at import, so G is untouched. At
N >= 3 the wrapper's attribute is z_e3 exactly and nothing changes.

**The normalisation.** At b = 0, A2's `reference_of` (Kohri-Terada eq. (22) less the head, between
the code's limits) and N = -9/8 total/predicted, as prompt 25. At b != 0, Domenech's target object
(`domenech.I_target`, the corrected (4.10) with the x -> infinity coefficients: O(1/x)), as
predicted = -(I_target - head)/k^2 (`domenech.total_from_I_rev`'s mapping; the head 0 -> x_min by
`domenech.I_quadrature`, as A2's reference removes it at b = 0) and
N = kt_convention_norm(b) total/predicted. D, A_i and B_i are differences of N at one
(b, N, shape, rung), so the normalisation enters them as a common factor only.

Usage:

    python -B d28_cells.py --cell B N SHAPE X_RESP OBJECT --out PATH.json [--offladder]

writes one cell's record and exits 0; a cell the fixture's Liouville-Green region cannot reach
(`Case`'s assertion) writes `not reachable` with the assertion's numbers and exits 0; any other
raise writes `raised` and exits 3. `--offladder` refuses a rung of the ladder. No Ray runtime, no
datastore, no lock. No repository file is modified.
"""

import argparse
import os
import socket
import sys
import time
import traceback
import warnings
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_common as C  # noqa: E402

REPO = C.REPO
R25_SCRIPTS = REPO / "docs" / "handover" / "residue-25" / "scripts"
if str(R25_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R25_SCRIPTS))

import r25_cells as R25  # noqa: E402
from d28_common import ExitAtStop  # noqa: E402

from ComputeTargets.tests import domenech as DM  # noqa: E402
from ComputeTargets.tests import kohri_terada as KT  # noqa: E402
from ComputeTargets.tests import tk_exact_phase_standin as ts  # noqa: E402
from ComputeTargets.tests.test_quadsource_integral import (  # noqa: E402
    SHAPES,
    Case,
    w_of_b,
)
from ComputeTargets.tests.test_tk_source_functions import Fixture  # noqa: E402

B2 = R25.B2
A2 = B2.A2
LADDER = R25.LADDER
OBJECTS = R25.OBJECTS
TERMS = R25.TERMS

SCRIPT = Path(__file__).resolve()
SCRIPT_SHA256 = C.sha256_of(SCRIPT)

#: prompt 28 §2.2
DEPTHS = (2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)
BS = (0.0, 0.2)
#: the fixture's depth today (Fixture's default efolds_subh)
TODAY_N = 3.5
#: E', R and the five E'+i everywhere; E and the R-i at `full_rungs`
CORE_OBJECTS = ("Ep", "R") + tuple(f"Ep+{t}" for t in TERMS)
FULL_ONLY = ("E",) + tuple(f"R-{t}" for t in TERMS)


def seed(w, shape, x_resp, N):
    """A2's seed_fixtures with Fixture's efolds_subh set to N (prompt 28 §2.1)."""
    for kk in (shape.q, shape.r):
        Case._fixtures[(w, kk)] = Fixture(
            w, k=kk, x_max=A2.fixture_x_max(x_resp, kk, shape), efolds_subh=N
        )


class ExitSwap:
    """
    While active, tk_exact_phase_standin.Exit returns the real Exit wrapped in ExitAtStop at the
    z_init of its k (module docstring). Records every z_init it was asked for.
    """

    def __init__(self, z_init_of):
        self.z_init_of = dict(z_init_of)
        self.used = []
        self._real = ts.Exit
        self._patch = mock.patch.object(ts, "Exit", self.make)

    def make(self, model, k=None, store_id=1):
        real = self._real(model, k=k, store_id=store_id)
        z_init = self.z_init_of[float(real.k.k)]
        ex = ExitAtStop(real, z_init)
        self.used.append(
            {
                "k": float(real.k.k),
                "z_init": z_init,
                "z_e3": float(real.z_exit_subh_e3),
                "z_exit_subh_e3": ex.z_exit_subh_e3,
                "changed": ex.z_exit_subh_e3 != float(real.z_exit_subh_e3),
            }
        )
        return ex

    def __enter__(self):
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        return self._patch.__exit__(*exc)


def build_case(b: float, N: float, shape_name: str, x_resp: float, obj: str):
    """The Case of one cell. Returns (case, delegation record or None, exit-swap record)."""
    if obj not in OBJECTS:
        raise ValueError(obj)
    base = [s for s in SHAPES if s.name == shape_name][0]
    w = w_of_b(b)
    shape = A2.scaled_shape(base, x_resp)
    seed(w, shape, x_resp, N)
    if obj == "E":
        return Case(b=b, shape=shape, x_resp=x_resp, exact=True), None, None
    z_init_of = {
        float(kk): Case.production_fixture(Case._fixtures[(w, kk)]).crossover_z
        for kk in (shape.q, shape.r)
    }
    with ExitSwap(z_init_of) as swap:
        case = Case(b=b, shape=shape, x_resp=x_resp, exact=False)
    for label, inputs in (("Tq", case.Tq_inputs), ("Tr", case.Tr_inputs)):
        row = inputs[1]
        if row.z_init != z_init_of[float(row.k.k)]:
            raise RuntimeError(
                f"d28_cells: {label}'s z_init {row.z_init!r} is not the swap's "
                f"{z_init_of[float(row.k.k)]!r}"
            )
    swap_record = {"used": swap.used, "z_init_of": z_init_of}
    delegated = R25.delegated_terms(obj)
    if delegated is None:
        return case, None, swap_record
    return case, R25.apply_hybrid(case, delegated), swap_record


def reference(case, b):
    """The normaliser of N (module docstring)."""
    if b == 0.0:
        ref = B2.reference_of(case, case.shape)
        ref["oracle"] = "Kohri-Terada eq. (22) less the head (A2's reference_of)"
        ref["K"] = KT.KT_NORM
        return ref
    shape = case.shape
    k = shape.k
    u, v = shape.q / k, shape.r / k
    tau = case.model.functions.tau
    x = k * tau(case.z_resp)
    x_min = k * tau(case.z_source_max)
    out = {
        "u": u,
        "v": v,
        "x": x,
        "x_min": x_min,
        "z_resp": case.z_resp,
        "K": DM.kt_convention_norm(b),
        "oracle": "Domenech I_target (O(1/x)) less the head by I_quadrature",
    }
    try:
        I = DM.I_target(v, u, x, b)
        head, head_err = DM.I_quadrature(v, u, x, b, x_lo=0.0, x_hi=x_min)
        out["I_target"] = I
        out["head"] = head
        out["head_error"] = head_err
        out["head_over_I"] = abs(head) / abs(I)
        # predicted total = -(I_rev between the code's limits)/k^2 (total_from_I_rev's mapping)
        out["predicted"] = -(I - head) / (k * k)
        out["predicted_no_head"] = -I / (k * k)
        # the target's O(1/x), beside it: the same construction's error at b = 0 on the same
        # (u, v, x), where I_target(b=0) = (9/8) eq. (25) and eq. (22) is exact (A2's vs_eq25),
        # and the scale 1/(c_s min(u, v) x) that controls it (README section 2 (i))
        I0 = DM.I_target(v, u, x, 0.0)
        exact0 = 1.125 * KT.I_RD(v, u, x)
        out["O_1_over_x_at_b0"] = abs(I0 - exact0) / abs(exact0)
        out["O_1_over_x_scale"] = 1.0 / (DM.cs_of_b(b) * min(u, v) * x)
    except Exception as exc:  # noqa: BLE001
        out["predicted"] = None
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def x_T_of(case):
    """x_T = k c_s tau at each factor's z_init (the realistic rows' crossover_z), and N there."""
    out = {}
    cs_tau = case.model.functions.cs_tau
    for label, F in (("q", case.Fq), ("r", case.Fr)):
        out[label] = {
            "k": F.k,
            "z_init": F.crossover_z,
            "x_T": F.k * float(cs_tau(F.crossover_z)),
            "efolds_subh": F.parameters["efolds_subh"],
        }
    return out


def run_cell(b, N, shape_name, x_resp, obj, instrument=True) -> dict:
    """r25_cells.run_cell's body, with b and N (module docstring)."""
    warnings.simplefilter("ignore")
    load_before = os.getloadavg()

    t0 = time.perf_counter()
    case, delegation, swap = build_case(b, N, shape_name, x_resp, obj)
    t1 = time.perf_counter()

    objects = R25.phase_objects(case)
    problems = R25.construction_problems(obj, objects, delegation, case)
    if problems:
        raise RuntimeError(
            "d28_cells: construction check failed: " + "; ".join(problems)
        )

    t2 = time.perf_counter()
    if instrument:
        recorder_ctx = B2.GroupRecorder()
    else:
        recorder_ctx = nullcontext(None)
    with recorder_ctx as recorder:
        out = case.run(atol=B2.REF_ATOL, rtol=B2.REF_RTOL)
    t3 = time.perf_counter()
    load_after = os.getloadavg()

    total = float(out["total"])
    halves = abs(float(out["numeric_quad"])) + abs(float(out["WKB_Levin"]))
    declared = max(float(out["total_abserr"]), B2.REF_RTOL * halves) / abs(total)

    partition = out["metadata"]["partition"]
    handover = {
        label: {
            "z_init": rec["z_init"],
            "z_switch": rec["z_switch"],
            "handover_continuity": rec["handover_continuity"],
        }
        for label, rec in partition["handover"].items()
    }
    subintervals = [
        {
            "z_max": item["z_max"],
            "z_min": item["z_min"],
            "regime": list(item["regime"]),
            "method": item["method"],
        }
        for item in partition["subintervals"]
    ]
    regions_from_metadata = sum(
        group["regions"]
        for item in out["metadata"]["WKB_Levin"]["subintervals"]
        for group in item["groups"]
    )

    record = {
        "b": b,
        "N": N,
        "object": obj,
        "shape": shape_name,
        "x_resp": x_resp,
        "status": "ok",
        "delegated": delegation,
        "exit_swap": swap,
        "x_T": x_T_of(case),
        "total": total,
        "total_abserr": float(out["total_abserr"]),
        "numeric_quad": float(out["numeric_quad"]),
        "WKB_Levin": float(out["WKB_Levin"]),
        "analytic_rad": float(out["analytic_rad"]),
        "declared": declared,
        "converged": bool(out["total_converged"]),
        "phase_limited": bool(out["total_phase_limited"]),
        "Levin_fraction": abs(float(out["WKB_Levin"])) / abs(total),
        "Levin_regions_from_metadata": regions_from_metadata,
        "handover": handover,
        "breakpoints": partition["breakpoints"],
        "declared_points": partition.get("declared_points"),
        "partition_subintervals": subintervals,
        "phase_objects": objects,
        "construction_ok": True,
        "setup_time": t1 - t0,
        "check_time": t2 - t1,
        "integral_time": t3 - t2,
        "loadavg_before": list(load_before),
        "loadavg_after": list(load_after),
        "instrumented": instrument,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "d28_cells_sha256": SCRIPT_SHA256,
        "r25_cells_sha256": R25.SCRIPT_SHA256,
        "b2_cells_sha256": B2.SCRIPT_SHA256,
        "realistic_large_x_sha256": A2.SCRIPT_SHA256,
        "REF_ATOL": B2.REF_ATOL,
        "REF_RTOL": B2.REF_RTOL,
    }

    if recorder is not None:
        groups = []
        for index, call in enumerate(recorder.calls):
            if len(call["groups"]) != len(call["Levin_results"]):
                raise RuntimeError(
                    "d28_cells: groups and Levin_results differ in length"
                )
            for group, data in zip(call["groups"], call["Levin_results"]):
                groups.append(B2._group_summary(index, call, group, data))
        record["groups"] = groups
        record["Levin_regions"] = sum(g["num_regions"] for g in groups)
        record["phase_limited_regions"] = sum(
            g["num_phase_limited_regions"] for g in groups
        )
        if groups:
            deepest = max(groups, key=lambda g: (g["max_depth"], g["num_regions"]))
            record["max_depth"] = deepest["max_depth"]
            record["max_depth_group"] = (
                f"{deepest['subinterval']}:{deepest['regime']}:{deepest['label']}"
            )
        else:
            record["max_depth"] = None
            record["max_depth_group"] = None
        if record["Levin_regions"] != regions_from_metadata:
            raise RuntimeError(
                f"d28_cells: wrapper counts {record['Levin_regions']} regions, the metadata "
                f"{regions_from_metadata}"
            )

    t4 = time.perf_counter()
    ref = reference(case, b)
    record["ref"] = ref
    record["reference_time"] = time.perf_counter() - t4
    if ref.get("predicted"):
        K = ref["K"]
        record["N_plus_K"] = K * total / ref["predicted"] - K
        if b == 0.0:
            record["N_plus_9_8"] = KT.KT_NORM * total / ref["predicted"] - KT.KT_NORM
    return record


def full_rungs(reach):
    """§2.3: together 980 and each shape's top reached rung, given {shape: reachable rungs}."""
    out = set()
    if 980.0 in reach.get("together", ()):
        out.add(("together", 980.0))
    for shape_name, rungs in reach.items():
        if rungs:
            out.add((shape_name, max(rungs)))
    return out


def objects_at(b, N, shape_name, x_resp, reach):
    """
    The objects §2.3 runs at one reachable rung: E', R and the five E'+i everywhere; E and the
    five R-i at together 980 and at each shape's top reached rung; E at every rung at N = 3.5
    (the oracles).
    """
    objs = list(CORE_OBJECTS)
    if (shape_name, x_resp) in full_rungs(reach):
        objs += list(FULL_ONLY)
    elif N == TODAY_N:
        objs.append("E")
    return tuple(objs)


def is_ladder_cell(b, N, shape, x_resp) -> bool:
    return b in BS and N in DEPTHS and x_resp in LADDER.get(shape, ())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell",
        nargs=5,
        metavar=("B", "N", "SHAPE", "X_RESP", "OBJECT"),
        required=True,
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--offladder", action="store_true")
    args = parser.parse_args()
    b, N = float(args.cell[0]), float(args.cell[1])
    shape_name, x_resp, obj = args.cell[2], float(args.cell[3]), args.cell[4]
    if args.offladder and x_resp in LADDER.get(shape_name, ()):
        raise SystemExit(f"{shape_name} {x_resp:g} is a rung of the ladder: refused")
    out = Path(args.out)
    started = time.time()
    base = {
        "b": b,
        "N": N,
        "object": obj,
        "shape": shape_name,
        "x_resp": x_resp,
        "d28_cells_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "offladder": bool(args.offladder),
    }
    try:
        record = run_cell(b, N, shape_name, x_resp, obj)
        code = 0
    except AssertionError as exc:
        tb = traceback.format_exc()
        last = traceback.extract_tb(exc.__traceback__)[-1]
        if (
            last.filename.endswith("test_quadsource_integral.py")
            and last.name == "__init__"
            and "z_WKB" in (last.line or "")
        ):
            # Case's assertion that the r fixture's Liouville-Green region reaches z_resp
            record = dict(
                base, status="not reachable", error=repr(exc.args), traceback=tb
            )
            code = 0
        else:
            record = dict(
                base, status="raised", error=f"AssertionError: {exc}", traceback=tb
            )
            code = 3
    except Exception as exc:  # noqa: BLE001
        record = dict(
            base,
            status="raised",
            error=f"{type(exc).__name__}: {exc}",
            notes=list(getattr(exc, "__notes__", [])),
            traceback=traceback.format_exc(),
        )
        code = 3
    record["offladder"] = bool(args.offladder)
    record["cell_wall"] = time.time() - started
    C.write_json(out, record)
    print(
        f"{record['status']}: b={b:g} N={N:g} {shape_name} {x_resp:g} {obj} "
        f"({record['cell_wall']:.1f} s)"
        + (f" {record.get('error')}" if record["status"] != "ok" else ""),
        flush=True,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
