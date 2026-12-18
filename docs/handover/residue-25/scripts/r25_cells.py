"""
handover prompt 25, Part B: one cell of the residue attribution -- A2's ladder at the dispatch
SHA, in thirteen objects that differ in which accessors are realistic, on Part A's fixture.

The successor of B2's `docs/handover/b2/scripts/b2_cells.py` (SHA-256 0a8ae0eb..., a record that
is not edited). It **imports** from that module what still holds -- the ladder (`LADDER`, A2's
`RUNS`), the transparent wrapper of `phase_group_Levin_integral` (`GroupRecorder`) and its
per-group summary, the phase and owner records, the JSON writer -- and, through it, A2's
`scaled_shape`, `seed_fixtures`, `reference_of`, `REF_ATOL` and `REF_RTOL` from
`docs/handover/realistic_large_x.py`. Every case is built through
`ComputeTargets.tests.test_quadsource_integral.Case`, which since prompt 25 Part A (`4b4fdc51c`)
gives the realistic flavour production's producers' rows: T from `TkWKBIntegration`
(`realistic_producers.produce_T`), and G from `GkWKBIntegration` under `GkSourceFunctions`
(`ProducerGk`) wherever `producer_can_drive_G`, else `BesselPhaseGk`.

**The objects** (prompt 13 section 2.2, unchanged):

    E        Case(exact=True): A2's exact flavour, its own geometry. Control.
    R        Case(exact=False): Part A's construction, production's seam, unwrapped.
    Ep       E': R's objects with every accessor of the five terms delegated to the exact one.
    Ep+i     E' with term i's accessors realistic, the rest exact.
    R-i      R with term i's accessors exact, the rest realistic.

**The terms** (prompt 25 section 2.2, prompt 14's split): no hybrid pairs a phase with another
phase's derivative, or an amplitude with another amplitude's log-derivative.

    term     accessors delegated                 exact counterpart
    f        QuadSource.functions.source         Case.f_exact
    Tnum     T.T, T.dT_dz                        test_phase_groups.ExactTk
    Tphase   T.phase, T.omega                    ExactTk (phase: an _ExactPhase)
    Tamp     T.M, T.dlnM_dz                      ExactTk
    G        Gk.phase, Gk.sin_amplitude          test_phase_groups.ExactGk (GkSourceFunctions._replace)

**One accessor added since B2** (section 2.2's "a piece or segment accessor"): since prompt 22
`QuadSourceIntegral._segment_of` reads an oscillatory T through `TkSourceFunctions.segment_for`,
which returns the object itself when it has one segment. B2's `HybridT` forwarded unknown
attributes to the real object, so `segment_for` would have returned the *real* object and every T
delegation would have been bypassed on the oscillatory sub-intervals. `HybridT.segment_for` here
returns the hybrid (or a hybrid of the segment, if there is more than one). It belongs to no term:
it selects which object's accessors are read, and the hybrid keeps R's segmentation.

Usage:

    python -B r25_cells.py --cell SHAPE X_RESP OBJECT --out PATH.json

writes one cell's record and exits 0, or writes a `raised` record and exits 3.

No Ray runtime, no datastore, no lock. No repository file is modified. After the records commit
this file is a record of its own SHA-256, which every checkpoint record carries.
"""

import argparse
import hashlib
import json
import os
import socket
import sys
import time
import traceback
import warnings
from math import cos, exp, fabs, log1p, sin
from pathlib import Path


def _find_repo() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "ComputeTargets").is_dir() and (
            parent / "docs" / "handover" / "b2" / "scripts" / "b2_cells.py"
        ).is_file():
            return parent
    raise RuntimeError("r25_cells: cannot find the repository root above this file")


REPO = _find_repo()
B2_SCRIPTS = REPO / "docs" / "handover" / "b2" / "scripts"
for _p in (str(B2_SCRIPTS), str(REPO / "docs" / "handover"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import b2_cells as B2  # noqa: E402
from b2_cells import (  # noqa: E402
    LADDER,
    REF_ATOL,
    REF_RTOL,
    GroupRecorder,
    _group_summary,
    _owner,
    _phase_record,
    _write_json,
    reference_of,
    scaled_shape,
    seed_fixtures,
)
from ComputeTargets.QuadSource import QuadSourceFunctions  # noqa: E402
from ComputeTargets.TkWKBIntegration import TkWKBIntegration  # noqa: E402
from ComputeTargets.tests import kohri_terada as KT  # noqa: E402
from ComputeTargets.tests import gk_exact_phase_standin as gs  # noqa: E402
from ComputeTargets.tests import realistic_producers as rp  # noqa: E402
from ComputeTargets.tests.test_phase_groups import (  # noqa: E402
    BesselPhaseGk,
    ExactGk,
    ExactTk,
)
from ComputeTargets.tests.test_quadsource_integral import (  # noqa: E402
    SHAPES,
    Case,
    exact_with_the_geometry_of,
    w_of_b,
)

TERMS = ("f", "Tnum", "Tphase", "Tamp", "G")
T_ACCESSORS = {
    "Tnum": ("T", "dT_dz"),
    "Tphase": ("phase", "omega"),
    "Tamp": ("M", "dlnM_dz"),
}
G_ACCESSORS = ("phase", "sin_amplitude")
ACCESSORS = {
    "f": ("QuadSource.functions.source",),
    "Tnum": tuple(f"T.{a}" for a in T_ACCESSORS["Tnum"]),
    "Tphase": tuple(f"T.{a}" for a in T_ACCESSORS["Tphase"]),
    "Tamp": tuple(f"T.{a}" for a in T_ACCESSORS["Tamp"]),
    "G": tuple(f"Gk.{a}" for a in G_ACCESSORS),
}

OBJECTS = (
    ("E", "R", "Ep") + tuple(f"Ep+{t}" for t in TERMS) + tuple(f"R-{t}" for t in TERMS)
)

assert LADDER == {
    "together": (980.0, 1e4, 1e5, 1e6, 1e7, 1e8),
    "T-first": (980.0, 1e4, 1e5, 1e6, 1e7),
    "q-smooth": (980.0, 1e4, 1e5, 1e6, 1e7),
}, LADDER

#: Part A's bar on the stored rows against the exact solution (test_realistic_producers.A_TOL)
PART_A_A_TOL = 7.6e-12


def sha256_of(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


SCRIPT_SHA256 = sha256_of(__file__)


def delegated_terms(obj: str):
    """The set D of terms whose accessors are exact, or None for E and R (no hybrid)."""
    if obj in ("E", "R"):
        return None
    if obj == "Ep":
        return set(TERMS)
    if obj.startswith("Ep+"):
        return set(TERMS) - {obj[3:]}
    if obj.startswith("R-"):
        return {obj[2:]}
    raise ValueError(obj)


# ================================================================================================
# the hybrids


class HybridT:
    """
    A TkSourceFunctions-protocol object: R's object for everything (regions, switch node, z_init,
    hand-over record, segments, friction table), with the accessors named in `names` taken from
    the exact stand-in instead. `segment_for` returns the hybrid itself (module docstring).
    """

    ACCESSORS = ("T", "dT_dz", "M", "phase", "omega", "dlnM_dz")

    def __init__(self, real, exact, names):
        self._real = real
        self._exact = exact
        self._names = frozenset(names)
        self.delegated = tuple(sorted(names))
        for name in self.ACCESSORS:
            setattr(self, name, getattr(exact if name in names else real, name))

    def segment_for(self, log_z_max, log_z_min):
        segment = self._real.segment_for(log_z_max, log_z_min)
        if segment is self._real:
            return self
        return HybridT(segment, self._exact, self._names)

    def __getattr__(self, name):
        return getattr(self._real, name)


def apply_hybrid(case, delegated):
    """Delegate the terms in `delegated` of the realistic `case`, in place. Returns a record."""
    if case.exact:
        raise RuntimeError("r25_cells: a hybrid starts from the realistic Case")
    shape, w, model = case.shape, case.w, case.model
    names = set()
    for term in ("Tnum", "Tphase", "Tamp"):
        if term in delegated:
            names |= set(T_ACCESSORS[term])
    exact_T = {
        float(shape.q): ExactTk(shape.q, w, model),
        float(shape.r): ExactTk(shape.r, w, model),
    }
    real_builder = case.Tk_builder

    def builder(model_, k, Tn, Tw):
        return HybridT(real_builder(model_, k, Tn, Tw), exact_T[float(k)], names)

    case.Tk_builder = builder

    if "G" in delegated:
        gk = ExactGk(shape.k, w, case.z_resp, model)
        case.GkPolicy.functions = case.GkPolicy.functions._replace(
            phase=gk.phase, sin_amplitude=gk.sin_amplitude
        )

    if "f" in delegated:

        def source(x, z_is_log=False):
            z = exp(x) - 1.0 if z_is_log else x
            return case.f_exact(z)

        case.source.functions = QuadSourceFunctions(
            source=source, numeric_region=case.source.numeric_region
        )

    return {
        "terms": sorted(delegated),
        "accessors": sorted(a for t in delegated for a in ACCESSORS[t]),
        "T_names": sorted(names),
    }


def build_case(shape_name: str, x_resp: float, obj: str):
    """The `Case` of one cell, ready to `run`. Returns (case, delegation record or None)."""
    if obj not in OBJECTS:
        raise ValueError(obj)
    base = [s for s in SHAPES if s.name == shape_name][0]
    w = w_of_b(0.0)
    shape = scaled_shape(base, x_resp)
    seed_fixtures(w, shape, x_resp)
    if obj == "E":
        return Case(b=0.0, shape=shape, x_resp=x_resp, exact=True), None
    case = Case(b=0.0, shape=shape, x_resp=x_resp, exact=False)
    delegated = delegated_terms(obj)
    if delegated is None:
        return case, None
    return case, apply_hybrid(case, delegated)


# ================================================================================================
# records of the objects


def phase_objects(case) -> dict:
    """Each factor's phase class and `exact_remainder`, the owners of every accessor, and where
    R's rows came from."""
    G = case.GkPolicy.functions
    out = {
        "G": _phase_record(G.phase),
        "G_sin_amplitude_owner": _owner(G.sin_amplitude),
        "G_numeric_Gk_owner": _owner(G.numeric_Gk),
        "G_builder": None if case.exact else type(case.gk).__name__,
        "source_owner": type(case.source.functions.source).__name__,
    }
    for label, inputs, k in (
        ("Tq", case.Tq_inputs, case.q.k),
        ("Tr", case.Tr_inputs, case.r.k),
    ):
        T = case.Tk_builder(case.model, k, *inputs)
        rec = _phase_record(getattr(T, "phase", None))
        rec["object_class"] = type(T).__name__
        rec["rows_class"] = type(inputs[1]).__name__
        rec["z_init"] = float(T.z_init)
        rec["crossover_z"] = float(T.crossover_z)
        rec["WKB_region_top"] = float(T.WKB_region[0])
        rec["accessor_owners"] = {
            name: (
                _owner(getattr(T, name)) if name != "phase" else type(T.phase).__name__
            )
            for name in HybridT.ACCESSORS
        }
        if hasattr(T, "segment_for"):
            lo, hi = log1p(T.WKB_region[1]), log1p(T.WKB_region[0])
            rec["segment_for_owner"] = type(T.segment_for(hi, lo)).__name__
        out[label] = rec
    return out


def construction_problems(obj: str, objects: dict, delegation, case=None) -> list:
    """R's objects are Part A's; a hybrid's accessors come from where D says."""
    problems = []
    if obj == "E":
        return problems
    D = set() if delegation is None else set(delegation["terms"])
    G = objects["G"]
    driven = (
        rp.producer_can_drive_G(case.shape.k, case.w, case.z_resp, case.model.H0)
        if case is not None
        else None
    )
    want_builder = "ProducerGk" if driven else "BesselPhaseGk"
    if case is not None and objects["G_builder"] != want_builder:
        problems.append(
            f"{obj}: G built by {objects['G_builder']}, want {want_builder}"
        )
    if "G" in D:
        if G["class"] != "_ExactPhase" or objects["G_sin_amplitude_owner"] != "ExactGk":
            problems.append(f"{obj}: G not delegated: {G}")
    else:
        if (
            G["class"] != "PrimitivePhase"
            or G["exact_remainder"] is not True
            or G["leading_class"] != "TablePrimitive"
        ):
            problems.append(f"{obj}: G phase is {G}, not production's")
        want_amp = "_ExpSplineWrapper" if driven else "BesselPhaseGk"
        if objects["G_sin_amplitude_owner"] != want_amp:
            problems.append(
                f"{obj}: G amplitude belongs to {objects['G_sin_amplitude_owner']}, want {want_amp}"
            )
    want_source = "function" if "f" in D else "ZSplineWrapper"
    if objects["source_owner"] != want_source:
        problems.append(
            f"{obj}: source is {objects['source_owner']}, want {want_source}"
        )
    names = set()
    for term in ("Tnum", "Tphase", "Tamp"):
        if term in D:
            names |= set(T_ACCESSORS[term])
    hybrid = delegation is not None
    for label in ("Tq", "Tr"):
        T = objects[label]
        if T["rows_class"] != "TkWKBIntegration":
            problems.append(
                f"{obj}: {label} rows are {T['rows_class']}, not the producer's"
            )
        if not T["WKB_region_top"] < T["z_init"]:
            problems.append(
                f"{obj}: {label} WKB region starts at {T['WKB_region_top']!r}, not below z_init"
            )
        if T["crossover_z"] != T["WKB_region_top"]:
            problems.append(f"{obj}: {label} switch node is not its WKB region's top")
        want_seg = "HybridT" if hybrid else "TkSourceFunctions"
        if T.get("segment_for_owner") != want_seg:
            problems.append(
                f"{obj}: {label}.segment_for gives {T.get('segment_for_owner')}, want {want_seg}"
            )
        for name in HybridT.ACCESSORS:
            owner = T["accessor_owners"][name]
            if name == "phase":
                want = "_ExactPhase" if name in names else "PrimitivePhase"
            else:
                want = "ExactTk" if name in names else "TkSourceFunctions"
            if owner != want:
                problems.append(
                    f"{obj}: {label}.{name} belongs to {owner}, want {want}"
                )
        if "phase" not in names and (
            T["class"] != "PrimitivePhase"
            or T["leading_class"] != "TablePrimitive"
            or T["exact_remainder"] is not True
        ):
            problems.append(f"{obj}: {label} phase is {T}, not production's")
    return problems


def part_A_rows(case) -> dict:
    """
    Part A's tests on this rung's realistic rows (prompt 25 section 2.4 item 1): each T row is
    the producer's, run on the fixture's own background, matched at z_init to the fixture's
    numeric sample, sampled on its grid, and within PART_A_A_TOL of the exact T and T' (per
    envelope, per envelope x omega); G's stored rows, where driven, within it of exact_G.
    """
    out = {"problems": []}
    for label, P, inputs in (
        ("Tq", case.Pq, case.Tq_inputs),
        ("Tr", case.Pr, case.Tr_inputs),
    ):
        obj = inputs[1]
        rec = {}
        if not isinstance(obj, TkWKBIntegration):
            out["problems"].append(f"{label}: rows are {type(obj).__name__}")
            out[label] = rec
            continue
        bg = obj.model_proxy.get()
        rec["background"] = type(bg).__name__
        rec["samples"] = len(obj.values)
        rec["pieces"] = len(obj.pieces)
        z_init = P.crossover_z
        stop = next(v for v in P.Tk_numeric.values if v.z.z == z_init)
        if not isinstance(bg, rp.TkProducerBackground):
            out["problems"].append(f"{label}: background {type(bg).__name__}")
        if obj.z_init != z_init or (obj.T_init, obj.Tprime_init) != (
            stop.T,
            stop.Tprime,
        ):
            out["problems"].append(
                f"{label}: not matched to the fixture's sample at z_init"
            )
        if [v.z.z for v in obj.values] != [float(z) for z in P.z_WKB]:
            out["problems"].append(f"{label}: not sampled on the fixture's grid")
        wT = wTp = 0.0
        for v in obj.values:
            z = v.z.z
            th = v.theta_mod_2pi
            Tp = v.M * (v.dlnM_dz * sin(th) + v.omega * cos(th))
            wT = max(wT, fabs(v.T_WKB - P.T_exact(z)) / fabs(v.M))
            wTp = max(wTp, fabs(Tp - P.Tprime_exact(z)) / fabs(v.M * v.omega))
        rec["T_err"] = wT
        rec["Tprime_err"] = wTp
        if not (wT < PART_A_A_TOL and wTp < PART_A_A_TOL):
            out["problems"].append(
                f"{label}: (a) {wT:.2e}, {wTp:.2e} against {PART_A_A_TOL}"
            )
        out[label] = rec
    gk = case.gk
    if isinstance(gk, rp.ProducerGk):
        worst = 0.0
        for o in gk.objects:
            v = o.values[0]
            G, _ = gs.exact_G(gk.model, case.z_resp, o.z_source.z)
            worst = max(worst, fabs(v.G_WKB - G) / fabs(v.amplitude))
        out["G"] = {"builder": "ProducerGk", "sources": len(gk.objects), "G_err": worst}
        if not worst < PART_A_A_TOL:
            out["problems"].append(f"G: (a) {worst:.2e} against {PART_A_A_TOL}")
    else:
        out["G"] = {"builder": type(gk).__name__}
    return out


# ================================================================================================
# one cell


def run_cell(shape_name: str, x_resp: float, obj: str, instrument: bool = True) -> dict:
    """One cell, built from scratch and timed. Returns a flat JSON-able record."""
    warnings.simplefilter("ignore")
    load_before = os.getloadavg()

    t0 = time.perf_counter()
    case, delegation = build_case(shape_name, x_resp, obj)
    t1 = time.perf_counter()

    objects = phase_objects(case)
    problems = construction_problems(obj, objects, delegation, case)
    if problems:
        raise RuntimeError(
            "r25_cells: construction check failed: " + "; ".join(problems)
        )

    t2 = time.perf_counter()
    if instrument:
        with GroupRecorder() as recorder:
            out = case.run(atol=REF_ATOL, rtol=REF_RTOL)
    else:
        recorder = None
        out = case.run(atol=REF_ATOL, rtol=REF_RTOL)
    t3 = time.perf_counter()
    load_after = os.getloadavg()

    total = float(out["total"])
    halves = abs(float(out["numeric_quad"])) + abs(float(out["WKB_Levin"]))
    declared = max(float(out["total_abserr"]), REF_RTOL * halves) / abs(total)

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
        "object": obj,
        "shape": shape_name,
        "x_resp": x_resp,
        "status": "ok",
        "delegated": delegation,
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
        "r25_cells_sha256": SCRIPT_SHA256,
        "b2_cells_sha256": B2.SCRIPT_SHA256,
        "realistic_large_x_sha256": B2.A2.SCRIPT_SHA256,
        "REF_ATOL": REF_ATOL,
        "REF_RTOL": REF_RTOL,
    }

    if recorder is not None:
        groups = []
        for index, call in enumerate(recorder.calls):
            if len(call["groups"]) != len(call["Levin_results"]):
                raise RuntimeError(
                    "r25_cells: groups and Levin_results differ in length"
                )
            for group, data in zip(call["groups"], call["Levin_results"]):
                groups.append(_group_summary(index, call, group, data))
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
                f"r25_cells: wrapper counts {record['Levin_regions']} regions, the metadata "
                f"{regions_from_metadata}"
            )

    t4 = time.perf_counter()
    record["ref"] = reference_of(case, case.shape)
    record["reference_time"] = time.perf_counter() - t4
    record["N_plus_9_8"] = KT.KT_NORM * total / record["ref"]["predicted"] - KT.KT_NORM
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell", nargs=3, metavar=("SHAPE", "X_RESP", "OBJECT"), required=True
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    shape_name, x_text, obj = args.cell
    x_resp = float(x_text)
    out = Path(args.out)
    started = time.time()
    try:
        record = run_cell(shape_name, x_resp, obj)
        code = 0
    except Exception as exc:  # noqa: BLE001
        record = {
            "object": obj,
            "shape": shape_name,
            "x_resp": x_resp,
            "status": "raised",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "r25_cells_sha256": SCRIPT_SHA256,
            "host": socket.gethostname(),
            "pid": os.getpid(),
        }
        code = 3
    record["cell_wall"] = time.time() - started
    _write_json(out, record)
    sys.exit(code)


if __name__ == "__main__":
    main()
