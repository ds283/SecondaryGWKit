"""
handover prompt 28, Part B: the checks made before the launch (prompt 28 §2.5, as prompt 25 §2.4
made them).

    python -B d28_checks.py construction B N   # every planned cell's objects at (b, N), built, not run
    python -B d28_checks.py completeness B N   # E'+all five = R, R-all five = E', bit for bit (together 980)
    python -B d28_checks.py determinism B N    # E, E', R twice in one process (together 980)
    python -B d28_checks.py transparency B N   # R with and without the group wrapper (together 980)
    python -B d28_checks.py stationary B N     # the phase groups' theta' over R's partition, every rung
    python -B d28_checks.py control            # N = 3.5, b = 0: E' and R at together 980 and 1e8
                                               # against prompt 25's checkpoint, bit for bit

The successor of prompt 25's `docs/handover/residue-25/scripts/r25_checks.py` (a record, not
edited). `completeness`, `determinism`, `transparency` and `stationary` are B2's functions in
`docs/handover/b2/scripts/b2_checks.py`, unchanged, pointed at an adapter (`Cells`) that binds
(b, N) into `d28_cells`' `build_case` and `run_cell`. Completeness uses prompt 25's comparator
(`r25_checks.exact_with_the_geometry_and_knots_of`, the user's ruling 1 of 2026-12-18 there), and
`stationary` is run on the rungs the fixture reaches at (b, N). `construction` is prompt 25's,
with the exit-time swap's record added and a rung the fixture's Liouville-Green region cannot
reach recorded `not reachable` (§2.2), not a problem.

Each writes `state/check_<name>[_b<B>_N<N>].json` and `.txt`, exits 0 when the check holds and 1
when it does not. Every run_cell's wall is recorded (`timings`) for the projection. No Ray, no
datastore, no lock.
"""

import json
import sys
import time
import traceback
import warnings
from math import log
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_cells as D  # noqa: E402
import d28_common as CM  # noqa: E402

R25 = D.R25
import r25_checks  # noqa: E402  (on sys.path through d28_cells)
import b2_checks  # noqa: E402  (on sys.path through r25_cells)

from ComputeTargets.tests import test_quadsource_integral as TQ  # noqa: E402

STATE = HERE.parent / "state"
P25_CHECKPOINT = (
    CM.REPO / "docs" / "handover" / "residue-25" / "out" / "run-residue" / "checkpoint.jsonl"
)
SCRIPT_SHA256 = CM.sha256_of(__file__)

_hex = b2_checks._hex
TIMINGS = []


class Cells:
    """B2's cell-module interface (`b2_checks.C`), with (b, N) bound."""

    def __init__(self, b, N, ladder=None):
        self.b, self.N = b, N
        self.LADDER = D.LADDER if ladder is None else ladder
        self.OBJECTS = D.OBJECTS
        self.ACCESSORS = R25.ACCESSORS
        self.KT = R25.KT
        self.REF_ATOL = R25.REF_ATOL
        self.REF_RTOL = R25.REF_RTOL
        self.REPO = R25.REPO
        self.SCRIPT_SHA256 = D.SCRIPT_SHA256
        self.apply_hybrid = R25.apply_hybrid
        self.phase_objects = R25.phase_objects
        self.construction_problems = R25.construction_problems
        self.exact_with_the_geometry_of = r25_checks.exact_with_the_geometry_and_knots_of

    def build_case(self, shape_name, x_resp, obj):
        case, delegation, _swap = D.build_case(self.b, self.N, shape_name, x_resp, obj)
        return case, delegation

    def run_cell(self, shape_name, x_resp, obj, instrument=True):
        t0 = time.perf_counter()
        rec = D.run_cell(self.b, self.N, shape_name, x_resp, obj, instrument=instrument)
        TIMINGS.append(
            {
                "b": self.b,
                "N": self.N,
                "shape": shape_name,
                "x_resp": x_resp,
                "object": obj,
                "instrument": instrument,
                "wall": time.perf_counter() - t0,
                "integral_time": rec["integral_time"],
            }
        )
        return rec


def _not_reachable(exc):
    """Case's assertion that the r fixture's Liouville-Green region reaches z_resp."""
    if not isinstance(exc, AssertionError):
        return False
    last = traceback.extract_tb(exc.__traceback__)[-1]
    return (
        last.filename.endswith("test_quadsource_integral.py")
        and last.name == "__init__"
        and "z_WKB" in (last.line or "")
    )


def reachable_ladder(b, N):
    """{shape: rungs the fixture reaches at (b, N)}, and the not-reachable rungs with numbers."""
    w = TQ.w_of_b(b)
    reach, missing = {}, []
    for shape_name, rungs in D.LADDER.items():
        base = [s for s in TQ.SHAPES if s.name == shape_name][0]
        reach[shape_name] = []
        for x_resp in rungs:
            shape = D.A2.scaled_shape(base, x_resp)
            D.seed(w, shape, x_resp, N)
            try:
                TQ.Case(b=b, shape=shape, x_resp=x_resp, exact=True)
                reach[shape_name].append(x_resp)
            except AssertionError as exc:
                if not _not_reachable(exc):
                    raise
                missing.append(
                    {"shape": shape_name, "x_resp": x_resp, "assertion": repr(exc.args)}
                )
    return {s: tuple(r) for s, r in reach.items()}, missing


def planned_objects(b, N, shape_name, x_resp, reach):
    """The objects §2.3 runs at one rung (d28_cells.plan's rule)."""
    return D.objects_at(b, N, shape_name, x_resp, reach)


# ------------------------------------------------------------------------------------------------


def construction(out, b, N):
    import numpy as np

    reach, missing = reachable_ladder(b, N)
    ok = True
    rows = []
    for m in missing:
        out(f"{m['shape']:9s} {m['x_resp']:8.0e} not reachable: {m['assertion']}")
    for shape_name, rungs in reach.items():
        for x_resp in rungs:
            for obj in planned_objects(b, N, shape_name, x_resp, reach):
                t0 = time.perf_counter()
                part_A = below = swap = None
                try:
                    case, delegation, swap = D.build_case(b, N, shape_name, x_resp, obj)
                    objects = R25.phase_objects(case)
                    problems = R25.construction_problems(obj, objects, delegation, case)
                    if swap is not None:
                        for u in swap["used"]:
                            want = u["z_init"] > u["z_e3"]
                            if u["changed"] != want:
                                problems.append(f"{obj}: exit swap {u}")
                            if not want and u["z_exit_subh_e3"] != u["z_e3"]:
                                problems.append(f"{obj}: exit time not z_e3 exactly {u}")
                    if obj == "R":
                        part_A = R25.part_A_rows(case)
                        problems += [p for p in part_A["problems"] if " (a) " not in p]
                        phase = case.GkPolicy.functions.phase
                        a = log(1.0 + case.z_resp)
                        failures = []
                        u = a
                        for k in range(9):
                            try:
                                phase.theta_mod_2pi(u, x_is_log=True)
                                phase.raw_theta(u, x_is_log=True)
                                phase.theta_deriv(u, x_is_log=True, log_derivative=True)
                            except Exception as exc:  # noqa: BLE001
                                failures.append(f"a-{k}ulp: {type(exc).__name__}: {exc}")
                            u = float(np.nextafter(u, -np.inf))
                        below = failures
                        if failures:
                            problems.append(f"R: G's phase fails at or below z_resp: {failures}")
                    error = None
                except Exception as exc:  # noqa: BLE001
                    objects, problems = None, []
                    error = f"{type(exc).__name__}: {exc}"
                good = error is None and not problems
                ok = ok and good
                rows.append(
                    {
                        "shape": shape_name,
                        "x_resp": x_resp,
                        "object": obj,
                        "ok": good,
                        "error": error,
                        "problems": problems,
                        "objects": objects,
                        "exit_swap": swap,
                        "part_A": part_A,
                        "below_anchor_failures": below,
                        "build_time": time.perf_counter() - t0,
                    }
                )
                if obj == "R" or not good:
                    pa = part_A or {}
                    used = (swap or {}).get("used", [])
                    out(
                        f"{shape_name:9s} {x_resp:8.0e} {obj:9s} {'ok ' if good else 'BAD'} "
                        f"G={(objects or {}).get('G_builder')} "
                        + (
                            f"Tq (a) {pa['Tq'].get('T_err', float('nan')):.2e} "
                            f"Tr (a) {pa['Tr'].get('T_err', float('nan')):.2e} "
                            f"G (a) {pa['G'].get('G_err', float('nan')):.2e} "
                            if pa
                            else ""
                        )
                        + f"exit changed {[u['changed'] for u in used]} "
                        + f"build {time.perf_counter() - t0:.2f} s"
                        + (f" ERROR {error}" if error else "")
                        + (f" PROBLEMS {problems}" if problems else "")
                    )
    for r in rows:
        if r["part_A"] is not None:
            a = [p for p in r["part_A"]["problems"] if " (a) " in p]
            r["part_A_a_over_bar"] = a
            if a:
                out(f"   measured, not scored: {r['shape']} {r['x_resp']:g} R: " + "; ".join(a))
    n_bad = sum(not r["ok"] for r in rows)
    above_1e4 = sorted({x for rungs in reach.values() for x in rungs if x > 1e4})
    out(
        f"{len(rows)} objects built on {sum(len(r) for r in reach.values())} reachable rungs; "
        f"{len(missing)} rungs not reachable; {n_bad} with problems; reachable rungs above 1e4: "
        f"{above_1e4}"
    )
    return ok, {
        "cells": rows,
        "reachable": reach,
        "not_reachable": missing,
        "reachable_above_1e4": above_1e4,
    }


def completeness(out, b, N):
    b2_checks.C = Cells(b, N)
    out(
        "(ii)'s comparator: exact_with_the_geometry_of(R) with R's _friction_F on each "
        "ExactTkFunctions (prompt 25's, ruling 1 there)"
    )
    # B2's function builds and runs through C.build_case and its own _run_case; time it whole
    t0 = time.perf_counter()
    ok, payload = b2_checks.completeness(out)
    payload["wall"] = time.perf_counter() - t0
    return ok, payload


def determinism(out, b, N):
    b2_checks.C = Cells(b, N)
    return b2_checks.determinism(out)


def transparency(out, b, N):
    b2_checks.C = Cells(b, N)
    return b2_checks.transparency(out)


def stationary(out, b, N):
    reach, missing = reachable_ladder(b, N)
    b2_checks.C = Cells(b, N, ladder=reach)
    ok, payload = b2_checks.stationary(out)
    payload["reachable"] = reach
    payload["not_reachable"] = missing
    return ok, payload


def _p25_checkpoint():
    cells = {}
    for line in P25_CHECKPOINT.read_text().splitlines():
        rec = json.loads(line)
        cells[rec["unit"]] = rec
    return cells


def control(out):
    """§2.4 item 3, first bullet: N = 3.5, b = 0, E' and R at together 980 and 1e8."""
    p25 = _p25_checkpoint()
    C = Cells(0.0, 3.5)
    ok = True
    rows = []
    keys = ("total", "total_abserr", "numeric_quad", "WKB_Levin")
    for x_resp in (980.0, 1.0e8):
        for obj in ("Ep", "R"):
            rec = C.run_cell("together", x_resp, obj)
            ref = p25[f"{obj}|together|{x_resp:g}"]
            same = {k: _hex(rec[k]) == _hex(ref["data"][k]) for k in keys}
            same["Levin_regions"] = rec.get("Levin_regions") == ref["data"].get("Levin_regions")
            good = all(same.values())
            ok = ok and good
            rows.append(
                {
                    "x_resp": x_resp,
                    "object": obj,
                    "same": same,
                    "ours": {k: rec[k] for k in keys + ("N_plus_9_8", "Levin_regions")},
                    "p25": {k: ref["data"][k] for k in keys + ("N_plus_9_8", "Levin_regions")},
                    "p25_git_head": ref["git_head"],
                    "exit_swap": rec["exit_swap"],
                }
            )
            for k in keys:
                out(
                    f"together {x_resp:8.0e} {obj:3s} {k:13s} ours {_hex(rec[k]):24s} prompt 25 "
                    f"{_hex(ref['data'][k]):24s} {'bit-identical' if same[k] else 'DIFFER'}"
                )
            out(
                f"   Levin regions ours {rec.get('Levin_regions')} prompt 25 "
                f"{ref['data'].get('Levin_regions')}; N+9/8 ours {rec['N_plus_9_8']:+.6e} prompt 25 "
                f"{ref['data']['N_plus_9_8']:+.6e}; prompt 25 recorded at {ref['git_head'][:9]}"
            )
    return ok, {"rows": rows, "p25_checkpoint": str(P25_CHECKPOINT)}


def main():
    name = sys.argv[1]
    fn = {
        "construction": construction,
        "completeness": completeness,
        "determinism": determinism,
        "transparency": transparency,
        "stationary": stationary,
        "control": control,
    }[name]
    if name == "control":
        args, stem = (), "check_control"
    else:
        b, N = float(sys.argv[2]), float(sys.argv[3])
        if b not in D.BS or N not in D.DEPTHS:
            raise SystemExit(f"(b, N) = ({b}, {N}) is not on the ladder")
        args, stem = (b, N), f"check_{name}_b{b:g}_N{N:g}"
    STATE.mkdir(parents=True, exist_ok=True)
    lines = []

    def out(text):
        print(text, flush=True)
        lines.append(text)

    started = time.time()
    warnings.simplefilter("ignore")
    ok, payload = fn(out, *args)
    payload.update(
        {
            "check": name,
            "b_N": list(args),
            "ok": ok,
            "timings": TIMINGS,
            "scripts_sha256": CM.script_hashes(),
            "d28_checks_sha256": SCRIPT_SHA256,
            "r25_checks_sha256": CM.sha256_of(r25_checks.__file__),
            "b2_checks_sha256": CM.sha256_of(b2_checks.__file__),
            **CM.git_state(),
            "started_unix": started,
            "elapsed": time.time() - started,
        }
    )
    CM.write_json(STATE / f"{stem}.json", payload)
    out(f"== check {stem}: {'HOLDS' if ok else 'FAILS'} ({time.time() - started:.1f} s)")
    (STATE / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
