"""
handover prompt 25, Part B: the checks made before the launch (prompt 25 section 2.4).

    python -B r25_checks.py construction    # 1: every cell's objects built, not run; R's rows are Part A's
    python -B r25_checks.py completeness    # 2: E'+all five = R, R-all five = E', bit for bit (together 980)
    python -B r25_checks.py determinism     # 3: E, E', R twice in one process, together 980
    python -B r25_checks.py transparency    # 3: R with and without the wrapper, together 980
    python -B r25_checks.py controls        # 4: E against B2, A2 and B2-AT-HEAD; N_E' - N_E
    python -B r25_checks.py stationary      # 5: the phase groups' theta' over R's partition

The successor of B2's `docs/handover/b2/scripts/b2_checks.py` (a record, not edited). It imports
that module and points it at this prompt's cell module (`b2_checks.C = r25_cells`), so that
`completeness`, `determinism`, `transparency` and `stationary` are B2's functions, unchanged, run
on this prompt's objects and terms. `construction` and `controls` are this prompt's: the first
adds Part A's tests on every rung's realistic rows, the second the controls of section 2.4 item 4
(B2's own R against A4's arm P is not one of them). B2's R at the dispatch SHA, the fourth
control, runs apart (`b2r_control.py`, scored by `b2r_score.py`).

Each writes `state/check_<name>.json` and `state/check_<name>.txt`, prints a summary and exits 0
when the check holds, 1 when it does not (a check that only records never fails).

No Ray, no datastore, no lock.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r25_cells as C  # noqa: E402

import b2_checks  # noqa: E402  (on sys.path through r25_cells)

b2_checks.C = C
STATE = HERE.parent / "state"
b2_checks.STATE = STATE

_hex, _N, _err_N = b2_checks._hex, b2_checks._N, b2_checks._err_N

B2_CHECKPOINT = Path(
    "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/"
    "handover-13-residue-20261027T110832/checkpoint.jsonl"
)
B2_AT_HEAD_CELLS = C.REPO / "docs" / "handover" / "b2-at-head" / "cells"


def construction(out):
    """Every cell's objects at every rung, built and not run; R's rows Part A's (section 2.4 item 1)."""
    from math import log

    import numpy as np

    ok = True
    rows = []
    for shape_name, rungs in C.LADDER.items():
        for x_resp in rungs:
            for obj in C.OBJECTS:
                t0 = time.perf_counter()
                part_A = None
                below = None
                try:
                    case, delegation = C.build_case(shape_name, x_resp, obj)
                    objects = C.phase_objects(case)
                    problems = C.construction_problems(obj, objects, delegation, case)
                    if obj == "R":
                        # Part A's (a) per rung: recorded, not scored (the user's ruling 2 of
                        # 2026-12-18; Part A's bar was set on x <= 1000 and the stored error grows
                        # as ~3e-16 x_resp). Its exceedances stay in part_A["problems"].
                        part_A = C.part_A_rows(case)
                        problems += [p for p in part_A["problems"] if " (a) " not in p]
                        # G's phase at log(1 + z_resp), and 1-8 ulp below it (B2's check)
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
                                failures.append(
                                    f"a-{k}ulp: {type(exc).__name__}: {exc}"
                                )
                            u = float(np.nextafter(u, -np.inf))
                        below = failures
                        if failures:
                            problems.append(
                                f"R: G's phase fails at or below z_resp: {failures}"
                            )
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
                        "part_A": part_A,
                        "below_anchor_failures": below,
                        "build_time": time.perf_counter() - t0,
                    }
                )
                if obj == "R" or not good:
                    G = (objects or {}).get("G", {})
                    pa = part_A or {}
                    out(
                        f"{shape_name:9s} {x_resp:8.0e} {obj:9s} {'ok ' if good else 'BAD'} "
                        f"G={(objects or {}).get('G_builder')}:{G.get('class')}/"
                        f"{G.get('leading_class')} "
                        + (
                            f"Tq (a) {pa['Tq'].get('T_err', float('nan')):.2e}/"
                            f"{pa['Tq'].get('Tprime_err', float('nan')):.2e} "
                            f"({pa['Tq'].get('samples')} samples) "
                            f"Tr (a) {pa['Tr'].get('T_err', float('nan')):.2e}/"
                            f"{pa['Tr'].get('Tprime_err', float('nan')):.2e} "
                            f"({pa['Tr'].get('samples')} samples) "
                            f"G (a) {pa['G'].get('G_err', float('nan')):.2e} "
                            f"({pa['G'].get('sources', '-')} sources) "
                            if pa
                            else ""
                        )
                        + (
                            ""
                            if below is None
                            else f"G below z_resp: {len(below)} failures "
                        )
                        + f"build {time.perf_counter() - t0:.2f} s"
                        + (f" ERROR {error}" if error else "")
                        + (f" PROBLEMS {problems}" if problems else "")
                    )
    for r in rows:
        if r["part_A"] is not None:
            a = [p for p in r["part_A"]["problems"] if " (a) " in p]
            r["part_A_a_over_bar"] = a
            if a:
                out(
                    f"   measured, not scored: {r['shape']} {r['x_resp']:g} R: "
                    + "; ".join(a)
                )
    n_bad = sum(not r["ok"] for r in rows)
    out(
        f"{len(rows)} objects built ({len(rows) // len(C.OBJECTS)} rungs x {len(C.OBJECTS)}); "
        f"{n_bad} with problems"
    )
    return ok, {"cells": rows}


def _b2_checkpoint():
    cells = {}
    for line in B2_CHECKPOINT.read_text().splitlines():
        rec = json.loads(line)
        cells[rec["unit"]] = rec["data"]
    return cells


def _b2_at_head(shape, x_resp):
    path = B2_AT_HEAD_CELLS / f"E-{shape}-{x_resp:g}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def controls(out):
    """Section 2.4 item 4, but for B2's R at the dispatch SHA: E against B2, A2 and B2-AT-HEAD
    rung by rung (recorded; A2's within the summed errors, as B2 judged it); N_E' - N_E.
    """
    ok = True
    a2 = b2_checks._a2_exact_closed()
    b2 = _b2_checkpoint()
    rows = []
    out(
        "E rung by rung: against B2's checkpoint (28ade78) and B2-AT-HEAD (07c) -- recorded, not "
        "judged -- and against A2's exact closed column (REALISTIC-LARGE-X.md Table 2), within the "
        "summed declared errors as B2 judged it:"
    )
    for shape_name, rungs in C.LADDER.items():
        for x_resp in rungs:
            E = C.run_cell(shape_name, x_resp, "E")
            Np, eN = E["N_plus_9_8"], _err_N(E)
            row = {
                "shape": shape_name,
                "x_resp": x_resp,
                "N_plus_9_8": Np,
                "err_N": eN,
                "total": E["total"],
                "total_abserr": E["total_abserr"],
                "Levin_regions": E["Levin_regions"],
                "max_depth": E["max_depth"],
                "integral_time": E["integral_time"],
            }
            # B2
            B = b2.get(f"E|{shape_name}|{x_resp:g}")
            if B is not None and B.get("status") == "ok":
                bN = B["N_plus_9_8"]
                beN = abs(_N(B)) * B["declared"]
                row.update(
                    B2_N_plus_9_8=bN,
                    B2_err_N=beN,
                    B2_diff=Np - bN,
                    B2_diff_over_errors=abs(Np - bN) / (eN + beN),
                    B2_regions=B.get("Levin_regions"),
                )
            # B2-AT-HEAD
            H = _b2_at_head(shape_name, x_resp)
            if H is not None:
                hN = H["N_plus_9_8"]
                heN = abs(_N(H)) * H["declared"]
                row.update(
                    AH_N_plus_9_8=hN,
                    AH_err_N=heN,
                    AH_diff=Np - hN,
                    AH_diff_over_errors=abs(Np - hN) / (eN + heN),
                    AH_regions=H.get("Levin_regions"),
                )
            # A2, as B2 judged it
            a2_Np, a2_decl, a2_text = a2[(shape_name, x_resp)]
            a2_eN = abs(a2_Np + C.KT.KT_NORM) * a2_decl
            import numpy as np

            rounding = (
                0.5e-3 * 10 ** np.floor(np.log10(abs(a2_Np))) if a2_Np != 0 else 0.0
            )
            within = abs(Np - a2_Np) <= eN + a2_eN + rounding
            ok = ok and within
            row.update(
                A2_printed=a2_text,
                A2_err_N=a2_eN,
                A2_diff=Np - a2_Np,
                A2_within=bool(within),
                A2_agreeing_digits=b2_checks._agreeing_digits(Np, a2_Np),
            )
            rows.append(row)
            out(
                f"   {shape_name:9s} {x_resp:8.0e} E {Np:+.6e} (err {eN:.1e}; {E['Levin_regions']} "
                f"regions) | B2 {row.get('B2_N_plus_9_8', float('nan')):+.6e} diff "
                f"{row.get('B2_diff', float('nan')):+.2e} = {row.get('B2_diff_over_errors', float('nan')):.2g} "
                f"x errors | B2-AT-HEAD {row.get('AH_N_plus_9_8', float('nan')):+.6e} diff "
                f"{row.get('AH_diff', float('nan')):+.2e} = {row.get('AH_diff_over_errors', float('nan')):.2g} "
                f"x errors | A2 {a2_text} (err {a2_eN:.1e}) diff {Np - a2_Np:+.2e} vs bound "
                f"{eN + a2_eN + rounding:.1e}: {'within' if within else 'OUTSIDE'}; "
                f"{row['A2_agreeing_digits']} of A2's 4 printed figures agree"
            )
    # geometry control
    E = C.run_cell("together", 980.0, "E")
    Ep = C.run_cell("together", 980.0, "Ep")
    geo = _N(Ep) - _N(E)
    geo_err = _err_N(Ep) + _err_N(E)
    geo_ok = abs(geo) <= geo_err
    ok = ok and geo_ok
    out(
        f"geometry control, together 980: N_E' - N_E = {geo:+.3e}, sum of declared errors "
        f"{geo_err:.3e}: {'within' if geo_ok else 'OUTSIDE'} (N_E'+9/8 {Ep['N_plus_9_8']:+.6e}, "
        f"N_E+9/8 {E['N_plus_9_8']:+.6e})"
    )
    return ok, {
        "E": rows,
        "geometry": {
            "N_Ep_minus_N_E": geo,
            "err": geo_err,
            "within": bool(geo_ok),
            "E": {k: E[k] for k in ("total", "total_abserr", "declared", "N_plus_9_8")},
            "Ep": {
                k: Ep[k] for k in ("total", "total_abserr", "declared", "N_plus_9_8")
            },
            "E_partition": E["partition_subintervals"],
            "Ep_partition": Ep["partition_subintervals"],
        },
    }


def exact_with_the_geometry_and_knots_of(case):
    """
    `exact_with_the_geometry_of(case)` whose ExactTkFunctions also carry R's `_friction_F`, so
    that `_phase_group_knots` reads R's friction-table knots from it as it does from every
    `HybridT` (which forwards `_friction_F` to R's object). The friction table is geometry kept
    from R, as `state/terms.md` says: the user's ruling 1 of 2026-12-18, option (b).
    Diagnosis: `diagnosis/knots_980.py`.
    """
    exact = _exact_with_the_geometry_of(case)
    real = {
        float(k): case.Tk_builder(case.model, k, *inputs)
        for k, inputs in ((case.q.k, case.Tq_inputs), (case.r.k, case.Tr_inputs))
    }
    inner = exact.Tk_builder

    def builder(model, k, Tn, Tw):
        functions = inner(model, k, Tn, Tw)
        functions._friction_F = real[float(k)]._friction_F
        return functions

    exact.Tk_builder = builder
    return exact


_exact_with_the_geometry_of = C.exact_with_the_geometry_of


def completeness(out):
    """B2's completeness, with (ii)'s comparator given R's friction tables (ruling 1)."""
    C.exact_with_the_geometry_of = exact_with_the_geometry_and_knots_of
    try:
        out(
            "(ii)'s comparator: exact_with_the_geometry_of(R) with R's _friction_F on each "
            "ExactTkFunctions (the friction table is geometry kept from R; ruling 1, option (b))"
        )
        return b2_checks.completeness(out)
    finally:
        C.exact_with_the_geometry_of = _exact_with_the_geometry_of


def main():
    name = sys.argv[1]
    fn = {
        "construction": construction,
        "completeness": completeness,
        "determinism": b2_checks.determinism,
        "transparency": b2_checks.transparency,
        "controls": controls,
        "stationary": b2_checks.stationary,
    }[name]
    STATE.mkdir(parents=True, exist_ok=True)
    lines = []

    def out(text):
        print(text, flush=True)
        lines.append(text)

    started = time.time()
    import warnings

    warnings.simplefilter("ignore")
    ok, payload = fn(out)
    payload.update(
        {
            "check": name,
            "ok": ok,
            "r25_cells_sha256": C.SCRIPT_SHA256,
            "r25_checks_sha256": C.sha256_of(__file__),
            "b2_checks_sha256": C.sha256_of(b2_checks.__file__),
            "b2_cells_sha256": C.B2.SCRIPT_SHA256,
            "started_unix": started,
            "elapsed": time.time() - started,
        }
    )
    with open(STATE / f"check_{name}.json", "w") as handle:
        json.dump(payload, handle, indent=1, default=repr)
    out(
        f"== check {name}: {'HOLDS' if ok else 'FAILS'} ({time.time() - started:.1f} s)"
    )
    (STATE / f"check_{name}.txt").write_text("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
