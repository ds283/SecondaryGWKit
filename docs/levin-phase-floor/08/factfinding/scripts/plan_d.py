"""levin-phase-floor prompt 08 Part D: write one registered run's plan for run_d.py (refs8's driver, copied), its purpose
and its scope. New in Part D. Two stages: the units, by run_units_d.py at the tree (out/runs/<label>/), then
compare_d.py against Part C's census (out/compare_<label>.json; ``--expect-equal`` makes a difference exit 3, the
stage then failing the run). Refuses to overwrite.
Usage: python -B plan_d.py LABEL UNITS_JSON WORKERS PROJECTED_S BACKSTOP_S [--depth-max-d C] [--instrument-d-atol]
       [--expect-equal] [--calls K1,K2]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, WT, header_d, sha256  # noqa: E402

PY = "/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("units_json")
    ap.add_argument("workers", type=int)
    ap.add_argument("projected_s", type=float)
    ap.add_argument("backstop_s", type=float)
    ap.add_argument("--depth-max-d", type=int, default=None)
    ap.add_argument("--instrument-d-atol", action="store_true")
    ap.add_argument("--expect-equal", action="store_true")
    ap.add_argument("--calls", default=None)
    a = ap.parse_args()
    if not a.label.startswith("d-") or a.workers > 6:
        raise SystemExit("the label starts d-, and at most six workers")
    units = Path(a.units_json).resolve()
    plan_p = FF / "state" / f"plan_{a.label}.json"
    for p in (plan_p, FF / "state" / f"purpose_{a.label}.txt", FF / "state" / f"scope_{a.label}.txt"):
        if p.exists():
            raise SystemExit(f"{p} exists")
    run_out = FF / "out" / "runs" / a.label
    argv1 = [PY, "-B", str(HERE / "h" / "run_units_d.py"), "tree", str(units), str(run_out), "--workers", str(a.workers)]
    if a.depth_max_d is not None:
        argv1 += ["--depth-max-d", str(a.depth_max_d)]
    if a.instrument_d_atol:
        argv1 += ["--instrument-d-atol"]
    argv2 = [PY, "-B", str(HERE / "compare_d.py"), str(run_out), str(FF / "out" / f"compare_{a.label}.json")]
    if a.expect_equal:
        argv2 += ["--expect-equal"]
    if a.calls:
        argv2 += ["--calls", a.calls]
    hdr = header_d(__file__, f"levin-phase-floor 08 Part D: the plan of {a.label}", [units])
    plan = {"label": a.label, "header": [json.dumps(hdr)], "backstop_s": a.backstop_s, "backstop_divisor": 1,
            "check_after_s": 1800.0,
            "stages": [
                {"name": "units", "max_parallel": 1, "stop_on_fail": True,
                 "jobs": [{"name": "run_units_d", "pythonpath": str(WT), "projected_s": a.projected_s, "argv": argv1}]},
                {"name": "compare", "max_parallel": 1,
                 "jobs": [{"name": "compare_d", "pythonpath": str(WT), "projected_s": 120.0, "argv": argv2}]}]}
    plan_p.write_text(json.dumps(plan, indent=1))
    nu = len(json.loads(units.read_text())["units"])
    what = (f"cap {a.depth_max_d}" if a.depth_max_d is not None else "the module's default cap (20)") + (
        ", with D-atol's instrument" if a.instrument_d_atol else "")
    (FF / "state" / f"purpose_{a.label}.txt").write_text(
        f"levin-phase-floor prompt 08 Part D (section 10), on the Mac Studio, Ray-free, no lock, no store: {nu} census "
        f"unit(s) of Part C's census (levin-phase-floor-08-census-20261202T184219) re-run by Part C's census worker at "
        f"{what}, read-only on A3 v2's scratch copy; then compared with the census. Projected {a.projected_s:.0f} s, "
        f"backstop {a.backstop_s:.0f} s, {a.workers} worker(s).\n")
    (FF / "state" / f"scope_{a.label}.txt").write_text(
        f"worktree {WT} at 5034f45b (code 51ed6f69); writes only {run_out} and the run's own directory and "
        f"{FF}/out/compare_{a.label}.json, out/cmd/{a.label}/, out/commands.log\n")
    print(f"wrote {plan_p} {sha256(plan_p)}")
    print(" ".join(argv1))
    print(" ".join(argv2))


if __name__ == "__main__":
    main()
