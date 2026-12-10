"""levin-phase-floor prompt 09 Part A: write a registered run's plan (for h/run_d.py, launched by h/launch_d.py), and
its purpose and scope. New in 09, after Part D's plan_d.py. Plans:
- a-nq: nq_replay_09.py drive state/units_nq_09.json -> out/runs/a-nq (F2 and C-ref);
- a-run: run_units_d.py at 08's settings on state/sample_arun_09.json -> out/runs/a-run-base; compare_09.py
  --expect-equal (stop_on_fail: no variant runs unless every unit equals the census); then the variants b and c;
- a-remedy: run_units_d.py with --rtol-div-09 state/remedy_div_09.json on state/units_remedy_09.json.
Usage: python -B plan_09.py LABEL PROJECTED_S [PROJECTED_S ...]
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import MAIN, MEAS, WT, header_09  # noqa: E402

PY = str(MAIN / "venv/bin/python")
WORKERS = "5"


def job(name, argv, proj, **kw):
    return {"name": name, "pythonpath": str(WT), "projected_s": float(proj), "argv": [PY, "-B", *argv], **kw}


def main():
    label = sys.argv[1]
    proj = [float(x) for x in sys.argv[2:]]
    S, O, H = MEAS / "state", MEAS / "out", HERE / "h"
    if label == "a-nq":
        inputs = [S / "units_nq_09.json"]
        stages = [{"name": "nq", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            job("nq_replay_09", [str(HERE / "nq_replay_09.py"), "drive", str(S / "units_nq_09.json"),
                                 str(O / "runs/a-nq"), "--workers", WORKERS], proj[0])]}]
        purpose = ("levin-phase-floor prompt 09 Part A (sections 2.3 F2, 2.4 C-ref), on the Mac Studio, Ray-free, no lock: "
                   "every census unit with a numeric_quad sub-interval rebuilt as 08's census rebuilt it, on 09's "
                   "certified copy read only, its numeric_quad replayed alone with scipy quad's full_output recorded and "
                   "compared with the census by hex; references for the C-ref rows' sub-intervals. "
                   f"Projected {proj[0]:.0f} s, {WORKERS} workers.")
        writes = [O / "runs/a-nq"]
    elif label == "a-run":
        inputs = [S / "sample_arun_09.json"]
        u = str(S / "sample_arun_09.json")
        base = [str(H / "run_units_d.py"), "tree", u]
        stages = [
            {"name": "base", "max_parallel": 1, "stop_on_fail": True, "jobs": [
                job("run_base", base + [str(O / "runs/a-run-base"), "--workers", WORKERS], proj[0])]},
            {"name": "compare", "max_parallel": 1, "stop_on_fail": True, "jobs": [
                job("compare_base", [str(HERE / "compare_09.py"), str(O / "runs/a-run-base"),
                                     str(O / "compare_a-run-base.json"), "--expect-equal"], 300)]},
            {"name": "b", "max_parallel": 1, "jobs": [
                job("run_b", base + [str(O / "runs/a-run-b"), "--workers", WORKERS, "--atol-variant-09", "b"], proj[1])]},
            {"name": "c", "max_parallel": 1, "jobs": [
                job("run_c", base + [str(O / "runs/a-run-c"), "--workers", WORKERS, "--atol-variant-09", "c"], proj[2])]},
        ]
        purpose = ("levin-phase-floor prompt 09 Part A (section 2.2, A-run), on the Mac Studio, Ray-free, no lock: the "
                   "sample's census units re-run by 08's census worker (Part D's copy, with 09's pass-throughs) on 09's "
                   "certified copy read only: first at 08's settings, compared with the census (stop unless every unit "
                   "is equal), then under candidate (b), then (c). "
                   f"Projected {sum(proj):.0f} s, {WORKERS} workers.")
        writes = [O / "runs/a-run-base", O / "runs/a-run-b", O / "runs/a-run-c", O / "compare_a-run-base.json"]
    elif label == "a-remedy":
        inputs = [S / "units_remedy_09.json", S / "remedy_div_09.json"]
        stages = [{"name": "remedy", "max_parallel": 1, "jobs": [
            job("run_remedy", [str(H / "run_units_d.py"), "tree", str(S / "units_remedy_09.json"),
                               str(O / "runs/a-remedy"), "--workers", WORKERS, "--rtol-div-09",
                               str(S / "remedy_div_09.json")], proj[0])]}]
        purpose = ("levin-phase-floor prompt 09 Part A (section 2.3, the cancelling rows' remedy), on the Mac Studio, "
                   "Ray-free, no lock: the R3a rows' census units re-run at 08's atol with each row's rtol divided by its "
                   f"divisor (state/remedy_div_09.json). Projected {proj[0]:.0f} s, {WORKERS} workers.")
        writes = [O / "runs/a-remedy"]
    else:
        raise SystemExit(f"unknown plan {label}")
    hdr = header_09(__file__, f"levin-phase-floor 09 Part A: the plan of {label}", inputs)
    total = sum(j["projected_s"] for st in stages for j in st["jobs"])
    plan = {"label": label, "header": [json.dumps(hdr)], "backstop_s": max(3 * total, 7200.0), "backstop_divisor": 1,
            "check_after_s": 1800.0, "stages": stages}
    (S / f"plan_{label}.json").write_text(json.dumps(plan, indent=1))
    (S / f"purpose_{label}.txt").write_text(purpose + f" Backstop {plan['backstop_s']:.0f} s.\n")
    (S / f"scope_{label}.txt").write_text(
        f"worktree {WT} at 9380f808 (code 659558a6); reads 09's copy var/levin-phase-floor-09/a3v2_copy read only and "
        f"08's census read only; writes only " + ", ".join(str(w) for w in writes) +
        f", out/cmd/{label}/, out/commands.log and the run's own directory\n")
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
