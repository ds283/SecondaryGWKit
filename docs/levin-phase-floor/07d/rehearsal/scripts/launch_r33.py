"""levin-phase-floor prompt 07d section 5 (Part C), the R33 rehearsal agent: write a plan and launch 07b Part A's plan driver
run_06j.py (07c's rehearsal copy, unchanged, scripts/run_06j.py) on it as one registered, detached run (campaign
levin-phase-floor, prompt 07d). Prompt 07d: 07c's rehearsal launch_r32.py (145c59c8) with the r32-replay plan carried over
as r33-replay (paths, tree, replay module, purpose and scope changed): ``runregistrykit.begin`` first (manifest, script run_06j.py), then
``nohup sh -c '<driver>; exit $?'`` in a new session, stdin from /dev/null, stdout and stderr into the run directory, the sh
pid recorded with ``Run.heartbeat(pid=...)``; the driver replaces it with its own.

Plan ``r33-replay`` (slug ``r33-replay``): the replay of every R33 row (864), at the tree h (80804e75, code 2e6fee05), by
the capture harness copied from 07c's rehearsal (scripts/capture/, changed where marked "prompt 07d r33"), then its check
against R33 (every Levin record), the four-block check's pass 2 and check, and the capture of the two group records of
interest (converged changed) and its check. Each stage one command, ``stop_on_fail``. The
harness runs at most six worker processes at once. Ray-free; under the held rehearsal lock (no Ray is started); no store
written; nothing written in a tree.

Usage (any cwd): python -B launch_r33.py r33-replay
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import runregistrykit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # var/levin-phase-floor-07d/rehearsal
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
PYTHON = str(MAIN / "venv" / "bin" / "python")
TREE = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7"  # prompt 07d
SCRIPT = HERE / "run_06j.py"
RP = HERE / "capture" / "replay07d_r33.py"  # prompt 07d
ST = ROOT / "state"


def rp(*args):
    return [PYTHON, "-B", str(RP), *[str(a) for a in args]]


def plan_replay():
    stages = [
        ("replay_run", rp("run", ST / "replay_spec.json")),
        ("replay_check", rp("check", ST / "capture" / "replay", ST / "replay_rows.json", ROOT / "out" / "replay_calls.csv")),
        ("blocks2_spec", rp("spec", "blocks2", ST / "replay_rows.json", ST / "blocks2_spec.json")),
        ("blocks2_run", rp("run", ST / "blocks2_spec.json")),
        ("blockcheck", rp("blockcheck", ST / "replay_rows.json", ROOT / "out" / "blocks.json")),
        ("refcap_spec", rp("refcapspec", ST / "replay_rows.json", ST / "refcap_spec.json")),
        ("refcap_run", rp("run", ST / "refcap_spec.json")),
        ("refcapcheck", rp("refcapcheck", ST / "replay_rows.json", ROOT / "out" / "refcap.json")),
    ]
    return {"label": "r33-replay", "stages": [
        {"name": n, "max_parallel": 1, "stop_on_fail": True,
         "jobs": [{"name": f"{i:02d}_{n}", "pythonpath": TREE, "argv": argv}]}
        for i, (n, argv) in enumerate(stages, 1)]}


PURPOSES = {
    "r33-replay": (
        "levin-phase-floor prompt 07d section 5 (Part C), the R33 rehearsal agent, on the Mac Studio (mps026298; Python "
        "3.13.16): the replay behind S1, S2 and S4 and the per-call Clenshaw-Curtis counts (num_cc_solves, "
        "num_cc_gate_route_changes, num_cc_noise_set, num_cc_resampled; the store does not keep them), as 07c's rehearsal "
        "replayed R32. 07c's rehearsal capture harness (scripts/capture/, changed where marked 'prompt 07d r33': "
        f"tree h = the worktree {TREE} at 80804e75, code 2e6fee05 (V93T10); R33's store read-only through state/stores/r33; "
        "each call's four counts recorded beside its chase stops and refusals; route_07a's gate at CC_GATE_PHASE_VARIATION) "
        "re-runs every R33 row (864, including 202 located, P1, the w rows, the two block rows and the rows of the 2 "
        "records of interest: converged changed) and checks every Levin record bit for bit against R33; then the four S4 "
        "blocks' pass 2 and check (each capture against R32's), and the capture of the two group records of interest, "
        "checked against R33. Ray-free (never initialised), at most six worker processes, under the held rehearsal lock, "
        "no store written, nothing written in a tree"),
}
SCOPES = {
    "r33-replay": ("state/replay_spec.json (864 units), state/blocks2_spec.json, state/refcap_spec.json; outputs under "
                   "var/levin-phase-floor-07d/rehearsal/: state/capture/{replay,blocks2,refcap}, state/inputs/, "
                   "out/replay_calls.csv, out/replay_calls.checks.json, out/blocks.json, out/refcap.json, out/cmd/r33-replay"),
}
HEARTBEAT_MEANS = ("Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at each "
                   "command's start and end, and every 60 s by a thread of the driver while its process lives.")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else None
    if label not in PURPOSES:
        raise SystemExit(f"usage: launch_r33.py {'|'.join(PURPOSES)}")
    plan = {"r33-replay": plan_replay}[label]()
    plan_p = ROOT / "state" / f"plan_{label}.json"
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists; not overwritten")
    plan_p.write_text(json.dumps(plan, indent=1))
    n = sum(len(st["jobs"]) for st in plan["stages"])
    argv = [PYTHON, "-B", str(SCRIPT), "--run-dir", "<run dir>", "--plan", str(plan_p)]
    run = runregistrykit.begin(
        campaign="levin-phase-floor", prompt="07d", slug=label, purpose=PURPOSES[label], argv=argv, cwd=str(ROOT),
        script=str(SCRIPT), unit="commands", expected_units=n, checkpoint=True, results=None,
        scope=SCOPES[label], heartbeat_means=HEARTBEAT_MEANS)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    stdout = open(run.stdout_path, "ab")
    stderr = open(run.stderr_path, "ab")
    command = " ".join(shlex.quote(a) for a in [PYTHON, "-B", str(SCRIPT), "--run-dir", run.path, "--plan", str(plan_p)]) + "; exit $?"
    child = subprocess.Popen(["nohup", "sh", "-c", command], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                             stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True)
    stdout.close()
    stderr.close()
    run.heartbeat(pid=child.pid, stage="launched (detached sh started)")
    print(f"run id      {run.id}")
    print(f"run dir     {run.path}")
    print(f"plan        {plan_p} ({n} commands)")
    print(f"sh pid      {child.pid}")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
