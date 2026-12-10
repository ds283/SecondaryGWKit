"""levin-phase-floor prompt 08 Part D: refs8's launch_refs8.py copied as launch_d.py, changed only where marked
"prompt 08 Part D": CWD is this worktree (lpf08-5034f45, at 5034f45b, code 51ed6f69); ROOT is var/levin-phase-floor-08/
factfinding; the driver is run_d.py. refs8's text follows.

levin-phase-floor prompt 08, refs8: 08 Part A's scripts/launch_08.py (copied byte for byte into from_08_measurement/)
copied, changed only where marked "refs8": CWD is this worktree (lpf08-2fe8c43, at 2fe8c438); the driver is
scripts/run_refs8.py (this census harness copy has its own launch_08.py and no run_08.py of 08 Part A's); ROOT is
var/levin-phase-floor-08/review/refs8; the slug (on the command line) starts "refs8". 08 Part A's text follows.

levin-phase-floor prompt 08 Part A: 07d diag5's scripts/launch_diag5.py (= refs7's launch_refs7.py; copied unchanged
into from_07d_diag5/) copied, changed only where marked "prompt 08": the driver is scripts/run_08.py; the prompt recorded
in the registry is "08"; the detached sh and the run's recorded cwd are the worktree. The earlier text follows.

levin-phase-floor prompt 07d, refs7: 07d Part A's scripts/launch_07d.py (a record; copied unchanged into
scripts/from_07d_measurement/) copied under a new name, launch_refs7.py, since this directory's launch_07d.py is 07d's
census launcher (the census harness, copied byte for byte); its code is unchanged (marked "refs7" here only). The
driver is scripts/run_07d.py, byte-identical to Part A's; ROOT is var/levin-phase-floor-07d/refs7; the slug, given on
the command line, is ``refs7``. 07d Part A's text follows.

levin-phase-floor prompt 07d Part A: 07c Part A's scripts/launch_07c.py (a record) copied, changed only where marked
"prompt 07d": the prompt recorded in the registry is "07d", and the driver is scripts/run_07d.py, byte-identical to 07c Part
A's run_06j.py v2 (renamed so as not to replace the census harness's run_06j.py, copied beside it). ROOT is
var/levin-phase-floor-07d/measurement. 07c Part A's text follows.

levin-phase-floor prompt 07c Part A: 07b Part A's scripts/launch_07b.py (a record) copied, changed only where marked
"prompt 07c": the prompt recorded in the registry is "07c", and ROOT is this records directory (var/levin-phase-floor-07c/
measurement), the driver its scripts/run_06j.py (byte-identical to 07b's). 07b Part A's text follows.

levin-phase-floor prompt 07b Part A: launch one plan as a registered, detached run (runregistrykit; campaign
levin-phase-floor, prompt 07b), driven by 07a's run_06j.py (copied unchanged), as 07a's launch_07a.py did. New in 07b,
after launch_07a.py (a record). The plan is a JSON file already written in state/ (by plan_07b.py), named on the command
line with its slug, purpose and scope; the launcher refuses a plan file it did not find, and a slug with a run already
recorded under that plan. The driver runs every job with cwd var/levin-phase-floor-07b/measurement (run_06j.py's ROOT)
and the job's own PYTHONPATH, each script by its absolute path (no ``python -m``).

Usage: python -B launch_07b.py SLUG PLAN_JSON PURPOSE_TXT SCOPE_TXT
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import runregistrykit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # prompt 09: var/levin-phase-floor-09/measurement  # prompt 08 Part D: var/levin-phase-floor-08/factfinding (refs8: HERE.parent)
CWD = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80")  # prompt 09: 09's worktree (Part D: -lpf08-5034f45)  # prompt 08 Part D: this worktree; refs8:   # refs8 (08 Part A: -lpf08-b97e619)  # prompt 08: the worktree
PYTHON = "/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python"
SCRIPT = HERE / "run_d.py"  # prompt 08 Part D; refs8: "run_refs8.py"  # refs8  # prompt 08
HEARTBEAT_MEANS = ("Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at each "
                   "command's start and end, and every 60 s by a thread of the driver while its process lives.")


def main():
    slug, plan_p, purpose_p, scope_p = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]), Path(sys.argv[4])
    plan = json.loads(plan_p.read_text())
    if plan.get("label") != slug:
        raise SystemExit("the plan's label is not the slug")
    n = sum(len(st["jobs"]) for st in plan["stages"])
    purpose = purpose_p.read_text().strip()
    scope = scope_p.read_text().strip()
    argv = [PYTHON, "-B", str(SCRIPT), "--run-dir", "<run dir>", "--plan", str(plan_p)]
    run = runregistrykit.begin(
        campaign="levin-phase-floor", prompt="09", slug=slug,  # prompt 09: prompt "09" (Part D: "08")
        purpose=purpose, argv=argv, cwd=str(CWD),  # prompt 08
        script=str(SCRIPT), unit="commands", expected_units=n, checkpoint=True, results=None, scope=scope,
        heartbeat_means=HEARTBEAT_MEANS)  # prompt 07c: prompt "07c"; prompt 07d: prompt "07d"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    stdout = open(run.stdout_path, "ab")
    stderr = open(run.stderr_path, "ab")
    command = " ".join(shlex.quote(a) for a in [PYTHON, "-B", str(SCRIPT), "--run-dir", run.path, "--plan", str(plan_p)]) + "; exit $?"
    child = subprocess.Popen(["nohup", "sh", "-c", command], cwd=str(CWD),  # prompt 08
                              env=env, stdin=subprocess.DEVNULL,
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
    sys.exit(0)
