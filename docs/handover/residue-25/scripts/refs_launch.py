"""
handover prompt 25 section 2.6: launch the references as a registered run, detached (campaign
handover, prompt 25, slug refs). As `r25_launch.py`: `runregistrykit.begin` writes the manifest
first (with `script=` the driver `refs_driver.py`), then the driver runs under
`nohup sh -c '<driver>; exit $?'` in a new session, stdin /dev/null, stdout and stderr appended to
the run directory, no PYTHONPATH, and the `sh` pid is recorded at once; the driver replaces it with
its own. The launcher does not wait.

    ./venv/bin/python -B var/handover-25/scripts/refs_launch.py    (from the worktree's root)

No Ray, no datastore, no lock.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKDIR = HERE.parent
DRIVER = HERE / "refs_driver.py"
PYTHON = Path(sys.executable)
WORKERS = 6

import runregistrykit  # noqa: E402

PROJECTION = (
    "projection about 55 min (range 45-90 min): B2-AT-HEAD's same 16 readings at together 1e8 "
    "on the laptop, 6 workers, took 2,606 s (43 min) for calls of 3,978 edges each; the new R's "
    "1e8 calls have the same span and 3,978 edges, and its 980 calls 973, so about 0.25 of that "
    "(11 min); the range allows for load. See var/handover-25/state/refs_projection.md"
)
PURPOSE = (
    "handover prompt 25 section 2.6, on the laptop (Python 3.13.16) in the worktree "
    "SecondaryGWKit-handover-25 at 4b4fdc51c: Filon references (tools/filon_reference, route B, "
    "four readings each: QAWO and FCC at resolutions 1 and 2) for the four G+-q+-r group calls of "
    "the new R (Part A's fixture, r25_cells.py) at together 980 (z 6.0696-294.106, sub-interval 2) "
    "and together 1e8 (z 6.0696-3.01122e7), to score each call of the registered run "
    "handover-25-residue-20261218T094448 honest, dishonest or between by B2-AT-HEAD section 7.2's "
    f"rule. 32 readings, sequential, {WORKERS} spawned workers each; Ray-free, no datastore, no "
    "lock; " + PROJECTION
)
SCOPE = (
    "32 units = 2 rungs x 4 calls x 4 readings, by refs_driver.py through build_r25.py "
    "(r25_cells.py's R, each G+-q+-r call captured with depth_max 1; edges = the call's own "
    "production knots, identical to B2-AT-HEAD's tolerant_edges); records in this run directory "
    "only; expectation (every referenced call honest) fixed in var/handover-25/state/terms.md"
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each reading's start and record, and every 60 s by a thread of the driver while it lives. A "
    "checkpoint record means that reading was taken."
)


def main():
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="25",
        slug="refs",
        purpose=PURPOSE,
        argv=child_argv,
        cwd=str(WORKDIR),
        script=str(DRIVER),
        unit="readings",
        expected_units=32,
        checkpoint=True,
        results=None,
        scope=SCOPE,
        heartbeat_means=HEARTBEAT_MEANS,
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    stdout = open(run.stdout_path, "ab")
    stderr = open(run.stderr_path, "ab")
    command = (
        " ".join(
            shlex.quote(a)
            for a in [
                str(PYTHON),
                "-B",
                str(DRIVER),
                "--run-dir",
                run.path,
                "--workers",
                str(WORKERS),
            ]
        )
        + "; exit $?"
    )
    child = subprocess.Popen(
        ["nohup", "sh", "-c", command],
        cwd=str(WORKDIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
        close_fds=True,
    )
    stdout.close()
    stderr.close()
    run.heartbeat(pid=child.pid, stage="launched (detached sh started)")
    print(f"run id      {run.id}")
    print(f"run dir     {run.path}")
    print(f"manifest    {run.manifest_path}")
    print(f"sh pid      {child.pid}")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
