"""
handover prompt 28 §2.7: launch the references as a registered run, detached (campaign handover,
prompt 28, slug refs). The successor of prompt 25's `refs_launch.py` (a record, not edited): as
there, `runregistrykit.begin` writes the manifest first (with `script=` the driver
`refs_d28_driver.py`), then the driver runs under `nohup sh -c '<driver>; exit $?'` in a new
session, stdin /dev/null, stdout and stderr appended to the run directory, no PYTHONPATH, and the
`sh` pid is recorded at once; the driver replaces it with its own. The launcher does not wait.
Refuses unless `state/terms.md` and `state/refs_projection.md` exist.

    ./venv/bin/python -B var/handover-28/scripts/refs_d28_launch.py    (from the worktree's root)

No Ray, no datastore, no lock.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKDIR = HERE.parent
DRIVER = HERE / "refs_d28_driver.py"
STATE = WORKDIR / "state"
PYTHON = Path(sys.executable)
WORKERS = 6

import runregistrykit  # noqa: E402

PROJECTION = (
    "projection about 53 min (range 40-100 min): one call timed at the dispatch SHA on the "
    "laptop (b = 0.2, N = 2.25, together 980, G+q+r, 1,267 edges; route B, 6 workers, its four "
    "readings 246 s), scaled by edges to the 16 calls (16,520 edges): 3,207 s; terms.md section "
    "C's figure was 3,070 s; see var/handover-28/state/refs_projection.md"
)
PURPOSE = (
    "handover prompt 28 section 2.7, on the laptop (Python 3.13.16) in the worktree "
    "SecondaryGWKit-handover-28 at the dispatch SHA f88fc000d: Filon references "
    "(tools/filon_reference, route B, four readings each: QAWO and FCC at resolutions 1 and 2) "
    "for R's four G+-q+-r group calls at together 980, at N = 2.25 and 4.0 and b = 0 and 0.2 "
    "(16 calls), to score each call of the registered run "
    "handover-28-depth-fixture-20261219T083139 (whose R cells at those four (b, N) are "
    "b=B|N=N|R|together|980) honest, dishonest or between by B2-AT-HEAD section 7.2's rule. 64 "
    f"readings, sequential, {WORKERS} spawned workers each; Ray-free, no datastore, no lock; "
    + PROJECTION
)
SCOPE = (
    "64 units = 4 (b, N) x 4 calls x 4 readings at together 980, by refs_d28_driver.py through "
    "build_d28.py (d28_cells.py's R with its in-process exit-time swap, each G+-q+-r call "
    "captured with depth_max 1; edges = the call's own production knots, identical to "
    "B2-AT-HEAD's tolerant_edges on all 16); records in this run directory only; expectation "
    "(every referenced call honest) fixed in var/handover-28/state/terms.md section B.3 item 5"
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each reading's start and record, and every 60 s by a thread of the driver while it lives. A "
    "checkpoint record means that reading was taken."
)


def main():
    missing = [
        n for n in ("terms.md", "refs_projection.md") if not (STATE / n).is_file()
    ]
    if missing:
        raise SystemExit(f"refs_d28_launch: not launched: {missing} missing")
    child_argv = [
        str(PYTHON),
        "-B",
        str(DRIVER),
        "--run-dir",
        "<run dir>",
        "--workers",
        str(WORKERS),
    ]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28",
        slug="refs",
        purpose=PURPOSE,
        argv=child_argv,
        cwd=str(WORKDIR),
        script=str(DRIVER),
        unit="readings",
        expected_units=64,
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
                str(run.path),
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
