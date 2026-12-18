"""
handover prompt 25, Part B: launch the registered run, detached. The successor of B2's
`docs/handover/b2/scripts/b2_launch.py` (a record, not edited).

    ./venv/bin/python -B var/handover-25/scripts/r25_launch.py    (from the worktree's root)

1. Refuses unless `state/terms.md` exists and every check of section 2.4 has its `HOLDS` (or, for
   the recording-only control, its output) in `state/`.
2. `runregistrykit.begin` writes the manifest and status (campaign handover, prompt 25, slug
   residue) before anything runs, with `script=` the driver `r25_driver.py`, so that the
   registry stamps its SHA-256 on every checkpoint record. A run launched from a git worktree is
   recorded in the main checkout's `var/runs/`. The purpose states the time estimate and how it
   was formed (`ESTIMATE`).
3. The driver runs under `nohup sh -c '<driver>; exit $?'`: two commands, so that `sh` does not
   exec the driver but stays its parent and reaps it if it is killed (CLAUDE.md, run registry
   rule 5). It starts in a new session (`start_new_session=True`), stdin from /dev/null, stdout
   and stderr appended to the run directory's `stdout.log` and `stderr.log`, with `-B`,
   `PYTHONDONTWRITEBYTECODE=1` and no `PYTHONPATH` (`r25_cells` finds the repository itself), and
   its working directory `var/handover-25`.
4. The `sh` pid is recorded with `Run.heartbeat(pid=...)` at once; the driver replaces it with its
   own pid as its first act.

The launcher then exits; it does not wait on the child. No Ray, no datastore, no lock.
"""

import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKDIR = HERE.parent
STATE = WORKDIR / "state"
DRIVER = HERE / "r25_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

CHECKS = (
    "construction",
    "completeness",
    "determinism",
    "transparency",
    "controls",
    "stationary",
)

ESTIMATE = (
    "estimate about 0.7 h of wall time at two cells at once (about 4,900 s of cell time), "
    "high case about 4 h: formed from B2's R at the dispatch SHA (together 980 in 19.5 s and "
    "1e8 in 56.8 s of integral time, so cost ~ x_resp^0.093) applied to this harness's 13 "
    "objects off the ladder at together 300 (153.7 s of cell wall in all); the high case "
    "prices every cell at the 1e7 and 1e8 rungs at 07c's R|together|1e8 (480 s); see "
    "var/handover-25/state/estimate.md"
)

PURPOSE = (
    "handover prompt 25, Part B, on the laptop (Python 3.13.16) in the worktree "
    "SecondaryGWKit-handover-25 at 4b4fdc51c (Part A landed, on the dispatch SHA fa91dc6a8): B2's "
    "attribution of the seam's residue re-taken on Part A's fixture, whose realistic T rows are "
    "production's TkWKBIntegration rows and whose G is GkWKBIntegration's where production would "
    "build one. A2's ladder (together 980-1e8, T-first 980-1e7, q-smooth 980-1e7; b = 0) in 13 "
    "objects built through test_quadsource_integral.Case: E (exact flavour), R (Part A's "
    "construction, production's seam), E' (R's geometry, exact ingredients) and the add-one and "
    "remove-one hybrids of five terms (f the source spline, Tnum the numeric T, Tphase T's phase "
    "and omega, Tamp T's M and dlnM_dz, G the Green's function's phase and amplitude). 208 cells, "
    "each a child process, at most 2 at once, 1 h wall-clock budget per cell (over budget = not "
    "reached); Ray-free, no datastore, no lock; " + ESTIMATE
)
SCOPE = (
    "208 cells = 16 rungs x 13 objects of r25_cells.py (imports docs/handover/b2/scripts/"
    "b2_cells.py 0a8ae0eb and docs/handover/realistic_large_x.py, unedited); REF_ATOL 1e-45, "
    "REF_RTOL 1e-12; no store, no Ray, no lock; records in this run directory only; terms fixed "
    "in var/handover-25/state/terms.md before this manifest"
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each cell's record, and every 60 s by a thread of the driver while its process lives. A "
    "cell's checkpoint record means it ended: ok, not reached (killed over its 1 h budget), raised "
    "or skipped."
)


def sha256(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def preconditions():
    missing = []
    if not (STATE / "terms.md").is_file():
        missing.append("state/terms.md")
    for name in CHECKS:
        path = STATE / f"check_{name}.txt"
        if not path.is_file():
            missing.append(str(path))
        elif "HOLDS" not in path.read_text().splitlines()[-1]:
            missing.append(f"{path} does not end HOLDS")
    if not (STATE / "control_b2r.txt").is_file():
        missing.append("state/control_b2r.txt")
    if missing:
        raise SystemExit("r25_launch: not launched: " + "; ".join(missing))


def main():
    preconditions()
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="25",
        slug="residue",
        purpose=PURPOSE,
        argv=child_argv,
        cwd=str(WORKDIR),
        script=str(DRIVER),
        unit="cells",
        expected_units=208,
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
            for a in [str(PYTHON), "-B", str(DRIVER), "--run-dir", run.path]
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
    print(f"checkpoint  {run.checkpoint_path}")
    print("expected    208 cells")
    print(f"driver      {DRIVER} sha256 {sha256(DRIVER)}")
    print(f"sh pid      {child.pid} (nohup execs sh; sh runs the driver as its child)")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
