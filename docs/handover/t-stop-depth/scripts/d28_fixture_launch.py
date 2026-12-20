"""
handover prompt 28, Part B (§2.6): launch the registered run depth-fixture, detached. Modelled on
prompt 25's `r25_launch.py` (a record, not edited) and Part A's `d28_prod_launch.py`.

    ./venv/bin/python -B var/handover-28/scripts/d28_fixture_launch.py  (from the worktree's root)

1. Refuses unless `state/terms.md` exists and every check of §2.5 is in `state/`: construction and
   the stationary-point scan holding at every (b, N); completeness, determinism and transparency
   holding at together 980 at N = 2.25 and 4.0, both b; the control's output (recorded; a
   difference there is attributed or reported, not a refusal).
2. `runregistrykit.begin` writes the manifest and status (campaign handover, prompt 28, slug
   depth-fixture) before anything runs, with `script=` the driver `d28_fixture_driver.py`, so that the
   registry stamps its SHA-256 on every checkpoint record. A run launched from a git worktree is
   recorded in the main checkout's `var/runs/`. The purpose states the time estimate and how it
   was formed (`ESTIMATE`).
3. The driver runs under `nohup sh -c '<driver>; exit $?'`: two commands, so that `sh` does not
   exec the driver but stays its parent and reaps it if it is killed (CLAUDE.md, run registry
   rule 5). It starts in a new session (`start_new_session=True`), stdin from /dev/null, stdout
   and stderr appended to the run directory's `stdout.log` and `stderr.log`, with `-B`,
   `PYTHONDONTWRITEBYTECODE=1` and no `PYTHONPATH`, and its working directory `var/handover-28`.
4. The `sh` pid is recorded with `Run.heartbeat(pid=...)` at once; the driver replaces it with its
   own pid as its first act.

The launcher then exits; it does not wait on the child. No Ray, no datastore, no lock.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_common as C  # noqa: E402

WORKDIR = HERE.parent
STATE = WORKDIR / "state"
DRIVER = HERE / "d28_fixture_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

BS = ("0", "0.2")
DEPTHS = ("2.25", "2.5", "2.75", "3", "3.25", "3.5", "3.75", "4")
ENDS = ("2.25", "4")

ESTIMATE = (
    "estimate about 9.7 h of wall time at two cells at once (about 70,000 s of cell time), high "
    "case about 29 h, as var/handover-28/state/terms.md section C forms it: prompt 25's ladder "
    "at N = 3.5, b = 0 (21.9 s a cell over 208 cells) for the 1,100 cells at b = 0, and 1.9 times "
    "that for the 1,100 at b = 0.2 (32 off-ladder cells timed at the dispatch SHA); the high case "
    "is three times that; compared before launch with the cells timed in the section 2.5 checks "
    "(var/handover-28/state/projection_partB.md)"
)

PURPOSE = (
    "handover prompt 28, Part B (section 2), on the laptop (Python 3.13.16) in the worktree "
    "SecondaryGWKit-handover-28 on the dispatch SHA f88fc000d: prompt 25's attribution of the "
    "seam's residue D on its realistic fixture, with T's hand-over depth N in {2.25, 2.5, ..., "
    "4.0} e-folds inside the horizon and b in {0, 0.2}, on prompt 25's 16 rungs (together "
    "980-1e8, T-first 980-1e7, q-smooth 980-1e7). E', R and the five add-one hybrids at every "
    "rung; E and the five remove-one hybrids at together 980 and each shape's top reached rung; "
    "E at every rung at N = 3.5 for the oracles (KT eq. (22) at b = 0, Domenech's target object "
    "at b = 0.2). Section 0.1's exit-time object (z_exit_subh_e3 = max(z_e3, z_init), the user's "
    "decision) through an in-process swap of tk_exact_phase_standin.Exit, allowed by the user. "
    "Each cell a child process, at most 2 at once, 1 h wall-clock budget per cell (over budget = "
    "not reached); Ray-free, no datastore, no lock; " + ESTIMATE
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each cell's record, and every 60 s by a thread of the driver while its process lives. A "
    "cell's checkpoint record means it ended: ok, not reachable (recorded from the construction "
    "check, not run), not reached (killed over its 1 h budget) or raised."
)


def _holds(name):
    path = STATE / f"{name}.json"
    if not path.is_file():
        return f"{path.name} missing"
    if not json.loads(path.read_text()).get("ok"):
        return f"{path.name} does not hold"
    return None


def preconditions():
    missing = []
    if not (STATE / "terms.md").is_file():
        missing.append("state/terms.md")
    for b in BS:
        for N in DEPTHS:
            for check in ("construction", "stationary"):
                missing.append(_holds(f"check_{check}_b{b}_N{N}"))
        for N in ENDS:
            for check in ("completeness", "determinism", "transparency"):
                missing.append(_holds(f"check_{check}_b{b}_N{N}"))
    if not (STATE / "check_control.json").is_file():
        missing.append("check_control.json missing")
    missing = [m for m in missing if m]
    if missing:
        raise SystemExit("d28_fixture_launch: not launched: " + "; ".join(missing))


def main():
    preconditions()
    import d28_fixture_driver as FD

    units = FD.plan()
    expected = len(units)
    to_run = sum(not u["not_reachable"] for u in units)
    scope = (
        f"{expected} units ({to_run} cells run, {expected - to_run} not reachable) of "
        "d28_cells.py (imports docs/handover/residue-25/scripts/r25_cells.py b280e560, "
        "docs/handover/b2/scripts/b2_cells.py and docs/handover/realistic_large_x.py, unedited); "
        "REF_ATOL 1e-45, REF_RTOL 1e-12; no store, no Ray, no lock; records in this run directory "
        "only; terms fixed in var/handover-28/state/terms.md before this manifest"
    )
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28",
        slug="depth-fixture",
        purpose=PURPOSE,
        argv=child_argv,
        cwd=str(WORKDIR),
        script=str(DRIVER),
        unit="cells",
        expected_units=expected,
        checkpoint=True,
        results=None,
        scope=scope,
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
            for a in [str(PYTHON), "-B", str(DRIVER), "--run-dir", str(run.path)]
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
    print(f"expected    {expected} units ({to_run} cells run)")
    print(f"depends     {FD.depend_hashes()}")
    print(f"sh pid      {child.pid} (nohup execs sh; sh runs the driver as its child)")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
