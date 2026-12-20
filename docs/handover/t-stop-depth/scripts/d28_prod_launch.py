"""
handover prompt 28, Part A (§1.5): launch the registered run depth-prod, detached. Modelled on
prompt 25's `r25_launch.py` (a record, not edited).

    ./venv/bin/python -B var/handover-28/scripts/d28_prod_launch.py    (from the worktree's root)

1. Refuses unless `state/terms.md` exists (the orchestrator's rule: terms fixed before the launch).
2. `runregistrykit.begin` writes the manifest and status (campaign handover, prompt 28, slug
   depth-prod) before anything runs, with `script=` the driver `d28_prod_driver.py`, so that the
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
DRIVER = HERE / "d28_prod_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

EXPECTED = 100

ESTIMATE = (
    "estimate about 0.3 h of wall time at two cells at once (about 2,100 s of cell time), high "
    "case about 1 h: formed from off-list cells timed through this driver and the cell script "
    "at the dispatch SHA, two at once (LambdaCDM 2e6 in 8 s of driver wall; QCD 2e5, 3e7 and "
    "2.5e8 in 20, 31 and 71 s), applied to the 50 k of each model piecewise in log k "
    "(LambdaCDM about 400-600 s, QCD about 1,600 s); the high case is three times that; see "
    "var/handover-28/state/terms.md section C"
)

PURPOSE = (
    "handover prompt 28, Part A (section 1), on the laptop (Python 3.13.16) in the worktree "
    "SecondaryGWKit-handover-28 on the dispatch SHA f88fc000d: the hand-over's depth on "
    "production's own transfer function, after the phase repair. For LambdaCDM and QCD at "
    "production's 50 k (p2_backgrounds.K_INV_MPC), every candidate stop -- the maxima and minima "
    "of the numerical T between z_e2 and z_e4, today's stop among them -- read on four things: "
    "(a) the source spline f on q = r = k, (b) the numerical T's own error and the consumer's T "
    "and dT/dz, (c) the Liouville-Green representation from that stop (TkWKBIntegration and "
    "Tk_WKB_payload given section 0.1's exit-time object, z_exit_subh_e3 = max(z_e3, z_init) by "
    "the user's decision), K's admixture and the collocation spread, (d) the bridge's radians "
    "per interval. Three numerical levels (prod 1e-13/3e-11, tight 1e-15/3e-13, tightest "
    "1e-16/3e-14). 100 cells, each a child process, at most 2 at once, 1 h wall-clock budget per "
    "cell (over budget = not reached); Ray-free, no datastore, no lock; " + ESTIMATE
)
SCOPE = (
    "100 cells = 2 models x 50 k of d28_prod.py (imports docs/handover/collocation-domain/"
    "scripts/p2_backgrounds.py, unedited); no store, no Ray, no lock; records in this run "
    "directory only; terms fixed in var/handover-28/state/terms.md before this manifest"
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each cell's record, and every 60 s by a thread of the driver while its process lives. A "
    "cell's checkpoint record means it ended: ok, stop raised, not reached (killed over its 1 h "
    "budget) or raised."
)


def preconditions():
    if not (STATE / "terms.md").is_file():
        raise SystemExit("d28_prod_launch: not launched: state/terms.md is missing")


def main():
    preconditions()
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28",
        slug="depth-prod",
        purpose=PURPOSE,
        argv=child_argv,
        cwd=str(WORKDIR),
        script=str(DRIVER),
        unit="cells",
        expected_units=EXPECTED,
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
    print(f"expected    {EXPECTED} cells")
    print(f"scripts     {C.script_hashes()}")
    print(f"sh pid      {child.pid} (nohup execs sh; sh runs the driver as its child)")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
