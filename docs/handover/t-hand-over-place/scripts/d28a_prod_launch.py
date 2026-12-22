"""
handover prompt 28a, Part A (§1.5): launch the registered run place-prod, detached. The successor
of prompt 28's launcher (`docs/handover/t-stop-depth/scripts/d28_prod_launch.py`, a record, not
edited), changed only in its names, its purpose, its estimate and its working directory.

    ./venv/bin/python -B var/handover-28a/scripts/d28a_prod_launch.py    (from the checkout's root)

1. Refuses unless `state/terms.md` exists (prompt 28a §2.4: terms fixed before the launch).
2. `runregistrykit.begin` writes the manifest and status (campaign handover, prompt 28a, slug
   place-prod) before anything runs, with `script=` the driver `d28a_prod_driver.py`, so that the
   registry stamps its SHA-256 on every checkpoint record. The purpose states the time estimate
   and how it was formed (`ESTIMATE`).
3. The driver runs under `nohup sh -c '<driver>; exit $?'`: two commands, so that `sh` does not
   exec the driver but stays its parent and reaps it if it is killed (CLAUDE.md, run registry
   rule 5). It starts in a new session (`start_new_session=True`), stdin from /dev/null, stdout
   and stderr appended to the run directory's `stdout.log` and `stderr.log`, with `-B`,
   `PYTHONDONTWRITEBYTECODE=1` and no `PYTHONPATH`, and its working directory `var/handover-28a`.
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

import d28a_common as C  # noqa: E402

WORKDIR = HERE.parent
STATE = WORKDIR / "state"
DRIVER = HERE / "d28a_prod_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

EXPECTED = 100

ESTIMATE = (
    "estimate about 1.9 h of wall time at two cells at once (about 13,700 s of cell time), high "
    "case about 5.7 h: formed from off-list cells timed at the dispatch SHA on this host, two at "
    "once, as driver wall or cell wall (LambdaCDM 2e6 26 s; QCD 2e5 139 s, 3e7 205 s, 2.5e8 "
    "602 s), each against prompt 28's driver wall at the nearest of production's k (LambdaCDM "
    "x3.3; QCD x7.0, x6.6, x8.5), applied to prompt 28's 100 recorded cell walls piecewise in "
    "log k (LambdaCDM about 1,350 s, QCD about 12,300 s); the largest cell about 670 s, inside "
    "the 1 h budget; the high case is three times that; see var/handover-28a/state/terms.md "
    "section D"
)

PURPOSE = (
    "handover prompt 28a, Part A (section 1), on the Mac Studio (Python 3.13.16) in the main "
    "checkout on the dispatch SHA 28a39abce: where T's hand-over belongs. For LambdaCDM and QCD at "
    "production's 50 k (p2_backgrounds.K_INV_MPC): the exact phase's domain top at TOP_EFOLDS "
    "2, 1 and 0 (set in the cell's process only; solve or reason, K's own error and 2 theta "
    "admixture against depth, Radau's steps, the change below z_e2), and at every candidate point "
    "-- every extremum of the numerical T from the highest top that solves down to z_e4, and the "
    "fixed depths N = 0, 0.25, ..., 3.5 below it -- prompt 28's readings (a) f's spline, (b) the "
    "numerical T and its consumer, (c) the representation at every top that covers the point, "
    "with (c)'s split into ln M, (1+z) dlnM/dz, phi and omega against the representation "
    "evaluated directly, and (a), (b) again on production's grid refined by two near the switch "
    "node; with prompt 28's points at top 2 compared bit for bit with its records. Three "
    "numerical levels (prod 1e-13/3e-11, tight 1e-15/3e-13, tightest 1e-16/3e-14). 100 cells, "
    "each a child process, at most 2 at once, 1 h wall-clock budget per cell (over budget = not "
    "reached); Ray-free, no datastore, no lock; " + ESTIMATE
)
SCOPE = (
    "100 cells = 2 models x 50 k of d28a_prod.py (imports prompt 28's d28_prod.py and "
    "docs/handover/collocation-domain/scripts/p2_backgrounds.py, unedited, hash-checked); no "
    "store, no Ray, no lock; records in this run directory only; terms fixed in "
    "var/handover-28a/state/terms.md before this manifest"
)
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at "
    "each cell's record, and every 60 s by a thread of the driver while its process lives. A "
    "cell's checkpoint record means it ended: ok, stop raised, not reached (killed over its 1 h "
    "budget) or raised."
)


def preconditions():
    if not (STATE / "terms.md").is_file():
        raise SystemExit("d28a_prod_launch: not launched: state/terms.md is missing")


def main():
    preconditions()
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28a",
        slug="place-prod",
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
