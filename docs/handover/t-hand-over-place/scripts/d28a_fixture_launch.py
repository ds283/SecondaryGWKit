"""
handover prompt 28a, Part B (§2.6): launch the registered run place-fixture, detached. The
successor of prompt 28's launcher (`docs/handover/t-stop-depth/scripts/d28_fixture_launch.py`, a
record, not edited), changed only in its names, its preconditions, its purpose, its estimate and
its working directory.

    ./venv/bin/python -B var/handover-28a/scripts/d28a_fixture_launch.py  (from the checkout's root)

1. Refuses unless `state/terms.md` exists and every check of §2.5 is in `state/` and holds: at every
   (b, N) the top decision (`top_b<B>_N<N>_bypass.json`) and, at that top, construction, the
   stationary-point scan, completeness, determinism and transparency, all made with the fifth
   stand-in active (the `_bypass` files); and at each b the control
   (`check_control_b<B>_bypass.json`) with every top-2 cell bit-identical to prompt 28's checkpoint.
2. `runregistrykit.begin` writes the manifest and status (campaign handover, prompt 28a, slug
   place-fixture) before anything runs, with `script=` the driver `d28a_fixture_driver.py`, so
   that the registry stamps its SHA-256 on every checkpoint record. The purpose states the time
   estimate and how it was formed (`ESTIMATE`).
3. The driver runs under `nohup sh -c '<driver>; exit $?'`: two commands, so that `sh` does not
   exec the driver but stays its parent and reaps it if it is killed (CLAUDE.md, run registry
   rule 5). It starts in a new session (`start_new_session=True`), stdin from /dev/null, stdout
   and stderr appended to the run directory's `stdout.log` and `stderr.log`, with `-B`,
   `PYTHONDONTWRITEBYTECODE=1` and no `PYTHONPATH`, and its working directory `var/handover-28a`.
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

import d28a_common as C  # noqa: E402

WORKDIR = HERE.parent
STATE = WORKDIR / "state"
DRIVER = HERE / "d28a_fixture_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

BS = ("0", "0.2")
DEPTHS = ("0.5", "0.75", "1", "1.25", "1.5", "1.75", "2", "2.25", "3.5")
CHECKS = ("construction", "stationary", "completeness", "determinism", "transparency")
#: the §2.5 checks made with the fifth stand-in active (d28a_checks.SUFFIX)
SUFFIX = "_bypass"

ESTIMATE = (
    "estimate about 11.1 h of wall time at two cells at once (about 79,600 s of cell time), high "
    "case about 33 h: prompt 28's per-(b, N) cell time at N = 2.25 (3,412 s at b = 0, 4,466 s at "
    "b = 0.2) and at 3.5 (2,990 s, 4,665 s), scaled per depth by R's cost at together 980 in "
    "the section 2.5 checks against prompt 28's (b = 0: x1.40 at N = 1.0, x1.25 at 1.25; b = 0.2: "
    "x1.35 at 1.25), and at N = 0.5 and 0.75 from R at together 300 off the ladder (x1.44-1.66), "
    "with the R-like cells taken as half of each (b, N); E, E' and the add-one hybrids do not "
    "change with N; the high case is three times that; see var/handover-28a/state/terms.md "
    "section D and the log"
)

PURPOSE = (
    "handover prompt 28a, Part B (section 2), on the Mac Studio (Python 3.13.16) in the main "
    "checkout on the dispatch SHA 28a39abce: D against T's hand-over depth on prompt 25's "
    "realistic fixture, shallower than prompt 28, with N in {0.5, 0.75, 1.0, 1.25, 1.5, 1.75, "
    "2.0, 2.25, 3.5} e-folds inside the horizon and b in {0, 0.2}, on prompt 25's 16 rungs "
    "(together 980-1e8, T-first 980-1e7, q-smooth 980-1e7). The exact phase's domain top at "
    "TOP_EFOLDS = 0 for both sectors (set in each cell's process only), G's exit object "
    "answering depth 0 (the user's decision of 2026-12-21), the exact phase's solves recorded by "
    "sector (failing_sector), and the fifth stand-in: the fixture's exact case E built with "
    "test_quadsource_integral.exact_Tk_inputs' unused output replaced by sentinels, so that E "
    "exists below the turning point (the user's decision (B') of 2026-12-21). E', R and the five "
    "add-one hybrids at every rung; E and the five remove-one hybrids at together 980 and each "
    "shape's top reached rung; E at every rung at N = 3.5 for the oracles. Each cell a child "
    "process, at most 2 at once, 1 h wall-clock budget per cell (over budget = not reached); "
    "Ray-free, no datastore, no lock; " + ESTIMATE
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
            top = None
            path = STATE / f"top_b{b}_N{N}{SUFFIX}.json"
            if not path.is_file():
                missing.append(f"{path.name} missing")
            else:
                data = json.loads(path.read_text())
                top = data.get("top") if data.get("ok") else None
                if top is None:
                    missing.append(f"{path.name}: the checks do not hold")
            if top is not None:
                for check in CHECKS:
                    missing.append(_holds(f"check_{check}_b{b}_N{N}_top{top}{SUFFIX}"))
        missing.append(_holds(f"check_control_b{b}{SUFFIX}"))
    missing = [m for m in missing if m]
    if missing:
        raise SystemExit("d28a_fixture_launch: not launched: " + "; ".join(missing))


def main():
    preconditions()
    import d28a_fixture_driver as FD

    units = FD.plan()
    expected = len(units)
    to_run = sum(not u["not_reachable"] for u in units)
    scope = (
        f"{expected} units ({to_run} cells run, {expected - to_run} not reachable) of "
        "d28a_fixture_cell.py (imports d28a_cells.py, prompt 28's d28_cells.py, and through it "
        "docs/handover/residue-25/scripts/r25_cells.py b280e560, docs/handover/b2/scripts/"
        "b2_cells.py and docs/handover/realistic_large_x.py, unedited); REF_ATOL 1e-45, REF_RTOL "
        "1e-12; no store, no Ray, no lock; records in this run directory only; terms fixed in "
        "var/handover-28a/state/terms.md before Part A's manifest"
    )
    child_argv = [str(PYTHON), "-B", str(DRIVER), "--run-dir", "<run dir>"]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28a",
        slug="place-fixture",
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
