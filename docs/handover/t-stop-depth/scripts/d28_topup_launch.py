"""
handover prompt 28, Part B: launch the registered top-up run depth-fixture-topup, detached. A copy
of `d28_fixture_launch.py` (not edited), changed to start `d28_topup_driver.py` on the ten cells
`CELLS` that `handover-28-depth-fixture-20261219T083139` recorded `not reached`. The laptop slept
from 2026-12-19 09:57:43 to about 15:30 and froze those cells while their wall-clock budget ran;
the user chose to re-run exactly those ten. The preconditions, the detached launch and the
heartbeat are the original launcher's.

    ./venv/bin/python -B var/handover-28/scripts/d28_topup_launch.py  (from the worktree's root)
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
DRIVER = HERE / "d28_topup_driver.py"
PYTHON = Path(sys.executable)

import runregistrykit  # noqa: E402

BS = ("0", "0.2")
DEPTHS = ("2.25", "2.5", "2.75", "3", "3.25", "3.5", "3.75", "4")
ENDS = ("2.25", "4")

ORIGINAL = "handover-28-depth-fixture-20261219T083139"
CELLS = ",".join(
    f"0:3:together:{x}:{obj}"
    for x, obj in (
        ("10000", "Ep+G"),
        ("100000", "Ep"),
        ("100000", "R"),
        ("100000", "Ep+f"),
        ("100000", "Ep+Tnum"),
        ("100000", "Ep+Tphase"),
        ("100000", "Ep+G"),
        ("1e+06", "Ep"),
        ("1e+06", "R"),
        ("1e+06", "Ep+f"),
    )
)

ESTIMATE = (
    "estimate about 2-3 min of wall time at two cells at once (about 255 s of cell time), high "
    "case about 7 min: the same ten cells at b = 0, together, took 254 s of driver wall at "
    "N = 2.75 and 256 s at N = 3.25 in the original run (each 18-35 s a cell); the high case is "
    "three times that"
)

PURPOSE = (
    "handover prompt 28, Part B, top-up of "
    + ORIGINAL
    + ", on the laptop (Python 3.13.16) in "
    "the worktree SecondaryGWKit-handover-28 on the dispatch SHA f88fc000d: the ten cells that "
    "run recorded not reached (b = 0, N = 3, together: E'+G at 1e4; E', R, E'+f, E'+Tnum, "
    "E'+Tphase and E'+G at 1e5; E', R and E'+f at 1e6), re-run with the same d28_cells.py. They "
    "were frozen while the laptop slept from 2026-12-19 09:57:43 to about 15:30 as their 1 h "
    "wall-clock budget ran; the user chose this re-run. Each cell a child process, at most 2 at "
    "once, 1 h budget per cell (over budget = not reached); Ray-free, no datastore, no lock; "
    + ESTIMATE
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
        raise SystemExit("d28_topup_launch: not launched: " + "; ".join(missing))


def main():
    preconditions()
    import d28_topup_driver as TD

    units = TD.topup_units(CELLS)
    expected = len(units)
    to_run = expected
    scope = (
        f"{expected} cells, each one of {ORIGINAL}'s planned cells, of "
        "d28_cells.py (imports docs/handover/residue-25/scripts/r25_cells.py b280e560, "
        "docs/handover/b2/scripts/b2_cells.py and docs/handover/realistic_large_x.py, unedited); "
        "REF_ATOL 1e-45, REF_RTOL 1e-12; no store, no Ray, no lock; records in this run directory "
        "only; terms fixed in var/handover-28/state/terms.md before this manifest"
    )
    child_argv = [
        str(PYTHON),
        "-B",
        str(DRIVER),
        "--run-dir",
        "<run dir>",
        "--cells",
        CELLS,
    ]
    run = runregistrykit.begin(
        campaign="handover",
        prompt="28",
        slug="depth-fixture-topup",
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
            for a in [
                str(PYTHON),
                "-B",
                str(DRIVER),
                "--run-dir",
                str(run.path),
                "--cells",
                CELLS,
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
    print(f"checkpoint  {run.checkpoint_path}")
    print(f"expected    {expected} units ({to_run} cells run)")
    print(f"depends     {TD.depend_hashes()}")
    print(f"sh pid      {child.pid} (nohup execs sh; sh runs the driver as its child)")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
