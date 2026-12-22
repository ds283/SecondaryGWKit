"""
handover prompt 28a §2.7: launch the references as a registered run, detached (campaign handover,
prompt 28a, slug refs). The successor of prompt 28's `refs_d28_launch.py` (a record, not edited):
the manifest first, then the driver under `nohup sh -c '<driver>; exit $?'` in a new session, the
pid recorded at once. Refuses unless `state/terms.md`, `state/refs_projection.md` and the capture
check at every (b, N) (`state/refs_capture_b<B>_N<N>.json`, made with this build_d28a.py) hold.

    ./venv/bin/python -B var/handover-28a/scripts/refs_d28a_launch.py   (from the checkout's root)

No Ray, no datastore, no lock.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKDIR = HERE.parent
DRIVER = HERE / "refs_d28a_driver.py"
STATE = WORKDIR / "state"
PYTHON = Path(sys.executable)
WORKERS = 2

sys.path.insert(0, str(HERE))

import d28a_common as C  # noqa: E402
import runregistrykit  # noqa: E402
from refs_d28a_driver import POINTS  # noqa: E402

PROJECTION = json.loads((STATE / "refs_projection.json").read_text())["text"]
PURPOSE = (
    "handover prompt 28a section 2.7, on the Mac Studio (Python 3.13.16) in the main checkout at "
    "the dispatch SHA 28a39abce: Filon references (tools/filon_reference, route B, four readings "
    "each: QAWO and FCC at resolutions 1 and 2) for R's four G+-q+-r group calls at together 980, "
    "at N = 0.5 (the shallowest reached) and N = 1.0 (the least median |D|) and b = 0 and 0.2 (16 "
    "calls), to score each call of the registered run handover-28a-place-fixture-20261221T113157 "
    "(whose R cells at those four (b, N) are b=B|N=N|R|together|980) honest, dishonest or between "
    f"by B2-AT-HEAD section 7.2's rule. 64 readings, sequential, {WORKERS} spawned workers each; "
    "Ray-free, no datastore, no lock; " + PROJECTION
)
SCOPE = (
    "64 units = 4 (b, N) x 4 calls x 4 readings at together 980, by refs_d28a_driver.py through "
    "build_d28a.py (Part B's R by d28a_fixture_cell.py with the same in-process stand-ins, "
    "TOP_EFOLDS = 0 and the E bypass included; each G+-q+-r call captured with depth_max 1 and "
    "checked bit for bit against the full cell, and the full cell against Part B's checkpoint: "
    "state/refs_capture_b*_N*.json); edges = the call's own production knots; records in this run "
    "directory only; expectation (every call honest) fixed in var/handover-28a/state/terms.md "
    "section B.3 item 6"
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
    build = C.sha256_of(HERE / "build_d28a.py")
    for b, N in POINTS:
        path = STATE / f"refs_capture_b{b:g}_N{N:g}.json"
        rec = json.loads(path.read_text()) if path.is_file() else {}
        if not rec.get("ok") or rec.get("build_d28a_sha256") != build:
            missing.append(f"{path.name} (absent, not holding, or of another script)")
    if missing:
        raise SystemExit(f"refs_d28a_launch: not launched: {missing} missing")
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
        prompt="28a",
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
