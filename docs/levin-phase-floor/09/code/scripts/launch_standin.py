"""
levin-phase-floor 09 Part B: run standin_hex.py as a registered, detached run (runregistrykit; campaign
levin-phase-floor, prompt 09), as the campaign's README section 5 rule 7 asks of anything that may exceed about ten
minutes. The "before" run of standin_hex.py, on the tree at the dispatch SHA, took 10,722 s on a loaded laptop and
was not registered (logs/09-row-bound-and-row-converged.md, Part B); the "after" run is launched by this.

The launcher calls runregistrykit.begin, starts `nohup sh -c "<python> -B launch_standin.py --drive ..."` detached
with stdout and stderr in the run directory, records the sh's pid, and exits. The driver (the same file, --drive)
records its own pid, refreshes the heartbeat every 60 s from a thread, runs standin_hex.run(OUT) in its own process,
and finishes the run "done" (exit 0) or "failed".

Run from the repository root:

    ./venv/bin/python -B docs/levin-phase-floor/09/code/scripts/launch_standin.py SLUG OUT.json
"""

import argparse
import os
import shlex
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import runregistrykit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PYTHON = str(REPO / "venv" / "bin" / "python")
HEARTBEAT_MEANS = (
    "Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, and every 60 s by a "
    "thread of the driver while its process lives."
)


def launch(slug: str, out: Path) -> None:
    out = out.resolve()
    argv = [
        PYTHON,
        "-B",
        str(Path(__file__).resolve()),
        "--drive",
        "<run dir>",
        str(out),
    ]
    run = runregistrykit.begin(
        campaign="levin-phase-floor",
        prompt="09",
        slug=slug,
        purpose=(
            "levin-phase-floor prompt 09 Part B, section 8.2 item 5: evaluate_QuadSource_integral on the 99 "
            "stand-ins of the existing QuadSourceIntegral tests, on the tree with Part B's change, every output "
            "written by float.hex, to be compared with the run on the dispatch SHA. No Ray, no store."
        ),
        argv=argv,
        cwd=str(REPO),
        script=str(HERE / "standin_hex.py"),
        results=None,
        scope=f"writes {out} only",
        heartbeat_means=HEARTBEAT_MEANS,
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = (
        " ".join(
            shlex.quote(a)
            for a in [
                PYTHON,
                "-B",
                str(Path(__file__).resolve()),
                "--drive",
                str(run.path),
                str(out),
            ]
        )
        + "; exit $?"
    )
    stdout = open(run.stdout_path, "ab")
    stderr = open(run.stderr_path, "ab")
    child = subprocess.Popen(
        ["nohup", "sh", "-c", command],
        cwd=str(REPO),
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
    print(f"run id   {run.id}")
    print(f"run dir  {run.path}")
    print(f"sh pid   {child.pid}")
    print(f"command  {command}")


def drive(run_dir: str, out: Path) -> int:
    run = runregistrykit.Run(run_dir)
    run.heartbeat(pid=os.getpid(), stage="started")
    stop = threading.Event()

    def beat():
        while not stop.wait(60.0):
            run.heartbeat(stage="running")

    threading.Thread(target=beat, daemon=True).start()
    sys.path.insert(0, str(HERE))
    try:
        import standin_hex

        code = standin_hex.run(out)
    except BaseException:
        traceback.print_exc()
        stop.set()
        run.finish("failed", exit_code=1)
        return 1
    stop.set()
    run.finish("done" if code == 0 else "failed", exit_code=code)
    return code


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", nargs=2, metavar=("RUN_DIR", "OUT"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.drive:
        return drive(a.drive[0], Path(a.drive[1]))
    if len(a.args) != 2:
        parser.error("SLUG OUT")
    launch(a.args[0], Path(a.args[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
