"""
handover prompt 29: launch g29_driver.py detached and registered. Manifest first; then
`nohup sh -c '<driver>; exit $?'` in a new session, stdout and stderr into the run directory, the sh pid
recorded at once and replaced by the driver's own.

    ./venv/bin/python -B var/handover-29/scripts/g29_launch.py STAGE --workers N [--resume RUN_ID]

`--resume` names an earlier run of the same stage: its ledger and its cells are read and continued.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import runregistrykit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DRIVER = HERE / "g29_driver.py"
WHERE = "handover prompt 29, on the Mac Studio, main checkout at 9329bfa54: "
STAGES = {
    "q3": dict(
        slug="g-q3", script="g29_q3.py", stamp="g29_q3.py,g29_common.py", models="LambdaCDM,QCD", n=100,
        purpose="Q3: whether G's exact phase solves with its top at 1, 0 and -1 at production's 50 k on "
        "both models, with K's own error and 2 theta admixture against depth and the change below z_e2",
    ),
    "controls": dict(
        slug="g-controls", script="g29_controls.py",
        stamp="g29_controls.py,g29_q2_inputs.py,g29_prod.py,g29_common.py",
        models="Radiation,LambdaCDM,QCD", n=150,
        purpose="section 2.3's controls of Part B's harness: prompt 23's seeded anchors at 100 cells, its Q2 "
        "figures on its 12, and the table of [03-numeric-g-consumer-spline-...] on three models",
    ),
    "prod": dict(
        slug="g-prod", script="g29_prod.py", stamp="g29_prod.py,g29_common.py", models="LambdaCDM,QCD", n=100,
        purpose="Part B: both sides of G's hand-over on production's models, every arrangement and both "
        "storage depths, at production's 50 k. Definitions in var/handover-29/state/terms.md",
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--resume")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    s = STAGES[a.stage]
    args = ["--script", s["script"], "--stamp", s["stamp"], "--models", s["models"],
            "--workers", str(a.workers)]
    ledger = True
    if a.resume:
        old = REPO / "var/runs" / a.resume
        assert old.is_dir(), old
        ledger = runregistrykit.Run(str(old)).checkpoint_path
        args += ["--cells-dir", str(old / "cells")]
    run = runregistrykit.begin(
        campaign="handover", prompt="29", slug=s["slug"],
        purpose=WHERE + s["purpose"] + (". " + a.note if a.note else "") + ". Ray-free, no datastore, no lock.",
        argv=[sys.executable, "-B", str(DRIVER), "--run-dir", "<run dir>", *args],
        cwd=str(REPO), script=str(DRIVER), unit="cells (model, k)", expected_units=s["n"],
        checkpoint=ledger, results=None, scope=f"{s['models']}, production's 50 k; {a.workers} processes",
        heartbeat_means="Refreshed every 60 s by a thread of the driver while its process lives.",
    )
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    cmd = " ".join(shlex.quote(x) for x in [sys.executable, "-B", str(DRIVER), "--run-dir", str(run.path), *args])
    with open(run.stdout_path, "ab") as so, open(run.stderr_path, "ab") as se:
        child = subprocess.Popen(
            ["nohup", "sh", "-c", cmd + "; exit $?"], cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
            stdout=so, stderr=se, start_new_session=True, close_fds=True,
        )
    run.heartbeat(pid=child.pid, stage="launched (detached sh started)")
    print(f"run id  {run.id}\nrun dir {run.path}\nsh pid  {child.pid}\ncommand {cmd}")


if __name__ == "__main__":
    main()
