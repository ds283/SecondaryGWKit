"""
handover prompt 29, Part A: launch a29_run_driver.py detached, registered. The pattern of 28a's
d28a_prod_launch.py: manifest first; `nohup sh -c '<driver>; exit $?'` in a new session; stdout and
stderr into the run directory; the sh pid recorded at once and replaced by the driver's own.

    ./venv/bin/python -B var/handover-29/scripts/a29_launch.py repro|arr --workers N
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
DRIVER = HERE / "a29_run_driver.py"
TEXT = {
    "repro": (
        "geometry-repro",
        3,
        "handover prompt 29, Part A item 1 (section 1), on the Mac Studio, main checkout at "
        "9329bfa54: docs/handover/g-policy/scripts/q2q3_geometry.py, unchanged, scopes a3v2, "
        "prod-lcdm, prod-qcd; every count of READING.md section 3.2 must come back. Estimate "
        "about 50 min at 4 workers, from the recorded walls (87, 461, 1401 s at 6 workers on the laptop)",
    ),
    "arr": (
        "geometry-arrangements",
        2,
        "handover prompt 29, Part A item 2 (section 1), on the Mac Studio, main checkout at "
        "9329bfa54: the coverage of today's arrangement, joined(N) (runs stored to 6 and to N) and "
        "shifted(N) (stored to 6 and to N + 3) at N = 0, 0.5, ..., 3 on prod-lcdm and prod-qcd, "
        "every k and every response node, through the production integrator, "
        "assemble_GkSource_values and _classify_crossover, with the overlap, hole and tie controls "
        "at every k; the storage depth is a stand-in approved for Part A by the laptop session",
    ),
}
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=sorted(TEXT))
ap.add_argument("--workers", type=int, required=True)
ap.add_argument("--note", default="")
a = ap.parse_args()
slug, units, purpose = TEXT[a.stage]
args = ["--stage", a.stage, "--workers", str(a.workers)]
run = runregistrykit.begin(
    campaign="handover",
    prompt="29",
    slug=slug,
    purpose=purpose + (". " + a.note if a.note else "") + ". Ray-free, no datastore, no lock.",
    argv=[sys.executable, "-B", str(DRIVER), "--run-dir", "<run dir>", *args],
    cwd=str(REPO),
    script=str(DRIVER),
    unit="scopes",
    expected_units=units,
    checkpoint=True,
    results=None,
    scope="records in this run directory only",
    heartbeat_means="Refreshed every 60 s by a thread of the driver while its process lives.",
)
env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[v] = "1"
cmd = " ".join(shlex.quote(x) for x in
               [sys.executable, "-B", str(DRIVER), "--run-dir", str(run.path), *args]) + "; exit $?"
with open(run.stdout_path, "ab") as so, open(run.stderr_path, "ab") as se:
    child = subprocess.Popen(["nohup", "sh", "-c", cmd], cwd=str(REPO), env=env,
                             stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                             start_new_session=True, close_fds=True)
run.heartbeat(pid=child.pid, stage="launched (detached sh started)")
print(f"run id  {run.id}\nrun dir {run.path}\nsh pid  {child.pid}\ncommand {cmd}")
