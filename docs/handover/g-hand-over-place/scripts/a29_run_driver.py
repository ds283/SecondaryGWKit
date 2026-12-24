"""
handover prompt 29: the driver of Part A's registered runs. One process at a time from a fixed
list of commands (`--stage repro`: q2q3_geometry.py's three scopes, unchanged, from its committed
path; `--stage arr`: a29_arrangements.py on prod-lcdm and prod-qcd). One checkpoint record per
command, with the SHA-256 of the script and of its output. No Ray, no datastore, no lock.
"""

import argparse
import hashlib
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--stage", choices=("repro", "arr"), required=True)
ap.add_argument("--workers", type=int, required=True)
a = ap.parse_args()

import runregistrykit

run = runregistrykit.Run(a.run_dir)
run.heartbeat(pid=os.getpid(), stage="driver started")

GEOM = REPO / "docs/handover/g-policy/scripts/q2q3_geometry.py"
ARR = HERE / "a29_arrangements.py"
if a.stage == "repro":
    units = [
        (s, GEOM, [s, "--workers", str(a.workers), "--out", str(Path(a.run_dir) / f"q2q3_geometry_{s}.txt")])
        for s in ("a3v2", "prod-lcdm", "prod-qcd")
    ]
else:
    units = [
        (s, ARR, [s, "--workers", str(a.workers), "--out", str(Path(a.run_dir) / f"arrangements_{s}")])
        for s in ("prod-lcdm", "prod-qcd")
    ]

stop = threading.Event()
child = None


def on_signal(signum, frame):
    """End this driver's own command (its process group), record it, and leave."""
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait()
    run.finish("killed", exit_code=128 + signum)
    os._exit(128 + signum)


for s_ in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s_, on_signal)


def beat():
    while not stop.wait(60):
        run.heartbeat()


threading.Thread(target=beat, daemon=True).start()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = 0
for name, script, argv in units:
    t0 = time.time()
    child = p = subprocess.Popen(
        [sys.executable, "-B", str(script), *argv], cwd=str(REPO), start_new_session=True
    )
    p.wait()
    outs = {f.name: sha(f) for f in Path(a.run_dir).iterdir() if name in f.name and f.is_file()}
    run.record(name, {"status": "ok" if p.returncode == 0 else "raised", "exit": p.returncode,
                      "wall": time.time() - t0, "script_sha256_unit": sha(script), "outputs": outs})
    run.heartbeat(stage=f"{name} exit {p.returncode}")
    bad += p.returncode != 0
stop.set()
run.finish("failed" if bad else "done", exit_code=2 if bad else 0)
sys.exit(2 if bad else 0)
