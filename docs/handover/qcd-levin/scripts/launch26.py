"""handover prompt 26: a registered, detached run of a list of jobs (CLAUDE.md "Long-running jobs").

  launch26.py begin SLUG JOBS_JSON PURPOSE
      runregistrykit.begin (campaign handover, prompt 26; the manifest written first), then the supervisor spawned
      detached (its own session, nohup, stdout and stderr into the run directory), its pid recorded with
      heartbeat(pid=...); prints the run directory and returns.
  launch26.py supervise RUN_DIR JOBS_JSON
      runs JOBS_JSON's jobs ({"concurrency": N <= 6, "jobs": [{"name", "cmd": [...], "log": path}]}), at most N at a
      time, each a child of this process with its output to its own log; heartbeats every 30 s with units = jobs
      finished and the stage naming the jobs running; finish("done") if every job exited 0, else finish("failed").
Paths in JOBS_JSON are relative to the main checkout, which is the cwd of every job."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[2]
PY = str(MAIN / "venv" / "bin" / "python")


def begin(slug, jobs_json, purpose):
    import runregistrykit

    jobs = json.loads(Path(jobs_json).read_text())
    run = runregistrykit.begin(
        "handover", "26", slug, purpose, argv=sys.argv, cwd=str(MAIN), script=__file__,
        unit="job", expected_units=len(jobs["jobs"]), results=None,
    )
    run_dir = Path(run.manifest_path).parent
    out = open(run.stdout_path, "a")
    err = open(run.stderr_path, "a")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{MAIN}:{HERE}")
    child = subprocess.Popen(
        ["nohup", PY, "-B", __file__, "supervise", str(run_dir), str(Path(jobs_json).resolve())],
        cwd=str(MAIN), stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True, env=env,
    )
    run.heartbeat(units_done=0, units_total=len(jobs["jobs"]), pid=child.pid, stage="supervisor started")
    print(json.dumps({"run_dir": str(run_dir), "pid": child.pid}))


def supervise(run_dir, jobs_json):
    import runregistrykit

    run = runregistrykit.Run(run_dir)
    spec = json.loads(Path(jobs_json).read_text())
    jobs = list(spec["jobs"])
    conc = min(int(spec.get("concurrency", 6)), 6)
    total = len(jobs)
    pending = list(jobs)
    running = {}
    done, failed = [], []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{MAIN}:{HERE}")
    print(f"{time.strftime('%FT%TZ', time.gmtime())} supervise {total} jobs, concurrency {conc}", flush=True)
    last = 0.0
    while pending or running:
        while pending and len(running) < conc:
            j = pending.pop(0)
            log = open(MAIN / j["log"], "a")
            p = subprocess.Popen(j["cmd"], cwd=str(MAIN), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env)
            running[p] = j
            print(f"{time.strftime('%FT%TZ', time.gmtime())} start {j['name']} pid {p.pid}", flush=True)
        for p in list(running):
            rc = p.poll()
            if rc is not None:
                j = running.pop(p)
                (done if rc == 0 else failed).append(j["name"])
                print(f"{time.strftime('%FT%TZ', time.gmtime())} end {j['name']} rc {rc}", flush=True)
        now = time.time()
        if now - last > 30:
            run.heartbeat(units_done=len(done) + len(failed), units_total=total,
                          stage=f"{len(done)} done, {len(failed)} failed, running {[j['name'] for j in running.values()][:6]}")
            last = now
        time.sleep(2)
    run.heartbeat(units_done=total, units_total=total, stage=f"{len(done)} done, {len(failed)} failed")
    print(f"{time.strftime('%FT%TZ', time.gmtime())} finished: {len(done)} done, failed {failed}", flush=True)
    run.finish("done" if not failed else "failed", exit_code=0 if not failed else 1)


if __name__ == "__main__":
    if sys.argv[1] == "begin":
        begin(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "supervise":
        supervise(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
