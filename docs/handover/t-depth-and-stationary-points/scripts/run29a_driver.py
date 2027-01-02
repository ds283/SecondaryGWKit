"""
handover prompt 29a: the driver of every registered run. Started detached by run29a_launch.py, which wrote RUN_DIR/units.json: a list of
{uid, argv, outputs, budget_s}, each a child process of its own, in the order given, at most --workers at once. A record a unit, with
the hashes of the scripts, of the unit's outputs, the tree's state and the load. --from names an earlier run's directory: a unit whose
record there is `ok`, was made by the same script hashes, and whose outputs still hash as recorded is taken over and not repeated; any
other is run again. Exit 0 only if every unit is ok. SIGTERM kills the units in flight and records `killed`.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import h29a_common as H
import runregistrykit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--from", dest="old")
    a = ap.parse_args()
    run = runregistrykit.Run(a.run_dir)
    root = Path(a.run_dir)
    plan = json.loads((root / "units.json").read_text())
    units, used = plan["units"], plan["scripts"]
    stamp = {n: H.sha(H.HERE / n) for n in used}
    assert stamp == used, "a script has changed since the launch"
    running = {}

    def kill_all():
        for e in running.values():
            try:
                os.killpg(e["p"].pid, signal.SIGKILL)
            except OSError:
                pass

    def terminal(signum, _):
        kill_all()
        run.finish("killed", exit_code=128 + signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, terminal)
    run.heartbeat(pid=os.getpid(), stage="driver started")
    stop = threading.Event()

    def beat():
        while not stop.wait(60.0):
            try:
                run.heartbeat()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=beat, daemon=True).start()
    done, bad = 0, []

    def record(uid, d):
        nonlocal done
        done += 1
        if d["status"] != "ok":
            bad.append(f"{uid}: {d['status']} {d.get('error', '')}")
        run.record(uid, d)
        run.heartbeat(units_done=done, units_total=len(units), stage=f"{uid} {d['status']}")
        print(f"[{datetime.datetime.now().strftime('%m-%d %H:%M:%S')}] {uid}: {d['status']} {d.get('wall', 0):.0f} s", flush=True)

    todo = []
    old = runregistrykit.Run(a.old).known() if a.old else {}
    for x in units:
        o = old.get(x["uid"])
        o = o.get("data", o) if isinstance(o, dict) else None
        if o and o.get("status") == "ok" and o.get("scripts") == stamp and all(Path(p).is_file() and H.sha(p) == h for p, h in o["outputs"].items()):
            record(x["uid"], dict(o, taken_from=a.old))
        else:
            todo.append(x)
    env = dict(os.environ, PYTHONPATH=str(H.REPO), PYTHONDONTWRITEBYTECODE="1")
    try:
        while todo or running:
            for uid in list(running):
                e = running[uid]
                over = time.time() - e["t0"] > e["x"]["budget_s"]
                if e["p"].poll() is None and not over:
                    continue
                del running[uid]
                if e["p"].poll() is None:
                    os.killpg(e["p"].pid, signal.SIGKILL)
                rc = e["p"].wait()
                outs = {p: H.sha(p) for p in e["x"]["outputs"] if Path(p).is_file()}
                d = dict(status="ok", outputs=outs, exit_code=rc, wall=time.time() - e["t0"], scripts=stamp, load=os.getloadavg(), ended=time.time(), **H.git_state())
                if over and rc < 0:
                    d.update(status="not reached", error=f"over its budget of {e['x']['budget_s']} s")
                elif rc != 0 or len(outs) != len(e["x"]["outputs"]):
                    d.update(status="raised", error=f"exit {rc}, {len(outs)} of {len(e['x']['outputs'])} outputs; see units/{e['stem']}.err")
                record(uid, d)
            while todo and len(running) < a.workers:
                x = todo.pop(0)
                stem = x["uid"].replace("|", "__").replace("/", "_")
                (root / "units").mkdir(exist_ok=True)
                with open(root / f"units/{stem}.out", "ab") as so, open(root / f"units/{stem}.err", "ab") as se:
                    p = subprocess.Popen(x["argv"], cwd=str(H.WORK), env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se, start_new_session=True)
                running[x["uid"]] = dict(x=x, p=p, t0=time.time(), stem=stem)
            if running:
                time.sleep(1.0)
    except BaseException:
        traceback.print_exc()
        kill_all()
        run.finish("failed", exit_code=1)
        raise
    print(f"end: {done} of {len(units)}; problems {bad}", flush=True)
    stop.set()
    run.finish("failed" if bad else "done", exit_code=2 if bad else 0)
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
