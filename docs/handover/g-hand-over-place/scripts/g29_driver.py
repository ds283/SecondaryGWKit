"""
handover prompt 29: the driver of the registered runs whose units are (model, k) cells (Q3's solves,
Part B, and the consumer-spline control). `g29_launch.py` starts it, detached.

Each cell is a child process of its own (`python -B SCRIPT --model M --k K --out CELLS/M__K.json`), at most
`--workers` at once. One checkpoint record per cell: its status, exit code, wall, the SHA-256 of every
output it wrote, and the SHA-256 of the cell script and of every g29_*.py at the start of the cell (the
registry adds this driver's SHA-256 and the launch's git SHA). A cell is skipped only if the ledger holds
it as `ok` under the same hashes of the files that make its values (`--stamp`) and its outputs still hash as
recorded. `done` if every cell is ok, else `failed`. No Ray, no datastore, no lock.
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
sys.path[:0] = [str(HERE), str(REPO / "docs/handover/collocation-domain/scripts"), str(REPO)]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--stamp", required=True, help="comma-separated files whose hashes stamp a cell")
    ap.add_argument("--models", default="LambdaCDM,QCD")
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--cells-dir")
    a = ap.parse_args()
    import p2_backgrounds as p2
    import runregistrykit

    run = runregistrykit.Run(a.run_dir)
    run.heartbeat(pid=os.getpid(), stage="driver started")
    cells = Path(a.cells_dir or Path(run.path) / "cells")
    cells.mkdir(exist_ok=True)
    script = HERE / a.script
    stamp = {n: sha(HERE / n) for n in a.stamp.split(",")}
    units = [(m, float(k)) for k in reversed(p2.K_INV_MPC) for m in reversed(a.models.split(","))]
    live, finished, bad = {}, 0, []
    lock = threading.Lock()

    def on_signal(signum, _frame):
        for p in list(live):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        run.finish("killed", exit_code=128 + signum)
        os._exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, on_signal)

    def beat():
        while True:
            time.sleep(60)
            with lock:
                run.heartbeat()

    threading.Thread(target=beat, daemon=True).start()
    known = {}
    for uid, rec in run.known().items():
        d = rec.get("data", rec)
        outs = d.get("outputs", {})
        if (
            d.get("status") == "ok" and d.get("stamp") == stamp and outs
            and all((cells / n).is_file() and sha(cells / n) == h for n, h in outs.items())
        ):
            known[uid] = d
    todo = []
    for m, k in units:
        uid = f"{m}|{k:.6e}"
        if uid in known:
            finished += 1
        else:
            todo.append((uid, m, k))
    print(f"{len(units)} cells, {finished} already done, stamp {stamp}", flush=True)
    while todo or live:
        while todo and len(live) < a.workers:
            uid, m, k = todo.pop(0)
            stem = f"{m}__{k:.6e}"
            for old in cells.glob(stem + ".*"):
                old.unlink()
            log = open(cells / f"{stem}.log", "wb")
            p = subprocess.Popen(
                [sys.executable, "-B", str(script), "--model", m, "--k", repr(k),
                 "--out", str(cells / f"{stem}.json")],
                cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            live[p] = (uid, stem, time.time())
        time.sleep(1)
        for p in [q for q in live if q.poll() is not None]:
            uid, stem, t0 = live.pop(p)
            outs = {f.name: sha(f) for f in sorted(cells.glob(stem + ".*")) if f.suffix != ".log"}
            ok = p.returncode == 0 and f"{stem}.json" in outs
            now = {n: sha(HERE / n) for n in stamp}
            data = dict(status="ok" if ok else "raised", exit=p.returncode, wall=time.time() - t0,
                        stamp=stamp, stamp_unchanged_at_end=now == stamp, outputs=outs,
                        load=os.getloadavg()[0])
            finished += 1
            if not ok:
                bad.append(uid)
            with lock:
                run.record(uid, data)
                run.heartbeat(units_done=finished, units_total=len(units), stage=f"{uid} {data['status']}")
            print(f"{time.strftime('%H:%M:%S')} {uid} {data['status']} {data['wall']:.0f} s", flush=True)
    with lock:
        run.finish("failed" if bad else "done", exit_code=2 if bad else 0)
    print("bad:", bad, flush=True)
    os._exit(2 if bad else 0)


if __name__ == "__main__":
    main()
