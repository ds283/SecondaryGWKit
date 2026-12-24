"""
handover prompt 29, Part C: the driver of `g-fixture` and of its checks. `g29_fix_launch.py` starts it, detached. Each unit is a child process of its
own, at most --workers at once, killed and recorded `not reached` after an hour. One checkpoint record a unit: status, wall, the
unit's values without its per-group detail, the SHA-256 of its full JSON (in cells/) and of the scripts. A unit is skipped on a resume only if it is `ok`
under the same hashes. `done` if every unit is ok, else `failed`. No Ray, no datastore, no lock.
    python -B g29_fix_driver.py --stage checks|checks-phase|checks-turns|fixture [--plan-only | --run-dir RUN_DIR --workers N]
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
BUDGET = 3600.0
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
STAMP = ("g29_fix.py", "g29_fix_checks.py", "g29_fix_rows.py", "g29_fix_checks_rows.py", "g29_fix_turns.py", "g29_fix_cell.py", "g29_fix_checks_turns.py", "g29_prod.py", "g29_common.py")
DROP = ("groups", "traceback", "phase_objects", "scripts_sha256", "partition_subintervals")


def units_of(stage):
    import g29_fix as X
    import g29_fix_rows as W

    if stage == "checks":
        u = [f"{k}:{b:g}" for b in X.BS for k in ("control", "same")] + [f"bn:{b:g}:{n:g}" for b in reversed(X.BS) for n in X.DEPTHS]
        return [(v, "g29_fix_checks.py", ["--unit", v]) for v in u]
    if stage == "checks-phase":  # every (b, N_G) at N_T = 1.5, and section 3.3's N_G at its other two N_T
        u = [f"p:{b:g}:{X.N_T:g}:{n:g}" for b in reversed(X.BS) for n in X.DEPTHS] + [f"p:{b:g}:{nt:g}:{n:g}" for b in reversed(X.BS) for nt in (1.0, 2.25) for n in (0.5, 1.5, 2.5)]
        return [(v, "g29_fix_checks_rows.py", ["--unit", v]) for v in u]
    if stage == "checks-turns":  # the same at b = 0.2 with stand-in 6, and one unit at b = 0 as its control
        u = [v[0] for v in units_of("checks-phase")]
        return [(v, "g29_fix_checks_turns.py", ["--unit", v]) for v in u if v.startswith("p:0.2:") or v == "p:0:1.5:1.5"]
    out = []
    for part, b, nt, n, s, x, o, row in W.plan():
        out.append((f"{part}|b={b:g}|NT={nt:g}|NG={n:g}|{s}|{x:g}|{o}|{row}", "g29_fix_cell.py", ["--cell", repr(b), repr(nt), repr(n), s, repr(x), o, "--row", row]))
    assert len({u[0] for u in out}) == len(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("checks", "checks-phase", "checks-turns", "fixture"))
    ap.add_argument("--run-dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    units = units_of(a.stage)
    if a.plan_only:
        print(len(units), Counter(u[0].split("|")[0] for u in units))
        return
    import runregistrykit

    run = runregistrykit.Run(a.run_dir)
    run.heartbeat(pid=os.getpid(), stage="driver started")
    cells = Path(run.path) / "cells"
    cells.mkdir(exist_ok=True)
    stamp = {n: sha(HERE / n) for n in STAMP}
    live, bad, finished, lock = {}, [], 0, threading.Lock()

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
    known = set()
    for uid, rec in run.known().items():
        d = rec.get("data", rec)
        if d.get("unit_status") == "ok" and d.get("stamp") == stamp:
            known.add(uid)
    todo = [u for u in units if u[0] not in known]
    finished = len(units) - len(todo)
    print(f"{len(units)} units, {finished} already done, stamp {stamp}", flush=True)
    while todo or live:
        while todo and len(live) < a.workers:
            uid, script, args = todo.pop(0)
            out = cells / (uid.replace("|", "__").replace("=", "").replace(":", "_").replace("+", "p") + ".json")
            out.unlink(missing_ok=True)
            with open(out.with_suffix(".log"), "wb") as log:
                p = subprocess.Popen([sys.executable, "-B", str(HERE / script), *args, "--out", str(out)], cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            live[p] = (uid, out, time.time())
        time.sleep(0.5)
        for p, (uid, out, t0) in list(live.items()):
            late = time.time() - t0 > BUDGET
            if p.poll() is None and not late:
                continue
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            del live[p]
            d = dict(status="no record")
            if out.is_file():
                d = {k: v for k, v in json.loads(out.read_text()).items() if k not in DROP and (a.stage == "fixture" or k != "results")}
            ok = p.returncode == 0 and out.is_file()
            d.update(unit_status="ok" if ok else "not reached" if late else "raised", exit=p.returncode, wall=time.time() - t0, stamp=stamp,
                     json_sha256=sha(out) if out.is_file() else None, load=os.getloadavg()[0])
            finished += 1
            if not ok:
                bad.append(uid)
            with lock:
                run.record(uid, d)
                run.heartbeat(units_done=finished, units_total=len(units), stage=f"{uid} {d['unit_status']}")
            print(f"{time.strftime('%H:%M:%S')} {uid} {d['unit_status']} {d['wall']:.0f} s", flush=True)
    with lock:
        run.finish("failed" if bad else "done", exit_code=2 if bad else 0)
    print("bad:", bad, flush=True)
    os._exit(2 if bad else 0)


if __name__ == "__main__":
    main()
