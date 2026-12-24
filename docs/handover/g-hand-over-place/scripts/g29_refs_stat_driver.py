"""
handover prompt 29, log stop 19: runs g29_refs_stationary.py's units, each a child process with one worker, and registers the run.
One child at a time while the process AFTER (the b = 0.2 checks' driver) lives, then `--workers` at a time.
    python -B g29_refs_stat_driver.py --run-dir RUN_DIR --workers N --after PID
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
XS, NGS = ("980", "1e8"), ("0.5", "1.5", "2.5")
UNITS = [("stretch", x, n) for x in XS for n in NGS]
UNITS += [("ref", x, n, i, r) for x in XS for n in NGS for i, r in (("qawo", "1"), ("fcc", "1"), ("qawo", "2"), ("fcc", "2"))]
UNITS += [("guard", x, n, o) for x in XS for n in NGS for o in ("Ep", "Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp", "Ep+G")]


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    import runregistrykit

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--after", type=int, required=True)
    a = ap.parse_args()
    run = runregistrykit.Run(a.run_dir)
    live, bad, done, todo = {}, [], 0, list(UNITS)

    def stop(signum, _f):
        for p in live:
            p.terminate()
        run.finish("killed", exit_code=128 + signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, stop)
    run.heartbeat(pid=os.getpid(), stage="driver started")
    cells, beat = Path(a.run_dir) / "cells", time.time()
    cells.mkdir(exist_ok=True)
    try:
        while todo or live:
            while todo and len(live) < (1 if alive(a.after) else a.workers):
                u = todo.pop(0)
                out = cells / ("_".join(u) + ".json")
                live[subprocess.Popen([sys.executable, "-B", "-W", "ignore", str(HERE / "g29_refs_stationary.py"), *u, "--out", str(out)], stdin=subprocess.DEVNULL, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)] = (u, out, time.time())
            time.sleep(2)
            for p in [p for p in live if p.poll() is not None]:
                u, out, t = live.pop(p)
                ok = p.returncode == 0 and out.exists()
                done += 1
                run.record("|".join(u), dict(unit=u, ok=ok, exit=p.returncode, wall=time.time() - t))
                print("|".join(u), "ok" if ok else "FAILED", f"{time.time() - t:.0f} s", flush=True)
                if not ok:
                    bad.append(u)
            if time.time() - beat > 60 or not live:
                run.heartbeat(units_done=done, units_total=len(UNITS))
                beat = time.time()
        run.finish("failed" if bad else "done", exit_code=1 if bad else 0)
        return 1 if bad else 0
    except BaseException:
        for p in live:
            p.terminate()
        traceback.print_exc()
        run.finish("failed", exit_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
