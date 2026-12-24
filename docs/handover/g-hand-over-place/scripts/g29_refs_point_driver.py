"""
handover prompt 29, log stop 19: runs g29_refs_point.py's units for the point of G-q+r on `T-first` at b = 0.2 (addition 4), each a child process with one worker, and registers the run.
`--workers` children at a time.
    python -B g29_refs_point_driver.py --run-dir RUN_DIR --workers N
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
BIG = [("1.5", x, n) for x in ("1e7", "980") for n in ("-0.5", "0.5", "1.5", "2.5")] + [(t, "980", n) for t in ("1", "2.25") for n in ("0.5", "1.5", "2.5")]
SMALL = [("1.5", "100", n) for n in ("-0.5", "0", "0.5", "1", "1.25", "1.5", "1.75", "2", "2.5")] + [("1.5", "30", n) for n in ("-0.5", "0", "0.5", "1", "1.25")] + [("1.5", "10", n) for n in ("-0.5", "0")]
case = lambda t, x, n: f"0.2:{t}:{n}:T-first:{x}:G-q+r"
UNITS = [(w, case(*c)) for c in SMALL + BIG for w in ("own", "stretch")]
UNITS += [("ref", case(*c), i, r) for i, r in (("fcc", "2"), ("fcc", "1"), ("qawo", "2"), ("qawo", "1")) for c in BIG + SMALL]
UNITS += [("guard", case(*c), o) for c in BIG for o in (("Ep", "Ep+G") if c[2] == "-0.5" else ("Ep", "Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp", "Ep+G"))]


def main():
    import runregistrykit

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, required=True)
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
            while todo and len(live) < a.workers:
                u = todo.pop(0)
                out = cells / ("_".join(u).replace(":", "_") + ".json")
                live[subprocess.Popen([sys.executable, "-B", "-W", "ignore", str(HERE / "g29_refs_point.py"), *u, "--out", str(out)], stdin=subprocess.DEVNULL, stdout=open(out.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)] = (u, out, time.time())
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
