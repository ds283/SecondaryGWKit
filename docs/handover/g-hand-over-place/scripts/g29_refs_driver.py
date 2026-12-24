"""
handover prompt 29, section 3.5: the driver of `g-refs`. 32 calls (R's four G+-q+-r on the whole-phase row; `together` and `q-smooth` 980; b = 0, 0.2; N_G = -0.5, 1.5), each with 28a's four readings of
tools/filon_reference by route B (QAWO and FCC at resolutions 1 and 2), one after the other, two spawned workers a reading. 128 units. No Ray, no datastore, no lock.
    python -B g29_refs_driver.py --run-dir RUN_DIR [--workers 2]
    python -B g29_refs_driver.py --test B N_G SHAPE X LABEL --out PATH [--workers 1]      one call, off the ladder
"""

import argparse
import os
import signal
import sys
import threading
import time
import traceback

import g29_refs_build as B


def uid(b, ng, s, x, g, i, r):
    return f"b={b:g}|NG={ng:g}|{s}|{x:g}|{g}|{i}|{r}"


def read(b, ng, s, x, g, impl, res, workers):
    from tools import filon_reference as FR

    c = B.call(b, ng, s, x, g)
    edges, src = B.edges_of(c)
    t0 = time.time()
    r = FR.reading(c, impl, res, route="B", edges=edges, workers=workers, call_source=("g29_refs_build", "call", (b, ng, s, x, g)))
    r.pop("value_mp", None)
    return dict(b=b, N_T=B.X.N_T, N_G=ng, shape=s, x=x, label=g, impl=impl, res=res, x_span=[float(v) for v in c["x_span"]], n_edges=len(edges), edges=src,
                wall=time.time() - t0, reading=r, workers=workers, hashes=B.hashes(), load=os.getloadavg()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--test", nargs=5)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.test:
        b, ng, s, x, g = a.test
        if float(x) in B.X.D.LADDER[s]:
            raise SystemExit("a rung of the ladder: refused")
        out = []
        for i, r in B.ORDER:
            out.append(read(float(b), float(ng), s, float(x), g, i, r, a.workers))
            print(i, r, out[-1]["n_edges"], "edges", f"{out[-1]['wall']:.0f} s", out[-1]["reading"]["value_30"], flush=True)
            B.C.write_json(a.out, out)
        return 0
    import runregistrykit

    run = runregistrykit.Run(a.run_dir)

    def stop(signum, _f):
        run.finish("killed", exit_code=128 + signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, stop)
    run.heartbeat(pid=os.getpid(), stage="driver started")
    over = threading.Event()

    def beat():
        while not over.wait(60):
            run.heartbeat()

    threading.Thread(target=beat, daemon=True).start()
    try:
        todo = [(b, ng, s, 980.0, g, i, r) for b, ng, s in B.POINTS for g in B.LABELS for i, r in B.ORDER]
        stamp = B.hashes()
        known = {u for u, rec in run.known().items() if rec.get("data", rec).get("hashes") == stamp}
        for n, u in enumerate(todo, 1):
            if uid(*u) not in known:
                d = read(*u, a.workers)
                run.record(uid(*u), d)
                print(uid(*u), f"{d['wall']:.0f} s", d["reading"]["value_30"], flush=True)
            run.heartbeat(units_done=n, units_total=len(todo), stage=uid(*u))
        over.set()
        run.finish("done", exit_code=0)
        return 0
    except BaseException:
        over.set()
        traceback.print_exc()
        run.finish("failed", exit_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
