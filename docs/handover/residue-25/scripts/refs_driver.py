"""
handover prompt 25 section 2.6: Filon references for the new R's four G±q±r group calls at
`together` 980 and 1e8 -- the registered run (campaign handover, prompt 25, slug refs). The
successor of B2-AT-HEAD's `docs/handover/b2-at-head/scripts/ref_1e8.py` (a record, not edited),
which it follows reading for reading, now at both rungs and on this prompt's R (`build_r25.py`).

Each call gets four readings of `tools.filon_reference`, route B -- QAWO and FCC at resolutions 1
and 2, in ref_1e8's order -- with `workers` spawned processes (default 6, as B2-AT-HEAD's), each
rebuilding its call through `call_source = ("build_r25", "call", (x, label))`. Edges are the call's
own production knots (`build_r25.edges_of`).

32 units, one per reading, `X|LABEL|IMPL|RES`, each recorded as it lands (`Run.record`, which stamps
this script's SHA-256, the launch's git head and dirty flag), with the call's z range, the edges,
the reading, the load average and the SHA-256 of `build_r25.py`, `r25_cells.py` and
`tools/filon_reference.py`. A unit already recorded under this script's hash is not taken again
(`Run.known`), so a stopped run resumes. Scoring (honest / dishonest / between, B2-AT-HEAD section
7.2's rule) is done afterwards from these records, against the R cells of the registered run
`handover-25-residue-20261218T094448`.

Usage: python -B refs_driver.py --run-dir RUN_DIR [--workers N]

No Ray, no datastore, no lock.
"""

import argparse
import hashlib
import os
import signal
import sys
import threading
import time
from math import exp
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

XS = ("980", "1e8")
ORDER = (("qawo", 1), ("fcc", 1), ("qawo", 2), ("fcc", 2))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    import runregistrykit

    run = runregistrykit.Run(args.run_dir)

    def terminal(signum, _frame):
        run.finish("killed", exit_code=128 + signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, terminal)
    run.heartbeat(pid=os.getpid(), stage="driver started")

    stop_beat = threading.Event()

    def beat():
        while not stop_beat.wait(60.0):
            try:
                run.heartbeat()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=beat, daemon=True).start()

    try:
        import build_r25
        from tools import filon_reference as FR

        prov = {
            "build_r25_sha256": sha256(build_r25.__file__),
            "r25_cells_sha256": build_r25.C.SCRIPT_SHA256,
            "filon_reference_sha256": sha256(FR.__file__),
            "workers": args.workers,
            "host": os.uname().nodename,
            "pid": os.getpid(),
        }
        units = [
            (x, label, impl, res)
            for x in XS
            for label in build_r25.LABELS
            for impl, res in ORDER
        ]
        done = run.known()
        n_done = sum(f"{x}|{l}|{i}|{r}" in done for x, l, i, r in units)
        run.heartbeat(units_done=n_done, units_total=len(units))
        for x, label, impl, res in units:
            uid = f"{x}|{label}|{impl}|{res}"
            if uid in done:
                print(f"{uid}: already recorded", flush=True)
                continue
            c = build_r25.call(x, label)
            a, b = (float(v) for v in c["x_span"])
            edges, edge_rec = build_r25.edges_of(c)
            run.heartbeat(stage=f"{uid} started")
            t0 = time.time()
            r = FR.reading(
                c,
                impl,
                res,
                route="B",
                edges=edges,
                workers=args.workers,
                call_source=("build_r25", "call", (x, label)),
            )
            r.pop("value_mp", None)
            data = {
                "x": x,
                "label": label,
                "impl": impl,
                "res": res,
                "z_min": exp(min(a, b)) - 1,
                "z_max": exp(max(a, b)) - 1,
                "n_edges": len(edges),
                "edges": edge_rec,
                "wall": time.time() - t0,
                "loadavg": os.getloadavg(),
                "reading": r,
                **prov,
            }
            run.record(uid, data)
            n_done += 1
            run.heartbeat(
                units_done=n_done,
                units_total=len(units),
                stage=f"{uid} {data['wall']:.0f} s",
            )
            print(f"{uid}: {data['wall']:.0f} s {r['value_30']}", flush=True)
        stop_beat.set()
        run.finish("done", exit_code=0)
        print("ALLDONE", flush=True)
        return 0
    except BaseException:
        stop_beat.set()
        import traceback

        traceback.print_exc()
        run.finish("failed", exit_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
