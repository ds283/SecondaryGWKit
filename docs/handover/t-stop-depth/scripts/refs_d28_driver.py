"""
handover prompt 28 §2.7: Filon references for R's four G±q±r group calls at `together` 980, at
N = 2.25 and 4.0 and b = 0 and 0.2 -- the registered run (campaign handover, prompt 28, slug
refs). The successor of prompt 25's `docs/handover/residue-25/scripts/refs_driver.py` (a record,
not edited), which it follows reading for reading, on this prompt's R (`build_d28.py`) at the four
(b, N) of `POINTS` and the one rung 980.

Each call gets four readings of `tools.filon_reference`, route B -- QAWO and FCC at resolutions 1
and 2, in prompt 25's order -- with `workers` spawned processes (default 6, as prompt 25's), each
rebuilding its call through `call_source = ("build_d28", "call", (b, N, x, label))`. Edges are the
call's own production knots (`build_d28.edges_of`).

64 units, one per reading, `b=B|N=N|X|LABEL|IMPL|RES`, each recorded as it lands (`Run.record`,
which stamps this script's SHA-256, the launch's git head and dirty flag), with the call's z
range, the edges, the reading, the load average and the SHA-256 of `build_d28.py`, `d28_cells.py`
and `tools/filon_reference.py`. A unit already recorded under this script's hash is not taken again
(`Run.known`). Scoring (B2-AT-HEAD section 7.2's rule) is done afterwards, against the R cells of
the registered run `handover-28-depth-fixture-20261219T083139`.

Usage: python -B refs_d28_driver.py --run-dir RUN_DIR [--workers N]
       python -B refs_d28_driver.py --out-dir DIR --x X --points B:N[,...] [--labels L,..]
                                    [--order IMPL:RES,...]   (tests, off the ladder: X not 980)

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

XS = ("980",)
POINTS = ((0.0, 2.25), (0.0, 4.0), (0.2, 2.25), (0.2, 4.0))
ORDER = (("qawo", 1), ("fcc", 1), ("qawo", 2), ("fcc", 2))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Ledger:
    """Run's interface for tests: records to DIR/ledger.jsonl, no registry."""

    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def known(self):
        return set()

    def heartbeat(self, **_kw):
        pass

    def record(self, uid, data):
        import json

        with open(self.path / "ledger.jsonl", "a") as handle:
            handle.write(json.dumps({"unit": uid, "data": data}, default=repr) + "\n")

    def finish(self, *_a, **_kw):
        pass


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir")
    group.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--x", default=None)
    ap.add_argument("--points", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--order", default=None)
    args = ap.parse_args()

    if args.run_dir is not None:
        if args.x or args.points or args.labels or args.order:
            raise SystemExit("--x, --points, --labels and --order are for tests only")
        import runregistrykit

        run = runregistrykit.Run(args.run_dir)
        xs, points, labels, order = XS, POINTS, None, ORDER
    else:
        if args.x is None or float(args.x) == 980.0 or not args.points:
            raise SystemExit("tests need --x off the ladder (not 980) and --points")
        run = _Ledger(Path(args.out_dir))
        xs = (args.x,)
        points = tuple(
            tuple(float(v) for v in p.split(":")) for p in args.points.split(",")
        )
        labels = tuple(args.labels.split(",")) if args.labels else None
        order = (
            tuple((i, int(r)) for i, r in (p.split(":") for p in args.order.split(",")))
            if args.order
            else ORDER
        )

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
        import build_d28
        from tools import filon_reference as FR

        prov = {
            "build_d28_sha256": sha256(build_d28.__file__),
            "d28_cells_sha256": build_d28.C.SCRIPT_SHA256,
            "r25_cells_sha256": build_d28.C.R25.SCRIPT_SHA256,
            "filon_reference_sha256": sha256(FR.__file__),
            "workers": args.workers,
            "host": os.uname().nodename,
            "pid": os.getpid(),
        }
        units = [
            (b, N, x, label, impl, res)
            for b, N in points
            for x in xs
            for label in (labels or build_d28.LABELS)
            for impl, res in order
        ]
        done = run.known()
        n_done = sum(
            f"b={b:g}|N={N:g}|{x}|{l}|{i}|{r}" in done for b, N, x, l, i, r in units
        )
        run.heartbeat(units_done=n_done, units_total=len(units))
        for b, N, x, label, impl, res in units:
            uid = f"b={b:g}|N={N:g}|{x}|{label}|{impl}|{res}"
            if uid in done:
                print(f"{uid}: already recorded", flush=True)
                continue
            c = build_d28.call(b, N, x, label)
            lo_hi = [float(v) for v in c["x_span"]]
            edges, edge_rec = build_d28.edges_of(c)
            run.heartbeat(stage=f"{uid} started")
            t0 = time.time()
            r = FR.reading(
                c,
                impl,
                res,
                route="B",
                edges=edges,
                workers=args.workers,
                call_source=("build_d28", "call", (b, N, x, label)),
            )
            r.pop("value_mp", None)
            data = {
                "b": b,
                "N": N,
                "x": x,
                "label": label,
                "impl": impl,
                "res": res,
                "z_min": exp(min(lo_hi)) - 1,
                "z_max": exp(max(lo_hi)) - 1,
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
