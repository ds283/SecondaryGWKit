"""
handover prompt 28 §2.7: the references' projection, before the launch. Times the four readings
(route B, QAWO and FCC at resolutions 1 and 2, `workers` = 6, as the run takes them) of one call
at `together` 980, and counts the edges of all 16 calls the run will reference, so that the others
can be scaled from the timed one. It is not part of the registered run, and its readings are not
scores.

    python -B refs_d28_time.py B N LABEL --out PATH.json

No Ray, no datastore, no lock.
"""

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_d28  # noqa: E402
import d28_common as CM  # noqa: E402
from refs_d28_driver import ORDER, POINTS  # noqa: E402

from tools import filon_reference as FR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("b", type=float)
    ap.add_argument("N", type=float)
    ap.add_argument("label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    edges = {}
    for b, N in POINTS:
        for label in build_d28.LABELS:
            c = build_d28.call(b, N, "980", label)
            e, rec = build_d28.edges_of(c)
            edges[f"b={b:g}|N={N:g}|{label}"] = {"n_edges": len(e), "source": rec}
    c = build_d28.call(args.b, args.N, "980", args.label)
    e, _ = build_d28.edges_of(c)
    readings = []
    for impl, res in ORDER:
        t0 = time.time()
        r = FR.reading(
            c,
            impl,
            res,
            route="B",
            edges=e,
            workers=args.workers,
            call_source=("build_d28", "call", (args.b, args.N, "980", args.label)),
        )
        r.pop("value_mp", None)
        readings.append(
            {
                "impl": impl,
                "res": res,
                "wall": time.time() - t0,
                "loadavg": os.getloadavg(),
                "value_30": r["value_30"],
            }
        )
        print(f"{impl} {res}: {readings[-1]['wall']:.0f} s", flush=True)
    CM.write_json(
        args.out,
        {
            "timed": {"b": args.b, "N": args.N, "x": "980", "label": args.label},
            "n_edges_timed": len(e),
            "readings": readings,
            "call_wall": sum(r["wall"] for r in readings),
            "edges": edges,
            "build_d28_sha256": CM.sha256_of(build_d28.__file__),
            "refs_d28_time_sha256": CM.sha256_of(__file__),
            "workers": args.workers,
            **CM.git_state(),
        },
    )


if __name__ == "__main__":
    main()
