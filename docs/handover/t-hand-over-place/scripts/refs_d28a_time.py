"""
handover prompt 28a §2.7: the references' projection, before the launch. Times the four readings
(route B, QAWO and FCC at resolutions 1 and 2, `workers` as the run takes them) of one call, and
counts the edges of all 16 calls the run will reference, so that the others can be scaled from the
timed one. Not part of the registered run; its readings are not scores. The successor of prompt
28's `refs_d28_time.py` (a record, not edited).

    python -B refs_d28a_time.py B N LABEL --out PATH.json

No Ray, no datastore, no lock.
"""

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_d28a  # noqa: E402
import d28a_common as CM  # noqa: E402
from refs_d28a_driver import ORDER, POINTS  # noqa: E402

from tools import filon_reference as FR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("b", type=float)
    ap.add_argument("N", type=float)
    ap.add_argument("label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    edges = {}
    for b, N in POINTS:
        for label in build_d28a.LABELS:
            c = build_d28a.call(b, N, "980", label)
            e, rec = build_d28a.edges_of(c)
            edges[f"b={b:g}|N={N:g}|{label}"] = {"n_edges": len(e), "source": rec}
    c = build_d28a.call(args.b, args.N, "980", args.label)
    e, _ = build_d28a.edges_of(c)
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
            call_source=("build_d28a", "call", (args.b, args.N, "980", args.label)),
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
            **build_d28a.hashes(),
            "refs_d28a_time_sha256": CM.sha256_of(__file__),
            "workers": args.workers,
            **CM.git_state(),
        },
    )


if __name__ == "__main__":
    main()
