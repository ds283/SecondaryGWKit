"""levin-phase-floor prompt 08 Part A (section 2.2): a compact index of 07d's census checkpoint. New in 08 Part A.

Reads 07d's census checkpoint (read only, line by line) and writes, per unit: its uid, rtol, row, shard, serial,
k_key, status, worker, wall_s, rebuild_s, the region pickle's name, offset, length and record SHA-256; per call (the
unit's ``calls``, kind "g", and ``other_calls``, kind "a"): index, notify_label, group, regime, x_span (hex), atol, rtol,
value and abserr (hex), converged, num_regions, max_depth, elapsed, leaves (the census's counts), num_subregion_solves,
num_cc_solves, num_cc_gate_route_changes.

Usage: python -B index_census_08.py OUT.json.gz
"""

import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import CENSUS_RUN, header_dict  # noqa: E402

CALL_KEYS = ("index", "notify_label", "group", "regime", "atol", "rtol", "converged", "num_regions", "max_depth",
             "elapsed", "leaves", "num_subregion_solves", "num_cc_solves", "num_cc_gate_route_changes")


def main():
    out_p = Path(sys.argv[1])
    if out_p.exists():
        raise SystemExit(f"{out_p} exists")
    ck = CENSUS_RUN / "checkpoint.jsonl"
    t0 = time.perf_counter()
    units = []
    with open(ck) as fh:
        for line in fh:
            rec = json.loads(line)
            d = rec["data"]
            u = {k: d.get(k) for k in ("unit", "rtol", "row", "shard", "serial", "k_key", "status", "worker", "wall_s",
                                       "rebuild_s", "pickle", "pickle_offset", "pickle_length", "pickle_record_sha256",
                                       "n_calls_total")}
            u["script_sha256"] = rec.get("script_sha256")
            calls = []
            for kind, key in (("g", "calls"), ("a", "other_calls")):
                for c in d.get(key) or []:
                    e = {k: c.get(k) for k in CALL_KEYS}
                    e["kind"] = kind
                    xs = c.get("x_span")
                    e["x_span"] = None if xs is None else [x["hex"] if isinstance(x, dict) else x for x in xs]
                    for k in ("value", "abserr"):
                        v = c.get(k)
                        e[k] = v["hex"] if isinstance(v, dict) else v
                    calls.append(e)
            u["calls"] = calls
            units.append(u)
    doc = {"header": header_dict(__file__, named=[ck]), "n_units": len(units), "wall_s": time.perf_counter() - t0,
           "units": units}
    with gzip.open(out_p, "wt") as fh:
        json.dump(doc, fh)
    print(f"{len(units)} units, {sum(len(u['calls']) for u in units)} calls, {doc['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
