"""levin-phase-floor 09 Part A: the remedy's projection from the A-run's own timings.

For the R3a units of state/units_remedy_09.json, sums each worker group's wall_s
(plus its largest rebuild_s) in each A-run, and schedules the groups onto WORKERS
workers longest-first. The remedy's projection is the base makespan times the
nominal factor 1.5 (pessimistic 3.0), the factors stated before the A-run.
"""

import collections
import heapq
import json
import sys
from pathlib import Path

Z = Path(__file__).resolve().parents[1]
WORKERS = 5
NOMINAL, PESSIMISTIC = 1.5, 3.0


def main():
    U = {x["unit"] for x in json.load(open(Z / "state/units_remedy_09.json"))["units"]}
    out = {}
    for run in ["a-run-base", "a-run-b", "a-run-c"]:
        g = collections.defaultdict(float)
        rb = {}
        st = collections.Counter()
        m = 0
        for line in open(Z / f"out/runs/{run}/units.jsonl"):
            r = json.loads(line)
            d = r["data"]
            if d["unit"] not in U:
                continue
            m += 1
            st[d["status"]] += 1
            g[r["worker"]] += d["wall_s"]
            rb[r["worker"]] = max(rb.get(r["worker"], 0.0), d.get("rebuild_s") or 0.0)
        tot = {w: g[w] + rb[w] for w in g}
        h = [0.0] * WORKERS
        for _, t in sorted(tot.items(), key=lambda x: -x[1]):
            heapq.heappush(h, heapq.heappop(h) + t)
        out[run] = {
            "units": m,
            "status": dict(st),
            "sum_wall_s": sum(g.values()),
            "sum_rebuild_s": sum(rb.values()),
            "makespan_s": max(h),
            "largest_group_s": max(tot.values()),
        }
        print(run, json.dumps(out[run]))
    base = out["a-run-base"]["makespan_s"]
    proj = {"nominal_s": NOMINAL * base, "pessimistic_s": PESSIMISTIC * base}
    print("projection", json.dumps(proj))
    if len(sys.argv) > 1:
        json.dump({"runs": out, "projection": proj}, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
