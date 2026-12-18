"""handover prompt 26 section 3.2, before the run: the calls to reference and the projection.
Reads out/replay/*.jsonl (every replayed row, its group calls with cycles, knots and captures) and state/sample.json.
The calls (state/rules.md section 4): for the 7 sampled rows, every group call of every sub-interval touching a declared
point, and every failing group; and, the supplement (state/rules_refs.md), every failing group of the 65 True->False
rows. The cost model is from the probes of out/refs_timing/ (the log gives them):
  replay of the call 1x and reference (a) 4x the call's production wall time;
  FCC (both resolutions) 1.05 cpu-s per segment;
  QAWO (both resolutions) 0.9 cpu-s per segment + 1.65e-5 cpu-s per cycle.
QAWO readings are taken for a call only when their projected cost is at most QAWO_CAP cpu-s (state/rules_refs.md).
Writes state/refs_plan.json and state/jobs_refs.json and prints the projection. Usage: python plan_refs26.py"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QAWO_CAP = 3600.0
WORKERS = 6

sample = json.loads((ROOT / "state" / "sample.json").read_text())
role = {tuple(r["key"]): r["role"] for r in sample["rows"]}
rows = {}
for p in sorted((ROOT / "out" / "replay").glob("*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        rows[tuple(r["key"])] = r
calls = []
for key, r in rows.items():
    for c in r.get("calls", []):
        if c.get("kind") != "group" or "capture" not in c:
            continue
        failing = not c["converged"]
        in_sample = key in role
        if not (in_sample or failing):
            continue  # a captured call of a 'failing'-mode row that is not failing cannot occur; kept for safety
        n_seg = c["n_knots"] + 1
        fcc = 1.05 * n_seg
        qawo = 0.9 * n_seg + 1.65e-5 * c["cycles"]
        take_qawo = qawo <= QAWO_CAP
        cost = 5.0 * c["wall"] + fcc + (qawo if take_qawo else 0.0)
        calls.append(dict(key=list(key), role=role.get(key, "TF-supplement"), capture=c["capture"],
                          group=c["group"], label=c["label"], failing=failing, cycles=c["cycles"], n_segments=n_seg,
                          readings="qawo1,qawo2,fcc1,fcc2" if take_qawo else "fcc1,fcc2", cost=cost,
                          qawo_projected=qawo))
calls.sort(key=lambda c: -c["cost"])
total = sum(c["cost"] for c in calls)
# longest-processing-time schedule on WORKERS processes, for the wall-clock projection
loads = [0.0] * WORKERS
for c in calls:
    i = loads.index(min(loads))
    loads[i] += c["cost"]
print(f"calls: {len(calls)} (sample {sum(1 for c in calls if c['role'] != 'TF-supplement')}, supplement "
      f"{sum(1 for c in calls if c['role'] == 'TF-supplement')}); failing {sum(c['failing'] for c in calls)}")
print(f"with QAWO: {sum(1 for c in calls if 'qawo' in c['readings'])}; FCC only: "
      f"{sum(1 for c in calls if 'qawo' not in c['readings'])}")
print(f"projected cpu {total / 3600:.2f} h; wall on {WORKERS} processes {max(loads) / 3600:.2f} h (unloaded machine)")
print(f"QAWO omitted would have cost {sum(c['qawo_projected'] for c in calls if 'qawo' not in c['readings']) / 3600:.1f} cpu-h")
cyc = sorted(c["cycles"] for c in calls)
print(f"cycles: min {cyc[0]:.3g}, median {cyc[len(cyc) // 2]:.3g}, max {cyc[-1]:.3g}")
(ROOT / "state" / "refs_plan.json").write_text(json.dumps(dict(qawo_cap=QAWO_CAP, workers=WORKERS, calls=calls,
                                                                projected_cpu_s=total,
                                                                projected_wall_s=max(loads)), indent=1))
jobs = []
for i, c in enumerate(calls):
    name = Path(c["capture"]).stem
    jobs.append(dict(name=name, cmd=["venv/bin/python", "-B", "var/handover-26/scripts/refs26.py",
                                     f"var/handover-26/{c['capture']}", f"var/handover-26/out/refs/{name}.json",
                                     "--readings", c["readings"]],
                     log=f"var/handover-26/logs/refs/{name}.out"))
(ROOT / "out" / "refs").mkdir(parents=True, exist_ok=True)
(ROOT / "logs" / "refs").mkdir(parents=True, exist_ok=True)
(ROOT / "state" / "jobs_refs.json").write_text(json.dumps(dict(concurrency=WORKERS, jobs=jobs), indent=1))
