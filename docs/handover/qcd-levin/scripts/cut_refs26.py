"""handover prompt 26 section 3.2: the cut of the reference run to the 6-hour limit (state/rules_cut.md).
Reads state/refs_plan.json (plan_refs26.py). Keeps the rule's sample whole (state/rules.md section 4: its 3 rows and 4
controls, 104 calls); then adds the supplement's rows (state/rules_refs.md A2), whole rows at a time, in the order:
the rows sorted by section 1's order (key components as doubles, k first), then taken round-robin across k (the
first row of the smallest k, the first of the next k, ..., then the second of each k, ...), as long as the projected
wall time on 6 processes (longest-processing-time schedule) times MARGIN is at most LIMIT. The first row that does
not fit ends the walk. Writes state/refs_plan_cut.json and state/jobs_refs.json, and prints the cut.
Usage: python cut_refs26.py"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT_H = 6.0
MARGIN = 1.2
WORKERS = 6

P = json.loads((ROOT / "state" / "refs_plan.json").read_text())
C = P["calls"]


def wall_h(cs):
    loads = [0.0] * WORKERS
    for x in sorted((c["cost"] for c in cs), reverse=True):
        i = loads.index(min(loads))
        loads[i] += x
    return max(loads) / 3600.0


def order_key(key):
    return [float.fromhex(x) for x in key]


sample = [c for c in C if c["role"] != "TF-supplement"]
sup = [c for c in C if c["role"] == "TF-supplement"]
rows = sorted({tuple(c["key"]) for c in sup}, key=order_key)
by_k = {}
for r in rows:
    by_k.setdefault(float.fromhex(r[0]), []).append(r)
ks = sorted(by_k)
rr = []
depth = 0
while any(depth < len(by_k[k]) for k in ks):
    for k in ks:
        if depth < len(by_k[k]):
            rr.append(by_k[k][depth])
    depth += 1

kept = list(sample)
kept_rows, cut_rows = [], []
for i, r in enumerate(rr):
    trial = kept + [c for c in sup if tuple(c["key"]) == r]
    if wall_h(trial) * MARGIN <= LIMIT_H:
        kept = trial
        kept_rows.append(r)
    else:
        cut_rows = rr[i:]
        break
cut_calls = [c for c in sup if tuple(c["key"]) in set(cut_rows)]
print(f"sample: {len(sample)} calls, projected wall {wall_h(sample):.2f} h")
print(f"supplement: {len(rows)} rows, {len(sup)} calls; kept {len(kept_rows)} rows "
      f"({len(kept) - len(sample)} calls), cut {len(cut_rows)} rows ({len(cut_calls)} calls)")
for k in ks:
    kr = [r for r in kept_rows if float.fromhex(r[0]) == k]
    print(f"  k={k:.4g}: supplement rows {len(by_k[k])}, kept {len(kr)}")
w = wall_h(kept)
print(f"kept: {len(kept)} calls, projected cpu {sum(c['cost'] for c in kept) / 3600:.2f} h, wall {w:.2f} h, "
      f"x{MARGIN} = {w * MARGIN:.2f} h (limit {LIMIT_H} h)")
print(f"failing calls kept: {sum(c['failing'] for c in kept)} of {sum(c['failing'] for c in C)}")
kept.sort(key=lambda c: -c["cost"])
(ROOT / "state" / "refs_plan_cut.json").write_text(json.dumps(dict(
    limit_h=LIMIT_H, margin=MARGIN, workers=WORKERS, supplement_order=[list(r) for r in rr],
    kept_rows=[list(r) for r in kept_rows], cut_rows=[list(r) for r in cut_rows], calls=kept,
    cut_calls=cut_calls, projected_wall_s=w * 3600, projected_cpu_s=sum(c["cost"] for c in kept)), indent=1))
jobs = []
for c in kept:
    name = Path(c["capture"]).stem
    jobs.append(dict(name=name, cmd=["venv/bin/python", "-B", "var/handover-26/scripts/refs26.py",
                                     f"var/handover-26/{c['capture']}", f"var/handover-26/out/refs/{name}.json",
                                     "--readings", c["readings"]],
                     log=f"var/handover-26/logs/refs/{name}.out"))
(ROOT / "state" / "jobs_refs.json").write_text(json.dumps(dict(concurrency=WORKERS, jobs=jobs), indent=1))
