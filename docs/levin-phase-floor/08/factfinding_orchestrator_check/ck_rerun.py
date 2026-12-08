"""08 Part D, orchestrator check (note §D.2) item 2, from stdin on the Mac Studio, read-only: the orchestrator's own
re-runs of the cap unit (var/levin-phase-floor-08/factfinding_orchestrator_check/cap20, cap28) compared, call by call
and key by key at every depth (timing keys skipped: 'elapsed', '*_s', 'recorded', 'worker_pid', 'compute_time'),
cap 20 with Part C's census record and cap 28 with the agent's d-cap28 record."""
import json
B = "/Users/ds283/Documents/Code/SecondaryGWKit/var/"
U = "h-1e-8-0-12783"
TIM = lambda k: k in ("elapsed", "recorded", "worker_pid", "compute_time") or k.endswith("_s")  # noqa: E731
def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if TIM(k):
                continue
            out += diff(a.get(k), b.get(k), f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(path)
    return out
for line in open(B + "runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"):
    if f'"{U}"' in line[:200]:
        d = json.loads(line)
        if d.get("unit") == U:
            cen = d["data"]; break
def unit(path):
    return next(json.loads(l)["data"] for l in open(path) if json.loads(l)["unit"] == U)
mine20 = unit(B + "levin-phase-floor-08/factfinding_orchestrator_check/cap20/units.jsonl")
mine28 = unit(B + "levin-phase-floor-08/factfinding_orchestrator_check/cap28/units.jsonl")
ag28 = unit(B + "levin-phase-floor-08/factfinding/out/runs/d-cap28/units.jsonl")
skip_top = {"worker", "tree_head", "tree_status_short", "scripts_sha256", "budget_s"}
for name, a, b in (("my cap 20 vs census", mine20, cen), ("my cap 28 vs agent's cap 28", mine28, ag28)):
    a2 = {k: v for k, v in a.items() if k not in skip_top}; b2 = {k: v for k, v in b.items() if k not in skip_top}
    calls = diff(a2.get("calls"), b2.get("calls"), "calls") + diff(a2.get("other_calls"), b2.get("other_calls"), "other_calls")
    rest = diff({k: v for k, v in a2.items() if k not in ("calls", "other_calls")}, {k: v for k, v in b2.items() if k not in ("calls", "other_calls")})
    print(name, "| calls", len(a2["calls"]) + len(a2.get("other_calls") or []), "| differing call paths:", len(calls), calls[:6], "| other differing paths:", rest[:8])
for name, u in (("my cap 20", mine20), ("my cap 28", mine28)):
    c = next(x for x in u["calls"] if x["index"] == 4)
    print(name, "group|4:", c["converged"], c["max_depth"], c["n_at_depth_max"], c["value"]["hex"], c["abserr"]["hex"])
