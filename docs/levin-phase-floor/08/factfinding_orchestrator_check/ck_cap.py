"""08 Part D, orchestrator check (note §D.2) item 2, read-only from stdin on the Mac Studio: the agent's cap-20 and
cap-28 records of the cap unit compared, call by call, with Part C's census record (every key but timing)."""
import json
B = "/Users/ds283/Documents/Code/SecondaryGWKit/"
CK = B + "var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
FD = B + "var/levin-phase-floor-08/factfinding/out/runs/"
U = "h-1e-8-0-12783"
cen = None
for line in open(CK):
    if f'"{U}"' in line[:200]:
        d = json.loads(line)
        if d.get("unit") == U:
            cen = d["data"]
            break
TIM = lambda k: k == "elapsed" or k.endswith("_s") or k in ("recorded", "worker_pid")  # noqa: E731
def calls(u):
    return {(kind, c["index"]): c for kind, lst in (("group", u.get("calls") or []), ("analytic", u.get("other_calls") or [])) for c in lst}
C = calls(cen)
for cap in ("d-cap20", "d-cap22", "d-cap24", "d-cap28"):
    rec = [json.loads(l) for l in open(FD + cap + "/units.jsonl")]
    r = next(x["data"] for x in rec if x["unit"] == U)
    R = calls(r)
    diff = {}
    for k in C:
        ks = sorted(kk for kk in set(C[k]) | set(R.get(k, {})) if not TIM(kk) and C[k].get(kk) != R.get(k, {}).get(kk))
        if ks:
            diff[f"{k[0]}|{k[1]}"] = ks
    c4 = R[("group", 4)]
    req = max(c4["atol"], c4["rtol"] * abs(float.fromhex(c4["value"]["hex"])))
    print(cap, "calls", len(R), "missing", len(set(C) - set(R)), "calls differing:", len(diff),
          "| keys differing outside group|4:", sorted({kk for k, v in diff.items() if k != "group|4" for kk in v}),
          "| group|4:", c4["converged"], c4["max_depth"], c4["n_at_depth_max"], f'{float.fromhex(c4["abserr"]["hex"]) / req:.6f}',
          c4["value"]["hex"], c4["abserr"]["hex"])
