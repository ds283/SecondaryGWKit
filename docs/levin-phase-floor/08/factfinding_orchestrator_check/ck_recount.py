"""08 Part D, orchestrator check (note §D.2), read-only, from stdin on the Mac Studio: recount D-cap's population,
D-atol's record level, D-conv's unconverged calls and rows, and D-rtol's row comparison, straight from Part C's census
checkpoint (not the agent's index), in exact Fractions. Prints JSON."""
import json
import random
from collections import Counter
from fractions import Fraction as F

CK = "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
H = lambda x: F(float.fromhex(x["hex"])) if isinstance(x, dict) else F(x)  # noqa: E731
cap, unconv, atol = [], [], Counter()
rows = {}
ref_vals = {}
for line in open(CK):
    try:
        d = json.loads(line)
    except Exception:
        continue
    u = d.get("data") or {}
    if not u or "calls" not in u:
        continue
    rt = u["rtol"]
    res = u.get("result") or {}
    if res:
        rows[(u["row"], rt)] = {k: res[k]["hex"] if isinstance(res.get(k), dict) else res.get(k)
                                for k in ("total", "total_abserr", "total_converged")}
    for kind, lst in (("group", u.get("calls") or []), ("analytic", u.get("other_calls") or [])):
        for c in lst:
            name = f"{d['unit']}|{kind}|{c['index']}"
            if c.get("n_at_depth_max"):
                cap.append(name)
            v, e = H(c["value"]), (H(c["abserr"]) if c.get("abserr_finite", True) else None)
            a, r = F(c["atol"]), F(c["rtol"])
            rv = r * abs(v)
            key = (rt, kind)
            atol[key + ("calls",)] += 1
            if a > rv:
                atol[key + ("atol_larger",)] += 1
            if e is not None and e <= rv:
                atol[key + ("abserr_le_rtolv",)] += 1
            if e is not None and rv < e <= a:
                atol[key + ("decides",)] += 1
            if not c["converged"]:
                unconv.append({"call": name, "rtol": rt, "over": float(e / max(a, rv)) if e is not None else None,
                               "phase_limited": c.get("phase_limited"), "node_limited": c.get("node_limited"),
                               "n_at_depth_max": c.get("n_at_depth_max"),
                               "chase_stopped": c.get("num_chase_stopped_leaves"),
                               "untrusted": c.get("num_untrusted_regions"), "abserr_finite": c.get("abserr_finite"),
                               "budget": {k: c["budget"].get(k) for k in ("num_floor_limited", "num_at_depth_max", "num_untrusted_found")} if isinstance(c.get("budget"), dict) else None})
rowstat = Counter()
for (row, rt), x in rows.items():
    if x["total_converged"] is False:
        rowstat[(rt, "total_converged_false")] += 1
    t, e = F(float.fromhex(x["total"])), F(float.fromhex(x["total_abserr"]))
    if e > F(float(rt)) * abs(t):
        rowstat[(rt, "abserr_gt_rtol_total")] += 1
ratios = []
for row in sorted({r for r, _ in rows}):
    a, b = rows.get((row, "1e-7")), rows.get((row, "1e-8"))
    if not a or not b:
        continue
    t7, t8, e7 = (F(float.fromhex(a["total"])), F(float.fromhex(b["total"])), F(float.fromhex(a["total_abserr"])))
    ratios.append((row, abs(t7 - t8) / e7 if e7 else None))
fin = sorted(x for _, x in ratios if x is not None)
rng = random.Random(20261209)
sample = rng.sample(ratios, 20)
print(json.dumps({"cap_population": sorted(cap),
                  "atol": {"|".join(k): v for k, v in sorted(atol.items())},
                  "unconverged": unconv,
                  "rows": {"|".join(k): v for k, v in sorted(rowstat.items())},
                  "rtol_rows": {"n": len(ratios), "n_infinite_or_zero_e7": len(ratios) - len(fin),
                                "median": float(fin[len(fin) // 2]), "p99": float(fin[int(0.99 * (len(fin) - 1))]),
                                "max": float(fin[-1]), "n_gt_1": sum(1 for x in fin if x > 1)},
                  "rtol_sample": [(r, repr(float(x)) if x is not None else None) for r, x in sample]}, indent=1))
