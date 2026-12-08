"""08 Part D, orchestrator check (note §D.2) item 5, read-only from stdin on the Mac Studio: every referenced call of
D-rtol re-scored from Part C's census checkpoint in exact Fractions against the references Part C's records hold (as
gathered in the agent's state/refs_d.json), paired by rtol; and 20 rows' |T7 - T8|/e7 read from the agent's
out/analysis/rtol_pairs_d.json for comparison with the orchestrator's own exact values. SAMPLE (rows) on argv[1]."""
import json
import sys
from decimal import Decimal
from fractions import Fraction as F

B = "/Users/ds283/Documents/Code/SecondaryGWKit/"
CK = B + "var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
FD = B + "var/levin-phase-floor-08/factfinding/"
refs = json.load(open(FD + "state/refs_d.json"))["refs"]
want = set(refs)
units = {n.split("|")[0] for n in want}
vals = {}
for line in open(CK):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get("unit") not in units:
        continue
    u = d["data"]
    for kind, lst in (("group", u.get("calls") or []), ("analytic", u.get("other_calls") or [])):
        for c in lst:
            n = f"{d['unit']}|{kind}|{c['index']}"
            if n in want:
                vals[n] = (F(float.fromhex(c["value"]["hex"])), F(float.fromhex(c["abserr"]["hex"])), c["converged"])
out, agree, mism = {}, 0, []
for n, lst in refs.items():
    r = next((x for x in lst if x.get("ref") is not None), None)
    if r is None or n not in vals:
        continue
    v, e, cv = vals[n]
    ratio = abs(v - F(Decimal(r["ref"]))) / e
    out[n] = (float(ratio), cv)
    rep = r.get("ratio_reported")
    if rep is not None and abs(float(ratio) - rep) <= 1e-9 * max(1.0, rep):
        agree += 1
    elif rep is not None:
        mism.append((n, float(ratio), rep))
pairs = []
for n in out:
    if n.startswith("h-1e-7-"):
        m = n.replace("h-1e-7-", "h-1e-8-", 1)
        if m in out:
            pairs.append((n, out[n], out[m]))
hon = lambda x: x[0] <= 1  # noqa: E731
print(json.dumps({"refs_with_value": len(out), "agree_with_reported": agree, "mismatch": mism[:10], "n_mismatch": len(mism),
                  "pairs": len(pairs), "honest_7": sum(hon(a) for _, a, _ in pairs), "honest_8": sum(hon(b) for _, _, b in pairs),
                  "max_7": max(a[0] for _, a, _ in pairs), "max_8": max(b[0] for _, _, b in pairs),
                  "ratio7_gt_ratio8": sum(a[0] > b[0] for _, a, b in pairs)}, indent=1))
rp = json.load(open(FD + "out/analysis/rtol_pairs_d.json"))
print("RTOL_PAIRS_KEYS", list(rp.keys())[:10] if isinstance(rp, dict) else type(rp))
sample = json.loads(sys.argv[1])
rows = rp.get("rows") if isinstance(rp, dict) else rp
if isinstance(rows, dict):
    print(json.dumps({r: rows.get(r) for r in sample}, default=str)[:4000])
elif isinstance(rows, list):
    idx = {str(x.get("row")): x for x in rows if isinstance(x, dict)}
    print(json.dumps({r: idx.get(r) for r in sample}, default=str)[:4000])
