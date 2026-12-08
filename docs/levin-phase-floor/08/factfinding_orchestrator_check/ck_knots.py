import json
B = "/Users/ds283/Documents/Code/SecondaryGWKit/"
CK = B + "var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
U = "h-1e-8-0-12783"
for line in open(CK):
    if f'"{U}"' in line[:200]:
        d = json.loads(line)
        if d.get("unit") == U:
            cen = d["data"]; break
rec = [json.loads(l) for l in open(B + "var/levin-phase-floor-08/factfinding/out/runs/d-cap20/units.jsonl")]
r = next(x["data"] for x in rec if x["unit"] == U)
a, b = cen["calls"][0]["knots_08"], r["calls"][0]["knots_08"]
print("census:", json.dumps(a)[:700]); print("cap20 :", json.dumps(b)[:700])
if isinstance(a, dict) and isinstance(b, dict):
    print("keys differing:", sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)))
