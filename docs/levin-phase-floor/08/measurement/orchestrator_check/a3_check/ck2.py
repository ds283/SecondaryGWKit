import json
p="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl"
for line in open(p):
    r=json.loads(line)
    if r["unit"]=="h-1e-7-0-12634":
        d=r["data"]
        print([ (k, type(v).__name__, len(v) if hasattr(v,'__len__') else '') for k,v in d.items() if isinstance(v,(list,dict))])
        for key in d:
            if isinstance(d[key],list) and d[key] and isinstance(d[key][0],dict) and "x_span" in d[key][0]:
                print(key, len(d[key]))
                for c in d[key][:25]:
                    print("  ", c.get("index"), c.get("regime"), c.get("group"), c.get("kind"), c["x_span"]["hex"] if isinstance(c["x_span"],dict) else [x["hex"] for x in c["x_span"]], c["value"]["hex"], c["num_regions"])
        break
