import json, collections
d=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/bm_leaves.json"))
R=d["rows"]; print(len(R))
print(json.dumps(R[0])[:4000])
c=collections.Counter((r.get("source") or r.get("batch"), ) for r in R); print(c)
