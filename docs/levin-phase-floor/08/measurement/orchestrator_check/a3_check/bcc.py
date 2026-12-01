import json
d=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/bc_calls.json"))
print(type(d), list(d.keys())[:20] if isinstance(d,dict) else len(d))
for k,v in d.items():
    if isinstance(v,list): print(k,len(v), json.dumps(v[:2])[:800])
    elif isinstance(v,dict): print(k, list(v.keys())[:10], json.dumps(v)[:500])
    else: print(k, v)
