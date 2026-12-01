import json,sys
p="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl"
for line in open(p):
    r=json.loads(line)
    if r["unit"]=="h-1e-8-0-33853":
        d=r["data"]
        def sh(o,depth=0):
            if isinstance(o,dict):
                for k,v in o.items():
                    if isinstance(v,(dict,list)):
                        print("  "*depth+k, type(v).__name__, len(v)); 
                        if depth<2: sh(v if isinstance(v,dict) else (v[0] if v else {}),depth+1)
                    else: print("  "*depth+k, repr(v)[:100])
        sh(d)
        break
