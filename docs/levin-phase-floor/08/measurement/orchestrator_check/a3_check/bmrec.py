import json, glob
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/"
f=B+"bm/b1/0_a_10-20_000.json"
d=json.load(open(f))
def sh(o,dep=0,maxd=3):
    for k,v in o.items():
        if isinstance(v,dict):
            print("  "*dep+k, "{", len(v)); 
            if dep<maxd: sh(v,dep+1,maxd)
        elif isinstance(v,list): print("  "*dep+k, "[", len(v), json.dumps(v)[:150])
        else: print("  "*dep+k, repr(v)[:150])
sh(d)
print(sorted(glob.glob(B+"bm/carriers/*"))[:5], len(glob.glob(B+"bm/carriers/*")))
print([x for x in glob.glob(B+"bm/carriers/*") if "33853" in x][:10])
