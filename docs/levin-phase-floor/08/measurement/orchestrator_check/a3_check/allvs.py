import json,glob,collections
M="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/replays/tree/"
CK="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl"
need=collections.defaultdict(list)
recs=[]
for f in glob.glob(M+"*.json"):
    d=json.load(open(f)); cap=d["capture"]
    if isinstance(cap.get("census"),dict): unit,key,idx=cap["unit"],"calls",cap["index"]
    else:
        s=cap["census"]
        if not s.startswith("h-"): recs.append((f,None,None,None,d)); continue
        unit,ci=s.split("|"); key="calls" if ci[0]=="g" else "other_calls"; idx=int(ci[1:])
    recs.append((f,unit,key,idx,d))
units={r[1] for r in recs if r[1]}
ck={}
for line in open(CK):
    r=json.loads(line)
    if r["unit"] in units: ck[r["unit"]]=r["data"]
cnt=collections.Counter(); bad=[]
for f,unit,key,idx,d in recs:
    if unit is None: cnt["no census ref"]+=1; print("noref",f.split("/")[-1],d["capture"].get("census")); continue
    c=[c for c in ck[unit][key] if c["index"]==idx][0]
    g=d["replay"]
    rt_eq = float.fromhex(d["rtol"])==float(c["rtol"]) and float.fromhex(d["atol"])==float(c["atol"])
    eq = g["value"]==c["value"]["hex"] and g["abserr"]==c["abserr"]["hex"] and g["converged"]==c["converged"] and g["num_regions"]==c["num_regions"] and g["max_depth"]==c["max_depth"]
    cnt[("tol_eq",rt_eq,"eq",eq)]+=1
    if not eq: bad.append((f.split("/")[-1],unit,key,idx,rt_eq))
print(len(recs),cnt); print(bad[:20])
