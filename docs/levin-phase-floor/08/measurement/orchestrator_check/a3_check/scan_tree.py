import json,glob,collections
R="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/replays/tree/"
c=collections.Counter(); ex={}
for f in sorted(glob.glob(R+"*.json")):
    d=json.load(open(f))
    cap=d["capture"]
    if "census" in cap and isinstance(cap["census"],dict):
        k=("cap",cap["census"].get("kind"))
    else:
        k=("a2",cap.get("set"), (cap.get("census") or "")[:1])
    c[k]+=1
    ex.setdefault(k,[]).append((f.split("/")[-1], cap.get("census") if not isinstance(cap.get("census"),dict) else cap["unit"]+"#"+str(cap["index"]), d["replay"]["num_regions"], d["wall_s"]))
for k,v in sorted(c.items(),key=str): 
    print(k,v)
    for e in ex[k][:3]: print("   ",e[0],e[1],e[2],float.fromhex(e[3]) if isinstance(e[3],str) else e[3])
