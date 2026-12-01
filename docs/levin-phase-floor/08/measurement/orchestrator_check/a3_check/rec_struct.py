import json
R="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/replays/tree/"
for f in ["cap_h-1e-8-0-33853_g4.json","a2_R_a_R1-x007-7.json"]:
    d=json.load(open(R+f))
    print(f, {k:(v if not isinstance(v,(dict,list)) else type(v).__name__) for k,v in d.items() if k not in("header",)})
    print(" capture", json.dumps(d["capture"])[:1500])
    print(" source", d["source"]); print(" replay", d["replay"])
