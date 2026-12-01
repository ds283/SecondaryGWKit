import json, os, collections
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/replays/"
codes=["tree","VKR","VKR5","VKD","VKDV","VCKR","VN2R"]
S={c:collections.defaultdict(collections.Counter) for c in codes}
num=lambda x: 0 if x is None else (float.fromhex(x) if isinstance(x,str) else x)
for fn in os.listdir(B+"tree"):
    for c in codes:
        d=json.load(open(B+c+"/"+fn)); cap=d["capture"]
        cen=cap["census"] if isinstance(cap.get("census"),str) else "g"
        k="a" if "|a" in cen else "g"
        s=S[c][k]; s["n"]+=1; s["reg"]+=d["replay"]["num_regions"]; s["solv"]+=num(d.get("num_subregion_solves")); s["wall"]+=num(d["wall_s"])
        s["extra"]+=num((d.get("extra_08") or {}).get("num_08_extra_solves")); s["ref"]+=num((d.get("extra_08") or {}).get("num_08_refusals")); s["chk"]+=num((d.get("extra_08") or {}).get("num_08_checks"))
for c in codes[1:]:
    g,t=S[c]["g"],S["tree"]["g"]; a,ta=S[c]["a"],S["tree"]["a"]
    print(c, "g n",g["n"], f"reg {g['reg']/t['reg']:.3f} solves {g['solv']/t['solv']:.3f} wall {g['wall']/t['wall']:.2f} | a wall {a['wall']/ta['wall']:.3f} | g extra {int(g['extra'])} refusals {int(g['ref'])} of {int(g['chk'])}")
