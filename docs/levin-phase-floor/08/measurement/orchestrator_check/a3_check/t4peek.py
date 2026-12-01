import json,sys
sys.path.insert(0,"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts")
from prov08 import PARTA_07D, TREE
print(PARTA_07D, TREE)
sc=json.load(open(PARTA_07D/"out"/"tables"/"scores_07d.json"))["calls"]
k=next(iter(sc)); print(len(sc), k, json.dumps(sc[k])[:600])
r7=json.load(open(TREE/"docs/levin-phase-floor/07d/refs7/out/scores.json"))["calls"]; print(len(r7), json.dumps(r7[0])[:800])
rb=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/refs/rb_refs.json"))
print(rb.keys()); k=next(iter(rb["calls"])); print(len(rb["calls"]),k,json.dumps(rb["calls"][k])[:800])
