import json, math, hashlib, sys, collections
import numpy as np
sys.path.append("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts")
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
z=np.load(B+"out/bc_trusted_leaves.npz")
call=z["call"]; ka=z["knots_all"]; rt=z["rtol"]; kind=z["kind"]; V=z["V"]; be=z["budget_err"]
def kb(n):
    return "unread" if n<0 else "0" if n==0 else "1-4" if n<5 else "5-19" if n<20 else "20-59" if n<60 else "60+"
kbs=np.array([kb(int(n)) for n in ka])
print("n leaves", len(call), "n calls", len(np.unique(call)))
print("kband col agrees with own banding:", bool((kbs==z["kband"]).all()))
c=collections.Counter(zip(kbs,kind,rt))
for b in ["0","1-4","5-19","20-59","60+","unread"]:
    print(b, [(k, c[(b,k,"1e-7")], c[(b,k,"1e-8")]) for k in "ga"])
vp=V/math.pi
print("Vpi col eq V/pi:", bool(np.array_equal(vp, z["Vpi"])), "min V/pi", vp.min())
calls=json.load(open(B+"out/bc_calls.json"))["calls"]
abserr=np.array([float.fromhex(x["abserr"]) for x in calls])
# share>=0.9 per (band,kind,rtol)
agg=collections.defaultdict(float)
for i,b in zip(range(len(call)),kbs): pass
keyarr=np.char.add(np.char.add(kbs.astype(str),"|"),call.astype(str))
from collections import defaultdict
s=defaultdict(list)
order=np.lexsort((call,kbs))
tot=collections.Counter(); hi=collections.Counter()
import itertools
for (b,ci),grp in itertools.groupby(order, key=lambda j:(kbs[j],int(call[j]))):
    g=list(grp)
    sh=math.fsum(be[j] for j in g)/abserr[ci]
    k=(b,calls[ci]["kind"],calls[ci]["rtol"])
    tot[k]+=1
    if sh>=0.9: hi[k]+=1
for k in sorted(tot): print(k, tot[k], hi[k])
# locate two calls
want={("h-1e-8-0-33853",4,"g"),("h-1e-7-0-12688",1,"g")}
idx={ (x["uid"],x["index"],x["kind"]):i for i,x in enumerate(calls) if (x["uid"],x["index"],x["kind"]) in want}
print(idx)
json.dump({str(k):int(v) for k,v in idx.items()}, sys.stderr)
for k,ci in idx.items():
    m=np.where(call==ci)[0]
    print(k, "n trusted levin", len(m), [(z["start"][j].hex(), z["end"][j].hex(), int(ka[j])) for j in m][:40])
