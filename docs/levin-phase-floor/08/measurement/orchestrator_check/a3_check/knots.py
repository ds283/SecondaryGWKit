import json, hashlib, sys
import numpy as np
sys.path.append("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts")
import ray.cloudpickle as cp
import AdaptiveLevin.levin_quadrature as LQ
from tools.filon_reference import production_edges
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
z=np.load(B+"out/bc_trusted_leaves.npz")
call=z["call"]
for fn,ci in [("cap_h-1e-8-0-33853_g4.json",148006),("a2_R_c-1e-7-0-12688-1.json",25884)]:
    cap=json.load(open(B+"out/replays/tree/"+fn))["capture"]
    f=open(cap["path"],"rb"); f.seek(cap["offset"]); b=f.read(cap["length"]); assert hashlib.sha256(b).hexdigest()==cap["sha256"]
    rec=cp.loads(b)
    edges,nt=production_edges(rec)
    E=sorted(set(float(e) for e in edges))
    m=np.where(call==ci)[0]
    mine=[sum(1 for e in E if s<e<t) for s,t in zip(z["start"][m],z["end"][m])]
    print(fn, "n_edges",len(E),"tables",nt, "knots equal:", mine==[int(x) for x in z["knots_all"][m]], mine[:10])
    # replay to list trusted levin leaves myself
    kw=dict(rec["kw"])
    if "1e-8" in fn: kw["rtol"]=1e-8
    else: kw["rtol"]=1e-7
    res=LQ.adaptive_levin_sincos(rec["x_span"],rec["f"],rec["theta"],**kw)
    types=set((r.type,r.trusted) for r in res["regions"])
    tl=[(float(r.start).hex(),float(r.end).hex()) for r in res["regions"] if r.trusted is True and str(r.type).lower().startswith("levin")]
    npzs=[(a.hex(),b.hex()) for a,b in zip(z["start"][m],z["end"][m])]
    print("   types",types, "my trusted levin", len(tl), "spans equal npz:", sorted(tl)==sorted(npzs))
