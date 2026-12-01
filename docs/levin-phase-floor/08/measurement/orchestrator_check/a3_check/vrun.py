import json, hashlib, sys, importlib.util, time
from fractions import Fraction as F
from decimal import Decimal
sys.path.append("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts")
import ray, ray.cloudpickle as cp
from tools.filon_reference import production_edges
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
vj=json.load(open(B+"state/variants_08.json"))["variants"]
sc=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/measurement/out/tables/scores_07d.json"))["calls"]
rb=json.load(open(B+"out/refs/rb_refs.json"))["calls"]
mods={}
for V in ("VKR","VKDV"):
    p=vj[V]["path"]; assert hashlib.sha256(open(p,"rb").read()).hexdigest()==vj[V]["sha256"]
    spec=importlib.util.spec_from_file_location(f"chk_{V}", p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); mods[V]=m
fx=float.fromhex
for fn,refkey in (("a2_R_c-1e-7-0-13757-5.json",("a2","R:c-1e-7-0-13757-5")),("cap_h-1e-8-2-21710_g3.json",("rb","2-21710|g3"))):
    tr=json.load(open(B+"out/replays/tree/"+fn)); cap=tr["capture"]
    f=open(cap["path"],"rb"); f.seek(cap["offset"]); b=f.read(cap["length"]); assert hashlib.sha256(b).hexdigest()==cap["sha256"]
    rec=cp.loads(b)
    kw=dict(rec["kw"]); kw["rtol"]=fx(tr["rtol"]); kw["atol"]=fx(tr["atol"])
    lo,hi=min(rec["x_span"]),max(rec["x_span"])
    kn=[e for e in sorted(set(float(x) for x in production_edges(rec)[0])) if lo<e<hi]
    ref=F(Decimal(sc[refkey[1]]["ref"] if refkey[0]=="a2" else rb[refkey[1]]["reference_30"]))
    for V,m in mods.items():
        t=time.time()
        res=m.adaptive_levin_sincos(rec["x_span"],rec["f"],rec["theta"],knots=kn,**kw)
        w=time.time()-t
        ag=json.load(open(B+f"out/replays/{V}/"+fn))["replay"]
        v,a=float(res["value"]).hex(),float(res["abserr"]).hex()
        print(fn,V,f"{w:.1f}s","value eq",v==ag["value"],"abserr eq",a==ag["abserr"],"nreg",res["num_regions"],ag["num_regions"],"conv",res["converged"],
              "ratio",float(abs(F(fx(v))-ref)/F(fx(a))), "refusals",res.get("num_08_refusals"),"redecl",res.get("num_08_redeclared"))
print("ray", ray.is_initialized())
