# independent replay of three calls at the worktree's module vs 07d census checkpoint
import json, hashlib, sys, time
import ray.cloudpickle as cp
import ray
sys.path.append("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts")
M="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/replays/tree/"
CK="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl"
import AdaptiveLevin.levin_quadrature as LQ
src=open(LQ.__file__,"rb").read(); print("module", LQ.__file__, hashlib.sha256(src).hexdigest()[:16])
picks=[("cap_h-1e-8-0-33853_g4.json","h-1e-8-0-33853","calls",4),
       ("a2_d_h-1e-7-0-12634_a20.json","h-1e-7-0-12634","other_calls",20),
       ("a2_R_c-1e-7-0-12688-1.json","h-1e-7-0-12688","calls",1)]
want={p[1] for p in picks}; ck={}
for line in open(CK):
    r=json.loads(line)
    if r["unit"] in want: ck[r["unit"]]=r["data"]
for fn,unit,key,idx in picks:
    cap=json.load(open(M+fn))["capture"]
    blob=open(cap["path"],"rb"); blob.seek(cap["offset"]); b=blob.read(cap["length"])
    assert hashlib.sha256(b).hexdigest()==cap["sha256"]
    rec=cp.loads(b)
    c=[c for c in ck[unit][key] if c["index"]==idx][0]
    cs=[x["hex"] for x in c["x_span"]]
    rs=[float(x).hex() for x in rec["x_span"]]
    kw=dict(rec["kw"]); kw["rtol"]=float(c["rtol"]); kw["atol"]=float(c["atol"])
    t=time.time()
    res=LQ.adaptive_levin_sincos(rec["x_span"],rec["f"],rec["theta"],**kw)
    w=time.time()-t
    got=dict(value=float(res["value"]).hex(),abserr=float(res["abserr"]).hex(),converged=bool(res["converged"]),
             num_regions=int(res["num_regions"]),max_depth=max(r.depth for r in res["regions"]),
             num_subregion_solves=res.get("num_subregion_solves"))
    exp=dict(value=c["value"]["hex"],abserr=c["abserr"]["hex"],converged=c["converged"],num_regions=c["num_regions"],
             max_depth=c["max_depth"],num_subregion_solves=c.get("num_subregion_solves"))
    print(fn, unit, key, idx, "span_eq", cs==rs, "label_eq", rec.get("notify_label")==c.get("notify_label"), f"wall {w:.2f}s")
    for k in got: print("   ",k, got[k], exp[k], "OK" if got[k]==exp[k] else "DIFF")
print("ray init", ray.is_initialized())
