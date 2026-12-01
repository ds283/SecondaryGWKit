import json, glob, collections
import numpy as np
from fractions import Fraction as F
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
fx=float.fromhex
r48files=glob.glob(B+"out/bm_ref48/*/*.json")
names=collections.Counter(p.split("/")[-1] for p in r48files)
print("ref48 records", len(r48files), "dup names", [n for n,c in names.items() if c>1][:5])
rows={r["id"]:r for r in json.load(open(B+"out/bm_leaves.json"))["rows"]}
z=np.load(B+"out/bc_trusted_leaves.npz")
def find(id_):
    fn=id_.replace('|','_').replace(':','_').replace('#','_')+".json"
    p=glob.glob(B+"out/bm/*/"+fn); assert len(p)==1,(id_,p)
    q=[x for x in r48files if x.endswith("/"+fn)]
    return json.load(open(p[0])), (json.load(open(q[0])) if q else None)
ids=["carrier|h-1e-8-0-33853|4|0x1.34160a3e0d67fp+4","60+|g|20-60#014","0|a|60-1e3#139"]
# find actual carrier id
cid=[k for k in rows if "33853" in k and "1e-8" in k]; print(cid)
ids[0]=cid[0]
for id_ in ids:
    d,r48=find(id_)
    lev=d["levels_N"]; cen=d["census"]; ref=d["ref"]
    # census check against npz by span
    s,e=fx(cen["start"]),fx(cen["end"])
    m=np.where((z["start"]==s)&(z["end"]==e))[0]
    npz_ok=[ (z["value_own"][j].hex()==fx(lev["V_P"]).hex(), z["value"][j].hex()==fx(lev["Q"]).hex(), z["delta1"][j].hex()==fx(lev["delta1"]).hex(), z["delta2"][j].hex()==fx(lev["delta2"]).hex(), z["convergence_ratio"][j].hex()==fx(lev["r"]).hex(), z["budget_err"][j].hex()==fx(cen["budget_err"]).hex()) for j in m]
    R=F(fx(ref["ref"])); eps=F(fx(ref["eps_ref"])); rule=ref["rule"]
    settled=(rule=="v4" and ref["v4"]["settled"]) or (rule=="ref48" and not ref["ref48"].get("moving_at_2048"))
    if r48 is not None and not r48.get("moving_at_2048"):
        R,eps,rule,settled=F(fx(r48["ref48"])),F(fx(r48["eps48"])),"ref48b",True
    D=F(fx(cen["budget_err"]))
    teP=F(fx(lev["V_P"]))-R; teQ=F(fx(lev["Q"]))-R
    v = "bounded" if D>=abs(teQ)+eps else "understates" if D<abs(teQ)-eps else "undecided"
    rw=rows[id_]
    print(id_, "npz matches", npz_ok, "rule", rule, "settled", settled, "r48 moving", None if r48 is None else r48.get("moving_at_2048"))
    print("   te_VP", float(teP), rw["te"]["V_P"], float(teP)==rw["te"]["V_P"], " te_Q", float(teQ), rw["te"]["Q"], float(teQ)==rw["te"]["Q"])
    print("   |teQ|/e'", float(abs(teQ)/D), rw["teQ_over_e"], " eps/e'", float(eps/D), rw["eps_over_e"], " verdict", v, rw["verdict_Q"], "v4verdict", rw.get("verdict_Q_v4"))
    print("   shared/d1", float(min((abs(x) for x in (teP, F(fx(lev['halves']))-R, teQ)))/F(fx(lev['delta1']))), rw["shared_over_d1"], "one_sign", rw["one_sign"])
    if r48: print("   r48:", {k:r48[k] for k in ("ref48","eps48","moving_at_2048","change","noise","finest")}, " v4 ref", ref["ref"], ref["eps_ref"])
    k=d.get("knots",{}).get("intervals")
    if k: print("   K route", k["route"]["value"], "K levin", k["levin"]["value"], "n", k["route"]["n_pieces"], k["route"]["routes"])
