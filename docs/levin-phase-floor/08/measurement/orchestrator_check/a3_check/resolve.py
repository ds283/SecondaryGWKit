import json, hashlib, sys, math, glob
from fractions import Fraction as F
S="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/scripts"
sys.path.append(S)
import ray.cloudpickle as cp
import AdaptiveLevin.levin_quadrature as LQ
from tools.filon_reference import production_edges
import a2_loader_08 as A2L
CR=A2L.load("checkrepro_a2")
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
fx=float.fromhex
rec_d=json.load(open(B+"out/bm/carriers/carrier_h-1e-8-0-33853_4_0x1.34160a3e0d67fp+4.json"))
r48=json.load(open(glob.glob(B+"out/bm_ref48/*/carrier_h-1e-8-0-33853_4_0x1.34160a3e0d67fp+4.json")[0]))
cap=json.load(open(B+"out/replays/tree/cap_h-1e-8-0-33853_g4.json"))["capture"]
f=open(cap["path"],"rb"); f.seek(cap["offset"]); b=f.read(cap["length"]); assert hashlib.sha256(b).hexdigest()==cap["sha256"]
rec=cp.loads(b)
kw=dict(rec["kw"]); kw["rtol"]=fx(cap["census"]["rtol"]); kw["atol"]=fx(cap["census"]["atol"])
C=CR.CallContext.__new__(CR.CallContext); CR.CallContext.__init__(C,LQ,rec,kw)
def solve(span, order):
    return LQ._adaptive_levin_subregion(span, C.f, C.A, id_label=C.id_label, chebyshev_order=order, rtol=C.rtol,
        notify_label=C.notify_label, build_p_sample=False, diagnostics_path=LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH,
        vectorize_cache=C.cache, force_direct=False, guard_rates=C.guard_rates, guard_sign_change_phases=C.guard_sign_change_phases)
cen=rec_d["census"]; a,bb=fx(cen["start"]),fx(cen["end"])
def levels(order):
    c=(bb+a)/2; cL,cR=(c+a)/2,(bb+c)/2
    P=solve((a,bb),order)["value"]; L=solve((a,c),order)["value"]; R=solve((c,bb),order)["value"]
    q=[solve(s,order)["value"] for s in ((a,cL),(cL,c),(c,cR),(cR,bb))]
    return P, L+R, (q[0]+q[1])+(q[2]+q[3])
N=C.N; print("N",N, "rtol", C.rtol)
P,Hh,Q=levels(N)
print("repro V_P", P.hex()==cen["value_own"], "Q", Q.hex()==cen["value"], "d1", float(abs(P-Hh)).hex()==cen["delta1"])
P2,H2,Q2=levels(2*N)
o=rec_d["orders"][str(2*N)]
print("2N Q", Q2.hex(), o["Q"], Q2.hex()==o["Q"], "V_P", P2.hex()==o["V_P"])
E=sorted(set(float(e) for e in production_edges(rec)[0])); kn=[e for e in E if a<e<bb]
brk=[a]+kn+[bb]
vals=[]; routes={"cc":0,"levin":0}
for pa,pb in zip(brk[:-1],brk[1:]):
    d=solve((pa,pb),N); vals.append(d["value"]); routes["cc" if d.get("is_direct") else "levin"]+=1
K=math.fsum(vals)
print("knots",len(kn),"K route", K.hex(), rec_d["knots"]["intervals"]["route"]["value"], K.hex()==rec_d["knots"]["intervals"]["route"]["value"], routes)
Rf=F(fx(r48["ref48"])); D=F(fx(cen["budget_err"]))
for nm,v in (("Q",Q),("Q2N",Q2),("K",K)):
    print(f"  |te_{nm}|/e' = {float(abs(F(v)-Rf)/D):.6g}")
print("  SKS |K-Q|/e' =", float(abs(F(K)-F(Q))/D))
