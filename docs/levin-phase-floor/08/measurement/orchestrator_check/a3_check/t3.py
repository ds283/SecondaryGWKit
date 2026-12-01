import json, glob, collections
from fractions import Fraction as F
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
fx=float.fromhex; Fh=lambda h: F(fx(h))
r48={}
for p in glob.glob(B+"out/bm_ref48/*/*.json"):
    d=json.load(open(p)); r48[d["id"]]=d
recs=[json.load(open(p)) for p in glob.glob(B+"out/bm/*/*.json")]
print("records", len(recs))
U=[];Bd=[]; nund=0
for d in recs:
    if d.get("error") or "ref" not in d: continue
    ref=d["ref"]; R=Fh(ref["ref"]); eps=Fh(ref["eps_ref"])
    st=(ref["rule"]=="v4" and ref["v4"]["settled"]) or (ref["rule"]=="ref48" and not ref["ref48"].get("moving_at_2048"))
    x=r48.get(d["id"])
    if x is not None and not x.get("moving_at_2048"): R,eps,st=Fh(x["ref48"]),Fh(x["eps48"]),True
    if not st: continue
    D=Fh(d["census"]["budget_err"]); Q=Fh(d["levels_N"]["Q"]); te=Q-R
    if D>=abs(te)+eps: v="B"
    elif D<abs(te)-eps: v="U"
    else: continue
    sig={}
    k=d.get("knots") or {}
    iv=k.get("intervals")
    sig["SKS"]= None if not iv or iv["route"]["value"] is None else abs(Fh(iv["route"]["value"])-Q)/D
    sig["SCK"]= None if "cc93_composite" not in k else abs(Fh(k["cc93_composite"])-Q)/D
    sig["SK1"]= None if d.get("n_knots") is None else F(d["n_knots"])
    o=d.get("orders",{}).get(str(2*d["N"]))
    sig["SN48"]= None if not o or "error" in o else abs(Fh(o["Q"])-Q)/D
    sig["SX185"]= None if d.get("cc185") is None else abs(Fh(d["cc185"])-Q)/D
    carrier=str(d.get("stratum")).startswith("carrier") or d["id"].startswith("carrier")
    (U if v=="U" else Bd).append((d["id"],carrier,sig,float(abs(te)/D)))
print("scored", len(U)+len(Bd), "understating", len(U), "bounded", len(Bd), "carriers U", sum(1 for u in U if u[1]))
for s in ("SKS","SCK","SK1","SN48","SX185"):
    ref_=lambda v: v is not None and (v>=1 if s=="SK1" else v>1)
    det=[u for u in U if ref_(u[2][s])]; fr=[b for b in Bd if ref_(b[2][s])]
    car=[u for u in U if u[1]]; cdet=[u for u in car if ref_(u[2][s])]
    miss=[(u[0], None if u[2][s] is None else float(u[2][s])) for u in U if not ref_(u[2][s])]
    print(f"{s}: detects {len(det)}/{len(U)} false {len(fr)}/{len(Bd)} carriers {len(cdet)}/{len(car)} misses {miss[:8]}")
    if s=="SKS":
        mr=sorted((float(u[2][s]),u[0],u[3]) for u in det)[:3]; print("   min ratios", mr)
        print("   false refusal ratios", sorted(round(float(b[2][s]),3) for b in fr))
print("---- SKS / SCK with the variant's threshold (trust declaration, census declared_resolution) ----")
byid={d["id"]:d for d in recs}
for s in ("SKS","SCK"):
    def ratio_dt(id_,sigv):
        d=byid[id_]; e=Fh(d["census"]["budget_err"]); h=d["census"].get("declared_resolution"); dt=e if h is None else Fh(h)
        return None if sigv is None else sigv*e/dt
    det=[u for u in U if (lambda r: r is not None and r>1)(ratio_dt(u[0],u[2][s]))]
    fr=[b for b in Bd if (lambda r: r is not None and r>1)(ratio_dt(b[0],b[2][s]))]
    print(s, "detects", len(det), "false refusals", len(fr), "of", len(Bd))
def rdt(id_,sigv):
    d=byid[id_]; e=Fh(d["census"]["budget_err"]); h=d["census"].get("declared_resolution"); dt=e if h is None else Fh(h)
    if sigv is None: return None
    if dt==0: return F(10**9) if sigv>0 else F(0)
    return sigv*e/dt
for lab,s,kmin in (("VKR5","SKS",5),("VN2R","SN48",0)):
    ok=lambda u: (byid[u[0]].get("n_knots") or 0)>=kmin and (lambda r: r is not None and r>1)(rdt(u[0],u[2][s]))
    print(lab, "detects", sum(1 for u in U if ok(u)), "false", sum(1 for b in Bd if ok(b)))
# VKD factor: (D_trust + dS)/D_trust on bounded leaves with K formed
import statistics
print('dt==0 leaves', sum(1 for d in recs if d['census'].get('declared_resolution') and fx(d['census']['declared_resolution'])==0))
