import json, math, collections, glob
import numpy as np
from fractions import Fraction as F
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
seed=json.load(open(B+"state/seeds_08.json"))["sample_bm"]
z=np.load(B+"out/bc_trusted_leaves.npz")
ka=z["knots_all"]; kind=z["kind"]; vp=z["V"]/math.pi
def kb(n): return "unread" if n<0 else "0" if n==0 else "1-4" if n<5 else "5-19" if n<20 else "20-59" if n<60 else "60+"
def vb(v): return None if v<10 else "10-20" if v<20 else "20-60" if v<60 else "60-1e3" if v<1e3 else None
lab=np.array([f"{kb(int(a))}|{k}|{vb(v)}" for a,k,v in zip(ka,kind,vp)])
STR=[f"{k}|{c}|{v}" for k in ("0","1-4","5-19","20-59","60+","unread") for c in "ga" for v in ("10-20","20-60","60-1e3")]
so=json.load(open(B+"state/sample_bm_order.json"))
rows_eq=0; myorder={}
for s,name in enumerate(STR):
    idx=np.nonzero(lab==name)[0]
    order=idx[np.random.default_rng([seed,s]).permutation(len(idx))] if len(idx) else idx
    myorder[name]=order
    theirs=[r["row"] for r in so["strata"][name]["order"]]
    ok = list(order[:400])==theirs and so["strata"][name]["n_population"]==len(idx)
    rows_eq+=ok
    if not ok: print("DIFF", name)
print("strata whose first-400 order equals:", rows_eq, "of", len(STR))
bm=json.load(open(B+"out/bm_leaves.json"))["rows"]
by=collections.defaultdict(list)
for r in bm:
    if r.get("stratum") in so["strata"] and "#" in r["id"] and not r["id"].startswith("carrier"):
        by[r["stratum"]].append(r)
oth=[r for r in bm if not (r.get("stratum") in so["strata"] and "#" in r["id"])]
print("non-sample rows", len(oth), collections.Counter(str(r.get("stratum"))[:12] for r in oth).most_common(5))
b2=json.load(open(B+"state/batch2_strata.json"))
tot=collections.Counter()
for name in STR:
    rs=by.get(name,[])
    pos=sorted(int(r["id"].split("#")[1]) for r in rs)
    npop=so["strata"][name]["n_population"]
    exp_n=min(npop, 144 if name in b2 else 48)
    contig = pos==list(range(len(pos)))
    # check positions map to rows: id's census start equals npz start of order[pos]
    sc=[r for r in rs if r.get("scored")]; us=[r for r in sc if r["verdict_Q"]=="understates"]
    tot["drawn"]+=len(rs); tot["scored"]+=len(sc); tot["under"]+=len(us)
    if npop: print(f"{name:16s} pop {npop:7d} drawn {len(rs):3d} exp {exp_n:3d} contig {contig} scored {len(sc):3d} under {len(us):2d} repro {sum(1 for r in rs if r.get('reproduces'))}")
sc=[r for r in oth if r.get("scored")]
print("carriers etc: rows",len(oth),"scored",len(sc),"under",sum(1 for r in sc if r["verdict_Q"]=="understates"))
print(tot)
allsc=[r for r in bm if r.get("scored")]; print("all scored", len(allsc), "under", sum(1 for r in allsc if r["verdict_Q"]=="understates"), "repro True", sum(1 for r in bm if r.get("reproduces")), "errors", [r["id"] for r in bm if r.get("error")])
