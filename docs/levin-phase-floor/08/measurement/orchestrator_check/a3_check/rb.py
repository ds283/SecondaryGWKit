import json, numpy as np, collections
from fractions import Fraction as F
from decimal import Decimal, getcontext
getcontext().prec=60
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
seed=json.load(open(B+"state/seeds_08.json"))["rb"]
z=np.load(B+"out/bc_trusted_leaves.npz")
calls=json.load(open(B+"out/bc_calls.json"))["calls"]
km={}
for ci,k in zip(z["call"].tolist(), z["knots_all"].tolist()):
    if k>=20: km[ci]=max(km.get(ci,-1),k)
car={"0-13757","0-12977","0-33853","0-12591","3-37337","0-33699","3-13905"}
pop=collections.defaultdict(list)
for ci,k in km.items():
    c=calls[ci]; row="-".join(c["uid"].split("-")[-2:])
    if row in car: continue
    pop[("60+" if k>=60 else "20-59")+"|"+c["kind"]].append(ci)
sel=json.load(open(B+"state/selection_rb.json"))
allok=True
for s,name in enumerate(("20-59|g","60+|g","20-59|a","60+|a")):
    cis=sorted(pop[name], key=lambda ci:(calls[ci]["uid"],calls[ci]["index"]))
    perm=np.random.default_rng([seed,s]).permutation(len(cis)) if cis else []
    mine=[(calls[cis[i]]["uid"],calls[cis[i]]["index"]) for i in perm][:15]
    theirs=[(r["uid"],r["index"]) for r in sel["strata"][name]["drawn"]]
    print(name, "pop", len(cis), sel["strata"][name]["n_population"], "drawn equal", mine==theirs)
    allok &= mine==theirs
drawn=[r for n in sel["strata"].values() for r in n["drawn"]]
print("drawn", len(drawn), "rtols", collections.Counter(r["rtol"] for r in drawn), "kmax min", min(r["knots_max"] for r in drawn))
print(" 21710 drawn:", [ (r["uid"],r["index"],r["knots_max"]) for r in drawn if "21710" in r["uid"]])
rb=json.load(open(B+"out/refs/rb_refs.json"))["calls"]
R=B+"out/refs/readings/"
D=lambda s: F(Decimal(s))
fx=float.fromhex
for uid,idx in (("h-1e-8-2-21710",3),("h-1e-7-0-1866",3)):
    key=f"rb-{uid}-g{idx}"
    fc=json.load(open(R+key+"-fccsplit.json"))
    vals={}
    for r,rd in fc["readings"].items(): vals["fccsplit-r"+r]=sum(D(p["value_30"]) for p in rd["pieces"])
    for r in ("r1","r2"): vals["qawo-"+r]=D(json.load(open(R+f"{key}-qawo-{r}.json"))["value_30"])
    ref=vals["fccsplit-r2"]; spread=max(vals.values())-min(vals.values())
    row="-".join(uid.split("-")[-2:])
    e=rb[f"{row}|g{idx}"]
    print(key, "ref eq", D(e["reference_30"])==ref, "spread", float(spread), float(D(e["spread"])), "eq", abs(spread-D(e["spread"]))<=F(1,10**40)*abs(ref))
    for rt in ("1e-7","1e-8"):
        u=uid.replace("1e-8",rt).replace("1e-7",rt)
        t=json.load(open(B+f"out/replays/tree/cap_{u}_g{idx}.json"))
        ab=F(fx(t["replay"]["abserr"])); v=F(fx(t["replay"]["value"]))
        print("   tree", u, "conv", t["replay"]["converged"], "|v-ref|/abserr", float(abs(v-ref)/ab), "spread/abserr", float(spread/ab))
