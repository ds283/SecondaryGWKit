import gzip,json,sys
from collections import Counter,defaultdict
from math import log1p
R="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/handover-29-geometry-arrangements-20261222T140120/arrangements_prod-%s"
def S(rs):
    s=set()
    for a,b in rs: s.update(range(a,b+1))
    return s
for m in ("lcdm","qcd"):
    js=json.load(open(R%m+".json")); zN={x["k"]:{float(a):b for a,b in x["zN"].items()} for x in js["results"]}
    T=defaultdict(Counter); ovmin={}; dis=0; lines=0; today={}; s3={}; exc=[]; expect_bad=0; ks=set(); perk=defaultdict(Counter)
    with gzip.open(R%m+".jsonl.gz","rt") as f:
        h=json.loads(f.readline()); sz=h["source_z"]; rz=h["response_z"]
        for l in f:
            d=json.loads(l); lines+=1; L=d["last"]; k=d["k"]; ks.add(k); a=d["arr"]
            # own row extent and own consumed flag
            assert rz[d["r"]]==d["z_r"] and sz[L]>=d["z_r"]-1e-7 and (L+1==len(sz) or sz[L+1]<d["z_r"]-1e-7)
            cons=d["z_r"]<sz[10]-1e-7; assert cons==d["consumed"]
            n=S(d["num"]); p=S(d["ph"]); al=set(range(L+1)); hole=al-n-p
            i=L
            while i>=0 and i in p: i-=1
            prim=L-i; low=max(n) if n else None; top=L-prim+1
            nk=len(n)>=5; pk=prim>=5
            if hole: t="hole"
            elif nk and pk: t="mixed"
            elif nk: t="numeric"
            elif pk: t="phase"
            else: t="short"
            prod={"WKB":"phase","numeric":"numeric","mixed":"mixed","raised":"hole","fail":"short"}[d["type"]]
            dis+= (t!=prod)
            c="C" if cons else "u"
            T[a][c+t]+=1
            if n and p: T[a][c+"bothkinds"]+=1
            if n and len(n)<5 or p and prim<5: T[a][c+"fewnodes"]+=1
            if t=="mixed":
                ov=low-top
                T[a][c+"ov<=0"]+= ov<=0
                T[a][c+"q:"+d["quality"]]+=1
                if cons: ovmin[a]=min(ovmin.get(a,10**9),ov)
            if a.startswith("joined") and a.endswith("/N"):
                z=zN[k][float(a[7:a.index(")")])]
                want=(al,set()) if d["z_r"]>=z else (set(),al)
                if (n,p)!=want: expect_bad+=1; exc.append((a,k,d["z_r"],d["num"],d["ph"]))
            if a=="today/6": today[k,d["r"]]=(d["num"],d["ph"])
            if a.startswith("shifted(3)"): s3[a,k,d["r"]]=(d["num"],d["ph"])
            if a.startswith("ctl"): perk[a][k]+= cons*(bool(hole) if "hole" in a else (t=="mixed" if "overlap" in a else bool(n and p or hole)))
    print("=====",m,"lines",lines,"k",len(ks),"disagree with production class",dis,"joined/N off expected",expect_bad,exc[:3])
    print("shifted(3) differs from today:",sum(v!=today[x[1],x[2]] for x,v in s3.items()),"of",len(s3))
    cols=["numeric","mixed","phase","hole","short","bothkinds","fewnodes"]
    for a in sorted(T,key=lambda s:(s.split("(")[0],s.split("/")[-1],s)):
        c=T[a]; print(f"{a:16s} consumed "+" ".join(f"{x}={c['C'+x]}" for x in cols),"| ov<=0",c["Cov<=0"],"minimal",c["Cq:minimal"],"incomplete",c["Cq:incomplete"],"complete",c["Cq:complete"],"minov",ovmin.get(a),"| unconsumed "+" ".join(f"{x}={c['u'+x]}" for x in cols if c['u'+x]))
    for a in sorted(perk): print(a,Counter(perk[a].values()))
    g={}
    for x in js["results"]:
        for N,z in x["zN"].items():
            for nm,G in (("source",sz),("response",rz)):
                b=min(abs(log1p(v)-log1p(z)) for v in G); 
                if b<g.get((nm,),(9,))[0]: g[(nm,)]=(b,x["k"],N)
        assert not x["rule_bad"]
    print("closest",g, "between",sum(b["between"] for x in js["results"] for b in x["beside"].values()),"walk_bad",sum(len(x["walk_bad"]) for x in js["results"]),"edges",Counter((e[0].split("(")[0],e[1]) for x in js["results"] for e in x["edges"]))
    print("omega_sq(1+z)^2 min per N",{N:min(x["omega_sq_1pz2"][N] for x in js["results"]) for N in js["results"][0]["omega_sq_1pz2"]})
    print("runs per k",min(x["runs"] for x in js["results"]),max(x["runs"] for x in js["results"]))
