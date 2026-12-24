import gzip,json
from collections import Counter,defaultdict
R="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/handover-29-geometry-arrangements-20261222T140120/arrangements_prod-%s.jsonl.gz"
for m in ("lcdm","qcd"):
    zs=json.load(open((R%m).replace(".jsonl.gz",".json"))); zN={x["k"]:{float(a):b for a,b in x["zN"].items()} for x in zs["results"]}
    f=gzip.open(R%m,"rt"); sz=json.loads(f.readline())["source_z"]; gaps=Counter(); num=defaultdict(Counter); mn={}; near={}
    for l in f:
        d=json.loads(l); a=d["arr"]
        if a[:3]=="ctl" or not d["consumed"]: continue
        ph=d["ph"]; np_=sum(j-i+1 for i,j in ph); L=d["last"]
        gap=bool(ph) and not(len(ph)==1 and ph[0][1]==L); gaps[a]+=gap
        prim=(ph[-1][1]-ph[-1][0]+1) if ph and ph[-1][1]==L else 0
        if d["num"] and ph and prim<5: num[a]["n_ph 1-4" if np_<5 else "n_ph>=5","primary",prim if prim==0 else "1-4","gap" if gap else "nogap"]+=1
        if d["num"]==[] or not ph: mn[a]=min(mn.get(a,9**9),L+1)
        if a.startswith("joined") and a.endswith("/N") and ph:
            z=zN[d["k"]][float(a[7:a.index(")")])]; c=sum(1 for s in sz[:L+1] if s<z)
            q=near.setdefault(a,{}); q[d["k"]]=min(q.get(d["k"],10**9),c)
    print(m,"rows with gaps",dict(gaps)); 
    for a in sorted(num): print("  short primary",a,dict(num[a]))
    print("  min nodes",min(mn.values()))
    for a in sorted(near): v=near[a].values(); print("  shallowest phase row, sources below z_eN",a,min(v),max(v),"k with <5:",sum(x<5 for x in v))
