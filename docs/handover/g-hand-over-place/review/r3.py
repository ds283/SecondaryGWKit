import gzip,json
from math import log1p
R="/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/handover-29-geometry-arrangements-20261222T140120/arrangements_prod-%s.jsonl.gz"
for m in ("lcdm","qcd"):
    z0={x["k"]:x["zN"]["0.0"] for x in json.load(open((R%m).replace(".jsonl.gz",".json")))["results"]}
    f=gzip.open(R%m,"rt"); f.readline(); o={}
    for l in f:
        d=json.loads(l); a=d["arr"]
        if a[:3]=="ctl" or not d["consumed"] or d["type"]!="mixed": continue
        e=log1p(d["cross"])-log1p(z0[d["k"]]); q=o.setdefault(a,[9e9,-9e9]); q[0]=min(q[0],e); q[1]=max(q[1],e)
    print(m,"crossover, ln(1+z) above horizon exit, min..max"); [print("  ",a,"%.2f %.2f"%tuple(v)) for a,v in sorted(o.items())]
