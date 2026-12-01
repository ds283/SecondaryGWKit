import json, glob, collections, os
from fractions import Fraction as F
from decimal import Decimal
B="/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/"
RP=B+"out/replays/"
codes=["tree","VKR","VKR5","VKD","VKDV","VCKR","VN2R"]
sc=json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/measurement/out/tables/scores_07d.json"))["calls"]
r7={c["sid"]:c for c in json.load(open("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-b97e619/docs/levin-phase-floor/07d/refs7/out/scores.json"))["calls"]}
r7row={("-".join(k.split("|")[0].split("-")[-2:]),int(k.split("|g")[1])):v for k,v in r7.items()}
rb=json.load(open(B+"out/refs/rb_refs.json"))["calls"]
fx=float.fromhex
D=lambda s: F(Decimal(s))
files=sorted(os.listdir(RP+"tree"))
T=collections.defaultdict(collections.Counter); conv=collections.defaultdict(collections.Counter)
rows=[]; labelmis=0; nref=0
for fn in files:
    docs={c:json.load(open(RP+c+"/"+fn)) for c in codes}
    tr=docs["tree"]; sid=tr["sid"]; cap=tr["capture"]
    ref=None; spread=None; div=None; name=None; carrier=False
    if sid.startswith("a2:"):
        rs=json.load(open(tr["source"]["record"]))["sid"]; name=rs
        e=sc.get(rs)
        if e: ref=D(e["ref"]); spread=F(e["spread"]); div=100; st=e["set"]
        carrier = rs in {"R:a:R2-28","R:a:R2-28~o","R:c-1e-7-0-13757-5","R:c-1e-8-0-13757-5","R:a:W2-0-12977-5","R:a:W2-0-12977-5~o"}
        cen=cap.get("census","")
    else:
        uid,idx=cap["unit"],cap["index"]; row="-".join(uid.split("-")[-2:]); name=f"{uid}|g{idx}"; cen=name
        if (row,idx) in r7row:
            e=r7row[(row,idx)]; ref=D(e["reference_30"]); spread=D(e["spread"]); div=100; st="refs7"; carrier=True
        elif f"{row}|g{idx}" in rb:
            e=rb[f"{row}|g{idx}"]; ref=D(e["reference_30"]); spread=D(e["spread"]); div=10; st="Rb"
    # kind check: agent's label rule vs census id
    lab=tr.get("notify_label") or ""
    k_lab="g" if "group" in lab else "a"
    k_cen=("a" if "|a" in str(cen) else "g") if isinstance(cen,str) and "|" in cen else "g"
    labelmis += k_lab!=k_cen
    for v in codes[1:]:
        a,b=tr["replay"]["converged"],docs[v]["replay"]["converged"]
        if a and not b: conv[v]["lost"]+=1
        if b and not a: conv[v]["gained"]+=1
    if ref is None: continue
    nref+=1
    ab={c:F(fx(docs[c]["replay"]["abserr"])) for c in codes}
    scored = spread <= min(ab.values())/div if div==100 else spread < min(ab.values())/div
    rec={"name":name,"set":st,"carrier":carrier,"scored":scored}
    for c in codes:
        r=docs[c]["replay"]; ratio=abs(F(fx(r["value"]))-ref)/ab[c]
        vd=("honest" if ratio<=1 else "dishonest") if r["converged"] else "unconverged"
        rec[c]=(vd,float(ratio))
        if scored: T[c][vd]+=1
    rows.append(rec)
print("files",len(files),"with ref",nref,"scored",sum(r["scored"] for r in rows),"label-vs-census kind mismatches",labelmis)
for c in codes: print(c, dict(T[c]), dict(conv[c]) if c!="tree" else "")
for v in codes[1:]:
    nd=[r["name"] for r in rows if r["scored"] and r["tree"][0] in("honest","unconverged") and r[v][0]=="dishonest"]
    cb=[r["name"] for r in rows if r["carrier"] and r[v][0]=="dishonest"]
    print(v,"qualifies",not nd and not cb,"new dishonest",nd,"carriers dishonest",cb)
print("tree dishonest:",[ (r["name"],round(r["tree"][1],3)) for r in rows if r["scored"] and r["tree"][0]=="dishonest"])
print("tree unconverged:",[r["name"] for r in rows if r["scored"] and r["tree"][0]=="unconverged"])
print("VCKR unconverged:",[r["name"] for r in rows if r["scored"] and r["VCKR"][0]=="unconverged"])
print("VN2R dishonest:",[(r["name"],round(r["VN2R"][1],3)) for r in rows if r["scored"] and r["VN2R"][0]=="dishonest"])
for r in rows:
    if "R2-28" in r["name"] or "13757-5" in r["name"] or "21710" in r["name"]:
        print(r["name"], r["set"], r["scored"], {c:(r[c][0][:4], f"{r[c][1]:.4g}") for c in codes})
print("by set scored:", collections.Counter(r["set"].split("~")[0] for r in rows if r["scored"]))
print("unscored with ref:", [(r["name"],r["set"]) for r in rows if not r["scored"]][:10], sum(not r["scored"] for r in rows))
