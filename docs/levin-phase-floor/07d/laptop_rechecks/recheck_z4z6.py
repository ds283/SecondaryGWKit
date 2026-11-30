import json
from fractions import Fraction
from decimal import Decimal
recs={}
for line in open("/private/tmp/claude-35086/-Users-ds283-Documents-Code-SecondaryGWKit/cff1227b-41d0-4487-a706-efd137a71485/scratchpad/cb07d/ck_lines.jsonl"):
    try: d=json.loads(line)
    except Exception: continue
    recs[d["unit"]]=d["data"]
def call(u,kind,idx):
    d=recs[u]; cs=[c for c in (d["calls"] if kind=="group" else d["other_calls"]) if c["index"]==idx]
    assert len(cs)==1; return cs[0]
H=lambda x: float.fromhex(x["hex"])
A=json.load(open("docs/levin-phase-floor/07d/measurement/out/tables/scores_07d.json"))["calls"]
agent=dict(json.load(open("docs/levin-phase-floor/07d/census/out/scores/z4c_scores.json"))["calls"])
print("Z4 (c): census record (Mac Studio checkpoint, read-only) vs Part A's committed reference (07d/measurement/out/tables/scores_07d.json)")
for key,u,kind,idx in [("d:h-1e-7-1-35390|a15","h-1e-7-1-35390","analytic",15),("d:h-1e-7-2-1701|a17","h-1e-7-2-1701","analytic",17)]:
    c=call(u,kind,idx); ref=Fraction(Decimal(A[key]["ref"])); v=H(c["value"]); e=H(c["abserr"])
    r=abs(Fraction(v)-ref)/Fraction(e); a=agent[key]
    print(f" {key} set {A[key]['set']}: value {v.hex()} abserr {e.hex()} converged {c['converged']} ratio {float(r)!r}; agent {a['ratio']!r}; value/abserr equal agent's: {v.hex()==float.fromhex(a['value']).hex() and e.hex()==float.fromhex(a['abserr']).hex()}; ratio equal: {float(r)==a['ratio']}")
W=json.load(open("docs/levin-phase-floor/06b/census/out/w2_reference.json"))["results"]
ag6=json.load(open("docs/levin-phase-floor/07d/census/out/scores/z4a_z6_scores.json"))["u6"]
fx=lambda h: float.fromhex(h) if isinstance(h,str) else h
print("Z6: census record vs 06b's committed S10 (06b/census/out/w2_reference.json)")
for key,u,idx in [("b-1e-7-3-37351#1","h-1e-7-3-37351",1),("b-1e-7-2-14345#3","h-1e-7-2-14345",3)]:
    rs=[r for r in W if r["unit"].split("-")[-2:]==u.split("-")[-2:] and r["index"]==idx]
    assert len(rs)==1, [(r["unit"],r["index"]) for r in rs]
    ref=Fraction(fx(rs[0]["S10"])); c=call(u,"group",idx); v=H(c["value"]); e=H(c["abserr"])
    r=abs(Fraction(v)-ref)/Fraction(e); a=ag6[key]
    print(f" {key} (06b unit {rs[0]['unit']}): value {v.hex()} abserr {e.hex()} converged {c['converged']} ratio {float(r)!r}; agent {a['ratio']!r}; value/abserr equal agent's: {v.hex()==fx(a['value']).hex() and e.hex()==fx(a['abserr']).hex()}; ratio equal: {float(r)==a['ratio']}")
