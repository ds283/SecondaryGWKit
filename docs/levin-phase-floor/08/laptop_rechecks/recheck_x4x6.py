"""08 Part C §C.4 re-checks (laptop): X4 on R2-28 and one (Rb) call, X6 on two calls, from four census records read on the
Mac Studio by grep on the checkpoint (var/levin-phase-floor-08/laptop_rechecks/ck_lines.jsonl), against references the
census agent did not write, in exact Fractions; compared with the agent's scores. Run from the repository root."""
import json
from decimal import Decimal
from fractions import Fraction as F

CK = "var/levin-phase-floor-08/laptop_rechecks/ck_lines.jsonl"
recs = {}
for line in open(CK):
    d = json.loads(line)
    recs[d["unit"]] = d["data"]


def call(u, kind, idx):
    d = recs[u]
    cs = [c for c in (d["calls"] if kind == "group" else d["other_calls"]) if c["index"] == idx]
    assert len(cs) == 1
    return cs[0]


H = lambda x: float.fromhex(x["hex"]) if isinstance(x, dict) else float.fromhex(x)  # noqa: E731
S = "docs/levin-phase-floor/08/census/out/scores/"
x4b = json.load(open(S + "x4b_scores.json"))["calls"]
x4c = json.load(open(S + "x4c_scores.json"))
u6 = json.load(open(S + "x4a_x6_scores.json"))["u6"]

print("X4: R2-28 against Part A's committed reference (07d/measurement/out/tables/scores_07d.json)")
A = json.load(open("docs/levin-phase-floor/07d/measurement/out/tables/scores_07d.json"))["calls"]
c = call("h-1e-7-0-13757", "group", 5)
ref = F(Decimal(A["R:c-1e-7-0-13757-5"]["ref"]))
v, e = H(c["value"]), H(c["abserr"])
r = abs(F(v) - ref) / F(e)
a = x4b["c-1e-7-0-13757-5"]
car = [x for x in x4c["carriers"] if x["census"] == "h-1e-7-0-13757|group|5"][0]
print(f"  value {v.hex()} abserr {e.hex()} converged {c['converged']} ratio {float(r)!r}")
print(f"  agent x4b value/abserr equal: {v.hex() == float.fromhex(a['value']).hex() and e.hex() == float.fromhex(a['abserr']).hex()}; "
      f"agent x4c ratio {car['ratio']!r} equal: {float(r) == car['ratio']}")
print(f"  equal to prompt 08 §9.3.5's value -0x1.654fbb8b39413p-96 and abserr 0x1.2fe1f1b98b719p-121: "
      f"{v.hex() == '-0x1.654fbb8b39413p-96' and e.hex() == '0x1.2fe1f1b98b719p-121'}")

print("X4: (Rb) h-1e-7-2-21710 #3 against Part A's committed (Rb) reference (08/measurement/out/refs/rb_refs.json)")
rb = json.load(open("docs/levin-phase-floor/08/measurement/out/refs/rb_refs.json"))["calls"]["2-21710|g3"]
c = call("h-1e-7-2-21710", "group", 3)
ref = F(Decimal(str(rb["reference_30"])))
v, e = H(c["value"]), H(c["abserr"])
r = abs(F(v) - ref) / F(e)
ag = [x for x in x4c["rb_rows"] if x["name"] == "h-1e-7-2-21710|g3"][0]
print(f"  value {v.hex()} abserr {e.hex()} converged {c['converged']} ratio {float(r)!r}; spread/abserr {float(F(rb['spread']) / F(e))!r}")
print(f"  agent ratio {ag['ratio']!r} equal: {float(r) == ag['ratio']}")

print("X6: against 06b's committed S10 (06b/census/out/w2_reference.json)")
W = json.load(open("docs/levin-phase-floor/06b/census/out/w2_reference.json"))["results"]
fx = lambda h: float.fromhex(h) if isinstance(h, str) else h  # noqa: E731
for key, u, idx in [("b-1e-7-0-35070#4", "h-1e-7-0-35070", 4), ("b-1e-7-3-38538#3", "h-1e-7-3-38538", 3)]:
    rs = [x for x in W if x["unit"].split("-")[-2:] == u.split("-")[-2:] and x["index"] == idx]
    assert len(rs) == 1, [(x["unit"], x["index"]) for x in rs]
    ref = F(fx(rs[0]["S10"]))
    c = call(u, "group", idx)
    v, e = H(c["value"]), H(c["abserr"])
    r = abs(F(v) - ref) / F(e)
    a = u6[key]
    print(f"  {key} (06b unit {rs[0]['unit']}): value {v.hex()} abserr {e.hex()} converged {c['converged']} ratio {float(r)!r}; "
          f"agent {a['ratio']!r}; value/abserr equal agent's: {v.hex() == fx(a['value']).hex() and e.hex() == fx(a['abserr']).hex()}; "
          f"ratio equal: {float(r) == a['ratio']}")
