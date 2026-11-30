"""07d Part C orchestrator's own exact re-score of R33's S1-S4 (adapted from 07c's review s3_exact.py and
s124_exact.py; "prompt 07d": R31/R32 -> R32/R33, S3 extended to every group record, S1/S2/S4 values tied to R33's
store). S3: every QuadSourceIntegral row and every group record, |v33 - v32| <= e32 + e33 in exact Fractions (analytic
blocks store no value; analytic_rad against analytic abserr is the agent's descriptive addition, not re-scored).
S1/S2/S4: each value the agent scored is checked against R33's store, each reference against its source, and
|v - ref| / abserr recomputed exactly.
usage: s1234_exact.py <R32 primary> <R33 primary> <qsi_compare_07c.py>"""
import hashlib, importlib.util, json, math, sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
R = M / "levin-phase-floor-07d/rehearsal"; R32d = M / "levin-phase-floor-07c/rehearsal"
V1 = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7/docs/levin-phase-floor/06g/references/out/scores_stage3/scores.json")
P1 = M / "levin-phase-floor-07/rehearsal/out/p1_references"
B29 = M / "levin-phase-floor-07/rehearsal/r29/out/block_reference"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
hx = lambda s: F(float.fromhex(s))
print("script", sha(__file__))
spec = importlib.util.spec_from_file_location("q", sys.argv[3]); q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
A, B = q.read(sys.argv[1]), q.read(sys.argv[2])
assert set(A) == set(B)
for p in (R/"out/s1_scores.json", R/"out/s2_scores.json", R/"out/block_scores.json", R32d/"out/s1_scores.json",
          R32d/"out/s2_scores.json", R32d/"out/block_scores.json", V1):
    print("input", p, sha(p))

# ---- S3, rows
n = viol = finite = smaller = 0; worst = (F(0), None)
for k in A:
    t1, e1, t2, e2 = A[k][2], A[k][3], B[k][2], B[k][3]
    if any(x is None or not math.isfinite(x) for x in (t1, e1, t2, e2)): continue
    finite += 1
    d = abs(F(t2) - F(t1)); bound = F(e1) + F(e2)
    viol += d > bound; n += d != 0; smaller += e2 < e1
    if bound and d / bound > worst[0]: worst = (d / bound, k)
k = worst[1]
print(f"S3 rows {len(A)} finite in both {finite} total moved {n} violations {viol} smaller declaration {smaller}; "
      f"largest ratio {float(worst[0]):.10g} at k,q,r,z = {[float.fromhex(x) for x in k[:4]]}")
# ---- S3, group records
gn = gv = gs = gm = 0; gw = (F(0), None)
for k in A:
    ga = [(i, j, g) for i, s in enumerate(A[k][1]["WKB_Levin"]["subintervals"]) for j, g in enumerate(s.get("groups", []))]
    gb = [(i, j, g) for i, s in enumerate(B[k][1]["WKB_Levin"]["subintervals"]) for j, g in enumerate(s.get("groups", []))]
    assert [(i, j, g["label"]) for i, j, g in ga] == [(i, j, g["label"]) for i, j, g in gb], k
    for (i, j, a), (_, _, b) in zip(ga, gb):
        gn += 1
        d = abs(F(b["value"]) - F(a["value"])); bound = F(a["abserr"]) + F(b["abserr"])
        gv += d > bound; gs += b["abserr"] < a["abserr"]; gm += d != 0
        if bound and d / bound > gw[0]: gw = (d / bound, (k, i, j, a["label"]))
print(f"S3 group records {gn} value moved {gm} violations {gv} smaller declaration {gs}; largest ratio {float(gw[0]):.10g} "
      f"at {[float.fromhex(x) for x in gw[1][0][:4]]} subinterval {gw[1][1]} group {gw[1][3]}")


def row_of(key):
    m = [kk for kk in B if all(abs(float.fromhex(a) - b) <= 1e-12 * abs(b) for a, b in zip(kk[:4], key))]
    assert len(m) == 1, (key, len(m)); return m[0]


def stored(v, z):  # the store keeps a group call's value and abserr times (1 + z_response)
    return ((1.0 + z) * float.fromhex(v)).hex()


# ---- S1
v1 = {r["wid"]: r for r in json.load(open(V1))["V1"]}
s32 = {r["wid"]: r for r in json.load(open(R32d/"out/s1_scores.json"))["rows"]}
ok = True; worst = 0
for r in json.load(open(R/"out/s1_scores.json"))["rows"]:
    src = v1[r["wid"]]["readings"]["fcc_r2"]
    assert src["value_30"] == r["ref_30"] and src["value_hex"] == r["ref_hex"], r["wid"]
    kk = row_of(r["key"]); z = r["key"][3]
    g = B[kk][1]["WKB_Levin"]["subintervals"][1]["groups"][0]
    in_store = (float(g["value"]).hex(), float(g["abserr"]).hex(), g["converged"]) == (stored(r["v33"], z), stored(r["abserr33"], z), r["converged33"])
    ratio = abs(hx(r["v33"]) - F(Decimal(r["ref_30"]))) / hx(r["abserr33"])
    eq32 = (r["v33"], r["abserr33"]) == (s32[r["wid"]]["v32"], s32[r["wid"]]["abserr32"])
    ok &= ratio <= 1 and r["converged33"] and r["location_ok"] and in_store
    worst = max(worst, ratio)
    print(f"S1 {r['wid']} ratio {float(ratio):.6g} (agent {r['ratio_v33']}) conv {r['converged33']} loc {r['location_ok']} "
          f"equals R33 store record {in_store} equal_R32 {eq32} (agent {r['equal_to_R32']}) cc {r['cc_07d']}")
print("S1 holds", ok, "worst", float(worst))
# ---- S2
s32 = {r["p1"]: r for r in json.load(open(R32d/"out/s2_scores.json"))["rows"]}
ok = True
for r in json.load(open(R/"out/s2_scores.json"))["rows"]:
    o = s32[r["p1"]]
    same_ref = o["ref_30"] == r["ref_30"] and o["ref_hex"] == r["ref_hex"]
    insrc = r["ref_30"] in open(P1 / f"p1_row{r['p1']}.json").read()
    kk = row_of(r["key"]); z = r["key"][3]
    groups = [g for s in B[kk][1]["WKB_Levin"]["subintervals"] for g in s.get("groups", [])]
    hits = [g["label"] for g in groups if (float(g["value"]).hex(), float(g["abserr"]).hex()) == (stored(r["R33"]["value"], z), stored(r["R33"]["abserr"], z))]
    ratio = abs(hx(r["R33"]["value"]) - F(Decimal(r["ref_30"]))) / hx(r["R33"]["abserr"])
    ok &= ratio <= 1 and r["location_ok"] and same_ref and insrc and len(hits) == 1
    print(f"S2 row{r['p1']} ratio {float(ratio):.6g} (agent {r['R33']['ratio']}) loc {r['location_ok']} ref equal to 07c's {same_ref} "
          f"ref in p1_row{r['p1']}.json {insrc} R33 store group matched {hits}")
print("S2 holds", ok)
# ---- S4
b32 = {json.dumps(b["key"]) + b["block"]: b for b in json.load(open(R32d/"out/block_scores.json"))["blocks"]}
ok = True
for b in json.load(open(R/"out/block_scores.json"))["blocks"]:
    o = b32[json.dumps(b["key"]) + b["block"]]
    kk = row_of(b["key"]); rad, name = b["block"].split()
    rec = B[kk][1]["analytic"][rad]["Levin"][name + "_data"]
    in_store = (float(rec["abserr"]).hex(), rec["converged"], rec["regions"]) == (b["R33"]["abserr"], b["R33"]["converged"], b["R33"]["regions"])
    ref29 = [p for p in B29.glob(name + "-g-*.json") if b["reference"] in p.read_text()]
    ratio = abs(hx(b["R33"]["value"]) - hx(b["reference"])) / hx(b["R33"]["abserr"])
    ok &= ratio <= 1 and b["location_ok"] and b["num_guarded_regions"] == 0 and b["R33"]["converged"] and in_store and o["reference"] == b["reference"]
    print(f"S4 {b['block']} z {b['key'][3]:.6g} ratio {float(ratio):.6g} (agent {b['R33']['ratio']}) loc {b['location_ok']} guarded {b['num_guarded_regions']} "
          f"abserr/converged/regions equal R33 store {in_store} ref equal to 07c's {o['reference'] == b['reference']} ref in R29 file {[p.name for p in ref29]}")
print("S4 holds", ok)
