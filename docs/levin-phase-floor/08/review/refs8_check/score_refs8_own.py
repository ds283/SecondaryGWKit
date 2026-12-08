"""Orchestrator's own score of refs8 (levin-phase-floor 08 Part C review: the calls moved past the sum of both codes'
abserrs, 07d's census against 08's), independent of the refs8 agent's scorer. Adapted from 07d's review
refs7/scripts/score_refs7_own.py ("prompt 08": the calls derived here from the two extracts, not listed; 08 for 07d and 07d
for 07c; a reading named for the 1e-7 twin where the agent read one integrand for both; QAWO r2 optional where refs7's
30-minute rule dropped it). Read only but for OUT_JSON.  usage: python -I -B score_refs8_own.py OUT_JSON
"""
import hashlib, json, sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
RD = M / "levin-phase-floor-08/review/refs8/out/refs/readings"
TOOL = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"
EX = {"08": (M / "levin-phase-floor-08/review/final/extract_08.jsonl",
             "234c0b4ed72ae54e1dd4f1286a3e87c8be2fc01b15bad04f67bec88328de6597"),
      "07d": (M / "levin-phase-floor-07d/review/final/extract_07d.jsonl",
              "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82")}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fx = lambda h: F(float.fromhex(h))
cen = {}; cen_unit = {}; shared = []
for w, (p, h) in EX.items():
    assert sha(p) == h, w
    for l in open(p):
        d = json.loads(l)
        if d.get("header"):
            continue
        cen[(w, d["key"])] = {(c["kind"], c["index"]): c for c in d["calls"]}
        cen_unit[(w, d["key"])] = d["unit"]
# the calls: every call present at both codes with |v08 - v07d| > e08 + e07d, exact
calls = []
for (w, k), cs in cen.items():
    if w != "08" or ("07d", k) not in cen:
        continue
    for ci, a in cs.items():
        b = cen[("07d", k)].get(ci)
        if b is None or a.get("value") is None or b.get("value") is None:
            continue
        va, ea, vb, eb = fx(a["value"]), fx(a["abserr"]), fx(b["value"]), fx(b["abserr"])
        if abs(va - vb) > ea + eb:
            calls.append((k, ci))
print("calls moved past the sum:", len(calls))



rows = []; problems = []; missing = []
for k, (kind, i) in sorted(calls):
    a = cen[("08", k)][(kind, i)]; b = cen[("07d", k)][(kind, i)]
    unit = cen_unit[("08", k)]
    sid = f"r8-{unit}-g{i}"
    if not (RD / f"{sid}-fccsplit.json").exists():  # read once as its 1e-7 twin (shown identical by the agent)
        twin = f"r8-{unit.replace('h-1e-8-', 'h-1e-7-')}-g{i}"
        sid = twin if (RD / f"{twin}-fccsplit.json").exists() else None
        if sid: shared.append(f"{unit} #{i} -> {twin}")
    if sid is None:
        missing.append(f"{k} {kind} #{i}"); continue
    rd = {}
    r = json.load(open(RD / f"{sid}-fccsplit.json")); h = r["header"]; cap = h["capture"]
    with open(cap["path"], "rb") as fb:
        fb.seek(cap["offset"]); blob = fb.read(cap["length"])
    if not (h["tool_sha256"] == TOOL and hashlib.sha256(blob).hexdigest() == cap["sha256"] and len(blob) == cap["length"]
            and cap.get("override") is None):
        problems.append(f"{sid}-fccsplit")
    for res in ("1", "2"):
        rd[f"fccsplit-r{res}"] = sum((F(Decimal(p["value_30"])) for p in r["readings"][res]["pieces"]), F(0))
    for res in (1, 2):
        qp = RD / f"{sid}-qawo-r{res}.json"
        if not qp.exists():
            rd_missing = f"{sid}-qawo-r{res}"; continue
        q = json.load(open(qp))
        ok = (q["tool_sha256"] == TOOL and sha(q["pickle"]) == q["pickle_sha256"] and q["route"] == "B" and q["res"] == res
              and q["impl"] == "qawo" and float(q["value_30"]).hex() == q["value_hex"] and q["sample"] == sid and q["index"] == i)
        if ok:
            rd[f"qawo-r{res}"] = F(Decimal(q["value_30"]))
        else:
            problems.append(f"{sid}-qawo-r{res}")
    ref = rd["fccsplit-r2"]; spread = max(rd.values()) - min(rd.values())
    assert a["label"] == b["label"] and a["x_span"] == b["x_span"]
    va, ea, vb, eb = fx(a["value"]), fx(a["abserr"]), fx(b["value"]), fx(b["abserr"])
    dv = abs(va - vb); r08, r07 = abs(va - ref) / ea, abs(vb - ref) / eb
    decided = spread < dv / 10
    rows.append(dict(key=k, kind=kind, index=i, sid=sid, readings=sorted(rd), spread_over_dv=float(spread / dv),
                     dv_over_sum=float(dv / (ea + eb)), decided=decided, ratio_08=float(r08), ratio_07d=float(r07),
                     ratio_08_exact=str(r08), ratio_07d_exact=str(r07), converged=[a["converged"], b["converged"]],
                     understates=([n for n, x in (("08", r08), ("07d", r07)) if x > 1] if decided else None)))
res = dict(script_sha256=sha(__file__), n_calls=len(calls), problems=problems, missing=missing, shared=shared, rows=rows)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print("script", res["script_sha256"], "reading problems", problems, "calls without readings", missing)
und = {}
for x in rows:
    und[str(x["understates"])] = und.get(str(x["understates"]), 0) + 1
print("scored", len(rows), "decided", sum(x["decided"] for x in rows), "understates tally", und)
print("ratio_08 max", max(x["ratio_08"] for x in rows), "ratio_07d min/max", min(x["ratio_07d"] for x in rows), max(x["ratio_07d"] for x in rows))
print("spread/dv max", max(x["spread_over_dv"] for x in rows), "sids shared:", len(rows) - len({x["sid"] for x in rows}))
