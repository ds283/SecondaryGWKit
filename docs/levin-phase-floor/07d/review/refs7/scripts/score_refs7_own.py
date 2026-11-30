"""Orchestrator's own score of refs7 (levin-phase-floor 07d, the seven calls moved past the sum of both codes' abserrs),
independent of the refs7 agent's scorer. Read only but for OUT_JSON.

usage: python -I -B score_refs7_own.py OUT_JSON

Readings: var/levin-phase-floor-07d/refs7/out/refs/readings/r7-<unit>-g<i>-{fccsplit,qawo-r1,qawo-r2}.json. Each is
accepted only if its tool SHA-256 is d37e633b... and its input hashes as recorded (the fccsplit header's capture blob
at its offset and length, with no override; the QAWO record's pickle); QAWO also: route B, impl qawo, res as named, value_30 rounding to value_hex. The reference is
split FCC r2, the exact sum of its pieces' value_30 (Fractions from Decimal); the spread is max - min over every
reading accepted (fccsplit r1, r2, qawo r1, r2), as 07c's review's refs_07c. Census values and abserrs at 07c and 07d are
read from my extract of 07d's census and 07c's review's extract of 07c's (SHA-256 asserted). A call is decided iff
spread < |v07c - v07d| / 10; the ratios |v - ref| / abserr are exact.
"""
import hashlib, json, sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
RD = M / "levin-phase-floor-07d/refs7/out/refs/readings"
TOOL = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"
EX = {"07d": (M / "levin-phase-floor-07d/review/final/extract_07d.jsonl",
              "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82"),
      "07c": (M / "levin-phase-floor-07c/review/final/extract_07c.jsonl",
              "df174c7f2d5659497e65040de6785e09847ea3fcd6ec9562cdb9ae6a40f165d1")}
CALLS = [("h-1e-8-3-13905", 2), ("h-1e-8-3-13905", 3), ("h-1e-8-0-33853", 4), ("h-1e-8-0-12591", 5),
         ("h-1e-8-3-37337", 1), ("h-1e-7-0-12977", 3), ("h-1e-8-0-33699", 4)]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fx = lambda h: F(float.fromhex(h))


def key(unit):
    p = unit.split("-")
    return f"{p[3]}-{p[4]}@{p[1]}-{p[2]}"


want = {key(u) for u, _ in CALLS}
cen = {}
for w, (p, h) in EX.items():
    assert sha(p) == h, w
    for l in open(p):
        d = json.loads(l)
        if d.get("header") or d["key"] not in want:
            continue
        cen[(w, d["key"])] = {(c["kind"], c["index"]): c for c in d["calls"]}
rows = []; problems = []
for unit, i in CALLS:
    sid = f"r7-{unit}-g{i}"
    rd = {}
    r = json.load(open(RD / f"{sid}-fccsplit.json")); h = r["header"]
    cap = h["capture"]  # the capture's SHA-256 is of its blob at (offset, length) in the inputs pickle
    with open(cap["path"], "rb") as fb:
        fb.seek(cap["offset"]); blob = fb.read(cap["length"])
    if not (h["tool_sha256"] == TOOL and r["sid"] == sid and hashlib.sha256(blob).hexdigest() == cap["sha256"]
            and len(blob) == cap["length"] and cap.get("override") is None):
        problems.append(f"{sid}-fccsplit")
    for res in ("1", "2"):
        rd[f"fccsplit-r{res}"] = sum((F(Decimal(p["value_30"])) for p in r["readings"][res]["pieces"]), F(0))
    for res in (1, 2):
        q = json.load(open(RD / f"{sid}-qawo-r{res}.json"))
        ok = (q["tool_sha256"] == TOOL and sha(q["pickle"]) == q["pickle_sha256"] and q["route"] == "B" and q["res"] == res
              and q["impl"] == "qawo" and float(q["value_30"]).hex() == q["value_hex"] and q["sample"] == sid
              and q["unit"] == unit and q["index"] == i)
        if ok:
            rd[f"qawo-r{res}"] = F(Decimal(q["value_30"]))
        else:
            problems.append(f"{sid}-qawo-r{res}")
    ref = rd["fccsplit-r2"]; spread = max(rd.values()) - min(rd.values())
    c = cen[("07c", key(unit))][("group", i)]; d = cen[("07d", key(unit))][("group", i)]
    assert c["label"] == d["label"] and c["x_span"] == d["x_span"]
    vc, ec, vd, ed = fx(c["value"]), fx(c["abserr"]), fx(d["value"]), fx(d["abserr"])
    dv = abs(vc - vd)
    rc, rdd = abs(vc - ref) / ec, abs(vd - ref) / ed
    decided = spread < dv / 10
    rows.append(dict(call=f"{unit} #{i}", group=d["label"].split("group ")[-1], ref=f"{float(ref):.18e}",
                     readings_minus_ref={k: float(v - ref) for k, v in rd.items()}, spread=float(spread), dv=float(dv),
                     dv_over_sum=float(dv / (ec + ed)), spread_over_dv=float(spread / dv), decided=decided,
                     ratio_07c=float(rc), ratio_07d=float(rdd), converged=[c["converged"], d["converged"]],
                     ref_to_07c_over_dv=float(abs(vc - ref) / dv), e07c=float(ec), e07d=float(ed),
                     understates=([n for n, x in (("07c", rc), ("07d", rdd)) if x > 1] if decided else None)))
res = dict(script_sha256=sha(__file__), problems=problems, rows=rows,
           d07_understates_converged=[x["call"] for x in rows if x["decided"] and x["ratio_07d"] > 1 and x["converged"][1]])
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print("script", res["script_sha256"], "reading problems", problems)
print(f"{'call':22} {'grp':6} {'spread/dv':>10} {'dec':4} {'r07c':>8} {'r07d':>8} {'|v07c-ref|/dv':>13} understates")
for x in rows:
    print(f"{x['call']:22} {x['group']:6} {x['spread_over_dv']:10.3g} {str(x['decided'])[0]:4} {x['ratio_07c']:8.4g} {x['ratio_07d']:8.4g} "
          f"{x['ref_to_07c_over_dv']:13.4g} {x['understates']}")
print("07d understates on a converged call:", res["d07_understates_converged"])
