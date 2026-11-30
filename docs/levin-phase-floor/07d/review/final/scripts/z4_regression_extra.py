"""Final review (levin-phase-floor 07d Part C, §C.2), supplementary to z4z6.py: every call of 07d Part A's
"regression" and "regression R2-28" sets (scores_07d.json `calls`, `scored` true) scored from 07d's census against
Part A's reference, by 07's rule (honest iff |v - ref| <= abserr, exact; unconverged passes). This covers §9.4.5's
`R:a:W2-0-12977-5`, which Z4's listed sources do not name. The census call is the one Part A''s V93T10 replay records
name (header.capture.census, unique per sid). As a check of reference and call together, each ratio at 07c's census is
compared with scores_07d.json's by.tree.ratio. Read only but for OUT_JSON.

usage: python -I -B z4_regression_extra.py OUT_JSON
"""
import hashlib, json, sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
SC = M / "levin-phase-floor-07d/measurement/out/tables/scores_07d.json"
REPD = M / "levin-phase-floor-07d/measurement-a2/out/replays/V93T10"
EX = {"07d": (M / "levin-phase-floor-07d/review/final/extract_07d.jsonl", None),
      "07c": (M / "levin-phase-floor-07c/review/final/extract_07c.jsonl",
              "df174c7f2d5659497e65040de6785e09847ea3fcd6ec9562cdb9ae6a40f165d1")}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fx = lambda h: F(float.fromhex(h))


def load(w):
    p, want = EX[w]; h = sha(p); assert want is None or h == want
    out = {}
    with open(p) as f:
        assert json.loads(f.readline())["census"] == w
        for l in f:
            d = json.loads(l); out[d["key"]] = {(c["kind"], c["index"]): c for c in d["calls"]}
    return out, h


D, hD = load("07d"); C, hC = load("07c")
sc = json.load(open(SC))
cen = {}
for f_ in sorted(REPD.iterdir()):
    r = json.load(open(f_)); cen.setdefault(r["sid"], set()).add(r["header"]["capture"]["census"])
rows = []; skipped = []
for sid, v in sorted(sc["calls"].items()):
    if not v["set"].startswith("regression"):
        continue
    if not v["scored"]:
        skipped.append(sid); continue
    (cname,) = cen[sid]
    if not cname.startswith("h-"):
        skipped.append(sid + " -> " + cname); continue
    unit, ci = cname.split("|"); p = unit.split("-")
    key = f"{p[3]}-{p[4]}@{p[1]}-{p[2]}"; ck = ({"a": "analytic", "g": "group"}[ci[0]], int(ci[1:]))
    d, c = D[key][ck], C[key][ck]
    ref = F(Decimal(v["ref"]))
    rd = abs(fx(d["value"]) - ref) / fx(d["abserr"]); rc = abs(fx(c["value"]) - ref) / fx(c["abserr"])
    tr = v["by"]["tree"]
    rows.append(dict(sid=sid, set=v["set"], census=cname, converged=d["converged"], ratio=float(rd), ratio_07c=float(rc),
                     tree_ratio=tr["ratio"], tree_ok=abs(float(rc) - tr["ratio"]) <= 1e-9 * max(1.0, tr["ratio"])
                     and c["converged"] == tr["converged"], cc=[d[n] for n in ("num_cc_solves", "num_cc_gate_route_changes",
                                                                                "num_cc_noise_set", "num_cc_resampled")],
                     verdict="honest" if rd <= 1 else ("unconverged" if not d["converged"] else "NOT honest")))
res = dict(script_sha256=sha(__file__), inputs={str(SC): sha(SC), "07d": hD, "07c": hC}, n=len(rows), skipped=skipped,
           tree_mismatch=[r["sid"] for r in rows if not r["tree_ok"]],
           not_honest=[(r["sid"], r["ratio"]) for r in rows if r["verdict"] == "NOT honest"],
           unconverged=[(r["sid"], r["ratio"]) for r in rows if not r["converged"]],
           max_converged_excl_R2_28=max(((r["sid"], r["ratio"]) for r in rows
                                         if r["converged"] and r["set"] != "regression R2-28"), key=lambda t: t[1]),
           W2=[r for r in rows if r["sid"].startswith("R:a:W2-")], rows=rows)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
