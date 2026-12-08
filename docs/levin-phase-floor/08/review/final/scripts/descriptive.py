"""Final review (levin-phase-floor 08 Part C, §C.2; new in 08): the descriptive recounts from my extracts and readers'
outputs. Read only but for OUT_JSON.
usage: python -I -B descriptive.py OUT_JSON
- where the fix acts: calls, acted calls (num_knot_checks > 0), checks, values, solves, by kind (group; J cosine; Y
  sine) and rtol, from the result's counts (my extract_08); by knot band of each check's m, from my x9.json;
- `converged` against 07d's in each direction, each newly unconverged call with abserr/request (exact) and its counts;
- calls whose census summary has fewer returned re-solved leaves declaring D + |K - Q| than returned (knots_08);
- regions (sum of num_regions) by kind and rtol against 07d's (07d's review's extract_07d.jsonl);
- unit wall (wall_s summed by rtol; the largest unit) against 07d's, 07d's read from its checkpoint through 07d's
  review's index07d.json (file SHA-256 asserted, each line's SHA-256 checked);
- X6's ratio range, X7's pairs with an unconverged member (07's population from 07c's review's extract_07.jsonl).
"""
import hashlib, json, sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
FIN = M / "levin-phase-floor-08/review/final"
E7D = M / "levin-phase-floor-07d/review/final"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fx = lambda h: F(float.fromhex(h))
rep = {"script_sha256": sha(__file__)}


def load(p, want=None):
    h = sha(p); assert want is None or h == want, p
    rep.setdefault("inputs", {})[str(p)] = h
    out = {}
    with open(p) as f:
        next(f)
        for l in f:
            d = json.loads(l); d["c"] = {(c["kind"], c["index"]): c for c in d.pop("calls")}; out[d["key"]] = d
    return out


def kd(kind, label):
    return "group" if kind == "group" else ("J" if label.startswith("analytic J") else "Y" if label.startswith("analytic Y") else "?")


D = load(FIN / "extract_08.jsonl")
B = load(E7D / "extract_07d.jsonl", "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82")
acts = defaultdict(Counter); regs = defaultdict(Counter); nu = []; nc = []; decl_short = []; wall8 = Counter(); mx8 = (0, None)
for k, d in D.items():
    b = B[k]; rt = d["rtol"]
    wall8[rt] += d["wall_s"]; mx8 = max(mx8, (d["wall_s"], k))
    for ck, x in d["c"].items():
        y = b["c"][ck]; cls = f"{rt} {kd(ck[0], x['label'])}"
        a = acts[cls]
        a["calls"] += 1; a["acted"] += x["num_knot_checks"] > 0
        a["checks"] += x["num_knot_checks"]; a["values"] += x["num_knot_values"]; a["solves"] += x["num_knot_solves"]
        a["acted_equal_07d_five"] += x["num_knot_checks"] > 0 and (x["value"], x["abserr"], x["converged"], x["num_regions"],
                                                                     x["max_depth"]) == (y["value"], y["abserr"], y["converged"], y["num_regions"], y["max_depth"])
        r = regs[cls]; r["08"] += x["num_regions"]; r["07d"] += y["num_regions"]
        if y["converged"] != x["converged"]:
            row = dict(unit=d["unit"], kind=ck[0], index=ck[1], label=x["label"], abserr_08=x["abserr"], abserr_07d=y["abserr"],
                       request=x["request"], abserr_over_request_08=float(fx(x["abserr"]) / fx(x["request"])),
                       abserr_07d_over_request=float(fx(y["abserr"]) / fx(x["request"])),
                       counts=[x["num_knot_checks"], x["num_knot_values"], x["num_knot_solves"]],
                       regions=[y["num_regions"], x["num_regions"]], depth=[y["max_depth"], x["max_depth"]])
            (nu if y["converged"] else nc).append(row)
        s8 = x.get("k08") or {}
        if s8.get("n_decl_equal") is not None and s8["n_decl_equal"] < s8["n_returned"]:
            decl_short.append([d["unit"], ck[0], ck[1], s8["n_returned"], s8["n_decl_equal"], s8["returned_by_kind"]])
rep["acts_by_kind_rtol"] = {k: dict(v) for k, v in sorted(acts.items())}
rep["regions_by_kind_rtol"] = {k: dict(v) | {"ratio": v["08"] / v["07d"]} for k, v in sorted(regs.items())}
tot = Counter()
for v in regs.values():
    tot.update(v)
rep["regions_all"] = dict(tot) | {"ratio": tot["08"] / tot["07d"]}
grp = Counter(); 
for k, v in regs.items():
    grp["08" if True else ""] += 0
rep["newly_unconverged"] = nu; rep["newly_converged"] = nc
rep["calls_with_returned_resolved_leaf_not_declaring_D_plus_T"] = decl_short
# the knot bands, from x9.json
x9 = json.load(open(FIN / "x9.json")); rep["inputs"][str(FIN / "x9.json")] = sha(FIN / "x9.json")
rep["acts_by_kind_band_rtol"] = {k: v for k, v in x9["acts"].items() if len(k.split()) == 3}
# 07d's unit wall
ix = json.load(open(E7D / "index07d.json")); assert ix["sha256"] == "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
wall7 = Counter(); mx7 = (0, None); ratios = []
with open(M / "runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl", "rb") as f:
    for key in sorted(ix["units"]):
        e = ix["units"][key]; f.seek(e[0]); raw = f.read(e[1])
        assert hashlib.sha256(raw).hexdigest() == e[2]
        dd = json.loads(raw)["data"]
        wall7[dd["rtol"]] += dd["wall_s"]; mx7 = max(mx7, (dd["wall_s"], key))
rep["unit_wall"] = {rt: dict(s08=wall8[rt], s07d=wall7[rt], ratio=wall8[rt] / wall7[rt]) for rt in ("1e-7", "1e-8")}
rep["unit_wall_all"] = dict(s08=sum(wall8.values()), s07d=sum(wall7.values()), ratio=sum(wall8.values()) / sum(wall7.values()))
rep["largest_unit_wall"] = {"08": mx8, "07d": mx7}
# X6 range, X7's unconverged-member pairs
X = json.load(open(FIN / "x4x6.json")); y6 = X["Y6"]["rows"]
rep["X6_ratio_range"] = [min(r["ratio"] for r in y6), max(r["ratio"] for r in y6)]
rep["X6_ratio_range_07d"] = [min(r["ratio_07b"] for r in y6), max(r["ratio_07b"] for r in y6)]
E7 = load(M / "levin-phase-floor-07c/review/final/extract_07.jsonl", "71c18d73c861a0ccd38b36cdc56fad2b00aead987a8a025145ab39f5c57c0554")
pairs = defaultdict(dict)
for k, s in E7.items():
    for ck, c7 in s["c"].items():
        if c7["locates"] or c7["guards"]:
            pairs[(s["row"], ck)][s["rtol"]] = D[k]["c"][ck]["converged"]
rep["X7_pairs"] = len(pairs)
rep["X7_pairs_with_unconverged_member"] = [[r, list(ck), v] for (r, ck), v in pairs.items() if not all(v.values())]
Path(sys.argv[1]).write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps({k: v for k, v in rep.items()}, indent=1, default=str)[:20000])
