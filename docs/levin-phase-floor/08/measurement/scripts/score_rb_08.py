"""levin-phase-floor prompt 08 Part A ((Rb)): check the (Rb) readings and form each call's reference. New in 08 Part A,
after refs7's score_refs7.py (its checks and its reference rule, unchanged in substance).

Checks (each a failure if not so): every command of the run exit 0 (out/rb08_results.json); per call the planned
readings present (split FCC r1 and r2 in one file; QAWO at each resolution the plan kept); the tool's SHA-256
(d37e633b...), its path this worktree's; fccsplit's capture SHA-256 equal to the call's capture, its spec unchanged, one
piece spanning the captured x_span exactly, split ratio 1.8; QAWO's pickle SHA-256 equal to the capture's, route B, Ray
uninitialised, value_30 rounding to value_hex.
**The reference:** split FCC resolution 2, the sum of its pieces' value_30. **Spread:** the largest minus the smallest
value over every reading taken, exact (Decimal, 60 digits). Keyed by "<row>|g<index>" (the integrand does not depend on
rtol, so the reference applies at both rtols).
Writes out/refs/rb_refs.json. Usage: PYTHONPATH=<tree> python -B score_rb_08.py
"""

import json
import sys
from decimal import Decimal, getcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, TREE, header_dict, sha256  # noqa: E402

getcontext().prec = 60
TOOL = TREE / "tools" / "filon_reference.py"
TOOL_SHA = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"


def main():
    out = ROOT / "out" / "refs" / "rb_refs.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    problems = []
    res = json.loads((ROOT / "out" / "rb08_results.json").read_text())
    if not all(r["exit"] == 0 for r in res["results"]):
        problems.append("a command did not exit 0")
    plan = json.loads((ROOT / "state" / "plan_rb08.json").read_text())
    planned = {j["name"] for j in plan["stages"][0]["jobs"]}
    ins = json.loads((ROOT / "out" / "refs" / "inputs_rb.json").read_text())["inputs"]
    rd = ROOT / "out" / "refs" / "readings"
    if sha256(TOOL) != TOOL_SHA:
        problems.append("the tool's SHA-256 differs now")
    calls, srcs = {}, []
    for key, e in sorted(ins.items()):
        vals, checks = {}, []
        fp = rd / f"{key}-fccsplit.json"
        srcs.append(fp)
        d = json.loads(fp.read_text())
        h = d["header"]
        cap_sha = e["pickle_sha256"]
        ok = (h["tool_sha256"] == TOOL_SHA and Path(h["tool"]) == TOOL and h["capture"]["sha256"] == cap_sha
              and h["spec_sha256"] == sha256(h["spec"]) and d["sid"] == key and d["split_ratio"] == 1.8
              and len(d["pieces"]) == 1 and sorted(d["readings"]) == ["1", "2"])
        if not ok:
            problems.append(f"{key}-fccsplit: header, input, spec or resolutions")
        for r, x in d["readings"].items():
            vals[f"fccsplit-r{r}"] = sum((Decimal(p["value_30"]) for p in x["pieces"]), Decimal(0))
        for r in (1, 2):
            name = f"{key}-qawo-r{r}"
            if name not in planned:
                continue
            q = json.loads((rd / f"{name}.json").read_text())
            srcs.append(rd / f"{name}.json")
            hexok = float(Decimal(q["value_30"])) == float.fromhex(q["value_hex"])
            okq = (q["tool_sha256"] == TOOL_SHA and q["pickle_sha256"] == cap_sha and q["route"] == "B"
                   and q["ray_initialized"] == [False, False] and hexok and q["unit"] == e["unit"]
                   and q["index"] == e["index"])
            if not okq:
                problems.append(f"{name}: checks")
            vals[f"qawo-r{r}"] = Decimal(q["value_30"])
        ref = vals["fccsplit-r2"]
        spread = max(vals.values()) - min(vals.values())
        row = "-".join(e["unit"].split("-")[-2:])
        calls[f"{row}|g{e['index']}"] = {"key": key, "unit": e["unit"], "index": e["index"], "rtol": e["rtol"],
                                         "reference_30": str(ref), "spread": str(spread),
                                         "readings_30": {k: str(v) for k, v in vals.items()}}
    doc = {"header": header_dict(__file__, inputs=srcs), "problems": problems, "calls": calls}
    out.write_text(json.dumps(doc, indent=1))
    print(f"{len(calls)} calls; problems: {problems or 'none'}")
    for k, c in calls.items():
        print(k, c["reference_30"][:22], "spread", c["spread"][:10], sorted(c["readings_30"]))


if __name__ == "__main__":
    main()
