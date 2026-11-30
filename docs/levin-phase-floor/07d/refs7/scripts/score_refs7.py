"""levin-phase-floor prompt 07d, refs7 (new in refs7): check the run's 28 readings and score the seven calls at both codes.

**Readings checked** (each a failure if not so; Part A's score_07d.py ``my_refs`` read the values without these checks,
so they are added here):
- the run: registry state ``done``, exit 0; every planned command in out/refs7_results.json with exit 0;
- every planned reading present: per call, fccsplit (resolutions 1 and 2, one file) and QAWO r1 and r2;
- the tool: ``tool_sha256`` d37e633b..., its path this worktree's, and the file's SHA-256 now the same;
- the input: QAWO's ``pickle_sha256`` equal to the capture's blob SHA-256 (out/capture_refs7.json) and to the pickle
  file's SHA-256 now; fccsplit's header ``capture.sha256`` equal to the capture's, its ``spec_sha256`` equal to the spec
  file's now, and its ``script_sha256`` equal to leafref_refs7.py's now;
- the call: sid, unit and index (QAWO) as planned; ``route_of`` and ``route`` B (QAWO); fccsplit's one piece spanning the
  captured x_span exactly (hex), at split ratio 1.8, both resolutions present; Ray uninitialised (QAWO);
- QAWO's ``value_30`` against its ``value_hex``: float(Decimal(value_30)) (correctly rounded) equal to the hex.

**The reference** (07d Part A's rule, state/refs_rule_calls_07d.txt, as its scorer formed it): split FCC resolution 2
(``fccsplit-r2``; FCC resolution 2 where there is no split FCC), the sum of its pieces' ``value_30`` (one piece here). Its
**spread** is the largest minus the smallest value over every reading taken (fccsplit r1, r2, QAWO r1, r2), computed
exactly from the 30-digit strings (Decimal, 60 digits); Part A's float(max - min) is recorded beside it.

**Scores** (the brief): v and e of each code from its census checkpoint record (hex, out/census_calls_refs7.json, read by
extract_refs7.py from the SHA-256-checked checkpoints); |v - ref| / e at 07c and at 07d as exact Fractions (the reference
by Fraction(Decimal(value_30))); **decided** iff spread < 0.1 |v07c - v07d|, else undecided, not scored; on a decided call
the code with ratio > 1 understates. Beside: Part A's "scored" rule (spread <= min(e07c, e07d)/100), each reading's offset
from the reference over |v07c - v07d| and over min(e), and whether #2 and #3 of h-1e-8-3-13905 read the same.
Writes out/scores.json and out/scores.md (refusing to overwrite). Usage: PYTHONPATH=<tree>:<scripts> python -B score_refs7.py
"""

import json
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import MAIN, header, sha256  # noqa: E402

getcontext().prec = 60
TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")
TOOL = TREE / "tools" / "filon_reference.py"
TOOL_SHA = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"
RUN = MAIN / "var" / "runs" / "levin-phase-floor-07d-refs7-20261126T132734"


def F(x):
    return Fraction(float.fromhex(x))


def g(x):
    return float(x)


def main():
    out_j, out_m = ROOT / "out" / "scores.json", ROOT / "out" / "scores.md"
    for p in (out_j, out_m):
        if p.exists():
            raise SystemExit(f"{p} exists")
    problems = []

    def need(cond, what):
        if not cond:
            problems.append(what)

    status = json.loads((RUN / "status.json").read_text())
    need(status["state"] == "done" and status["exit_code"] == 0, f"run state {status['state']} exit {status['exit_code']}")
    res_p = ROOT / "out" / "refs7_results.json"
    results = {r["name"]: r for r in json.loads(res_p.read_text())["results"]}
    plan_p = ROOT / "state" / "plan_refs.json"
    plan = json.loads(plan_p.read_text())
    for j in plan["stages"][0]["jobs"]:
        need(results.get(j["name"], {}).get("exit") == 0, f"{j['name']}: exit {results.get(j['name'])}")
    need(sha256(TOOL) == TOOL_SHA, "the tool's SHA-256 now")
    leaf_sha = sha256(HERE / "leafref_refs7.py")
    caps = {c["sid"]: c for c in json.loads((ROOT / "out" / "capture_refs7.json").read_text())}
    cen_p = ROOT / "out" / "census_calls_refs7.json"
    cen = json.loads(cen_p.read_text())["calls"]
    inputs = json.loads((ROOT / "out" / "refs" / "inputs_r7.json").read_text())["inputs"]
    rd = ROOT / "out" / "refs" / "readings"
    srcs = [res_p, plan_p, cen_p, ROOT / "out" / "capture_refs7.json", ROOT / "out" / "refs" / "inputs_r7.json"]
    rows = []
    for c in cen:
        sid = c["sid"]
        key = "r7-" + sid.replace("|", "-")
        cap = caps[sid]
        inp = inputs[key]
        need(inp["pickle_sha256"] == cap["sha256"] and sha256(inp["pickle"]) == cap["sha256"], f"{key}: input pickle")
        vals, checks = {}, []
        # split FCC, resolutions 1 and 2
        fp = rd / f"{key}-fccsplit.json"
        srcs.append(fp)
        d = json.loads(fp.read_text())
        h = d["header"]
        spec_p = Path(h["spec"])
        ok = (h["tool_sha256"] == TOOL_SHA and Path(h["tool"]) == TOOL and h["capture"]["sha256"] == cap["sha256"]
              and h["spec_sha256"] == sha256(spec_p) and h["script_sha256"] == leaf_sha and d["sid"] == key
              and d["split_ratio"] == 1.8 and len(d["pieces"]) == 1
              and [d["pieces"][0]["lo"], d["pieces"][0]["hi"]] == c["at_07d"]["x_span"]
              and sorted(d["readings"]) == ["1", "2"])
        need(ok, f"{key}-fccsplit: header, input, span or resolutions")
        for r, x in d["readings"].items():
            need(len(x["pieces"]) == 1, f"{key}-fccsplit r{r}: pieces")
            vals[f"fccsplit-r{r}"] = sum((Decimal(p["value_30"]) for p in x["pieces"]), Decimal(0))
        checks.append({"file": fp.name, "ok": ok, "n_split_edges": d["n_split_edges"], "n_edges": d["n_edges"],
                       "direct_segments": {r: sum(p["direct_segments"] for p in x["pieces"]) for r, x in d["readings"].items()},
                       "wall_s": {r: x["wall_s"] for r, x in d["readings"].items()}})
        # QAWO, resolutions 1 and 2
        for r in (1, 2):
            qp = rd / f"{key}-qawo-r{r}.json"
            srcs.append(qp)
            q = json.loads(qp.read_text())
            hexok = float(Decimal(q["value_30"])) == float.fromhex(q["value_hex"])
            ok = (q["tool_sha256"] == TOOL_SHA and Path(q["tool"]) == TOOL and q["pickle_sha256"] == cap["sha256"]
                  and q["sample"] == key and q["unit"] == c["unit"] and q["index"] == c["index"] and q["route_of"] == "B"
                  and q["route"] == "B" and q["impl"] == "qawo" and q["res"] == r and q["ray_initialized"] == [False, False]
                  and hexok)
            need(ok, f"{key}-qawo-r{r}: tool, input, call, route, Ray or value_30/value_hex")
            vals[f"qawo-r{r}"] = Decimal(q["value_30"])
            checks.append({"file": qp.name, "ok": ok, "value_30_rounds_to_value_hex": hexok, "wall_s": q["wall_s"]})
        key2 = "fccsplit-r2" if "fccsplit-r2" in vals else "fcc-r2"
        ref = vals[key2]
        spread_d = max(vals.values()) - min(vals.values())
        refF, spreadF = Fraction(ref), Fraction(spread_d)
        v7c, e7c = F(c["at_07c"]["value"]), F(c["at_07c"]["abserr"])
        v7d, e7d = F(c["at_07d"]["value"]), F(c["at_07d"]["abserr"])
        dv = abs(v7c - v7d)
        r7c, r7d = abs(v7c - refF) / e7c, abs(v7d - refF) / e7d
        decided = spreadF < dv / 10
        under = None
        if decided:
            under = [n for n, rr in (("07c", r7c), ("07d", r7d)) if rr > 1] or ["neither"]
        emin = min(e7c, e7d)
        rows.append({
            "sid": sid, "group": c["group"], "rtol": c["at_07d"]["rtol"], "reference_key": key2, "reference_30": str(ref),
            "readings_30": {k: str(v) for k, v in sorted(vals.items())},
            "reading_minus_ref_over_dv": {k: g((Fraction(v) - refF) / dv) for k, v in sorted(vals.items())},
            "reading_minus_ref_over_min_e": {k: g((Fraction(v) - refF) / emin) for k, v in sorted(vals.items())},
            "spread": str(spread_d), "spread_partA_float": float(spread_d), "abs_dv": g(dv),
            "spread_over_dv": g(spreadF / dv), "decided": decided,
            "v07c": c["at_07c"]["value"], "e07c": c["at_07c"]["abserr"], "v07d": c["at_07d"]["value"],
            "e07d": c["at_07d"]["abserr"], "converged_07c": c["at_07c"]["converged"], "converged_07d": c["at_07d"]["converged"],
            "ratio_07c": g(r7c), "ratio_07d": g(r7d),
            "ratio_07c_fraction": f"{r7c.numerator}/{r7c.denominator}", "ratio_07d_fraction": f"{r7d.numerator}/{r7d.denominator}",
            "understates": under, "e07c_over_e07d": g(e7c / e7d),
            "partA_scored": spreadF <= emin / 100, "spread_over_min_e": g(spreadF / emin),
            "v07c_minus_ref_over_dv": g((v7c - refF) / dv), "v07d_minus_ref_over_dv": g((v7d - refF) / dv),
            "reading_checks": checks,
        })
    by = {r["sid"]: r for r in rows}
    a, b = by["h-1e-8-3-13905|g2"], by["h-1e-8-3-13905|g3"]
    same23 = {"readings_identical": a["readings_30"] == b["readings_30"],
              "census_07c_identical": (a["v07c"], a["e07c"]) == (b["v07c"], b["e07c"]),
              "census_07d_identical": (a["v07d"], a["e07d"]) == (b["v07d"], b["e07d"])}
    flag = [r["sid"] for r in rows if r["decided"] and r["converged_07d"] and r["ratio_07d"] > 1]
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d refs7: the seven calls scored at 07c and 07d", srcs)
    doc = {"header": hdr, "problems": problems, "all_readings_check": not problems,
           "seven_07d_understates_converged_decided": flag, "h13905_g2_g3": same23, "calls": rows}
    out_j.write_text(json.dumps(doc, indent=1))
    L = ["# levin-phase-floor 07d refs7: the seven calls scored", ""] + [f"<!-- {l[2:]} -->" for l in hdr] + [""]
    L += [f"Readings checked: {'all hold' if not problems else 'PROBLEMS: ' + '; '.join(problems)}.", ""]
    L += ["**07d understates on a decided converged call: " + (", ".join(flag) if flag else "none") + ".**", ""]
    L += ["| call | group | reference (fccsplit-r2) | spread | spread / abs(dv) | decided | ratio 07c | ratio 07d | understates |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['sid']}` | {r['group']} | {Decimal(r['reference_30']):.20e} | {r['spread_partA_float']:.3g} | "
                 f"{r['spread_over_dv']:.3g} | {'yes' if r['decided'] else 'no (not scored)'} | {r['ratio_07c']:.4g} | "
                 f"{r['ratio_07d']:.4g} | {', '.join(r['understates']) if r['understates'] else '—'} |")
    L += ["", "Each reading's offset from the reference, over |v07c − v07d|:", "",
          "| call | fccsplit-r1 | qawo-r1 | qawo-r2 | (v07c − ref)/abs(dv) | (v07d − ref)/abs(dv) |", "|---|---|---|---|---|---|"]
    for r in rows:
        o = r["reading_minus_ref_over_dv"]
        L.append(f"| `{r['sid']}` | {o['fccsplit-r1']:.3g} | {o['qawo-r1']:.3g} | {o['qawo-r2']:.3g} | "
                 f"{r['v07c_minus_ref_over_dv']:.4g} | {r['v07d_minus_ref_over_dv']:.4g} |")
    L += ["", f"#2 and #3 of h-1e-8-3-13905: {same23}.", ""]
    out_m.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out_j} {sha256(out_j)}")
    print(f"wrote {out_m} {sha256(out_m)}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
