"""levin-phase-floor prompt 08, refs8: check the run's readings and score the 55 calls at 07d's code and at 08's. After
07d refs7's score_refs7.py (copied byte for byte into scripts/from_07d_refs7/), whose checks and rules are kept; it is
rewritten rather than edited because the codes (07d, 08), the call list (55 calls on 54 integrands, read from
state/grouping_refs8.json), the dropped QAWO readings and the refs7 cross-check differ throughout (diff in
out/diff_score_refs8.txt).

**Readings checked** (each a failure if not so), refs7's checks:
- the run: registry state ``done``, exit 0; every planned command in out/refs8_results.json with exit 0;
- every planned reading present: per integrand, fccsplit (resolutions 1 and 2, one file) and each QAWO the plan holds
  (the plan's ``qawo_dropped`` are the only ones absent);
- the tool: ``tool_sha256`` d37e633b..., its path this worktree's, and the file's SHA-256 now the same;
- the input: QAWO's ``pickle_sha256`` equal to the read call's capture blob SHA-256 (out/capture_refs8.json) and to the
  pickle file's SHA-256 now; fccsplit's header ``capture.sha256`` equal to the capture's, its ``spec_sha256`` equal to
  the spec file's now, and its ``script_sha256`` equal to leafref_refs8.py's now;
- the call: sample, unit and index (QAWO) as planned; ``route_of`` and ``route`` B (QAWO); fccsplit's one piece spanning
  the captured x_span exactly (hex) of the read call and of every call scored on it, at split ratio 1.8, both
  resolutions present; Ray uninitialised (QAWO);
- QAWO's ``value_30`` against its ``value_hex``: float(Decimal(value_30)) (correctly rounded) equal to the hex.

**The reference** (refs7's): fccsplit-r2 (fcc-r2 where there is no split FCC), the sum of its pieces' ``value_30``.
**Spread**: max - min over every reading taken, exact (Decimal, 60 digits, then Fraction); float beside it.

**Scores**: v and e of each code from the census checkpoint records (hex; out/census_calls_refs8.json, read by
extract_refs8.py from the SHA-256-checked checkpoints); |v - ref| / e at 07d and at 08 as exact Fractions; **decided**
iff spread < 0.1 |v07d - v08| (refs7's), else not scored; on a decided call each code with ratio > 1 understates
("neither" if none). Beside: Part A's "scored" rule (spread <= min(e07d, e08)/100). Descriptive: each reading's offset
from the reference over |dv| and over min(e); calls with equal census records and whether their readings are equal digit
for digit; for refs7's calls among the 55, refs7's reference (docs/levin-phase-floor/07d/refs7/out/scores.json, read
only) against this one.
Writes out/scores.json and out/scores.md (refusing to overwrite). Usage: PYTHONPATH=<tree>:<scripts> python -B score_refs8.py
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
TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")
TOOL = TREE / "tools" / "filon_reference.py"
TOOL_SHA = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"
RUN = MAIN / "var" / "runs" / "levin-phase-floor-08-refs8-20261204T103124"
REFS7_SCORES = TREE / "docs" / "levin-phase-floor" / "07d" / "refs7" / "out" / "scores.json"


def F(x):
    return Fraction(float.fromhex(x))


def g(x):
    return float(x)


def fr(x):
    return f"{x.numerator}/{x.denominator}"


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
    res_p = ROOT / "out" / "refs8_results.json"
    results = {r["name"]: r for r in json.loads(res_p.read_text())["results"]}
    plan_p = ROOT / "state" / "plan_refs.json"
    plan = json.loads(plan_p.read_text())
    jobs = {j["name"] for j in plan["stages"][0]["jobs"]}
    for j in plan["stages"][0]["jobs"]:
        need(results.get(j["name"], {}).get("exit") == 0, f"{j['name']}: exit {results.get(j['name'])}")
    need(sha256(TOOL) == TOOL_SHA, "the tool's SHA-256 now")
    leaf_sha = sha256(HERE / "leafref_refs8.py")
    caps = {c["sid"]: c for c in json.loads((ROOT / "out" / "capture_refs8.json").read_text())}
    cen_p = ROOT / "out" / "census_calls_refs8.json"
    cen = json.loads(cen_p.read_text())["calls"]
    grp_p = ROOT / "state" / "grouping_refs8.json"
    reading_of = json.loads(grp_p.read_text())["reading_of"]
    inp_p = ROOT / "out" / "refs" / "inputs_r8.json"
    inputs = json.loads(inp_p.read_text())["inputs"]
    rd = ROOT / "out" / "refs" / "readings"
    srcs = [res_p, plan_p, cen_p, ROOT / "out" / "capture_refs8.json", inp_p, grp_p, REFS7_SCORES]
    span_of = {c["sid"]: c["at_08"]["x_span"] for c in cen}
    read_cache = {}

    def read_integrand(rsid):
        """Every reading of the integrand read as call rsid, checked."""
        if rsid in read_cache:
            return read_cache[rsid]
        key = "r8-" + rsid.replace("|", "-")
        cap = caps[rsid]
        inp = inputs[key]
        need(inp["pickle_sha256"] == cap["sha256"] and sha256(inp["pickle"]) == cap["sha256"], f"{key}: input pickle")
        vals, checks = {}, []
        fp = rd / f"{key}-fccsplit.json"
        srcs.append(fp)
        d = json.loads(fp.read_text())
        h = d["header"]
        spec_p = Path(h["spec"])
        ok = (h["tool_sha256"] == TOOL_SHA and Path(h["tool"]) == TOOL and h["capture"]["sha256"] == cap["sha256"]
              and h["spec_sha256"] == sha256(spec_p) and h["script_sha256"] == leaf_sha and d["sid"] == key
              and d["split_ratio"] == 1.8 and len(d["pieces"]) == 1
              and [d["pieces"][0]["lo"], d["pieces"][0]["hi"]] == span_of[rsid]
              and sorted(d["readings"]) == ["1", "2"])
        need(ok, f"{key}-fccsplit: header, input, span or resolutions")
        for r, x in d["readings"].items():
            need(len(x["pieces"]) == 1, f"{key}-fccsplit r{r}: pieces")
            vals[f"fccsplit-r{r}"] = sum((Decimal(p["value_30"]) for p in x["pieces"]), Decimal(0))
        checks.append({"file": fp.name, "ok": ok, "n_split_edges": d["n_split_edges"], "n_edges": d["n_edges"],
                       "direct_segments": {r: sum(p["direct_segments"] for p in x["pieces"]) for r, x in d["readings"].items()},
                       "wall_s": {r: x["wall_s"] for r, x in d["readings"].items()}})
        unit, index = rsid.split("|")[0], int(rsid.split("|g")[1])
        for r in (1, 2):
            name = f"{key}-qawo-r{r}"
            dropped = f"qawo_r{r}" in (plan.get("qawo_dropped", {}).get(key, {}).get("dropped") or [])
            qp = rd / f"{name}.json"
            if dropped:
                need(name not in jobs and not qp.exists(), f"{name}: dropped but planned or present")
                checks.append({"file": qp.name, "dropped_by_30_min_rule": True})
                continue
            need(name in jobs, f"{name}: not planned")
            srcs.append(qp)
            q = json.loads(qp.read_text())
            hexok = float(Decimal(q["value_30"])) == float.fromhex(q["value_hex"])
            ok = (q["tool_sha256"] == TOOL_SHA and Path(q["tool"]) == TOOL and q["pickle_sha256"] == cap["sha256"]
                  and sha256(q["pickle"]) == cap["sha256"]
                  and q["sample"] == key and q["unit"] == unit and q["index"] == index and q["route_of"] == "B"
                  and q["route"] == "B" and q["impl"] == "qawo" and q["res"] == r and q["ray_initialized"] == [False, False]
                  and hexok)
            need(ok, f"{name}: tool, input, call, route, Ray or value_30/value_hex")
            vals[f"qawo-r{r}"] = Decimal(q["value_30"])
            checks.append({"file": qp.name, "ok": ok, "value_30_rounds_to_value_hex": hexok, "wall_s": q["wall_s"]})
        read_cache[rsid] = (key, vals, checks)
        return read_cache[rsid]

    rows = []
    for c in cen:
        sid = c["sid"]
        rsid = reading_of[sid]
        need(span_of[sid] == span_of[rsid], f"{sid}: span differs from its reading's call {rsid}")
        key, vals, checks = read_integrand(rsid)
        key2 = "fccsplit-r2" if "fccsplit-r2" in vals else "fcc-r2"
        ref = vals[key2]
        spread_d = max(vals.values()) - min(vals.values())
        refF, spreadF = Fraction(ref), Fraction(spread_d)
        v7, e7 = F(c["at_07d"]["value"]), F(c["at_07d"]["abserr"])
        v8, e8 = F(c["at_08"]["value"]), F(c["at_08"]["abserr"])
        dv = abs(v7 - v8)
        r7, r8 = abs(v7 - refF) / e7, abs(v8 - refF) / e8
        decided = spreadF < dv / 10
        under = None
        if decided:
            under = [n for n, rr in (("07d", r7), ("08", r8)) if rr > 1] or ["neither"]
        emin = min(e7, e8)
        rows.append({
            "sid": sid, "read_as": key, "group": c["at_08"]["group"], "rtol": c["at_08"]["rtol"],
            "move_over_sum": c["ratio"], "move_over_sum_fraction": c["ratio_fraction"],
            "reference_key": key2, "reference_30": str(ref),
            "readings_30": {k: str(v) for k, v in sorted(vals.items())},
            "readings_taken": sorted(vals),
            "reading_minus_ref_over_dv": {k: g((Fraction(v) - refF) / dv) for k, v in sorted(vals.items())},
            "reading_minus_ref_over_min_e": {k: g((Fraction(v) - refF) / emin) for k, v in sorted(vals.items())},
            "spread": str(spread_d), "spread_float": float(spread_d), "abs_dv": g(dv),
            "abs_dv_fraction": fr(dv),
            "spread_over_dv": g(spreadF / dv), "spread_over_dv_fraction": fr(spreadF / dv), "decided": decided,
            "v07d": c["at_07d"]["value"], "e07d": c["at_07d"]["abserr"], "v08": c["at_08"]["value"],
            "e08": c["at_08"]["abserr"], "converged_07d": c["at_07d"]["converged"], "converged_08": c["at_08"]["converged"],
            "ratio_07d": g(r7), "ratio_08": g(r8), "ratio_07d_fraction": fr(r7), "ratio_08_fraction": fr(r8),
            "understates": under, "e08_over_e07d": g(e8 / e7),
            "partA_scored": spreadF <= emin / 100, "spread_over_min_e": g(spreadF / emin),
            "v07d_minus_ref_over_dv": g((v7 - refF) / dv), "v08_minus_ref_over_dv": g((v8 - refF) / dv),
            "knot_counts_08": [c["at_08"].get("num_knot_checks"), c["at_08"].get("num_knot_values"),
                               c["at_08"].get("num_knot_solves")],
            "reading_checks": checks,
        })
    # descriptive: calls with equal census records at both codes, and whether their readings are equal
    by_rec = {}
    for r in rows:
        by_rec.setdefault((r["v07d"], r["e07d"], r["v08"], r["e08"]), []).append(r)
    same_records = [{"calls": [r["sid"] for r in rs], "read_as": sorted({r["read_as"] for r in rs}),
                     "readings_identical": all(r["readings_30"] == rs[0]["readings_30"] for r in rs)}
                    for rs in by_rec.values() if len(rs) > 1]
    # descriptive: refs7's references of the same calls
    r7s = {x["sid"]: x for x in json.loads(REFS7_SCORES.read_text())["calls"]}
    cross7 = []
    for r in rows:
        x = r7s.get(r["sid"])
        if x is None:
            continue
        d_ = Fraction(Decimal(r["reference_30"])) - Fraction(Decimal(x["reference_30"]))
        cross7.append({"sid": r["sid"], "refs8_reference_30": r["reference_30"], "refs7_reference_30": x["reference_30"],
                       "identical": r["reference_30"] == x["reference_30"],
                       "difference_over_dv_08": g(d_ / Fraction(r["abs_dv_fraction"])),
                       "refs7_readings_identical": x["readings_30"] == r["readings_30"],
                       "refs7_ratio_07d": x["ratio_07d"], "refs8_ratio_07d": r["ratio_07d"]})
    dec = [r for r in rows if r["decided"]]
    cnt = {"n_calls": len(rows), "n_integrands_read": len(read_cache), "decided": len(dec),
           "undecided": len(rows) - len(dec), "partA_scored": sum(r["partA_scored"] for r in rows),
           "understates_08_only": sum(1 for r in dec if r["understates"] == ["08"]),
           "understates_07d_only": sum(1 for r in dec if r["understates"] == ["07d"]),
           "understates_both": sum(1 for r in dec if r["understates"] == ["07d", "08"]),
           "understates_neither": sum(1 for r in dec if r["understates"] == ["neither"])}
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: the 55 calls scored at 07d and 08", srcs)
    doc = {"header": hdr, "problems": problems, "all_readings_check": not problems, "counts": cnt,
           "same_census_records": same_records, "refs7_cross_check": cross7, "calls": rows}
    out_j.write_text(json.dumps(doc, indent=1))
    L = ["# levin-phase-floor 08 refs8: the 55 calls moved past the sum, scored at 07d and 08", ""]
    L += [f"<!-- {l[2:]} -->" for l in hdr] + [""]
    L += [f"Readings checked: {'all hold' if not problems else 'PROBLEMS: ' + '; '.join(problems)}.", ""]
    L += [f"Counts: {json.dumps(cnt)}", ""]
    L += ["Reference = fccsplit-r2; spread = max − min over every reading, exact; decided iff spread < 0.1 |v07d − v08|; "
          "ratio = |v − ref| / abserr (exact Fraction, shown rounded); Part A's rule: spread ≤ min(e)/100.", ""]
    L += ["| # | call | group | move/sum | reference (fccsplit-r2) | spread/abs(dv) | decided | Part A | ratio 07d | ratio 08 | understates |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        L.append(f"| {i} | `{r['sid']}` | {r['group']} | {r['move_over_sum']:.4g} | {Decimal(r['reference_30']):.20e} | "
                 f"{r['spread_over_dv']:.3g} | {'yes' if r['decided'] else 'no (not scored)'} | "
                 f"{'yes' if r['partA_scored'] else 'no'} | {r['ratio_07d']:.4g} | {r['ratio_08']:.4g} | "
                 f"{', '.join(r['understates']) if r['understates'] else '—'} |")
    L += ["", "Each reading's offset from the reference, over |v07d − v08| (— where not taken):", "",
          "| call | fccsplit-r1 | qawo-r1 | qawo-r2 | (v07d − ref)/abs(dv) | (v08 − ref)/abs(dv) | spread/min(e) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        o = r["reading_minus_ref_over_dv"]
        f_ = lambda k: f"{o[k]:.3g}" if k in o else "—"  # noqa: E731
        L.append(f"| `{r['sid']}` | {f_('fccsplit-r1')} | {f_('qawo-r1')} | {f_('qawo-r2')} | "
                 f"{r['v07d_minus_ref_over_dv']:.4g} | {r['v08_minus_ref_over_dv']:.4g} | {r['spread_over_min_e']:.3g} |")
    L += ["", "Calls with equal census records at both codes:", ""]
    L += [f"- {s['calls']}: read as {s['read_as']}; readings identical {s['readings_identical']}" for s in same_records]
    L += ["", "refs7's calls among the 55 (refs7's reference against this one):", ""]
    L += [f"- `{x['sid']}`: identical {x['identical']}; (refs8 − refs7)/abs(dv08) {x['difference_over_dv_08']:.3g}; "
          f"ratio 07d refs7 {x['refs7_ratio_07d']:.4g}, refs8 {x['refs8_ratio_07d']:.4g}" for x in cross7]
    out_m.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out_j} {sha256(out_j)}")
    print(f"wrote {out_m} {sha256(out_m)}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
