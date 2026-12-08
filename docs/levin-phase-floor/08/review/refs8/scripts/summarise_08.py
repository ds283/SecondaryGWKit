"""levin-phase-floor prompt 08 section 6: X1-X10 gathered and scored against state/predictions.md (part 7's readings), and
the descriptive tables of section 6 and section 9.3.4. New in 08, after 07d's summarise_07d.py (a record, not edited), whose
Z1, Z2, Z3, Z5, Z6 and Z7 blocks it keeps verbatim (marked below) for X1, X2, X3, X5, X6 and X7 (their labels "07d" read
this census and "07c" read 07d's census; the class is X1's, num_knot_checks, from compare_08.py), with X4 gathered from
score_v4_08.py, score_refs_08.py, score_refs_partA_08.py and score_x4_partA2_08.py, X8 from score_x8_08.py, X9 and the
08 descriptive items from score_08.py's ``r08``, and X10 from x10_08.py. Read only.
Usage: python -B summarise_08.py OUT_JSON
"""

import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import REC07D, WIDER, header, sha256  # noqa: E402

UNITS = WIDER / "state" / "score_08_units.json"
CMP = WIDER / "out" / "stop3" / "compare_census_calls.json"
CALLS = WIDER / "out" / "stop3" / "compare_census_calls.calls.jsonl"
X10 = WIDER / "out" / "stop3" / "x10.json"
X8 = WIDER / "out" / "stop3" / "x8.json"
X4V4 = WIDER / "out" / "scores" / "x4_v4_scores.json"
X4A = WIDER / "out" / "scores" / "x4a_x6_scores.json"
X4B = WIDER / "out" / "scores" / "x4b_scores.json"
X4C = WIDER / "out" / "scores" / "x4c_scores.json"
Z7 = WIDER / "out" / "xcheck" / "x7_vs_07d_pop07" / "xcheck.json"
COST = WIDER / "out" / "stop3" / "stop3.json"
PROJ = WIDER / "out" / "census_projection.json"
ROWS = WIDER / "state" / "rows.json"
CALLS07C = REC07D / "out" / "stop3" / "compare_census_calls.calls.jsonl"  # 07d's census's call list (its "before" is 07c's)
COUNTS = ("num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")


def F(h):
    return Fraction(float.fromhex(h))


def q(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return {"n": len(xs), "min": xs[0], "p01": xs[len(xs) // 100], "p10": xs[len(xs) // 10], "median": xs[len(xs) // 2],
            "p90": xs[9 * len(xs) // 10], "p99": xs[min(len(xs) - 1, 99 * len(xs) // 100)], "max": xs[-1]}


def main():
    out_p = Path(sys.argv[1])
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: X1-X10 and the descriptive tables",
                 [UNITS, CMP, CALLS, X10, X8, X4V4, X4A, X4B, X4C, Z7, COST, PROJ, ROWS, CALLS07C])
    U = json.loads(UNITS.read_text())["units"]
    cmpd = json.loads(CMP.read_text())
    rows = {r["name"]: r for r in json.loads(ROWS.read_text())["rows"]}
    calls = [json.loads(l) for l in open(CALLS)]
    keyset = {(c["unit"], c["kind"], c["index"]) for c in calls}
    b7 = {}
    for l in open(CALLS07C):
        c = json.loads(l)
        k = (c["unit"], c["kind"], c["index"])
        if k in keyset:
            b7[k] = {"class_07c": c["class"], "value_07b": c["value"][1], "abserr_07b": c["abserr"][1],
                     "converged_07b": c["converged"][1]}
    uinfo = {u["unit"]: u for u in U}
    S = {"header": hdr, "statuses": dict(Counter(u["status"] for u in U)), "n_calls": len(calls),
         "route_errors": sum(u["agg"]["route_errors"] for u in U if "agg" in u),
         "scan_07_errors": sum(u.get("scan_07_error") or 0 for u in U)}
    # ===== 07d's blocks, verbatim (Z1 -> X1, Z2 -> X2, Z3 -> X3, Z5 -> X5) =====
    # ---------------- Z1 (07c's Y1 gathering; the class is Z1's, num_cc_solves)
    z1 = {}
    units_with_call = {c["unit"] for c in calls}
    for rt in ("1e-7", "1e-8"):
        cs = [c for c in calls if c["rtol"] == rt and c["class"] == "untouched"]
        us = [u for u in cmpd["units"] if u["rtol"] == rt and (u.get("all_w1") or {}).get("A")]
        z1[rt] = {"untouched_calls": len(cs), "by_kind": dict(Counter(c["kind"] for c in cs)),
                  "touched_calls": sum(1 for c in calls if c["rtol"] == rt and c["class"] == "acted"),
                  "five_equal": sum(1 for c in cs if c["u1_equal"]), "five_differing": [
                      {k: c[k] for k in ("unit", "kind", "index", "u1_differing")} for c in cs if not c["u1_equal"]][:50],
                  "whole_record_equal": sum(1 for c in cs if c["equal"]),
                  "whole_record_differing_paths": dict(Counter(p.split(".", 1)[1] for c in cs
                                                               for v in c["first_differing"].values() for p in v)),
                  "rows_all_untouched": len(us), "rows_all_untouched_with_a_levin_call": sum(
                      1 for u in us if u["unit"] in units_with_call),
                  "rows_totals_equal": sum(1 for u in us if u["totals_equal"]),
                  "rows_whole_categories": dict(Counter("+".join((u.get("whole") or {}).get("categories") or []) or "none" for u in us))}
    S["Z1"] = {"by_rtol": z1, "no_counts_calls": sum(1 for c in calls if c["class"] == "no_counts"),
               "holds": all(z1[rt]["five_equal"] == z1[rt]["untouched_calls"] and z1[rt]["rows_totals_equal"] == z1[rt]["rows_all_untouched"]
                            for rt in z1) and not any(c["class"] == "no_counts" for c in calls),
               "fraction_untouched": sum(z1[rt]["untouched_calls"] for rt in z1) / len(calls)}
    # ---------------- Z2, Z3, Z5 (07b's U2, U3, U5 extraction, unchanged)
    V2_levin, listed_other = [], Counter()
    V3_viol, V3_set_aside, v3_scored = [], [], 0
    w5 = Counter()
    w5_calls = {"partition_nonforced": [], "cc_lh": [], "guarded": []}
    unconv = defaultdict(Counter)
    for u in U:
        a = u.get("agg")
        if a is None:
            continue
        w5["partition_nonforced"] += a["partition_nonforced"]
        w5["partition_forced"] += a["partition_forced"]
        w5["cc_with_levin_half"] += a["cc_lh"]
        w5["num_guarded_regions"] += a["guarded"]
        w5["num_guard_at_depth_max"] += a["guard_at_depth_max"]
        for c in u.get("calls") or []:
            key = {"unit": u["unit"], "rtol": u["rtol"], "kind": c["kind"], "index": c["index"], "band": u["band"], "k": u["k"]}
            r = c.get("route") or {}
            if (r.get("partition") or {}).get("nonforced") and sum((r.get("partition") or {}).get("nonforced", {}).values()):
                w5_calls["partition_nonforced"].append(dict(key, partition=r.get("partition")))
            if r.get("n_cc_with_levin_half"):
                w5_calls["cc_lh"].append(dict(key, n=r["n_cc_with_levin_half"]))
            if c.get("num_guarded_regions"):
                w5_calls["guarded"].append(dict(key, n=c["num_guarded_regions"]))
            for x in c.get("listed") or []:
                cl = ("Levin" if x["branch"] == "Levin" else "window" if x["window"] == 1 else
                      "guard_at_cap" if x["guard_at_cap"] == 1 else "CC")
                if cl == "Levin":
                    V2_levin.append(dict(key, **x))
                listed_other[(u["rtol"], c["kind"], cl)] += 1
            if c.get("scanned") and "scan" in c:
                sc = c["scan"]
                if c["skipped"][0]:
                    V3_set_aside.append(dict(key, skipped=c["skipped"][0], n_sign_changes=sc["n_sign_changes"]))
                else:
                    v3_scored += 1
                    h = float.fromhex(sc["h"])
                    S_x = sc["sign_change_x"]
                    roots = [p["x"] for p in c.get("points") or [] if p["kind"] == "root"]
                    mc = [x for x in S_x if not any(abs(rr - x) <= h for rr in roots)]
                    mr = [rr for rr in roots if not any(abs(rr - x) <= h for x in S_x)]
                    if mc or mr:
                        V3_viol.append(dict(key, changes_without_root=mc[:8], roots_without_change=mr[:8]))
            for j, code in ((0, "07d"), (1, "07c")):
                if c["converged"][j] is False:
                    unconv[code][(u["rtol"], c["kind"], "720" if u["in720"] else "outside")] += 1
    S["Z2"] = {"n_levin_leaves_listed": len(V2_levin), "levin_leaves": V2_levin[:100],
               "listed_by_rtol_kind_class": {"|".join(k): v for k, v in sorted(listed_other.items())}, "holds": len(V2_levin) == 0}
    bad_skip = [x for x in V3_set_aside if any(s.get("reason") != "zero_rate" for s in x["skipped"]) or x["n_sign_changes"]]
    S["Z3"] = {"n_calls_scored": v3_scored, "n_violating": len(V3_viol), "violations": V3_viol[:100], "n_set_aside": len(V3_set_aside),
               "set_aside_by": dict(Counter(f"{x['rtol']}|{x['kind']}|{','.join(s.get('reason') or 'NO REASON' for s in x['skipped'])}|"
                                            f"sign_changes={x['n_sign_changes']}" for x in V3_set_aside)),
               "set_aside_not_zero_rate_or_with_sign_change": bad_skip[:50], "holds": len(V3_viol) == 0 and not bad_skip}
    S["Z5"] = {"counts": dict(w5), "n_calls": {k: len(v) for k, v in w5_calls.items()}, "calls": {k: v[:50] for k, v in w5_calls.items()},
               "holds_gated": w5["cc_with_levin_half"] == 0 and w5["partition_nonforced"] == 0 and w5["num_guarded_regions"] == 0,
               "forced_partition_descriptive": w5["partition_forced"]}
    # ===== end of 07d's verbatim block
    for a_, b_ in (("Z1", "X1"), ("Z2", "X2"), ("Z3", "X3"), ("Z5", "X5")):
        S[b_] = S.pop(a_)
    # ---------------- X4: (a) 07b's U4 (V4's 33, Part A's 149, 07a's 8 rows); (b) 07c Part A's R4, R5, R2-28; (c) the rest
    # of section 2.1 on Part A''s scored set
    v4 = json.loads(X4V4.read_text())
    ra = json.loads(X4A.read_text())
    rb = json.loads(X4B.read_text())
    rc = json.loads(X4C.read_text())
    dis = (list(v4["V4"]["not_honest"]) + ra["summary"]["u4_partA_dishonest_converged"]
           + rb["converged_dishonest"] + [r["name"] for r in rc["dishonest"]])
    S["X4"] = {"a_V4": v4["V4"], "a_partA": ra["summary"]["u4_partA"], "a_partA_not_scored": ra["summary"]["u4_partA_not_scored"],
               "a_07a_rows": ra["summary"]["u4_07a_rows"], "a_partA_max_ratio": ra["summary"]["u4_partA_max_ratio_scored_converged"],
               "a_partA_dishonest_at_07d": ra["summary"]["u4_partA_07a_dishonest_converged"],
               "b": rb["by_set"], "b_unconverged": rb["unconverged"], "b_max_ratio_honest": rb["max_ratio_honest"],
               "c": rc["verdicts"], "c_07d": rc["verdicts_07d"], "c_by_set": rc["by_set"], "c_max_ratio_honest": rc["max_ratio_honest"],
               "c_unconverged": [(r["name"], r["ratio"]) for r in rc["unconverged"]], "c_not_a_census_call": rc["not_a_census_call"],
               "carriers": rc["carriers"], "rb": rc["rb_rows"], "converged_dishonest": dis, "holds": not dis}
    # ===== 07d's blocks, verbatim (Z6 -> X6, Z7 -> X7) =====
    # ---------------- Z6, Z7, Z8
    S["Z6"] = {"by_verdict": ra["summary"]["u6"], "ratios": {k: x["ratio"] for k, x in ra["u6"].items()},
               "ratio_min_max": [min(x["ratio"] for x in ra["u6"].values()), max(x["ratio"] for x in ra["u6"].values())],
               "ratio_07c_min_max": [min(x["ratio_07a"] for x in ra["u6"].values()), max(x["ratio_07a"] for x in ra["u6"].values())],
               "n_converged": sum(1 for x in ra["u6"].values() if x["converged"]),
               "holds": all(v["verdict"] in ("honest", "unconverged") for v in ra["u6"].values()) and len(ra["u6"]) == 24}
    x7 = json.loads(Z7.read_text())
    pairs = x7["pairs"]
    gt = [p for p in pairs if not p["g_self"]]
    S["Z7"] = {"pairs": len(pairs), "unpaired": len(x7["A"]["unpaired"]), "r_g_le_1": x7["A"]["overall"]["r_g<=1"],
               "r_g_gt_1": [{k: p[k] for k in ("row", "kind", "index", "r_g", "converged")} for p in gt],
               "r_g_gt_1_without_unconverged_member": [p["row"] for p in gt if p["converged"]["g7"] and p["converged"]["g8"]],
               "max_r_g": max(p["r_g"] for p in pairs if p["r_g"] is not None),
               "max_r_g_07c": max(p["r_m"] for p in pairs if p["r_m"] is not None), "r_g_07c_le_1": x7["A"]["overall"]["r_m<=1"],
               "the_two_pairs": {p["row"]: {"r_g": p["r_g"], "r_g_07c": p["r_m"]} for p in pairs
                                 if p["row"] in ("3-14501", "3-35006") and p["kind"] == "group" and p["index"] == 1},
               "pairs_with_unconverged_member": sum(1 for p in pairs if not (p["converged"]["g7"] and p["converged"]["g8"])),
               "checkpoints_unchanged": x7["checkpoints_unchanged"]}
    S["Z7"]["holds"] = (len(S["Z7"]["r_g_gt_1_without_unconverged_member"]) == 0 and S["Z7"]["unpaired"] == 0
                        and S["Z7"]["pairs"] == 2484)
    # ===== end of 07d's verbatim block
    for a_, b_ in (("Z6", "X6"), ("Z7", "X7")):
        S[b_] = S.pop(a_)
    x8 = json.loads(X8.read_text())
    S["X8"] = {k: x8[k] for k in ("n_files", "n_scored", "n_distinct_census_calls", "n_equal", "n_differing", "not_scored",
                                   "mapping_faults", "n_acted", "x8_holds")}
    x10 = json.loads(X10.read_text())
    S["X10"] = {"counts": x10["counts"], "by_rtol_kind": x10["by_rtol_kind"], "listed": x10["listed"], "holds": x10["x10_holds"]}
    # ---------------- X9 and the 08 descriptive items (score_08.py's r08)
    x9, outside, cnt, ncalls = Counter(), Counter(), Counter(), Counter()
    fails, mps, unch, shares, rev = [], [], [], defaultdict(list), 0
    for u in U:
        r = u.get("r08")
        if not r:
            continue
        for k, v in r["x9"].items():
            x9[k] += v
        for k, v in r["resolved_outside"].items():
            outside[k] += v
        for k, v in r["counts"].items():
            cnt[(u["rtol"],) + tuple(k.split("|"))] += v
        for k, v in r["calls"].items():
            ncalls[(u["rtol"],) + tuple(k.split("|"))] += v
        fails += r["x9_fail"]
        mps += r["moved_past_sum"]
        unch += r["abserr_unchanged_analytic"]
        rev += r["reversed"]
        for ck, rt, idx, sh in r["share"]:
            shares[f"{u['rtol']}|{ck}"].append(sh)
    tot9 = Counter()
    by_band = Counter()
    for k, v in x9.items():
        p = k.split("|")
        if p[-1] in ("pass", "fail"):
            tot9[p[-1]] += v
            by_band["|".join([p[0], p[2], p[3], p[4]])] += v
    kinds9 = Counter()
    for k, v in x9.items():
        p = k.split("|")
        if p[-1] not in ("pass", "fail"):
            kinds9["|".join([p[0], p[2], p[-1]])] += v
    S["X9"] = {"population": tot9["pass"] + tot9["fail"], "pass": tot9["pass"], "fail": tot9["fail"], "failures": fails[:50],
               "by_ckind_band_vband_verdict": dict(sorted(by_band.items())), "by_ckind_band_kind": dict(sorted(kinds9.items())),
               "resolved_returned_outside_population": {"|".join(map(str, k)) if not isinstance(k, str) else k: v
                                                         for k, v in sorted(outside.items())},
               "reversed_spans": rev, "calls_given_no_list": S["X10"]["listed"]["not_supplied"],
               "holds": tot9["fail"] == 0 and rev == 0 and S["X10"]["listed"]["not_supplied"]["n"] == 0}
    S["counts_08"] = {"|".join(k): v for k, v in sorted(cnt.items())}
    S["calls_08"] = {"|".join(k): v for k, v in sorted(ncalls.items())}
    # a re-solved returned leaf whose declared resolution is absent (NaN in the arrays) makes its call's share NaN: those
    # calls are counted apart and left out of the quantiles
    S["share_of_abserr_declared_by_resolved_leaves"] = {k: q([x for x in v if x == x]) | {"n_nan": sum(1 for x in v if x != x)}
                                                        for k, v in sorted(shares.items())}
    tq = [x["max_term_over_D"] for x in unch if x["max_term_over_D"] is not None]
    S["analytic_resolved_abserr_unchanged"] = {
        "n_calls": len(unch), "value_equal_07d": sum(x["value_equal_07d"] for x in unch),
        "by_label_head": dict(Counter(x["label"][:10] for x in unch)),
        "n_resolved_leaves": sum(x["n_resolved"] for x in unch),
        "max_term_over_D_per_call": q(tq),
        "term_zero_all": sum(1 for x in unch if all(t == 0.0 for t in x["term"])),
        "examples": unch[:20]}
    S["values_moved_past_the_sum_vs_07d"] = {"n": len(mps), "by": dict(Counter(f"{x['rtol']}|{x['kind']}" for x in mps)),
                                            "converged_both": sum(1 for x in mps if all(x["converged"])),
                                            "move_over_sum": q([x["move_over_sum"] for x in mps]),
                                            "list": sorted(mps, key=lambda x: -x["move_over_sum"])}
    # ---------------- converged against 07d (both directions), with each call's abserr against its request and counts
    cl = {(c["unit"], c["kind"], c["index"]): c for c in calls}
    conv = Counter()
    newly, regained = [], []
    for c in calls:
        a, b = c["converged"]
        conv[(c["rtol"], c["kind"], f"07d {b} -> 08 {a}")] += 1
        if b and not a:
            newly.append(c)
        if a and not b:
            regained.append(c)
    cost = json.loads(COST.read_text())
    nu = {f"{x['unit']}|{x['kind']}|{x['index']}": x for x in cost.get("newly_unconverged", [])}
    S["converged_07d_to_08"] = {"|".join(k): v for k, v in sorted(conv.items())}
    S["newly_unconverged_vs_07d"] = {"n": len(newly), "list": [
        {k: c[k] for k in ("unit", "rtol", "kind", "index", "abserr") + COUNTS[:3]}
        | {"abserr_over_request": (nu.get(f"{c['unit']}|{c['kind']}|{c['index']}") or {}).get("abserr_over_request")}
        for c in newly]}
    S["newly_converged_vs_07d"] = {"n": len(regained), "list": [
        {k: c[k] for k in ("unit", "rtol", "kind", "index", "abserr") + COUNTS[:3]} for c in regained]}
    ratios = defaultdict(list)
    past = defaultdict(int)
    past_list = []
    past_b = defaultdict(int)
    for c in calls:
        a = "untouched" if c["class"] == "untouched" else "acted"
        k = f"{c['rtol']}|{c['kind']}|{a}"
        v, v7, e, e7 = F(c["value"][0]), F(c["value"][1]), F(c["abserr"][0]), F(c["abserr"][1])
        if e7 and e:
            ratios[k].append(float(e / e7))
        if abs(v - v7) > e + e7:
            past[k] += 1
            past_list.append({k_: c[k_] for k_ in ("unit", "kind", "index", "value", "abserr", "converged") + COUNTS}
                             | {"move_over_sum": float(abs(v - v7) / (e + e7))})
        bb = b7.get((c["unit"], c["kind"], c["index"]))
        if bb and abs(v - F(bb["value_07b"])) > e + F(bb["abserr_07b"]):
            past_b[k] += 1
    S["abserr_ratio_07d_over_07c"] = {k: q(v) for k, v in sorted(ratios.items())}
    S["abserr_ratio_bins"] = {k: dict(Counter("<0.5" if x < 0.5 else "[0.5,1)" if x < 1 else "1" if x == 1 else "(1,2]" if x <= 2 else ">2"
                                              for x in v)) for k, v in sorted(ratios.items())}
    S["values_past_the_sum_vs_07c"] = {"n": len(past_list), "by": dict(past),
                                       "converged_both": sum(1 for x in past_list if x["converged"][0] and x["converged"][1]),
                                       "move_over_sum": q([x["move_over_sum"] for x in past_list]),
                                       "list": sorted(past_list, key=lambda x: -x["move_over_sum"])[:300]}
    S["values_past_the_sum_vs_07b"] = {"n": sum(past_b.values()), "by": dict(past_b)}
    mv = {"n": 0, "over_tae07c": [], "conv": []}
    for u in U:
        t, ta, tc = u.get("total"), u.get("total_abserr"), u.get("total_converged")
        if not t or t[0] is None:
            continue
        if t[0] != t[1] or ta[0] != ta[1]:
            mv["n"] += 1
            if F(ta[1]):
                mv["over_tae07c"].append(float(abs(F(t[0]) - F(t[1])) / F(ta[1])))
        if tc[0] != tc[1]:
            mv["conv"].append({"unit": u["unit"], "07d_07c": tc})
    S["row_totals"] = {"rows_differing": mv["n"], "move_over_total_abserr_07c": q(mv["over_tae07c"]),
                       "n_gt_1": sum(1 for x in mv["over_tae07c"] if x > 1),
                       "total_converged_changes": dict(Counter(f"{x['07d_07c'][1]}->{x['07d_07c'][0]}" for x in mv["conv"])),
                       "total_converged_change_units": mv["conv"]}
    S["row_depth_20"] = {rt: [sum(1 for u in U if u["rtol"] == rt and u.get("row_depth") and u["row_depth"][j] == 20) for j in (0, 1)]
                         for rt in ("1e-7", "1e-8")}
    S["cost"] = {k: cost[k] for k in ("regions", "regions_total", "08", "07d", "wall_against_projection")}
    S["verdicts"] = {x: S[x]["holds"] for x in ("X1", "X2", "X3", "X4", "X6", "X7", "X9", "X10")} | {
        "X5": S["X5"]["holds_gated"], "X8": S["X8"]["x8_holds"]}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(S, indent=1, default=str))
    brief = {k: v for k, v in S.items() if k not in ("header",)}
    for k in ("X2", "X3", "X5"):
        brief[k] = {kk: vv for kk, vv in S[k].items() if kk not in ("levin_leaves", "violations", "calls", "set_aside_not_zero_rate_or_with_sign_change")}
    brief["X6"] = {kk: vv for kk, vv in S["X6"].items() if kk != "ratios"}
    brief["values_moved_past_the_sum_vs_07d"] = {k: v for k, v in S["values_moved_past_the_sum_vs_07d"].items() if k != "list"}
    brief["analytic_resolved_abserr_unchanged"] = {k: v for k, v in S["analytic_resolved_abserr_unchanged"].items() if k != "examples"}
    brief["values_past_the_sum_vs_07c"] = {k: v for k, v in S["values_past_the_sum_vs_07c"].items() if k != "list"}
    brief["row_totals"] = {k: v for k, v in S["row_totals"].items() if k != "total_converged_change_units"}
    for k in ("X4",):
        brief[k] = {kk: vv for kk, vv in S[k].items() if kk not in ("carriers", "rb")}
    print(json.dumps(brief, indent=1, default=str)[:60000])
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
