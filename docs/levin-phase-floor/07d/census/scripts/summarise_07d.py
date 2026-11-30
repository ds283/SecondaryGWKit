"""levin-phase-floor prompt 07d section 6: Z1-Z8 gathered and scored against state/predictions.md (part 5's readings), and the
descriptive tables of section 6 and section 9.4.5. New in 07d, after 07c's summarise_07c.py (a record, not edited), whose
Y2, Y3 and Y5 extraction it keeps unchanged for Z2, Z3 and Z5 (Z5 on gated solves only, 07a's ruling at its W5 stop), and
whose Y4, Y6, Y7 and Y8 gathering it keeps for Z4, Z6, Z7 and Z8; every difference is "prompt 07d". 07c's Y9 has no Z
counterpart and is not scored. Read only.

Inputs: state/score_07d_units.json (score_07d.py); out/stop3/compare_census_calls.json and .calls.jsonl (compare_07d.py:
Z1, the classes, convergence, abserr, regions, the four counts); out/stop3/z8.json (score_z8_07d.py);
out/scores/z4_v4_scores.json (score_v4_07d.py), z4a_z6_scores.json (score_refs_07d.py), z4b_scores.json
(score_refs_partA_07d.py), z4c_scores.json (score_refs_rtra_07d.py); out/xcheck/z7_vs_07c_pop07/xcheck.json
(xcheck_07d.py); out/stop3/stop3.json (cost); state/rows.json (band, k); 07c's census's stop-3 call list
(var/levin-phase-floor-07c/census/out/stop3/compare_census_calls.calls.jsonl: 07c's class of each call by its stop counts,
and 07b's value, abserr and converged, its second column). Floats compared exactly (Fraction of their hex).

Usage: python -B summarise_07d.py OUT_JSON
"""

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import REC07C, WIDER, header, sha256  # noqa: E402

UNITS = WIDER / "state" / "score_07d_units.json"
CMP = WIDER / "out" / "stop3" / "compare_census_calls.json"
CALLS = WIDER / "out" / "stop3" / "compare_census_calls.calls.jsonl"
Z8 = WIDER / "out" / "stop3" / "z8.json"
Z4V4 = WIDER / "out" / "scores" / "z4_v4_scores.json"
Z4A = WIDER / "out" / "scores" / "z4a_z6_scores.json"
Z4B = WIDER / "out" / "scores" / "z4b_scores.json"
Z4C = WIDER / "out" / "scores" / "z4c_scores.json"
Z7 = WIDER / "out" / "xcheck" / "z7_vs_07c_pop07" / "xcheck.json"
COST = WIDER / "out" / "stop3" / "stop3.json"
PROJ = WIDER / "out" / "census_projection.json"
ROWS = WIDER / "state" / "rows.json"
CALLS07C = REC07C / "out" / "stop3" / "compare_census_calls.calls.jsonl"
R2_28 = {"R2-28", "R2-28~o", "c-1e-7-0-13757-5", "c-1e-8-0-13757-5"}
COUNTS = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")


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
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Z1-Z8 and the descriptive tables",
                 [UNITS, CMP, CALLS, Z8, Z4V4, Z4A, Z4B, Z4C, Z7, COST, PROJ, ROWS, CALLS07C])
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
         "scan_07_errors": sum(u.get("scan_07_error") or 0 for u in U), "n_calls_matched_07c_list": len(b7)}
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
    # ---------------- Z4: (a) and (b) as 07c's Y4; (c) Part A's (Rt) and (Ra)
    v4 = json.loads(Z4V4.read_text())
    ra = json.loads(Z4A.read_text())
    rb = json.loads(Z4B.read_text())
    rc = json.loads(Z4C.read_text())
    z4rows = ([{"sid": x["sid"], "set": "(a) V4", "verdict": ("unconverged" if not x["converged_g"] else x["verdict"]),
                "ratio": x.get("ratio_g"), "converged": x["converged_g"]} for x in v4["calls"] + v4["z"]]
              + [{"sid": k, "set": "(a) " + x["set"], "verdict": x["verdict"], "ratio": x.get("ratio"), "converged": x.get("converged")}
                 for k, x in ra["u4_partA"].items()]
              + [{"sid": k, "set": "(a) 07a rows", "verdict": x["verdict"], "ratio": x["ratio"], "converged": x["converged"]}
                 for k, x in ra["u4_07a_rows"].items()]
              + [{"sid": k, "set": "(b) " + x["set"], "verdict": x["verdict"], "ratio": x["ratio"], "converged": x["converged"]}
                 for k, x in rb["calls"].items()]
              + [{"sid": k, "set": "(c) " + x["set"], "verdict": x["verdict"], "ratio": x.get("ratio"), "converged": x.get("converged")}
                 for k, x in rc["calls"].items() if x["z4c"]])
    bad = [x for x in z4rows if x["verdict"] in ("NOT honest", "converged and NOT honest")]
    w2 = rc["calls"].get("R:a:W2-0-12977-5") or {}
    S["Z4"] = {"n_scorings": len(z4rows), "n_a": sum(1 for x in z4rows if x["set"].startswith("(a)")),
               "n_b": sum(1 for x in z4rows if x["set"].startswith("(b)")),
               "n_c": sum(1 for x in z4rows if x["set"].startswith("(c)")),
               "by_verdict": dict(Counter(x["verdict"] for x in z4rows)),
               "by_set_verdict": dict(Counter(f"{x['set']}|{x['verdict']}" for x in z4rows)),
               "converged_dishonest": bad, "converged_dishonest_other_than_r2_28": [x for x in bad if x["sid"] not in R2_28],
               "unconverged": {x["sid"]: x["ratio"] for x in z4rows if x["verdict"] == "unconverged"},
               "not_scored": sorted(x["sid"] for x in z4rows if x["verdict"] in ("reported, not scored", "no reference")),
               "max_ratio_honest": max((x["ratio"] for x in z4rows if x["verdict"] == "honest"), default=None),
               "max_ratio_honest_call": max(((x["ratio"], x["sid"], x["set"]) for x in z4rows if x["verdict"] == "honest"),
                                            default=None),
               "r2_28": {x["sid"]: x["ratio"] for x in z4rows if x["sid"] in R2_28},
               "w2_0_12977_5": {k: w2.get(k) for k in ("ratio", "verdict", "converged", "set", "partA2_V93T10")},
               "partA_whole_population": rc["all_partA"],
               "holds": not [x for x in bad if x["sid"] not in R2_28]}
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
    z8 = json.loads(Z8.read_text())
    S["Z8"] = {"n_files": z8["n_files"], "set_aside": z8["set_aside"], "n": z8["n_records"], "n_equal": z8["n_equal"],
               "n_mapping_ok": z8["n_mapping_ok"], "n_distinct": z8["n_distinct_census_calls"], "n_acted": z8["n_acted"],
               "n_untouched": z8["n_untouched"], "holds": z8["z8_holds"]}
    # ---------------- descriptive: where the change acts
    def cinfo(c):
        p = c["unit"].split("-")
        R = rows[f"{p[3]}-{p[4]}"]
        return R["band"], R["k"], (b7.get((c["unit"], c["kind"], c["index"])) or {}).get("class_07c", "?"), uinfo[c["unit"]]["in720"]
    act = Counter()
    for c in calls:
        band, k, cc7, in720 = cinfo(c)
        n4 = [c.get(k_) or 0 for k_ in COUNTS]
        for dim, val in (("rtol|kind", f"{c['rtol']}|{c['kind']}"), ("band", band), ("k", k), ("class_07c", cc7),
                         ("window_07d", c["winh"]), ("in720", in720), ("rtol|kind|band", f"{c['rtol']}|{c['kind']}|{band}"),
                         ("rtol|kind|k", f"{c['rtol']}|{c['kind']}|{k}")):
            act[(dim, str(val), "calls")] += 1
            act[(dim, str(val), "acted")] += n4[0] > 0
            act[(dim, str(val), "route_changed_calls")] += n4[1] > 0
            act[(dim, str(val), "noise_set_calls")] += n4[2] > 0
            act[(dim, str(val), "resampled_calls")] += n4[3] > 0
            for k_, v_ in zip(COUNTS, n4):
                act[(dim, str(val), k_)] += v_
    tab = defaultdict(dict)
    for (dim, val, what), n in act.items():
        tab[dim].setdefault(val, {})[what] = n
    S["where_the_change_acts"] = tab
    S["change_totals"] = {"calls_acted": sum(1 for c in calls if (c.get("num_cc_solves") or 0) > 0),
                          "calls_route_changed": sum(1 for c in calls if (c.get("num_cc_gate_route_changes") or 0) > 0),
                          "calls_noise_set": sum(1 for c in calls if (c.get("num_cc_noise_set") or 0) > 0),
                          "calls_resampled": sum(1 for c in calls if (c.get("num_cc_resampled") or 0) > 0),
                          **{k_: sum(c.get(k_) or 0 for c in calls) for k_ in COUNTS}}
    S["route_changes"] = {"levin_to_cc_regions": S["change_totals"]["num_cc_gate_route_changes"],
                          "levin_to_cc_calls": S["change_totals"]["calls_route_changed"],
                          "cc_to_levin": "not possible: the gate's threshold rose (6 pi -> 10 pi); nothing counts it",
                          "by_rtol_kind": {v: {k_: d[k_] for k_ in ("route_changed_calls", "num_cc_gate_route_changes")}
                                           for v, d in tab["rtol|kind"].items()}}
    # chase stops, stopped leaves and their declarations, window stops, against 07c's (score_07d.py's r07d)
    ch, ws, cl = Counter(), Counter(), Counter()
    eps = {"07d": 0.0, "07c": 0.0}
    epn = {"07d": 0, "07c": 0}
    for u in U:
        r = u.get("r07d") or {}
        for k_, v_ in (r.get("chase") or {}).items():
            ch[f"{u['rtol']}|{k_}"] += v_
        for k_, v_ in (r.get("windows_stopped") or {}).items():
            ws[f"{u['rtol']}|{k_}"] += v_
        for k_, v_ in (r.get("calls") or {}).items():
            if k_.endswith("windows_stopped_differ"):
                cl[f"{u['rtol']}|{k_}"] += v_
        for nm in ("07d", "07c"):
            eps[nm] += (r.get("stopped_eprime_sum") or {}).get(nm, 0.0)
            epn[nm] += (r.get("stopped_eprime_n") or {}).get(nm, 0)
    tot_ch = Counter()
    for k_, v_ in ch.items():
        _rt, _kind, code, what = k_.split("|")
        tot_ch[f"{code}|{what}"] += v_
    S["chase_stops_vs_07c"] = {"by_rtol_kind_code": dict(sorted(ch.items())), "totals": dict(sorted(tot_ch.items())),
                               "stopped_eprime_sum": eps, "stopped_eprime_n": epn}
    S["window_stops_vs_07c"] = {"by_rtol_kind_code": dict(sorted(ws.items())), "calls_differing": dict(sorted(cl.items()))}
    lv = Counter()
    for u in U:
        for k_, v_ in ((u.get("r07c") or {}).get("leaves") or {}).items():
            rt_k = k_.split("|")
            lv[f"{u['rtol']}|{rt_k[0]}|{rt_k[1]}|{rt_k[2]}"] += v_
    S["stopped_leaves_07d_by_route_trust"] = dict(sorted(lv.items()))
    # ---------------- descriptive: convergence against 07c and 07b
    conv = Counter((c["rtol"], c["kind"], str(c["converged"][1]), str(c["converged"][0])) for c in calls)
    S["converged_07c_to_07d"] = {"|".join(k): v for k, v in sorted(conv.items())}
    conv_b = Counter((c["rtol"], c["kind"], str((b7.get((c["unit"], c["kind"], c["index"])) or {}).get("converged_07b")),
                      str(c["converged"][0])) for c in calls)
    S["converged_07b_to_07d"] = {"|".join(k): v for k, v in sorted(conv_b.items())}
    newly = [c for c in calls if c["converged"][1] is True and c["converged"][0] is False]
    S["newly_unconverged_vs_07c"] = {"n": len(newly), "list": [
        {k: c[k] for k in ("unit", "rtol", "kind", "index", "label", "num_regions", "max_depth", "abserr") + COUNTS} for c in newly]}
    newly_b = [c for c in calls if (b7.get((c["unit"], c["kind"], c["index"])) or {}).get("converged_07b") is True
               and c["converged"][0] is False]
    S["newly_unconverged_vs_07b"] = {"n": len(newly_b), "by": dict(Counter(f"{c['rtol']}|{c['kind']}" for c in newly_b)),
                                     "list": [{k: c[k] for k in ("unit", "kind", "index", "class") + COUNTS} for c in newly_b]}
    regained = [c for c in calls if c["converged"][1] is False and c["converged"][0] is True]
    S["newly_converged_vs_07c"] = {"n": len(regained), "by": dict(Counter(f"{c['rtol']}|{c['kind']}|{c['class']}" for c in regained)),
                                   "list": [{k: c[k] for k in ("unit", "rtol", "kind", "index") + COUNTS} for c in regained]}
    regained_b = [c for c in calls if (b7.get((c["unit"], c["kind"], c["index"])) or {}).get("converged_07b") is False
                  and c["converged"][0] is True]
    S["newly_converged_vs_07b"] = {"n": len(regained_b), "by": dict(Counter(f"{c['rtol']}|{c['kind']}" for c in regained_b))}
    S["unconverged_by_code"] = {code: {"|".join(k): v for k, v in sorted(cc.items())} for code, cc in unconv.items()}
    # ---------------- abserr, values past the sum, rows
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
    cost = json.loads(COST.read_text())
    S["cost"] = {k: cost[k] for k in ("regions", "regions_total", "07d", "07c", "wall_against_projection")} | {
        "unit_time_s": {rt: [sum(u["time_s"][j] or 0 for u in U if u["rtol"] == rt) for j in (0, 1)] for rt in ("1e-7", "1e-8")},
        "unit_wall_s_max": [max((u["wall_s"][0] or 0) for u in U), max((u["wall_s"][1] or 0) for u in U)],
        "section_9_4_4_central_h": 28.0, "projection": {k: json.loads(PROJ.read_text())[k] for k in (
            "projection_central_s", "projection_highest_with_overbudget_s", "conditions", "k0_h_over_07c")}}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(S, indent=1, default=str))
    brief = {k: S[k] for k in ("statuses", "n_calls", "route_errors", "scan_07_errors", "n_calls_matched_07c_list")}
    brief["Z1"] = S["Z1"]
    for k in ("Z2", "Z3"):
        brief[k] = {kk: vv for kk, vv in S[k].items() if kk not in ("levin_leaves", "violations")}
    brief["Z4"] = {kk: vv for kk, vv in S["Z4"].items() if kk != "partA_whole_population"}
    brief["Z5"] = {kk: vv for kk, vv in S["Z5"].items() if kk != "calls"}
    brief["Z6"] = {kk: vv for kk, vv in S["Z6"].items() if kk != "ratios"}
    brief["Z7"] = S["Z7"]
    brief["Z8"] = S["Z8"]
    for k in ("change_totals", "route_changes", "chase_stops_vs_07c", "window_stops_vs_07c", "converged_07c_to_07d",
              "converged_07b_to_07d", "newly_converged_vs_07b", "unconverged_by_code", "row_depth_20"):
        brief[k] = S[k]
    brief["where_rtol_kind"] = S["where_the_change_acts"]["rtol|kind"]
    brief["newly_unconverged_vs_07c"] = S["newly_unconverged_vs_07c"]
    brief["newly_converged_vs_07c"] = {k: v for k, v in S["newly_converged_vs_07c"].items() if k != "list"}
    brief["newly_unconverged_vs_07b"] = {k: v for k, v in S["newly_unconverged_vs_07b"].items() if k != "list"}
    brief["values_past_the_sum_vs_07c"] = {k: v for k, v in S["values_past_the_sum_vs_07c"].items() if k != "list"}
    brief["values_past_the_sum_vs_07b"] = S["values_past_the_sum_vs_07b"]
    brief["row_totals"] = {k: v for k, v in S["row_totals"].items() if k != "total_converged_change_units"}
    brief["abserr_ratio_07d_over_07c"] = S["abserr_ratio_07d_over_07c"]
    print(json.dumps(brief, indent=1, default=str))
    print(f"wrote {out_p} sha256 {sha256(out_p)}")


if __name__ == "__main__":
    main()
