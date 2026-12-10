"""levin-phase-floor prompt 09 Part A: section 2.5's four tables, as markdown, from the analysis outputs.

Reads out/analysis/{arec,arun,brec,cref}_09.json, state/sample_arun_09.json, and out/analysis/remedy_09.json and
project_remedy_09.json and remedy_detail_09.json if present. Computes nothing new: every number is copied from those files, summed over bands
where a row says "all". Writes OUT_FILE (markdown) and prints its SHA-256.
Usage: python -B tables_09.py OUT_FILE
"""

import collections
import hashlib
import json
import sys
from pathlib import Path

Z = Path(__file__).resolve().parents[1]
A = Z / "out/analysis"
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
RT = ["1e-7", "1e-8"]
CLASSES = ["R0", "R1", "R2", "R3a", "R3b", "R4"]


def load(name):
    p = A / name
    return json.loads(p.read_text()) if p.exists() else None


def tab(head, rows):
    esc = lambda t: t.replace("|", "\\|")
    out = ["| " + " | ".join(esc(h) for h in head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        out.append("| " + " | ".join(esc(fmt(x)) for x in r) + " |")
    return "\n".join(out) + "\n"


def fmt(x):
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) >= 1e4 or abs(x) < 1e-2:
            return f"{x:.3g}"
        return f"{x:,.2f}" if abs(x) < 100 else f"{x:,.0f}"
    if isinstance(x, int):
        return f"{x:,}"
    return "" if x is None else str(x)


def summed(tal, keys):
    s = collections.Counter()
    for k in keys:
        for f, v in (tal.get(k) or {}).items():
            if isinstance(v, (int, float)):
                s[f] += v
    return s


def t1(L):
    a = load("arec_09.json")
    tal = a["tallies"]
    L.append("## Table 1 — A-rec: candidates (a)–(c) at record level, every census unit\n")
    L.append("Band edges on s = 1+z_response: " + ", ".join(
        f"{b} < {hi:g}" if hi != "inf" else f"{b} ≥ 1e12" for b, hi in a["bands"]) + ". "
             "(c′) is (c) extended to numeric_quad (record-level only; not replayed).\n")
    for rt in RT:
        L.append(f"\n### 1.{RT.index(rt) + 1} rtol {rt}: rows\n")
        L.append("(a): `te` = total_abserr against rtol·|total| and A_row(a) = s·Σ shares. Moved: a row with any call "
                 "whose request changes. Refine: a row with any call whose recorded abserr does not meet its new "
                 "request.\n\n")
        rows = []
        for b in BANDS + ["all"]:
            ks = [f"{rt}|{x}|rows" for x in BANDS] if b == "all" else [f"{rt}|{b}|rows"]
            ka = [f"{rt}|{x}|rows_a" for x in BANDS] if b == "all" else [f"{rt}|{b}|rows_a"]
            r, ra = summed(tal, ks), summed(tal, ka)
            rows.append([b, r["n"], ra["te<=rtolT"], ra["rtolT<te<=A_a"], ra["te>both"], r["moved_b"], r["refine_b"],
                         r["moved_c"], r["refine_c"], r["moved_cp"], r["refine_cp"]])
        L.append(tab(["band", "rows", "(a) te≤rtol·|T|", "(a) rtol·|T|<te≤A_row", "(a) te>both", "(b) moved",
                      "(b) refine", "(c) moved", "(c) refine", "(c′) moved", "(c′) refine"], rows))
        L.append(f"\n### 1.{RT.index(rt) + 1}′ rtol {rt}: calls, by kind\n")
        L.append("atol>rtol·|v|: calls whose request (a) is decided by atol. Changes: the request changes. Refine: "
                 "the recorded abserr does not meet the new request.\n\n")
        rows = []
        for kind in ["group", "numeric_quad", "analytic"]:
            for b in BANDS + ["all"]:
                ks = [f"{rt}|{x}|{kind}" for x in BANDS] if b == "all" else [f"{rt}|{b}|{kind}"]
                c = summed(tal, ks)
                if not c["n"]:
                    continue
                rows.append([kind, b, c["n"], c["atol_larger_a"], c["changes_b"], c["refine_b"], c["changes_c"],
                             c["refine_c"], c["changes_cp"], c["refine_cp"]])
        L.append(tab(["kind", "band", "calls", "atol>rtol·|v|", "(b) changes", "(b) refine", "(c) changes",
                      "(c) refine", "(c′) changes", "(c′) refine"], rows))
        L.append(f"\n### 1.{RT.index(rt) + 1}″ rtol {rt}: quantiles\n\n")
        rows = []
        for b in BANDS:
            for qk in ["rows_a|te_over_A_a", "rows_a|te_over_rtolT", "group|b", "group|c", "numeric_quad|b"]:
                q = a["quantiles"].get(f"{rt}|{b}|{qk}")
                if q:
                    rows.append([b, qk, q["0.0"], q["0.5"], q["0.9"], q["0.99"], q["1.0"]])
        L.append("group|X and numeric_quad|X: recorded abserr over the new request, for the calls that refine.\n\n")
        L.append(tab(["band", "quantity", "min", "median", "p90", "p99", "max"], rows))


def t2(L):
    r = load("arun_09.json")
    s = json.loads((Z / "state/sample_arun_09.json").read_text())
    tal = r["tallies"]
    L.append("\n## Table 2 — A-run: candidates (b) and (c) replayed on a stratified sample\n")
    L.append(f"\nSeed {s['seed']} (written before the draw); {s['per_stratum']} units per stratum (rtol, band, (b) moves, "
             f"(c) moves); every R3a unit; R2 in B7 capped at {s['r2_top_cap']} per rtol "
             f"({s['r2_top_band']['1e-7']['picked']} of {s['r2_top_band']['1e-7']['n']} at 1e-7, "
             f"{s['r2_top_band']['1e-8']['picked']} of {s['r2_top_band']['1e-8']['n']} at 1e-8). "
             f"{r['n_sample']} units. The base replay at 08's settings equals the census on "
             f"{r['compare_base']['n_equal']} of {r['compare_base']['n_units']} units.\n\n")
    why = collections.Counter()
    for u in s["units"]:
        why[(u["unit"].split("-")[1] + "-" + u["unit"].split("-")[2], u["band"], u["class"])] += 1
    rows = []
    for rt in RT:
        for b in BANDS:
            c = collections.Counter({cl: why[(rt, b, cl)] for cl in CLASSES})
            rows.append([rt, b] + [c[cl] for cl in CLASSES] + [sum(c.values())])
    L.append("### 2.1 The sample, by rtol, band and D-conv class\n\n")
    L.append(tab(["rtol", "band"] + CLASSES + ["units"], rows))
    L.append("\n### 2.2 Per call, against the base replay\n\n")
    rows = []
    for X in ["b", "c"]:
        for rt in RT:
            for kind in ["group", "analytic"]:
                for b in BANDS + ["all"]:
                    ks = [f"{X}|{rt}|{x}|{kind}" for x in BANDS] if b == "all" else [f"{X}|{rt}|{b}|{kind}"]
                    c = summed(tal, ks)
                    if not c["n"]:
                        continue
                    rows.append([X, rt, kind, b, c["n"], c["value_changed"], c["abserr_smaller"], c["regions_more"],
                                 c["depth_deeper"], c["conv_T_to_F"], c["conv_F_to_T"], c["not_converged"]])
    L.append(tab(["cand", "rtol", "kind", "band", "calls", "value changed", "abserr smaller", "more regions",
                  "deeper", "conv T→F", "conv F→T", "not converged"], rows))
    L.append("\n### 2.3 Regions and depth (quantiles over calls that changed)\n\n")
    rows = []
    for k, q in sorted(r["quantiles"].items()):
        if q:
            rows.append([k, q.get("0.0"), q.get("0.5"), q.get("0.9"), q.get("0.99"), q.get("1.0")])
    L.append(tab(["candidate|rtol|band|kind|quantity", "min", "median", "p90", "p99", "max"], rows))
    L.append("\n### 2.4 Per row: total, total_abserr and the row flags under each run's own A_row\n\n")
    rows = []
    for X in ["base", "b", "c"]:
        for rt in RT:
            for grp in BANDS + ["all"] + [f"class:{c}" for c in CLASSES]:
                c = tal.get(f"{X}|{rt}|{grp}")
                if not c:
                    continue
                rows.append([X, rt, grp, c["rows"], c.get("total_changed"), c.get("te_smaller"), c["te_le_rtolT"],
                             c["F1_false"], c["F2_false"], c["F3_false"], c["F4_false"],
                             c.get("F3_flipped_T_to_F"), c.get("F3_flipped_F_to_T"), c.get("F1_flipped_T_to_F")])
    L.append(tab(["run", "rtol", "rows of", "rows", "total changed", "te smaller", "te≤rtol·|T|", "F1 false",
                  "F2 false", "F3 false", "F4 false", "F3 T→F", "F3 F→T", "F1 T→F"], rows))
    L.append("\n### 2.5 Cost\n\nSum of unit wall_s over the sample, and of call elapsed by kind; `base_for_X` is the "
             "base run's elapsed over the same calls.\n\n")
    cost = r["cost"]
    rows = []
    for rt in RT:
        for b in BANDS + ["all"]:
            row = [rt, b]
            for X in ["base", "b", "c"]:
                row.append(cost[X].get(f"{rt}|{b}|wall_s"))
            for X in ["b", "c"]:
                g = cost[X].get(f"{rt}|{b}|group|elapsed")
                g0 = cost[f"base_for_{X}"].get(f"{rt}|{b}|group|elapsed")
                row.append(g / g0 if g and g0 else None)
            rows.append(row)
    L.append(tab(["rtol", "band", "base wall s", "(b) wall s", "(c) wall s", "(b)/base group elapsed",
                  "(c)/base group elapsed"], rows))
    L.append(f"\nUnits over 300 s or over budget in any run: {len(r['over_budget_or_300s'])}.\n")
    L.append("\n### 2.6 References (refs7, refs8, 08's x4a), scored at base, (b) and (c)\n\n")
    rows = []
    for X in ["base", "b", "c"]:
        for rt in RT:
            for kind in ["group", "analytic"]:
                c = tal.get(f"{X}|{rt}|ref|{kind}")
                if c:
                    rows.append([X, rt, kind, c["n"], c["honest"]])
    L.append(tab(["run", "rtol", "kind", "referenced calls", "honest (|v−ref| ≤ abserr)"], rows))
    ch = [x for x in r["refs"] if len({round(v, 12) for v in x["err_over_abserr"].values()}) > 1]
    L.append(f"\nReferenced calls whose score differs between runs: {len(ch)} of {len(r['refs'])}.\n")
    if ch:
        L.append(tab(["unit", "call", "source", "base", "(b)", "(c)"],
                     [[x["unit"], x["key"], x["source"], x["err_over_abserr"]["base"], x["err_over_abserr"]["b"],
                       x["err_over_abserr"]["c"]] for x in ch]))


def t3(L):
    b = load("brec_09.json")
    tal = b["tallies"]
    L.append("\n## Table 3 — B-rec: F1–F5 on every census row\n")
    L.append("\nF3X/F4X: F3 and F4 with A_row under candidate X (a: s·Σ shares; b: Σ shares; c: s·Σ numeric_quad "
             "shares). Counts are rows marked false.\n\n")
    flags = ["F1", "F2", "F3a", "F3b", "F3c", "F4a", "F4b", "F4c", "F5"]
    rows = []
    for rt in RT:
        for grp in ["all|all"] + [f"band|{x}" for x in BANDS] + [f"class|{c}" for c in CLASSES]:
            c = tal.get(f"{rt}|{grp}")
            if not c:
                continue
            rows.append([rt, grp.split("|")[1], c["n"]] + [c[f"{f}_false"] for f in flags] + [c["F5_differs"]])
    L.append(tab(["rtol", "rows of", "rows"] + [f"{f} false" for f in flags] + ["F5 differs from F1"], rows))
    L.append("\n### 3.2 Honesty on referenced rows\n\nA row is referenced when every group call has a value "
             "reference and numeric_quad is absent or a usable C-ref row; honest iff |ΔT| ≤ total_abserr.\n\n")
    rows = []
    for rt in RT:
        for grp in ["all|all"] + [f"band|{x}" for x in BANDS] + [f"class|{c}" for c in CLASSES]:
            c = tal.get(f"{rt}|{grp}")
            if not c or not c.get("referenced"):
                continue
            rows.append([rt, grp.split("|")[1], c["referenced"], c["referenced_honest"]] +
                        [f"{c[f + '_true_not_honest']}" for f in flags])
    L.append(tab(["rtol", "rows of", "referenced", "honest"] + [f"{f} true, not honest" for f in flags], rows))
    L.append("\n### 3.3 numeric_quad's messages at production settings (the F2 replay with full_output)\n\n")
    L.append(tab(["rtol", "message", "sub-intervals"], [[m["rtol"], m["message"].strip(), m["n"]]
                                                         for m in b["quad_messages"]]))
    rem = load("remedy_09.json")
    proj = load("project_remedy_09.json")
    L.append("\n### 3.4 The cancelling rows (R3a) and their remedy\n\n")
    if proj:
        L.append(f"Projection before launch: {proj['projection']['nominal_s']:.0f} s nominal, "
                 f"{proj['projection']['pessimistic_s']:.0f} s pessimistic (5 workers; from the A-run base's "
                 f"makespan {proj['runs']['a-run-base']['makespan_s']:.0f} s over these units).\n\n")
    if not rem:
        L.append("*remedy_09.json not yet present.*\n")
        return
    rows = []
    for k, v in rem["tallies"].items():
        rows.append([k, v["n"], v["meets_before"], v["done_after"], v["meets_after"], v["total_converged_after"],
                     v["wall_before"], v["wall_after"]])
    L.append("Each R3a row's group and numeric_quad calls re-run at rtol / C_sum, 08's atol (the user's decision). "
             "Meets: total_abserr ≤ rtol·|total| at the row's own rtol.\n\n")
    L.append(tab(["rtol|subset", "rows", "meets before", "done after", "meets after", "total_converged after",
                  "wall s before", "wall s after"], rows))
    L.append(f"\n**The premise \"{rem['premise']['text']}\" is false on** "
             f"{rem['premise']['false_on']['1e-7']} rows at 1e-7 and {rem['premise']['false_on']['1e-8']} at 1e-8.\n")
    det = load("remedy_detail_09.json")
    if det:
        L.append("\n### 3.4′ Rows meeting rtol·|T| after, by band (rows / meets after)\n\n")
        rows = []
        for k, g in det["groups"].items():
            rows.append([k] + [f"{g['by_band'][b][0]} / {g['by_band'][b][1]}" if b in g["by_band"] else "—"
                               for b in BANDS])
        L.append(tab(["rtol|subset"] + BANDS, rows))
        L.append("\n### 3.4″ How far te fell, against the 1/C_sum the divisor asks for\n\n"
                 "te_ratio·C_sum = (te after / te before)·C_sum: 1 when te fell by exactly C_sum. "
                 "dT/te: |T after − T before| / te before.\n\n")
        rows = []
        for k, g in det["groups"].items():
            for lab, key in (("te_ratio·C_sum, rows meeting", "te_ratio_times_C_sum_ok"),
                             ("te_ratio·C_sum, rows failing", "te_ratio_times_C_sum_fail"),
                             ("te/(rtol·|T|) after, rows failing", "te_after_over_rtolT_fail"),
                             ("dT/te, all rows", "dT_over_te_before")):
                v = g[key]
                rows.append([k, lab] + ([v["n"], v["min"], v["q25"], v["median"], v["q75"], v["max"]] if v
                                        else [0, "—", "—", "—", "—", "—"]))
        L.append(tab(["rtol|subset", "quantity", "n", "min", "q25", "median", "q75", "max"], rows))
        rows = [[k, g["fail"], g["fail_te_unchanged"], g["fail_atol_share_gt_half"], g["fail_nq_share_gt_half"],
                 g["fail_not_converged_after"], g["fail_quad_message_after"], g["dT_over_te_before_gt_1"]]
                for k, g in det["groups"].items()]
        L.append("\nThe rows failing after the remedy (shares are of te before):\n\n")
        L.append(tab(["rtol|subset", "failing", "te unchanged", "atol-decided share > ½", "numeric_quad share > ½",
                      "total not converged after", "quad message after", "rows with dT/te > 1"], rows))
        L.append("\n### 3.4‴ Rows whose total does not converge after the remedy\n\n")
        rows = [[x["unit"], x["band"], x["F_need_gt_C_sum"], x["total_converged_before"],
                 x["calls_not_converged_after"], x["meets_after"]] for x in det["not_converged_after"]]
        L.append(tab(["unit", "band", "F_need > C_sum", "total_converged before", "calls not converged after",
                      "meets after"], rows))
    L.append("\n### 3.5 The separate table: rows with F_need = te/(rtol·|T|) > C_sum\n\n")
    rows = []
    for x in sorted(rem["separate_table"], key=lambda x: (x["rtol"], -x["F_need"])):
        rows.append([x["rtol"], x["row"], x["band"], x["F_need"], x["C_sum"], x["atol_decided_share"],
                     x["nq_share"], x.get("meets_after"), x.get("te_after_over_rtolT"), x.get("te_ratio")])
    L.append(tab(["rtol", "row", "band", "F_need", "C_sum", "atol-decided share of te", "numeric_quad share of te",
                  "meets after", "te/(rtol·|T|) after", "te after / before"], rows))


def t4(L):
    c = load("cref_09.json")
    L.append("\n## Table 4 — C-ref: numeric_quad's 49 rows and the control\n\n")
    L.append(f"{c['n_rows']} rows; {c['n_unusable_rows']} unusable (a reference whose two rules disagree beyond the "
             f"declared error); stop condition {'met' if c['stop'] else 'not met'}.\n\n")
    rows = []
    for g, v in c["summary"].items():
        rows.append([g, v["rows"], v["usable"], v["honest_1e-7"], v["honest_1e-8"], v["nearer_1e-7"],
                     v["nearer_1e-8"], v["tie"], v["quad_limit_1e-7"], v["quad_limit_1e-8"]])
    L.append(tab(["group", "rows", "usable", "honest 1e-7", "honest 1e-8", "nearer 1e-7", "nearer 1e-8", "tie",
                  "quad limit 1e-7", "quad limit 1e-8"], rows))
    L.append("\n### 4.2 Per row\n\nerr/E: |V − s·Σref| over the row's scaled numeric_quad abserr.\n\n")
    rows = []
    for x in c["rows"]:
        a, b = x.get("1e-7") or {}, x.get("1e-8") or {}
        rows.append([x["row"], x["group"], x["band"], f"{float.fromhex(x['s']):.3g}", x["n_sub"], x["usable"],
                     a.get("err_over_E"), b.get("err_over_E"), x.get("nearer"),
                     bool(a.get("any_quad_limit")) or bool(b.get("any_quad_limit"))])
    L.append(tab(["row", "group", "band", "s", "sub-intervals", "usable", "err/E 1e-7", "err/E 1e-8", "nearer",
                  "quad limit"], rows))


def main():
    out = Path(sys.argv[1])
    L = ["# levin-phase-floor 09 Part A — §2.5's tables\n",
         "\nGenerated by `scripts/tables_09.py` from `out/analysis/`; every number is copied from those files.\n\n"]
    for f in (t1, t2, t3, t4):
        f(L)
    out.write_text("".join(L))
    print(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.stat().st_size}  {out.name}")


if __name__ == "__main__":
    main()
