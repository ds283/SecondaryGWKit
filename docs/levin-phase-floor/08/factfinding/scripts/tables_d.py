"""levin-phase-floor prompt 08 Part D: the four tables of section 10.6 as markdown, from the analysis records. New in
Part D. Reads out/analysis/{analysis_d.json, rows_atol_d.json, rows_atol_d_all.json} and, where present,
out/post/{cap_d.json, atol_d.json}; writes out/tables/{D-cap,D-atol,D-conv,D-rtol}.md (refuses to overwrite).
Usage: python -B tables_d.py [OUT_DIR]   (OUT_DIR defaults to out/tables; a draft goes elsewhere)
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, sha256  # noqa: E402

AN = FF / "out/analysis"
PO = FF / "out/post"
TB_DEFAULT = FF / "out/tables"


def g(x, p=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:.{p}g}"


def q(d, ps=("0.5", "0.9", "0.99", "1.0")):
    return " / ".join(g(d[p]) for p in ps) if d else "–"


def src(paths):
    return "\n".join(f"- `{p.relative_to(FF)}` sha256 `{sha256(p)}`" for p in paths if p.exists())


def table(head, rows):
    e = lambda c: str(c).replace("|", "\\|")  # noqa: E731  (a pipe inside a cell is escaped)
    s = "\n| " + " | ".join(e(h) for h in head) + " |\n|" + "|".join("---" for _ in head) + "|\n"
    return s + "".join("| " + " | ".join(e(c) for c in r) + " |\n" for r in rows)


def d_conv(A, RA):
    s = ["# D-conv (prompt 08 §10.3): unconverged calls and rows\n",
         "Rules: `state/rules_d.md` §3. Population: every census call with `converged` False and every row with "
         "`total_converged` False, both rtols (Part C's census `levin-phase-floor-08-census-20261202T184219`).\n",
         "## Calls by class\n"]
    cc = A["d_conv_call_classes"]
    rows = []
    for r in ("1e-7", "1e-8"):
        rows.append([r, 0, 0, 0] + [cc.get(f"{r}|{k}", 0) for k in (
            "3a over: node-limited", "3b over: a leaf at the cap", "3c over: budget missed with a stopped leaf",
            "3d over: floor-limited")] + [0, sum(v for k, v in cc.items() if k.startswith(r))])
    s.append(table(["rtol", "1 infinite", "2a within, untrusted at cap", "2b within, other", "3a node-limited",
                    "3b at the cap", "3c stopped leaf", "3d floor-limited", "3e other", "all"], rows))
    s.append("\n\n## Each unconverged call\n")
    rows = []
    for c in A["d_conv_calls"]:
        L = c["leaves"]
        ref = "; ".join(f"{x[0]:.3g} ({x[1]})" for x in c["ratio_ref"] if x[3] is None) or "–"
        rows.append([f"`{c['call']}`", c["class"].split(" ")[0], c["band"], c["group"], f"{c['abserr_over_request']:.5f}",
                     f"{c['eprime_sum_over_request']:.5f}", c["max_depth"], c["num_regions"], L["n_phase_limited"],
                     L["n_unchecked"], L["n_untrusted"], L["n_at_cap"], L["n_stopped"],
                     f"{L['stopped_share_max']:.3f}", len(L["nan_declared_resolution_reresolved"]),
                     ", ".join(c["flags"]) or "–", ref])
    s.append(table(["call", "class", "band", "group", "abserr/request", "e′ sum/request", "max depth", "leaves",
                    "floor-limited", "unchecked", "untrusted", "at cap", "stopped", "max stopped share",
                    "NaN-resolution leaves", "flags", "honesty |v−ref|/abserr"], rows))
    s.append("\nThe NaN declared-resolution leaves (`[08-knot-redeclared-leaves-outside-x9]`) located in this "
             "population: " + "; ".join(
                 f"`{c['call']}` leaf {', '.join(str(i) for i in c['leaves']['nan_declared_resolution_reresolved'])} "
                 f"(class {c['class'].split(' ')[0]})" for c in A["d_conv_calls"]
                 if c["leaves"]["nan_declared_resolution_reresolved"]) + ".\n")
    s.append("\n\n## Rows with `total_converged` False\n")
    rows = []
    for u, r in A["d_conv_rows_unconverged"].items():
        rows.append([f"`{u}`", r["band"], r["cls"], f"{r['te_over_rtol_total']:.4g}", f"{r['C']:.4g}",
                     ", ".join(f"`{x.split('|', 1)[1]}`" for x in r["unconverged_calls"]),
                     ", ".join(x.split(" ")[0] for x in r["call_classes"]),
                     RA.get(u, {}).get("class", "–")])
    s.append(table(["row", "band", "cls", "total_abserr/(rtol·|total|)", "C", "unconverged calls", "their classes",
                    "rows class (below)"], rows))
    s.append("\n\n## Every row: declared error against rtol, and cancellation\n")
    rows = []
    for r in ("1e-7", "1e-8"):
        x = A["d_conv_rows_all"][r]
        rows.append([r, x["n"], x["total_converged_false"], x["te_infinite"], x["te_over_rtol_total_gt_1"],
                     q(x["te_over_rtol_total"]), x["C_gt_10"], q(x["C"]), f"{x['scale_check_max']:.2g}"])
    s.append(table(["rtol", "rows", "total_converged False", "te infinite", "te > rtol·|T|",
                    "te/(rtol·|T|) 50/90/99/100%", "C > 10", "C 50/90/99/100%", "1+z check, max rel"], rows))
    s.append("\n**The cancelling rows** (rule: every group call meets its request and `total_abserr > rtol·|total|`):\n\n")
    rows = []
    for r in ("1e-7", "1e-8"):
        x = A["d_conv_cancelling_rows"][r]
        rows.append([r, x["n"], x["n_rows_with_group_calls"], x["total_converged_true"], q(x["te_over_rtol_total"]),
                     q(x["C"]), ", ".join(f"{k} {v}" for k, v in x["by_band"].items()),
                     ", ".join(f"{k} {v}" for k, v in x["by_cls"].items())])
    s.append(table(["rtol", "cancelling rows", "of rows with a group call", "of them total_converged True",
                    "te/(rtol·|T|)", "C", "by band", "by cls"], rows))
    s.append("\n**The same rows decomposed** (an addition to the rule, deviation D-6): each row's declared error "
             "against the absolute bound its calls' atol shares make. `A_s = s·Σ atol_i`, with `s = 1 + z_response` "
             "(the shares are formed in unscaled units, `QuadSourceIntegral.py` lines 821 and 1057, and the values "
             "and abserrs scaled afterwards). R0: no group call (the total is `numeric_quad`); R1: "
             "te ≤ rtol·|T|; R2: te ≤ max(A_s, rtol·|T|); R3: every call meets its request but te exceeds both, "
             "R3a with `C_sum = Σ|part_i|/|T|` ≥ 2, R3b with C_sum < 2; R4: some call over its request. "
             "`nq_share` is numeric_quad's share of te.\n\n")
    rows = []
    RS = json.loads((AN / "rows_atol_d.json").read_text())["summary"]
    for r in ("1e-7", "1e-8"):
        x = RS[r]
        for c in ("R0", "R1", "R2", "R3a", "R3b", "R4"):
            y = x.get(c)
            n = x["by_class"].get(c, 0)
            if c == "R0":
                rows.append([r, c, n, "–", f"{y.get('te_over_rtol_total_gt_1')} over rtol·|T|", "–", "–", "–", "–", "–"])
                continue
            rows.append([r, c, n, y["total_converged_false"], q(y["te_over_rtol_total"]), q(y["te_over_A_s"]),
                         q(y["C"]), q(y["C_sum"]), q(y["nq_share"], ("0.5", "0.9")),
                         ", ".join(f"{k} {v}" for k, v in y["by_band"].items())])
    s.append(table(["rtol", "class", "rows", "tcf False", "te/(rtol·|T|) 50/90/99/100%", "te/A_s", "C", "C_sum",
                    "nq_share 50/90%", "by band"], rows))
    s.append("\n\n## Honesty per class (references in Part C's records and D-cap's)\n")
    rows = [[k.split("|")[0], k.split("|")[1], v["n"], v["n_honest"], f"{v['max_ratio']:.3g}"]
            for k, v in A["d_conv_honesty_by_class"].items()]
    s.append(table(["rtol", "class", "referenced calls", "honest", "max |v−ref|/abserr"], rows))
    s.append("\nNo unconverged call but `h-1e-8-3-13490|group|2` has a reference in Part C's records; the D-cap call's "
             "references, if any, are in D-cap.md.\n")
    return "".join(s)


def d_rtol(A, RA):
    s = ["# D-rtol (prompt 08 §10.4): what 1e-7 gives up against 1e-8\n",
         "Rules: `state/rules_d.md` §4. `d = |T(1e-7) − T(1e-8)|`, `e7 = total_abserr(1e-7)`.\n\n\n## Rows\n"]
    x = A["d_rtol_rows"]
    s.append(f"{x['n_pairs']:,} rows at both rtols; d = 0 on {x['n_d_zero']:,}; e7 = 0 on {x['n_e7_zero']}.\n\n")
    rows = [["all", x["n_pairs"], q(x["d_over_e7"]), x["n_d_over_e7_gt_1"], q(x["d_over_rtol7_total8"]),
             x["n_d_over_rtol7_total8_gt_1"]]]
    for k, v in x["by_band"].items():
        rows.append([f"band {k}", v["n"], q(v["d_over_e7"]), v["n_gt_1"], "–", v["n_rel_gt_1"]])
    for k, v in x["by_cls"].items():
        rows.append([f"cls {k}", v["n"], q(v["d_over_e7"]), v["n_gt_1"], "–", v["n_rel_gt_1"]])
    for k, v in x["by_convergence"].items():
        rows.append([k, v["n"], q(v["d_over_e7"]), v["n_gt_1"], "–", "–"])
    s.append(table(["rows", "n", "d/e7 50/90/99/100%", "d/e7 > 1", "d/(1e-7·|T8|) 50/90/99/100%",
                    "d/(1e-7·|T8|) > 1"], rows))
    s.append("\n\n### The rows with d/e7 > 1\n\nEach with its rows class at 1e-7 (D-conv.md's decomposition).\n\n")
    rows = []
    for r in A["d_rtol_rows_gt_1"]:
        ra = RA.get(f"h-1e-7-{r['row']}", {})
        rows.append([f"`{r['row']}`", r["band"], r["cls"], f"{r['d_over_e7']:.4g}", f"{r['d_over_rtol7_total8']:.4g}",
                     f"{r['e7_over_rtol_total7']:.4g}", g(r["conv7"]), g(r["conv8"]), f"{r['C7']:.4g}",
                     ra.get("class", "–"), ra.get("n_group", "–")])
    s.append(table(["row", "band", "cls", "d/e7", "d/(1e-7·|T8|)", "e7/(1e-7·|T7|)", "conv7", "conv8", "C7",
                    "rows class 1e-7", "group calls"], rows))
    import collections
    k = collections.Counter(RA.get(f"h-1e-7-{r['row']}", {}).get("class", "–") for r in A["d_rtol_rows_gt_1"])
    s.append(f"\nBy rows class: {', '.join(f'{a} {b}' for a, b in sorted(k.items()))}.\n")
    s.append("\n\n## Referenced calls at both rtols\n\n")
    x = A["d_rtol_referenced"]
    s.append(table(["calls", "honest 1e-7", "honest 1e-8", "ratio 1e-7 50/90/99/100%", "ratio 1e-8 50/90/99/100%",
                    "ratio7 > ratio8", "true err 1e-7 / 1e-8 50/90/99/100%"],
                   [[x["n"], x["n_honest7"], x["n_honest8"], q(x["ratio7"]), q(x["ratio8"]),
                     x["ratio7_over_ratio8_gt_1"], q(x["true_err7_over_true_err8"])]]))
    s.append("\n\n## Cost\n\n")
    c = A["d_rtol_cost"]
    rows = [[r, c[r]["units"], c[r]["regions_all"], c[r]["regions_group"], f"{c[r]['census_unit_wall_s']:,.0f}",
             f"{c[r]['group_call_elapsed_s']:,.0f}", f"{c[r]['analytic_call_elapsed_s']:,.0f}"] for r in ("1e-7", "1e-8")]
    rows.append(["1e-7/1e-8", "–", f"{c['1e-7']['regions_all'] / c['1e-8']['regions_all']:.4f}",
                 f"{c['1e-7']['regions_group'] / c['1e-8']['regions_group']:.4f}",
                 f"{c['1e-7']['census_unit_wall_s'] / c['1e-8']['census_unit_wall_s']:.4f}",
                 f"{c['1e-7']['group_call_elapsed_s'] / c['1e-8']['group_call_elapsed_s']:.4f}",
                 f"{c['1e-7']['analytic_call_elapsed_s'] / c['1e-8']['analytic_call_elapsed_s']:.4f}"])
    s.append(table(["rtol", "units", "regions", "group regions", "census unit wall s", "group call s",
                    "analytic call s"], rows))
    x = A["d_rtol_rows_e7_over_rtol"]
    s.append(f"\n\n## Rows where e7 > 1e-7·|T(1e-7)|\n\n{x['n']:,} of {x['of']:,} rows; cancelling (D-conv's rule) "
             f"{x['cancelling']:,}; total_converged True {x['total_converged_true']:,}; by band "
             f"{', '.join(f'{a} {b}' for a, b in x['by_band'].items())}; te/(rtol·|T|) {q(x['te_over_rtol_total'])}; "
             f"C {q(x['C'])}. By rows class at 1e-7 (D-conv.md): ")
    k = collections.Counter(RA.get(u, {}).get("class", "–") for u in x["units"])
    s.append(", ".join(f"{a} {b}" for a, b in sorted(k.items())) + ". The unit list is in `out/analysis/analysis_d.json` "
             "(`d_rtol_rows_e7_over_rtol.units`).\n")
    return "".join(s)


def d_atol(A, P):
    s = ["# D-atol (prompt 08 §10.2): does the length-share atol branch ever decide?\n\n",
         "Rules: `state/rules_d.md` §2.\n\n\n## 1. The code reading (tree 5034f45b, code 51ed6f69)\n\n",
         "- The per-region acceptance test with a length-share `local_atol` (prompts 05 to 06c) is gone: "
         "`AdaptiveLevin/levin_quadrature.py` docstrings at lines 4662–4664 and 6788–6793 record its removal; "
         "`relerr` is diagnostic only (lines 5130, 5171, 6609).\n",
         "- What is left is one request per call, `max(atol, rtol·|V|)`, formed at four sites in `_adaptive_levin`: "
         "the split clause (5702; its second test at 5733), the running stop and its e′ test (5839–5841), the check "
         "pass and the node-limited test (5845, 5846, 5858), and the final budget (6131: `converged = budget_met and "
         "num_untrusted == 0 and num_guard_at_depth_max_returned == 0`).\n",
         "- Each call's `atol` is a share formed in `ComputeTargets/QuadSourceIntegral.py`: by log-length "
         "(`atol*log_width/total_log_width`, line 821) and by group (`atol/len(groups)`, line 1057); `rtol` is passed "
         "unchanged. Values and abserrs are scaled by `1 + z_response` after the call, so the share is in unscaled "
         "units (the effective absolute bound on a row is (1+z)·Σ atol_i; D-conv.md).\n\n",
         "## 2. Record level, every census call\n\n"]
    c = A["d_atol_records"]["counts"]
    qq = A["d_atol_records"]["atol_over_rtolv_quantiles"]
    rows = []
    for r in ("1e-7", "1e-8"):
        for k in ("analytic", "group"):
            p = f"{r}|{k}|"
            rows.append([r, k, c.get(p + "calls"), c.get(p + "atol_larger", 0), c.get(p + "met_by_rtol_alone", 0),
                         c.get(p + "decides_convergence", 0), c.get(p + "decides_and_converged", 0),
                         c.get(p + "over_request", 0), q(qq[f"{r}|{k}"], ("0.0", "0.5", "0.9", "1.0"))])
    s.append(table(["rtol", "kind", "calls", "atol the larger term", "abserr ≤ rtol·|v|", "atol decides convergence",
                    "of them converged", "over request", "atol/(rtol·|v|) 0/50/90/100%"], rows))
    d = A["d_atol_records"]["decides_referenced"]
    s.append(f"\nReferenced calls where atol decides: {json.dumps(d)}.\n")
    s.append("\nBy band and group (`decides convergence`, group calls): see `out/analysis/analysis_d.json` "
             "`d_atol_records.decides_by_band_group`.\n")
    s.append("\n\n## 3. Mid-loop: the instrumented replay (`d-atol`, 100 units)\n\n")
    if P is None:
        s.append("Not yet read.\n")
        return "".join(s)
    s.append(f"Calls instrumented: {P['n_calls']:,}; instrument failures: {P['instrument_failures']}; every unit equals "
             f"the census (`out/compare_d-atol.json`). Final-budget comparison differs iff record level decides: "
             f"{P['consistency']['final_differs_equals_record_level']:,} of {P['consistency']['n']:,}.\n\n")
    import collections
    sm = collections.Counter()
    for k, v in P["tally"].items():
        r, kind, cl, _, rl = k.split("|")
        sm[(r, kind, "calls")] += v
        sm[(r, kind, cl[0])] += v
        if cl[0] == "c" and rl.endswith("True"):
            sm[(r, kind, "c and record")] += v
    rows = [[r, kind, sm[(r, kind, "calls")], sm[(r, kind, "a")], sm[(r, kind, "b")], sm[(r, kind, "c")],
             sm[(r, kind, "c and record")]] for r in ("1e-7", "1e-8") for kind in ("analytic", "group")]
    s.append(table(["rtol", "kind", "calls", "(a) atol never the larger term", "(b) larger, decides nothing",
                    "(c) atol decides a comparison", "of (c), record level also decides"], rows))
    nfo = sum(v for k, v in P["tally"].items() if "|final budget only|" in k)
    s.append(f"\nIn full, with where the deciding comparison falls (calls where only the final budget differs: {nfo}):\n")
    rows = [k.split("|") + [v] for k, v in P["tally"].items()]
    s.append(table(["rtol", "kind", "class", "where", "record-level decides", "calls"], rows))
    s.append("\nPer site (sums over the calls' passes):\n\n")
    rows = [k.split("|") + [v] for k, v in P["sites"].items() if v]
    s.append(table(["rtol", "kind", "site", "count", "n"], rows))
    return "".join(s)


def d_cap(A, P):
    s = ["# D-cap (prompt 08 §10.1, Q4 (iii), L2): the calls with a leaf at depth_max\n\n",
         "Rules: `state/rules_d.md` §1.\n\n"]
    if P is None:
        s.append("Not yet read.\n")
        return "".join(s)
    s.append(f"Population: {len(P['population'])} call(s): {', '.join(f'`{n}`' for n in P['population'])}.\n\n")
    for n, x in P["calls"].items():
        rows = []
        for cap in ("census", "cap20", "cap22", "cap24", "cap28"):
            y = x.get(cap)
            if y is None:
                continue
            if cap == "census":
                rows.append(["census", g(y["converged"]), f"{float.fromhex(y['value']):.17g}",
                             f"{float.fromhex(y['abserr']):.6g}", "–", y["num_regions"], y["max_depth"],
                             y["n_at_depth_max"], "–", f"{y['elapsed']:.1f}", "–", "–", "–"])
                continue
            rows.append([cap[3:], g(y["converged"]), f"{float.fromhex(y['value']):.17g}",
                         f"{float.fromhex(y['abserr']):.6g}", f"{y['abserr_over_request']:.4f}", y["num_regions"],
                         y["max_depth"], y["n_at_depth_max"],
                         ", ".join(f"{k} {v}" for k, v in (y["at_cap_classes"] or {}).items()) or "–",
                         f"{y['elapsed']:.1f}", f"{y['unit_wall_s']:.1f}",
                         g(y.get("dv_over_sum_vs_cap20"), 4), g(y.get("moved_vs_cap20"))])
        s.append(f"## `{n}`\n\n")
        s.append(table(["cap", "converged", "value", "abserr", "abserr/request", "regions", "max depth",
                        "leaves at the cap", "their classes", "call s", "unit wall s", "|Δv|/(e20+eC)",
                        "moved"], rows))
        c20 = x.get("cap20", {})
        s.append(f"\n**By kind at cap 20 (the census):** {', '.join(f'{k} {v}' for k, v in (c20.get('at_cap_classes') or {}).items())}"
                 f"; stopped leaves (chase_07c) none; leaves {c20.get('leaves')}.\n")
        s.append("\n**The unit's other calls.** At cap 20 the whole unit equals the census (`out/compare_d-cap20.json`). "
                 "At caps 22, 24 and 28, against the cap-20 run (`scripts/other_d.py`; timing keys skipped), the calls "
                 "differing in any key but `depth_max` (passed to every call of the unit by the variant), or in any leaf "
                 "array:\n\n")
        rows = []
        for cap in (22, 24, 28):
            op = FF / "out/post" / f"other_cap{cap}.json"
            if not op.exists():
                continue
            o = json.loads(op.read_text())["units"][n.split("|")[0]]
            only_dm = [k for k, v in o["calls"].items() if v["paths"] and k not in o["calls_differing_other_than_depth_max"]]
            rows.append([cap, ", ".join(f"`{k}`" for k in o["calls_differing_other_than_depth_max"]) or "none",
                         len(only_dm), "; ".join(o["result"])])
        s.append(table(["cap", "calls differing beyond depth_max", "calls differing in depth_max only",
                        "the unit's result, against cap 20"], rows))
        s.append("\n**Cost:** per cap, the call's elapsed and the unit's wall above; each run one worker "
                 + ", ".join(f"cap {c[3:]} {x[c]['num_subregion_solves']:,} sub-region solves" for c in
                             ("cap20", "cap22", "cap24", "cap28") if c in x) + ".\n")
        s.append("\nCap pairs disagreeing beyond their abserrs: "
                 f"{[p['caps'] for p in x.get('cap_pairs', []) if p['disagree']] or 'none'}; references needed: "
                 f"{g(x.get('needs_reference'))}.\n\n")
    return "".join(s)


def main():
    A = json.loads((AN / "analysis_d.json").read_text())
    RA = json.loads((AN / "rows_atol_d_all.json").read_text())
    PC = json.loads((PO / "cap_d.json").read_text()) if (PO / "cap_d.json").exists() else None
    PA = json.loads((PO / "atol_d.json").read_text()) if (PO / "atol_d.json").exists() else None
    TB = Path(sys.argv[1]) if len(sys.argv) > 1 else TB_DEFAULT
    TB.mkdir(parents=True, exist_ok=True)
    srcs = [AN / "analysis_d.json", AN / "rows_atol_d.json", AN / "rows_atol_d_all.json", PO / "cap_d.json",
            PO / "atol_d.json", Path(__file__)]
    foot = "\n---\nGenerated by `scripts/tables_d.py` from:\n" + src(srcs) + "\n"
    for name, text in (("D-cap", d_cap(A, PC)), ("D-atol", d_atol(A, PA)), ("D-conv", d_conv(A, RA)),
                       ("D-rtol", d_rtol(A, RA))):
        p = TB / f"{name}.md"
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
        p.write_text(text + foot)
        print(f"wrote {p} {sha256(p)}")


if __name__ == "__main__":
    main()
