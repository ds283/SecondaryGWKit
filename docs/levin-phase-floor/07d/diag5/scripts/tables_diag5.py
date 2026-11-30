"""levin-phase-floor 07d diag5 (new in diag5; the brief's section 3 items 2-4 and section 7): the per-call table, the leaf
table per call and the sum check, from the replays (out/replays/<code>/), the leaf references (out/refs/<code>/), refs7's
call references (refs7/out/scores.json, read only) and the two censuses' region arrays (read through
replay_diag5.unit, each line's and pickle record's SHA-256 checked).

Per leaf (each code): span, depth, V/pi (the leaf's own solve's phase_span, as the driver computed it), route (Levin or
CC), route change (07d CC: the own solve's ``cc_gate_route_changed``; 07c Levin with 6 pi <= V < 10 pi: 07d's gate
would have sent it to CC), value and value_kind, the declaration D = budget_err (the leaf's e'_i, what enters the call's
abserr) and total_err, **which term set D** (read from the region and, at 07d on a CC leaf, from the rule's own locals
recorded by the replay; nothing recomputed but the comparisons and two hex checks: fl(estimate + noise) ==
abserr_direct, and fl(fl(floor_less_node + noise) + declared_err) == phase_err_less_node), standardChop's plateau or the
8-coefficient fallback, the knots strictly inside (production_edges, from the reference plan), the reference (v4 or
ref48), eps_ref, te = value - ref (signed, exact), |te|/D, and the v4 rule's item-6 verdict on D.
Mapping (07d leaves onto 07c's tree, from the census region arrays, checked equal to the replays' spans): the 07c
leaves inside each 07d leaf, their depths, and the relation ("07c finer", "same", "07c coarser", "mixed").
Sum check: exact Fractions. Writes out/tables_diag5.json, out/calls_diag5.md, out/leaves_<unit>_g<idx>.md and
out/leaves_diag5.json. Refuses to overwrite.
Usage: PYTHONPATH=<worktree> python -B tables_diag5.py
"""

import hashlib
import json
import math
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
D5 = HERE.parent
V = D5.parent
sys.path.insert(0, str(HERE))
OUT = D5 / "out"
W = OUT  # where the tables are written (a development run sets it to state/dev)
getcontext().prec = 60
fx = float.fromhex
PI = math.pi
SIX, TEN = 6.0 * math.pi, 10.0 * math.pi
CALLS = [("h-1e-8-0-33853", 4, "0-33853@1e-8"), ("h-1e-8-0-12591", 5, "0-12591@1e-8"),
         ("h-1e-8-3-37337", 1, "3-37337@1e-8"), ("h-1e-7-0-12977", 3, "0-12977@1e-7"),
         ("h-1e-8-0-33699", 4, "0-33699@1e-8"), ("h-1e-8-3-13905", 2, "3-13905@1e-8")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def F(h):
    return Fraction(fx(h)) if isinstance(h, str) else Fraction(h)


def D30(s):
    return Fraction(Decimal(s))


def verdict(D, te, eps):
    if D >= te + eps:
        return "bounded"
    if D < te - eps:
        return "understates"
    return "undecided"


def term_of(L, code):
    """Which term set D = budget_err (the region's _combine with the floor less |E|), read from the region and the
    solve's own locals."""
    g = lambda k: None if L.get(k) is None else fx(L[k])  # noqa: E731
    s = L["own_solve"]
    cl = s.get("cc_locals") or {}
    abserr, dres, trunc = g("abserr"), g("declared_resolution"), g("abserr_truncation")
    floor = g("phase_err_less_node") if L.get("phase_err_less_node") is not None else g("phase_err")
    res = dres if dres is not None else abserr
    base = max(res, floor) if (res is not None and floor is not None) else (res if floor is None else floor)
    checks = {}
    inner = None
    if trunc and trunc > base:
        side = "truncation"
    elif res >= floor:
        side = "resolution"
    else:
        side = "floor"
    if side == "resolution":
        if dres is not None:
            d1 = g("delta1")
            inner_res = "delta1" if (d1 is not None and d1 > abserr) else "abserr"
            trust = "trusted" if L["trusted"] else "untrusted"
            head = f"trust check ({trust}): max(abserr, delta1)/(1 - r), {inner_res} the larger"
        else:
            inner_res = "abserr"
            head = "own estimate"
        if inner_res == "delta1":
            term = "delta1/(1-r)"
        elif L["type"] == "Levin":
            term = "residual" if dres is None else "residual/(1-r)"
        elif code == "07d":
            est, noise = fx(cl["estimate"]), fx(cl["noise"])
            inner = "noise" if noise > est else "pair93"
            term = ("kappa*s_own" if inner == "noise" else "pair93") + ("" if dres is None else "/(1-r)")
        else:
            term = "pair47" + ("" if dres is None else "/(1-r)")
    elif side == "floor":
        head = "round-off floor"
        if L["type"] != "Levin" and code == "07d":
            fln, noise = fx(cl["floor_less_node"]), fx(cl["noise"])
            inner = "noise" if noise > fln else "floor"
            term = "kappa*s_own (in floor)" if inner == "noise" else "floor"
        else:
            term = "floor"
    else:
        head, term = "truncation", "truncation"
    if L["type"] != "Levin" and code == "07d" and cl:
        checks["abserr_direct"] = (fx(cl["estimate"]) + fx(cl["noise"])).hex() == s["abserr_direct"]
        checks["phase_err_less_node"] = ((fx(cl["floor_less_node"]) + fx(cl["noise"])) + fx(cl["declared_err"])).hex() == s["phase_err_less_node"]
        checks["value_cc93"] = cl["value"] == s["value"]
    parts = {"abserr": abserr, "declared_resolution": dres, "floor_less_node_side": floor, "truncation": trunc,
             "delta1": g("delta1"), "r": g("convergence_ratio")}
    if cl:
        parts.update({k: fx(cl[k]) for k in ("estimate", "noise", "floor", "floor_less_node", "declared_err")})
    return {"side": side, "head": head, "term": term, "parts": parts, "hex_checks": checks}


def census_spans(code, key, idx):
    import replay_diag5 as RD

    d, p = RD.unit(code, key)
    r = [x for x in p["regions"] if x["index"] == idx][0]
    return [(float(a), float(b), int(dp), int(t)) for a, b, dp, t in zip(r["start"], r["end"], r["depth"], r["type"])]


def relation(a, b, other):
    inside = [o for o in other if o[0] >= a and o[1] <= b]
    if len(inside) == 1 and inside[0][0] == a and inside[0][1] == b:
        return "same", inside
    if inside and math.fsum(o[1] - o[0] for o in inside) > 0 and inside[0][0] == a and inside[-1][1] == b and all(
            inside[i][1] == inside[i + 1][0] for i in range(len(inside) - 1)):
        return "07c finer", inside
    cont = [o for o in other if o[0] <= a and o[1] >= b]
    if cont:
        return "07c coarser", cont
    return "mixed", inside


def main():
    outs = [W / "tables_diag5.json", W / "calls_diag5.md", W / "leaves_diag5.json"]
    for p in outs:
        if p.exists():
            raise SystemExit(f"{p} exists")
    scores_p = V / "refs7" / "out" / "scores.json"
    scores = {c["sid"]: c for c in json.loads(scores_p.read_text())["calls"]}
    inputs = {str(scores_p): sha(scores_p)}
    calls_out, leaves_out = [], {}
    for unit, idx, key in CALLS:
        sid = f"{unit}|g{idx}"
        sc = scores[sid]
        ref_call = D30(sc["reference_30"])
        spread = Fraction(Decimal(sc["spread"]))
        per = {}
        roundx = {}  # code -> the call's value less the exact sum of its leaves' values
        exact = {}  # (code, k) -> (start, end, value, ref or None, eps or None)
        spans = {c: census_spans(c, key, idx) for c in ("07d", "07c")}
        for code in ("07d", "07c"):
            rp = OUT / "replays" / code / f"{unit}_g{idx}.json"
            doc = json.loads(rp.read_text())
            inputs[str(rp)] = sha(rp)
            assert doc["reproduces_census"]
            vcall, ecall = F(doc["replay"]["value"]), F(doc["replay"]["abserr"])
            err_call = vcall - ref_call
            other = spans["07c"] if code == "07d" else spans["07d"]
            mine_spans = [(fx(L["start"]), fx(L["end"])) for L in doc["leaves"]]
            spans_match = mine_spans == [(a, b) for a, b, _, _ in spans[code]]
            rows = []
            by = {}  # the call's error by route, exact
            sum_te, sum_eps, sum_vals, n_ref = Fraction(0), Fraction(0), Fraction(0), 0
            for k, L in enumerate(doc["leaves"]):
                a, b = fx(L["start"]), fx(L["end"])
                Vl = fx(L["V"])
                rf = OUT / "refs" / code / f"{unit}_g{idx}_L{k:03d}.json"
                R = json.loads(rf.read_text()) if rf.exists() else None
                if R is not None:
                    inputs[str(rf)] = sha(rf)
                tm = term_of(L, code)
                Dd = F(L["budget_err"])
                Dt = F(L["total_err"])
                val = F(L["value"])
                sum_vals += val
                row = {"k": k, "start": L["start"], "end": L["end"], "depth": L["depth"], "V_over_pi": Vl / PI,
                       "route": "Levin" if L["type"] == "Levin" else "CC", "value": L["value"], "value_kind": L["value_kind"],
                       "value_own": L["value_own"], "D_budget_err": L["budget_err"], "total_err": L["total_err"],
                       "node_error_signed": L["node_error_signed"], "trusted": L["trusted"], "window": L["window"],
                       "guarded": L["guarded"], "term": tm, "own_solve_seq": L["own_solve_seq"],
                       "chop": (L["own_solve"].get("chop") if L["type"] != "Levin" else None)}
                if code == "07d":
                    row["route_changed"] = bool(L["type"] != "Levin" and L["own_solve"].get("cc_gate_route_changed"))
                    row["cc_noise_set"] = L["own_solve"].get("cc_noise_set") if L["type"] != "Levin" else None
                else:
                    row["route_changed_at_07d_gate"] = bool(L["type"] == "Levin" and SIX <= Vl < TEN and not L["window"])
                rel, inside = relation(a, b, other)
                row["map"] = {"relation": rel if code == "07d" else {"07c finer": "07d finer", "07c coarser": "07d coarser"}.get(rel, rel),
                              "n": len(inside), "depths": sorted({o[2] for o in inside}),
                              "types": sorted({"Levin" if o[3] == 0 else "CC" for o in inside})}
                exact[(code, k)] = (a, b, val, None, None, L["value"])
                if R is not None and "error" not in R:
                    ref, eps = F(R["ref"]), F(R["eps_ref"])
                    exact[(code, k)] = (a, b, val, ref, eps, L["value"])
                    te = val - ref
                    te_own = F(L["value_own"]) - ref
                    row.update({"n_knots": R["n_knots"], "rule": R["rule"], "v4_settled": R["v4"]["settled"],
                                "ref": R["ref"], "eps_ref": float(eps), "te": float(te), "te_own": float(te_own),
                                "te_over_D": float(abs(te) / Dd) if Dd else None,
                                "verdict": verdict(Dd, abs(te), eps), "verdict_total_err": verdict(Dt, abs(te), eps),
                                "share_of_call_error": float(te / err_call) if err_call else None})
                    sum_te += te
                    sum_eps += eps
                    grp = row["route"] + ("+rc" if row.get("route_changed") or row.get("route_changed_at_07d_gate") else "")
                    b_ = by.setdefault(grp, {"n": 0, "te": Fraction(0), "D": Fraction(0)})
                    b_["n"] += 1
                    b_["te"] += te
                    b_["D"] += Dd
                    n_ref += 1
                else:
                    row.update({"rule": None, "ref_error": None if R is None else R.get("error")})
                rows.append(row)
            n = len(rows)
            rounding = vcall - sum_vals
            roundx[code] = rounding
            resid = err_call - sum_te - rounding if n_ref == n else None
            req = F(doc["assembly"]["request"])
            solves = doc["solves"]
            rc_solves = [s for s in solves if s.get("cc_gate_route_changed")]
            own_seqs = {r["own_solve_seq"] for r in rows}
            rc_count = {"result": doc["result_counts"].get("num_cc_gate_route_changes"),
                        "instrument_all_solves": len(rc_solves),
                        "own_solves_of_returned_leaves": sum(1 for s in rc_solves if s["seq"] in own_seqs),
                        "other_solves": sum(1 for s in rc_solves if s["seq"] not in own_seqs),
                        "returned_rc_leaves": sum(1 for r in rows if r.get("route_changed"))}
            per[code] = {"value": doc["replay"]["value"], "abserr": doc["replay"]["abserr"],
                         "converged": doc["replay"]["converged"], "num_regions": doc["replay"]["num_regions"],
                         "max_depth": doc["replay"]["max_depth"], "request": doc["assembly"]["request"],
                         "abserr_over_request": float(ecall / req),
                         "ratio": float(abs(err_call) / ecall), "err_call": float(err_call),
                         "n_levin": sum(1 for r in rows if r["route"] == "Levin"), "n_cc": sum(1 for r in rows if r["route"] == "CC"),
                         "counts": doc["result_counts"], "route_change_count": rc_count,
                         "n_solves": len(solves), "spans_equal_census": spans_match,
                         "assembly": doc["assembly"],
                         "by_route": {k: {"n": v["n"], "te": float(v["te"]), "te_share": float(v["te"] / err_call) if err_call else None,
                                          "D": float(v["D"]), "D_share": float(v["D"] / ecall)} for k, v in by.items()},
                         "sum_check": {"n_leaves": n, "n_referenced": n_ref, "sum_te": float(sum_te),
                                       "value_rounding_call_minus_exact_leaf_sum": float(rounding),
                                       "call_error": float(err_call),
                                       "residual_sum_ref_leaves_minus_ref_call": None if resid is None else float(resid),
                                       "sum_eps_ref": float(sum_eps), "spread": float(spread),
                                       "within": None if resid is None else abs(resid) <= sum_eps + spread},
                         "verdicts": {v: sum(1 for r in rows if r.get("verdict") == v) for v in ("bounded", "understates", "undecided")},
                         "rules": {v: sum(1 for r in rows if r.get("rule") == v) for v in ("v4", "ref48", None)},
                         "terms": {}, "hex_checks_failed": sum(1 for r in rows for v in r["term"]["hex_checks"].values() if not v)}
            for r in rows:
                t = f"{r['route']}: {r['term']['term']}"
                per[code]["terms"][t] = per[code]["terms"].get(t, 0) + 1
            leaves_out[f"{sid}|{code}"] = rows
        # the dissection (as the addendum's dissect_b): leaves over the same span with the same value at both codes are
        # shared, and their errors cancel between the codes; the rest differ
        d7 = {(x[0], x[1]): (k, x) for (c_, k), x in exact.items() if c_ == "07d"}
        c7 = {(x[0], x[1]): (k, x) for (c_, k), x in exact.items() if c_ == "07c"}
        shared = [sp for sp in d7 if sp in c7 and d7[sp][1][5] == c7[sp][1][5]]
        same_span_other_value = [sp for sp in d7 if sp in c7 and d7[sp][1][5] != c7[sp][1][5]]
        dd = [d7[sp] for sp in d7 if sp not in shared]
        dc = [c7[sp] for sp in c7 if sp not in shared]
        cover = (sorted((x[0], x[1]) for _, x in dd), sorted((x[0], x[1]) for _, x in dc))
        def span_union(lst):  # noqa: E306
            out_ = []
            for a_, b_ in lst:
                if out_ and out_[-1][1] == a_:
                    out_[-1] = (out_[-1][0], b_)
                else:
                    out_.append((a_, b_))
            return out_
        vd, vc = F(per["07d"]["value"]), F(per["07c"]["value"])
        rd = roundx["07d"]
        rc_ = roundx["07c"]
        unref = [k for k, x in dd + dc if x[3] is None]
        te_dd = sum((x[2] - x[3] for _, x in dd if x[3] is not None), Fraction(0))
        te_dc = sum((x[2] - x[3] for _, x in dc if x[3] is not None), Fraction(0))
        eps_diff = sum((x[4] for _, x in dd + dc if x[4] is not None), Fraction(0))
        dv = vd - vc
        resid = (te_dd - te_dc) - (dv - (rd - rc_))
        e07c = vc - ref_call
        e07d = vd - ref_call
        S_est = e07c - te_dc  # the shared leaves' summed error plus 07c's rounding, inferred
        dis = {"n_shared": len(shared), "n_same_span_other_value": len(same_span_other_value),
               "n_diff_07d": len(dd), "n_diff_07c": len(dc), "diff_regions_07d": [[x.hex(), y.hex()] for x, y in span_union(cover[0])],
               "diff_regions_equal": span_union(cover[0]) == span_union(cover[1]),
               "n_diff_unreferenced": len(unref), "max_eps_diff": float(max((x[4] for _, x in dd + dc if x[4] is not None), default=0)),
               "v07d_minus_v07c": float(dv), "sum_te_diff_07d": float(te_dd), "sum_te_diff_07c": float(te_dc),
               "rounding_07d_minus_07c": float(rd - rc_), "residual": float(resid), "sum_eps_diff": float(eps_diff),
               "within": abs(resid) <= eps_diff, "e07d": float(e07d), "e07c": float(e07c),
               "sum_te_diff_07d_over_e07d": float(te_dd / e07d), "shared_error_inferred_S": float(S_est),
               "S_over_e07d": float(S_est / e07d)}
        # each differing 07d leaf: its error's share of e07d, and the 07c leaves' summed value over its span
        for k, x in dd:
            row = leaves_out[f"{sid}|07d"][k]
            inside = [y for _, y in dc if y[0] >= x[0] and y[1] <= x[1]]
            cs = sum((y[2] for y in inside), Fraction(0))
            row["diff"] = True
            row["share_of_e07d"] = None if x[3] is None else float((x[2] - x[3]) / e07d)
            if inside and inside[0][0] == x[0] and inside[-1][1] == x[1]:
                row["value_minus_07c_sum_inside"] = float(x[2] - cs)
                row["07c_inside_te_sum"] = None if any(y[3] is None for y in inside) else float(sum((y[2] - y[3] for y in inside), Fraction(0)))
        calls_out.append({"sid": sid, "dissection": dis, "census_key": key, "ref_call": sc["reference_30"], "spread": sc["spread"],
                          "ratio_07c_refs7": sc["ratio_07c"], "ratio_07d_refs7": sc["ratio_07d"], "codes": per})
    hdr = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__), "inputs": inputs}
    (W / "tables_diag5.json").write_text(json.dumps({"header": hdr, "calls": calls_out}, indent=1))
    (W / "leaves_diag5.json").write_text(json.dumps({"header": hdr, "leaves": leaves_out}, indent=1))
    # markdown
    L_ = ["# levin-phase-floor 07d diag5: the six calls at both codes", "",
          f"script tables_diag5.py sha256 {hdr['script_sha256']}; reference = refs7's fccsplit-r2 (30 digits); ratio = "
          "|v - ref| / abserr (exact Fractions, shown rounded); te = Σ over referenced leaves of (value - ref_leaf).", "",
          "| call | code | value | abserr | ratio | conv | regions L/CC | depth | counts (solves, route changes, noise set, resampled) | call error | Σ te Levin | Σ te CC (gate-changed) | Σ te CC (other) | sum check: residual / (Σeps + spread) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in calls_out:
        for code in ("07c", "07d"):
            P = c["codes"][code]
            br = P["by_route"]
            def te(k):  # noqa: E306
                return f"{br[k]['te']:.3g} ({br[k]['te_share']:.3f})" if k in br else "-"
            sc_ = P["sum_check"]
            rr = "-" if sc_["residual_sum_ref_leaves_minus_ref_call"] is None else \
                f"{sc_['residual_sum_ref_leaves_minus_ref_call']:.3g} / {sc_['sum_eps_ref'] + sc_['spread']:.3g}"
            cnt = "-" if code == "07c" else ", ".join(str(P["counts"][k]) for k in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled"))
            L_.append(f"| `{c['sid']}` | {code} | {fx(P['value']):.15g} | {fx(P['abserr']):.3g} | {P['ratio']:.4g} | {P['converged']} | "
                      f"{P['num_regions']} ({P['n_levin']}/{P['n_cc']}) | {P['max_depth']} | {cnt} | {P['err_call']:.3g} | "
                      f"{te('Levin') if code == '07d' else te('Levin') + '; +rc ' + te('Levin+rc')} | {te('CC+rc')} | {te('CC')} | {rr} |")
    (W / "calls_diag5.md").write_text("\n".join(L_) + "\n")
    for c in calls_out:
        unit, gi = c["sid"].split("|")
        M = [f"# {c['sid']}: leaves at both codes", "",
             "D = budget_err (e'_i); te = value - ref (signed); share = te / (v - ref_call); verdict by the v4 rule item 6 on D. "
             "rc: 07d CC leaf the gate sent to CC with 6π ≤ V < 10π (07c: a Levin leaf 07d's gate would send to CC). "
             "map: 07c's leaves inside the 07d leaf (07d table) or 07d's inside the 07c leaf (07c table).", ""]
        for code in ("07d", "07c"):
            M += [f"## {code}", "", "| k | start | depth | V/π | route | rc | knots | value | kind | D | term | plateau | ref rule | eps_ref | te | te/D | verdict | share | map |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in leaves_out[f"{c['sid']}|{code}"]:
                rc = r.get("route_changed", r.get("route_changed_at_07d_gate"))
                pl = "-" if not r.get("chop") else ("plateau" if r["chop"]["plateau"] else "fallback8")
                mp = r["map"]
                M.append(f"| {r['k']} | {r['start']} | {r['depth']} | {r['V_over_pi']:.2f} | {r['route']} | {'rc' if rc else ''} | "
                         f"{r.get('n_knots', '-')} | {fx(r['value']):.4g} | {r['value_kind']} | {fx(r['D_budget_err']):.3g} | "
                         f"{r['term']['term']} | {pl} | {r.get('rule')} | {r.get('eps_ref', float('nan')):.2g} | "
                         f"{r.get('te', float('nan')):.3g} | {(r.get('te_over_D') or float('nan')):.3g} | {r.get('verdict')} | "
                         f"{(r.get('share_of_call_error') if r.get('share_of_call_error') is not None else float('nan')):.3f} | "
                         f"{mp['relation']} {mp['n']} d{mp['depths']} |")
            M.append("")
        (W / f"leaves_{unit}_{gi}.md").write_text("\n".join(M) + "\n")
    for c in calls_out:
        for code in ("07c", "07d"):
            P = c["codes"][code]
            print(c["sid"], code, f"ratio {P['ratio']:.4g}", "sum", P["sum_check"], "verdicts", P["verdicts"], "rules", P["rules"],
                  "terms", P["terms"], "rc", P["route_change_count"], "hexfail", P["hex_checks_failed"], "spans", P["spans_equal_census"])


if __name__ == "__main__":
    main()
