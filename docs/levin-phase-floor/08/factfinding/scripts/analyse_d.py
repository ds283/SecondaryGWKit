"""levin-phase-floor prompt 08 Part D: the record-level tables, D-atol (section 2 items 1-2 of state/rules_d.md), D-conv
(section 3) and D-rtol (section 4), from Part D's index of Part C's census and the references Part C's records hold. New in
Part D. Read only but for OUT_DIR, which must not exist.

Exact arithmetic: every comparison and ratio is formed in Fractions of the census's hex values (references from their
decimal strings), and converted to float only to print.
Usage: python -B analyse_d.py OUT_DIR
"""

import collections
import json
import math
import re
import sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, header_d, sha256  # noqa: E402

RT = {"1e-7": F(float.fromhex(float(1e-7).hex())), "1e-8": F(float.fromhex(float(1e-8).hex()))}


def fx(h):
    if h is None:
        return None
    x = float.fromhex(h) if not h.startswith(("inf", "-inf", "nan")) else float(h)
    return F(x) if math.isfinite(x) else x


def q(vals, ps=(0.0, 0.5, 0.9, 0.99, 1.0)):
    v = sorted(float(x) for x in vals)
    if not v:
        return None
    return {str(p): v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] for p in ps}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    inputs = [FF / "state/index/calls.jsonl", FF / "state/index/rows.jsonl", FF / "state/index/leaves.json",
              FF / "state/refs_d.json", FF / "state/rows.json", FF / "state/rules_d.md"]
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: record-level tables (D-atol, D-conv, D-rtol)", inputs)
    rowsj = {r["name"]: r for r in json.loads((FF / "state/rows.json").read_text())["rows"]}
    refs = json.loads((FF / "state/refs_d.json").read_text())["refs"]
    leaves = json.loads((FF / "state/index/leaves.json").read_text())["leaves"]
    rows = {}
    for l in open(FF / "state/index/rows.jsonl"):
        r = json.loads(l)
        rows[r["unit"]] = r
    calls = {}
    by_unit = collections.defaultdict(list)
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        n = f"{c['unit']}|{c['kind']}|{c['index']}"
        calls[n] = c
        by_unit[c["unit"]].append(n)

    def req(c):
        return max(fx(c["atol"]), fx(c["rtol"]) * abs(fx(c["value"])))

    def ratio_ref(n):
        """|v - ref| / abserr per reference source of call n (recomputed where a value is given)."""
        c = calls[n]
        res = []
        for e in refs.get(n, []):
            if e["ref"] is not None:
                rv = F(Decimal(e["ref"]))
                ab = fx(c["abserr"])
                r = abs(fx(c["value"]) - rv) / ab if ab else math.inf
                res.append((float(r), e["source"], "recomputed", e.get("transferred_from")))
            elif e["ratio_reported"] is not None and not e.get("transferred_from"):
                res.append((float(e["ratio_reported"]), e["source"], "reported", None))
        return res

    def worst_ratio(n):
        rs = ratio_ref(n)
        return None if not rs else max(r[0] for r in rs)

    doc = {"header": hdr}

    # ---------------- D-atol, record level ----------------
    at = collections.Counter()
    decides = collections.defaultdict(list)
    rat = collections.defaultdict(list)
    for n, c in calls.items():
        k = (c["rtol_s"], c["kind"])
        a, v, e, r = fx(c["atol"]), fx(c["value"]), fx(c["abserr"]), fx(c["rtol"])
        rv = r * abs(v)
        at[k + ("calls",)] += 1
        if a > rv:
            at[k + ("atol_larger",)] += 1
        if rv < e <= a:
            at[k + ("decides_convergence",)] += 1
            decides[k].append(n)
            if c["converged"]:
                at[k + ("decides_and_converged",)] += 1
        if e <= rv:
            at[k + ("met_by_rtol_alone",)] += 1
        if e > max(a, rv):
            at[k + ("over_request",)] += 1
        rat[k].append(a / rv if rv else math.inf)
    doc["d_atol_records"] = {"counts": {"|".join(k): v for k, v in sorted(at.items())},
                             "atol_over_rtolv_quantiles": {"|".join(k): q([x for x in v if x != math.inf])
                                                           for k, v in rat.items()},
                             "atol_over_rtolv_infinite": {"|".join(k): sum(1 for x in v if x == math.inf)
                                                          for k, v in rat.items()}}
    # by band and group label, the convergence it decides
    dec_band = collections.Counter()
    for k, ns in decides.items():
        for n in ns:
            c = calls[n]
            dec_band[(k[0], k[1], rowsj[c["row"]]["band"], c["group"] or "-")] += 1
    doc["d_atol_records"]["decides_by_band_group"] = {"|".join(k): v for k, v in sorted(dec_band.items())}
    # referenced calls among those it decides
    dref = []
    for k, ns in decides.items():
        for n in ns:
            w = worst_ratio(n)
            if w is not None:
                dref.append((n, w))
    doc["d_atol_records"]["decides_referenced"] = {"n": len(dref), "n_honest": sum(1 for _, w in dref if w <= 1),
                                                   "max_ratio": max((w for _, w in dref), default=None),
                                                   "dishonest": [x for x in dref if x[1] > 1]}

    # ---------------- D-conv, calls ----------------
    def leaf_info(n):
        x = leaves.get(n)
        if not x or not x["regions"]:
            return None
        R = x["regions"]

        def fl(v):
            return float.fromhex(v) if isinstance(v, str) and not v.startswith(("inf", "-inf", "nan")) else float(v)

        nleaf = len(R["depth"])
        dmax = calls[n]["depth_max"]
        at_cap = [i for i in range(nleaf) if R["depth"][i] >= dmax]
        kinds = collections.Counter()
        for i in at_cap:
            if R["window_07"][i] == 1:
                kinds["window piece"] += 1
            elif R["guard_at_depth_max_07"][i] == 1:
                kinds["guarded at the cap"] += 1
            elif R["phase_limited"][i]:
                kinds["floor-limited"] += 1
            elif R["trusted"][i] == 0:
                kinds["untrusted at the cap"] += 1
            elif R["trusted"][i] == -1:
                kinds["unchecked at the cap"] += 1
            else:
                kinds["trusted at the cap"] += 1
        nan_decl = [i for i in range(nleaf) if R["knot_m_08"][i] > 0 and math.isnan(fl(R["declared_resolution"][i]))]
        ch = (x.get("chase_07c") or {}).get("record") or {}
        st_e = [F(v) for v in ch.get("e_prime_returned") or [] if v is not None and math.isfinite(v)]
        return {"n_leaves": nleaf, "at_cap": dict(kinds), "n_at_cap": len(at_cap),
                "n_phase_limited": sum(1 for v in R["phase_limited"] if v),
                "n_trusted": sum(1 for v in R["trusted"] if v == 1), "n_untrusted": sum(1 for v in R["trusted"] if v == 0),
                "n_unchecked": sum(1 for v, pl in zip(R["trusted"], R["phase_limited"]) if v == -1 and not pl),
                "nan_declared_resolution_reresolved": nan_decl,
                "nan_declared_resolution_detail": [{"i": i, "depth": R["depth"][i], "phase_limited": R["phase_limited"][i],
                                                    "trusted": R["trusted"][i], "knot_m": R["knot_m_08"][i],
                                                    "value_kind": R["value_kind"][i]} for i in nan_decl],
                "n_stopped": len(ch.get("seq") or []), "stopped_eprime_sum": sum(st_e, F(0)),
                "stopped_share_max": max(ch.get("share") or [0.0])}

    conv = []
    for n, c in calls.items():
        if c["converged"] and c["abserr_finite"]:
            continue
        li = leaf_info(n)
        e, rq = fx(c["abserr"]), req(c)
        flags = []
        if c["node_limited"]:
            flags.append("node-limited")
        if li and li["n_at_cap"]:
            flags.append("leaf at the cap")
        if li and li["n_stopped"]:
            flags.append("stopped leaf")
        if c["phase_limited"]:
            flags.append("phase_limited")
        if li and li["n_untrusted"]:
            flags.append("untrusted leaf")
        if li and li["n_unchecked"]:
            flags.append("unchecked leaf")
        if not isinstance(e, F):
            cls = "1 infinite declared error"
        elif e <= rq:
            cls = ("2a within the request, untrusted leaf at the cap" if li and li["at_cap"].get("untrusted at the cap")
                   else "2b within the request, flagged by another rule")
        elif c["node_limited"]:
            cls = "3a over: node-limited"
        elif li and li["n_at_cap"]:
            cls = "3b over: a leaf at the cap"
        elif li and li["n_stopped"] and e - li["stopped_eprime_sum"] <= rq:
            cls = "3c over: budget missed with a stopped leaf"
        elif c["phase_limited"] and li and li["n_phase_limited"] + li["n_trusted"] == li["n_leaves"]:
            cls = "3d over: floor-limited"
        else:
            cls = "3e over: other"
        ep = fx(c["abserr_eprime_sum"])
        conv.append({"call": n, "row": c["row"], "rtol": c["rtol_s"], "kind": c["kind"], "group": c["group"],
                     "class": cls, "flags": flags, "abserr_over_request": float(e / rq) if isinstance(e, F) else None,
                     "eprime_sum_over_request": float(ep / rq) if isinstance(ep, F) else None,
                     "node_signed_over_request": float(fx(c["abserr_node_signed"]) / rq),
                     "max_depth": c["max_depth"], "num_regions": c["num_regions"],
                     "leaves": {k: v for k, v in (li or {}).items() if k not in ("stopped_eprime_sum",)} | (
                         {"stopped_eprime_sum_over_request": float(li["stopped_eprime_sum"] / rq)} if li else {}),
                     "ratio_ref": ratio_ref(n), "band": rowsj[c["row"]]["band"]})
    doc["d_conv_calls"] = conv
    doc["d_conv_call_classes"] = {f"{rt}|{cl}": sum(1 for x in conv if x["rtol"] == rt and x["class"] == cl)
                                  for rt in ("1e-7", "1e-8") for cl in sorted({x["class"] for x in conv})}

    # ---------------- D-conv, rows; cancellation ----------------
    rowtab = {}
    for u, r in rows.items():
        res = r["result"]
        tot, te = fx(res.get("total")), fx(res.get("total_abserr"))
        nq, wl = fx(res.get("numeric_quad")), fx(res.get("WKB_Levin"))
        gns = [n for n in by_unit[u] if calls[n]["kind"] == "group"]
        sv = sum((fx(calls[n]["value"]) for n in gns), F(0))
        scale, scale_chk = None, None
        if gns and sv != 0:
            scale = wl / sv
            m = re.search(r"z_response=([0-9.e+\-]+)", calls[gns[0]]["notify_label"] or "")
            if m:
                lab = 1 + float(m.group(1))
                scale_chk = abs(float(scale) / lab - 1)
        parts = ([abs(nq)] if nq else []) + ([abs(fx(calls[n]["value"]) * scale) for n in gns] if scale else [])
        rt = r["rtol_s"]
        all_meet = all(fx(calls[n]["abserr"]) <= req(calls[n]) for n in gns)
        rowtab[u] = {
            "row": r["row"], "rtol": rt, "total_converged": res.get("total_converged"),
            "te_over_rtol_total": None if not isinstance(te, F) or tot == 0 else float(te / (RT[rt] * abs(tot))),
            "te_finite": isinstance(te, F), "C": None if not parts or tot == 0 else float(max(parts) / abs(tot)),
            "scale_check": scale_chk, "n_group": len(gns), "all_group_calls_meet_request": all_meet,
            "unconverged_calls": [x["call"] for x in conv if x["call"].startswith(u + "|")],
            "band": rowsj[r["row"]]["band"], "cls": rowsj[r["row"]]["cls"],
            "regions": sum(calls[n]["num_regions"] or 0 for n in by_unit[u]),
            "regions_group": sum(calls[n]["num_regions"] or 0 for n in gns),
            "wall_s": r["wall_s"], "total": res.get("total"), "total_abserr": res.get("total_abserr"),
        }
    cls_of = {x["call"]: x["class"] for x in conv}
    rows_unconv = {u: dict(t, call_classes=[cls_of[n] for n in t["unconverged_calls"]])
                   for u, t in rowtab.items() if t["total_converged"] is False}
    doc["d_conv_rows_unconverged"] = rows_unconv
    canc = {u: t for u, t in rowtab.items() if t["n_group"] and t["all_group_calls_meet_request"]
            and t["te_over_rtol_total"] is not None and t["te_over_rtol_total"] > 1}
    doc["d_conv_cancelling_rows"] = {
        rt: {"n": sum(1 for t in canc.values() if t["rtol"] == rt),
             "n_rows_with_group_calls": sum(1 for t in rowtab.values() if t["rtol"] == rt and t["n_group"]),
             "te_over_rtol_total": q([t["te_over_rtol_total"] for t in canc.values() if t["rtol"] == rt]),
             "C": q([t["C"] for t in canc.values() if t["rtol"] == rt and t["C"] is not None]),
             "total_converged_true": sum(1 for t in canc.values() if t["rtol"] == rt and t["total_converged"]),
             "by_band": dict(collections.Counter(t["band"] for t in canc.values() if t["rtol"] == rt)),
             "by_cls": dict(collections.Counter(str(t["cls"]) for t in canc.values() if t["rtol"] == rt))}
        for rt in ("1e-7", "1e-8")}
    doc["d_conv_cancelling_rows_list"] = {u: {k: t[k] for k in ("te_over_rtol_total", "C", "total_converged", "band",
                                                                 "cls", "n_group")} for u, t in sorted(canc.items())}
    doc["d_conv_rows_all"] = {
        rt: {"n": sum(1 for t in rowtab.values() if t["rtol"] == rt),
             "total_converged_false": sum(1 for t in rowtab.values() if t["rtol"] == rt and t["total_converged"] is False),
             "te_infinite": sum(1 for t in rowtab.values() if t["rtol"] == rt and not t["te_finite"]),
             "te_over_rtol_total_gt_1": sum(1 for t in rowtab.values() if t["rtol"] == rt
                                            and t["te_over_rtol_total"] is not None and t["te_over_rtol_total"] > 1),
             "te_over_rtol_total": q([t["te_over_rtol_total"] for t in rowtab.values() if t["rtol"] == rt
                                      and t["te_over_rtol_total"] is not None]),
             "C_gt_10": sum(1 for t in rowtab.values() if t["rtol"] == rt and (t["C"] or 0) > 10),
             "C": q([t["C"] for t in rowtab.values() if t["rtol"] == rt and t["C"] is not None]),
             "scale_check_max": max((t["scale_check"] for t in rowtab.values() if t["rtol"] == rt
                                     and t["scale_check"] is not None), default=None)}
        for rt in ("1e-7", "1e-8")}
    # honesty of converged referenced calls too (the class "converged"), for D-conv's per-class honesty
    hon = collections.defaultdict(list)
    for n in refs:
        c = calls[n]
        w = worst_ratio(n)
        if w is None:
            continue
        cl = cls_of.get(n, "converged")
        hon[(c["rtol_s"], cl)].append(w)
    doc["d_conv_honesty_by_class"] = {"|".join(k): {"n": len(v), "n_honest": sum(1 for w in v if w <= 1),
                                                    "max_ratio": max(v)} for k, v in sorted(hon.items())}

    # ---------------- D-rtol ----------------
    pairs = []
    for u7, t7 in rowtab.items():
        if t7["rtol"] != "1e-7":
            continue
        u8 = "h-1e-8-" + t7["row"]
        t8 = rowtab.get(u8)
        if t8 is None:
            continue
        a7, a8, e7 = fx(t7["total"]), fx(t8["total"]), fx(t7["total_abserr"])
        if not (isinstance(a7, F) and isinstance(a8, F) and isinstance(e7, F)):
            continue
        d = abs(a7 - a8)
        pairs.append({"row": t7["row"], "band": t7["band"], "cls": t7["cls"],
                      "d_over_e7": None if e7 == 0 else float(d / e7),
                      "d_over_rtol7_total8": None if a8 == 0 else float(d / (RT["1e-7"] * abs(a8))),
                      "conv7": t7["total_converged"], "conv8": t8["total_converged"],
                      "e7_over_rtol_total7": t7["te_over_rtol_total"], "d_zero": d == 0,
                      "C7": t7["C"], "cancelling7": u7 in canc})
    doc["d_rtol_rows"] = {"n_pairs": len(pairs), "n_d_zero": sum(1 for p in pairs if p["d_zero"]),
                          "n_e7_zero": sum(1 for p in pairs if p["d_over_e7"] is None),
                          "d_over_e7": q([p["d_over_e7"] for p in pairs if p["d_over_e7"] is not None]),
                          "n_d_over_e7_gt_1": sum(1 for p in pairs if (p["d_over_e7"] or 0) > 1),
                          "d_over_rtol7_total8": q([p["d_over_rtol7_total8"] for p in pairs
                                                    if p["d_over_rtol7_total8"] is not None]),
                          "n_d_over_rtol7_total8_gt_1": sum(1 for p in pairs if (p["d_over_rtol7_total8"] or 0) > 1)}
    for key in ("band", "cls"):
        g = collections.defaultdict(list)
        for p in pairs:
            g[str(p[key])].append(p)
        doc["d_rtol_rows"]["by_" + key] = {k: {"n": len(v), "n_gt_1": sum(1 for p in v if (p["d_over_e7"] or 0) > 1),
                                               "d_over_e7": q([p["d_over_e7"] for p in v if p["d_over_e7"] is not None]),
                                               "n_rel_gt_1": sum(1 for p in v if (p["d_over_rtol7_total8"] or 0) > 1)}
                                           for k, v in sorted(g.items())}
    g = collections.defaultdict(list)
    for p in pairs:
        g[f"conv7={p['conv7']}|conv8={p['conv8']}"].append(p)
    doc["d_rtol_rows"]["by_convergence"] = {k: {"n": len(v), "n_gt_1": sum(1 for p in v if (p["d_over_e7"] or 0) > 1),
                                                "d_over_e7": q([p["d_over_e7"] for p in v if p["d_over_e7"] is not None])}
                                            for k, v in sorted(g.items())}
    doc["d_rtol_rows_gt_1"] = sorted((p for p in pairs if (p["d_over_e7"] or 0) > 1), key=lambda p: -p["d_over_e7"])
    # rows where 1e-7's declared error exceeds 1e-7 |total|
    r7 = [dict(t, unit=u) for u, t in rowtab.items() if t["rtol"] == "1e-7" and t["te_over_rtol_total"] is not None
          and t["te_over_rtol_total"] > 1]
    doc["d_rtol_rows_e7_over_rtol"] = {"n": len(r7), "of": sum(1 for t in rowtab.values() if t["rtol"] == "1e-7"),
                                       "cancelling": sum(1 for t in r7 if t["unit"] in canc),
                                       "total_converged_true": sum(1 for t in r7 if t["total_converged"]),
                                       "by_band": dict(collections.Counter(t["band"] for t in r7)),
                                       "te_over_rtol_total": q([t["te_over_rtol_total"] for t in r7]),
                                       "C": q([t["C"] for t in r7 if t["C"] is not None]),
                                       "units": sorted(t["unit"] for t in r7)}
    # referenced calls at both rtols
    both = []
    for n in sorted(refs):
        if "|" not in n or not n.startswith("h-1e-7-"):
            continue
        n8 = n.replace("h-1e-7-", "h-1e-8-", 1)
        if n8 not in refs:
            continue
        w7, w8 = worst_ratio(n), worst_ratio(n8)
        if w7 is None or w8 is None:
            continue
        c7, c8 = calls[n], calls[n8]
        both.append({"call7": n, "ratio7": w7, "ratio8": w8, "conv7": c7["converged"], "conv8": c8["converged"],
                     "abserr7_over_abserr8": float(fx(c7["abserr"]) / fx(c8["abserr"])),
                     "regions7": c7["num_regions"], "regions8": c8["num_regions"],
                     "dv_over_e7": float(abs(fx(c7["value"]) - fx(c8["value"])) / fx(c7["abserr"])),
                     "kind": c7["kind"], "band": rowsj[c7["row"]]["band"]})
    doc["d_rtol_referenced"] = {"n": len(both), "n_honest7": sum(1 for b in both if b["ratio7"] <= 1),
                                "n_honest8": sum(1 for b in both if b["ratio8"] <= 1),
                                "ratio7": q([b["ratio7"] for b in both]), "ratio8": q([b["ratio8"] for b in both]),
                                "ratio7_over_ratio8_gt_1": sum(1 for b in both if b["ratio7"] > b["ratio8"]),
                                "true_err7_over_true_err8": q([b["ratio7"] * float(b["abserr7_over_abserr8"]) / b["ratio8"]
                                                               for b in both if b["ratio8"] > 0]),
                                "calls": both}
    cost = {}
    for rt in ("1e-7", "1e-8"):
        cost[rt] = {"units": sum(1 for t in rowtab.values() if t["rtol"] == rt),
                    "regions_all": sum(t["regions"] for t in rowtab.values() if t["rtol"] == rt),
                    "regions_group": sum(t["regions_group"] for t in rowtab.values() if t["rtol"] == rt),
                    "census_unit_wall_s": sum(t["wall_s"] or 0 for t in rowtab.values() if t["rtol"] == rt),
                    "group_call_elapsed_s": sum(calls[n]["elapsed"] or 0 for n in calls
                                                if calls[n]["rtol_s"] == rt and calls[n]["kind"] == "group"),
                    "analytic_call_elapsed_s": sum(calls[n]["elapsed"] or 0 for n in calls
                                                   if calls[n]["rtol_s"] == rt and calls[n]["kind"] == "analytic")}
    doc["d_rtol_cost"] = cost
    (out / "analysis_d.json").write_text(json.dumps(doc, indent=1, default=str))
    (out / "rowtab_d.json").write_text(json.dumps(rowtab, default=str))
    (out / "rtol_pairs_d.json").write_text(json.dumps(pairs, default=str))
    for p in sorted(out.iterdir()):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
