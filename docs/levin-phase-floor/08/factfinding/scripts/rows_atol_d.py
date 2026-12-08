"""levin-phase-floor prompt 08 Part D: D-conv's rows, decomposed (an addition to state/rules_d.md section 3, recorded as
a deviation). New in Part D. Read only but for OUT_JSON.

QuadSourceIntegral gives each call a share of the row's atol in the integral's own units, and scales the calls' values
and abserrs by s = 1 + z_response afterwards (compute_QuadSource_integral, phase_group_Levin_integral,
numeric_quad_integral). So a row whose calls each meet max(atol_i, rtol |v_i|) holds total_abserr to at most
s * sum_i atol_i + rtol * sum_i s |v_i| (plus numeric_quad's own error), not to rtol |total|. Per row (exact Fractions):
s = WKB_Levin / sum_i v_i over its group calls; A_s = s * sum_i atol_i over its group calls (the row's Levin calls'
absolute shares, scaled); and, beside it, the row's atol taken as 1e-32 (A3 v2's) scaled, s * 1e-32. Each row is put in
the first class that holds:
  R1  total_abserr <= rtol |total|                             (meets rtol against its own total)
  R2  total_abserr <= max(A_s, rtol |total|)                   (meets it only through the scaled atol shares)
  R3  every group call meets its own request, and not R1/R2    (the shares do not add up: cancellation)
  R4  some group call over its request, and not R1/R2
Rows with no group call are R0 (numeric_quad only), reported apart. For each row also: C_sum = sum of |parts| over
|total| (parts: each group call's s*v_i, and numeric_quad), and nq_share = (total_abserr - s * sum_i abserr_i) /
total_abserr, numeric_quad's own error; R3 is split R3a (C_sum >= 2: the parts cancel) and R3b (C_sum < 2: no
cancellation; the sum of the calls' requests exceeds their max, or numeric_quad's error).
Usage: python -B rows_atol_d.py OUT_JSON
"""

import collections
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, header_d, sha256  # noqa: E402

RT = {"1e-7": F(1e-7), "1e-8": F(1e-8)}
ATOL_ROW = F(1e-32)


def fx(h):
    return F(float.fromhex(h))


def q(vals, ps=(0.0, 0.5, 0.9, 0.99, 1.0)):
    v = sorted(float(x) for x in vals)
    if not v:
        return None
    return {str(p): v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] for p in ps}


def main():
    out_p = Path(sys.argv[1])
    inputs = [FF / "state/index/calls.jsonl", FF / "state/index/rows.jsonl", FF / "state/rows.json"]
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: D-conv's rows decomposed by the scaled atol shares", inputs)
    rowsj = {r["name"]: r for r in json.loads((FF / "state/rows.json").read_text())["rows"]}
    g = collections.defaultdict(list)
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        if c["kind"] == "group":
            g[c["unit"]].append(c)
    res = {}
    for l in open(FF / "state/index/rows.jsonl"):
        r = json.loads(l)
        u, rt = r["unit"], r["rtol_s"]
        R = r["result"]
        tot, te, wl = fx(R["total"]), fx(R["total_abserr"]), fx(R["WKB_Levin"])
        cs = g.get(u, [])
        rv = RT[rt] * abs(tot)
        ent = {"rtol": rt, "row": r["row"], "band": rowsj[r["row"]]["band"], "cls": rowsj[r["row"]]["cls"],
               "total_converged": R["total_converged"], "n_group": len(cs)}
        if not cs:
            ent["class"] = "R0"
            ent["te_over_rtol_total"] = None if rv == 0 else float(te / rv)
            res[u] = ent
            continue
        sv = sum((fx(c["value"]) for c in cs), F(0))
        s = wl / sv if sv != 0 else None
        sa = sum((fx(c["atol"]) for c in cs), F(0))
        meet = all(fx(c["abserr"]) <= max(fx(c["atol"]), fx(c["rtol"]) * abs(fx(c["value"]))) for c in cs)
        meet_rtol_alone = all(fx(c["abserr"]) <= fx(c["rtol"]) * abs(fx(c["value"])) for c in cs)
        A = None if s is None else s * sa
        if te <= rv:
            cl = "R1"
        elif A is not None and te <= A:
            cl = "R2"
        elif meet:
            cl = "R3"
        else:
            cl = "R4"
        parts = [abs(fx(c["value"]) * s) for c in cs] if s is not None else []
        if fx(R["numeric_quad"]) != 0:
            parts.append(abs(fx(R["numeric_quad"])))
        se = sum((fx(c["abserr"]) for c in cs), F(0))
        c_sum = None if tot == 0 or not parts else float(sum(parts, F(0)) / abs(tot))
        if cl == "R3":
            cl = "R3a" if c_sum is not None and c_sum >= 2 else "R3b"
        ent.update({"class": cl, "C_sum": c_sum,
                    "nq_share": None if te == 0 or s is None else float((te - s * se) / te), "te_over_rtol_total": None if rv == 0 else float(te / rv),
                    "te_over_A_s": None if not A else float(te / A),
                    "te_over_s_atol_row": None if s is None else float(te / (s * ATOL_ROW)),
                    "sum_atol_over_1e-32": float(sa / ATOL_ROW), "s": None if s is None else float(s),
                    "C": None if tot == 0 or not parts else float(max(parts) / abs(tot)),
                    "every_call_meets_request": meet, "every_call_meets_rtol_alone": meet_rtol_alone})
        res[u] = ent
    summ = {}
    for rt in ("1e-7", "1e-8"):
        es = [e for e in res.values() if e["rtol"] == rt]
        summ[rt] = {"n_rows": len(es), "by_class": dict(sorted(collections.Counter(e["class"] for e in es).items()))}
        for cl in ("R1", "R2", "R3a", "R3b", "R4"):
            ec = [e for e in es if e["class"] == cl]
            summ[rt][cl] = {"n": len(ec), "total_converged_false": sum(1 for e in ec if e["total_converged"] is False),
                            "te_over_rtol_total": q([e["te_over_rtol_total"] for e in ec if e["te_over_rtol_total"] is not None]),
                            "te_over_A_s": q([e["te_over_A_s"] for e in ec if e["te_over_A_s"] is not None]),
                            "C": q([e["C"] for e in ec if e["C"] is not None]),
                            "C_sum": q([e["C_sum"] for e in ec if e.get("C_sum") is not None]),
                            "nq_share": q([e["nq_share"] for e in ec if e.get("nq_share") is not None]),
                            "by_band": dict(collections.Counter(e["band"] for e in ec)),
                            "every_call_meets_rtol_alone": sum(1 for e in ec if e.get("every_call_meets_rtol_alone"))}
        summ[rt]["sum_atol_over_1e-32"] = q([e["sum_atol_over_1e-32"] for e in es if "sum_atol_over_1e-32" in e])
        summ[rt]["s"] = q([e["s"] for e in es if e.get("s")])
        r0 = [e for e in es if e["class"] == "R0"]
        summ[rt]["R0"] = {"n": len(r0), "te_over_rtol_total_gt_1": sum(1 for e in r0 if (e["te_over_rtol_total"] or 0) > 1)}
    out = {"header": hdr, "summary": summ,
           "R3a_rows": {u: e for u, e in sorted(res.items()) if e["class"] == "R3a"},
           "R4_rows": {u: e for u, e in sorted(res.items()) if e["class"] == "R4"}}
    out_p.write_text(json.dumps(out, indent=1))
    (out_p.parent / (out_p.stem + "_all.json")).write_text(json.dumps(res))
    print(json.dumps(summ, indent=1))
    print(f"wrote {out_p} {sha256(out_p)}")


if __name__ == "__main__":
    main()
