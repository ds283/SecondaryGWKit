"""levin-phase-floor prompt 09 Part A: the remedy's rows that do not meet rtol |T| although F_need <= C_sum, and the rows
whose total does not converge after the remedy (section 2.3). New in 09, written after remedy_09.py had run. Read only
but for OUT_DIR.

Inputs: OUT_DIR/remedy_09.json, out/runs/a-run-base/units.jsonl (08's settings, equal to the census).
Per rtol and per group (F_need <= C_sum, > C_sum): n, meets after, by band; the reduction te_after / te_before against
the 1 / C_sum the divisor asks for (te_ratio * C_sum, 1 = te fell by exactly C_sum); te_after / (rtol |T_after|) on the
rows that fail; |T_after - T_before| / te_before. The rows whose total_converged is false after: their total_converged
before, their non-converged call count after, meets after.
Writes OUT_DIR/remedy_detail_09.json.
Usage: python -B remedy_detail_09.py OUT_DIR
"""

import collections
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import MEAS, header_09, sha256  # noqa: E402


def q(xs):
    xs = sorted(xs)
    if not xs:
        return None
    pick = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {"n": len(xs), "min": xs[0], "q25": pick(0.25), "median": pick(0.5), "q75": pick(0.75), "max": xs[-1]}


def main():
    out = Path(sys.argv[1])
    p_rem = out / "remedy_09.json"
    p_base = MEAS / "out/runs/a-run-base/units.jsonl"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: the remedy's failing and non-converged rows", [p_rem, p_base])
    rows = json.loads(p_rem.read_text())["rows"]
    want = {r["unit"] for r in rows}
    conv0 = {}
    for l in open(p_base):
        r = json.loads(l)
        if r["unit"] in want:
            D = r["data"]
            conv0[r["unit"]] = D["result"]["total_converged"]
    groups = {}
    for rt in ("1e-7", "1e-8"):
        for g, sel in (("F_need_le_C_sum", False), ("F_need_gt_C_sum", True)):
            R = [r for r in rows if r["rtol"] == rt and r["F_need_gt_C_sum"] == sel]
            fail = [r for r in R if not r["meets_after"]]
            ok = [r for r in R if r["meets_after"]]
            dT = lambda r: float(abs(F(float.fromhex(r["T_after"])) - F(float.fromhex(r["T_before"])))
                                 / F(float.fromhex(r["te_before"])))
            groups[f"{rt}|{g}"] = {
                "n": len(R), "meets_after": len(ok), "fail": len(fail),
                "by_band": {b: [sum(r["band"] == b for r in R), sum(r["band"] == b for r in ok)]
                            for b in sorted({r["band"] for r in R})},
                "te_ratio_times_C_sum_ok": q([r["te_ratio"] * r["C_sum"] for r in ok]),
                "te_ratio_times_C_sum_fail": q([r["te_ratio"] * r["C_sum"] for r in fail]),
                "te_after_over_rtolT_fail": q([r["te_after_over_rtolT"] for r in fail]),
                "fail_te_unchanged": sum(r["te_ratio"] == 1.0 for r in fail),
                "fail_atol_share_gt_half": sum(r["atol_decided_share"] > 0.5 for r in fail),
                "fail_nq_share_gt_half": sum(r["nq_share"] > 0.5 for r in fail),
                "fail_not_converged_after": sum(not r["total_converged_after"] for r in fail),
                "fail_quad_message_after": sum(bool(r["quad_messages_after"]) for r in fail),
                "dT_over_te_before": q([dT(r) for r in R]),
                "dT_over_te_before_gt_1": sum(dT(r) > 1 for r in R),
            }
    nc = [{"unit": r["unit"], "band": r["band"], "F_need_gt_C_sum": r["F_need_gt_C_sum"],
           "total_converged_before": conv0.get(r["unit"]), "calls_not_converged_after": r["calls_not_converged_after"],
           "meets_after": r["meets_after"]} for r in rows if not r["total_converged_after"]]
    doc = {"header": hdr, "groups": groups, "not_converged_after": nc}
    p = out / "remedy_detail_09.json"
    p.write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(json.dumps(groups, indent=1))
    print(json.dumps(nc))
    print(sha256(p), p.stat().st_size, p.name)


if __name__ == "__main__":
    main()
