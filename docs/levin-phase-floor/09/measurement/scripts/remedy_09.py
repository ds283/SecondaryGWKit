"""levin-phase-floor prompt 09 Part A: the cancelling rows' remedy, tabulated (section 2.3; the divisor C_sum and the
separate table decided by the user, state/remedy_decision_09.txt). New in 09. Read only but for OUT_DIR.

Inputs: out/runs/a-remedy/units.jsonl (the R3a units at rtol / C_sum, 08's atol), out/runs/a-run-base/units.jsonl (the
same units at 08's settings, equal to the census), A-rec's per-unit file, Part D's calls.jsonl and rows_atol_d_all.json,
the F2 replay (out/runs/a-nq/units.jsonl), state/remedy_div_09.json.
Per R3a unit, in stored units: T, te before (census) and after (remedy); meets iff te <= rtol |T| (the row's own rtol, not
the divided one); F_need = te / (rtol |T|) before; C_sum; cost (wall_s, sum of call elapsed) before and after; every call's
converged after. The error's make-up before: the atol-decided share = the part of te from calls whose request is
decided by atol (a_i > r |v_i|), each call's part being s * e_i (group calls and numeric_quad sub-intervals), over te;
numeric_quad's share = numeric_quad's scaled abserr over te. The separate table: the rows with F_need > C_sum, where the
prompt's "C_sum bounds it" is false.
Exact rationals. Writes OUT_DIR/remedy_09.json.
Usage: python -B remedy_09.py OUT_DIR
"""

import collections
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import FF, INDEX_SHA256, MEAS, header_09, sha256  # noqa: E402


def fh(h):
    return F(float.fromhex(h))


def load(p):
    d = {}
    for l in open(p):
        r = json.loads(l)
        d[r["unit"]] = r["data"]
    return d


def main():
    out = Path(sys.argv[1])
    idx = FF / "state/index"
    p_rem = MEAS / "out/runs/a-remedy/units.jsonl"
    p_base = MEAS / "out/runs/a-run-base/units.jsonl"
    p_arec = MEAS / "out/analysis/arec_units_09.jsonl"
    p_cls = FF / "out/analysis/rows_atol_d_all.json"
    p_nq = MEAS / "out/runs/a-nq/units.jsonl"
    p_div = MEAS / "state/remedy_div_09.json"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: the cancelling rows' remedy",
                    [p_rem, p_base, p_arec, idx / "calls.jsonl", p_cls, p_nq, p_div])
    if hdr["inputs"][str(idx / "calls.jsonl")] != INDEX_SHA256["calls.jsonl"]:
        raise SystemExit("calls.jsonl SHA-256 differs")
    rem, base = load(p_rem), load(p_base)
    div = json.loads(p_div.read_text())["rtol_div"]
    cls = json.loads(p_cls.read_text())
    units = [u for u, v in cls.items() if v["class"] == "R3a"]
    arec = {}
    for l in open(p_arec):
        r = json.loads(l)
        if r["unit"] in cls and cls[r["unit"]]["class"] == "R3a":
            arec[r["unit"]] = r
    gcalls = collections.defaultdict(list)
    for l in open(idx / "calls.jsonl"):
        c = json.loads(l)
        if c["kind"] == "group" and c["unit"] in arec:
            gcalls[c["unit"]].append(c)
    nq = {}
    for l in open(p_nq):
        r = json.loads(l)
        if r["unit"] in arec:
            nq[r["unit"]] = r
    rows = []
    T_ = collections.Counter()
    for u in units:
        A = arec[u]
        rt = A["rtol"]
        r = F(float(rt))
        s = fh(A["s"])
        T0, te0 = fh(A["total"]), fh(A["te"])
        csum = cls[u]["C_sum"]
        uid = "g-" + u.split("-", 1)[1]
        if float(div[uid]) != float(csum):
            raise SystemExit(f"{u}: divisor is not C_sum")
        atol_dec = F(0)
        for c in gcalls.get(u, []):
            if fh(c["atol"]) > fh(c["rtol"]) * abs(fh(c["value"])):
                atol_dec += s * fh(c["abserr"])
        nq_e = F(0)
        if u in nq:
            for sq in nq[u]["sq"]:
                e = fh(sq["abserr"])
                nq_e += s * e
                if fh(sq["atol"]) > fh(sq["rtol"]) * abs(fh(sq["value"])):
                    atol_dec += s * e
        F_need = te0 / (r * abs(T0))
        row = {"unit": u, "row": A["row"], "rtol": rt, "band": A["band"], "C_sum": csum, "F_need": float(F_need),
               "F_need_gt_C_sum": F_need > F(csum), "atol_decided_share": float(atol_dec / te0),
               "nq_share": float(nq_e / te0), "T_before": A["total"], "te_before": A["te"],
               "meets_before": te0 <= r * abs(T0)}
        b = base.get(u)
        row["wall_before"] = b.get("wall_s") if b else None
        row["elapsed_before"] = sum(c.get("elapsed") or 0.0 for c in (b.get("calls") or []) + (b.get("other_calls") or [])) if b else None
        D = rem.get(u)
        if D is None or D["status"] != "done" or D["result"] is None:
            row["status_after"] = None if D is None else D["status"]
        else:
            T1, te1 = fh(D["result"]["total"]["hex"]), fh(D["result"]["total_abserr"]["hex"])
            row.update(status_after="done", T_after=D["result"]["total"]["hex"], te_after=D["result"]["total_abserr"]["hex"],
                       meets_after=te1 <= r * abs(T1), te_after_over_rtolT=float(te1 / (r * abs(T1))),
                       te_ratio=float(te1 / te0), total_converged_after=D["result"]["total_converged"],
                       calls_not_converged_after=sum(not c["converged"] for c in D.get("calls") or []),
                       wall_after=D.get("wall_s"),
                       elapsed_after=sum(c.get("elapsed") or 0.0 for c in (D.get("calls") or []) + (D.get("other_calls") or [])),
                       quad_messages_after=[q["message"] for q in D["v09"]["quad"] if q["numeric_quad"] and q["message"]])
        rows.append(row)
        for key in ((rt, "all"), (rt, "F_need_gt_C_sum" if row["F_need_gt_C_sum"] else "F_need_le_C_sum")):
            T_[key + ("n",)] += 1
            T_[key + ("meets_before",)] += row["meets_before"]
            T_[key + ("done_after",)] += row.get("status_after") == "done"
            T_[key + ("meets_after",)] += bool(row.get("meets_after"))
            T_[key + ("total_converged_after",)] += bool(row.get("total_converged_after"))
            T_[key + ("wall_before",)] += row["wall_before"] or 0.0
            T_[key + ("wall_after",)] += row.get("wall_after") or 0.0
    tal = collections.defaultdict(dict)
    for key, v in sorted(T_.items()):
        tal["|".join(key[:2])][key[2]] = v
    sep = [r for r in rows if r["F_need_gt_C_sum"]]
    doc = {"header": hdr, "tallies": tal, "separate_table": sep, "rows": rows,
           "premise": {"text": "C_sum bounds the factor (prompt 09 section 2.3)",
                       "false_on": {rt: sum(r["rtol"] == rt for r in sep) for rt in ("1e-7", "1e-8")}}}
    (out / "remedy_09.json").write_text(json.dumps(doc, indent=1))
    for k, v in tal.items():
        print(k, v)
    p = out / "remedy_09.json"
    print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
