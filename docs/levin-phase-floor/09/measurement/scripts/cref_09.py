"""levin-phase-floor prompt 09 Part A, C-ref (section 2.4; rules_09.md section 5): the C-ref rows' numeric_quad
sub-intervals scored against their references, at 1e-7 and 1e-8. New in 09. Read only but for OUT_DIR.

Inputs: state/selection_cref_09.json (the 49 D-rtol rows and the 49 control rows), out/runs/a-nq/units.jsonl (the F2
replay: per numeric_quad sub-interval the unscaled simple_quadrature value and abserr, the nine-point fingerprint, the
production quad's full_output record; on each C-ref row's 1e-7 unit R1 and R2), rows.json (z_response).
Per sub-interval: ref = R1's value; E_ref = max(R1's error, |R1 - R2|, R2's error); usable at a rtol iff
|R1 - R2| <= e (that rtol's declared abserr, unscaled); score |v - ref| / e (honest iff <= 1); which rtol's value is
nearer ref; quad's message at production settings (ier 1 = the maximum number of subdivisions). The 1e-8 unit's
sub-intervals are matched to the 1e-7 unit's by (a, b) and the fingerprint, all by hex. Per row: the row's numeric_quad
V (scaled) against s * sum ref, over the row's scaled abserr E.
Exact rationals for every difference. Writes OUT_DIR/cref_09.json.
Usage: python -B cref_09.py OUT_DIR
"""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import MEAS, ROWS_JSON, ROWS_JSON_SHA256, header_09, sha256  # noqa: E402

LIMIT_MSG = "maximum number of subdivisions"


def fh(h):
    return F(float.fromhex(h))


def fl(x):
    return float(x)


def main():
    out = Path(sys.argv[1])
    sel_p = MEAS / "state/selection_cref_09.json"
    nq_p = MEAS / "out/runs/a-nq/units.jsonl"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: C-ref", [sel_p, nq_p, ROWS_JSON])
    if hdr["inputs"][str(ROWS_JSON)] != ROWS_JSON_SHA256:
        raise SystemExit("rows.json differs")
    sel = json.loads(sel_p.read_text())
    rowsj = {r["name"]: r for r in json.loads(ROWS_JSON.read_text())["rows"]}
    groups = {"mover_R0": sel["movers_no_group"], "mover_group": sel["movers_group"],
              "control_R0": sel["control_no_group"], "control_group": sel["control_group"]}
    want = {r for v in groups.values() for r in v}
    rec = {}
    for line in open(nq_p):
        r = json.loads(line)
        if r["row"] in want:
            rec[(r["row"], r["rtol"])] = r
    rows_out = []
    n_unusable_rows = 0
    for g, names in groups.items():
        for name in names:
            r7, r8 = rec[(name, "1e-7")], rec[(name, "1e-8")]
            for r in (r7, r8):
                if not r["census_compare"]["equal"] or r["status"] != "done":
                    raise SystemExit(f"{r['unit']}: the replay is not equal to the census")
            if not r7["cref"]:
                raise SystemExit(f"{r7['unit']}: not replayed with references")
            s = F(1.0 + float(rowsj[name]["z_response"]))
            q7 = [q for q in r7["quad"] if q["numeric_quad"]]
            q8 = [q for q in r8["quad"] if q["numeric_quad"]]
            if not (len(q7) == len(r7["sq"]) and len(q8) == len(r8["sq"]) and len(r7["sq"]) == len(r8["sq"])):
                raise SystemExit(f"{name}: sub-interval counts differ")
            subs = []
            row_usable = True
            sum_ref = F(0)
            for i, (a7, a8) in enumerate(zip(r7["sq"], r8["sq"])):
                same = (a7["a"], a7["b"], a7["fingerprint"]) == (a8["a"], a8["b"], a8["fingerprint"])
                if not same:
                    raise SystemExit(f"{name} sub {i}: the 1e-8 integrand is not the 1e-7 one")
                R1, R2 = a7["R1"], a7["R2"]
                if "error" in R1 or "error" in R2:
                    subs.append({"i": i, "reference_error": True})
                    row_usable = False
                    continue
                ref, r2 = fh(R1["value"]), fh(R2["value"])
                d12 = abs(ref - r2)
                e_ref = max(fh(R1["err"]), d12, fh(R2["err"]))
                sum_ref += ref
                sub = {"i": i, "a": a7["a"], "b": a7["b"], "ref": fl(ref).hex(), "R1_err": R1["err"],
                       "R1_message": R1["message"], "R1_last": R1["last"], "R2_j_final": R2["j_final"],
                       "R2_err": R2["err"], "R1_minus_R2": fl(d12), "E_ref": fl(e_ref)}
                for rt, a_, q_ in (("1e-7", a7, q7[i]), ("1e-8", a8, q8[i])):
                    v, e = fh(a_["value"]), fh(a_["abserr"])
                    usable = d12 <= e
                    row_usable &= usable
                    if (fh(q_["value"]), fh(q_["abserr"])) != (v, e):
                        raise SystemExit(f"{name} {rt} sub {i}: quad record and simple_quadrature differ")
                    sub[rt] = {"v": a_["value"], "e": a_["abserr"], "usable": usable,
                               "err_over_e": fl(abs(v - ref) / e) if e else None,
                               "honest": abs(v - ref) <= e, "E_ref_over_e": fl(e_ref / e) if e else None,
                               "quad_message": q_["message"], "quad_limit_reached": bool(q_["message"] and LIMIT_MSG in q_["message"]),
                               "quad_last": q_["last"], "quad_neval": q_["neval"]}
                d7 = abs(fh(a7["value"]) - ref)
                d8 = abs(fh(a8["value"]) - ref)
                sub["nearer"] = "1e-7" if d7 < d8 else ("1e-8" if d8 < d7 else "tie")
                subs.append(sub)
            n_unusable_rows += not row_usable
            row = {"row": name, "group": g, "s": fl(s).hex(), "band": rowsj[name]["band"], "n_sub": len(subs),
                   "usable": row_usable, "subs": subs}
            T_ref = s * sum_ref
            for rt, r in (("1e-7", r7), ("1e-8", r8)):
                V = fh(r["numeric_quad"])
                E = sum((fh(x["abserr"]) for x in r["nq"]), F(0))
                row[rt] = {"V": r["numeric_quad"], "E_sum_scaled": fl(E), "err_over_E": fl(abs(V - T_ref) / E) if E else None,
                           "honest": abs(V - T_ref) <= E,
                           "any_quad_limit": any(sb.get(rt, {}).get("quad_limit_reached") for sb in subs)}
            dV7 = abs(fh(r7["numeric_quad"]) - T_ref)
            dV8 = abs(fh(r8["numeric_quad"]) - T_ref)
            row["nearer"] = "1e-7" if dV7 < dV8 else ("1e-8" if dV8 < dV7 else "tie")
            row["T_ref_scaled"] = fl(T_ref).hex()
            rows_out.append(row)
    summ = {}
    for g in groups:
        rs = [r for r in rows_out if r["group"] == g]
        us = [r for r in rs if r["usable"]]
        summ[g] = {"rows": len(rs), "usable": len(us),
                   **{f"honest_{rt}": sum(r[rt]["honest"] for r in us) for rt in ("1e-7", "1e-8")},
                   **{f"quad_limit_{rt}": sum(r[rt]["any_quad_limit"] for r in rs) for rt in ("1e-7", "1e-8")},
                   "nearer_1e-7": sum(r["nearer"] == "1e-7" for r in us),
                   "nearer_1e-8": sum(r["nearer"] == "1e-8" for r in us),
                   "tie": sum(r["nearer"] == "tie" for r in us)}
    doc = {"header": hdr, "n_rows": len(rows_out), "n_unusable_rows": n_unusable_rows,
           "stop": n_unusable_rows > 3, "summary": summ, "rows": rows_out}
    (out / "cref_09.json").write_text(json.dumps(doc, indent=1))
    print(f"rows {len(rows_out)}; unusable {n_unusable_rows}; stop {n_unusable_rows > 3}")
    for g, v in summ.items():
        print(f"  {g}: {v}")
    p = out / "cref_09.json"
    print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
