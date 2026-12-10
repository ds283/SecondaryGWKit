"""levin-phase-floor prompt 09 Part A, B-rec on the census (section 2.3; rules_09.md section 4): the row flags F1-F5
on every unit of 08's census, counted false by rtol, band and Part D's rows class; honesty on referenced rows; the
cancelling rows' F_need and C_sum. New in 09. Read only but for OUT_DIR.

Inputs: A-rec's per-unit file (out/analysis/arec_units_09.jsonl: band, class, A_row, F3), Part D's index (rows.jsonl:
total_converged = F1; calls.jsonl: the group calls, for references), the census scan (state/census_scan_09.jsonl: the
analytic flag, analytic_06h.h.converged), the F2 replay (out/runs/a-nq/units.jsonl: quad's message per numeric_quad
sub-interval), Part D's refs_d.json and rows_atol_d_all.json (C_sum), and C-ref (out/analysis/cref_09.json).
- F1 = total_converged; F2 = F1 and no numeric_quad sub-interval's quad returned a message; F3(X) from A-rec;
  F4(X) = F1 and F2 and F3(X); F5 = F1 and the analytic flag (where the row has one), counted where it differs from F1.
- A row is referenced iff every group call has a reference value in refs_d.json (the first entry carrying a value, in
  the file's order: choice) and its numeric_quad part is zero (no sub-interval) or the row is a usable C-ref row at
  this rtol. Its reference total, by linearity of the composition (total = numeric_quad + s * sum group values):
  T_ref = T - s * sum_i (v_i - ref_i) - (V_nq - s * sum ref_nq). Honest iff |T - T_ref| <= te.
Exact rationals. Writes OUT_DIR/brec_09.json and OUT_DIR/brec_units_09.jsonl.
Usage: python -B brec_09.py OUT_DIR
"""

import collections
import json
import sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import FF, INDEX_SHA256, MEAS, header_09, sha256  # noqa: E402

XS = ("a", "b", "c")


def fh(h):
    return F(float.fromhex(h))


def main():
    out = Path(sys.argv[1])
    idx = FF / "state/index"
    p_arec = MEAS / "out/analysis/arec_units_09.jsonl"
    p_nq = MEAS / "out/runs/a-nq/units.jsonl"
    p_scan = MEAS / "state/census_scan_09.jsonl"
    p_refs = FF / "state/refs_d.json"
    p_cls = FF / "out/analysis/rows_atol_d_all.json"
    p_cref = MEAS / "out/analysis/cref_09.json"
    inputs = [p_arec, idx / "rows.jsonl", idx / "calls.jsonl", p_scan, p_nq, p_refs, p_cls, p_cref]
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: B-rec on the census", inputs)
    for n in ("calls.jsonl", "rows.jsonl"):
        if hdr["inputs"][str(idx / n)] != INDEX_SHA256[n]:
            raise SystemExit(f"{n} SHA-256 differs")
    arec = {}
    for l in open(p_arec):
        r = json.loads(l)
        arec[r["unit"]] = r
    scan = {}
    for l in open(p_scan):
        r = json.loads(l)
        scan[r["unit"]] = r
    msgs = {}
    nqrec = {}
    for l in open(p_nq):
        r = json.loads(l)
        if not r["census_compare"]["equal"]:
            raise SystemExit(f"{r['unit']}: the F2 replay does not equal the census")
        msgs[r["unit"]] = [q["message"] for q in r["quad"] if q["numeric_quad"]]
        nqrec[r["unit"]] = r
    cls = json.loads(p_cls.read_text())
    refs = json.loads(p_refs.read_text())["refs"]
    cref = json.loads(p_cref.read_text())
    cref_rows = {r["row"]: r for r in cref["rows"]}
    gcalls = collections.defaultdict(list)
    for l in open(idx / "calls.jsonl"):
        c = json.loads(l)
        if c["kind"] == "group":
            gcalls[c["unit"]].append(c)
    T = collections.Counter()
    msg_text = collections.Counter()
    canc = []
    fo = open(out / "brec_units_09.jsonl", "w")
    for l in open(idx / "rows.jsonl"):
        R = json.loads(l)
        u, rt = R["unit"], R["rtol_s"]
        A = arec[u]
        res = R["result"]
        tot, te = fh(res["total"]), fh(res["total_abserr"])
        s = fh(A["s"])
        F1 = bool(res["total_converged"])
        ms = msgs.get(u, [])
        if scan[u]["nq_subintervals"] and len(ms) != len(scan[u]["nq_subintervals"]):
            raise SystemExit(f"{u}: quad records and sub-intervals differ in number")
        for m in ms:
            if m is not None:
                msg_text[(rt, m.split("\n")[0][:80])] += 1
        nq_ok = all(m is None for m in ms)
        F2 = F1 and nq_ok
        F3 = {x: A[f"F3_{x}"] for x in XS}
        F4 = {x: F1 and F2 and F3[x] for x in XS}
        an = scan[u].get("analytic_converged")
        F5 = F1 and (an if an is not None else True)
        # references
        referenced, dT = True, F(0)
        n_g = 0
        for c in gcalls.get(u, []):
            n_g += 1
            ents = [e for e in refs.get(f"{u}|group|{c['index']}", []) if e["ref"] is not None]
            if not ents:
                referenced = False
                break
            dT += s * (fh(c["value"]) - F(Decimal(ents[0]["ref"])))
        nq_ref = None
        if referenced and scan[u]["nq_subintervals"]:
            cr = cref_rows.get(R["row"])
            if cr is None or not cr["usable"]:
                referenced = False
            else:
                V = fh(nqrec[u]["numeric_quad"])
                Tr = fh(cr["T_ref_scaled"])
                dT += V - Tr
                nq_ref = True
        honest = None
        if referenced:
            honest = abs(dT) <= te
        b, k = A["band"], cls[u]["class"]
        rec = {"unit": u, "rtol": rt, "row": R["row"], "band": b, "class": k, "F1": F1, "F2": F2, "nq_ok": nq_ok,
               "quad_messages": [m for m in ms if m is not None], "F3": F3, "F4": F4, "analytic": an, "F5": F5,
               "referenced": referenced, "n_group_refs": n_g if referenced else None, "nq_ref": nq_ref,
               "honest": honest, "err_over_te": float(abs(dT) / te) if referenced and te else None}
        fo.write(json.dumps(rec) + "\n")
        flags = {"F1": F1, "F2": F2, **{f"F3{x}": F3[x] for x in XS}, **{f"F4{x}": F4[x] for x in XS}, "F5": F5}
        for key in ((rt, "band", b), (rt, "class", k), (rt, "all", "all")):
            T[key + ("n",)] += 1
            for fn, fv in flags.items():
                T[key + (f"{fn}_false",)] += not fv
                if referenced:
                    T[key + (f"{fn}_true_honest",)] += fv and honest
                    T[key + (f"{fn}_true_not_honest",)] += fv and not honest
                    T[key + (f"{fn}_false_honest",)] += (not fv) and honest
                    T[key + (f"{fn}_false_not_honest",)] += (not fv) and not honest
            T[key + ("F5_differs",)] += F5 != F1
            T[key + ("referenced",)] += referenced
            T[key + ("referenced_honest",)] += bool(referenced and honest)
        if k == "R3a":
            rv = F(float(rt)) * abs(tot)
            canc.append({"unit": u, "row": R["row"], "rtol": rt, "band": b, "C_sum": cls[u].get("C_sum"),
                         "F_need": float(te / rv) if rv else None, "te": res["total_abserr"], "total": res["total"],
                         "F1": F1, "F2": F2, "F3a": F3["a"]})
    fo.close()
    tal = collections.defaultdict(dict)
    for key, v in sorted(T.items(), key=lambda kv: tuple(map(str, kv[0]))):
        tal["|".join(key[:3])][key[3]] = v
    doc = {"header": hdr, "tallies": tal,
           "quad_messages": [{"rtol": rt, "message": m, "n": n} for (rt, m), n in sorted(msg_text.items())],
           "cancelling": canc}
    (out / "brec_09.json").write_text(json.dumps(doc, indent=1))
    for rt in ("1e-7", "1e-8"):
        print(rt, tal[f"{rt}|all|all"])
    for (rt, m), n in sorted(msg_text.items()):
        print(f"  {rt} {n}: {m}")
    for p in (out / "brec_09.json", out / "brec_units_09.jsonl"):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
