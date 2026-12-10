"""levin-phase-floor prompt 09 Part A, A-rec (section 2.1; rules_09.md section 2): the candidates' consequences at record
level, every unit of 08's census. New in 09. Read only but for OUT_DIR.

Inputs: Part D's index (calls.jsonl: group and analytic calls; rows.jsonl: the row results), Part D's rows classes
(rows_atol_d_all.json), rows.json (z_response), the census scan (state/census_scan_09.jsonl: which units have
numeric_quad sub-intervals) and the F2 replay (out/runs/a-nq/units.jsonl: each numeric_quad sub-interval's atol as
passed, and its unscaled value and abserr; every replay there equal to the census by hex, checked here again).
Exact rationals throughout. Writes OUT_DIR/arec_units_09.jsonl (one line per unit) and OUT_DIR/arec_09.json (the
tallies).
Usage: python -B arec_09.py OUT_DIR
"""

import collections
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import FF, INDEX_SHA256, MEAS, ROWS_JSON, ROWS_JSON_SHA256, header_09, sha256  # noqa: E402

BANDS = [("B1", 1e1), ("B2", 1e3), ("B3", 1e5), ("B4", 1e8), ("B5", 1e10), ("B6", 1e12), ("B7", float("inf"))]
CANDS = ("b", "c", "cp")


def band(s):
    for name, hi in BANDS:
        if s < hi:
            return name


def fh(h):
    return F(float.fromhex(h))


def req(kind, cand, a, r, v, s):
    """The call's request under the candidate (rules section 2), in the call's own units."""
    base = max(a, r * abs(v))
    if kind == "analytic" or cand == "a":
        return base
    if cand == "b":
        return max(a / s, r * abs(v))
    if cand == "c":
        if kind == "group":
            return r * abs(v) if v != 0 else a
        return base
    if cand == "cp":
        return r * abs(v) if v != 0 else a
    raise ValueError(cand)


def q(vals, ps=(0.0, 0.5, 0.9, 0.99, 1.0)):
    v = sorted(float(x) for x in vals)
    if not v:
        return None
    return {str(p): v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] for p in ps}


def main():
    out = Path(sys.argv[1])
    idx = FF / "state/index"
    inputs = [idx / "calls.jsonl", idx / "rows.jsonl", FF / "out/analysis/rows_atol_d_all.json", ROWS_JSON,
              MEAS / "state/census_scan_09.jsonl", MEAS / "out/runs/a-nq/units.jsonl"]
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: A-rec", inputs)
    for n in ("calls.jsonl", "rows.jsonl"):
        if hdr["inputs"][str(idx / n)] != INDEX_SHA256[n]:
            raise SystemExit(f"{n} SHA-256 differs")
    if hdr["inputs"][str(ROWS_JSON)] != ROWS_JSON_SHA256:
        raise SystemExit("rows.json differs")
    rowsj = {r["name"]: r for r in json.loads(ROWS_JSON.read_text())["rows"]}
    cls = json.loads((FF / "out/analysis/rows_atol_d_all.json").read_text())
    scan = {}
    for l in open(MEAS / "state/census_scan_09.jsonl"):
        r = json.loads(l)
        scan[r["unit"]] = r
    nq = {}
    for l in open(MEAS / "out/runs/a-nq/units.jsonl"):
        r = json.loads(l)
        if not r["census_compare"]["equal"]:
            raise SystemExit(f"{r['unit']}: the F2 replay does not equal the census")
        if len(r["nq"]) != len(r["sq"]):
            raise SystemExit(f"{r['unit']}: nq and sq records differ in number")
        nq[r["unit"]] = [{"a": fh(n_["atol"]), "r": fh(n_["rtol"]), "v": fh(q_["value"]), "e": fh(q_["abserr"]),
                          "V": fh(n_["value"]), "E": fh(n_["abserr"])} for n_, q_ in zip(r["nq"], r["sq"])]
    for u, r in scan.items():
        if r["nq_subintervals"] and u not in nq:
            raise SystemExit(f"{u}: numeric_quad sub-interval(s) but no F2 replay")
    calls = collections.defaultdict(list)
    for l in open(idx / "calls.jsonl"):
        c = json.loads(l)
        calls[c["unit"]].append(c)
    T = collections.Counter()
    vecs = collections.defaultdict(list)
    fo = open(out / "arec_units_09.jsonl", "w")
    n_units = 0
    for l in open(idx / "rows.jsonl"):
        R = json.loads(l)
        u, rt = R["unit"], R["rtol_s"]
        row = rowsj[R["row"]]
        s_f = 1.0 + float(row["z_response"])
        s = F(s_f)
        b = band(s_f)
        res = R["result"]
        tot, te = fh(res["total"]), fh(res["total_abserr"])
        rr = F(float(rt))
        items = []
        for c in calls.get(u, []):
            items.append((c["kind"], fh(c["atol"]), fh(c["rtol"]), fh(c["value"]), fh(c["abserr"])))
        for x in nq.get(u, []):
            items.append(("numeric_quad", x["a"], x["r"], x["v"], x["e"]))
        moved = dict.fromkeys(CANDS, False)
        refine = dict.fromkeys(CANDS, False)
        sum_share = F(0)
        sum_share_nq = F(0)
        for kind, a, r, v, e in items:
            if kind != "analytic":
                sum_share += a
                if kind == "numeric_quad":
                    sum_share_nq += a
            ra = req(kind, "a", a, r, v, s)
            T[(rt, b, kind, "n")] += 1
            T[(rt, b, kind, "atol_larger_a")] += a > r * abs(v)
            T[(rt, b, kind, "meets_a")] += e <= ra
            for X in CANDS:
                rx = req(kind, X, a, r, v, s)
                ch = rx != ra
                ok = e <= rx
                T[(rt, b, kind, f"changes_{X}")] += ch
                T[(rt, b, kind, f"refine_{X}")] += ch and not ok
                if ch:
                    moved[X] = True
                    if not ok:
                        refine[X] = True
                        vecs[(rt, b, kind, X)].append(e / rx)
        A = {"a": s * sum_share, "b": sum_share, "c": s * sum_share_nq}
        rv = rr * abs(tot)
        rec = {"unit": u, "rtol": rt, "row": R["row"], "band": b, "census_band": row["band"], "s": s_f.hex(),
               "class": cls[u]["class"], "n_group": R["n_group"], "n_analytic": R["n_analytic"],
               "n_nq": len(nq.get(u, [])), "total": res["total"], "te": res["total_abserr"],
               "total_converged": res["total_converged"],
               "A_row": {k: float(v).hex() for k, v in A.items()}, "sum_share_over_atol": float(sum_share / F(1e-32)),
               "moved": moved, "refine": refine,
               "te_le_rtolT": te <= rv, **{f"F3_{k}": te <= max(A[k], rv) for k in A}}
        fo.write(json.dumps(rec) + "\n")
        n_units += 1
        T[(rt, b, "rows", "n")] += 1
        for X in CANDS:
            T[(rt, b, "rows", f"moved_{X}")] += moved[X]
            T[(rt, b, "rows", f"refine_{X}")] += refine[X]
        # (a): the row bound against total_abserr and rtol |T|
        if te <= rv:
            T[(rt, b, "rows_a", "te<=rtolT")] += 1
        elif te <= A["a"]:
            T[(rt, b, "rows_a", "rtolT<te<=A_a")] += 1
        else:
            T[(rt, b, "rows_a", "te>both")] += 1
        if A["a"] > 0:
            vecs[(rt, b, "rows_a", "te_over_A_a")].append(te / A["a"])
        if rv > 0:
            vecs[(rt, b, "rows_a", "te_over_rtolT")].append(te / rv)
        T[(rt, b, "rows_a", "census_band:" + row["band"])] += 1
    fo.close()
    tal = collections.defaultdict(dict)
    for (rt, b, kind, k), v in sorted(T.items()):
        tal[f"{rt}|{b}|{kind}"][k] = v
    qs = {f"{rt}|{b}|{kind}|{X}": q(v) for (rt, b, kind, X), v in sorted(vecs.items())}
    doc = {"header": hdr, "n_units": n_units, "bands": BANDS[:-1] + [("B7", "inf")], "tallies": tal, "quantiles": qs}
    (out / "arec_09.json").write_text(json.dumps(doc, indent=1))
    print(f"units {n_units}")
    for p in (out / "arec_09.json", out / "arec_units_09.jsonl"):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
