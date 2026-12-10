"""levin-phase-floor prompt 09 Part A, A-run's tables (section 2.2; rules_09.md sections 3 and 4): the sample at 08's
settings (base), under (b) and under (c), per call and per row, cost, the row flags, and references. New in 09. Read
only but for OUT_DIR.

Inputs: out/runs/a-run-{base,b,c}/units.jsonl (run_units_d.py records with 09's v09), out/compare_a-run-base.json (every
base unit equal to the census), A-rec's per-unit file (band, class), Part D's index calls.jsonl (to check that each base
call is the census call of that index) and refs_d.json.
- Calls are matched by index across the three runs: the Levin calls (data.calls, per group, unscaled; data.other_calls,
  the analytic calls) and the numeric_quad sub-intervals (v09 calls of kind numeric_quad, in order, scaled).
- Row flags under each run: F1 = total_converged; F2 = F1 and no numeric_quad quad message (v09 quad records);
  F3 = te <= max(A_row, r|T|) with A_row = s * sum of the atol as passed (v09 calls of kind group and numeric_quad) -
  the run's own candidate; F4 = F1 and F2 and F3.
- References: every call with a refs_d.json entry carrying a value, |v - ref| / abserr at base, b and c (the first
  value-bearing entry, in the file's order: choice; every value-bearing entry is reported).
Exact rationals for every comparison. Writes OUT_DIR/arun_09.json and OUT_DIR/arun_calls_09.jsonl.
Usage: python -B arun_09.py OUT_DIR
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

RUNS = ("base", "b", "c")
LIMIT_MSG = "maximum number of subdivisions"


def fh(h):
    return F(float.fromhex(h))


def q(vals, ps=(0.0, 0.1, 0.5, 0.9, 0.99, 1.0)):
    v = sorted(float(x) for x in vals)
    if not v:
        return None
    return {str(p): v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] for p in ps}


def load(run):
    d = {}
    for l in open(MEAS / f"out/runs/a-run-{run}/units.jsonl"):
        r = json.loads(l)
        d[r["unit"]] = r["data"]
    return d


def call_list(D):
    """(key, kind, value, abserr, converged, regions, max_depth, elapsed) per call; Levin calls unscaled."""
    out = []
    for kind, lst in (("group", D.get("calls") or []), ("analytic", D.get("other_calls") or [])):
        for c in lst:
            k = "analytic" if c.get("regime") is None and kind == "analytic" else "group"
            out.append({"key": f"{k}|{c['index']}", "kind": k, "v": c["value"]["hex"], "e": c["abserr"]["hex"],
                        "converged": c["converged"], "regions": c.get("num_regions"), "max_depth": c.get("max_depth"),
                        "elapsed": c.get("elapsed")})
    v9 = D.get("v09") or {"calls": [], "quad": []}
    nq = [c for c in v9["calls"] if c["kind"] == "numeric_quad"]
    qq = [c for c in v9["quad"] if c["numeric_quad"]]
    for i, c in enumerate(nq):
        msg = qq[i]["message"] if i < len(qq) else None
        out.append({"key": f"numeric_quad|{i}", "kind": "numeric_quad", "v": c["value"]["hex"], "e": c["abserr"]["hex"],
                    "converged": msg is None, "regions": qq[i]["last"] if i < len(qq) else None, "max_depth": None,
                    "elapsed": None, "message": msg})
    return out


def row_flags(D, rt):
    res = D["result"]
    if res is None or D["status"] != "done":
        return None
    T, te = fh(res["total"]["hex"]), fh(res["total_abserr"]["hex"])
    v9 = D["v09"]
    s_set = {c["s"]["hex"] for c in v9["calls"]}
    if len(s_set) > 1:
        raise SystemExit(f"{D['unit']}: more than one s")
    s = fh(next(iter(s_set))) if s_set else None
    A = (s * sum((fh(c["atol"]["hex"]) for c in v9["calls"] if c["kind"] in ("group", "numeric_quad")), F(0))
         if s is not None else F(0))
    rv = F(float(rt)) * abs(T)
    F1 = bool(res["total_converged"])
    F2 = F1 and all(c["message"] is None for c in v9["quad"] if c["numeric_quad"])
    F3 = te <= max(A, rv)
    return {"total": res["total"]["hex"], "te": res["total_abserr"]["hex"], "A_row": float(A).hex(),
            "te_le_rtolT": te <= rv, "F1": F1, "F2": F2, "F3": F3, "F4": F1 and F2 and F3}


def main():
    out = Path(sys.argv[1])
    idx = FF / "state/index"
    p_cmp = MEAS / "out/compare_a-run-base.json"
    p_arec = MEAS / "out/analysis/arec_units_09.jsonl"
    p_refs = FF / "state/refs_d.json"
    p_sample = MEAS / "state/sample_arun_09.json"
    inputs = [*(MEAS / f"out/runs/a-run-{r}/units.jsonl" for r in RUNS), p_cmp, p_arec, idx / "calls.jsonl", p_refs,
              p_sample]
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: A-run's tables", inputs)
    if hdr["inputs"][str(idx / "calls.jsonl")] != INDEX_SHA256["calls.jsonl"]:
        raise SystemExit("calls.jsonl SHA-256 differs")
    cmp_doc = json.loads(p_cmp.read_text())
    runs = {r: load(r) for r in RUNS}
    sample = [u["unit"] for u in json.loads(p_sample.read_text())["units"]]
    if set(runs["base"]) != set(sample):
        raise SystemExit("the base run does not hold the sample")
    arec = {}
    for l in open(p_arec):
        r = json.loads(l)
        if r["unit"] in runs["base"]:
            arec[r["unit"]] = r
    census_calls = {}
    for l in open(idx / "calls.jsonl"):
        c = json.loads(l)
        if c["unit"] in arec:
            census_calls[f"{c['unit']}|{c['kind']}|{c['index']}"] = c
    refs = json.loads(p_refs.read_text())["refs"]
    T = collections.Counter()
    V = collections.defaultdict(list)
    cost = collections.defaultdict(lambda: collections.defaultdict(float))
    over = collections.defaultdict(list)
    ref_rows = []
    fo = open(out / "arun_calls_09.jsonl", "w")
    for u in sample:
        A = arec[u]
        rt, b, k = A["rtol"], A["band"], A["class"]
        Ds = {r: runs[r].get(u) for r in RUNS}
        for r, D in Ds.items():
            if D is None:
                T[(r, rt, b, "unit_missing")] += 1
                continue
            T[(r, rt, b, f"status:{D['status']}")] += 1
            cost[r][f"{rt}|{b}|wall_s"] += D.get("wall_s") or 0.0
            cost[r][f"{rt}|all|wall_s"] += D.get("wall_s") or 0.0
            if (D.get("wall_s") or 0.0) > 300.0 or D["status"] == "over budget":
                over[r].append({"unit": u, "status": D["status"], "wall_s": D.get("wall_s")})
        base = Ds["base"]
        cl = {r: {c["key"]: c for c in call_list(D)} for r, D in Ds.items() if D is not None and D["status"] == "done"}
        if "base" not in cl:
            continue
        for key, c0 in cl["base"].items():
            if c0["kind"] != "numeric_quad":
                cc = census_calls.get(f"{u}|{key}")
                if cc is None or (cc["value"], cc["abserr"]) != (c0["v"], c0["e"]):
                    raise SystemExit(f"{u} {key}: the base call is not the census call of that index")
            line = {"unit": u, "rtol": rt, "band": b, "class": k, "key": key, "kind": c0["kind"], "base": c0}
            for X in ("b", "c"):
                cx = cl.get(X, {}).get(key)
                line[X] = cx
                if cx is None:
                    T[(X, rt, b, c0["kind"], "call_missing")] += 1
                    continue
                g = (X, rt, b, c0["kind"])
                T[g + ("n",)] += 1
                T[g + ("value_changed",)] += cx["v"] != c0["v"]
                T[g + ("abserr_changed",)] += cx["e"] != c0["e"]
                T[g + ("abserr_smaller",)] += fh(cx["e"]) < fh(c0["e"])
                T[g + ("conv_T_to_F",)] += bool(c0["converged"]) and not cx["converged"]
                T[g + ("conv_F_to_T",)] += (not c0["converged"]) and bool(cx["converged"])
                T[g + ("not_converged",)] += not cx["converged"]
                if c0["regions"] and cx["regions"] is not None:
                    T[g + ("regions_more",)] += cx["regions"] > c0["regions"]
                    V[g + ("regions_ratio",)].append(cx["regions"] / c0["regions"])
                if c0["max_depth"] is not None and cx["max_depth"] is not None:
                    T[g + ("depth_deeper",)] += cx["max_depth"] > c0["max_depth"]
                    V[g + ("max_depth_X",)].append(cx["max_depth"])
                if c0["elapsed"] is not None and cx["elapsed"] is not None:
                    cost[X][f"{rt}|{b}|{c0['kind']}|elapsed"] += cx["elapsed"]
                    cost["base_for_" + X][f"{rt}|{b}|{c0['kind']}|elapsed"] += c0["elapsed"]
            ents = [e for e in refs.get(f"{u}|{key}", []) if e["ref"] is not None]
            if ents:
                rv = F(Decimal(ents[0]["ref"]))
                sc = {}
                for r in RUNS:
                    cx = cl.get(r, {}).get(key)
                    if cx is not None:
                        e = fh(cx["e"])
                        sc[r] = float(abs(fh(cx["v"]) - rv) / e) if e else None
                line["ref"] = {"source": ents[0]["source"], "ref": ents[0]["ref"], "n_value_sources": len(ents),
                               "all_refs": [e["ref"] for e in ents], "err_over_abserr": sc}
                ref_rows.append({"unit": u, "key": key, "rtol": rt, "band": b, **line["ref"]})
                for r, x in sc.items():
                    T[(r, rt, "ref", c0["kind"], "n")] += 1
                    T[(r, rt, "ref", c0["kind"], "honest")] += x is not None and x <= 1.0
            fo.write(json.dumps(line) + "\n")
        flags = {r: row_flags(D, rt) for r, D in Ds.items() if D is not None}
        f0 = flags.get("base")
        for r, fl in flags.items():
            if fl is None:
                continue
            for key in ((r, rt, b), (r, rt, "class:" + k), (r, rt, "all")):
                T[key + ("rows",)] += 1
                for fn in ("F1", "F2", "F3", "F4"):
                    T[key + (f"{fn}_false",)] += not fl[fn]
                T[key + ("te_le_rtolT",)] += fl["te_le_rtolT"]
                if r != "base" and f0 is not None:
                    T[key + ("total_changed",)] += fl["total"] != f0["total"]
                    T[key + ("te_changed",)] += fl["te"] != f0["te"]
                    T[key + ("te_smaller",)] += fh(fl["te"]) < fh(f0["te"])
                    for fn in ("F1", "F2", "F3", "F4"):
                        T[key + (f"{fn}_flipped_T_to_F",)] += f0[fn] and not fl[fn]
                        T[key + (f"{fn}_flipped_F_to_T",)] += (not f0[fn]) and fl[fn]
    fo.close()
    tal = collections.defaultdict(dict)
    for key, v in sorted(T.items(), key=lambda kv: tuple(map(str, kv[0]))):
        tal["|".join(map(str, key[:-1]))][key[-1]] = v
    doc = {"header": hdr, "compare_base": {k: cmp_doc.get(k) for k in ("n_units", "n_equal", "all_equal") if k in cmp_doc},
           "n_sample": len(sample), "tallies": tal,
           "quantiles": {"|".join(map(str, k)): q(v) for k, v in sorted(V.items(), key=lambda kv: tuple(map(str, kv[0])))},
           "cost": {r: dict(v) for r, v in cost.items()}, "over_budget_or_300s": over, "refs": ref_rows}
    (out / "arun_09.json").write_text(json.dumps(doc, indent=1))
    for r in RUNS:
        print(r, {k: v for k, v in tal.items() if k.endswith("|all") and k.startswith(r + "|")})
    for p in (out / "arun_09.json", out / "arun_calls_09.jsonl"):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
