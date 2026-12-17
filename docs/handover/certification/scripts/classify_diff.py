"""handover prompt 24 Part B: classify a `--compare --json` report against predictions.md.
Usage: classify_diff.py REPORT.json NAME > out. Reads only the report. Volatile kinds (prompt §2.5): timing columns (name has 'time' or
'elapsed'), `label`, `parents_digest`, and `rho_reuse` (GkWKBIntegration's metadata keys rho_evals/rho_reused and stage_1_RHS_evaluations).
Inside classes (dependencies.md): TkWKBIntegration, GkWKBIntegration, GkSource, GkSourcePolicyData, QuadSourceIntegral, OneLoopIntegral and their tables.
Everything else is outside; IntegrationSolver is outside but for its one row at each tree (P2)."""
import json, re, sys
rep = json.load(open(sys.argv[1])); name = sys.argv[2]
INSIDE = {"TkWKBIntegration", "GkWKBIntegration", "GkSource", "GkSourcePolicyData", "QuadSourceIntegral", "OneLoopIntegral"}
def vol_col(cls, col, v):
    if "time" in col or "elapsed" in col or col in ("label", "parents_digest"): return "volatile"
    if cls == "GkWKBIntegration" and col == "stage_1_RHS_evaluations": return "rho_reuse"
    if col == "metadata" and isinstance(v, dict) and "json_keys" in v:
        ks = list(v["json_keys"])
        if cls == "GkWKBIntegration" and all(k in ("rho_evals", "rho_reused") for k in ks): return "rho_reuse"
        if all(("time" in k or "elapsed" in k) for k in ks): return "volatile"
    return "OTHER"
print(f"# {name}: identical={rep['identical']}  not_compared={rep['not_compared']}")
if "class_only_in" in rep: print("class_only_in", rep["class_only_in"])
if "table_only_in" in rep: print("table_only_in", rep["table_only_in"])
bad_outside = []
tot = {"ident": 0, "differ": 0}
print(f"{'class/table':44s} {'where':7s} {'ident':>8s} {'differ':>7s} {'onlyA':>6s} {'onlyB':>6s} {'unmat':>6s}  other-than-volatile differences")
for cl, x in rep["classes"].items():
    side = "inside" if cl in INSIDE else "outside"
    parts = [(cl, x["rows"], side)] + [(f"  {cl}.{t}", v, side) for t, v in x["values"].items()]
    for label, r, sd in parts:
        cols = r.get("columns", {}) or {}
        n = lambda k: len(r[k]) if isinstance(r.get(k), list) else r.get(k, 0)
        other = []
        for c, v in cols.items():
            kind = vol_col(cl, c, v)
            if kind == "OTHER": other.append((c, v.get("count") if isinstance(v, dict) else v, v.get("max_abs_delta") if isinstance(v, dict) else None, v.get("max_rel_delta") if isinstance(v, dict) else None))
        co_a = r.get("columns_only_in_a"); co_b = r.get("columns_only_in_b")
        co_a = co_a if isinstance(co_a, list) else ([] if not co_a else ["?%s" % co_a]); co_b = co_b if isinstance(co_b, list) else ([] if not co_b else ["?%s" % co_b])
        nonvol = bool(other) or n("only_in_a") or n("only_in_b") or n("unmatched") or co_a or co_b
        s = f"{label:44s} {sd:7s} {r['identical']:8d} {r['differ']:7d} {n('only_in_a'):6d} {n('only_in_b'):6d} {n('unmatched'):6d}  "
        if other: s += "; ".join(f"{c}: {k} differ, max|d|={a}, max|d|/|a|={b}" for c, k, a, b in other)
        if co_a: s += f" colsOnlyA={co_a}"
        if co_b: s += f" colsOnlyB={co_b}"
        print(s)
        if sd == "outside" and nonvol: bad_outside.append(label.strip())
print("OUTSIDE classes with a non-volatile difference or unpaired row (before the P2 exceptions):", bad_outside)
if "pairings" in rep:
    print("pairings:")
    for p in rep["pairings"]: print("  ", json.dumps(p)[:600])
