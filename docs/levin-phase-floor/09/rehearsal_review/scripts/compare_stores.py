"""
levin-phase-floor 09 Part C review: R34 (A) against R35 (B), every table, row by row.

Rows are matched by identity (storeload.KEY, references resolved), never by serial. Every
non-key column is compared bit for bit (references compared by the identity they name);
JSON metadata is compared leaf by leaf. Each difference is classified:
  timing          a column named timestamp or ending compute_time / _RHS_time / _elapsed,
                  or a metadata leaf whose last key is elapsed or compute_time
  label           the job-name label, equal once A's "levin-phase-floor-08-" / B's
                  "levin-phase-floor-09-" prefix and a trailing "-YYYY-MM-DDTHH:MM:SS" are removed
  rho_reuse       GkWKBIntegration/TkWKBIntegration metadata rho_reused, rho_evals and the column
                  stage_1_RHS_evaluations, on a row whose rho_reused differs and whose
                  stage_1_RHS_evaluations moves by exactly what rho_evals moves by
  parents_digest  GkSource.parents_digest, when each store's digest equals the SHA-256 of that
                  store's own GkSource_parents serial set and the parent rows match by identity
  new             (QuadSourceIntegral only) a column or metadata leaf present in B only
  UNEXPECTED      anything else
Writes a text report and a JSON summary; the QSI row pairs are also dumped for qsi_checks.py.
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import storeload as SL  # noqa: E402

A_PREFIX, B_PREFIX = "levin-phase-floor-08-r34", "levin-phase-floor-09-r35"
OUT = sys.argv[1]
PLANT = (
    len(sys.argv) > 2 and sys.argv[2] == "--plant"
)  # negative control, in memory only

TIMING_COL = re.compile(r"^(timestamp|.*compute_time|.*_RHS_time|.*_elapsed)$")
TIMING_LEAF = {"elapsed", "compute_time"}
STAMP = re.compile(r"-\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
VALUE_TABLES = [
    "BackgroundModelValue",
    "TkNumericValue",
    "TkWKBValue",
    "GkNumericValue",
    "GkWKBValue",
    "GkSourceValue",
    "QuadSourceValue",
]
JSON_COLS = {"metadata"}

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def norm_label(lbl, pre):
    if lbl is None:
        return None
    if lbl.startswith(pre):
        lbl = "<P>" + lbl[len(pre) :]
    return STAMP.sub("-<STAMP>", lbl)


def label_class(a, b):
    na = norm_label(a, "levin-phase-floor-08-")
    nb = norm_label(b, "levin-phase-floor-09-")
    return "label" if na == nb and (na != a or nb != b) else "UNEXPECTED"


def parent_set_digest(store, gk_serial, parents_by_gk):
    members = sorted(parents_by_gk.get(gk_serial, []), key=lambda m: m[0])
    canonical = [list(m) for m in members]
    return hashlib.sha256(
        json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main():
    A = SL.Store(A_PREFIX)
    B = SL.Store(B_PREFIX)
    ident = SL.Identity()
    if PLANT:
        # perturb B in memory only: one value 1 ulp, one non-timing metadata leaf, one value row
        # dropped, one QSI total 1 ulp, one QSI metadata leaf R34 has
        import math

        r = B.rows["GkSourceValue"][100]
        r["G"] = math.nextafter(r["G"], math.inf)
        r = B.rows["GkWKBIntegration"][5]
        m = json.loads(r["metadata"])
        m["rho_end"] = math.nextafter(m["rho_end"], math.inf)
        r["metadata"] = json.dumps(m)
        del B.rows["TkNumericValue"][7]
        r = B.rows["QuadSourceIntegral"][3]
        r["total"] = math.nextafter(r["total"], math.inf)
        r = B.rows["QuadSourceIntegral"][4]
        m = json.loads(r["metadata"])
        m["WKB_Levin"]["abserr"] = math.nextafter(m["WKB_Levin"]["abserr"], math.inf)
        r["metadata"] = json.dumps(m)
        say(
            "# PLANTED: GkSourceValue[100].G +1ulp; GkWKBIntegration[5].metadata.rho_end +1ulp; "
            "TkNumericValue[7] dropped from B; QuadSourceIntegral[3].total +1ulp; "
            "QuadSourceIntegral[4].metadata.WKB_Levin.abserr +1ulp"
        )
    say(f"# A = {A.prefix}, B = {B.prefix}")
    for s in (A, B):
        for f in s.files:
            say(f"# input {f} sha256 {SL.sha256(f)}")
    say(f"# store-structure problems A: {A.problems}  B: {B.problems}")
    say(f"# shards A {A.shards}  B {B.shards}")
    say(f"# placement equal: {A.placement == B.placement}")
    say(f"# reference-looking columns not resolved, A: {A.unresolved_serial_columns()}")
    say(f"# reference-looking columns not resolved, B: {B.unresolved_serial_columns()}")
    tables_a, tables_b = set(A.cols), set(B.cols)
    say(
        f"# tables only in A {sorted(tables_a - tables_b)}, only in B {sorted(tables_b - tables_a)}"
    )
    say(f"# tables without a KEY: {sorted((tables_a | tables_b) - set(SL.KEY))}")

    parents_by_gk = {}
    for s in (A, B):
        m = defaultdict(list)
        for r in s.rows["GkSource_parents"]:
            m[r["gk_source_serial"]].append(
                (r["z_source_serial"], r["numeric_serial"], r["wkb_serial"])
            )
        parents_by_gk[s.prefix] = m

    summary = {}
    qsi_pairs = []
    excluded_seen = defaultdict(Counter)  # (table) -> Counter(column/leaf -> class)
    total_unexpected = 0
    value_rows_identical = 0
    order = sorted(tables_a | tables_b, key=lambda t: (t == "QuadSourceIntegral", t))
    for t in order:
        ia, dup_a = SL.index_rows(ident, A, t)
        ib, dup_b = SL.index_rows(ident, B, t)
        only_a = set(ia) - set(ib)
        only_b = set(ib) - set(ia)
        both = set(ia) & set(ib)
        cols_a, cols_b = A.cols[t], B.cols[t]
        cols_only_a = [c for c in cols_a if c not in cols_b]
        cols_only_b = [c for c in cols_b if c not in cols_a]
        compare_cols = [
            c for c in cols_a if c in cols_b and c not in SL.KEY[t] and c != "serial"
        ]
        diff = Counter()  # (col or leaf, class) -> rows
        rows_identical = rows_volatile_only = rows_unexpected = 0
        serial_differs = shard_differs = 0
        unexpected_examples = []
        for i in both:
            ra, rb = ia[i], ib[i]
            if "serial" in ra and ra["serial"] != rb["serial"]:
                serial_differs += 1
            if ra["_shard"] != rb["_shard"]:
                shard_differs += 1
            row_classes = Counter()
            pending = []
            meta_a = meta_b = None
            for c in compare_cols:
                va = ident.resolve(A, t, ra, c)
                vb = ident.resolve(B, t, rb, c)
                if c in JSON_COLS and ra[c] is not None and rb[c] is not None:
                    la = SL.json_leaves(json.loads(ra[c]))
                    lb = SL.json_leaves(json.loads(rb[c]))
                    meta_a, meta_b = la, lb
                    for p in sorted(set(la) | set(lb)):
                        gp = SL.generic_path(p)
                        if p not in la:
                            pending.append((f"{c}:{gp}", "new_or_missing", None, None))
                        elif p not in lb:
                            pending.append((f"{c}:{gp}", "only_in_A", None, None))
                        elif SL.canon(la[p]) != SL.canon(lb[p]):
                            pending.append((f"{c}:{gp}", "differs", la[p], lb[p]))
                    continue
                if va != vb:
                    pending.append((c, "differs", ra[c], rb[c]))
            for name, kind, xa, xb in pending:
                leaf = name.split(":", 1)[1].split(".")[-1] if ":" in name else None
                if kind == "new_or_missing":
                    cls = "new" if t == "QuadSourceIntegral" else "UNEXPECTED"
                elif kind == "only_in_A":
                    cls = "UNEXPECTED"
                elif ":" not in name and TIMING_COL.match(name):
                    cls = "timing"
                elif leaf is not None and leaf in TIMING_LEAF:
                    cls = "timing"
                elif name == "label":
                    cls = label_class(xa, xb)
                elif t in ("GkWKBIntegration", "TkWKBIntegration") and name in (
                    "metadata:rho_reused",
                    "metadata:rho_evals",
                    "stage_1_RHS_evaluations",
                ):
                    ok = (
                        meta_a is not None
                        and meta_a.get("rho_reused") != meta_b.get("rho_reused")
                        and rb["stage_1_RHS_evaluations"]
                        - ra["stage_1_RHS_evaluations"]
                        == meta_b["rho_evals"] - meta_a["rho_evals"]
                    )
                    cls = "rho_reuse" if ok else "UNEXPECTED"
                elif t == "GkSource" and name == "parents_digest":
                    da = parent_set_digest(A, ra["serial"], parents_by_gk[A.prefix])
                    db = parent_set_digest(B, rb["serial"], parents_by_gk[B.prefix])
                    cls = (
                        "parents_digest"
                        if da == ra["parents_digest"] and db == rb["parents_digest"]
                        else "UNEXPECTED"
                    )
                else:
                    cls = "UNEXPECTED"
                diff[(name, cls)] += 1
                row_classes[cls] += 1
                if cls == "UNEXPECTED" and len(unexpected_examples) < 10:
                    unexpected_examples.append((name, repr(xa)[:120], repr(xb)[:120]))
            if not row_classes:
                rows_identical += 1
            elif "UNEXPECTED" in row_classes:
                rows_unexpected += 1
            else:
                rows_volatile_only += 1
            if t == "QuadSourceIntegral":
                qsi_pairs.append((ra, rb))
        n_unexp = sum(v for (n, c), v in diff.items() if c == "UNEXPECTED")
        n_unexp += len(only_a) + len(only_b) + len(dup_a) + len(dup_b)
        if t != "QuadSourceIntegral":
            n_unexp += len(cols_only_a) + len(cols_only_b)
        total_unexpected += n_unexp if t != "QuadSourceIntegral" else 0
        if t in VALUE_TABLES:
            value_rows_identical += rows_identical
        for (n, c), v in diff.items():
            excluded_seen[t][(n, c)] = v
        summary[t] = {
            "rows_A": len(A.rows[t]),
            "rows_B": len(B.rows[t]),
            "matched": len(both),
            "only_A": len(only_a),
            "only_B": len(only_b),
            "dup_identity_A": len(dup_a),
            "dup_identity_B": len(dup_b),
            "columns_only_A": cols_only_a,
            "columns_only_B": cols_only_b,
            "rows_identical": rows_identical,
            "rows_volatile_only": rows_volatile_only,
            "rows_with_unexpected": rows_unexpected,
            "matched_rows_serial_differs": serial_differs,
            "matched_rows_shard_differs": shard_differs,
            "differences": {f"{n} [{c}]": v for (n, c), v in sorted(diff.items())},
            "unexpected_examples": unexpected_examples,
        }
        s = summary[t]
        say(
            f"{t}: A {s['rows_A']} B {s['rows_B']} matched {s['matched']} only-A {s['only_A']} "
            f"only-B {s['only_B']} dupA {s['dup_identity_A']} dupB {s['dup_identity_B']}; "
            f"identical {rows_identical}, volatile-only {rows_volatile_only}, unexpected {rows_unexpected}; "
            f"serial differs {serial_differs}, shard differs {shard_differs}"
            + (
                f"; cols only A {cols_only_a} only B {cols_only_b}"
                if cols_only_a or cols_only_b
                else ""
            )
        )
        for (n, c), v in sorted(diff.items()):
            say(f"    {n}: {c} {v}")
        for ex in unexpected_examples:
            say(f"    UNEXPECTED e.g. {ex}")

    say()
    say(
        f"identities unresolved (missing referenced rows): {len(ident.missing)} {ident.missing[:5]}"
    )
    non_qsi = [t for t in order if t != "QuadSourceIntegral"]
    say(f"non-QSI tables compared: {len(non_qsi)}")
    say(
        f"value-table rows identical ({', '.join(VALUE_TABLES)}): {value_rows_identical}"
    )
    say(
        "value-table rows total A/B: "
        f"{sum(len(A.rows[t]) for t in VALUE_TABLES)}/{sum(len(B.rows[t]) for t in VALUE_TABLES)}"
    )
    say(
        f"UNEXPECTED differences or structural problems outside QuadSourceIntegral: {total_unexpected}"
    )

    # every column the timing rule excludes, per table (whether or not it differed)
    say()
    say("columns excluded as timing by name, per table:")
    for t in order:
        tc = [c for c in A.cols[t] if TIMING_COL.match(c)]
        if tc:
            say(f"    {t}: {tc}")

    with open(OUT + ".json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    with open(OUT + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    # QSI pairs for qsi_checks.py, with the referenced values it needs
    dump = []
    for ra, rb in qsi_pairs:
        rec = {}
        for tag, s, r in (("A", A, ra), ("B", B, rb)):
            rec[tag] = {
                "row": {k: v for k, v in r.items()},
                "z_response": s.by_serial["redshift"][r["z_response_serial"]]["z"],
                "rtol_log10": s.by_serial["tolerance"][r["rtol_serial"]]["log10_tol"],
                "atol_log10": s.by_serial["tolerance"][r["atol_serial"]]["log10_tol"],
            }
        dump.append(rec)
    with open(OUT + "_qsi_pairs.json", "w") as f:
        json.dump(dump, f)


if __name__ == "__main__":
    main()
