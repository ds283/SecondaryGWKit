"""R35 against R34 inside QuadSourceIntegral: P3, P4 and P5 of prompt 09 section 8.3, in section 8.5's forms; and
R35's numeric_quad_converged and total_within_request False counts by response band, beside Part A's census figures.

levin-phase-floor 09, rehearsal agent, Part C (prompt 09 sections 4, 8.3, 8.5). Prompt 09: derived from 08's
rehearsal agent's tabulate_qsi_r33_r34.py (dfe89c3e...). Its store reader (`read`), `flatten`, `bits`, `col_kind`,
`leaf_kind` and `fields`, with TIMING_COLS, TIMING_LEAVES and COUNTER_COLS/COUNTER_LEAVES, are the verbatim copy
(06g's, through 06m, 07 and 08), unchanged, so the field classification is 06g's. Everything after the copy is new
(prompt 09), because 08's script tabulates moved rows and 09 predicts that none moves:

- **P3.** Rows matched by their physical key (k, q, r, z_response), with (log10 atol, log10 rtol) compared. Every
  column R34 has, and every flattened leaf of R34's `metadata`, is compared with R35's bit for bit (float.hex; else
  type and value). A difference is admitted only as one of the four volatile kinds of 08's rehearsal (section 8.5):
  `timing` (06g's col_kind/leaf_kind: columns ending compute_time, RHS_time or elapsed; metadata leaves elapsed and
  compute_time), `label` (equal once the job-name prefix levin-phase-floor-08- is read as levin-phase-floor-09- and
  main.py's trailing -YYYY-MM-DDTHH:MM:SS is removed); `rho_reuse` and `parents_digest` are not columns of this
  table. Columns of kind `identity` (serial, *_serial, timestamp) are store-local and are not values: their
  differences are counted and reported, and the tool compares every reference through the identity it names.
  Anything else that differs is UNEXPECTED, and P3 fails.
- **The new fields.** R35's field set must equal R34's plus exactly: the columns numeric_quad_converged and
  total_within_request; the metadata leaf A_row; and the leaf quad_message of each of the row's
  metadata["numeric_quad"]["subintervals"]. R34 must have no field R35 lacks.
- **P4 (a)** total_within_request == (total_abserr <= max(rtol * |total|, A_row)), evaluated in exact rational
  arithmetic (fractions.Fraction of each stored float; rtol = pow(10.0, log10_rtol) as MetadataConcepts/tolerance.py
  forms it) from R35's stored total, total_abserr, the row's rtol and metadata["A_row"]. A disagreement is listed with
  its distance from the boundary in ulps (te against the float bound max(rtol*|total|, A_row)). Also checked: stored
  total == numeric_quad + WKB_Levin bit for bit (the code forms the test from that sum).
- **P4 (b)** numeric_quad_converged == AND over metadata["numeric_quad"]["subintervals"] of (quad_message is None),
  True with none.
- **P4 (c)** metadata["A_row"] against (1 + z_response) * atol, atol = pow(10.0, log10_atol) (DEFAULT_QUADRATURE_ATOL,
  1e-32, asserted): each row's distance in ulps, both from the float product fl((1.0 + z) * atol) (ordered-integer
  distance of the two doubles) and from the exact rational (1 + z) * atol (|A_row - exact| / ulp(A_row)). Tabulated;
  rows more than 16 ulps away listed.
- **P5** total_converged True on 864 of 864 rows in R35, as in R34.
- **Bands.** s = 1 + z_response; B1 < 10, B2 < 1e3, B3 < 1e5, B4 < 1e8, B5 < 1e10, B6 < 1e12, B7 >= 1e12 (Part A's
  edges, docs/levin-phase-floor/09/measurement/out/tables_09.md, Table 1). Per band, R35's rows and False counts,
  beside Part A's census at rtol 1e-7 (Table 3: F3a false, which is total_within_request false; and Table 3.3,
  which lists no quad message at 1e-7, so numeric_quad_converged false is 0 in every band).

Cross-checked against store_value_diff's JSON: the QuadSourceIntegral row counts, no row only in one store or
unmatched, the columns only in R35, and that every column and JSON key the tool reports as differing is one of the
admitted kinds or new fields.

Imports no tree code; reads the stores with sqlite3 mode=ro and the tool's JSON. Writes OUT_JSON and OUT_BANDS_MD.

    python -B qsi_p3_p4_r34_r35.py <R34 primary> <R35 primary> <store_value_diff json> <out json> <out bands md>
"""

import hashlib
import json
import math
import re
import sqlite3
import struct
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from math import pow
from pathlib import Path

TREES = ("/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9ac989a",)  # prompt 09: R35's tree, 9ac989ae (code 5573c5e8)
RUNS = (
    "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-r34-08-20261202T103054",
)  # prompt 09: R35's run directory is found by its prefix below
R35_RUN_PREFIX = "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-09-r35-09-"  # prompt 09

TIMING_COLS = re.compile(r"(compute_time|RHS_time|elapsed)$")
COUNTER_COLS = {
    "WKB_Levin_num_regions",
    "WKB_Levin_evaluations",
    "WKB_Levin_simple_regions",
    "WKB_Levin_SVD_errors",
    "WKB_Levin_order_changes",
    "WKB_Levin_chebyshev_min_order",
    "WKB_Levin_max_depth",
    "numeric_quad_compute_steps",
    "numeric_quad_RHS_evaluations",
}
TIMING_LEAVES = {"elapsed", "compute_time"}
COUNTER_LEAVES = {"regions", "simple_regions", "evaluations"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- copied verbatim from 06m's qsi_identity_r24_r25.py (06g's) ----
def read(primary):
    primary = Path(primary)
    con = sqlite3.connect(f"file:{primary}?mode=ro", uri=True)
    shards = [r[0] for r in con.execute("SELECT filename FROM shards ORDER BY serial")]
    con.close()
    out = {}
    cols = None
    for name in shards:
        con = sqlite3.connect(f"file:{primary.parent / Path(name).name}?mode=ro", uri=True)
        if cols is None:
            cols = [r[1] for r in con.execute("PRAGMA table_info(QuadSourceIntegral)")]
        kq = (
            "(SELECT w.k_inv_Mpc FROM wavenumber_exit_time e JOIN wavenumber w "
            "ON w.serial = e.wavenumber_serial WHERE e.serial = q.{})"
        )
        sql = (
            f"SELECT {kq.format('k_wavenumber_exit_serial')}, "
            f"{kq.format('q_wavenumber_exit_serial')}, {kq.format('r_wavenumber_exit_serial')}, "
            "(SELECT z FROM redshift WHERE serial = q.z_response_serial), "
            "(SELECT log10_tol FROM tolerance WHERE serial = q.atol_serial), "
            "(SELECT log10_tol FROM tolerance WHERE serial = q.rtol_serial), "
            + ", ".join(f'q."{c}"' for c in cols)
            + " FROM QuadSourceIntegral q"
        )
        for row in con.execute(sql):
            key = row[:4]
            assert key not in out, f"duplicate {key}"
            rec = dict(zip(cols, row[6:]))
            rec["_atol"], rec["_rtol"] = row[4], row[5]
            out[key] = rec
        con.close()
    return out, cols


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        if not obj:
            out[prefix] = []
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def bits(x):
    if isinstance(x, float):
        return ("float", x.hex())
    if isinstance(x, list):
        return ("list", tuple(x))
    return (type(x).__name__, x)


def col_kind(c):
    if c == "label":
        return "label"
    if c == "serial" or c.endswith("_serial") or c == "timestamp":
        return "identity"
    if TIMING_COLS.search(c):
        return "timing"
    if c in COUNTER_COLS:
        return "counter"
    return "value"


def leaf_kind(path):
    leaf = re.split(r"[.\]]", path)[-1] if not path.endswith("]") else path
    if leaf in TIMING_LEAVES:
        return "timing"
    if leaf in COUNTER_LEAVES:
        return "counter"
    return "value"


def fields(rec):
    out = {}
    for c, v in rec.items():
        if c.startswith("_") or c == "metadata":
            continue
        out[f"col:{c}"] = (col_kind(c), v)
    meta = json.loads(rec["metadata"]) if rec["metadata"] is not None else {}
    flat = flatten(meta)
    for p, v in flat.items():
        out[f"meta:{p}"] = (leaf_kind(p), v)
    return out, meta, flat


# ---- end of the verbatim copy ----

# ---- prompt 09: everything below ----
NEW_COLS = {"numeric_quad_converged", "total_within_request"}
A_PREFIX, B_PREFIX = "levin-phase-floor-08-", "levin-phase-floor-09-"
STAMP = re.compile(r"-\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")
BAND_EDGES = [(1e1, "B1"), (1e3, "B2"), (1e5, "B3"), (1e8, "B4"), (1e10, "B5"), (1e12, "B6")]
# Part A's census at rtol 1e-7 (tables_09.md Table 1.1 rows; Table 3 F3a false; Table 3.3: no quad message at 1e-7)
CENSUS_ROWS = {"B1": 1088, "B2": 1088, "B3": 1024, "B4": 1600, "B5": 1088, "B6": 1088, "B7": 2304}
CENSUS_F3A_FALSE = {"B1": 169, "B2": 170, "B3": 147, "B4": 248, "B5": 169, "B6": 35, "B7": 0}
DEFAULT_QUADRATURE_ATOL = 1e-32


def band(s):
    for edge, name in BAND_EDGES:
        if s < edge:
            return name
    return "B7"


def ordered(x):
    """The double's bit pattern as an integer ordered like the reals (for ulp distances)."""
    (i,) = struct.unpack("<q", struct.pack("<d", x))
    return i if i >= 0 else -(i & 0x7FFFFFFFFFFFFFFF)


def ulp_dist(x, y):
    return abs(ordered(x) - ordered(y))


def label_volatile(a, b):
    if not (isinstance(a, str) and isinstance(b, str)) or a == b:
        return False
    if not (a.startswith(A_PREFIX) and b.startswith(B_PREFIX)):
        return False
    return STAMP.sub("", B_PREFIX + a[len(A_PREFIX):]) == STAMP.sub("", b)


def new_fields_expected(meta_b):
    exp = {f"col:{c}" for c in NEW_COLS} | {"meta:A_row"}
    subs = ((meta_b.get("numeric_quad") or {}).get("subintervals")) or []
    for i in range(len(subs)):
        exp.add(f"meta:numeric_quad.subintervals[{i}].quad_message")
    return exp


def quantiles(xs):
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {"n": len(xs), "min": xs[0], "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": xs[-1]}


def main():
    a_path, b_path, json_path, out_json, out_md = sys.argv[1:6]
    hdr = [f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}"]
    for p in (a_path, b_path):
        prim = Path(p)
        for f in sorted(prim.parent.glob(prim.stem + "*.sqlite")):
            hdr.append(f"# input {f} sha256 {sha256(f)}")
    hdr.append(f"# input {json_path} sha256 {sha256(json_path)}")
    hdr.append(f"# cwd {Path.cwd()}")
    for t in TREES:
        head = subprocess.run(["git", "--no-optional-locks", "-C", t, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "--no-optional-locks", "-C", t, "status", "--short", "--ignored"],
                            capture_output=True, text=True).stdout
        hdr.append(f"# tree {t} HEAD {head} status --short --ignored {st!r}")
    runs = list(RUNS) + sorted(str(p) for p in Path(R35_RUN_PREFIX).parent.glob(Path(R35_RUN_PREFIX).name + "*"))
    for run in runs:
        s = json.load(open(Path(run) / "status.json"))
        fp = s.get("fingerprint") or {}
        hdr.append(f"# run {Path(run).name}: state {s['state']} exit {s['exit_code']} fingerprint "
                   f"{fp.get('digest')} taken at {(fp.get('taken') or {}).get('git_head')}")
    hdr.append("# this script imports no tree code; it reads the stores with sqlite3 mode=ro and the tool's JSON")
    print("\n".join(hdr))

    A, cols_a = read(a_path)
    B, cols_b = read(b_path)
    print(f"A = R34 {a_path}: {len(A)} rows, {len(cols_a)} columns")
    print(f"B = R35 {b_path}: {len(B)} rows, {len(cols_b)} columns")
    res = {"header": hdr, "rows_a": len(A), "rows_b": len(B)}
    res["columns_only_in_b"] = sorted(set(cols_b) - set(cols_a))
    res["columns_only_in_a"] = sorted(set(cols_a) - set(cols_b))
    res["columns_new_as_predicted"] = res["columns_only_in_b"] == sorted(NEW_COLS) and not res["columns_only_in_a"]
    res["common_columns_in_same_order"] = [c for c in cols_b if c in set(cols_a)] == cols_a
    res["key_sets_equal"] = set(A) == set(B)
    print(f"columns only in R35 {res['columns_only_in_b']}, only in R34 {res['columns_only_in_a']}; "
          f"common columns in R34's order: {res['common_columns_in_same_order']}; key sets equal: {res['key_sets_equal']}")

    # ---- the tool's JSON ----
    tool = json.load(open(json_path))
    q = tool["classes"]["QuadSourceIntegral"]["rows"]
    tcols = q["columns"]
    tool_res = {
        "identical": q["identical"], "differ": q["differ"], "only_in_a": len(q["only_in_a"]),
        "only_in_b": len(q["only_in_b"]), "unmatched": len(q["unmatched"]),
        "columns_only_in_a": q["columns_only_in_a"], "columns_only_in_b": q["columns_only_in_b"],
        "columns_differing": {c: v.get("count") for c, v in tcols.items()},
        "unresolvable_columns": tool["classes"]["QuadSourceIntegral"]["unresolvable_columns"],
        "value_tables": {n: {k: (v[k] if not isinstance(v[k], list) else len(v[k])) for k in v if k in
                             ("identical", "differ", "only_in_a", "only_in_b", "unmatched")}
                         for n, v in tool["classes"]["QuadSourceIntegral"]["values"].items()},
    }
    tool_keys = (tcols.get("metadata") or {}).get("json_keys", {})
    tool_unexpected_cols = [c for c in tcols if c != "metadata" and col_kind(c) not in ("timing", "label")]
    tool_unexpected_keys = sorted(
        k for k in tool_keys
        if not (leaf_kind(k) == "timing" or k == "A_row"
                or re.fullmatch(r"numeric_quad\.subintervals\[\d+\]\.quad_message", k))
    )
    tool_res["metadata_json_keys"] = tool_keys
    tool_res["columns_differing_not_timing_or_label"] = tool_unexpected_cols
    tool_res["json_keys_differing_not_timing_or_new"] = tool_unexpected_keys
    tool_res["columns_only_in_b_are_the_two_new"] = sorted(q["columns_only_in_b"]) == sorted(NEW_COLS) or \
        sorted(c if isinstance(c, str) else c.get("column", str(c)) for c in q["columns_only_in_b"]) == sorted(NEW_COLS)
    res["tool"] = tool_res
    print("tool: QuadSourceIntegral " + json.dumps({k: v for k, v in tool_res.items() if k != "metadata_json_keys"}))
    print(f"tool: metadata json_keys differing ({len(tool_keys)} paths): " +
          json.dumps(Counter(re.sub(r"\[\d+\]", "[i]", k) for k in tool_keys)))

    # ---- P3 and the new fields, row by row ----
    tol_mismatch = 0
    kinds = Counter()
    unexpected = []
    identity_diffs = Counter()
    new_field_problems = []
    rows_with_volatile_only = 0
    rows_bit_identical_but_volatile = 0
    for key in sorted(A):
        a, b = A[key], B[key]
        if (a["_atol"], a["_rtol"]) != (b["_atol"], b["_rtol"]):
            tol_mismatch += 1
        fa, meta_a, flat_a = fields(a)
        fb, meta_b, flat_b = fields(b)
        exp_new = new_fields_expected(meta_b)
        if set(fa) - set(fb) or (set(fb) - set(fa)) != exp_new:
            new_field_problems.append({"key": key, "only_in_r34": sorted(set(fa) - set(fb))[:10],
                                       "only_in_r35_unexpected": sorted((set(fb) - set(fa)) - exp_new)[:10],
                                       "expected_missing": sorted(exp_new - (set(fb) - set(fa)))[:10]})
        row_kinds = Counter()
        for f in sorted(set(fa) & set(fb)):
            ka, va = fa[f]
            kb, vb = fb[f]
            if bits(va) == bits(vb):
                continue
            if ka == "timing":
                row_kinds["timing"] += 1
            elif ka == "label":
                if label_volatile(va, vb):
                    row_kinds["label"] += 1
                else:
                    unexpected.append({"key": key, "field": f, "kind": ka, "a": repr(va), "b": repr(vb)})
            elif ka == "identity":
                identity_diffs[f] += 1
            else:
                unexpected.append({"key": key, "field": f, "kind": ka, "a": repr(va)[:80], "b": repr(vb)[:80]})
        for k_ in row_kinds:
            kinds[k_] += 1
        if row_kinds:
            rows_with_volatile_only += 1
        else:
            rows_bit_identical_but_volatile += 1
    res["P3"] = {
        "tolerance_mismatches": tol_mismatch,
        "rows_with_a_timing_difference": kinds["timing"],
        "rows_with_a_label_difference": kinds["label"],
        "rows_differing_in_volatile_kinds_only": rows_with_volatile_only,
        "rows_with_no_difference_at_all": rows_bit_identical_but_volatile,
        "identity_column_differences": dict(identity_diffs),
        "unexpected_differences": len(unexpected),
        "unexpected_first": unexpected[:20],
        "new_field_problems": len(new_field_problems),
        "new_field_problems_first": new_field_problems[:10],
    }
    res["P3"]["holds"] = (tol_mismatch == 0 and not unexpected and not new_field_problems and res["key_sets_equal"]
                          and res["columns_new_as_predicted"] and q["only_in_a"] == [] and q["only_in_b"] == []
                          and q["unmatched"] == [] and not tool_unexpected_cols and not tool_unexpected_keys)
    print("P3 " + json.dumps(res["P3"], default=str))

    # ---- P4 and P5 on R35 ----
    p4a_dis, p4b_dis = [], []
    p4c_float, p4c_exact = Counter(), []
    p4c_far = []
    total_sum_mismatch = []
    p5_a = p5_b = 0
    per_band = {n: Counter() for n in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]}
    a_row_zero = []
    decided_by = Counter()
    margins = []
    for key in sorted(B):
        b = B[key]
        meta = json.loads(b["metadata"])
        z = key[3]
        s = 1.0 + z
        bd = band(s)
        atol = pow(10.0, b["_atol"])
        rtol = pow(10.0, b["_rtol"])
        assert atol == DEFAULT_QUADRATURE_ATOL, (key, atol)
        T, te, A_row = b["total"], b["total_abserr"], meta["A_row"]
        if bits(T) != bits(b["numeric_quad"] + b["WKB_Levin"]):
            total_sum_mismatch.append(key)
        twr, nqc = b["total_within_request"], b["numeric_quad_converged"]
        assert twr in (0, 1) and nqc in (0, 1), (key, twr, nqc)
        # (a), exact
        rt = Fraction(rtol) * abs(Fraction(T))
        bound_exact = max(rt, Fraction(A_row))
        expect_a = Fraction(te) <= bound_exact
        decided_by["rtol*|total|" if rt >= Fraction(A_row) else "A_row"] += 1
        bound_float = max(rtol * abs(T), A_row)
        margins.append(ulp_dist(te, bound_float) * (1 if te <= bound_float else -1))
        if bool(twr) != expect_a:
            p4a_dis.append({"key": key, "stored": bool(twr), "exact": expect_a, "te": te.hex(),
                            "bound_float": bound_float.hex(), "ulps_from_boundary": ulp_dist(te, bound_float)})
        # (b)
        subs = (meta.get("numeric_quad") or {}).get("subintervals") or []
        expect_b = all(sub["quad_message"] is None for sub in subs)
        if bool(nqc) != expect_b:
            p4b_dis.append({"key": key, "stored": bool(nqc), "expected": expect_b,
                            "messages": [sub.get("quad_message") for sub in subs]})
        # (c)
        if A_row == 0.0:
            a_row_zero.append(key)
        t_float = (1.0 + z) * atol
        d_f = ulp_dist(A_row, t_float)
        p4c_float[d_f] += 1
        exact = (1 + Fraction(z)) * Fraction(atol)
        ulp = math.ulp(A_row) if A_row != 0.0 else math.ulp(t_float)
        d_e = float(abs(Fraction(A_row) - exact) / Fraction(ulp))
        p4c_exact.append(d_e)
        if d_f > 16 or d_e > 16:
            p4c_far.append({"key": key, "A_row": A_row.hex(), "float_target": t_float.hex(), "ulps_float": d_f,
                            "ulps_exact": d_e, "numeric_quad_subintervals": len(subs),
                            "levin_subintervals": len((meta.get("WKB_Levin") or {}).get("subintervals") or [])})
        # P5
        p5_a += bool(A[key]["total_converged"])
        p5_b += bool(b["total_converged"])
        # bands
        pb = per_band[bd]
        pb["rows"] += 1
        pb["numeric_quad_converged_false"] += not nqc
        pb["total_within_request_false"] += not twr
        pb["total_converged_false"] += not b["total_converged"]
        pb["has_numeric_quad"] += bool(subs)
    res["P4"] = {
        "a": {"rows": len(B), "disagreements": len(p4a_dis), "list": p4a_dis,
              "decided_by": dict(decided_by),
              "signed_ulp_margin_of_te_to_float_bound_quantiles": quantiles(margins),
              "rows_within_16_ulps_of_boundary": sum(1 for m in margins if abs(m) <= 16),
              "stored_total_equals_numeric_quad_plus_WKB_Levin": len(B) - len(total_sum_mismatch),
              "total_sum_mismatches": [list(k) for k in total_sum_mismatch]},
        "b": {"rows": len(B), "disagreements": len(p4b_dis), "list": p4b_dis},
        "c": {"rows": len(B), "ulps_from_float_product_distribution": {str(k): v for k, v in sorted(p4c_float.items())},
              "ulps_from_exact_product_quantiles": quantiles(p4c_exact),
              "rows_more_than_16_ulps": len(p4c_far), "far": p4c_far, "A_row_zero": [list(k) for k in a_row_zero]},
    }
    res["P4"]["holds_a"] = not p4a_dis
    res["P4"]["holds_b"] = not p4b_dis
    res["P4"]["c_all_within_16_ulps"] = not p4c_far
    res["P5"] = {"total_converged_true_r34": p5_a, "total_converged_true_r35": p5_b, "rows": len(B),
                 "holds": p5_a == p5_b == len(B) == 864}
    res["bands"] = {k: dict(v) for k, v in per_band.items()}
    print("P4 (a) " + json.dumps({k: v for k, v in res["P4"]["a"].items() if k != "list"}) + f" disagreements listed: {p4a_dis[:5]}")
    print("P4 (b) " + json.dumps({k: v for k, v in res["P4"]["b"].items() if k != "list"}) + f" disagreements listed: {p4b_dis[:5]}")
    print("P4 (c) " + json.dumps({k: v for k, v in res["P4"]["c"].items() if k != "far"}) + f" far: {p4c_far[:10]}")
    print("P5 " + json.dumps(res["P5"]))
    print(f"holds: P3 {res['P3']['holds']}, P4 (a) {res['P4']['holds_a']}, P4 (b) {res['P4']['holds_b']}, "
          f"P4 (c) within 16 ulps {res['P4']['c_all_within_16_ulps']}, P5 {res['P5']['holds']}")

    # ---- the band table ----
    lines = [
        "# R35's numeric_quad_converged and total_within_request False counts by response band",
        "",
        "levin-phase-floor 09 Part C (prompt 09 section 8.3: a record, not a prediction; R35 holds 864 rows, not the "
        "census's 9,280). Band edges on s = 1 + z_response as Part A's Table 1. Census columns: Part A, rtol 1e-7, "
        "docs/levin-phase-floor/09/measurement/out/tables_09.md: rows from Table 1.1; total_within_request False is "
        "Table 3's F3a false; numeric_quad_converged False is 0 in every band, since Table 3.3 lists no quad message "
        "at 1e-7. R35 is built at rtol 1e-7.",
        "",
        "| band | R35 rows | R35 rows with a numeric_quad sub-interval | R35 numeric_quad_converged False | "
        "R35 total_within_request False | R35 total_converged False | census rows | census numeric_quad_converged False | "
        "census total_within_request False (F3a) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    tot = Counter()
    for n in ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]:
        pb = per_band[n]
        lines.append(f"| {n} | {pb['rows']} | {pb['has_numeric_quad']} | {pb['numeric_quad_converged_false']} | "
                     f"{pb['total_within_request_false']} | {pb['total_converged_false']} | {CENSUS_ROWS[n]:,} | 0 | "
                     f"{CENSUS_F3A_FALSE[n]:,} |")
        tot.update(pb)
    lines.append(f"| all | {tot['rows']} | {tot['has_numeric_quad']} | {tot['numeric_quad_converged_false']} | "
                 f"{tot['total_within_request_false']} | {tot['total_converged_false']} | "
                 f"{sum(CENSUS_ROWS.values()):,} | 0 | {sum(CENSUS_F3A_FALSE.values()):,} |")
    Path(out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    Path(out_json).write_text(json.dumps(res, indent=1, default=str))
    print(f"# wrote {out_json} sha256 {sha256(out_json)}")
    print(f"# wrote {out_md} sha256 {sha256(out_md)}")
    ok = (res["P3"]["holds"] and res["P4"]["holds_a"] and res["P4"]["holds_b"] and res["P5"]["holds"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
