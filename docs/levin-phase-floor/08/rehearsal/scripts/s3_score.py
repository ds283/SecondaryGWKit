"""S3 -- consistency (prompt 08 section 5: 07d section 5 item 4 with R33 for R32 and R34 for R33), R34 against R33,
over every QuadSourceIntegral row.

levin-phase-floor 08, rehearsal agent, R34. 07d's rehearsal agent's s3_score.py (79c63608...), with the store tags
32 -> 33 and 33 -> 34 and the reader's module (tabulate_qsi_r33_r34.py) changed, and this docstring (by
gen/make_s3_score.py, prompt 08); nothing else. 08's section 9 names no row ("S3 is scored as written", section
9.3.4). Reads both stores with sqlite mode=ro through tabulate_qsi_r33_r34.py's reader (06g's, verbatim). The rule:
every row with finite total_abserr in both has |total_34 - total_33| <= total_abserr_33 + total_abserr_34, or is one
section 9 predicts to move further (none). Holds if no row violates it. Evaluated exactly, in fractions.Fraction on
the doubles (no rounding); the ratio |d|/(e33 + e34) is printed as a float.
07d's additions, kept (marked "prompt 07d"): (a) the rows whose new declaration is smaller (e34 < e33), counted, and
any of them that fails listed; (b) the same rule on every Levin record of every row, with value and abserr (an
analytic block's value is not stored: not scored); (c) analytic_rad against analytic.abserr, exactly. (b) and (c)
are descriptive beside the row-level verdict, which is S3's. The calls' knot counts of any row or record listed are
added after the replay (knot_counts_r34.py).

    python -B s3_score.py <R33 primary> <R34 primary>
"""
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tabulate_qsi_r33_r34 import read, fields, levin_records  # noqa: E402  (prompt 07d: fields, levin_records)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


NAMED = set()  # prompt 07d: section 9 names no row (07c's section 9.5 row removed)


def main():
    a_path, b_path = sys.argv[1:3]
    print(f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}")
    tq = Path(__file__).resolve().parent / "tabulate_qsi_r33_r34.py"
    print(f"# module {tq} sha256 {sha256(tq)}")
    for p in (a_path, b_path):
        prim = Path(p)
        for f in sorted(prim.parent.glob(prim.stem + "*.sqlite")):
            print(f"# input {f} sha256 {sha256(f)}")
    A, _ = read(a_path)
    B, _ = read(b_path)
    assert set(A) == set(B)
    n = scored = viol = 0
    not_finite = []
    worst = None
    rows = []
    smaller, smaller_fail = 0, []  # prompt 07d (a)
    rec_n, rec_smaller, rec_not_scored = {"group": 0, "analytic": 0}, {"group": 0, "analytic": 0}, {"group": 0, "analytic": 0}  # prompt 07d (b)
    rec_viol, rec_worst = [], {"group": None, "analytic": None}  # prompt 07d (b)
    an_n, an_worst, an_viol, an_not = 0, None, [], []  # prompt 07d (c)
    named = []  # prompt 07c
    for key in sorted(A):
        n += 1
        t33, t34 = A[key]["total"], B[key]["total"]
        e33, e34 = A[key]["total_abserr"], B[key]["total_abserr"]
        if not all(isinstance(x, float) and math.isfinite(x) for x in (e33, e34, t33, t34)):
            not_finite.append((key, e33, e34, t33, t34))
            continue
        scored += 1
        d = abs(Fraction(t34) - Fraction(t33))
        s = Fraction(e33) + Fraction(e34)
        ok = d <= s
        if key in NAMED:  # prompt 07c: a named row is listed, and does not count as a violation
            named.append({"key": list(key), "ratio": float(d / s) if s else 0.0, "within_bound": ok, "t33": t33.hex(), "t34": t34.hex(), "e33": e33.hex(), "e34": e34.hex()})
        viol += (not ok) and key not in NAMED
        r = float(d / s) if s else (0.0 if d == 0 else math.inf)
        if worst is None or r > worst[0]:
            worst = (r, key, t33.hex(), t34.hex(), e33.hex(), e34.hex())
        if d:
            rows.append({"key": list(key), "ratio": r, "holds": ok})
        if Fraction(e34) < Fraction(e33):  # prompt 07d (a): the new declaration is smaller
            smaller += 1
            if not ok:
                smaller_fail.append({"key": list(key), "ratio": r, "t33": t33.hex(), "t34": t34.hex(), "e33": e33.hex(), "e34": e34.hex()})
        # prompt 07d (b): every Levin record of the row, exactly
        _, ma, _ = fields(A[key])
        _, mb, _ = fields(B[key])
        ra_, rb_ = levin_records(ma), levin_records(mb)
        assert [x[1] for x in ra_] == [x[1] for x in rb_], key
        for (kind, name, xa), (_, _, xb) in zip(ra_, rb_):
            va, vb, ea, eb = xa.get("value"), xb.get("value"), xa.get("abserr"), xb.get("abserr")
            if not all(isinstance(x, float) and math.isfinite(x) for x in (va, vb, ea, eb)):
                rec_not_scored[kind] += 1
                continue
            rec_n[kind] += 1
            dr = abs(Fraction(vb) - Fraction(va))
            sr = Fraction(ea) + Fraction(eb)
            rr = float(dr / sr) if sr else (0.0 if dr == 0 else math.inf)
            if rec_worst[kind] is None or rr > rec_worst[kind][0]:
                rec_worst[kind] = (rr, list(key), name, xa.get("label"), va.hex(), vb.hex(), ea.hex(), eb.hex())
            if Fraction(eb) < Fraction(ea):
                rec_smaller[kind] += 1
            if dr > sr:
                rec_viol.append({"key": list(key), "record": name, "label": xa.get("label"), "ratio": rr, "v33": va.hex(), "v34": vb.hex(), "e33": ea.hex(), "e34": eb.hex(), "smaller_declaration": Fraction(eb) < Fraction(ea)})
        # prompt 07d (c): the analytic sum, analytic_rad against analytic.abserr
        ra2, rb2 = A[key]["analytic_rad"], B[key]["analytic_rad"]
        ea2, eb2 = (ma.get("analytic") or {}).get("abserr"), (mb.get("analytic") or {}).get("abserr")
        if all(isinstance(x, float) and math.isfinite(x) for x in (ra2, rb2, ea2, eb2)):
            an_n += 1
            d2, s2 = abs(Fraction(rb2) - Fraction(ra2)), Fraction(ea2) + Fraction(eb2)
            r2 = float(d2 / s2) if s2 else (0.0 if d2 == 0 else math.inf)
            if an_worst is None or r2 > an_worst[0]:
                an_worst = (r2, list(key), ra2.hex(), rb2.hex(), ea2.hex(), eb2.hex())
            if d2 > s2:
                an_viol.append({"key": list(key), "ratio": r2})
        else:
            an_not.append(list(key))
    print(f"rows {n}; scored (finite total_abserr and total in both) {scored}; not scored {len(not_finite)}")
    for x in not_finite:
        print(f"  not scored: {x}")
    print(f"rows with total moved: {len(rows)}; violations {viol}")
    print(f"largest |total_34 - total_33| / (abserr_33 + abserr_34): {worst[0]!r} at {worst[1]}; total {worst[2]} -> {worst[3]}, abserr {worst[4]} / {worst[5]}")
    for x in named:  # prompt 07c
        print(f"  section 9.5's named row {x['key']}: |d|/(e33 + e34) {x['ratio']!r}, within the bound {x['within_bound']}; total {x['t33']} -> {x['t34']}, abserr {x['e33']} / {x['e34']}")
    print(f"prompt 07d (a): rows whose new declaration is smaller (e34 < e33): {smaller}; of them failing S3: {len(smaller_fail)}")
    for x in smaller_fail:
        print(f"  smaller and failing: {x}")
    print(f"prompt 07d (b): Levin records scored {rec_n}; not scored (no finite stored value) {rec_not_scored}; with a smaller declaration {rec_smaller}; beyond e33 + e34: {len(rec_viol)}")
    for kind in ("group", "analytic"):
        print(f"  largest |v34 - v33| / (e33 + e34), {kind}: {rec_worst[kind]}")
    for x in rec_viol:
        print(f"  record beyond its bound: {x}")
    print(f"prompt 07d (c): analytic sums scored {an_n}; not scored {len(an_not)}; beyond analytic.abserr_33 + _34: {len(an_viol)}; largest {an_worst}")
    for x in an_viol:
        print(f"  analytic sum beyond its bound: {x}")
    print(f"S3 {'HOLDS' if viol == 0 else 'FAILS'}")
    dst = Path(__file__).resolve().parents[1] / "out" / "s3_scores.json"
    dst.write_text(json.dumps({"holds": viol == 0, "rows_scored": scored, "violations": viol, "moved": rows, "named": named, "smaller_declaration_rows": smaller, "smaller_declaration_failing": smaller_fail, "records_scored": rec_n, "records_not_scored": rec_not_scored, "records_smaller_declaration": rec_smaller, "records_beyond_bound": rec_viol, "records_worst": rec_worst, "analytic_sums_scored": an_n, "analytic_sums_not_scored": an_not, "analytic_sums_beyond_bound": an_viol, "analytic_sums_worst": an_worst}, indent=1))
    print(f"wrote {dst} sha256 {sha256(dst)}")


if __name__ == "__main__":
    main()
