"""Generate the 07d rehearsal's s3_score.py from 07c's (8355d776). Prompt 07d.

The docstring rewritten; the store tags 32 -> 33 and 31 -> 32 shifted (simultaneously) after the docstring by
(?<![0-9.])3([12])(?![0-9]) (the reader module becomes tabulate_qsi_r32_r33 with them); 07c's section 9.5 named row
removed (07d's section 9 names none: section 9.4.5, "S3 is scored as written"); and three additions, each marked
"prompt 07d": (a) the rows whose new declaration is smaller (abserr_33 < abserr_32), counted, with any that fails
listed (section 5 item 4); (b) the same rule, exactly, on every Levin record of every row, with value and abserr in
place of total and total_abserr (an analytic block's value is not stored, so each block is listed as not scored);
(c) the same rule, exactly, on the analytic sum, analytic_rad against analytic.abserr. Each replacement asserted;
every shifted line printed. Usage: python -I -B make_s3_score.py SRC DST
"""
import hashlib, re, sys
src, dst = sys.argv[1:3]
raw = open(src, "rb").read(); assert hashlib.sha256(raw).hexdigest().startswith("8355d776")
s = raw.decode(); end = s.index('"""', 3) + 3
DOC = '''"""S3 -- consistency (prompt 07d section 5 item 4), R33 against R32, over every QuadSourceIntegral row.

levin-phase-floor 07d, rehearsal agent, R33. 07c's rehearsal agent's s3_score.py (8355d776...), with the store tags
31 -> 32 and 32 -> 33 and the reader's module (tabulate_qsi_r32_r33.py) changed, 07c's section 9.5 named row removed
(07d's section 9 names no row: "S3 is scored as written", section 9.4.5), three additions marked "prompt 07d", and
this docstring (by gen/make_s3_score.py). Reads both stores with sqlite mode=ro through tabulate_qsi_r32_r33.py's
reader (06g's, verbatim). The rule: every row with finite total_abserr in both has
|total_33 - total_32| <= total_abserr_32 + total_abserr_33, or is one section 9 predicts to move further (none).
Holds if no row violates it. Evaluated exactly, in fractions.Fraction on the doubles (no rounding); the ratio
|d|/(e32 + e33) is printed as a float.
Additions (prompt 07d): (a) section 5 item 4 -- the rows whose new declaration is smaller (e33 < e32), counted, and
any of them that fails listed; (b) the same rule on every Levin record of every row, with value and abserr (an
analytic block's value is not stored: not scored); (c) analytic_rad against analytic.abserr, exactly. (b) and (c)
are descriptive beside the row-level verdict, which is S3's.

    python -B s3_score.py <R32 primary> <R33 primary>
"""'''
body = s[end:]
pat = re.compile(r"(?<![0-9.])3([12])(?![0-9])")
lines, n = [], 0
for i, line in enumerate(body.split("\n")):
    new, k = pat.subn(lambda m: "3" + str(int(m.group(1)) + 1), line)
    if k:
        print(f"body line {i}: {k}: {new.strip()[:150]}")
    n += k
    lines.append(new)
body = "\n".join(lines)
ADD_LOOP = '''        if Fraction(e33) < Fraction(e32):  # prompt 07d (a): the new declaration is smaller
            smaller += 1
            if not ok:
                smaller_fail.append({"key": list(key), "ratio": r, "t32": t32.hex(), "t33": t33.hex(), "e32": e32.hex(), "e33": e33.hex()})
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
                rec_viol.append({"key": list(key), "record": name, "label": xa.get("label"), "ratio": rr, "v32": va.hex(), "v33": vb.hex(), "e32": ea.hex(), "e33": eb.hex(), "smaller_declaration": Fraction(eb) < Fraction(ea)})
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
'''
ADD_INIT = '''    smaller, smaller_fail = 0, []  # prompt 07d (a)
    rec_n, rec_smaller, rec_not_scored = {"group": 0, "analytic": 0}, {"group": 0, "analytic": 0}, {"group": 0, "analytic": 0}  # prompt 07d (b)
    rec_viol, rec_worst = [], {"group": None, "analytic": None}  # prompt 07d (b)
    an_n, an_worst, an_viol, an_not = 0, None, [], []  # prompt 07d (c)
'''
ADD_PRINT = '''    print(f"prompt 07d (a): rows whose new declaration is smaller (e33 < e32): {smaller}; of them failing S3: {len(smaller_fail)}")
    for x in smaller_fail:
        print(f"  smaller and failing: {x}")
    print(f"prompt 07d (b): Levin records scored {rec_n}; not scored (no finite stored value) {rec_not_scored}; with a smaller declaration {rec_smaller}; beyond e32 + e33: {len(rec_viol)}")
    for kind in ("group", "analytic"):
        print(f"  largest |v33 - v32| / (e32 + e33), {kind}: {rec_worst[kind]}")
    for x in rec_viol:
        print(f"  record beyond its bound: {x}")
    print(f"prompt 07d (c): analytic sums scored {an_n}; not scored {len(an_not)}; beyond analytic.abserr_32 + _33: {len(an_viol)}; largest {an_worst}")
    for x in an_viol:
        print(f"  analytic sum beyond its bound: {x}")
'''
reps = [
 ("from tabulate_qsi_r32_r33 import read  # noqa: E402",
  "from tabulate_qsi_r32_r33 import read, fields, levin_records  # noqa: E402  (prompt 07d: fields, levin_records)"),
 ("NAMED = {(100000.0, 1000000.0, 1000000.0, 144627.70674226896)}  # prompt 07c section 9.5 (S3's named row)",
  "NAMED = set()  # prompt 07d: section 9 names no row (07c's section 9.5 row removed)"),
 ('        if d:\n            rows.append({"key": list(key), "ratio": r, "holds": ok})\n',
  '        if d:\n            rows.append({"key": list(key), "ratio": r, "holds": ok})\n' + ADD_LOOP),
 ("    rows = []\n", "    rows = []\n" + ADD_INIT),
 ('    print(f"S3 {', ADD_PRINT + '    print(f"S3 {'),
 ('"moved": rows, "named_9_5": named}',
  '"moved": rows, "named": named, "smaller_declaration_rows": smaller, "smaller_declaration_failing": smaller_fail, '
  '"records_scored": rec_n, "records_not_scored": rec_not_scored, "records_smaller_declaration": rec_smaller, '
  '"records_beyond_bound": rec_viol, "records_worst": rec_worst, "analytic_sums_scored": an_n, '
  '"analytic_sums_not_scored": an_not, "analytic_sums_beyond_bound": an_viol, "analytic_sums_worst": an_worst}'),
]
for a, b in reps:
    assert body.count(a) == 1, a; body = body.replace(a, b)
open(dst, "w").write(DOC + body); print("tag shifts", n)
