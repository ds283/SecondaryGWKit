"""Generate the 08 rehearsal's s3_score.py from 07d's (79c63608). Prompt 08.

The docstring rewritten; the store tags 33 -> 34 and 32 -> 33 shifted (simultaneously) after the docstring by
(?<![0-9.])3([23])(?![0-9]) (the reader module becomes tabulate_qsi_r33_r34 with them); nothing else. 07d's three
additions (a)-(c) are kept with their "prompt 07d" marks. Section 5's report of a failing smaller-declaration row
with its calls' counts, and section 9.3.4's report of a row past its bound with its calls' num_knot_checks, need the
replay's per-call counts, which the store does not keep: they are made by knot_counts_r34.py after the replay.
Every shifted line printed. Usage: python -I -B make_s3_score.py SRC DST
"""
import hashlib, re, sys
src, dst = sys.argv[1:3]
raw = open(src, "rb").read(); assert hashlib.sha256(raw).hexdigest().startswith("79c63608")
s = raw.decode(); end = s.index('"""', 3) + 3
DOC = '''"""S3 -- consistency (prompt 08 section 5: 07d section 5 item 4 with R33 for R32 and R34 for R33), R34 against R33,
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
"""'''
pat = re.compile(r"(?<![0-9.])3([23])(?![0-9])")
lines, n = [], 0
for i, line in enumerate(s[end:].split("\n")):
    new, k = pat.subn(lambda m: "3" + str(int(m.group(1)) + 1), line)
    if k:
        print(f"body line {i}: {k}: {new.strip()[:150]}")
    n += k
    lines.append(new)
open(dst, "w").write(DOC + "\n".join(lines))
print("tag shifts", n)
