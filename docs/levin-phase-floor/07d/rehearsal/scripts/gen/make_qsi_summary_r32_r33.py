"""Generate qsi_summary_r32_r33.py from 07c's rehearsal's qsi_summary_r31_r32.py (907b9950). Prompt 07d.

Changes, each asserted: the docstring (to the first closing triple quote) rewritten; the tree path
changed; the store tags 32 -> 33 and 31 -> 32 shifted (simultaneously) on every line after the
docstring by the regex (?<![0-9.])3([12])(?![0-9]). Every shifted line is printed for audit.
Usage: python -I -B make_qsi_summary_r32_r33.py SRC DST
"""
import hashlib, re, sys

src, dst = sys.argv[1:3]
raw = open(src, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("907b9950")
s = raw.decode()
end = s.index('"""', 3) + 3
DOC = '''"""Summaries of the R33-against-R32 tabulation (tabulate_qsi_r32_r33.py's two CSVs), for stop 1.

levin-phase-floor 07d, rehearsal agent, prompt 07d section 5 item 3. 07c's rehearsal agent's
qsi_summary_r31_r32.py (907b9950...), with the store tags 31 -> 32 and 32 -> 33, the tree path and
this docstring changed by gen/make_qsi_summary_r32_r33.py (prompt 07d); nothing else. Its function
`additions_07b` (called at the end of main) is 07b's, its name and heading kept: the |dtotal|/abserr
bands on rows whose total moved; regions per moved row and by (k, q, r); max-depth changes and the
rows at depth 20; the analytic and group records' regions; the group records whose value moved,
against both abserrs; the Levin records whose converged changed; and the group records' abserr
ratios. Reads only the two CSVs.

    python -B qsi_summary_r32_r33.py <rows csv> <records csv>
"""'''
body = s[end:]
old_t = 't = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf07c-cc3368c"'
assert body.count(old_t) == 1
body = body.replace(old_t, 't = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7"')
pat = re.compile(r"(?<![0-9.])3([12])(?![0-9])")
lines, n = [], 0
for i, line in enumerate(body.split("\n")):
    new, k = pat.subn(lambda m: "3" + str(int(m.group(1)) + 1), line)
    if k:
        print(f"body line {i}: {k}: {new.strip()[:140]}")
    n += k
    lines.append(new)
open(dst, "w").write(DOC + "\n".join(lines))
print("tag shifts", n)
