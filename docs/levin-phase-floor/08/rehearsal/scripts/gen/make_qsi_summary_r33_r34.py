"""Generate qsi_summary_r33_r34.py from 07d's rehearsal's qsi_summary_r32_r33.py (ddeef93f). Prompt 08.

Changes, each asserted: the docstring (to the first closing triple quote) rewritten; the tree path
changed; the store tags 33 -> 34 and 32 -> 33 shifted (simultaneously) on every line after the
docstring by the regex (?<![0-9.])3([23])(?![0-9]). Every shifted line is printed for audit.
Usage: python -I -B make_qsi_summary_r33_r34.py SRC DST
"""
import hashlib, re, sys

src, dst = sys.argv[1:3]
raw = open(src, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("ddeef93f")
s = raw.decode()
end = s.index('"""', 3) + 3
DOC = '''"""Summaries of the R34-against-R33 tabulation (tabulate_qsi_r33_r34.py's two CSVs), for stop 1.

levin-phase-floor 08, rehearsal agent, prompt 08 section 5 (07d section 5 item 3). 07d's rehearsal
agent's qsi_summary_r32_r33.py (ddeef93f...), with the store tags 32 -> 33 and 33 -> 34, the tree
path and this docstring changed by gen/make_qsi_summary_r33_r34.py (prompt 08); nothing else. Its
function `additions_07b` (called at the end of main) is 07b's, its name and heading kept: the
|dtotal|/abserr bands on rows whose total moved; regions per moved row and by (k, q, r); max-depth
changes and the rows at depth 20; the analytic and group records' regions; the group records whose
value moved, against both abserrs; the Levin records whose converged changed; and the group
records' abserr ratios. Reads only the two CSVs.

    python -B qsi_summary_r33_r34.py <rows csv> <records csv>
"""'''
body = s[end:]
old_t = 't = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7"'
assert body.count(old_t) == 1
body = body.replace(old_t, 't = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43"')
pat = re.compile(r"(?<![0-9.])3([23])(?![0-9])")
lines, n = [], 0
for i, line in enumerate(body.split("\n")):
    new, k = pat.subn(lambda m: "3" + str(int(m.group(1)) + 1), line)
    if k:
        print(f"body line {i}: {k}: {new.strip()[:140]}")
    n += k
    lines.append(new)
open(dst, "w").write(DOC + "\n".join(lines))
print("tag shifts", n)
