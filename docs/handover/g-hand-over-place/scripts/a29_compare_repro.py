"""handover prompt 29, Part A item 1: the re-run of q2q3_geometry.py against its committed outputs,
line by line (wall times, seconds and argv excepted), and its counts against READING.md 3.2."""

import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OLD = REPO / "docs/handover/g-policy/out"
# READING.md section 3.2: rows, numeric, mixed complete, mixed minimal, WKB, fail, Q2 equal
WANT = {
    "a3v2": (1160, 363, 71, 1, 725, 0, 1160),
    "prod-lcdm": (7450, 2326, 488, 5, 4581, 50, 7450),
    "prod-qcd": (8900, 3156, 711, 16, 5017, 0, 8900),
}


def lines(path):
    out = []
    for i, x in enumerate(Path(path).read_text().splitlines()):
        x = re.sub(r"; argv .*", "", x)
        x = re.sub(r"; wall [0-9.]+ s", "", x)
        if x.startswith("| ") and x.count("|") == 15:  # "## by k": the last column is seconds
            x = x.rsplit("|", 2)[0]
        out.append(x)
    return out


ok = True
for scope, want in WANT.items():
    new = Path(sys.argv[1]) / f"q2q3_geometry_{scope}.txt"
    text = new.read_text()
    g = lambda pat: int((re.search(pat, text, re.M) or [0, 0])[1])
    got = (g(r"^  total (\d+)"), g(r"^  numeric  complete +(\d+)"), g(r"^  mixed    complete +(\d+)"),
           g(r"^  mixed    minimal +(\d+)"), g(r"^  WKB      complete +(\d+)"),
           g(r"^  fail     incomplete +(\d+)"), g(r"crossover node store id: (\d+)"))
    a, b = lines(OLD / new.name), lines(new)
    diff = [(i + 1, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    good = got == want
    ok &= good
    print(f"{scope}: counts {got} {'EQUAL to' if good else 'DIFFER from'} READING.md {want}; "
          f"lines {len(a)} / {len(b)}, differing {len(diff)}; sha256 {hashlib.sha256(new.read_bytes()).hexdigest()}")
    for d in diff[:5]:
        print("   ", *(str(x)[:200] for x in d), sep="\n      ")
print("REPRODUCED" if ok else "NOT REPRODUCED")
