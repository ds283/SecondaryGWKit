"""
handover prompt 29a: the hashes taken before the runs, and every path named in the four files. Prints, changes nothing.

    python -B d29a_check.py
"""

import hashlib
import re
import subprocess
from pathlib import Path

V = Path(__file__).resolve().parent.parent
REPO = V.parent.parent
for f in ("terms.sha256", "before-partC.sha256", "before-partC-lcdm.sha256"):
    n = bad = 0
    for l in (V / "state" / f).read_text().splitlines():
        h, p = l.split(maxsplit=1)
        q = next((b / p.strip() for b in (V, REPO) if (b / p.strip()).exists()), None)
        n += 1
        if q is None or hashlib.sha256(q.read_bytes()).hexdigest() != h:
            bad += 1
            print("  differs:", p)
    print(f"{f}: {n} files, {bad} differ")
for f in (
    "T-DEPTH-AND-STATIONARY-POINTS.md",
    "log.md",
    "issues.md",
    "KEPT_ON_MAC_STUDIO.txt",
):
    s = (V / f).read_text()
    cand = (
        set(re.findall(r"`([^`\n]+)`", s))
        if f.endswith("md")
        else {
            l.split("  ")[1].strip() for l in s.splitlines() if re.match(r"\d.*  \S", l)
        }
    )
    paths = {
        c for c in cand if re.search(r"/", c) and not re.search(r"[ <>{}()=]|^\[", c)
    } | {c for c in cand if re.fullmatch(r"[\w.-]+\.(py|md|txt|json|sh)", c)}
    miss = []
    for p in sorted(paths):
        where = (
            V,
            REPO,
            V / "scripts",
            V / "gate",
            V / "out/partA",
            V / "state",
            REPO / "docs/handover/g-hand-over-place/scripts",
            REPO / "docs/handover/plan-checks-2027-01-01",
            REPO / "docs/handover/t-hand-over-place/scripts",
        )
        ok = any(
            list(b.glob(p)) if "*" in p else (b / p).exists() for b in where
        ) or bool(list((REPO / "docs/handover").rglob(p)) if "/" not in p else [])
        if not ok:
            miss.append(p)
    print(f"{f}: {len(paths)} paths named, missing: {miss}")
g = lambda *a: subprocess.run(
    ["git", "--no-optional-locks", *a], cwd=REPO, capture_output=True, text=True
).stdout
print(
    "HEAD",
    g("rev-parse", "HEAD").strip(),
    "status lines",
    len(g("status", "--short").splitlines()),
)
