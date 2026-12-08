"""levin-phase-floor 08 Part C, sine-component leaf measurement: SHA-256 and size of every protected input this agent
reads, before and after (the brief: "Hash what you read before and after"). New here.

Roots (every regular file under each, recursively; symlinks listed, not followed):
- the census run directory var/runs/levin-phase-floor-08-census-20261202T184219 (checkpoint, region pickles, specs);
- var/levin-phase-floor-08/census/ (the census harness, state, records), measurement/ (Part A), measurement-add/ (Part A'');
- the brief var/levin-phase-floor-08/review/dispatch_sine_agent.md (the only file of review/ outside sine/ read);
- added 2026-12-07 before the run: A3 v2's certified scratch copy (var/levin-phase-floor-06/wider/state/a3v2_copy) and
  its certification list, and 07d Part A's leafcc_07d.py (leafref_v4 hashes it at import).
Usage:
  python -B protected_sine.py write OUT.txt          writes "sha256  size  path" lines, sorted; refuses to overwrite
  python -B protected_sine.py compare A.txt B.txt    prints EQUAL or every differing line; exit 1 if any differ
"""

import hashlib
import os
import sys
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
ROOTS = [
    MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219",
    MAIN / "var/levin-phase-floor-08/census",
    MAIN / "var/levin-phase-floor-08/measurement",
    MAIN / "var/levin-phase-floor-08/measurement-add",
    MAIN / "var/levin-phase-floor-06/wider/state/a3v2_copy",  # added 2026-12-07, before the run: the captures read it
]
FILES = [MAIN / "var/levin-phase-floor-08/review/dispatch_sine_agent.md",
         MAIN / "var/levin-phase-floor-06/wider/state/copy_files_certified.txt",  # added 2026-12-07
         MAIN / "var/levin-phase-floor-07d/measurement/scripts/leafcc_07d.py"]  # added 2026-12-07: leafref_v4 hashes it


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def listing():
    paths = []
    for r in ROOTS:
        for dp, dns, fns in os.walk(r):
            dns.sort()
            for fn in sorted(fns):
                paths.append(Path(dp) / fn)
    paths += FILES
    lines = []
    for p in sorted(paths):
        if p.is_symlink():
            lines.append(f"symlink  -> {os.readlink(p)}  {p}")
        else:
            lines.append(f"{sha(p)}  {p.stat().st_size}  {p}")
    return lines


def main():
    if sys.argv[1] == "write":
        out = Path(sys.argv[2])
        if out.exists():
            raise SystemExit(f"{out} exists")
        lines = listing()
        out.write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} files; written {out} sha256 {sha(out)}")
    elif sys.argv[1] == "compare":
        a = Path(sys.argv[2]).read_text().splitlines()
        b = Path(sys.argv[3]).read_text().splitlines()
        sa, sb = set(a), set(b)
        diff = sorted(sa ^ sb)
        if not diff:
            print(f"EQUAL: {len(a)} lines")
        else:
            for ln in diff:
                print(("only in A: " if ln in sa else "only in B: ") + ln)
            raise SystemExit(1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
