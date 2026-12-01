"""levin-phase-floor prompt 08, Part A'' (section 9.2.4): the protected inputs hashed, read only. New in the addendum.

``snapshot OUT_TSV``: SHA-256 and size of every file under Part A's records (var/levin-phase-floor-08/measurement/), Part
A's ten registered run directories (var/runs/levin-phase-floor-08-*), and 07d Part A''s V93T10 replay records (the a2
calls' records, read by the replay); and A3 v2's scratch copy against its certification
(var/levin-phase-floor-06/wider/state/copy_files_certified.txt: SHA-256, size, name). Refuses to overwrite.
``compare BEFORE_TSV AFTER_TSV``: every path, size and SHA-256 equal, none added or removed.
Usage: python -B protected_add.py snapshot OUT_TSV | compare BEFORE AFTER
"""

import hashlib
import sys
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
V = MAIN / "var"
ROOTS = [V / "levin-phase-floor-08" / "measurement", V / "levin-phase-floor-07d" / "measurement-a2" / "out" / "replays" /
         "V93T10"] + sorted(V.glob("runs/levin-phase-floor-08-*"))
SCRATCH = V / "levin-phase-floor-06" / "wider" / "state" / "a3v2_copy"
CERT = V / "levin-phase-floor-06" / "wider" / "state" / "copy_files_certified.txt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(out):
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows = []
    for r in ROOTS:
        if r.name.startswith("levin-phase-floor-08-") and "-add-" in r.name:
            continue  # the addendum's own runs are not protected inputs
        for p in sorted(r.rglob("*")):
            if p.is_file() and not p.is_symlink():
                rows.append(f"{sha(p)}\t{p.stat().st_size}\t{p}")
    bad = 0
    n = 0
    for line in CERT.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or len(parts[0]) != 64:
            continue
        n += 1
        p = SCRATCH / parts[-1]
        ok = p.exists() and p.stat().st_size == int(parts[1]) and sha(p) == parts[0]
        bad += not ok
        rows.append(f"{sha(p) if p.exists() else 'absent'}\t{p.stat().st_size if p.exists() else -1}\t{p}")
    out.write_text("\n".join(rows) + "\n")
    print(f"{len(rows)} files hashed; scratch copy: {n} certified files, {bad} differ from the certification")


def compare(a, b):
    A = {l.split("\t")[2]: l for l in a.read_text().splitlines() if l}
    B = {l.split("\t")[2]: l for l in b.read_text().splitlines() if l}
    added, removed = sorted(set(B) - set(A)), sorted(set(A) - set(B))
    changed = sorted(k for k in set(A) & set(B) if A[k] != B[k])
    print(f"before {len(A)}, after {len(B)}; added {len(added)}, removed {len(removed)}, changed {len(changed)}")
    for k in added[:20] + removed[:20] + changed[:20]:
        print("  ", k)
    return 0 if not (added or removed or changed) else 1


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(Path(sys.argv[2]))
    else:
        sys.exit(compare(Path(sys.argv[2]), Path(sys.argv[3])))
