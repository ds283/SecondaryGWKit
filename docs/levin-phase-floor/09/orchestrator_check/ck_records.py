"""levin-phase-floor 09, laptop orchestrator's check (the brief's check 7): the records' lists and the log's deviations.
Read only on the Mac Studio. For each record directory (measurement/, copy_records/): KEPT_ON_MAC_STUDIO.txt and
SHA256SUMS_copyback.txt exist; every line of each is hashed (a superset of the brief's sample of 10, which is also
reported: lines 1, then every len/10-th); files on disk under the root that neither list names; and log.md's
"Deviations" section, each item numbered and carrying one of the three classifications.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_records.py
"""

import hashlib
import os
import re
from pathlib import Path

V = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-09")
CLS = ("STRUCTURALLY REQUIRED", "IMPLEMENTATION CHOICE", "UNINTENDED DRIFT")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse(p):
    out = []
    for l in p.read_text().splitlines():
        if not l or l.startswith("#"):
            continue
        parts = l.split(None, 2)
        if len(parts) == 3 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            out.append((parts[0], int(parts[1]), parts[2]))
    return out


for d in ("measurement", "copy_records"):
    root = V / d
    print(f"== {d}")
    lists = {}
    for n in ("KEPT_ON_MAC_STUDIO.txt", "SHA256SUMS_copyback.txt"):
        p = root / n
        print(f"  {n}: exists {p.exists()}")
        lists[n] = parse(p) if p.exists() else []
    named = set()
    for n, L in lists.items():
        ok = bad = 0
        badl = []
        for h, size, rel in L:
            p = (root / rel) if not rel.startswith("/") else Path(rel)
            if not p.exists():
                p = root.parent / rel  # KEPT lists the copy and run directories by a path under their parent
            if not p.exists():
                p = Path("/Users/ds283/Documents/Code/SecondaryGWKit") / rel
            if not p.exists():
                p = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/runs") / rel  # the three run directories
            named.add(str(p.resolve()))
            if p.exists() and p.stat().st_size == size and sha(p) == h:
                ok += 1
            else:
                bad += 1
                badl.append(rel)
        step = max(1, len(L) // 10)
        sample = [L[i][2] for i in range(0, len(L), step)][:10]
        print(f"  {n}: {len(L)} entries; hash and size equal {ok}; differ or missing {bad} {badl[:10]}")
        print(f"    the sample of 10 (every {step}-th line), all within the above: {sample}")
    on_disk = [p for p in root.rglob("*") if p.is_file()]
    unnamed = [str(p.relative_to(root)) for p in on_disk if str(p.resolve()) not in named]
    print(f"  files on disk under the root {len(on_disk)}; named by neither list {len(unnamed)}: {unnamed[:20]}")

    log = (root / "log.md").read_text()
    m = re.search(r"^## Deviations[^\n]*\n(.*?)(?=^## )", log, re.S | re.M)
    sec = m.group(1) if m else ""
    items = re.split(r"(?m)^(?=\d+\. )", sec)
    items = [x for x in items if re.match(r"\d+\. ", x)]
    nums = [int(re.match(r"(\d+)\.", x).group(1)) for x in items]
    print(f"  log.md deviations: {len(items)}, numbered {nums}")
    for x in items:
        c = [k for k in CLS if k in x]
        print(f"    {re.match(r'(\d+)', x).group(1)}: {c if c else 'NO CLASSIFICATION'}")
