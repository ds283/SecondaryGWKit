"""08 Part C §C.0, read-only on the Mac Studio: each input against its recorded SHA-256 (manifest on stdin)."""
import hashlib, sys
from collections import Counter
from pathlib import Path
root = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
ok, bad = Counter(), []
for line in sys.stdin:
    g, sha, p = line.rstrip("\n").split("\t")
    f = root / p
    if not f.exists():
        bad.append(("missing", g, p)); continue
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() == sha: ok[g] += 1
    else: bad.append(("sha", g, p))
print("OK:", dict(ok)); print("bad:", len(bad), bad[:10])
for d in ["var/runs/levin-phase-floor-07d-census-20261125T131837"]:
    print(d, "files on disk:", sum(1 for x in (root / d).rglob("*") if x.is_file()))
print("wal/shm:", [str(x) for x in (root / "var/datastores").glob("levin-phase-floor-07d-r33*") if x.name.endswith(("-wal", "-shm"))])
