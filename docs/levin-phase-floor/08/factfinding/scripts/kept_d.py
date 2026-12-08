"""levin-phase-floor prompt 08 Part D: write KEPT_ON_MAC_STUDIO.txt, every pickle and every file over 2 MB under
var/levin-phase-floor-08/factfinding, with SHA-256 and size in bytes. New in Part D. Refuses to overwrite.
Usage: python -B kept_d.py
"""

import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, sha256  # noqa: E402

out = FF / "KEPT_ON_MAC_STUDIO.txt"
if out.exists():
    sys.exit(f"refusing to overwrite {out}")
rows = []
for p in sorted(FF.rglob("*")):
    if p.is_file() and p != out and (p.suffix == ".pkl" or p.stat().st_size > 2 * 1024 * 1024):
        rows.append((sha256(p), p.stat().st_size, str(p.relative_to(FF))))
with open(out, "w") as f:
    f.write("# levin-phase-floor 08 Part D: files kept on the Mac Studio (every pickle and every file over 2 MB)\n")
    f.write(f"# root {FF}\n# written {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} "
            f"by scripts/kept_d.py sha256 {sha256(Path(__file__))}\n")
    f.write(f"# {len(rows)} files, {sum(r[1] for r in rows):,} bytes; columns: sha256, size in bytes, path under root\n")
    for r in rows:
        f.write(f"{r[0]}  {r[1]}  {r[2]}\n")
print(f"{len(rows)} files, {sum(r[1] for r in rows):,} bytes; wrote {out} {sha256(out)}")
