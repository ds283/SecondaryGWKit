"""levin-phase-floor prompt 09 (Part 0 and Part A): the copy-back lists, made on the Mac Studio first (prompt section 7).
New in 09, after Part D's kept_d.py. Read only, except the two outputs.

For a records ROOT:
- KEPT_ON_MAC_STUDIO.txt: every pickle and every file over 2 MB under ROOT (kept, not copied), then every file of each
  EXTRA directory (registered run directories, the copy), each line "sha256  size  path";
- SHA256SUMS_copyback.txt: every other file under ROOT (the ones to copy), each line "sha256  size  path under ROOT",
  against which the laptop checks its copy. Neither output lists itself or the other.
Usage: python -B kept_09.py ROOT TITLE [EXTRA_DIR ...]
"""

import datetime
import hashlib
import sys
from pathlib import Path

LIMIT = 2 * 1024 * 1024


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    title = sys.argv[2]
    extras = [Path(x).resolve() for x in sys.argv[3:]]
    kept_p, sums_p = root / "KEPT_ON_MAC_STUDIO.txt", root / "SHA256SUMS_copyback.txt"
    me = sha256(Path(__file__))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    kept, copy = [], []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        if p in (kept_p, sums_p):
            continue
        (kept if p.suffix == ".pkl" or p.stat().st_size > LIMIT else copy).append(p)
    K = [f"# {title}: files kept on the Mac Studio (mps026298), not copied to the laptop",
         f"# root {root}",
         f"# written {now} by scripts/kept_09.py sha256 {me}",
         "# columns: sha256, size in bytes, path",
         "",
         f"## every pickle and every file over 2 MB under the root ({len(kept)} files, "
         f"{sum(p.stat().st_size for p in kept):,} bytes; path under the root)"]
    K += [f"{sha256(p)}  {p.stat().st_size}  {p.relative_to(root)}" for p in kept]
    for d in extras:
        fs = sorted(x for x in d.rglob("*") if x.is_file())
        K += ["", f"## {d} (every file, {len(fs)} files, {sum(p.stat().st_size for p in fs):,} bytes; path under its parent)"]
        K += [f"{sha256(p)}  {p.stat().st_size}  {p.relative_to(d.parent)}" for p in fs]
    kept_p.write_text("\n".join(K) + "\n")
    S = [f"# {title}: every file to copy back, checked on the laptop against this list",
         f"# root {root}",
         f"# written {now} by scripts/kept_09.py sha256 {me}",
         f"# {len(copy)} files, {sum(p.stat().st_size for p in copy):,} bytes; columns: sha256, size in bytes, path under root"]
    S += [f"{sha256(p)}  {p.stat().st_size}  {p.relative_to(root)}" for p in copy]
    sums_p.write_text("\n".join(S) + "\n")
    print(f"kept {len(kept)} + extras {len(extras)} dirs; copy {len(copy)}")
    print(f"{sha256(kept_p)}  {kept_p.name}")
    print(f"{sha256(sums_p)}  {sums_p.name}")


if __name__ == "__main__":
    main()
