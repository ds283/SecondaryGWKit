"""levin-phase-floor prompt 08, Part A'': KEPT_ON_MAC_STUDIO.txt, every pickle and every file over 2 MB under this
addendum's records directory and its registered run directories (var/runs/levin-phase-floor-08-add-*), with SHA-256 and
size; and a count of every file. New in the addendum. Refuses to overwrite.
Usage: python -B kept_add.py
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import MAIN, ROOT, header_dict  # noqa: E402

LIMIT = 2 * 1024 * 1024


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = ROOT / "KEPT_ON_MAC_STUDIO.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    roots = [ROOT] + sorted((MAIN / "var" / "runs").glob("levin-phase-floor-08-add-*"))
    kept, n, total = [], 0, 0
    for r in roots:
        for p in sorted(r.rglob("*")):
            if not p.is_file() or p == out:
                continue
            n += 1
            s = p.stat().st_size
            total += s
            if p.suffix == ".pkl" or s > LIMIT:
                kept.append(f"{sha(p)}  {s:>12}  {p}")
    hdr = header_dict(__file__)
    L = [f"# KEPT_ON_MAC_STUDIO: levin-phase-floor 08 Part A'' (every pickle and every file over 2 MB)",
         f"# written {hdr['written']} on {hdr['host']} by {hdr['script']} (sha256 {hdr['script_sha256']})",
         f"# roots: {', '.join(str(r) for r in roots)}",
         f"# {n} files, {total} bytes in all; {len(kept)} listed",
         "# sha256  size_bytes  path"] + kept
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L[:4]))


if __name__ == "__main__":
    main()
