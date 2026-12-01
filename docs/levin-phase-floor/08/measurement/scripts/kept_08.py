"""levin-phase-floor prompt 08 Part A: KEPT_ON_MAC_STUDIO.txt — every pickle and every file over 2 MB under
var/levin-phase-floor-08/measurement/ and in this Part's registered run directories, with SHA-256 and size (path
relative to the main checkout). New in 08 Part A. Usage: python -B kept_08.py
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import MAIN, ROOT, header_dict  # noqa: E402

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
    roots = [ROOT] + sorted((MAIN / "var" / "runs").glob("levin-phase-floor-08-*"))
    rows = []
    for r in roots:
        for p in sorted(r.rglob("*")):
            if p.is_file() and p != out and (p.suffix == ".pkl" or p.stat().st_size > LIMIT):
                rows.append(f"{sha(p)}  {p.stat().st_size}  {p.relative_to(MAIN)}")
    h = header_dict(__file__)
    L = ["# levin-phase-floor 08 Part A: kept on the Mac Studio only (mps026298): every pickle and every file over 2 MB",
         f"# written {h['written']} by kept_08.py sha256 {h['script_sha256']}",
         "# SHA-256  size (bytes)  path (relative to the main checkout)"] + rows
    out.write_text("\n".join(L) + "\n")
    print(f"{len(rows)} files, {sum(int(x.split()[1]) for x in rows) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
