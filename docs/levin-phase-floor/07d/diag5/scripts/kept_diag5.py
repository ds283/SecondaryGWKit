"""levin-phase-floor 07d diag5 (new in diag5, after refs7's kept_refs7.py): the two lists.
KEPT_ON_MAC_STUDIO.txt: every pickle and every file over 2 MB under diag5/ (and the run directory), SHA-256 and size.
COPY_BACK.txt: everything else under diag5/ and the run directory's records, SHA-256 and size; files named on the
command line as volatile (still being appended to) are listed without SHA-256 or size. No pickles in COPY_BACK.
Usage: python -I -B kept_diag5.py RUN_DIR [RUN_DIR ...] [--volatile PATH ...]
"""

import hashlib
import sys
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
LIMIT = 2 * 1024 * 1024


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    args = sys.argv[1:]
    cut = args.index("--volatile") if "--volatile" in args else len(args)
    runs = [Path(a) for a in args[:cut]]
    volatile = {Path(p).resolve() for p in args[cut + 1:]}
    kept, back = [], []
    outs = {D5 / "KEPT_ON_MAC_STUDIO.txt", D5 / "COPY_BACK.txt"}
    for root in (D5, *runs):
        for p in sorted(x for x in root.rglob("*") if x.is_file()):
            if p in outs or "__pycache__" in p.parts:
                continue
            if p.resolve() in volatile:
                back.append(f"VOLATILE  -  {p}")
                continue
            size = p.stat().st_size
            line = f"{sha(p)}  {size}  {p}"
            (kept if (p.suffix in (".pkl", ".pickle") or size > LIMIT) else back).append(line)
    (D5 / "KEPT_ON_MAC_STUDIO.txt").write_text(
        "# levin-phase-floor 07d diag5: kept on the Mac Studio (every pickle and every file over 2 MB): sha256  bytes  path\n"
        + "\n".join(kept) + "\n")
    (D5 / "COPY_BACK.txt").write_text(
        "# levin-phase-floor 07d diag5: to copy back (everything else under diag5/ and the run directory): sha256  bytes  path;"
        " VOLATILE: still being appended to\n" + "\n".join(back) + "\n")
    print(f"kept {len(kept)}; copy back {len(back)}")


if __name__ == "__main__":
    main()
