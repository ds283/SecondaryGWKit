"""levin-phase-floor prompt 08, refs8: 07d refs7's scripts/kept_refs7.py (copied byte for byte into scripts/from_07d_refs7/)
copied, changed only where marked "refs8": the records directory is this one, the run directories are refs8's two
(capture and readings), the volatile record is out/cmd/17_*, and the titles name refs8. Writes KEPT_ON_MAC_STUDIO.txt
(every pickle and every file over 2 MB) and COPY_BACK.txt (every other file), each line "SHA-256  size  path", paths
relative to the main checkout. Neither lists itself; out/commands.log and this command's own record are listed without
SHA-256 or size (written by rec.sh after the listing). Refuses to overwrite. Usage: python -B kept_refs8.py
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
RUNS = [MAIN / "var" / "runs" / "levin-phase-floor-08-refs8-capture-20261204T100715",  # refs8
        MAIN / "var" / "runs" / "levin-phase-floor-08-refs8-20261204T103124"]  # refs8
LIMIT = 2 * 1024 * 1024


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    kept_p, back_p = ROOT / "KEPT_ON_MAC_STUDIO.txt", ROOT / "COPY_BACK.txt"
    for p in (kept_p, back_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    files = sorted(p for d in [ROOT] + RUNS for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)  # refs8
    kept, back = [], []
    for p in files:
        rel = p.relative_to(ROOT).as_posix() if ROOT in p.parents else None
        if rel == "out/commands.log" or (rel or "").startswith("out/cmd/17_"):  # refs8 (refs7: 12b_)
            back.append(f"(volatile: appended by rec.sh after this listing)  -  {p.relative_to(MAIN)}")
            continue
        line = f"{sha(p)}  {p.stat().st_size}  {p.relative_to(MAIN)}"
        (kept if p.suffix == ".pkl" or p.stat().st_size > LIMIT else back).append(line)
    kept_p.write_text("# levin-phase-floor 08 refs8: kept on the Mac Studio (every pickle and every file over 2 MB)\n"  # refs8
                      "# SHA-256  size (bytes)  path (relative to the main checkout)\n" + "\n".join(kept) + "\n")
    back_p.write_text("# levin-phase-floor 08 refs8: to copy back (no pickles, nothing over 2 MB); this file and KEPT not listed\n"  # refs8
                      "# SHA-256  size (bytes)  path (relative to the main checkout)\n" + "\n".join(back) + "\n")
    print(f"kept {len(kept)} files; copy back {len(back)} files")
    print(f"{kept_p.name} {sha(kept_p)} {kept_p.stat().st_size}")
    print(f"{back_p.name} {sha(back_p)} {back_p.stat().st_size}")


if __name__ == "__main__":
    main()
