"""levin-phase-floor prompt 07d, refs7 (new in refs7): write KEPT_ON_MAC_STUDIO.txt (every pickle and every file over 2 MB)
and COPY_BACK.txt (every other file: scripts, readings, scores, records, the log), each line "SHA-256  size  path", paths
relative to the main checkout, over this records directory and the refs7 run's directory. COPY_BACK.txt does not list
itself. v2: out/commands.log and this command's own record (out/cmd/12b_*.txt) are written by rec.sh after the listing, so
they are listed without a SHA-256 or size (v1, record 12, hashed them before rec.sh appended; v1's lists are in
state/superseded/). Refuses to overwrite. Usage: python -B kept_refs7.py
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
RUN = MAIN / "var" / "runs" / "levin-phase-floor-07d-refs7-20261126T132734"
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
    files = sorted(p for d in (ROOT, RUN) for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    kept, back = [], []
    for p in files:
        rel = p.relative_to(ROOT).as_posix() if ROOT in p.parents else None
        if rel == "out/commands.log" or (rel or "").startswith("out/cmd/12b_"):  # v2
            back.append(f"(volatile: appended by rec.sh after this listing)  -  {p.relative_to(MAIN)}")
            continue
        line = f"{sha(p)}  {p.stat().st_size}  {p.relative_to(MAIN)}"
        (kept if p.suffix == ".pkl" or p.stat().st_size > LIMIT else back).append(line)
    kept_p.write_text("# levin-phase-floor 07d refs7: kept on the Mac Studio (every pickle and every file over 2 MB)\n"
                      "# SHA-256  size (bytes)  path (relative to the main checkout)\n" + "\n".join(kept) + "\n")
    back_p.write_text("# levin-phase-floor 07d refs7: to copy back (no pickles, nothing over 2 MB); this file not listed\n"
                      "# SHA-256  size (bytes)  path (relative to the main checkout)\n" + "\n".join(back) + "\n")
    print(f"kept {len(kept)} files; copy back {len(back)} files")
    print(f"{kept_p.name} {sha(kept_p)} {kept_p.stat().st_size}")
    print(f"{back_p.name} {sha(back_p)} {back_p.stat().st_size}")


if __name__ == "__main__":
    main()
