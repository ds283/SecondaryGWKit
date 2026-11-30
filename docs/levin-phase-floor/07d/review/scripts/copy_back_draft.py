"""levin-phase-floor 07d Part C, orchestrator: the DRAFT copy-back list (§C.4 item 1), for the laptop. Nothing is copied.

usage: python -I -B copy_back_draft.py OUT_TXT

For each of rehearsal/, census/ and review/ under var/levin-phase-floor-07d/: every file NOT named in that directory's
KEPT_ON_MAC_STUDIO.txt (the review's own is review/KEPT_ON_MAC_STUDIO.txt), with SHA-256 and size, as
"<sha256>  <bytes>  <path relative to var/levin-phase-floor-07d/>". A file over 2,000,000 bytes that is not in a KEPT
list is listed apart, under "OVER 2 MB, NOT IN A KEPT LIST", for the laptop to decide. Also checks that every path a
KEPT list names exists with the SHA-256 it records (census and rehearsal lists name paths their own way; both forms are
read, and run-directory paths relative to var/runs/). Directories a KEPT list's header keeps whole (the rehearsal's
state/capture/, state/inputs/ and extract/) are left out and counted. Read only but for OUT_TXT.
"""
import hashlib, re, sys
from pathlib import Path

B = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d")
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
LINE = re.compile(r"^([0-9a-f]{64})\s+(\d+)\s+(\S.*)$")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
KEPT_DIRS = {"rehearsal": ("state/capture/", "state/inputs/", "extract/")}  # the rehearsal KEPT list's header


def kept(d):
    k = {}
    for l in open(B / d / "KEPT_ON_MAC_STUDIO.txt"):
        m = LINE.match(l.rstrip("\n"))
        if not m:
            continue
        h, n, p = m.groups()
        for cand in (MAIN / p, B / d / p, B / p, MAIN / "var/runs" / p):
            if cand.exists():
                k[cand.resolve()] = (h, int(n), p)
                break
        else:
            k[Path("MISSING:" + p)] = (h, int(n), p)
    return k


out = [f"# levin-phase-floor 07d Part C: DRAFT copy-back list (not copied). Script sha256 {sha(Path(__file__))}",
       "# sha256  bytes  path (relative to var/levin-phase-floor-07d/)"]
over = []; problems = []
for d in ("rehearsal", "census", "review"):
    k = kept(d)
    for p_, (h, n, p) in k.items():
        if str(p_).startswith("MISSING:"):
            problems.append(f"{d}: KEPT names a path not found: {p}")
        elif p_.is_file() and (sha(p_) != h or p_.stat().st_size != n):
            problems.append(f"{d}: KEPT hash/size differs: {p}")
    files = sorted(f for f in (B / d).rglob("*") if f.is_file())
    n_copy = n_kept = n_dir = 0
    out.append(f"\n## {d}/")
    for f in files:
        if f.resolve() in k:
            n_kept += 1; continue
        if any(str(f.relative_to(B / d)).startswith(x) for x in KEPT_DIRS.get(d, ())):
            n_dir += 1; continue
        size = f.stat().st_size
        row = f"{sha(f)}  {size}  {f.relative_to(B)}"
        if size > 2_000_000:
            over.append(row)
        else:
            out.append(row); n_copy += 1
    out.append(f"# {d}: {n_copy} to copy, {n_kept} kept by name, {n_dir} kept by directory {KEPT_DIRS.get(d, ())}, {len(files)} on disk")
out.append("\n## OVER 2 MB, NOT IN A KEPT LIST (for the laptop to decide)")
out += over or ["(none)"]
out.append("\n## KEPT-list problems")
out += problems or ["(none)"]
Path(sys.argv[1]).write_text("\n".join(out) + "\n")
print("\n".join(l for l in out if l.startswith("#") or l.startswith("##") or l in over or l in problems or l == "(none)"))
