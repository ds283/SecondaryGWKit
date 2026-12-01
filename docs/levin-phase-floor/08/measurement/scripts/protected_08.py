"""levin-phase-floor prompt 08 Part A: the protected inputs checked, read only. New in 08 Part A.

Against their own lists (read from the worktree's docs and the scratch copy's certification): 07d's census run
directory (07d census KEPT_ON_MAC_STUDIO.txt, its "run directory" section, 149 files), refs7's kept files
(refs7/KEPT_ON_MAC_STUDIO.txt), V93T10's replay records (measurement-a2/KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt), and
A3 v2's scratch copy (var/levin-phase-floor-06/wider/state/copy_files_certified.txt: SHA-256, size, name). Also the
worktree's ``status --short --ignored`` and HEAD, and the main checkout's HEAD and status.
Usage: python -B protected_08.py OUT_TXT
"""

import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import MAIN, SCRATCH_COPY, TREE  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo, *a):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *a], capture_output=True, text=True).stdout


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists")
    lines, bad, n = [], [], 0

    def check(path, want_sha, want_size):
        nonlocal n
        n += 1
        p = Path(path)
        ok = p.exists() and p.stat().st_size == int(want_size) and sha(p) == want_sha
        if not ok:
            bad.append(str(p))

    D = TREE / "docs" / "levin-phase-floor" / "07d"
    sec = False
    for l in (D / "census" / "KEPT_ON_MAC_STUDIO.txt").read_text().splitlines():
        if l.startswith("## run directory"):
            sec = True
            continue
        if l.startswith("##"):
            sec = False
        if sec and l and not l.startswith("#"):
            s, z, rel = l.split(None, 2)
            check(MAIN / "var" / "runs" / rel, s, z)
    n_census = n
    for f in (D / "refs7" / "KEPT_ON_MAC_STUDIO.txt", D / "measurement-a2" / "KEPT_REPLAYS_ON_MAC_STUDIO" / "V93T10.txt"):
        for l in f.read_text().splitlines():
            if l and not l.startswith("#"):
                s, z, rel = l.split(None, 2)
                check(MAIN / rel, s, z)
    cert = MAIN / "var" / "levin-phase-floor-06" / "wider" / "state" / "copy_files_certified.txt"
    for l in cert.read_text().splitlines():
        if l and not l.startswith("#"):
            parts = l.split()
            check(SCRATCH_COPY / parts[-1], parts[0], parts[1])
    lines.append(f"# protected inputs: {n} files checked ({n_census} of 07d's census run directory); {len(bad)} differ")
    lines += [f"DIFFERS {b}" for b in bad]
    lines.append(f"# worktree {TREE} HEAD {git(TREE, 'rev-parse', 'HEAD').strip()}; status --short --ignored: "
                 f"{'empty' if not git(TREE, 'status', '--short', '--ignored').strip() else 'NOT EMPTY'}")
    lines.append(f"# main checkout HEAD {git(MAIN, 'rev-parse', 'HEAD').strip()}; status --short: "
                 f"{'empty' if not git(MAIN, 'status', '--short').strip() else 'NOT EMPTY'}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
