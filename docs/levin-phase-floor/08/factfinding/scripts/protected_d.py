"""levin-phase-floor prompt 08 Part D: hash the inputs Part D must not touch (the orchestrator note's section 0 item 5,
and its D.4), before the work and at the end. New in Part D. Read only.

Every regular file under each root, sorted by path: "<sha256>  <size>  <path relative to the main checkout>". Six
processes. Also checks the scratch copy against its certification and 08's census run directory against
docs/levin-phase-floor/08/census/out/census_run_files.sha256 (both from the worktree), and prints the results.

Usage: python -B protected_d.py OUT_TXT
"""

import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-5034f45")
ROOTS = [
    "var/levin-phase-floor-06/wider/state/a3v2_copy",
    "var/levin-phase-floor-07",
    "var/levin-phase-floor-07a",
    "var/levin-phase-floor-07b",
    "var/levin-phase-floor-07c",
    "var/levin-phase-floor-07d",
    "var/levin-phase-floor-08/measurement",
    "var/levin-phase-floor-08/measurement-add",
    "var/levin-phase-floor-08/rehearsal",
    "var/levin-phase-floor-08/census",
    "var/levin-phase-floor-08/review",
    "var/runs/levin-phase-floor-07a-census-20261112T132744",
    "var/runs/levin-phase-floor-07b-census-20261117T010200",
    "var/runs/levin-phase-floor-07c-census-20261119T201419",
    "var/runs/levin-phase-floor-07d-census-20261125T131837",
    "var/runs/levin-phase-floor-08-census-20261202T184219",
]
STORE_GLOBS = ["handover-A3-v2-lambdacdm*", "levin-phase-floor-07-r29*", "levin-phase-floor-07a-r30*",
               "levin-phase-floor-07b-r31*", "levin-phase-floor-07c-r32*", "levin-phase-floor-07d-r33*",
               "levin-phase-floor-08-r34*"]


def h(p):
    d = hashlib.sha256()
    with open(MAIN / p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            d.update(b)
    return p, d.hexdigest(), (MAIN / p).stat().st_size


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists")
    files = []
    for r in ROOTS:
        for dp, dn, fn in os.walk(MAIN / r):
            for n in fn:
                p = Path(dp) / n
                if p.is_file() and not p.is_symlink():
                    files.append(str(p.relative_to(MAIN)))
    for g in STORE_GLOBS:
        files += [str(p.relative_to(MAIN)) for p in (MAIN / "var/datastores").glob(g) if p.is_file()]
    files = sorted(set(files))
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(h, files, chunksize=64))
    out.write_text("".join(f"{s}  {z}  {p}\n" for p, s, z in res))
    by = {p: s for p, s, z in res}
    cert = (WT / "docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256").read_text().split("\n")
    ok = [by.get(l.split()[1]) == l.split()[0] for l in cert if l.strip() and not l.startswith("scratch")]
    print(f"scratch copy against its certification: {sum(ok)} of {len(ok)} OK")
    run = "var/runs/levin-phase-floor-08-census-20261202T184219"
    lst = (WT / "docs/levin-phase-floor/08/census/out/census_run_files.sha256").read_text().split("\n")
    n_ok = n = 0
    for l in lst:
        if not l.strip():
            continue
        s, z, p = l.split(None, 2)
        q = f"var/runs/{p.strip()}"
        n += 1
        n_ok += by.get(q) == s and str((MAIN / q).stat().st_size) == z
    print(f"08 census run directory against census_run_files.sha256: {n_ok} of {n} OK; "
          f"{sum(1 for p in by if p.startswith(run + '/'))} files in the directory")
    print(f"{len(res)} files hashed -> {out}")


if __name__ == "__main__":
    main()
