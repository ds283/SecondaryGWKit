import hashlib, os, sys
from pathlib import Path
root = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
tops = [root / "var/levin-phase-floor-08/measurement-add"] + sorted((root / "var/runs").glob("levin-phase-floor-08-add-*"))
for t in tops:
    for dp, dn, fn in os.walk(t):
        dn.sort()
        for f in sorted(fn):
            p = Path(dp) / f
            if p.is_symlink():
                print(f"SYMLINK\t0\t-\t{p.relative_to(root)}"); continue
            b = p.read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
            print(f"{sha}\t{len(b)}\t{blob}\t{p.relative_to(root)}")
