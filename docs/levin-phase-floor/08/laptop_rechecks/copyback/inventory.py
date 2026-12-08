"""08 Part C copy-back: hash every file of Part C's records and run directories on the Mac Studio (read-only, stdin)."""
import hashlib, os
from pathlib import Path
root = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
v = root / "var/levin-phase-floor-08"
tops = [v / "rehearsal", v / "census", v / "review"]
tops += sorted(p for p in (root / "var/runs").glob("levin-phase-floor-08-*")
               if any(s in p.name for s in ("-r34", "-k0-", "-census-", "-refs8", "-sine-run")))
for t in tops:
    if t.is_file():
        files = [t]
    else:
        files = []
        for dp, dn, fn in os.walk(t):
            dn.sort()
            files += [Path(dp) / f for f in sorted(fn)]
    for p in files:
        if p.is_symlink():
            print(f"SYMLINK\t0\t-\t{p.relative_to(root)}\t{os.readlink(p)}"); continue
        h, g, n = hashlib.sha256(), None, p.stat().st_size
        g = hashlib.sha1(b"blob %d\0" % n)
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 22), b""):
                h.update(c); g.update(c)
        print(f"{h.hexdigest()}\t{n}\t{g.hexdigest()}\t{p.relative_to(root)}")
