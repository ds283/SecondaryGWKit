"""levin-phase-floor prompt 09 Part 0: why the rebuilt copy's shard bytes differ from the retired copy's
(docs/levin-phase-floor/08/a3v2_copy_retired/01_sha256_before.txt). New in prompt 09. Read only: A3 v2 and the
rebuilt copy are opened "rb"; nothing is written but stdout.

For each shard: the byte ranges where the rebuilt copy differs from A3 v2 (its source, before ALTER TABLE), the
SQLite header's version-valid-for (offset 92) and SQLITE_VERSION_NUMBER (offset 96) in each, and the SHA-256 of the
rebuilt copy with its 4-byte SQLITE_VERSION_NUMBER (and, separately, also version-valid-for) set in memory to a
candidate version, compared with the retired copy's recorded SHA-256.
Usage: python -B bytes_why_09.py RETIRED_SHA256_LIST
"""
import hashlib
import struct
import sys
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
SRC = MAIN / "var/datastores"
COPY = MAIN / "var/levin-phase-floor-09/a3v2_copy"
CANDIDATES = [3053004, 3054001]  # MacPorts sqlite3 3.53.4 (active 2026-10-06 to 2026-11-26) and 3.54.1


def main():
    me = Path(__file__).resolve()
    print(f"# script {me.name} sha256 {hashlib.sha256(me.read_bytes()).hexdigest()}")
    lst = Path(sys.argv[1])
    print(f"# input {lst} sha256 {hashlib.sha256(lst.read_bytes()).hexdigest()}")
    retired = {}
    for l in lst.read_text().splitlines():
        if l and not l.startswith("#"):
            h, n = l.split()
            retired[n] = h
    for i in range(4):
        n = f"handover-A3-v2-lambdacdm-shard{i:04d}.sqlite"
        a = (SRC / n).read_bytes()
        b = bytearray((COPY / n).read_bytes())
        print(f"== {n}: sizes A3 v2 {len(a)}, copy {len(b)}; page size {struct.unpack('>H', a[16:18])[0]}")
        ps = struct.unpack(">H", a[16:18])[0]
        ranges = []
        j = 0
        L = min(len(a), len(b))
        while j < L:
            if a[j] != b[j]:
                k = j
                while k < L and a[k] != b[k]:
                    k += 1
                ranges.append((j, k))
                j = k
            else:
                j += 1
        pages = sorted({r[0] // ps + 1 for r in ranges})
        print(f"   differing byte ranges vs A3 v2: {len(ranges)}; pages (1-based) touched: {pages}")
        print(f"   first ranges: {ranges[:12]}")
        for nm, x in (("A3 v2", a), ("copy", b)):
            print(f"   {nm}: change counter(24) {struct.unpack('>I', x[24:28])[0]}, schema cookie(40) "
                  f"{struct.unpack('>I', x[40:44])[0]}, version-valid-for(92) {struct.unpack('>I', x[92:96])[0]}, "
                  f"SQLITE_VERSION_NUMBER(96) {struct.unpack('>I', x[96:100])[0]}")
        h0 = hashlib.sha256(b).hexdigest()
        print(f"   copy sha256 {h0}; retired {retired.get(n)}; equal {h0 == retired.get(n)}")
        for v in CANDIDATES:
            c = bytearray(b)
            c[96:100] = struct.pack(">I", v)
            h1 = hashlib.sha256(c).hexdigest()
            print(f"   with offset 96 set to {v}: sha256 {h1}; equal to retired {h1 == retired.get(n)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
