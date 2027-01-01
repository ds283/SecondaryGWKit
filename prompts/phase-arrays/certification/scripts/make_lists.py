"""phase-arrays prompt 02 (adapted from qcd-consistent-eos prompt 04's make_lists.py): KEPT_ON_MAC_STUDIO.txt (the new stores, and every file over 2 MB),
and COPY_BACK_SHA256.txt (every file of 2 MB or less that the laptop should copy). 2 MB is 2e6 bytes.
Reader output (var/qcd-consistent-eos-04/readers/) is left on this machine and is not part of the record.
Run from the checkout, once nothing else will be written."""

import glob
import hashlib
import os
import socket
from datetime import date

ROOT = os.getcwd()
BASE = "var/phase-arrays-02"
LIMIT = 2_000_000
STORES = ("phase-arrays-02-lcdm", "phase-arrays-02-qcd", "phase-arrays-02-consistent")  # fmt: skip


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_under(top):
    for d, _, names in os.walk(top):
        for n in names:
            yield os.path.join(d, n)


mine = list(files_under(BASE))
for d in glob.glob("var/runs/phase-arrays-02-*"):
    mine += list(files_under(d))
lists = (f"{BASE}/KEPT_ON_MAC_STUDIO.txt", f"{BASE}/COPY_BACK_SHA256.txt")
mine = sorted(p for p in mine if p not in lists and "__pycache__" not in p)

stores = sorted(p for s in STORES for p in glob.glob(f"var/datastores/{s}*"))
big = [p for p in mine if os.path.getsize(p) > LIMIT]

with open(lists[0], "w") as f:
    f.write(f"# phase-arrays prompt 02: kept on the Mac Studio ({socket.gethostname().split('.')[0]}), listed {date.today()}\n")  # fmt: skip
    f.write(f"# root {ROOT}\n# sha256  bytes  path\n")
    pass  # no readers were run
    f.write("# the before stores and readings (consistent-eos-04-*) are kept too: see qcd-consistent-eos's list\n")  # fmt: skip
    for p in stores + big:
        f.write(f"{sha(p)}  {os.path.getsize(p)}  {p}\n")

copy = sorted([p for p in mine if os.path.getsize(p) <= LIMIT] + [lists[0]])
with open(lists[1], "w") as f:
    for p in copy:
        f.write(f"{sha(p)}  {p}\n")
print(f"kept: {len(stores)} store files, {len(big)} other files over 2 MB; copy back: {len(copy)} files, {sum(map(os.path.getsize, copy)) / 1e6:.2f} MB")  # fmt: skip
for p in big:
    print(f"  over 2 MB: {p} {os.path.getsize(p)}")
