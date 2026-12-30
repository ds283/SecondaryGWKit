"""qcd-consistent-eos prompt 04 §2.6: KEPT_ON_MAC_STUDIO.txt (the new stores, and every file over 2 MB),
and COPY_BACK_SHA256.txt (every file of 2 MB or less that the laptop should copy). 2 MB is 2e6 bytes.
Reader output (var/qcd-consistent-eos-04/readers/) is left on this machine and is not part of the record.
Run from the checkout, once nothing else will be written."""

import glob
import hashlib
import os
import socket
from datetime import date

ROOT = os.getcwd()
BASE = "var/qcd-consistent-eos-04"
LIMIT = 2_000_000
STORES = ("consistent-eos-04-lcdm", "consistent-eos-04-qcd", "consistent-eos-04-consistent")  # fmt: skip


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


mine = [p for p in files_under(BASE) if not p.startswith(f"{BASE}/readers/")]
for d in glob.glob("var/runs/qcd-consistent-eos-04-*"):
    mine += list(files_under(d))
lists = (f"{BASE}/KEPT_ON_MAC_STUDIO.txt", f"{BASE}/COPY_BACK_SHA256.txt")
mine = sorted(p for p in mine if p not in lists and "__pycache__" not in p)

stores = sorted(p for s in STORES for p in glob.glob(f"var/datastores/{s}*"))
big = [p for p in mine if os.path.getsize(p) > LIMIT]
readers = [os.path.getsize(p) for p in files_under(f"{BASE}/readers")]

with open(lists[0], "w") as f:
    f.write(f"# qcd-consistent-eos prompt 04: kept on the Mac Studio ({socket.gethostname().split('.')[0]}), listed {date.today()}\n")  # fmt: skip
    f.write(f"# root {ROOT}\n# sha256  bytes  path\n")
    f.write(f"# {BASE}/readers/ ({len(readers)} files, {sum(readers) / 1e6:.0f} MB, {sum(x > LIMIT for x in readers)} over 2 MB) is also left, and is not part of the record\n")  # fmt: skip
    f.write("# the two earlier stores (sound-speed-02-lcdm-after, -qcd-after) are kept too: see perturbation-sound-speed's list\n")  # fmt: skip
    for p in stores + big:
        f.write(f"{sha(p)}  {os.path.getsize(p)}  {p}\n")

copy = sorted([p for p in mine if os.path.getsize(p) <= LIMIT] + [lists[0]])
with open(lists[1], "w") as f:
    for p in copy:
        f.write(f"{sha(p)}  {p}\n")
print(f"kept: {len(stores)} store files, {len(big)} other files over 2 MB; copy back: {len(copy)} files, {sum(map(os.path.getsize, copy)) / 1e6:.2f} MB")  # fmt: skip
for p in big:
    print(f"  over 2 MB: {p} {os.path.getsize(p)}")
