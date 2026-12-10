"""levin-phase-floor 09, laptop orchestrator's check (note §A.3 item 2; the brief's check 2): the rebuilt copy's five
sqlite files hashed, and each shard re-hashed in memory with header bytes 96-99 set to big-endian 3053004, against
docs/levin-phase-floor/08/a3v2_copy_retired/01_sha256_before.txt (pasted below from the laptop). Read only: the files
are opened 'rb' and nothing is written.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_part0.py
"""

import hashlib
import os
import time
from pathlib import Path

COPY = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-09/a3v2_copy")
RETIRED = {  # 01_sha256_before.txt
    "handover-A3-v2-lambdacdm-shard0000.sqlite": "bb007a4c11d4c6ce73962611405694d279942902fcab179cf34dc6490e22ef17",
    "handover-A3-v2-lambdacdm-shard0001.sqlite": "aae63ccde9296c914f0ba5f2adc91544773998355cd53a3290cf2a84c25ffb05",
    "handover-A3-v2-lambdacdm-shard0002.sqlite": "5e2bda9baf1c41b394c171f81b7535240085680c4befbd3b6717c0a07e4c2a66",
    "handover-A3-v2-lambdacdm-shard0003.sqlite": "ecc3330df911285b48e1fcfbe386c924ccfae69eba0428b0b492751b17dfd3de",
    "handover-A3-v2-lambdacdm.sqlite": "1542e05c02571e10905e5cbead2619694a437d58b6113502b0ae1dc6a1b06522",
}
OLD = (3053004).to_bytes(4, "big")

print("directory listing:")
for p in sorted(COPY.iterdir()):
    st = p.stat()
    print(f"  {p.name}  {st.st_size}  {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime))}")
for name, ret in RETIRED.items():
    b = (COPY / name).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    hdr = b[:100]
    v96 = int.from_bytes(hdr[96:100], "big")
    v92 = int.from_bytes(hdr[92:96], "big")
    cc = int.from_bytes(hdr[24:28], "big")
    patched = b[:96] + OLD + b[100:]
    hp = hashlib.sha256(patched).hexdigest()
    print(f"{name}: size {len(b)}")
    print(f"  sha256 as is      {h}  equal to retired {h == ret}")
    print(f"  offset 96 (SQLITE_VERSION_NUMBER) {v96}; offset 92 (version-valid-for) {v92}; offset 24 (change counter) {cc}")
    print(f"  sha256 with 96-99 = 3053004  {hp}  equal to retired {hp == ret}")
