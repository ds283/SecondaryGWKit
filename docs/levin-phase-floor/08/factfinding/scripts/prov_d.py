"""levin-phase-floor prompt 08 Part D: provenance for Part D's own scripts (README section 5 rule 5). New in Part D.

header_d(script, title, inputs): the SHA-256 of the script and of each input, the worktree's HEAD (read with
--no-optional-locks), the module SHA-256s, the time and host.
"""

import datetime
import hashlib
import platform
import subprocess
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-5034f45")
FF = MAIN / "var/levin-phase-floor-08/factfinding"
RUN08 = MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219"
CHECKPOINT08_SHA256 = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
LQ_SHA256 = "b472367d"  # prefix; levin_quadrature.py at 51ed6f69
QSI_SHA256 = "9bf305e2"  # prefix; QuadSourceIntegral.py at 51ed6f69


def sha256(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            d.update(b)
    return d.hexdigest()


def git_head():
    return subprocess.run(["git", "--no-optional-locks", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def header_d(script, title, inputs=()):
    script = Path(script).resolve()
    return {
        "title": title,
        "script": str(script), "script_sha256": sha256(script),
        "inputs": {str(p): sha256(p) for p in inputs},
        "git_head": git_head(),
        "levin_quadrature_sha256": sha256(WT / "AdaptiveLevin/levin_quadrature.py"),
        "QuadSourceIntegral_sha256": sha256(WT / "ComputeTargets/QuadSourceIntegral.py"),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
    }
