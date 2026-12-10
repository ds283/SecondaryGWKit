"""levin-phase-floor prompt 09 Part A: provenance for Part A's own scripts (README section 5 rule 5). After Part D's
prov_d.py (docs/levin-phase-floor/08/factfinding/scripts/prov_d.py), with 09's paths.

header_09(script, title, inputs): the SHA-256 of the script and of each input, the worktree's HEAD and status (read
with --no-optional-locks), the module SHA-256s, the time and host.
"""

import datetime
import hashlib
import platform
import subprocess
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80")
WT_SHA = "9380f808b59c565d8ba6b6e15b48180e30321bd4"
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
FF = MAIN / "var/levin-phase-floor-08/factfinding"  # Part D's records, read only
RUN08 = MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219"  # 08's census, read only
CHECKPOINT08_SHA256 = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
INDEX_SHA256 = {  # Part D's index, docs/levin-phase-floor/08/factfinding/KEPT_ON_MAC_STUDIO.txt
    "calls.jsonl": "467cb55ebead2eeaccb4419c646d5f7f1ce3f9c9d89e263789d0ae6cff632321",
    "rows.jsonl": "5e608395e02671be979097c7f7d17c4ee3de67513f8a2a24cf64bcce9b1ac9f4",
    "leaves.json": "a5879c5ba11a320f61620c9f73391ecb8ff4f796301a0425c1764d429addd0dd",
}
ROWS_JSON = MEAS / "state/rows.json"  # copied from Part D's state/rows.json
ROWS_JSON_SHA256 = "aa523d283f1dae26a5127434557ea04ca8217f8c4de058a7d415d736f17f6417"
COPY = MAIN / "var/levin-phase-floor-09/a3v2_copy"


def sha256(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            d.update(b)
    return d.hexdigest()


def git(*a):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(WT), *a], capture_output=True,
                          text=True).stdout.strip()


def header_09(script, title, inputs=()):
    script = Path(script).resolve()
    return {
        "title": title,
        "script": str(script), "script_sha256": sha256(script),
        "inputs": {str(p): sha256(p) for p in inputs},
        "git_head": git("rev-parse", "HEAD"), "git_status_short": git("status", "--short"),
        "levin_quadrature_sha256": sha256(WT / "AdaptiveLevin/levin_quadrature.py"),
        "QuadSourceIntegral_sha256": sha256(WT / "ComputeTargets/QuadSourceIntegral.py"),
        "simple_quadrature_sha256": sha256(WT / "Quadrature/simple_quadrature.py"),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
    }
