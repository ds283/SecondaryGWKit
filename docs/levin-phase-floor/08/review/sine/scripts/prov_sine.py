"""levin-phase-floor 08 Part C, sine-component leaf measurement: provenance for every output. New here, after Part A's
prov08.py (var/levin-phase-floor-08/measurement/scripts/prov08.py, a record), changed in its paths and constants.

Every output's header carries: the writing script's SHA-256, each input's SHA-256 (where cheap; the census's checkpoint
and region pickles are named by path and size, their SHA-256 being in out/protected_before.txt and certified by the
census's out/census_run_files.sha256), the worktree's HEAD and status, the main checkout's HEAD and status, the host
and the time. Git is read with --no-optional-locks.
"""

import datetime
import hashlib
import socket
import subprocess
from pathlib import Path

TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")
TREE_SHA = "2fe8c438e754b73642c482762c6b0c369f0c2a59"  # the dispatch SHA; code 51ed6f69 (VKDH5)
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
ROOT = MAIN / "var" / "levin-phase-floor-08" / "review" / "sine"
TREE_LQ = TREE / "AdaptiveLevin" / "levin_quadrature.py"
TREE_LQ_SHA = "b472367d"  # prefix, checked by check_module(); 08's module (51ed6f69)
TREE_QSI_SHA = "9bf305e2"  # prefix of ComputeTargets/QuadSourceIntegral.py at 51ed6f69
CENSUS_RUN = MAIN / "var" / "runs" / "levin-phase-floor-08-census-20261202T184219"  # read only
CENSUS_CKPT_SHA = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
CENSUS_DIR = MAIN / "var" / "levin-phase-floor-08" / "census"  # read only
PARTA = MAIN / "var" / "levin-phase-floor-08" / "measurement"  # read only
PARTA2 = MAIN / "var" / "levin-phase-floor-08" / "measurement-add"  # read only
SCRATCH_COPY = MAIN / "var" / "levin-phase-floor-06" / "wider" / "state" / "a3v2_copy"  # read only
PY = str(MAIN / "venv" / "bin" / "python")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def H(x):
    return None if x is None else float(x).hex()


def _git(repo, *args):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True,
                          text=True).stdout.strip()


def check_module(LQ):
    s = sha256(LQ.__file__)
    if Path(LQ.__file__).resolve() != TREE_LQ.resolve() or not s.startswith(TREE_LQ_SHA):
        raise SystemExit(f"the module is not the tree's: {LQ.__file__} {s}")
    return s


def header_dict(script, inputs=(), named=()):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    d = {"written": now, "host": socket.gethostname(), "script": str(Path(script).resolve()),
         "script_sha256": sha256(script)}
    for repo, tag in ((TREE, "tree"), (MAIN, "main")):
        st = _git(repo, "status", "--short")
        d[f"{tag}_head"] = _git(repo, "rev-parse", "HEAD")
        d[f"{tag}_status_empty"] = not st
    d["inputs"] = {str(p): sha256(p) for p in inputs}
    d["inputs_named"] = {str(p): Path(p).stat().st_size for p in named}
    return d
