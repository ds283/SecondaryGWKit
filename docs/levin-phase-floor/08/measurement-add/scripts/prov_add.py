"""levin-phase-floor prompt 08 Part A (section 2): provenance for every output of this Part. New in 08 Part A,
(prompt 08 addendum: copied as prov_add.py, changed only where marked "prompt 08 addendum": the worktree is the
addendum's, at the dispatch SHA 6afe63f6; ROOT is the addendum's records directory; PARTA is Part A's records, read only.)
after 07d Part A''s prov.py (a record).

Every output's header carries: the writing script's SHA-256, each input's SHA-256 (where cheap; the census's region
pickles and checkpoint are named by path and size, their SHA-256 being certified by 07d's census KEPT list and the
orchestrator's check at the marker), the worktree's HEAD and status, the main checkout's HEAD and status, the host and
the time (README section 5 rule 5). Git is read with --no-optional-locks.
"""

import datetime
import hashlib
import socket
import subprocess
from pathlib import Path

TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-6afe63f")  # prompt 08 addendum
TREE_SHA = "6afe63f65d16a241f30279250678a398c9642ac7"  # prompt 08 addendum: the dispatch SHA; code 07d's (2e6fee05)
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
ROOT = MAIN / "var" / "levin-phase-floor-08" / "measurement-add"  # prompt 08 addendum
PARTA = MAIN / "var" / "levin-phase-floor-08" / "measurement"  # prompt 08 addendum: Part A's records, read only
TREE_LQ = TREE / "AdaptiveLevin" / "levin_quadrature.py"
TREE_LQ_SHA = "90e2cd3a"  # prefix, checked by check_module(); 07d's module
CENSUS_RUN = MAIN / "var" / "runs" / "levin-phase-floor-07d-census-20261125T131837"
CENSUS_DIR = MAIN / "var" / "levin-phase-floor-07d" / "census"  # 07d's census records and harness: read only
A2_DIR = MAIN / "var" / "levin-phase-floor-07d" / "measurement-a2"  # Part A' records: read only
PARTA_07D = MAIN / "var" / "levin-phase-floor-07d" / "measurement"  # 07d Part A records: read only
REFS7_DIR = MAIN / "var" / "levin-phase-floor-07d" / "refs7"
DIAG5_DIR = MAIN / "var" / "levin-phase-floor-07d" / "diag5"
SCRATCH_COPY = MAIN / "var" / "levin-phase-floor-06" / "wider" / "state" / "a3v2_copy"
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
