"""
handover prompt 28: what both parts' scripts share -- the repository's root, the provenance of a
record (every script's SHA-256, the tree's HEAD and `git status --short`), and the JSON writer.

No Ray, no datastore, no lock. Nothing here changes a repository file.
"""

import datetime
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_repo(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "main.py").is_file() and (p / ".git").exists():
            return p
    raise RuntimeError(f"d28_common: no repository root above {start}")


REPO = _find_repo(HERE)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: prompt 28's scripts, every one of which a record names by SHA-256
SCRIPTS = (
    "d28_common.py",
    "d28_prod.py",
    "d28_prod_driver.py",
    "d28_prod_launch.py",
    "d28_cells.py",
)


def sha256_of(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def script_hashes() -> dict:
    return {n: sha256_of(HERE / n) for n in SCRIPTS if (HERE / n).is_file()}


def git_state() -> dict:
    def run(args):
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", *args],
                cwd=str(REPO),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            return f"<git failed: {exc}>"

    return {
        "tree_head": run(["rev-parse", "HEAD"]).strip(),
        "tree_status_short": run(["status", "--short"]),
    }


def provenance(script) -> dict:
    return {
        "script": str(Path(script).resolve()),
        "scripts_sha256": script_hashes(),
        "host": socket.gethostname(),
        "python": sys.version,
        "pid": os.getpid(),
        "when": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **git_state(),
    }


def _default(o):
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def _clean(o):
    """JSON has no inf or nan: write them as strings, so that the file is strict JSON."""
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return repr(o)
        return o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path, record) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(_clean(json.loads(json.dumps(record, default=_default))), handle)
    os.replace(tmp, path)


class ExitAtStop:
    """
    Prompt 28 §0.1, as the user decided it (2026-12-18): the exit-time object the producer is
    given. Every attribute is the real object's, except `z_exit_subh_e3`, which is
    max(z_e3, z_init): z_e3 exactly for a stop at or below z_e3, so nothing changes there, and
    z_init above it, so that the guard at `TkWKBIntegration.py:522` admits the grid's nodes below
    z_init, the WKB row's top the remedy would give `main.py:1599`.
    """

    def __init__(self, kx, z_init: float):
        self._kx = kx
        self.z_exit_subh_e3 = max(float(kx.z_exit_subh_e3), float(z_init))

    def __getattr__(self, name):
        return getattr(self._kx, name)
