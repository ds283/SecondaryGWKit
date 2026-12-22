"""
handover prompt 28a: what both parts' scripts share. The successor of prompt 28's `d28_common.py`
(docs/handover/t-stop-depth/scripts/, a record, not edited): the repository's root, the provenance
of a record (every script's SHA-256, prompt 28's imported records' SHA-256, the tree's HEAD and
`git status --short`), the JSON writer, and the stand-ins of prompt 28a §0.2 that live in the
harness's own process:

1. `ExitTimes` -- the exit-time object answers every depth production does not store
   (`z_exit_subh_e0`, and any fractional depth) from production's own
   `_solve_horizon_exit(cosmology, k, offset_subh=N)` at production's default tolerances, and
   forwards everything else to the real `wavenumber_exit_time`. Production stores whole depths
   1-6 only (`WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS`); `z_exit` is depth 0. Prompt 28's
   `ExitAtStop` (z_exit_subh_e3 = max(z_e3, z_init), the user's ruling of 2026-12-18) is applied
   on top of it, unchanged, by importing prompt 28's class.
2. `top_efolds(n)` -- `exact_phase.TOP_EFOLDS` set to a whole number in this process only, never
   in the file. Its value is in the exact phase's settings, so in its cache key: the solves at each
   top are cached apart.

No Ray, no datastore, no lock. Nothing here changes a repository file.
"""

import contextlib
import datetime
import hashlib
import importlib
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def _find_repo(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "main.py").is_file() and (p / ".git").exists():
            return p
    raise RuntimeError(f"d28a_common: no repository root above {start}")


REPO = _find_repo(HERE)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: prompt 28's scripts, imported unchanged as records (their SHA-256 is checked at import)
D28_SCRIPTS = REPO / "docs" / "handover" / "t-stop-depth" / "scripts"
D28_EXPECTED = {
    "d28_common.py": "6297b98cbffdab8989774fe66fe7cd134f9fc98358566474991b248dbf262010",
    "d28_prod.py": "fba1a6511f2eec277172de3cdafee3c65ce2120da68c2e445b4608efb290bc90",
    "d28_cells.py": "e446ec35063dbac7cae923a160fee7186c1563c18eef4df17e28944a68d4ccac",
    "d28_checks.py": "83aaa729fe2c3d3eca9b0e98314b246a1a799cefa1556defba91241cb81cc374",
}
#: the repository files prompt 28's cells import, recorded beside
IMPORTED = (
    "docs/handover/residue-25/scripts/r25_cells.py",
    "docs/handover/b2/scripts/b2_cells.py",
    "docs/handover/realistic_large_x.py",
    "tools/filon_reference.py",
    "docs/handover/collocation-domain/scripts/p2_backgrounds.py",
)

#: prompt 28a's scripts, every one of which a record names by SHA-256
SCRIPTS = (
    "d28a_common.py",
    "d28a_prod.py",
    "d28a_prod_driver.py",
    "d28a_prod_launch.py",
    "d28a_cells.py",
)


def sha256_of(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def check_d28_records() -> dict:
    """Prompt 28's imported scripts must hash as its records say; refuse otherwise."""
    got = {n: sha256_of(D28_SCRIPTS / n) for n in D28_EXPECTED}
    bad = {n: h for n, h in got.items() if h != D28_EXPECTED[n]}
    if bad:
        raise RuntimeError(f"d28a_common: prompt 28's scripts have changed: {bad}")
    return got


def script_hashes() -> dict:
    out = {n: sha256_of(HERE / n) for n in SCRIPTS if (HERE / n).is_file()}
    for n in D28_EXPECTED:
        out[f"t-stop-depth/scripts/{n}"] = sha256_of(D28_SCRIPTS / n)
    for rel in IMPORTED:
        out[rel] = sha256_of(REPO / rel)
    return out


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


# ---------------------------------------------------------------------------------------------
# the stand-ins of prompt 28a §0.2
# ---------------------------------------------------------------------------------------------

#: the attribute prefix of the sub-horizon exit redshifts
SUBH = "z_exit_subh_e"


def depth_name(N: float) -> str:
    """The attribute production would use for depth N: whole numbers as ints (e2, not e2.0)."""
    N = float(N)
    return f"{SUBH}{int(N)}" if N == int(N) else f"{SUBH}{N:g}"


class ExitTimes:
    """
    Stand-in 1 (prompt 28a §0.2): the real exit-time object, forwarding every attribute, except
    that a depth production does not store (`z_exit_subh_e0`, a fractional depth) is answered
    from production's own `_solve_horizon_exit(cosmology, k, offset_subh=N)` at production's
    default tolerances. A stored depth is the stored value. `computed` records what was answered.
    """

    def __init__(self, kx, cosmology):
        self._kx = kx
        self._cosmology = cosmology
        self._cache = {}
        self.computed = {}

    def depth(self, N: float) -> float:
        return getattr(self, depth_name(N))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name.startswith(SUBH):
            try:
                return getattr(self._kx, name)
            except (AttributeError, RuntimeError):
                pass
            N = float(name[len(SUBH) :])
            if name not in self._cache:
                from CosmologyConcepts.wavenumber import _solve_horizon_exit

                self._cache[name] = _solve_horizon_exit(
                    self._cosmology, self._kx.k, offset_subh=N
                )
                self.computed[name] = self._cache[name]
            return self._cache[name]
        return getattr(self._kx, name)


@contextlib.contextmanager
def top_efolds(n):
    """Stand-in 2: exact_phase.TOP_EFOLDS = n in this process only; whole numbers only."""
    if int(n) != n:
        raise ValueError(
            f"TOP_EFOLDS must be a whole number: the settings take int(TOP_EFOLDS), so {n!r} "
            f"would need a production change"
        )
    xp = importlib.import_module("ComputeTargets.exact_phase")
    with mock.patch.object(xp, "TOP_EFOLDS", int(n)):
        assert xp.exact_phase_settings()["top_efolds"] == int(n)
        yield
