"""
Shared pieces of `handover` prompt 17's measurement: where the outputs go, what every output names,
and the path to prompt 16's solver, copied byte-identical into ``from_16/``.

Nothing here changes production. No Ray is started, no store is opened, no lock is taken.

Prompt 16's copies are imported from ``from_16/``. Their own ``ep_common.OUT`` points at
``scripts/out``, which does not exist here; the scripts of this prompt never write through it. Where
a copy reads prompt 16's committed outputs (``s01_references.json`` for x_prod and
``s02_control_and_Lx.json`` for the residual-table cost), it reads them from
``docs/handover/exact-phase/out/``, read-only, through ``use_exact_phase_out``.
"""

import hashlib
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROM_16 = HERE / "from_16"
RECORDS = HERE.parent
OUT = RECORDS / "out"
REPO = RECORDS.parents[2]
EXACT_PHASE_OUT = REPO / "docs" / "handover" / "exact-phase" / "out"

if str(FROM_16) not in sys.path:
    sys.path.insert(0, str(FROM_16))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import ep_common as ep  # noqa: E402

#: the two solver tolerances (terms.md §1)
TOLS = (1.0e-10, 1.0e-11)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def use_exact_phase_out():
    """Point the copies' ep_common.OUT at prompt 16's committed outputs, for reading only."""
    ep.OUT = EXACT_PHASE_OUT


def provenance(script_path, imports=()) -> dict:
    """Every output names its script's SHA-256 (taken at launch), and those of what it imports."""
    names = ["cd_common.py"] + list(imports)
    shas = {}
    for n in names:
        p = HERE / n if (HERE / n).exists() else FROM_16 / n
        shas[n] = sha256_of(p)
    return {
        "script": Path(script_path).name,
        "script_sha256": sha256_of(script_path),
        "imports_sha256": shas,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mpmath": mp.__version__,
        "platform": platform.platform(),
    }


def launch_provenance(script_path, imports=()):
    """Taken once, at launch, and carried into the outputs: a later edit cannot re-stamp them."""
    return provenance(script_path, imports)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Fraction):
        return str(o)
    if isinstance(o, mp.mpf):
        return mp.nstr(o, 20)
    raise TypeError(f"not JSON-serialisable: {type(o)}")


def write_json(name: str, payload: dict, prov: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    body = {"provenance": prov} | payload
    path.write_text(json.dumps(body, indent=1, default=_json_default) + "\n")
    return path


def header(name: str, prov: dict):
    head = [
        f"# {name}",
        f"# script {prov['script']} sha256 {prov['script_sha256']}",
    ]
    for n, s in prov["imports_sha256"].items():
        head.append(f"# imports {n} sha256 {s}")
    head.append(
        f"# python {prov['python']} numpy {prov['numpy']} scipy {prov['scipy']} mpmath {prov['mpmath']}"
    )
    head.append("")
    return head


def write_text(name: str, lines, prov: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text("\n".join(header(name, prov) + list(lines)) + "\n")
    return path
