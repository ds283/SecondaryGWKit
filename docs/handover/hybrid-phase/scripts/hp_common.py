"""
Shared pieces of `handover` prompt 18's measurement: where the outputs go, what every output names,
and the paths to the byte-identical copies of prompts 16's and 17's scripts.

The copies are never edited. Two of their path assumptions do not hold in this layout, and are
handled here, without touching them:

1. ``from_17/cd_common.py`` looks for prompt 16's copies in ``from_17/from_16/``, which does not
   exist; they are in ``scripts/from_16/``. ``scripts/from_16`` is put first on ``sys.path`` (so
   ``import ep_common`` finds the copy), and ``cd_common.FROM_16`` is pointed at it before
   ``p2_backgrounds`` or ``a1_start_depth`` is imported: both take their provenance at import,
   through ``cd_common.provenance``, which reads that name when it is called.
2. ``from_16/ep_common.py`` reads prompt 16's committed outputs from an ``out/`` beside its own
   directory, and ``from_17/cd_common.py`` finds the repository from its own depth, which is one
   level deeper here. ``cd_common.EXACT_PHASE_OUT`` is set to ``docs/handover/exact-phase/out/``
   and ``ep_common.OUT`` pointed at it, read-only (``cd_common.use_exact_phase_out``);
   ``cd_common.OUT`` is set to None. Nothing here writes through either copy's ``OUT``.

Nothing here changes production. No Ray is started, no store is opened, no lock is taken.
"""

import hashlib
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROM_16 = HERE / "from_16"
FROM_17 = HERE / "from_17"
RECORDS = HERE.parent
OUT = RECORDS / "out"
REPO = RECORDS.parents[2]
EXACT_PHASE_OUT = REPO / "docs" / "handover" / "exact-phase" / "out"
COLLOCATION_OUT = REPO / "docs" / "handover" / "collocation-domain" / "out"

for _p in (FROM_17, FROM_16):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
# from_16 must win for ep_common, s03_K, s04_Kc; from_17 has no file of those names
assert sys.path[0] == str(FROM_16)

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import cd_common as cd  # noqa: E402

cd.FROM_16 = FROM_16
# cd_common derives the repository from its own directory's depth, which is one deeper here
cd.EXACT_PHASE_OUT = EXACT_PHASE_OUT
cd.OUT = None  # nothing writes through the copy's OUT
cd.use_exact_phase_out()

import ep_common as ep  # noqa: E402

assert Path(ep.__file__).resolve().parent == FROM_16
assert ep.OUT == EXACT_PHASE_OUT

#: the K_c tolerances (prompt 17's), and K's (prompt 16's)
KC_TOLS = (1.0e-10, 1.0e-11)
K_TOLS = (1.0e-10, 1.0e-11)
KC_DEGREES = (24, 32)
#: a hybrid setting is (K_c degree, K_c tol, K tol)
SETTINGS = tuple((d, tc, tk) for d in KC_DEGREES for tc in KC_TOLS for tk in K_TOLS)
#: the variant of terms.md §4: K with the tolerance on p scaled by 1/(2 alpha_lead), at (24, 1e-11)
VARIANT_SETTINGS = tuple((24, 1.0e-11, tk, "q") for tk in K_TOLS)


def skey(s):
    if len(s) == 4:
        d, tc, tk, v = s
        return f"{d}:{tc:g}:{tk:g}:{v}"
    d, tc, tk = s
    return f"{d}:{tc:g}:{tk:g}"


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _locate(name):
    for d in (HERE, FROM_16, FROM_17):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(name)


def launch_provenance(script_path, imports=()) -> dict:
    """Taken once, at launch: the script's SHA-256 and those of what it imports."""
    names = ["hp_common.py"] + list(imports)
    shas = {}
    for n in names:
        p = _locate(n)
        shas[str(p.relative_to(HERE))] = sha256_of(p)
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


def write_json(name: str, payload: dict, prov: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    body = {"provenance": prov} | payload
    path.write_text(json.dumps(body, indent=1, default=_json_default) + "\n")
    return path


def write_text(name: str, lines, prov: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text("\n".join(header(name, prov) + list(lines)) + "\n")
    return path
