"""
Shared pieces of `handover` prompt 19's measurement: where the outputs go, what every output names,
and the paths to the byte-identical copies of prompt 18's scripts (``from_18/``, which holds
prompt 16's and 17's copies inside it, layout kept).

The copies are never edited. ``from_18/hp_common.py`` derives its records directory, its ``out/``
and the repository from its own depth, which is one level deeper here than where it was written.
Importing it is harmless: at import it only puts ``from_18/from_16`` and ``from_18/from_17`` on
``sys.path`` (correct here, the layout is kept), points ``cd_common.FROM_16`` at ``from_18/from_16``
(correct) and sets two read-only paths to prompt 16's outputs that are wrong here. Nothing in
prompt 19 reads through them. After import, this module points them at the right places again:
``hp.REPO``, ``hp.EXACT_PHASE_OUT``, ``hp.COLLOCATION_OUT``, ``cd.EXACT_PHASE_OUT``, ``ep.OUT``;
and ``hp.OUT`` at this prompt's ``out/``. No copy is written through any of them.

Nothing here changes production. No Ray is started, no store is opened, no lock is taken.
"""

import hashlib
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROM_18 = HERE / "from_18"
RECORDS = HERE.parent
OUT = RECORDS / "out"
REPO = RECORDS.parents[2]
P18_OUT = REPO / "docs" / "handover" / "hybrid-phase" / "out"

if str(FROM_18) in sys.path:
    sys.path.remove(str(FROM_18))
sys.path.insert(0, str(FROM_18))

import hp_common as hp  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import cd_common as cd  # noqa: E402
import ep_common as ep  # noqa: E402

assert Path(hp.__file__).resolve().parent == FROM_18
assert Path(ep.__file__).resolve().parent == FROM_18 / "from_16"
assert Path(cd.__file__).resolve().parent == FROM_18 / "from_17"

# the copy's path arithmetic is one level off here; point its read-only paths at the right places
hp.REPO = REPO
hp.EXACT_PHASE_OUT = REPO / "docs" / "handover" / "exact-phase" / "out"
hp.COLLOCATION_OUT = REPO / "docs" / "handover" / "collocation-domain" / "out"
hp.OUT = OUT
cd.EXACT_PHASE_OUT = hp.EXACT_PHASE_OUT
cd.OUT = None
ep.OUT = hp.EXACT_PHASE_OUT

#: prompt 18's eight settings (K_c degree, K_c tol, K tol), and its reference setting
SETTINGS = hp.SETTINGS
REF_SETTING = (24, 1.0e-11, 1.0e-11)
#: Part 3's two settings (prompt §2.5)
P3_SETTINGS = ((24, 1.0e-11, 1.0e-11), (32, 1.0e-10, 1.0e-10))
skey = hp.skey


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _locate(name):
    for d in (HERE, FROM_18, FROM_18 / "from_16", FROM_18 / "from_17"):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(name)


def launch_provenance(script_path, imports=()) -> dict:
    """Taken once, at launch: the script's SHA-256 and those of what it imports."""
    names = ["bp_common.py", "hp_common.py"] + list(imports)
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
