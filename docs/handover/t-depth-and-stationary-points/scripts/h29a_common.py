"""
handover prompt 29a: what its scripts share. The three cosmologies by their full names, the seam that puts QCD_Consistent
where prompt 28a's and 29's harnesses build QCD_Cosmology, the hashes of everything imported, and provenance.

The seam is docs/handover/plan-checks-2027-01-01/t_cell.py's: the class, by qcd-consistent-eos's own `use`, and the grid's top
(wkb_reference.PRODUCTION_Z_INIT_QCD), computed from the cosmology by third_cosmology.model_of. The harnesses then call the
cosmology "QCD". Each cosmology keeps its own junction: exact_phase reads it from the cosmology, and seam() checks it.

Nothing here opens a store, starts Ray or writes in the repository. All the harness's output is under var/handover-29a/ or a run
directory.
"""

import contextlib
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = next(p for p in HERE.parents if (p / "main.py").is_file() and (p / ".git").exists())
SHA_DISPATCH = "d008e9732421add3024273322305c5f8e7725cd1"
MODELS = ("LambdaCDM", "QCD_Cosmology", "QCD_Consistent")
JUNCTION = {"LambdaCDM": 5, "QCD_Cosmology": 5, "QCD_Consistent": 6}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

D28A = REPO / "docs/handover/t-hand-over-place/scripts"
D29 = REPO / "docs/handover/g-hand-over-place/scripts"
#: imported unedited -> SHA-256 (gate/hashes.txt)
IMPORTED = {
    "docs/handover/t-hand-over-place/scripts/d28a_common.py": "d446e3032230f736c477bd94e8952b3ed2792f826636b6c5f546678f0bec2e46",
    "docs/handover/t-hand-over-place/scripts/d28a_prod.py": "2f05fcf3a5e660bf46ff40289deb5ca7b38fa0ba75321b13a9bd08e59c4d4d36",
    "docs/handover/collocation-domain/scripts/p2_backgrounds.py": "03a0ecc09ea09371b95c00df0c74fa4013dc210fea7abdeab1555b3340e44025",
    "prompts/qcd-consistent-eos/measure_cosmology.py": "41c29507a108e466513210ea006db30724d4d68de6ea8368d31ed58739a5ac6b",
    "prompts/qcd-consistent-eos/plan-checks/third_cosmology.py": "b008ae18af83e006a7e0f0a746c8a6abb36ce810dcc4f8d2a4a1352dbd9fa1da",
    "docs/handover/plan-checks-2027-01-01/t_cell.py": "9ff96af5601efdf89203c7206bfa2aafdd788ae96435ad14c6763980e125ba5f",
    "tools/filon_reference.py": "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be",
}
for _p, _h in IMPORTED.items():
    if sha(REPO / _p) != _h:
        raise RuntimeError(f"h29a_common: {_p} is not the record")
for _p in (D28A, REPO / "docs/handover/collocation-domain/scripts", REPO / "prompts/perturbation-sound-speed",
           REPO / "prompts/qcd-consistent-eos", REPO / "prompts/qcd-consistent-eos/plan-checks", REPO):  # fmt: skip
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_seam = None


def seam(name):
    """Make the harnesses' "QCD" this cosmology, once per process. Returns the harnesses' name for it."""
    global _seam
    if name not in MODELS:
        raise ValueError(name)
    if _seam not in (None, name):
        raise RuntimeError(f"this process already holds {_seam}")
    if _seam is None and name == "QCD_Consistent":
        import measure_cosmology
        import third_cosmology

        measure_cosmology.use(name)
        with contextlib.redirect_stdout(io.StringIO()):
            third_cosmology.model_of(name)
    _seam = name
    return "LambdaCDM" if name == "LambdaCDM" else "QCD"


def check_junction(name, cosmology):
    from ComputeTargets.exact_phase import exact_phase_settings

    j = exact_phase_settings(cosmology)["junction_efolds"]
    if j != JUNCTION[name] or type(cosmology).__name__ != {"LambdaCDM": "LambdaCDM", "QCD_Cosmology": "QCD_Cosmology", "QCD_Consistent": "QCD_Consistent_Cosmology"}[name]:
        raise RuntimeError(f"{name}: junction {j}, class {type(cosmology).__name__}")
    return j


def git_state():
    run = lambda *a: subprocess.run(["git", "--no-optional-locks", *a], cwd=REPO, capture_output=True, text=True, check=False).stdout
    return dict(git_sha=run("rev-parse", "HEAD").strip(), git_status=run("status", "--short"))


def provenance(script):
    return dict(
        script=Path(script).name,
        script_sha256=sha(script),
        scripts_sha256={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        imported_sha256=IMPORTED,
        host=socket.gethostname(),
        python=sys.version.split()[0],
        pid=os.getpid(),
        **git_state(),
    )


def clean(o):
    """JSON without inf or nan, and with numpy's numbers as Python's."""
    import math

    import numpy as np

    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o if isinstance(o, (str, int, float, bool, type(None))) else repr(o)


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(record)))
    os.replace(tmp, path)
