"""
handover prompt 29, Parts B and C: what the scripts share. The successor for G of prompt 28a's
d28a_common.py and d28a_prod.py (records, imported unchanged and hash-checked).

- `bundle(name)`: prompt 17's model bundle (p2_backgrounds.model_bundle), with the response grid
  main.py winnows from its source grid (q2q3_geometry._build_state's route, at the bundle's own top; the
  source grid so built is asserted equal to the bundle's, node by node). The bundle's top is prompt 17's
  recorded one. On LambdaCDM it differs from the one main.py's solver returns today, which Part A used, by
  4e-14 relative, and the nodes by up to 3.6e-13.
- `Exit29`: 28a's ExitTimes (prompt section 0.4, item 1), whose `z_exit_subh_e3` answers the
  arrangement's sample limit when one is given.
- `phase_at(...)`: G's exact phase at a whole top (item 2), by production's cached_exact_phase.
- provenance of a record.

No Ray, no datastore, no lock.
"""

import hashlib
import importlib
import json
import os
import socket
import sys
from math import log, log1p
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
D28A = REPO / "docs/handover/t-hand-over-place/scripts"
P17 = REPO / "docs/handover/collocation-domain/scripts"
GEOM = REPO / "docs/handover/g-policy/scripts"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
IMPORTED = {
    D28A / "d28a_common.py": "d446e303",
    D28A / "d28a_prod.py": "2f05fcf3",
    GEOM / "q2q3_geometry.py": "7c6c0d36",
}
for _p, _h in IMPORTED.items():
    assert sha(_p).startswith(_h), f"{_p} is not the record"
sys.path[:0] = [str(REPO), str(HERE), str(D28A), str(P17)]

import d28a_common as C  # noqa: E402

C.check_d28_records()
import d28a_prod as A  # noqa: E402  (28a's; brings prompt 28's d28_prod as A.P)
import numpy as np  # noqa: E402
import p2_backgrounds as p2  # noqa: E402

P = A.P
xp = importlib.import_module("ComputeTargets.exact_phase")
KS = p2.K_INV_MPC
MODELS = ("LambdaCDM", "QCD")
TOPS = (2, 1, 0, -1)


def bundle(name):
    from ComputeTargets.tests.wkb_reference import (
        PRODUCTION_Z_INIT_LAMBDACDM,
        PRODUCTION_Z_INIT_QCD,
        SOURCE_GRID_V2,
        source_grid,
    )
    M = p2.model_bundle(name)
    z_init = PRODUCTION_Z_INIT_QCD if name == "QCD" else PRODUCTION_Z_INIT_LAMBDACDM
    g = source_grid(
        SOURCE_GRID_V2, z_init, z_end=0.1, cosmology=M["cosmo"], k_inv_Mpc=np.array(KS)
    )
    src = sorted(M["grid"], key=lambda z: -z.z)
    mine = [z.z for z in src]
    M["grid_equal"] = mine == sorted((float(z) for z in g.z_values), reverse=True)
    assert M["grid_equal"], "the bundle's source grid is not main.py's default grid"
    prot = set(g.protected_z)
    M["src"] = src
    M["resp"] = sorted(
        M["grid"].winnow(12, protect=[z for z in M["grid"] if z.z in prot]),
        key=lambda z: -z.z,
    )
    return M


class Exit29(C.ExitTimes):
    """28a's exit-time object; `limit` (a redshift) is what z_exit_subh_e3 answers, or None."""

    def __init__(self, kx, cosmology, limit=None):
        super().__init__(kx, cosmology)
        self.limit = limit

    def __getattribute__(self, name):
        if name == "z_exit_subh_e3":
            lim = object.__getattribute__(self, "limit")
            if lim is not None:
                return lim
        return super().__getattribute__(name)


def exits(M, k_inv):
    kw, kx, _ = p2.exit_times(M["cosmo"], M["units"], float(k_inv))
    return kw, kx, Exit29(kx, M["cosmo"])


def efolds(M, k, z):
    return log((1.0 + z) * k / M["model"].functions.Hubble(z))


def phase_at(M, kxs, top, sid=None):
    with C.top_efolds(top):
        return xp.cached_exact_phase(M["model"], kxs, "Gk", M["model"].z_sample, sid)[0]


def provenance(script):
    names = [p for p in sorted(HERE.glob("g29_*.py"))]
    return dict(
        script=str(script),
        script_sha256=sha(script),
        scripts_sha256={p.name: sha(p) for p in names},
        imported_sha256={str(p.relative_to(REPO)): sha(p) for p in IMPORTED},
        host=socket.gethostname(),
        pid=os.getpid(),
        **C.git_state(),
    )


def write_json(path, rec):
    C.write_json(path, rec)
