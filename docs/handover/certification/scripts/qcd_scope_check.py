"""handover prompt 24 §2.3: before Q-b, check Ray-free, at the after tree, that each of the QCD scope's three k has
a T and a G WKB range that contains at least one of QCD's declared points. Uses prompt 22/23's own harness
(te_common / ge_common) for the facts: p2.k_facts gives the numerical stops that anchor the WKB ranges
(T_stop, G_stop); the range runs from that stop down to M['z_bot']. A point counts if strictly inside.
Run from the after worktree root: PYTHONPATH=. ./venv/bin/python <this file>
"""
import sys
from math import expm1
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "docs/handover/g-exact-phase/scripts"))
import ge_common as ge  # noqa
import numpy as np

te = ge.te
ks = np.logspace(np.log10(3.6405e6), np.log10(3e8), 3).tolist()
M = te.p2.model_bundle("QCD")
bps = ge.declared_points(M)
zp = [expm1(u) for u in bps]
print("declared points z =", zp, " z_bot =", M["z_bot"], " z_hi =", M["z_hi"])
for k in ks:
    F = te.p2.k_facts(M, k)
    out = {}
    for lab, key in (("T", "T_stop"), ("G", "G_stop")):
        z_stop = F[key]["z"]
        inside = [z for z in zp if M["z_bot"] < z < z_stop]
        out[lab] = (z_stop, inside)
    print(f"k = {k!r}: " + "; ".join(f"{lab} stop z={v[0]:.6g}, points inside {['%.5g' % z for z in v[1]]} (n={len(v[1])})" for lab, v in out.items()))
