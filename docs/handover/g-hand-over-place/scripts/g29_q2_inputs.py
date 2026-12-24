"""
handover prompt 29, control (b): prompt 23's own inputs for one of its Q2 cells, by its ge_common.G_inputs
unchanged (Part 4's nodes, band, off-node sources, z_R and tight references), as JSON on stdout. A process
of its own, because prompt 23's scripts import their own copies of prompt 17's modules.

    python -B g29_q2_inputs.py MODEL K_INV
"""

import contextlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "docs/handover/g-exact-phase/scripts")]
with contextlib.redirect_stdout(io.StringIO()):
    import ge_common as ge

    M = ge.p2.model_bundle(sys.argv[1])
    inp = ge.G_inputs(M, ge.k_setup(M, float(sys.argv[2])), with_ref=True)
print(json.dumps(dict(z_R=inp["z_R"], d_nodes=inp["d_nodes"], offs_band=inp["offs_band"],
                      ref=[[z, v] for z, v in inp["ref"].items()])))
