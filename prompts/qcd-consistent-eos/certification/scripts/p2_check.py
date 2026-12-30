"""qcd-consistent-eos prompt 04 (P2): the shape of each new store, read from its reading: redshift and
wavenumber rows, source nodes, response redshifts, source integrals, `ep_junction_efolds` in the two WKB
classes, and the WKB piece counts. Then the cosmologies' own declared break points, asked of the code
(Ray-free, in the tree on PYTHONPATH).

Usage: PYTHONPATH=. p2_check.py NAME=READING ..."""

import collections
import io
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "prompts/perturbation-sound-speed/certification/scripts"))
from rdlib import Reading

W = ("TkWKBIntegration", "GkWKBIntegration")
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    R = Reading(path, {"BackgroundModel", "QuadSourceIntegral", *W})
    print(f"# {name}: {path}\n#   sha256 {R.sha256}")
    print(f"redshift rows {len(R.rec['redshift'])}")
    values = collections.Counter(p for p, *_ in R.table("BackgroundModel", "BackgroundModelValue"))  # fmt: skip
    print(f"BackgroundModelValue rows (source redshifts) {sum(values.values())}")
    qsi = R.rec["QuadSourceIntegral"]
    print(f"distinct response redshifts in QuadSourceIntegral {len({R.leaves('QuadSourceIntegral', d)['z_response'] for d in qsi})}")  # fmt: skip
    print(f"QuadSourceIntegral rows {len(qsi)}")
    for c in W:
        rows = R.rows(c)
        seen = collections.Counter(v["ep_junction_efolds"] for v in rows.values())
        pieces = sum(1 for _ in R.table(c, c.replace("Integration", "Piece")))
        print(f"{c}: {len(rows)} rows, ep_junction_efolds {dict(seen)}, pieces {pieces}")

from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import QCD_Consistent_Cosmology
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import Planck2018
from Units import Mpc_units

out, sys.stdout = sys.stdout, io.StringIO()
made = [(kind.__name__, kind(0, Mpc_units(), Planck2018(), max_z=1e20)) for kind in (QCD_Cosmology, QCD_Consistent_Cosmology)]  # fmt: skip
sys.stdout = out
print("# declared break points between z = 250 and 1e19, kind='all'")
for label, c in made:
    cuts = c.integration_break_points(250.0, 1e19, kind="all")
    print(f"{label}: {len(cuts)}")
