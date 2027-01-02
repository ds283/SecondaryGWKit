"""handover prompt 29a: the redshifts where the photon temperature is 0.5 and 0.05 GeV, for Q6's class "the crossover" (terms.md B.2).

    python -B crossover.py MODEL OUT.json       (one cosmology a process; OUT is added to)
"""

import json
import sys
from pathlib import Path

import h29a_common as H
import numpy as np
from scipy.optimize import brentq

name, out = H.seam(sys.argv[1]), Path(sys.argv[2])
import p2_backgrounds as p2  # noqa: E402,F401

import c29a_row as R  # noqa: E402

M = R.bundle(sys.argv[1])
GeV = M["units"].GeV
f = lambda u, T: np.log(M["cosmo"].T_photon(float(np.expm1(u))) / (T * GeV))
d = json.loads(out.read_text()) if out.exists() else {}
d[sys.argv[1]] = [float(np.expm1(brentq(f, 20, 36, args=(T,)))) for T in (0.05, 0.5)]
out.write_text(json.dumps(d, indent=1))
print(name, d)
