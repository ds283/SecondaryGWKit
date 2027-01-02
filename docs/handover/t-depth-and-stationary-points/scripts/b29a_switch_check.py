"""handover prompt 29a: Part B's switch nodes of T (b29a_k.py's stops) against Part A's cells', every cosmology, k and depth both have.   b29a_switch_check.py TABLES CELLS OUT"""

import json
import sys
from pathlib import Path

import h29a_common as H
import numpy as np

S = dict(compared=0, equal=0, differ=[])
for m in H.MODELS:
    for i in range(50):
        M = json.loads(str(np.load(f"{sys.argv[1]}/{m}__{i:02d}.npz")["meta"]))
        f = Path(sys.argv[2]) / f"{m}__{M['k_inv_Mpc']:.6e}.json"
        if not f.is_file():
            continue
        for p in json.loads(f.read_text())["points"]:
            key = "today" if p["today"] else f"{p['N_fixed']:g}" if p["kind"] == "fixed" else None
            if key in M["stops"]:
                a, b = M["stops"][key], (p["z"], p["switch"]["z_sw"])
                S["compared"] += 1
                S["equal"] += int(a[1] == b[1])
                if a[1] != b[1]:
                    S["differ"].append([m, i, key, a, b, p["switch"]["z_above_sw"]])
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[3], S)
print(S["compared"], S["equal"], S["differ"][:5])
