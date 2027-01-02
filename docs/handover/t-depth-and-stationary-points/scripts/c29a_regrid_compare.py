"""handover prompt 29a, state/terms-addition-2.md: Part B's LambdaCDM count and the LambdaCDM sample, as made and made again on the row route's responses.   c29a_regrid_compare.py NEW_COUNT_DIR NEW_SAMPLE_DIR OUT [OLD_COUNT_DIR]"""

import gzip
import json
import sys
from pathlib import Path

import h29a_common as H
import numpy as np

a, b = (json.load(gzip.open(f"{d}/LambdaCDM.json.gz", "rt")) for d in (sys.argv[4] if len(sys.argv) > 4 else H.WORK / "out/count", sys.argv[1]))
# neither count need hold the same places: compare those of the second
places = sorted({p["place"] for p in b["points"]})
pa, pb = ([p for p in d["points"] if p["place"] in places] for d in (a, b))
what = ("place", "k", "q", "r", "group", "kind", "rows", "first_row", "last_row")
same = len(pa) == len(pb) and all(all(x[w] == y[w] for w in what) for x, y in zip(pa, pb))
S = dict(places=places, points=[len(pa), len(pb)], same_points_and_rows=same, largest_u_difference=max(abs(x["u"] - y["u"]) for x, y in zip(pa, pb)), triangles=[a["triangles"], b["triangles"]], rows_all=[a["rows_all"], b["rows_all"]],
         nearest_root_to_a_response=min(float(np.min(np.abs(np.log1p(a["responses"]) - p["u"]))) for p in pa))  # fmt: skip
new = Path(sys.argv[2])
diff = {}
for f in sorted((H.WORK / "sample").glob("LambdaCDM__*.json")):
    x, y = json.loads(f.read_text()), json.loads((new / f.name).read_text())
    for k in ("cls", "k", "q", "r", "index", "group", "regime", "far", "nth"):
        if x[k] != y[k]:
            diff.setdefault(f.stem, []).append(k)
    if abs(x["u"] - y["u"]) > 1e-9 or abs(x["z_r"] / y["z_r"] - 1) > 1e-11 or len(x["exact"]) != len(y["exact"]):
        diff.setdefault(f.stem, []).append("u, z_r or exact")
S["sample_calls_that_differ"] = diff
S["provenance"] = H.provenance(__file__)
H.write_json(sys.argv[3], S)
print({k: v for k, v in S.items() if k != "provenance"})
