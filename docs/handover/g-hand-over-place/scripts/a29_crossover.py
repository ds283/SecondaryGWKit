"""handover prompt 29, Part A: where the crossover of the mixed consumed rows sits, and what the
shallowest phase row of each k holds under joined(N)/N. From the saved coverage. Reads only.
    a29_crossover.py RUN_DIR"""

import gzip
import json
import sys
from collections import defaultdict
from math import log1p

for s in ("prod-lcdm", "prod-qcd"):
    pre = f"{sys.argv[1]}/arrangements_{s}"
    meta = {m["k"]: m["zN"] for m in json.load(open(pre + ".json"))["results"]}
    f = gzip.open(pre + ".jsonl.gz", "rt")
    sz = json.loads(next(f))["source_z"]
    cr, first = defaultdict(list), defaultdict(dict)
    for line in f:
        r = json.loads(line)
        a, z = r["arr"], meta[r["k"]]
        if r["type"] == "mixed" and r["consumed"] and not a.startswith("ctl"):
            cr[a].append((log1p(r["cross"]) - log1p(z["0.0"]), r["quality"]))
        if a.startswith("joined") and a.endswith("/N") and r["type"] == "WKB":
            zz = z[str(float(a[7:-3]))]
            if r["z_r"] > first[a].get(r["k"], (0,))[0]:
                first[a][r["k"]] = (r["z_r"], sum(x < zz for x in sz[: r["last"] + 1]), r["last"] + 1)
    print(s)
    for a, v in cr.items():
        x, m = [c for c, _ in v], [c for c, q in v if q == "minimal"]
        print(f"  {a}: crossover, log(1+z) above z_e0: {min(x):.2f} to {max(x):.2f}; of minimal rows "
              f"{f'{min(m):.2f} to {max(m):.2f}' if m else '-'}; inside the horizon {sum(c < 0 for c in x)} of {len(x)}")
    for a, d in first.items():
        n = [v[1] for v in d.values()]
        print(f"  {a}: shallowest phase row of each k: sources below z_eN {min(n)} to {max(n)}; k with fewer than 5: "
              f"{sum(x < 5 for x in n)}; least seeded {min(v[2] - v[1] for v in d.values())}")
