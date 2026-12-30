"""Seconds for each production source integral, from the readings of the store consistent-eos-04-consistent (Mac Studio, --cpus 6):
python levin_times.py var/qcd-consistent-eos-04/readings/C.jsonl.gz"""

import gzip, json, sys, re
import numpy as np

f = gzip.open(sys.argv[1], "rt")
R = []
h = lambda v: float.fromhex(v) if isinstance(v, str) else (np.nan if v is None else v)
for l in f:
    if '"QuadSourceIntegral"' not in l[:40]:
        continue
    d = json.loads(l)
    if d["t"] == "class":
        c = d["columns"]
        continue
    if d["t"] != "row":
        continue
    v = d["v"]
    g = re.search(
        r"-k([\d.e+]+)-q([\d.e+]+)-r([\d.e+]+)-zresponse([\d.e+]+)-", v[1][1]
    ).groups()
    at = lambda n: h(v[c.index(n)])
    R.append(
        [
            *map(float, g),
            at("compute_time"),
            at("analytic_compute_time"),
            at("WKB_Levin_elapsed"),
            at("WKB_Levin_evaluations"),
        ]
    )
R = np.array(R)
print(len(R), "rows")
print("k, q, r | z_r: seconds in compute_time less the analytic check")
for key in sorted({tuple(r[:3]) for r in R}):
    s = R[(R[:, :3] == key).all(1)]
    s = s[np.argsort(-s[:, 3])]
    k = key[0]
    pick = []
    for x in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        z = 4.6e5 * k / x
        if z < 250:
            continue
        r = s[np.argmin(abs(np.log(s[:, 3] / z)))]
        pick.append(f"x~{x:.0e}: {r[4]-r[5]:.1f}")
    print(key, pick, "sum %.0f" % s[:, 4].sum())
b = 4.6e5 * R[:, 0] / R[:, 3]
for lo, hi in (
    (1, 10),
    (10, 1e2),
    (1e2, 1e3),
    (1e3, 1e4),
    (1e4, 1e5),
    (1e5, 1e6),
    (1e6, 1e7),
    (1e7, 1e12),
):
    q = (b >= lo) & (b < hi)
    if q.any():
        t = (R[:, 4] - R[:, 5])[q]
        print(
            f"x {lo:.0e}-{hi:.0e}: {q.sum()} rows, median {np.median(t):.1f} s, max {t.max():.0f} s; analytic check median {np.median(R[q,5]):.1f} s"
        )
