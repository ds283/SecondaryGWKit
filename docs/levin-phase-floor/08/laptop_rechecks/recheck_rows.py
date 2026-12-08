"""08 Part C §C.4 re-check (laptop): one untouched and the most-moved R34 row, read from R33's and R34's stores on the
Mac Studio (rows_read.out), against 07d's committed R33 table and the rehearsal agent's R33/R34 table, the S3 ratios
exact. Run from the repository root."""
import csv
import json
from fractions import Fraction as F

st = json.load(open("docs/levin-phase-floor/08/laptop_rechecks/rows_read.out"))
r33, r34 = st["var/datastores/levin-phase-floor-07d-r33.sqlite"], st["var/datastores/levin-phase-floor-08-r34.sqlite"]


def find(path, key):
    m = [r for r in csv.DictReader(open(path)) if (float(r["k"]), float(r["q"]), float(r["r"]), float(r["z_response"])) == key]
    assert len(m) == 1, len(m)
    return m[0]


t07d = "docs/levin-phase-floor/07d/rehearsal/out/qsi_rows_r32_r33.csv"
t08 = "docs/levin-phase-floor/08/rehearsal/out/qsi_rows_r33_r34.csv"
ku = (316227.7660168379, 1e5, 316227.7660168379, 1752542211.3413053)
a, b = r33[repr(ku)], r34[repr(ku)]
p, q = find(t07d, ku), find(t08, ku)
print("untouched row", ku)
print("  R33 store", a["total"], a["total_abserr"], "| R34 store", b["total"], b["total_abserr"])
print("  07d's committed R33", p["total_33"], p["total_abserr_33"], "| 08's table R33/R34", q["total_33"], q["total_34"])
print("  all equal in hex:", a["total"] == b["total"] == p["total_33"] == q["total_33"] == q["total_34"]
      and a["total_abserr"] == b["total_abserr"] == p["total_abserr_33"] == q["total_abserr_33"] == q["total_abserr_34"])
km = (1e6, 1e5, 1e6, 47846.42586643397)
a, b = r33[repr(km)], r34[repr(km)]
p, q = find(t07d, km), find(t08, km)
print("most-moved row (largest S3 ratio)", km)
print("  R33 store", a["total"], a["total_abserr"], "| 07d's committed R33", p["total_33"], p["total_abserr_33"],
      "equal:", a["total"] == p["total_33"] and a["total_abserr"] == p["total_abserr_33"])
print("  R34 store", b["total"], b["total_abserr"], "| 08's table R34", q["total_34"], q["total_abserr_34"],
      "equal:", b["total"] == q["total_34"] and b["total_abserr"] == q["total_abserr_34"])
t3, t4, e3, e4 = [F(float.fromhex(x)) for x in (a["total"], b["total"], a["total_abserr"], b["total_abserr"])]
d = abs(t4 - t3)
for name, mine, ag in [("|dT|/e33", d / e3, q["abs_dtotal_over_abserr33"]), ("|dT|/e34", d / e4, q["abs_dtotal_over_abserr34"]),
                       ("|dT|/(e33+e34)", d / (e3 + e4), q["s3_abs_dtotal_over_sum_abserr"])]:
    print(f"  {name} exact {float(mine)!r} agent {ag} equal {repr(float(mine)) == ag}")
