"""
handover prompt 29a, Part C, state/terms-addition-2.md: the response redshifts of Part B's tables against those of the row route
(c29a_row.bundle), on all three cosmologies; the 40 LambdaCDM cases with z_r replaced by the route's own response, and nothing else
changed; and a copy of Part B's LambdaCDM tables with the route's responses, for the count to be made again. No reading of a sampled call.

    python -B c29a_regrid.py TABLES_DIR SAMPLE_DIR NEW_SAMPLE_DIR NEW_TABLES_DIR OUT.json MODEL     (a cosmology a process: the seam allows no more)
"""

import contextlib
import io
import json
import sys
import time
from math import log1p
from pathlib import Path

import c29a_row as R
import h29a_common as H
import numpy as np

TOL = 1e-11
tables, sample, new, newtab, out = (Path(p).resolve() for p in sys.argv[1:6])
model = sys.argv[6]
new.mkdir(exist_ok=True)
newtab.mkdir(parents=True, exist_ok=True)
res = dict(grids={}, replaced=[], lookups={})


def match(z, grid):
    hit = [w for w in grid if abs(w / z - 1) <= TOL]
    assert len(hit) == 1, (z, hit)
    return hit[0]


for m in (model,):
    with contextlib.redirect_stdout(io.StringIO()):
        M = R.bundle(m)
    have = {z.z: z for z in M["resp"]}  # G_side's row_obj
    route, grid = [z.z for z in M["resp"]], [z.z for z in M["grid"]]
    meta = [json.loads(str(np.load(tables / f"{m}__{i:02d}.npz")["meta"])) for i in range(50)]
    part_b = [r["z_r"] for r in meta[0]["rows"]]
    assert all([r["z_r"] for r in t["rows"]] == part_b for t in meta)
    used = [z for z in route if z < M["src"][10].z]
    assert len(used) == len(part_b)
    d = [abs(a / b - 1) for a, b in zip(part_b, used)]
    stops = [s[1] for t in meta for s in t["stops"].values()]
    res["grids"][m] = dict(route=len(route), dropped_above_source_max=[z for z in route if z not in used], source_max=[meta[0]["source_max"], M["src"][10].z], part_b=len(part_b), equal_as_floats=sum(a == b for a, b in zip(part_b, used)),
                           largest_relative=max(d), grid_difference_in_tables=max(t["grid_difference"] for t in meta), switch_nodes=len(stops), switch_nodes_on_the_route_grid=sum(z in set(grid) for z in stops),
                           crossovers=sum(r["crossover"] is not None for t in meta for r in t["rows"]), crossovers_on_the_route_grid=sum(r["crossover"] in set(grid) for t in meta for r in t["rows"] if r["crossover"] is not None))  # fmt: skip
    ok = 0
    for f in sorted(sample.glob(f"{m}__*.json")):
        c = json.loads(f.read_text())
        if m == "LambdaCDM":
            z = match(c["z_r"], route)
            n = dict(c, z_r=z)
            assert {k for k in c if c[k] != n[k]} <= {"z_r"} and list(c) == list(n)
            H.write_json(new / f.name, n)
            n = json.loads((new / f.name).read_text())
            assert all(n[k] == c[k] for k in c if k != "z_r") and n["z_r"] == z
            assert (c["u"] > log1p(c["z_r"])) == (c["u"] > log1p(z)) and all(u > log1p(z) for u in c["exact"])
            res["replaced"].append(dict(uid=f.stem, was=c["z_r"], now=z, relative=z / c["z_r"] - 1))
            c = n
        have[c["z_r"]]  # G's harness: self.row_obj[r]
        next(z for z in M["resp"] if z.z == c["z_r"])  # the integral's
        ok += 1
    res["lookups"][m] = ok
    if m == "LambdaCDM":
        for i in range(50):
            t = np.load(tables / f"{m}__{i:02d}.npz")
            a = {k: t[k] for k in t.files}
            e = json.loads(str(a["meta"]))
            for r in e["rows"]:
                r["z_r"] = match(r["z_r"], route)
                if r["crossover"] is not None:
                    r["crossover"] = match(r["crossover"], grid)
            e["source_max"] = match(e["source_max"], grid)
            a["meta"] = np.array(json.dumps(e))
            np.savez_compressed(newtab / f"{m}__{i:02d}.npz", **a)
if model == "LambdaCDM":
    launch = json.loads((sample / "launch.json").read_text())
    units = []
    for u in launch["units"]:
        if u["uid"].startswith("LambdaCDM"):
            argv = [x if x != str(sample / f"{u['uid']}.json") else str(new / f"{u['uid']}.json") for x in u["argv"]]
            assert argv != u["argv"]
            units.append(dict(u, argv=argv))
    assert len(units) == len(res["replaced"]) == 40
    H.write_json(new / "launch.json", dict(launch, units=units))
res["provenance"] = H.provenance(__file__)
res["made"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
H.write_json(out, res)
print(json.dumps(res["grids"], indent=1), res["lookups"], max((abs(r["relative"]) for r in res["replaced"]), default=None), sum(r["relative"] == 0 for r in res["replaced"]))
