"""Orchestrator's own reader for handover 15 review check 4 (the join), written independently.

Reads A3 v2 mode=ro (sqlite3, json), rows.jsonl and the census checkpoint (streamed), and checks:
  - 9280 A3 v2 rows; 9280 done units at each rtol; one-to-one on (shard, serial);
  - for every unit, checkpoint data.stored.total (hex) == A3 v2 total (float.hex), bit for bit;
  - prints the ten seeded rows (orch_seed.txt) with A3 v2 total, rows.jsonl total at each rtol, and
    the checkpoint's stored.total for each rtol unit.
Writes nothing but stdout.
"""

import json
import math
import random
import sqlite3
import sys

ROOT = "/Users/ds283/Documents/Code/SecondaryGWKit"
STORE = f"{ROOT}/var/datastores/handover-A3-v2-lambdacdm"
INDEX = f"{ROOT}/var/levin-phase-floor-08/factfinding/state/index/rows.jsonl"
CKPT = f"{ROOT}/var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
SEED = 1513


def ro(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


c0 = ro(f"{STORE}-shard0000.sqlite")
zmap = dict(c0.execute("select serial, z from redshift"))
c0.close()

A = {}
for sh in range(4):
    c = ro(f"{STORE}-shard{sh:04d}.sqlite")
    for serial, zs, tot, arad in c.execute(
        "select serial, z_response_serial, total, analytic_rad from QuadSourceIntegral"
    ):
        A[(sh, serial)] = dict(z=zmap[zs], total=tot, arad=arad)
    c.close()
print("A3 v2 rows:", len(A))

idx = {"1e-7": {}, "1e-8": {}}
bad_status = 0
for line in open(INDEX):
    u = json.loads(line)
    sh, se = (int(x) for x in u["row"].split("-"))
    if u["status"] != "done":
        bad_status += 1
    d = idx[u["rtol_s"]]
    assert (sh, se) not in d, ("duplicate", u["unit"])
    d[(sh, se)] = u
for r, d in idx.items():
    print(f"units at {r}: {len(d)}; keys equal A3 v2's: {set(d) == set(A)}")
print("units not done:", bad_status)

# seeded selection
seam = sorted(k for k, v in A.items() if v["z"] > 1e5)
rho = {
    k: abs(A[k]["total"] / A[k]["arad"] - 1.0)
    for k in seam
    if A[k]["arad"] not in (None, 0.0) and math.isfinite(A[k]["arad"])
}
r969 = max(rho, key=rho.get)
r205 = max((k for k in rho if 1e8 <= A[k]["z"] < 1e9), key=rho.get)
rest = [k for k in seam if k not in (r969, r205)]
pick = [r969, r205] + random.Random(SEED).sample(rest, 8)
print(f"seam-band rows {len(seam)}; rho max {rho[r969]!r} at {r969}; 1e8-decade max {rho[r205]!r} at {r205}")

# stream the checkpoint: every unit's stored.total against A3 v2
seen = {"1e-7": set(), "1e-8": set()}
mism = []
ck = {}
n = 0
with open(CKPT) as f:
    for line in f:
        rec = json.loads(line)
        d = rec["data"]
        if d.get("tree") != "h":
            continue
        key = (int(d["shard"]), int(d["serial"]))
        r = d["rtol"]
        n += 1
        if key in seen[r]:
            # later record supersedes; note it
            print("repeat record for", r, key)
        seen[r].add(key)
        st = d["stored"]["total"]["hex"]
        if float.fromhex(st).hex() != A[key]["total"].hex() or st != A[key]["total"].hex():
            mism.append((r, key, st, A[key]["total"].hex()))
        if key in pick:
            ck[(r, key)] = (st, d["result"]["total"]["hex"], d["status"])
print("checkpoint tree-h records:", n, {r: len(s) for r, s in seen.items()})
print("checkpoint keys equal A3 v2's:", {r: s == set(A) for r, s in seen.items()})
print("stored.total mismatches (hex string or bits):", len(mism))
for m in mism[:10]:
    print("  ", m)

print("\nten seeded rows: shard-serial  z  A3v2.total.hex | ckpt stored(1e-7) | ckpt stored(1e-8) | index total 1e-7 | 1e-8 | equal?")
for k in pick:
    a = A[k]["total"].hex()
    s7 = ck.get(("1e-7", k), ("?",))[0]
    s8 = ck.get(("1e-8", k), ("?",))[0]
    i7 = idx["1e-7"][k]["result"]["total"]
    i8 = idx["1e-8"][k]["result"]["total"]
    print(
        f"{k[0]}-{k[1]}  z={A[k]['z']:.4e}  rhoA={rho.get(k, float('nan')):.4g}  A={a}  ck7={s7}  ck8={s8}  "
        f"stored_bitequal={a == s7 == s8}  H7={i7}  H8={i8}"
    )
