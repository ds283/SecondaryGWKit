"""Orchestrator's own reader for handover 15 review checks 5 and 6, written independently of the
agent's scripts (it reads none of them). Reads A3 v2 mode=ro and rows.jsonl; reads rows_15.csv only to
compare at the end. Writes nothing but stdout.

Check 5: tau_seam from SEAM-RESIDUE 1 (typed in from the document), and decade 1e10's tau_oracle
         (p99 of rho at A over its rows with no Levin sub-interval), and decade 1e5's (p99 sigma_A, all rows).
Check 6: E, sigma and class at A and H7 for five rows, against rows_15.csv.
"""

import csv
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict

import numpy as np

ROOT = "/Users/ds283/Documents/Code/SecondaryGWKit"
STORE = f"{ROOT}/var/datastores/handover-A3-v2-lambdacdm"
INDEX = f"{ROOT}/var/levin-phase-floor-08/factfinding/state/index/rows.jsonl"
CSV = f"{ROOT}/var/handover-15/out/rows_15.csv"


def ro(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


c0 = ro(f"{STORE}-shard0000.sqlite")
zmap = dict(c0.execute("select serial, z from redshift"))
c0.close()

rows = {}
for sh in range(4):
    c = ro(f"{STORE}-shard{sh:04d}.sqlite")
    for serial, ks, qs, rs, zs, tot, arad, md in c.execute(
        "select serial, k_wavenumber_exit_serial, q_wavenumber_exit_serial, r_wavenumber_exit_serial, "
        "z_response_serial, total, analytic_rad, metadata from QuadSourceIntegral"
    ):
        m = json.loads(md)
        methods = [s["method"] for s in m["partition"]["subintervals"]]
        rows[(sh, serial)] = dict(
            trip=(ks, qs, rs), zs=zs, z=zmap[zs], A_total=tot, A_arad=arad, methods=methods
        )
    c.close()
print("rows", len(rows), "methods seen", Counter(x for r in rows.values() for x in r["methods"]))

for line in open(INDEX):
    u = json.loads(line)
    if u["rtol_s"] != "1e-7":
        continue
    sh, se = (int(x) for x in u["row"].split("-"))
    rows[(sh, se)]["H7_total"] = float.fromhex(u["result"]["total"])
    rows[(sh, se)]["H7_arad"] = float.fromhex(u["result"]["analytic_rad"])

# triple lists ordered by z (stored redshift values; serial identity for matching)
lists = defaultdict(list)
for key, r in rows.items():
    lists[r["trip"]].append(key)
pos = {}
for t, keys in lists.items():
    keys.sort(key=lambda k: rows[k]["z"])
    assert len({rows[k]["zs"] for k in keys}) == len(keys)
    for i, k in enumerate(keys):
        pos[k] = (t, i)


def window(k):
    t, i = pos[k]
    L = lists[t]
    return [L[j] for j in range(max(0, i - 2), min(len(L), i + 3))]


def metrics(k, tree):
    r = rows[k]
    tot, arad = r[f"{tree}_total"], r[f"{tree}_arad"]
    W = window(k)
    E = max(abs(rows[j][f"{tree}_arad"]) for j in W)
    delta = abs(tot - arad)
    rho = abs(tot / arad - 1.0)
    sigma = delta / E
    sign = any((rows[j][f"{tree}_arad"] > 0) != (arad > 0) for j in W if j != k)
    t, i = pos[k]
    L = lists[t]
    adj = [L[j] for j in (i - 1, i + 1) if 0 <= j < len(L)]
    sign_adj = any((rows[j][f"{tree}_arad"] > 0) != (arad > 0) for j in adj)
    return dict(rho=rho, delta=delta, E=E, sigma=sigma, sign=sign, sign_adj=sign_adj, nw=len(W) - 1,
                small=abs(arad) <= E / 10)


def decade(z):
    return int(math.floor(math.log10(z)))


seam = [k for k, r in rows.items() if r["z"] > 1e5]
print("seam rows", len(seam))

# check 5
print("\nCHECK 5")
TAU_SEAM = 3.623e-3 / (9 / 8)
print("tau_seam = 3.623e-3/(9/8) =", repr(TAU_SEAM))
d10 = [k for k in seam if decade(rows[k]["z"]) == 10]
d10_0 = [k for k in d10 if "Levin" not in rows[k]["methods"]]
p99 = float(np.percentile([metrics(k, "A")["rho"] for k in d10_0], 99))
print(f"decade 1e10: n={len(d10)} n0={len(d10_0)} p99 rho_A(no Levin) = {p99!r}")
d5 = [k for k in seam if decade(rows[k]["z"]) == 5]
d5_0 = [k for k in d5 if "Levin" not in rows[k]["methods"]]
p99s = float(np.percentile([metrics(k, "A")["sigma"] for k in d5], 99))
print(f"decade 1e5: n={len(d5)} n0={len(d5_0)} p99 sigma_A(all) = {p99s!r}")
tau = {}
for dd in range(5, 17):
    ks = [k for k in seam if decade(rows[k]["z"]) == dd]
    k0 = [k for k in ks if "Levin" not in rows[k]["methods"]]
    if len(k0) >= 20:
        to = float(np.percentile([metrics(k, "A")["rho"] for k in k0], 99))
    else:
        to = float(np.percentile([metrics(k, "A")["sigma"] for k in ks], 99))
    tau[dd] = 10 * max(TAU_SEAM, to)
print("my tau per decade:", {d: f"{v:.6g}" for d, v in tau.items()})


def cls(k, tree):
    m = metrics(k, tree)
    t = tau[decade(rows[k]["z"])]
    if m["sigma"] > t:
        return "D", m
    if m["small"] or m["sign"]:
        return "N", m
    return "U", m


# check 6
print("\nCHECK 6")
agent = {r["row"]: r for r in csv.DictReader(open(CSV))}
u_h7 = sorted(r for r, v in agent.items() if v["H7_class"] == "U")
d_h7 = sorted(r for r, v in agent.items() if v["H7_class"] == "D")
rng = random.Random(1513)
five = ["0-33627", "1-10932", "2-21499", rng.choice(d_h7), rng.choice(u_h7)]
print("five rows:", five)
for rid in five:
    k = tuple(int(x) for x in rid.split("-"))
    for tree in ("A", "H7"):
        c, m = cls(k, tree)
        a = agent[rid]
        same = (
            c == a[f"{tree}_class"]
            and math.isclose(m["E"], float(a[f"{tree}_E"]), rel_tol=1e-12)
            and math.isclose(m["sigma"], float(a[f"{tree}_sigma"]), rel_tol=1e-12)
        )
        print(
            f"{rid} {tree}: z={rows[k]['z']:.4e} rho={m['rho']:.4g} E={m['E']:.6e} sigma={m['sigma']:.6e} "
            f"small={m['small']} sign={m['sign']} sign_adj={m['sign_adj']} nw={m['nw']} class={c} | "
            f"agent E={float(a[f'{tree}_E']):.6e} sigma={float(a[f'{tree}_sigma']):.6e} class={a[f'{tree}_class']} "
            f"| agree={same}"
        )

# broader: all listed rows, class agreement at A and H7
dis = 0
for rid, a in agent.items():
    k = tuple(int(x) for x in rid.split("-"))
    for tree in ("A", "H7"):
        if cls(k, tree)[0] != a[f"{tree}_class"]:
            dis += 1
print("class disagreements over all", len(agent), "listed rows x {A,H7}:", dis)
cnt = Counter()
for k in seam:
    cnt[cls(k, "H7")[0]] += 1
print("my class counts over the whole seam band at H7:", dict(cnt))
