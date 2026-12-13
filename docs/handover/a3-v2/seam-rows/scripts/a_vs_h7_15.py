"""handover prompt 15: how far each seam-band row's total moved from A (A3 v2 as stored) to H7 (08's census at 1e-7),
against the two declared errors and against the local envelope E (at H7). Counts and quantiles only, by decade and, for
the listed rows, by (class at A -> class at H7). Reads tmp/joined_15.jsonl, state/listed_15.json, state/rules.md via
metrics_15. Standard library and numpy only.
usage: ./venv/bin/python -I var/handover-15/scripts/a_vs_h7_15.py"""
import hashlib
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import metrics_15 as M  # noqa: E402

BASE = os.path.dirname(HERE)
rows = M.load(os.path.join(BASE, "tmp", "joined_15.jsonl"))
L = json.load(open(os.path.join(BASE, "state", "listed_15.json")))
lim = set(L["oracle_limited"])
cls = {x["row"]: (x["A_class"], x["H7_class"]) for x in L["listed"]}
m7 = M.metrics(rows, "H7")
print(f"script {os.path.abspath(__file__)} sha256 {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}")
print("move = |total_H7 - total_A|; 'beyond' = move > total_abserr_A + total_abserr_H7; move/E with E at H7.")


def stat(sub, label):
    if not sub:
        return
    mv = np.array([abs(float.fromhex(r["H7"]["total"]) - float.fromhex(r["A"]["total"])) for r in sub])
    ae = np.array([float.fromhex(r["A"]["total_abserr"]) + float.fromhex(r["H7"]["total_abserr"]) for r in sub])
    E = np.array([m7[r["row"]]["E"] for r in sub])
    beyond = mv > ae
    ident = mv == 0
    print(f"  {label:<26} n {len(sub):5d} | bit-identical {int(ident.sum()):5d} | beyond the abserrs {int(beyond.sum()):5d} | "
          f"move/E median {np.median(mv / E):.2e} p99 {np.percentile(mv / E, 99):.2e} max {np.max(mv / E):.2e} | "
          f"move/abserrs median {np.median(mv / ae):.2e} max {np.max(mv / ae):.2e}")


seam = [r for r in rows if M.is_seam(r)]
print("\nevery seam-band row, by decade:")
for d in sorted({M.decade(r["zf"]) for r in seam}):
    stat([r for r in seam if M.decade(r["zf"]) == d], f"1e{d}{'*' if d in lim else ''}")
stat(seam, "all seam-band rows")
print("\nthe listed rows, by (class at A -> class at H7):")
g = defaultdict(list)
for r in seam:
    if r["row"] in cls:
        g[cls[r["row"]]].append(r)
for k in sorted(g):
    stat(g[k], f"{k[0]} -> {k[1]}")
