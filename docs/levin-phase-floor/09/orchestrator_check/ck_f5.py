"""levin-phase-floor 09, laptop orchestrator's check (the brief's check 4, F5): F5 recounted with the prompt's analytic
flag, metadata["analytic"]["converged"], which 08's census captured per unit as data.analytic_06h.h.converged in its
checkpoint. ck_rec.py's F5 took instead the AND of the analytic-route Levin calls in Part D's calls.jsonl, and found
no row where it differs from F1; this pass says why the two differ. Read only on the Mac Studio.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_f5.py
"""

import collections
import json
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
CK = MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
IDX = MAIN / "var/levin-phase-floor-08/factfinding/state/index"
dec = json.JSONDecoder()

an = {}
with open(CK) as f:
    for line in f:
        i = line.find('"unit": "')
        u = line[i + 9: line.index('"', i + 9)]
        j = line.find('"analytic_06h": ')
        if j < 0:
            an[u] = None
            continue
        v, _ = dec.raw_decode(line, j + len('"analytic_06h": '))
        an[u] = ((v or {}).get("h") or {}).get("converged")
print("checkpoint units", len(an), "; analytic flag values", collections.Counter(an.values()))

g = collections.defaultdict(list)
a = collections.defaultdict(list)
for l in open(IDX / "calls.jsonl"):
    c = json.loads(l)
    (g if c["kind"] == "group" else a)[c["unit"]].append(c["converged"])
C = collections.Counter()
for l in open(IDX / "rows.jsonl"):
    R = json.loads(l)
    u, rt = R["unit"], R["rtol_s"]
    F1 = all(g.get(u, []))
    fl = an[u]
    F5 = F1 and bool(fl)
    C[(rt, "F5 false")] += not F5
    C[(rt, "F5 differs from F1")] += F5 != F1
    if F5 != F1:
        C[(rt, "  of which every analytic-route Levin call in calls.jsonl converged")] += all(a.get(u, []))
        C[(rt, "  of which the row has no analytic-route Levin call in calls.jsonl")] += not a.get(u)
for k in sorted(C):
    print(k, C[k])
