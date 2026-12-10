"""levin-phase-floor 09, laptop orchestrator's re-runs: choosing the units (read-only on the Mac Studio). Prints, for
the candidates of each re-run, the census's own seconds (rebuild_s + wall_s from Part D's rows.jsonl) and, where it
matters, what the agent's records hold, so that every unit chosen took well under five minutes in the census.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_select.py
"""

import collections
import json
import re
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
FF = MAIN / "var/levin-phase-floor-08/factfinding"
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
BANDS = [("B1", 1e1), ("B2", 1e3), ("B3", 1e5), ("B4", 1e8), ("B5", 1e10), ("B6", 1e12), ("B7", float("inf"))]


def band(s):
    for n, hi in BANDS:
        if s < hi:
            return n


rowsj = {r["name"]: r for r in json.loads((FF / "state/rows.json").read_text())["rows"]}
rows = {}
for l in open(FF / "state/index/rows.jsonl"):
    R = json.loads(l)
    s = 1.0 + float(rowsj[R["row"]]["z_response"])
    rows[R["unit"]] = dict(rtol=R["rtol_s"], band=band(s), ng=R["n_group"], na=R["n_analytic"], k=R["k_key"],
                           sec=R["rebuild_s"] + R["wall_s"], wall=R["wall_s"])

print("# 1. base re-run candidates: units with group calls, by band, fastest five (census seconds)")
by = collections.defaultdict(list)
for u, r in rows.items():
    if r["ng"] > 0:
        by[r["band"]].append((r["sec"], u, r["ng"], r["na"], r["k"]))
for b in sorted(by):
    print(" ", b, [(u, round(s, 1), ng, na, k) for s, u, ng, na, k in sorted(by[b])[:5]])

print("\n# 2. (b)/(c) candidates: A-run units where the agent's (b) and (c) records each changed a group call's value")


def load(p):
    return {json.loads(l)["unit"]: json.loads(l)["data"] for l in open(p)}


base, rb, rc = (load(MEAS / f"out/runs/{x}/units.jsonl") for x in ("a-run-base", "a-run-b", "a-run-c"))
cands = []
for u in base:
    def vals(d):
        return {c["index"]: c["value"]["hex"] for c in d["calls"]}
    v0, vb, vc = vals(base[u]), vals(rb[u]), vals(rc[u])
    nb = sum(v0[i] != vb.get(i) for i in v0)
    nc = sum(v0[i] != vc.get(i) for i in v0)
    if nb and nc:
        cands.append((rows[u]["sec"], u, rows[u]["band"], nb, nc, len(v0), round(base[u]["wall_s"], 1),
                      round(rb[u]["wall_s"], 1), round(rc[u]["wall_s"], 1)))
cands.sort()
print("  n", len(cands), "(sec, unit, band, calls changed b, c, group calls, agent wall base/b/c)")
for c in cands[:10]:
    print("   ", c)
print("  outside B7, at least two calls changed under each, agent's wall under 60 s for each of base, (b), (c):")
print("   ", [c for c in cands if c[2] != "B7" and c[3] >= 2 and c[4] >= 2 and max(c[6:]) < 60][:8])

print("\n# 3. numeric_quad replay candidates: the six message units, and the fastest few without")
nq = load_nq = {}
for l in open(MEAS / "out/runs/a-nq/units.jsonl"):
    r = json.loads(l)
    msg = [q["message"] for q in r["quad"] if q["numeric_quad"] and q["message"]]
    nq[r["unit"]] = (r.get("rebuild_s"), r.get("compute_s"), r["wall_s"], msg, r["cref"])
for u, (rb_, cs, w, msg, cref) in sorted(nq.items(), key=lambda x: x[1][2]):
    if msg:
        print("   message", u, rows[u]["band"], rows[u]["k"], "agent wall", round(w, 1), msg[0][:50])
fast = sorted((w, u) for u, (rb_, cs, w, msg, cref) in nq.items() if not msg and not cref)
print("   fastest without:", [(u, round(w, 1), rows[u]["band"], rows[u]["k"]) for w, u in fast[:6]])

print("\n# 4. C-ref candidates: the agent's reference seconds (R1_s + R2_s) per 1e-7 C-ref unit, with its group")
cref = json.loads((MEAS / "out/analysis/cref_09.json").read_text())
grp = {r["row"]: (r["group"], r["usable"]) for r in cref["rows"]}
t = []
for l in open(MEAS / "out/runs/a-nq/units.jsonl"):
    r = json.loads(l)
    if not r["cref"]:
        continue
    secs = sum((s.get("R1_s") or 0) + (s.get("R2_s") or 0) for s in r["sq"])
    jf = [s.get("R2", {}).get("j_final") for s in r["sq"]]
    t.append((secs, r["unit"], grp[r["row"]], len(r["sq"]), jf, round(r["wall_s"], 1)))
t.sort()
for g in ("mover_R0", "mover_group", "control_R0", "control_group"):
    print(" ", g, [(u, round(s, 1), n, jf, w) for s, u, gg, n, jf, w in t if gg[0] == g and gg[1]][:4])
