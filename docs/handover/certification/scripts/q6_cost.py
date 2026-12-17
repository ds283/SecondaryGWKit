"""handover prompt 24 Part B, Q6: each build's wall time and each stage's time, from the run directories (manifest.json, status.json, stdout.log)."""
import glob, json, re, sys
from datetime import datetime
runs = [("L-b", "L-b"), ("L-a", "L-a"), ("Q-b", "Q-b"), ("Q-a", "Q-a"), ("r35-rebuild", "R35 rebuild"), ("levin-phase-floor-09-r35-09", "R35 (original)")]
stage_re = re.compile(r"^\*\* ([A-Z][A-Z0-9 ,/\-]+.*)$")
def secs(t):
    t = t.strip(); m = re.match(r"(?:(\d+)h )?(?:(\d+)m )?([\d.]+)s", t)
    return float(m.group(3)) + 60 * float(m.group(2) or 0) + 3600 * float(m.group(1) or 0)
table = {}
for slug, lab in runs:
    pat = f"var/runs/handover-24-{slug}-*" if not slug.startswith("levin") else f"var/runs/{slug}-*"
    d = sorted(glob.glob(pat))[-1]
    m = json.load(open(d + "/manifest.json")); s = json.load(open(d + "/status.json"))
    t0 = datetime.fromisoformat(m["created"]); 
    stages = []; cur = None
    for line in open(d + "/stdout.log", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip("\n"))
        mm = stage_re.match(line)
        if mm: cur = mm.group(1).strip()
        mt = re.search(r"-- ALL WORK ITEMS COMPLETE in time (.*)$", line)
        if mt and cur: stages.append((cur, secs(mt.group(1)))); cur = None
    table[lab] = (d, t0, s, stages)
print("# Q6: wall times and stage times\n")
print("run | run directory | created (UTC) | last heartbeat (UTC) | wall (created to last heartbeat) | state | exit")
for lab, (d, t0, s, st) in table.items():
    hb = datetime.fromisoformat(s["heartbeat"]); w = (hb - t0).total_seconds()
    print(f"{lab} | {d} | {t0:%Y-%m-%d %H:%M:%S} | {hb:%Y-%m-%d %H:%M:%S} | {int(w//3600)}h {int(w%3600//60)}m {int(w%60)}s | {s['state']} | {s['exit_code']}")
print("\nstage times (seconds), in the order main.py runs them (stages with no work-item summary omitted):")
names = [n for n, _ in max((v[3] for v in table.values()), key=len)]
print("stage | " + " | ".join(table))
for i, n in enumerate(names):
    print(n + " | " + " | ".join((f"{v[3][i][1]:.4g}" if i < len(v[3]) and v[3][i][0] == n else "-") for v in table.values()))
