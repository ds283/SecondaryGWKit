"""qcd-consistent-eos prompt 04 (Q7): each build's wall time and each stage's time, from the run
directories: the three new builds beside the two earlier ones they are compared with.
Adapted from prompts/perturbation-sound-speed/certification/scripts/q5_cost.py. Run from the checkout."""

import glob
import json
import re
from datetime import datetime

runs = [
    ("L-a", "perturbation-sound-speed-02-L-a"),
    ("L", "qcd-consistent-eos-04-L"),
    ("Q-a", "perturbation-sound-speed-02-Q-a"),
    ("Q", "qcd-consistent-eos-04-Q"),
    ("C", "qcd-consistent-eos-04-C"),
]
stage_re = re.compile(r"^\*\* ([A-Z][A-Z0-9 ,/\-]+.*)$")


def secs(t):
    t = t.strip()
    m = re.match(r"(?:(\d+)h )?(?:(\d+)m )?([\d.]+)s", t)
    return float(m.group(3)) + 60 * float(m.group(2) or 0) + 3600 * float(m.group(1) or 0)  # fmt: skip


table = {}
for slug, stem in runs:
    (d,) = glob.glob(f"var/runs/{stem}-2*")
    m = json.load(open(d + "/manifest.json"))
    s = json.load(open(d + "/status.json"))
    stages, cur = [], None
    for line in open(d + "/stdout.log", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip("\n"))
        mm = stage_re.match(line)
        if mm:
            cur = mm.group(1).strip()
        mt = re.search(r"-- ALL WORK ITEMS COMPLETE in time (.*)$", line)
        if mt and cur:
            stages.append((cur, secs(mt.group(1))))
            cur = None
    table[slug] = (d, datetime.fromisoformat(m["created"]), s, stages, m["git_head"])

print("# Q7: wall times and stage times\n")
print("run | run directory | tree | created (UTC) | last heartbeat (UTC) | wall (created to last heartbeat) | wall s | state | exit")  # fmt: skip
walls = {}
for slug, (d, t0, s, st, head) in table.items():
    hb = datetime.fromisoformat(s["heartbeat"])
    w = walls[slug] = (hb - t0).total_seconds()
    print(
        f"{slug} | {d} | {head[:9]} | {t0:%Y-%m-%d %H:%M:%S} | {hb:%Y-%m-%d %H:%M:%S} | "
        f"{int(w // 3600)}h {int(w % 3600 // 60)}m {int(w % 60)}s | {w:.0f} | {s['state']} | {s['exit_code']}"
    )
print(f"\nwall ratios: L/L-a {walls['L'] / walls['L-a']:.4f}, Q/Q-a {walls['Q'] / walls['Q-a']:.4f}, C/Q {walls['C'] / walls['Q']:.4f}")  # fmt: skip
print("\nstage times (seconds), in the order main.py runs them (stages with no work-item summary omitted):")  # fmt: skip
names = [n for n, _ in max((v[3] for v in table.values()), key=len)]
print("stage | " + " | ".join(table))
for i, n in enumerate(names):
    cells = []
    for v in table.values():
        found = [t for nm, t in v[3] if nm == n]
        nth = [nm for nm in names[:i] if nm == n]
        cells.append(f"{found[len(nth)]:.4g}" if len(found) > len(nth) else "-")
    print(n + " | " + " | ".join(cells))
