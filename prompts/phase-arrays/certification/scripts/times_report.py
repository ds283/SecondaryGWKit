"""phase-arrays prompt 02 (Q2): each build's wall time and each stage's time, from the run directories:
the three new builds beside the three before ones. Adapted from
prompts/qcd-consistent-eos/certification/scripts/q7_cost.py. Run from the checkout."""

import glob
import json
import re
from datetime import datetime

runs = [(s, f"qcd-consistent-eos-04-{s}") for s in "CLQ"]
runs = [x for s in "CLQ" for x in ((f"{s} before", f"qcd-consistent-eos-04-{s}"), (f"{s} after", f"phase-arrays-02-{s}"))]  # fmt: skip
stage_re = re.compile(r"^\*\* ([A-Z][A-Z0-9 ,/\-]+.*)$")


def secs(t):
    m = re.match(r"(?:(\d+)h )?(?:(\d+)m )?([\d.]+)s", t.strip())
    return float(m.group(3)) + 60 * float(m.group(2) or 0) + 3600 * float(m.group(1) or 0)  # fmt: skip


table, walls = {}, {}
for slug, stem in runs:
    (d,) = glob.glob(f"var/runs/{stem}-2*")
    m = json.load(open(d + "/manifest.json"))
    s = json.load(open(d + "/status.json"))
    stages, cur = [], None
    for line in open(d + "/stdout.log", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip("\n"))
        if mm := stage_re.match(line):
            cur = mm.group(1).strip()
        if (mt := re.search(r"-- ALL WORK ITEMS COMPLETE in time (.*)$", line)) and cur:
            stages.append((cur, secs(mt.group(1))))
            cur = None
    t0, hb = datetime.fromisoformat(m["created"]), datetime.fromisoformat(s["heartbeat"])  # fmt: skip
    walls[slug] = (hb - t0).total_seconds()
    table[slug] = stages
    w = walls[slug]
    print(f"{slug} | {d} | {m['git_head'][:9]} | {t0:%F %T} | {hb:%F %T} | {int(w // 3600)}h {int(w % 3600 // 60)}m {int(w % 60)}s | {w:.0f} | {s['state']} | {s['exit_code']}")  # fmt: skip
print("\nwall before/after: " + ", ".join(f"{s} {walls[s + ' before'] / walls[s + ' after']:.3f}" for s in "CLQ"))  # fmt: skip
print("\nstage times (seconds)")
names = [n for n, _ in max(table.values(), key=len)]
print("stage | " + " | ".join(table))
for n in dict.fromkeys(x for v in table.values() for x, _ in v):
    print(n + " | " + " | ".join(" + ".join(f"{t:.4g}" for nm, t in v if nm == n) or "-" for v in table.values()))  # fmt: skip
