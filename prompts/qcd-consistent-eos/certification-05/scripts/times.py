"""qcd-consistent-eos prompt 05 §2 (Q5): each build's wall time, its time for each source integral, and each
stage's time, from the run directories. From prompt 04's q7_cost.py. Run from the checkout.

Usage: times.py SLUG:ROWS ..."""

import glob
import json
import re
import sys
from datetime import datetime

stage_re = re.compile(r"^\*\* ([A-Z][A-Z0-9 ,/\-]+.*)$")


def secs(t):
    t = t.strip()
    m = re.fullmatch(r"(?:(\d+)d )?(?:(\d+)h )?(?:(\d+)m )?([\d.]+)s", t)
    d, h, mins, sec = (float(x or 0) for x in m.groups())
    return sec + 60 * mins + 3600 * h + 86400 * d


table = {}
for spec in sys.argv[1:]:
    slug, nrows = spec.split(":")
    (d,) = glob.glob(f"var/runs/qcd-consistent-eos-05-{slug}-2*")
    m = json.load(open(d + "/manifest.json"))
    s = json.load(open(d + "/status.json"))
    stages, cur = [], None
    for line in open(d + "/stdout.log", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip("\n"))
        mm = stage_re.match(line)
        if mm:
            cur = re.sub(r"QCD_(Consistent|Cosmology)", "MODEL", mm.group(1).strip())
        mt = re.search(r"-- ALL WORK ITEMS COMPLETE in time (.*)$", line)
        if mt and cur:
            stages.append((cur, secs(mt.group(1))))
            cur = None
    table[slug] = (d, datetime.fromisoformat(m["created"]), s, stages, m["git_head"], int(nrows))  # fmt: skip

print("# Q5: wall times and stage times\n")
print("run | run directory | tree | created (UTC) | last heartbeat (UTC) | wall | wall s | source integrals | wall s per source integral | state | exit")  # fmt: skip
for slug, (d, t0, s, st, head, nrows) in table.items():
    hb = datetime.fromisoformat(s["heartbeat"])
    w = (hb - t0).total_seconds()
    print(
        f"{slug} | {d} | {head[:9]} | {t0:%Y-%m-%d %H:%M:%S} | {hb:%Y-%m-%d %H:%M:%S} | "
        f"{int(w // 3600)}h {int(w % 3600 // 60)}m {int(w % 60)}s | {w:.0f} | {nrows} | {w / nrows:.3f} | {s['state']} | {s['exit_code']}"
    )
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
