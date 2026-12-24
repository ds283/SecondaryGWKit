"""handover prompt 29, Q10: the stored G values of each arrangement, counted from Part A's saved coverage (index ranges a row).
python -B a29_stored.py RUN_DIR"""

import gzip
import json
import sys
from collections import Counter

for s in ("prod-lcdm", "prod-qcd"):
    f = gzip.open(f"{sys.argv[1]}/arrangements_{s}.jsonl.gz", "rt")
    next(f)
    num, ph, runs = Counter(), Counter(), {}
    for line in f:
        r = json.loads(line)
        a = r["arr"]
        if a.startswith("ctl"):
            continue
        num[a] += sum(j - i + 1 for i, j in r["num"])
        ph[a] += sum(j - i + 1 for i, j in r["ph"])
        if r["num"]:
            runs.setdefault(a, {})[r["k"]] = max(runs.get(a, {}).get(r["k"], 0), r["num"][-1][1] + 1)
    print(s, "stored values over all k (of today's), and the sources with a stored numerical value")
    for a in num:
        print(
            f"  {a:18s} numerical {num[a]:>9,d} ({num[a]/num['today/6']:.2f})  phase {ph[a]:>9,d} ({ph[a]/ph['today/6']:.2f})  both {num[a]+ph[a]:>9,d} ({(num[a]+ph[a])/(num['today/6']+ph['today/6']):.2f})  numerical runs {sum(runs[a].values()):,d}"
        )
