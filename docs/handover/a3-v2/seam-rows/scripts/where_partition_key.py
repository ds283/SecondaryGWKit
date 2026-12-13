"""handover prompt 15, step 3 follow-up: where, in a census checkpoint record, a key named "partition" occurs. Streams the
checkpoint one line at a time; for the first 3 records that hold one, prints each path to it and the value there
(truncated); then counts the distinct paths (indices replaced by []) over every record. Read-only; stdlib only.
usage: ./venv/bin/python -I where_partition_key.py CHECKPOINT"""
import json
import sys
from collections import Counter


def paths(obj, name, pre, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{pre}.{k}"
            if k == name:
                out.append((p, v))
            paths(v, name, p, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            paths(v, name, f"{pre}[{i}]", out)


shown = 0
agg = Counter()
with open(sys.argv[1], "rb") as f:
    for raw in f:
        if b'"partition"' not in raw:
            continue
        d = json.loads(raw)["data"]
        out = []
        paths(d, "partition", "data", out)
        for p, v in out:
            import re
            agg[re.sub(r"\[\d+\]", "[]", p)] += 1
        if shown < 3 and out:
            shown += 1
            print(f"unit {d['unit']}:")
            for p, v in out[:6]:
                print(f"   {p} = {json.dumps(v)[:300]}")
print("distinct paths (count of occurrences):")
for p, n in agg.most_common():
    print(f"   {n:8d}  {p}")
