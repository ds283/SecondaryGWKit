"""handover prompt 15, step 2: the shape of the census checkpoint's records. Streams
var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl one line at a time (never whole), and prints,
for the first N lines, each line's length, its top-level keys and the keys of its "data"; then, for the first record
whose data names a unit, the unit's scalar fields and the shape of every other field (keys, lengths), with the
"stored", "result", "qs_check", "GkPolicy" records in full. Read-only; stdlib only.
usage: ./venv/bin/python -I peek_checkpoint.py CHECKPOINT [N]"""
import json
import sys

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def shape(v, depth=0):
    if isinstance(v, dict):
        if depth >= 1:
            return f"dict({len(v)} keys: {sorted(v)[:12]}{'...' if len(v) > 12 else ''})"
        return {k: shape(x, depth + 1) for k, x in v.items()}
    if isinstance(v, list):
        return f"list(len {len(v)}{', first ' + str(shape(v[0], depth + 1)) if v else ''})"
    return repr(v)[:120]


shown = False
with open(path, "rb") as f:
    for i, raw in enumerate(f):
        rec = json.loads(raw)
        if i < n:
            d = rec.get("data") if isinstance(rec, dict) else None
            print(f"line {i}: {len(raw)} bytes; top keys {sorted(rec) if isinstance(rec, dict) else type(rec)}")
            for k, v in rec.items():
                if k != "data":
                    print(f"   {k}: {repr(v)[:200]}")
            if isinstance(d, dict):
                print(f"   data keys ({len(d)}): {sorted(d)}")
        d = rec.get("data") if isinstance(rec, dict) else None
        if not shown and isinstance(d, dict) and "unit" in d and "stored" in d:
            shown = True
            print(f"\n=== FIRST UNIT RECORD: line {i}, unit {d['unit']}")
            for k in sorted(d):
                if k in ("stored", "result", "qs_check", "GkPolicy", "cache_built", "scripts_sha256", "policy_warnings"):
                    print(f"-- {k}: {json.dumps(d[k], indent=1)[:6000]}")
                else:
                    print(f"-- {k}: {shape(d[k])}")
            if d.get("calls"):
                print("\n-- calls[0] in full (truncated to 8000 chars):")
                print(json.dumps(d["calls"][0], indent=1)[:8000])
        if shown and i >= n:
            break
