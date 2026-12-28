"""perturbation-sound-speed prompt 02 (P1, P2): a table per class and value table from a
`--compare ... --json-summary` report: rows identical, differing, only in one store, unmatched; the
columns (and JSON keys) that differ that are not declared volatile; the volatile ones.

Usage: p1p2_report.py NAME SUMMARY.json"""

import json
import sys

name, path = sys.argv[1:]
r = json.load(open(path))
print(f"# P1/P2 by class, pair {name}\n# report {path}\n# A {r['a']}\n# B {r['b']}")
print(f"# identical overall: {r['identical']}; tables not compared: {r['not_compared']}\n")
print("class / value table | identical (volatile only) | differ | only A | only B | unmatched | compared rows")
computed, volatile = [], []
for c, cc in r["classes"].items():
    for label, t in [(c, cc["rows"])] + [(f"{c}.{vt}", v) for vt, v in cc["values"].items()]:
        print(
            f"{label} | {t['identical']} ({t['volatile_only']}) | {t['differ']} | {t['n_only_in_a']} | "
            f"{t['n_only_in_b']} | {t['n_unmatched']} | {t['identical'] + t['differ']}"
        )
        for col, s in t["columns"].items():
            computed.append((label, col, s))
        for col, s in t["volatile"].items():
            volatile.append((label, col, s["count"], s.get("json_keys")))
        for col in t["columns_only_in_a"] + t["columns_only_in_b"]:
            computed.append((label, col, "in one store only"))
    if cc["unresolvable_columns"]:
        print(f"  unresolvable columns in {c}: {cc['unresolvable_columns']}")
print("\n## columns and JSON keys that differ and are not declared volatile")
for label, col, s in computed:
    print(f"  {label}.{col}: {s}")
if not computed:
    print("  none")
print("\n## volatile columns that differ (declared by the factories)")
for label, col, n, keys in volatile:
    print(f"  {label}.{col}: {n}" + (f" keys {keys}" if keys else ""))
for p in r.get("pairings", []):
    print(f"\n## pairing: {json.dumps(p)}")
