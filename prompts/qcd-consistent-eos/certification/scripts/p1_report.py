"""qcd-consistent-eos prompt 04 (P1, Q1, Q2): a table per class and value table from a
`--compare ... --json-summary` report: rows identical, differing, only in one store, unmatched; the
columns (and JSON keys) that differ that are not declared volatile; the volatile ones; classes and
tables held by one reading only.
Adapted from prompts/perturbation-sound-speed/certification/scripts/p1p2_report.py.

Usage: p1_report.py NAME SUMMARY.json"""

import json
import sys

name, path = sys.argv[1:]
r = json.load(open(path))
print(f"# P1 by class, pair {name}\n# report {path}\n# A {r['a']}\n# B {r['b']}")
print(
    f"# identical overall: {r['identical']}; tables not compared: {r['not_compared']}\n"
)
print(
    "class / value table | identical (volatile only) | differ | only A | only B | unmatched | compared rows"
)
computed, volatile, one_side = [], [], []
for c, cc in r["classes"].items():
    if "class_only_in" in cc:
        one_side.append(f"class {c}: in reading {cc['class_only_in'].upper()} only")
    for label, t in [(c, cc["rows"])] + [
        (f"{c}.{vt}", v) for vt, v in cc["values"].items()
    ]:
        if "table_only_in" in t:
            one_side.append(
                f"table {label}: in reading {t['table_only_in'].upper()} only"
            )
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

tables = [
    t for cc in r["classes"].values() for t in [cc["rows"], *cc["values"].values()]
]
print("\n## totals")
for key in ("identical", "differ", "n_only_in_a", "n_only_in_b", "n_unmatched"):
    print(f"  {key}: {sum(t[key] for t in tables)}")
print("\n## classes and tables held by one reading only")
for line in one_side:
    print(f"  {line}")
if not one_side:
    print("  none")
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
