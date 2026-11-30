"""Orchestrator's own reading of store_value_diff JSON, 07d Part C stop 1: every class except QuadSourceIntegral.
Prints per class: row identical/differ, rows in one store only, unmatched, columns in one only, the differing
columns with counts (and json keys), each value table's identical/differ/only/unmatched, unresolvable columns.
Then: total value-table rows identical, value-table rows differing, and the set of differing column names.
usage: python -I -B outside_qsi_read.py <json>"""
import hashlib, json, sys
p = sys.argv[1]
print("input", p, hashlib.sha256(open(p, "rb").read()).hexdigest())
d = json.load(open(p))
print("a", d["a"]); print("b", d["b"]); print("not_compared", d["not_compared"])
tot_id = tot_diff = 0; bad = []; cols_all = {}
for name, x in d["classes"].items():
    if name == "QuadSourceIntegral":
        r = x["rows"]; print(f"{name}: rows identical {r['identical']} differ {r['differ']} only {len(r['only_in_a'])}/{len(r['only_in_b'])} unmatched {len(r['unmatched'])} (read separately)"); continue
    r = x["rows"]
    cols = {c: (v.get("count"), sorted(v.get("json_keys", {}))) for c, v in r["columns"].items()}
    for c in cols: cols_all.setdefault(c, set()).add(name)
    if r["only_in_a"] or r["only_in_b"] or r["unmatched"] or r["columns_only_in_a"] or r["columns_only_in_b"] or x["unresolvable_columns"]:
        bad.append(name)
    vals = {}
    for vn, v in (x.get("values") or {}).items():
        vals[vn] = (v["identical"], v["differ"], len(v["only_in_a"]), len(v["only_in_b"]), len(v["unmatched"]), v["columns_only_in_a"], v["columns_only_in_b"])
        tot_id += v["identical"]; tot_diff += v["differ"]
        if v["differ"] or v["only_in_a"] or v["only_in_b"] or v["unmatched"] or v["columns_only_in_a"] or v["columns_only_in_b"]:
            bad.append(name + "." + vn)
    print(f"{name}: identical={x['identical']} rows id/diff {r['identical']}/{r['differ']} only {len(r['only_in_a'])}/{len(r['only_in_b'])} unmatched {len(r['unmatched'])} colonly {r['columns_only_in_a']} {r['columns_only_in_b']} unres {x['unresolvable_columns']}")
    print("   cols", cols); print("   values", vals)
print("value-table rows identical", tot_id, "differ", tot_diff)
print("differing columns outside QSI:", {c: sorted(s) for c, s in cols_all.items()})
print("structural problems:", bad if bad else "none")
