"""
handover prompt 29a, Part C, the route's check: takes out of a kept reading of a store (tools/store_value_diff.py's `reading` format, a
gzipped text file; no store is opened) what c29a_route.py compares with: the source and response redshifts, the exit times, and the
QuadSourceIntegral rows with their totals, errors and metadata.

    python -B c29a_stored.py READING.jsonl.gz OUT.json.gz
"""
import gzip
import hashlib
import json
import sys

num = lambda v: float.fromhex(v) if isinstance(v, str) and v.startswith(("0x", "-0x")) else v[1] if isinstance(v, list) and v[0] == "s" else v
cols, key, row = {}, {}, {}
want = {"redshift", "wavenumber", "wavenumber_exit_time", "tolerance", "QuadSourceIntegral"}
with gzip.open(sys.argv[1], "rt") as f:
    for line in f:
        d = json.loads(line)
        c = d.get("c")
        if d["t"] == "reading":
            store = d["store"]
        if c not in want:
            continue
        if d["t"] == "class":
            cols[c] = d["columns"]
        elif d["t"] == "rec":
            key[c, d["d"]] = dict(d["k"])
        elif d["t"] == "row":
            row[c, d["d"]] = dict(zip(cols[c], map(num, d["v"])))
z = {d: num(k["z"]) for (c, d), k in key.items() if c == "redshift"}
flags = {d: r for (c, d), r in row.items() if c == "redshift"}
kw = {d: {a: num(b) for a, b in k.items()} for (c, d), k in key.items() if c == "wavenumber"}
tol = {d: {a: num(b) for a, b in k.items()} for (c, d), k in key.items() if c == "tolerance"}
exits = {d: (kw[k["k"]], row[c, d]) for (c, d), k in key.items() if c == "wavenumber_exit_time"}
rows = []
for (c, d), k in key.items():
    if c != "QuadSourceIntegral":
        continue
    v = row[c, d]
    rows.append(dict(k=exits[k["k"]][0], q=exits[k["q"]][0], r=exits[k["r"]][0], z_r=z[k["z_response"]], z_max=z[k["z_source_max"]],
                     atol=tol[k["atol"]], rtol=tol[k["rtol"]], **{n: x for n, x in v.items() if n not in ("version", "metadata")},
                     metadata=json.loads(v["metadata"]) if v.get("metadata") else None))  # fmt: skip
out = dict(reading=sys.argv[1], sha256=hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), store=store,
           source=sorted((z[d] for d, r in flags.items() if r["source"]), reverse=True), response=sorted((z[d] for d, r in flags.items() if r["response"]), reverse=True),
           exits=[dict(k=a, **{n: x for n, x in r.items() if n.startswith("z_")}) for a, r in exits.values()], rows=rows)  # fmt: skip
with gzip.open(sys.argv[2], "wt") as f:
    json.dump(out, f)
r = rows[0]
print(len(out["source"]), len(out["response"]), len(rows), out["exits"][0], {k: v for k, v in r.items() if k != "metadata"})
