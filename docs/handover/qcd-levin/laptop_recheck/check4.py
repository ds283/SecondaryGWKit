# Laptop orchestrator's own re-check of prompt 26 review check 4. Reads only; writes nothing.
import gzip, json, random
R = "/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-24/readings/"
H = "/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-26/"
def fx(x): return float.fromhex(x) if isinstance(x, str) else x
def load(p):
    cols = None; recs = {}; rows = {}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line)
            c = o.get("c")
            if o["t"] == "class" and c == "QuadSourceIntegral": cols = o["columns"]
            elif o["t"] == "rec" and c in ("QuadSourceIntegral", "redshift", "wavenumber", "wavenumber_exit_time"):
                recs.setdefault(c, {})[o["d"]] = dict(o["k"])
            elif o["t"] == "row" and c == "QuadSourceIntegral": rows[o["d"]] = o["v"]
    kv = lambda d: fx(recs["wavenumber"][recs["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    out = {}
    for d, v in rows.items():
        r = recs["QuadSourceIntegral"][d]
        key = (kv(r["k"]), kv(r["q"]), kv(r["r"]), fx(recs["redshift"][r["z_response"]]["z"]))
        row = dict(zip(cols, v))
        assert key not in out
        out[key] = row
    return out
A = load(R + "Q-a.jsonl.gz"); B = load(R + "Q-b.jsonl.gz")
print("rows", len(A), len(B), "same keys", set(A) == set(B))
TF = sorted(k for k in A if B[k]["total_converged"] is True and A[k]["total_converged"] is False)
print("True->False", len(TF))
sample = json.load(open(H + "state/sample.json"))
srows = sample["rows"] if isinstance(sample, dict) else sample
skeys = [tuple(float.fromhex(x) for x in (r["key"] if isinstance(r, dict) else r)) for r in srows]
ctrl = sorted(skeys[3:])
print("sample rows", len(skeys), "controls", len(ctrl), "controls are True->True:", all(A[k]["total_converged"] and B[k]["total_converged"] for k in ctrl))
rng = random.Random(20261218)
d0 = rng.choice(TF); d1 = rng.choice([k for k in TF if k != d0]); d2 = rng.choice(ctrl)
mine = [d0, d1, d2]
hx = lambda k: "/".join(x.hex() for x in k)
for i, k in enumerate(mine):
    r = json.loads(open(H + f"review/review{i}.jsonl").read())
    rk = tuple(float.fromhex(x) for x in r["key"])
    row = A[rk]
    res = r["result"]
    tot = all(fx(res[c]) == fx(row[c]) and fx(res[c]).hex() == fx(row[c]).hex() for c in ("total", "total_abserr")) \
        and all(res[c] is row[c] for c in ("total_converged", "total_within_request"))
    md = json.loads(row["metadata"][1])
    stored = [g for sb in md["WKB_Levin"]["subintervals"] for g in sb.get("groups", [])]
    calls = [c for c in r["calls"] if c["kind"] == "group"]
    grp = len(stored) == len(calls) and all(
        s["label"] == c["group"] and s["value"] == fx(c["value"]) and s["abserr"] == fx(c["abserr"])
        and s["converged"] is c["converged"] for s, c in zip(stored, calls))
    cols = all(fx(r["compare"]["reported"][c][0]) == fx(row[c]) for c in ("numeric_quad", "WKB_Levin", "analytic_rad"))
    print(f"row {i}: seed draw {hx(k)}\n   replay key equals draw {rk == k}; total/total_abserr (hex) and both flags equal Q-a {tot} "
          f"[{fx(row['total']).hex()} {fx(row['total_abserr']).hex()} conv={row['total_converged']} within={row['total_within_request']}]; "
          f"{len(calls)} groups, every value/abserr/converged/label equal store metadata {grp}; numeric_quad/WKB_Levin/analytic_rad columns equal {cols}")
