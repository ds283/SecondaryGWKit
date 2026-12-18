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
# second half: the re-run's own group values (recorded by recheck_wrap.py) against the store, by this reader
Q = "/Users/ds283/Documents/Code/SecondaryGWKit/var/laptop-recheck-26/out/replay/recheck.jsonl"
rv = {tuple(json.loads(l)["key"]): json.loads(l) for l in open(H + "review/review0.jsonl").readlines() + open(H + "review/review1.jsonl").readlines() + open(H + "review/review2.jsonl").readlines()}
for l in open(Q):
    r = json.loads(l)
    k = tuple(float.fromhex(x) for x in r["key"])
    row = A[k]
    md = json.loads(row["metadata"][1])
    stored = [[s["z_max"].hex(), s["z_min"].hex(), g["label"], float(g["value"]).hex(), float(g["abserr"]).hex(), bool(g["converged"])]
              for s in md["WKB_Levin"]["subintervals"] for g in s["groups"]]
    mine = r["compare"]["recheck_groups"]
    tots = r["compare"]["recheck_totals"]
    st = [fx(row["total"]).hex(), fx(row["total_abserr"]).hex(), row["total_converged"], row["total_within_request"]]
    diffs = [(a, b) for a, b in zip(stored, mine) if a != b]
    o = rv[tuple(r["key"])]
    strip = lambda cs: [{kk: v for kk, v in c.items() if kk not in ("wall",)} for c in cs]
    print(f"{'/'.join(r['key'])}:\n   groups {len(mine)} (store {len(stored)}), every z_max, z_min, label, value, abserr, converged equal by hex: {len(stored) == len(mine) and not diffs} {diffs[:2]}\n"
          f"   total, total_abserr, both flags equal Q-a by hex: {tots == st}; replay's own compare reproduces {r['compare']['reproduces']} mismatches {r['compare']['mismatches']}\n"
          f"   result and every call (wall time aside) equal the review's re-replay: {r['result'] == o['result'] and strip(r['calls']) == strip(o['calls'])}")
