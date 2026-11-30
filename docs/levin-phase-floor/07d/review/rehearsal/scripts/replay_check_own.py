"""07d Part C orchestrator's own check of the R33 records replay against R33's store (not the agent's check).
Each unit's recomputed row total, total_abserr, analytic_rad and total_converged against the store's row; every group
record against the one group call whose (1+z)-scaled value and abserr, converged, phase_limited and regions equal it;
every analytic Levin block against the `analytic <B>` calls with equal abserr, converged, phase_limited and regions.
Also sums the cc_07d counts over the matched calls. usage: replay_check_own.py <R33 primary> <replay dir>"""
import collections, glob, hashlib, json, sqlite3, sys
from pathlib import Path

primary, rdir = Path(sys.argv[1]), Path(sys.argv[2])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("script", sha(__file__))
shards = sorted(primary.parent.glob(primary.stem + "-shard*.sqlite"))
store = {}
for sh in shards:
    n = int(sh.stem.split("shard")[-1])
    c = sqlite3.connect(f"file:{sh}?mode=ro", uri=True)
    zz = {s: z for s, z in c.execute("select serial, z from redshift")}
    for serial, zs, tot, ae, ar, conv, md in c.execute(
            "select serial, z_response_serial, total, total_abserr, analytic_rad, total_converged, metadata from QuadSourceIntegral"):
        store[(n, serial)] = dict(z=zz[zs], total=tot, abserr=ae, ar=ar, conv=bool(conv), md=json.loads(md))
    c.close()
print("store rows", len(store))
units = {}
for f in sorted(glob.glob(str(rdir / "*/emit.jsonl"))):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "unit":
            d = r["data"]
            assert (d["shard"], d["serial"]) not in units, d["unit"]
            units[(d["shard"], d["serial"])] = d
print("units", len(units), "status", collections.Counter(d["status"] for d in units.values()),
      "keys equal to store", set(units) == set(store))
hx = lambda x: x["hex"]
rows_ok = 0; bad_rows = []
grp = dict(n=0, ok=0, multi=0); ana = dict(n=0, ok=0, multi=0); bad = []
cc = {"group": collections.Counter(), "analytic": collections.Counter()}
cc_calls = {"group": collections.Counter(), "analytic": collections.Counter()}
heads = collections.Counter(); lq = collections.Counter()
for key, d in sorted(units.items()):
    s = store[key]; res = d["result"]
    heads[d["tree_head"] + " " + repr(d["tree_status_short"])] += 1
    row = (hx(res["total"]) == s["total"].hex() and hx(res["total_abserr"]) == s["abserr"].hex()
           and hx(res["analytic_rad"]) == s["ar"].hex() and str(res["total_converged"]) == str(s["conv"]))
    rows_ok += row
    if not row: bad_rows.append(key)
    scale = 1.0 + float(s["z"])
    for i, sub in enumerate(s["md"]["WKB_Levin"]["subintervals"]):
        for j, g in enumerate(sub.get("groups", [])):
            grp["n"] += 1
            m = [c for c in d["calls"]
                 if (scale * float.fromhex(hx(c["value"]))).hex() == float(g["value"]).hex()
                 and (scale * float.fromhex(hx(c["abserr"]))).hex() == float(g["abserr"]).hex()
                 and c["converged"] == g["converged"] and c["phase_limited"] == g["phase_limited"]
                 and c["num_regions"] == g["regions"]]
            if len(m) > 1:  # twin groups (q = r) can share every field: the group label decides
                grp["twins"] = grp.get("twins", 0) + 1
                m = [c for c in m if c["group"] == g["label"]]
            if len(m) == 1:
                grp["ok"] += 1
                for k_, v in m[0]["cc_07d"].items():
                    cc["group"][k_] += v; cc_calls["group"][k_] += v > 0
            else:
                grp["multi"] += len(m) > 1; bad.append((key, "group", i, j, len(m)))
    for rad in ("0pt5", "2pt5"):
        for blk, rec in ((s["md"].get("analytic") or {}).get(rad) or {}).get("Levin", {}).items():
            ana["n"] += 1
            name = "analytic " + blk.removesuffix("_data")
            m = [c for c in d["other_calls"] if c["notify_label"] == name
                 and hx(c["abserr"]) == float(rec["abserr"]).hex() and c["converged"] == rec["converged"]
                 and c["phase_limited"] == rec["phase_limited"] and c["num_regions"] == rec["regions"]]
            if m:
                ana["ok"] += 1; ana["multi"] += len(m) > 1
                if len({json.dumps(c["cc_07d"], sort_keys=True) for c in m}) != 1: bad.append((key, rad, blk, "cc differ"))
                for k_, v in m[0]["cc_07d"].items():
                    cc["analytic"][k_] += v; cc_calls["analytic"][k_] += v > 0
            else:
                bad.append((key, rad, blk, 0))
    lq[d["modules"].get("AdaptiveLevin.levin_quadrature", {}).get("sha256", "?") if isinstance(d.get("modules"), dict) else "?"] += 1
print("tree heads", dict(heads))
print("rows: total, total_abserr, analytic_rad, total_converged equal to store:", rows_ok, "of", len(units), "bad", bad_rows[:10])
print("group records", grp, "analytic blocks", ana, "unmatched/ambiguous", len(bad), bad[:10])
for t in ("group", "analytic"):
    print(t, "cc sums", dict(cc[t]), "calls with count > 0", dict(cc_calls[t]))
