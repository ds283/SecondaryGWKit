"""levin-phase-floor 08 Part C, the f[1] leaves: the units and calls to capture, and batch 1. New here.

From the saved orders (state/sample_sine_order.json), positions 0-399 of every stratum (every position the top-up rule
can reach; state/rule_ref48_and_topup_sine.md section 3): the calls (unit, index) holding them. One pass over 08's census
checkpoint (SHA-256 checked first) reads, for each such unit, its shard, serial, rtol and k_key and **every** call's
index, span (hex), notify_label and atol (hex), for the capture's match check (Part A's capture_worker_08), and for each
call to capture the census fields its replay is checked against (value, abserr, converged, num_regions, max_depth, the
three knot counts, knots_supplied, the passed list's length and SHA-256, X10's per-component reading) and its
``elapsed`` (the census's solve wall, for the projection of the checks).

Writes state/units_sine.json; state/capture_specs/cap_<rtol>_<k_key>.json (Part A's capture spec: {"name", "units":
[{"uid", "rtol", "shard", "serial", "capture": [index, ...]}]}, one per rtol x k_key, so the producer cache is built once
a spec); state/batch_1.json (positions 0-47 of every stratum, by the rule). Refuses to overwrite.
Usage: python -B plan_units_sine.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import CENSUS_CKPT_SHA, CENSUS_RUN, ROOT, header_dict, sha256  # noqa: E402

MAX_POS = 400
BATCH1 = 48


def main():
    st = ROOT / "state"
    out_u, out_b1, cdir = st / "units_sine.json", st / "batch_1.json", st / "capture_specs"
    for p in (out_u, out_b1, cdir):
        if p.exists():
            raise SystemExit(f"{p} exists")
    order_p = st / "sample_sine_order.json"
    order = json.loads(order_p.read_text())
    want = defaultdict(set)
    for name, s in order["strata"].items():
        for r in s["order"][:MAX_POS]:
            want[r["uid"]].add(int(r["index"]))
    ck = CENSUS_RUN / "checkpoint.jsonl"
    if sha256(ck) != CENSUS_CKPT_SHA:
        raise SystemExit("the census checkpoint's SHA-256 differs")
    units = {}
    with open(ck, "rb") as f:
        for line in f:
            r = json.loads(line)
            uid = r["unit"]
            if uid not in want:
                continue
            d = r["data"]
            calls = [("group", c) for c in d["calls"]] + [("analytic", c) for c in d["other_calls"]]
            u = {"uid": uid, "rtol": d["rtol"], "shard": d["shard"], "serial": d["serial"], "k_key": d["k_key"],
                 "calls": [{"index": c["index"], "kind": k, "notify_label": c["notify_label"],
                            "x_span": [x["hex"] for x in c["x_span"]], "atol": float(c["atol"]).hex()}
                           for k, c in calls],
                 "capture": {}}
            byi = {c["index"]: c for _, c in calls}
            for i in sorted(want[uid]):
                c = byi[i]
                x10 = (c.get("knots_08") or {}).get("x10") or {}
                u["capture"][str(i)] = {
                    "notify_label": c["notify_label"], "value": c["value"]["hex"], "abserr": c["abserr"]["hex"],
                    "converged": c["converged"], "num_regions": c["num_regions"], "max_depth": c["max_depth"],
                    "num_knot_checks": c.get("num_knot_checks"), "num_knot_values": c.get("num_knot_values"),
                    "num_knot_solves": c.get("num_knot_solves"), "knots_supplied": c.get("knots_supplied"),
                    "n_passed": x10.get("n_passed"), "sha256_passed": x10.get("sha256_passed"),
                    "components": x10.get("components"), "rtol": c.get("rtol"), "atol": c.get("atol"),
                    "elapsed": c.get("elapsed")}
            units[uid] = u
    missing = sorted(set(want) - set(units))
    if missing:
        raise SystemExit(f"units not found in the census: {missing[:10]}")
    hdr = header_dict(__file__, inputs=[order_p], named=[ck])
    out_u.write_text(json.dumps({"header": hdr, "max_pos": MAX_POS, "units": units}))
    cdir.mkdir()
    groups = defaultdict(list)
    for uid, u in sorted(units.items()):
        groups[(u["rtol"], u["k_key"])].append({"uid": uid, "rtol": u["rtol"], "shard": u["shard"],
                                                "serial": u["serial"], "capture": sorted(int(i) for i in u["capture"])})
    for (rt, kk), us in sorted(groups.items()):
        name = f"cap_{rt}_{kk}"
        (cdir / f"{name}.json").write_text(json.dumps({"name": name, "units": us}, indent=0))
    b1 = []
    for name, s in order["strata"].items():
        for r in s["order"][:BATCH1]:
            b1.append({"id": r["id"], "stratum": name, "pos": r["pos"], "uid": r["uid"], "index": r["index"],
                       "rtol": r["rtol"], "census": r["census"]})
    out_b1.write_text(json.dumps({"header": hdr, "batch": 1, "leaves": b1}))
    n_calls = sum(len(u["capture"]) for u in units.values())
    el = sum(float(c["elapsed"] or 0) for u in units.values() for c in u["capture"].values())
    print(f"units {len(units)}; calls to capture {n_calls}; capture specs {len(groups)} "
          f"({', '.join(f'{k[0]}|{k[1]}:{len(v)}' for k, v in sorted(groups.items()))}); census elapsed of those calls "
          f"{el:.0f} s; batch 1 {len(b1)} leaves")
    for p in [out_u, out_b1] + sorted(cdir.glob("*.json")):
        print(f"{p.name} sha256 {sha256(p)}")


if __name__ == "__main__":
    main()
