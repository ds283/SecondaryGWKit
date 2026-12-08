"""levin-phase-floor 08 Part C, the f[1] leaves: the smoke test's inputs (not scored). New here.
One leaf at a position beyond every position the run can draw (>= 400) of one stratum: its unit's census record as
plan_units_sine.py writes it (the same code path, restricted to that unit), a capture spec and a one-leaf batch file,
all under state/smoke/. Usage: python -B smoke_units_sine.py STRATUM POSITION
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import CENSUS_RUN, ROOT, header_dict  # noqa: E402

stratum, pos = sys.argv[1], int(sys.argv[2])
assert pos >= 400
sm = ROOT / "state" / "smoke"
sm.mkdir(parents=True, exist_ok=False)
order = json.loads((ROOT / "state" / "sample_sine_order.json").read_text())
r = order["strata"][stratum]["order"][pos]
with open(CENSUS_RUN / "checkpoint.jsonl", "rb") as f:
    for line in f:
        d = json.loads(line)
        if d["unit"] == r["uid"]:
            d = d["data"]
            break
calls = [("group", c) for c in d["calls"]] + [("analytic", c) for c in d["other_calls"]]
c = {c_["index"]: c_ for _, c_ in calls}[r["index"]]
x10 = (c.get("knots_08") or {}).get("x10") or {}
u = {"uid": r["uid"], "rtol": d["rtol"], "shard": d["shard"], "serial": d["serial"], "k_key": d["k_key"],
     "calls": [{"index": c_["index"], "kind": k, "notify_label": c_["notify_label"],
                "x_span": [x["hex"] for x in c_["x_span"]], "atol": float(c_["atol"]).hex()} for k, c_ in calls],
     "capture": {str(r["index"]): {
         "notify_label": c["notify_label"], "value": c["value"]["hex"], "abserr": c["abserr"]["hex"],
         "converged": c["converged"], "num_regions": c["num_regions"], "max_depth": c["max_depth"],
         "num_knot_checks": c.get("num_knot_checks"), "num_knot_values": c.get("num_knot_values"),
         "num_knot_solves": c.get("num_knot_solves"), "knots_supplied": c.get("knots_supplied"),
         "n_passed": x10.get("n_passed"), "sha256_passed": x10.get("sha256_passed"),
         "components": x10.get("components"), "rtol": c.get("rtol"), "atol": c.get("atol"), "elapsed": c.get("elapsed")}}}
hdr = header_dict(__file__)
(sm / "units_smoke.json").write_text(json.dumps({"header": hdr, "units": {r["uid"]: u}}))
(sm / "spec_smoke.json").write_text(json.dumps({"name": "smoke", "units": [
    {"uid": r["uid"], "rtol": d["rtol"], "shard": d["shard"], "serial": d["serial"], "capture": [r["index"]]}]}))
(sm / "batch_smoke.json").write_text(json.dumps({"header": hdr, "batch": "smoke", "leaves": [
    {"id": r["id"], "stratum": stratum, "pos": pos, "uid": r["uid"], "index": r["index"], "rtol": r["rtol"],
     "census": r["census"]}]}))
print(r["id"], r["uid"], r["index"], r["label"], "knots", r["census"]["knots_inside_08"], "V", float.fromhex(r["census"]["V"]))
