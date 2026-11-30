"""levin-phase-floor prompt 07d, refs7 (new in refs7): an independent check of the seven captures, beyond
x1_capture_refs7.py's own ``capture_matches_census``.

For each entry of out/capture_refs7.json it reads the capture's blob (its SHA-256 checked), unpickles it
(ray.cloudpickle; nothing is started), and compares with 07d's census record of the call as extract_refs7.py read it
(out/census_calls_refs7.json): ``float.hex`` of value and abserr, converged, num_regions, max_depth, notify_label, and the
captured x_span (hex) with the census's. It also records the tool's route for the captured call (``route_of``; a group
call must be Route B), the captured kw's rtol and atol, and the blob's size. Writes out/capture_check_refs7.json; exit 1
if any comparison fails. Usage: PYTHONPATH=<tree>:<scripts> python -B check_capture_refs7.py
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import header, sha256  # noqa: E402


def hx(x):
    """v2: the capture records value and abserr as hex strings (v1 assumed floats and stopped at 04)."""
    return float.fromhex(x).hex() if isinstance(x, str) else float(x).hex()


def main():
    out_p = ROOT / "out" / "capture_check_refs7.json"
    if out_p.exists():
        raise SystemExit(f"{out_p} exists")
    cap_p, cen_p = ROOT / "out" / "capture_refs7.json", ROOT / "out" / "census_calls_refs7.json"
    caps = json.loads(cap_p.read_text())
    cen = {(c["unit"], c["index"]): c for c in json.loads(cen_p.read_text())["calls"]}
    import ray
    import ray.cloudpickle as cp
    from tools.filon_reference import route_of

    rows, ok = [], True
    for e in caps:
        with open(Path(e["dir"]) / e["pickle"], "rb") as f:
            f.seek(e["offset"])
            blob = f.read(e["length"])
        if hashlib.sha256(blob).hexdigest() != e["sha256"]:
            raise SystemExit(f"{e['unit']} {e['index']}: blob SHA-256 differs")
        rec = cp.loads(blob)
        c = cen[(e["unit"], e["index"])]["at_07d"]
        got = {"value": hx(rec["value"]), "abserr": hx(rec["abserr"]), "converged": bool(rec["converged"]),
               "num_regions": rec["num_regions"], "max_depth": rec["max_depth"], "notify_label": rec["notify_label"],
               "x_span": [float(x).hex() for x in rec["x_span"]]}
        want = {k: c[k] for k in got}
        want["value"], want["abserr"] = float.fromhex(c["value"]).hex(), float.fromhex(c["abserr"]).hex()
        same = {k: got[k] == want[k] for k in got}
        route = route_of(rec)
        good = all(same.values()) and route == "B" and rec["unit"] == e["unit"] and rec["index"] == e["index"]
        ok &= good
        rows.append({"sid": e["sid"], "unit": e["unit"], "index": e["index"], "captured": got, "census_07d": want,
                     "equal": same, "route_of": route, "kw_rtol": rec["kw"].get("rtol"), "kw_atol": rec["kw"].get("atol"),
                     "blob_bytes": len(blob), "blob_sha256": e["sha256"], "pickle": str(Path(e["dir"]) / e["pickle"]),
                     "offset": e["offset"], "length": e["length"], "check": good})
        print(f"{e['sid']:24s} route {route}; equal {same}; check {good}")
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d refs7: the captures checked against 07d's census",
                 [cap_p, cen_p])
    out_p.write_text(json.dumps({"header": hdr, "all_check": ok, "ray_initialized": ray.is_initialized(), "rows": rows},
                                indent=1))
    for l in hdr:
        print(l)
    print(f"all check: {ok}; ray initialized: {ray.is_initialized()}")
    print(f"wrote {out_p} {sha256(out_p)}")
    return 0 if ok and not ray.is_initialized() else 1


if __name__ == "__main__":
    sys.exit(main())
