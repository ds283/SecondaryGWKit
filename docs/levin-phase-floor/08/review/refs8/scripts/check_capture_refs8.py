"""levin-phase-floor prompt 08, refs8 (new in refs8, after refs7's check_capture_refs7.py): an independent check of the 55
captures against 08's census, beyond x1_capture_refs8.py's own ``capture_matches_census``, and the integrands' identity.

For each entry of out/capture_refs8.json it reads the capture's blob (its SHA-256 checked), unpickles it
(ray.cloudpickle; nothing is started), and compares with 08's census record of the call as extract_refs8.py read it
(out/census_calls_refs8.json, ``at_08``):
- from the blob: ``float.hex`` of value and abserr, converged, num_regions, max_depth, notify_label, x_span (hex); and
  the knot list the call was given (``kw["knots"]``), digested as Part A''s knots_lists_add.json and the worker's X10 do
  (SHA-256 of the JSON text of the hex list, separators "," and ":"), against the census's X10 ``sha256_passed`` and
  ``n_passed``;
- from the capture worker's own unit record (its emit.jsonl, the call's summary as the census records it): value and
  abserr (hex), converged, num_regions, max_depth, notify_label, x_span, the four counts (num_knot_checks,
  num_knot_values, num_knot_solves, knots_supplied) and X10's record (supplied, n_passed, sha256_passed, n_reader,
  sha256_reader, equal, x_span_reversed);
- the tool's route for the captured call (``route_of``; a group call must be Route B); the unit's status.
A capture checks iff every one of these is equal. Ray must be uninitialised here and in every capture worker (their bye).

Descriptive, not part of the check: the capture worker's whole call summary against the census checkpoint's whole call
summary (08's checkpoint, SHA-256 checked, read only for the 53 units), listing the keys that differ (timings expected).

**Integrand identity** (the brief's grouping rule): for each capture, the SHA-256 of the pickle (the worker's own
pickler, harness._GroupPickler, protocol 5, as the capture was written; v2) of {"f", "theta", "x_span"} (what tools.filon_reference reads of a call: ``call["f"]``, ``call["theta"]``,
``call["x_span"]``), re-pickled from the loaded blob. Calls with equal digests read one integrand; any other pair is read
apart. Writes out/capture_check_refs8.json (refusing to overwrite); exit 1 if any check fails or Ray is initialised.
Usage: PYTHONPATH=<tree>:<scripts> python -B check_capture_refs8.py
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import MAIN, header, sha256  # noqa: E402

CK08 = MAIN / "var" / "runs" / "levin-phase-floor-08-census-20261202T184219" / "checkpoint.jsonl"
CK08_SHA256 = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
X10_KEYS = ("supplied", "n_passed", "sha256_passed", "n_reader", "sha256_reader", "equal", "x_span_reversed")


def hx(x):
    if isinstance(x, dict):
        x = x["hex"]
    return float.fromhex(x).hex() if isinstance(x, str) else float(x).hex()


def knots_sha(hex_list):
    return None if hex_list is None else hashlib.sha256(json.dumps(hex_list, separators=(",", ":")).encode()).hexdigest()


def summary_fields(c):
    x10 = (c.get("knots_08") or {}).get("x10") or {}
    return {"value": hx(c["value"]), "abserr": hx(c["abserr"]), "converged": bool(c["converged"]),
            "num_regions": c["num_regions"], "max_depth": c["max_depth"], "notify_label": c["notify_label"],
            "x_span": [hx(x) for x in c["x_span"]], "num_knot_checks": c.get("num_knot_checks"),
            "num_knot_values": c.get("num_knot_values"), "num_knot_solves": c.get("num_knot_solves"),
            "knots_supplied": c.get("knots_supplied"), "x10": {k: x10.get(k) for k in X10_KEYS}}


def diff_keys(a, b, pre=""):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(pre + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_keys(a[k], b[k], pre + k + ".")
        elif a[k] != b[k]:
            out.append(pre + k)
    return out


def main():
    out_p = ROOT / "out" / "capture_check_refs8.json"
    if out_p.exists():
        raise SystemExit(f"{out_p} exists")
    cap_p, cen_p = ROOT / "out" / "capture_refs8.json", ROOT / "out" / "census_calls_refs8.json"
    caps = json.loads(cap_p.read_text())
    cen = {(c["unit"], c["index"]): c for c in json.loads(cen_p.read_text())["calls"]}
    import ray
    import ray.cloudpickle as cp
    from tools.filon_reference import route_of

    # the capture workers' unit records and byes
    units, byes = {}, {}
    for d in sorted({e["dir"] for e in caps}):
        for line in open(Path(d) / "emit.jsonl"):
            m = json.loads(line)
            if m["kind"] == "unit":
                units[m["data"]["unit"]] = m["data"]
            elif m["kind"] == "bye":
                byes[d] = m.get("ray_initialized")
    # 08's census records of the same units, whole (descriptive)
    if sha256(CK08) != CK08_SHA256:
        raise SystemExit("08's census checkpoint has another SHA-256")
    want_units = {e["unit"] for e in caps}
    census_units = {}
    with open(CK08) as f:
        for line in f:
            head = line[:200]
            u = head.split('"unit": "', 1)[1].split('"', 1)[0] if '"unit": "' in head else None
            if u in want_units:
                census_units[u] = json.loads(line)["data"]
    rows, ok = [], True
    for e in caps:
        with open(Path(e["dir"]) / e["pickle"], "rb") as f:
            f.seek(e["offset"])
            blob = f.read(e["length"])
        if hashlib.sha256(blob).hexdigest() != e["sha256"]:
            raise SystemExit(f"{e['unit']} {e['index']}: blob SHA-256 differs")
        rec = cp.loads(blob)
        c8 = cen[(e["unit"], e["index"])]["at_08"]
        want = {"value": hx(c8["value"]), "abserr": hx(c8["abserr"]), "converged": bool(c8["converged"]),
                "num_regions": c8["num_regions"], "max_depth": c8["max_depth"], "notify_label": c8["notify_label"],
                "x_span": [hx(x) for x in c8["x_span"]], "num_knot_checks": c8["num_knot_checks"],
                "num_knot_values": c8["num_knot_values"], "num_knot_solves": c8["num_knot_solves"],
                "knots_supplied": c8["knots_supplied"], "x10": {k: c8["x10"].get(k) for k in X10_KEYS}}
        kn = rec["kw"].get("knots")
        kn_hex = None if kn is None else [float(x).hex() for x in kn]
        blob_got = {"value": hx(rec["value"]), "abserr": hx(rec["abserr"]), "converged": bool(rec["converged"]),
                    "num_regions": rec["num_regions"], "max_depth": rec["max_depth"],
                    "notify_label": rec["notify_label"], "x_span": [hx(x) for x in rec["x_span"]],
                    "knots_n": None if kn_hex is None else len(kn_hex), "knots_sha256": knots_sha(kn_hex)}
        blob_want = {k: want[k] for k in ("value", "abserr", "converged", "num_regions", "max_depth", "notify_label",
                                          "x_span")}
        blob_want.update({"knots_n": want["x10"]["n_passed"], "knots_sha256": want["x10"]["sha256_passed"]})
        eq_blob = {k: blob_got[k] == blob_want[k] for k in blob_got}
        d = units.get(e["unit"])
        cs = [c for c in (d or {}).get("calls") or [] if c["index"] == e["index"]]
        summ = summary_fields(cs[0]) if len(cs) == 1 else None
        eq_summ = {k: (summ is not None and summ[k] == want[k]) for k in want}
        route = route_of(rec)
        # v2: re-pickled by the worker's own pickler (harness._GroupPickler, the lru_cache reducer); v1 called
        # ray.cloudpickle.dumps, which cannot pickle the groups' local lru_cache wrapper (record 06, nothing written)
        import io

        from harness import _GroupPickler

        buf = io.BytesIO()
        _GroupPickler(buf, protocol=5).dump({"f": rec["f"], "theta": rec["theta"], "x_span": rec["x_span"]})
        ident = hashlib.sha256(buf.getvalue()).hexdigest()
        # descriptive: whole call summary against the census's
        cu = census_units.get(e["unit"])
        cc = [c for c in (cu or {}).get("calls") or [] if c["index"] == e["index"]]
        whole_diff = diff_keys(cs[0], cc[0]) if len(cs) == 1 and len(cc) == 1 else ["<missing>"]
        good = (all(eq_blob.values()) and all(eq_summ.values()) and route == "B" and rec["unit"] == e["unit"]
                and rec["index"] == e["index"] and d is not None and d["status"] == "done"
                and byes.get(e["dir"]) is False)
        ok &= good
        rows.append({"sid": e["sid"], "unit": e["unit"], "index": e["index"], "census_08": want,
                     "blob": blob_got, "equal_blob": eq_blob, "capture_summary": summ, "equal_summary": eq_summ,
                     "route_of": route, "capture_unit_status": None if d is None else d["status"],
                     "worker_ray_initialized": byes.get(e["dir"]), "integrand_sha256": ident,
                     "whole_summary_keys_differing_descriptive": whole_diff, "blob_bytes": len(blob),
                     "blob_sha256": e["sha256"], "pickle": str(Path(e["dir"]) / e["pickle"]), "offset": e["offset"],
                     "length": e["length"], "check": good})
        print(f"{e['sid']:24s} route {route}; blob {all(eq_blob.values())}; summary {all(eq_summ.values())}; "
              f"knots {blob_got['knots_n']} {str(blob_got['knots_sha256'])[:12]}; integrand {ident[:16]}; "
              f"whole-summary keys differing {whole_diff}; check {good}")
    # integrand groups
    groups = {}
    for r in rows:
        groups.setdefault(r["integrand_sha256"], []).append(r["sid"])
    shared = {k: v for k, v in groups.items() if len(v) > 1}
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: the captures checked against 08's census",
                 [cap_p, cen_p, CK08])
    out_p.write_text(json.dumps({"header": hdr, "all_check": ok, "ray_initialized": ray.is_initialized(),
                                 "workers_ray_initialized": byes, "n_integrands": len(groups),
                                 "integrand_groups": groups, "rows": rows}, indent=1))
    for l in hdr:
        print(l)
    print(f"{len(rows)} captures; all check: {ok}; ray initialized: {ray.is_initialized()}; workers' byes: {byes}")
    print(f"{len(groups)} distinct integrands; shared by more than one call: {json.dumps(shared, indent=1)}")
    print(f"wrote {out_p} {sha256(out_p)}")
    return 0 if ok and not ray.is_initialized() and len(rows) == 55 else 1


if __name__ == "__main__":
    sys.exit(main())
