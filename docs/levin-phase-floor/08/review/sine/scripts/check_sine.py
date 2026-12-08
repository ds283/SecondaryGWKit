"""levin-phase-floor 08 Part C, the f[1] leaves: every capture checked bit for bit against 08's census before any leaf of
it is read (state/rule_ref48_and_topup_sine.md section 1 item 0). New here.

Per capture of the manifests out/captures/captures_*.json dealt to this worker (manifest j to worker j % N):
- the blob's SHA-256 equals the manifest's; the unit matched (span, label, atol of every call, and their count);
- **the call replayed** at 08's code (``AdaptiveLevin.levin_quadrature.adaptive_levin_sincos`` of this worktree,
  module SHA-256 checked, with the captured x_span, f, theta and kw, the knots among them) equals the census by
  ``float.hex`` in value and abserr, and in converged, num_regions, max_depth, num_knot_checks, num_knot_values,
  num_knot_solves and knots_supplied;
- the captured ``kw["knots"]`` as the census hashed it (the JSON of the hex list in the order passed, separators ``,``
  and ``:``) has the census's SHA-256 and length;
- Part A''s ``knots_add.call_knots_add`` (the harness copy, byte for byte) on the captured integrand gives the census's
  per-component reading exactly, and knots on f[1] only.
Writes OUT_DIR/check_<worker>.json (per capture every comparison); exit 3 if any capture does not check (a stop).
Usage: PYTHONPATH=<tree> python -B check_sine.py I N OUT_DIR
"""

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))  # the captures unpickle through the harness; knots_add
sys.path.insert(0, str(HERE))
from prov_sine import ROOT, check_module, header_dict  # noqa: E402


def knots_sha(hex_list):
    return None if hex_list is None else hashlib.sha256(json.dumps(hex_list, separators=(",", ":")).encode()).hexdigest()


def main():
    part, nparts, out_dir = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"check_{part}.json"
    if out_p.exists():
        raise SystemExit(f"{out_p} exists")
    import ray
    import ray.cloudpickle as cp

    import AdaptiveLevin.levin_quadrature as LQ
    import knots_add as KA

    lq_sha = check_module(LQ)
    mans = sorted(Path(os.environ.get("SINE_CAPTURES", ROOT / "out" / "captures")).glob("captures_*.json"))  # env: smoke only
    mine = [m for j, m in enumerate(mans) if j % nparts == part]
    rows, n_bad = [], 0
    t_all = time.perf_counter()
    for mp in mine:
        man = json.loads(mp.read_text())
        for e in man["captures"]:
            t0 = time.perf_counter()
            row = {"unit": e["unit"], "index": e["index"], "manifest": mp.name}
            try:
                if "error" in e or not e["matched"]:
                    raise RuntimeError(f"capture not matched: {e.get('error')}")
                with open(e["path"], "rb") as fh:
                    fh.seek(e["offset"])
                    blob = fh.read(e["length"])
                row["blob_sha_equal"] = hashlib.sha256(blob).hexdigest() == e["sha256"]
                rec = cp.loads(blob)
                cen = e["census"]
                kw = dict(rec["kw"])
                d = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **kw)
                got = {"value": float(d["value"]).hex(), "abserr": float(d["abserr"]).hex(),
                       "converged": d["converged"], "num_regions": d["num_regions"], "max_depth": d["max_depth"],
                       "num_knot_checks": d.get("num_knot_checks"), "num_knot_values": d.get("num_knot_values"),
                       "num_knot_solves": d.get("num_knot_solves"), "knots_supplied": d.get("knots_supplied")}
                row["replay"] = got
                row["replay_equal"] = {k: got[k] == cen[k] for k in got}
                kn = kw.get("knots")
                hl = None if kn is None else [float(x).hex() for x in kn]
                row["knots_sha_equal"] = knots_sha(hl) == cen["sha256_passed"] and len(hl or []) == cen["n_passed"]
                lo, hi = min(rec["x_span"]), max(rec["x_span"])
                _, _, _, comps = KA.call_knots_add({"x_span": rec["x_span"], "f": rec["f"], "theta": rec["theta"]},
                                                   lo, hi)
                rd = None if comps is None else [[c["component"], c["how"],
                                                  None if c["knots"] is None else len(c["knots"])] for c in comps]
                row["components"] = rd
                row["components_equal"] = rd == cen["components"]
                row["f1_only"] = bool(rd) and all((n or 0) == 0 for i, _, n in rd if i != 1) and any(
                    i == 1 and (n or 0) > 0 for i, _, n in rd)
                row["ok"] = bool(row["blob_sha_equal"] and all(row["replay_equal"].values()) and row["knots_sha_equal"]
                                 and row["components_equal"] and row["f1_only"])
            except Exception:
                row["ok"] = False
                row["error"] = traceback.format_exc()[-2000:]
            row["wall_s"] = time.perf_counter() - t0
            n_bad += not row["ok"]
            rows.append(row)
            print(f"{row['unit']}#{row['index']}: {'ok' if row['ok'] else 'DOES NOT CHECK'} {row['wall_s']:.2f} s",
                  flush=True)
    if ray.is_initialized():
        raise SystemExit("Ray is initialised")
    doc = {"header": header_dict(__file__, inputs=[HERE / "harness" / "knots_add.py"] + mine), "module_sha256": lq_sha,
           "worker": part, "nparts": nparts, "rows": rows, "n_checked": len(rows), "n_bad": n_bad,
           "wall_s": time.perf_counter() - t_all}
    out_p.write_text(json.dumps(doc))
    print(f"worker {part}: {len(rows)} captures checked, {n_bad} do not check, {doc['wall_s']:.0f} s")
    if n_bad:
        sys.exit(3)


if __name__ == "__main__":
    main()
