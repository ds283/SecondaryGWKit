"""levin-phase-floor prompt 09 Part A: one read-only pass over 08's census, and the F2 / C-ref selections
(rules_09.md sections 4 and 5). New in 09.

Checks the checkpoint's SHA-256 first. For every unit: from the checkpoint, the analytic route's flag
(``analytic_06h.h.converged``), status and pickle pointer; from its pickle record (SHA-256 checked), ``result_full``'s
``numeric_quad_subintervals`` (z_max, z_min, value, abserr by hex) and the partition's sub-interval methods. Then:
- C-ref: D-rtol's rows with d/e7 > 1 (rtol_pairs_d.json), and the control: seam rows with d = 0 exactly and at least
  one numeric_quad sub-interval, 26 drawn from those with no group call and 23 from those with one, as the 49 split,
  by random.Random(seed).sample over each stratum in rows.json order (seed: state/seed_cref_09.txt, first token);
- F2: every unit with at least one numeric_quad sub-interval, both rtols; ``cref`` set on the C-ref rows' 1e-7 units.
Writes OUT_DIR/census_scan_09.jsonl, OUT_DIR/selection_cref_09.json, OUT_DIR/units_nq_09.json.
Usage: python -B select_nq_09.py OUT_DIR
"""

import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import CHECKPOINT08_SHA256, FF, MEAS, ROWS_JSON, ROWS_JSON_SHA256, RUN08, header_09, sha256  # noqa: E402


def hx(x):
    return None if x is None else float(x).hex()


def main():
    out = Path(sys.argv[1])
    ck = RUN08 / "checkpoint.jsonl"
    pairs_p = FF / "out/analysis/rtol_pairs_d.json"
    seed_p = MEAS / "state/seed_cref_09.txt"
    rows_idx = FF / "state/index/rows.jsonl"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: census scan and the F2 / C-ref selections",
                    [ck, pairs_p, seed_p, rows_idx, ROWS_JSON])
    if hdr["inputs"][str(ck)] != CHECKPOINT08_SHA256 or hdr["inputs"][str(ROWS_JSON)] != ROWS_JSON_SHA256:
        raise SystemExit("an input's SHA-256 differs")
    seed = int(seed_p.read_text().split()[0])
    rows_doc = json.loads(ROWS_JSON.read_text())["rows"]
    order = {r["name"]: i for i, r in enumerate(rows_doc)}
    ngroup = {}
    for l in open(rows_idx):
        r = json.loads(l)
        ngroup[r["unit"]] = r["n_group"]
    scan = {}
    pk = {}
    n = 0
    with open(ck, "rb") as f, open(out / "census_scan_09.jsonl", "w") as fo:
        for line in f:
            d = json.loads(line)["data"]
            name, off, ln, rsha = d["pickle"], d["pickle_offset"], d["pickle_length"], d["pickle_record_sha256"]
            if name not in pk:
                pk[name] = open(RUN08 / name, "rb")
            pk[name].seek(off)
            blob = pk[name].read(ln)
            if hashlib.sha256(blob).hexdigest() != rsha:
                raise SystemExit(f"{d['unit']}: pickle record SHA-256 differs")
            rf = pickle.loads(blob)["result_full"] or {}
            subs = [{"max_z": hx(s["z_max"]), "min_z": hx(s["z_min"]), "value": hx(s["value"]), "abserr": hx(s["abserr"])}
                    for s in rf.get("numeric_quad_subintervals") or []]
            methods = [s.get("method") for s in ((rf.get("partition") or {}).get("subintervals") or [])]
            a = (d.get("analytic_06h") or {}).get("h") or {}
            rec = {"unit": d["unit"], "row": d["row"], "rtol": d["rtol"], "shard": d["shard"], "serial": d["serial"],
                   "k_key": d["k_key"], "status": d["status"], "n_group": ngroup.get(d["unit"]),
                   "analytic_converged": a.get("converged"), "analytic_abserr": (a.get("abserr") or {}).get("hex"),
                   "partition_methods": methods, "nq_subintervals": subs,
                   "numeric_quad": (d.get("result") or {}).get("numeric_quad", {}).get("hex"),
                   "pickle": [name, off, ln, rsha]}
            if sum(1 for m in methods if m == "quad") != len(subs):
                raise SystemExit(f"{d['unit']}: partition quad count {methods} vs {len(subs)} sub-intervals")
            scan[d["unit"]] = rec
            fo.write(json.dumps(rec) + "\n")
            n += 1
    print(f"units scanned {n}; with a numeric_quad sub-interval {sum(1 for r in scan.values() if r['nq_subintervals'])}")
    pairs = json.loads(pairs_p.read_text())
    movers = [p["row"] for p in pairs if p["d_over_e7"] > 1]
    has_nq = {r["row"] for r in scan.values() if r["rtol"] == "1e-7" and r["nq_subintervals"]}
    if any(m not in has_nq for m in movers):
        raise SystemExit("a mover has no numeric_quad sub-interval")
    mv_r0 = [m for m in movers if ngroup[f"h-1e-7-{m}"] == 0]
    mv_g = [m for m in movers if ngroup[f"h-1e-7-{m}"] > 0]
    cand = sorted((p["row"] for p in pairs if p["band"] == "seam" and p["d_zero"] and p["row"] in has_nq),
                  key=lambda x: order[x])
    c_r0 = [x for x in cand if ngroup[f"h-1e-7-{x}"] == 0]
    c_g = [x for x in cand if ngroup[f"h-1e-7-{x}"] > 0]
    rng = random.Random(seed)
    ctl_r0 = rng.sample(c_r0, len(mv_r0))
    ctl_g = rng.sample(c_g, len(mv_g))
    sel = {"header": hdr, "seed": seed, "movers": movers, "movers_no_group": mv_r0, "movers_group": mv_g,
           "control_no_group": ctl_r0, "control_group": ctl_g, "n_candidates": [len(c_r0), len(c_g)]}
    (out / "selection_cref_09.json").write_text(json.dumps(sel, indent=1))
    cref_rows = set(movers) | set(ctl_r0) | set(ctl_g)
    units = []
    for r in sorted(scan.values(), key=lambda r: (r["rtol"], order[r["row"]])):
        if r["nq_subintervals"]:
            units.append({"uid": r["unit"], "row": r["row"], "rtol": r["rtol"], "shard": r["shard"],
                          "serial": r["serial"], "k_key": r["k_key"], "pickle": r["pickle"],
                          "census_numeric_quad": r["numeric_quad"],
                          "cref": r["rtol"] == "1e-7" and r["row"] in cref_rows})
    (out / "units_nq_09.json").write_text(json.dumps({"header": hdr, "units": units}))
    print(f"C-ref rows {len(cref_rows)} (movers {len(movers)}: {len(mv_r0)} R0, {len(mv_g)} with groups; control "
          f"{len(ctl_r0)} + {len(ctl_g)} from {len(c_r0)} + {len(c_g)}); F2 units {len(units)}, cref {sum(u['cref'] for u in units)}")
    for p in sorted(out.glob("*_09.json*")):
        print(f"{sha256(p)}  {p.stat().st_size}  {p.name}")


if __name__ == "__main__":
    main()
