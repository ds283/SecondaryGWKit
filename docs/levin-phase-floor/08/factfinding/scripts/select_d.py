"""levin-phase-floor prompt 08 Part D: the unit lists of the registered runs (state/rules_d.md sections 1 and 2.3), and
their projections. New in Part D. Read only but for its outputs, which it refuses to overwrite.

- d-cap: every unit holding a call with a returned leaf at depth_max (from state/index/calls.jsonl).
- d-atol: 50 units per rtol drawn with random.Random(SEED) (the seed read from state/seed_d.txt, written before this runs)
  uniformly without replacement from the units holding at least one group call, sorted by name; random.sample over the
  sorted list of candidate names.
Projection (seconds): per worker group (rtol, k_key) the cache build (CACHE_S) plus its units' census wall_s, times
OVERHEAD; groups dealt longest first to W workers; the wall is the largest worker's sum. The cap units at caps above 20
add the worst case of each cap call: every leaf at the cap taken to the new cap, each new leaf at the call's census
seconds per region.
Usage: python -B select_d.py
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, header_d, sha256  # noqa: E402

CACHE_S = 60.0  # the smoke run's cache build and rebuild, 59.4 s worker wall on a 0.49 s unit
OVERHEAD = 1.5  # the instrument's pass-through max, and the machine shared with another project's job
W_ATOL = 4


def main():
    seed = int((FF / "state" / "seed_d.txt").read_text().split()[0])
    calls_p, rows_p = FF / "state/index/calls.jsonl", FF / "state/index/rows.jsonl"
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: the runs' unit lists and projections",
                   [calls_p, rows_p, FF / "state" / "seed_d.txt"])
    rows = {}
    for l in open(rows_p):
        r = json.loads(l)
        rows[r["unit"]] = r
    cap_calls = []
    for l in open(calls_p):
        c = json.loads(l)
        if (c["n_at_depth_max"] or 0) > 0:
            cap_calls.append(c)
    cap_units = sorted({c["unit"] for c in cap_calls})
    cand = {rt: sorted(u for u, r in rows.items() if r["rtol_s"] == rt and r["n_group"] > 0) for rt in ("1e-7", "1e-8")}
    rng = random.Random(seed)
    atol_units = sorted(rng.sample(cand["1e-7"], 50) + rng.sample(cand["1e-8"], 50))

    def project(units, W, extra=0.0):
        groups = {}
        for u in units:
            r = rows[u]
            groups.setdefault((r["rtol_s"], r["k_key"]), []).append(r["wall_s"])
        loads = sorted((CACHE_S + sum(v) * OVERHEAD for v in groups.values()), reverse=True)
        bins = [0.0] * W
        for x in loads:
            bins[bins.index(min(bins))] += x
        return {"n_units": len(units), "n_groups": len(groups), "census_wall_sum_s": sum(rows[u]["wall_s"] for u in units),
                "projected_s": max(bins) + extra, "workers": W}

    cap_proj = {}
    for cap in (20, 22, 24, 28):
        extra = 0.0
        for c in cap_calls:
            per_region = c["elapsed"] / c["num_regions"]
            extra += c["n_at_depth_max"] * (2 ** (cap - 20 + 1) - 2) * per_region
        cap_proj[cap] = project(cap_units, 1, extra)
    out = {"header": hdr, "seed": seed, "cap_units": cap_units,
           "cap_calls": [f"{c['unit']}|{c['kind']}|{c['index']}" for c in cap_calls],
           "cap_projection": cap_proj, "cap_projection_total_s": sum(v["projected_s"] for v in cap_proj.values()),
           "atol_candidates": {k: len(v) for k, v in cand.items()}, "atol_units": atol_units,
           "atol_projection": project(atol_units, W_ATOL)}
    for name, units in (("units_d_cap.json", cap_units), ("units_d_atol.json", atol_units)):
        p = FF / "state" / name
        if p.exists():
            raise SystemExit(f"{p} exists")
        p.write_text(json.dumps({"header": hdr, "units": [{"uid": "g-" + u.split("-", 1)[1]} for u in units]}, indent=1))
        print(f"wrote {p} {sha256(p)}")
    p = FF / "state" / "selection_d.json"
    if p.exists():
        raise SystemExit(f"{p} exists")
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("header", "atol_units")}, indent=1))
    print(f"wrote {p} {sha256(p)}")


if __name__ == "__main__":
    main()
