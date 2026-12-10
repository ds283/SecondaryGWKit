"""levin-phase-floor prompt 09 Part A: the A-run sample (rules_09.md section 3). New in 09. Read only but for OUT_JSON.

Strata (rtol, band, moved_b, moved_c) from A-rec's per-unit flags (out/analysis/arec_units_09.jsonl); strata in
sorted order, from each min(4, n) units by random.Random(seed).sample over the stratum's units in rows.json order;
then Part D's class R2 in band B7, all if at most 40 per rtol, else 40 drawn by the same generator (continued); then
every unit of class R3a. The seed is state/seed_arun_09.txt's first token. Writes OUT_JSON in run_units_d.py's units
form (uid g-<rtol>-<shard>-<serial>) with each unit's reasons.
Usage: python -B select_arun_09.py OUT_JSON
"""

import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import MEAS, ROWS_JSON, header_09, sha256  # noqa: E402

PER_STRATUM = 4
R2_TOP_CAP = 40


def main():
    out_p = Path(sys.argv[1])
    arec_p = MEAS / "out/analysis/arec_units_09.jsonl"
    seed_p = MEAS / "state/seed_arun_09.txt"
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: the A-run sample", [arec_p, seed_p, ROWS_JSON])
    seed = int(seed_p.read_text().split()[0])
    order = {r["name"]: i for i, r in enumerate(json.loads(ROWS_JSON.read_text())["rows"])}
    units = [json.loads(l) for l in open(arec_p)]
    units.sort(key=lambda r: (r["rtol"], order[r["row"]]))
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in units:
        strata[(r["rtol"], r["band"], r["moved"]["b"], r["moved"]["c"])].append(r["unit"])
    why = collections.defaultdict(list)
    st_rec = []
    for key in sorted(strata):
        pool = strata[key]
        pick = rng.sample(pool, min(PER_STRATUM, len(pool)))
        st_rec.append({"stratum": list(key), "n": len(pool), "picked": pick})
        for u in pick:
            why[u].append("stratum")
    r2top = {}
    for rt in ("1e-7", "1e-8"):
        pool = [r["unit"] for r in units if r["rtol"] == rt and r["class"] == "R2" and r["band"] == "B7"]
        pick = pool if len(pool) <= R2_TOP_CAP else rng.sample(pool, R2_TOP_CAP)
        r2top[rt] = {"n": len(pool), "picked": len(pick)}
        for u in pick:
            why[u].append("R2_top_band")
    for r in units:
        if r["class"] == "R3a":
            why[r["unit"]].append("R3a")
    chosen = [r for r in units if r["unit"] in why]
    doc = {"header": hdr, "seed": seed, "per_stratum": PER_STRATUM, "r2_top_cap": R2_TOP_CAP, "strata": st_rec,
           "r2_top_band": r2top,
           "units": [{"uid": "g-" + r["unit"].split("-", 1)[1], "unit": r["unit"], "why": why[r["unit"]],
                      "band": r["band"], "class": r["class"]} for r in chosen]}
    out_p.write_text(json.dumps(doc, indent=1))
    c = collections.Counter((r["rtol"], tuple(why[r["unit"]])) for r in chosen)
    print(f"units {len(chosen)}; strata {len(st_rec)}; R2 top band {r2top}")
    for k, v in sorted(c.items()):
        print(f"  {k}: {v}")
    print(f"{sha256(out_p)}  {out_p.name}")


if __name__ == "__main__":
    main()
