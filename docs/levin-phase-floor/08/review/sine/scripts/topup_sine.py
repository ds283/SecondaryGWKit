"""levin-phase-floor 08 Part C, the f[1] leaves: the top-up decision for batch B (2 or 3), by
state/rule_ref48_and_topup_sine.md section 3 (Part A's section 2). New here.

Reads every leaf record of batches 1 .. B-1 (out/leaves/b<k>/*.json) and the saved orders. Per stratum: drawn, scored.
- B = 2: positions 48-143 of every stratum with fewer than 40 scored after batch 1;
- B = 3: positions 144-399 of every stratum with fewer than 40 scored after batches 1 and 2, drawn in batch 2, whose
  scored share over batches 1 and 2 is at least 10 %.
Writes state/batch_<B>.json (possibly with no leaves) with each stratum's counts and decision. Refuses to overwrite.
Usage: python -B topup_sine.py B
"""

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import ROOT, header_dict, sha256  # noqa: E402

RANGES = {2: (48, 144), 3: (144, 400)}
TARGET = 40


def main():
    B = int(sys.argv[1])
    out = ROOT / "state" / f"batch_{B}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    order = json.loads((ROOT / "state" / "sample_sine_order.json").read_text())
    drawn, scored = Counter(), Counter()
    drawn_b2 = set()
    n_rec = 0
    for k in range(1, B):
        for p in sorted((ROOT / "out" / "leaves" / f"b{k}").glob("*.json")):
            d = json.loads(p.read_text())
            n_rec += 1
            drawn[d["stratum"]] += 1
            scored[d["stratum"]] += bool(d.get("scored"))
            if k == 2:
                drawn_b2.add(d["stratum"])
    exp = 0
    for k in range(1, B):
        bp = ROOT / "state" / f"batch_{k}.json"
        exp += len(json.loads(bp.read_text())["leaves"])
    if n_rec != exp:
        raise SystemExit(f"batches 1..{B - 1}: {n_rec} leaf records, {exp} drawn")
    lo, hi = RANGES[B]
    leaves, dec = [], {}
    for name, s in order["strata"].items():
        n, sc = drawn[name], scored[name]
        if B == 2:
            take = sc < TARGET
        else:
            take = sc < TARGET and name in drawn_b2 and n > 0 and Fraction(sc, n) >= Fraction(1, 10)
        rows = s["order"][lo:hi] if take else []
        dec[name] = {"drawn": n, "scored": sc, "share": (sc / n) if n else None, "take": bool(take),
                     "positions": [lo, min(hi, s["n_population"])] if take else None, "n_new": len(rows)}
        for r in rows:
            leaves.append({"id": r["id"], "stratum": name, "pos": r["pos"], "uid": r["uid"], "index": r["index"],
                           "rtol": r["rtol"], "census": r["census"]})
    doc = {"header": header_dict(__file__, inputs=[ROOT / "state" / "rule_ref48_and_topup_sine.md"]), "batch": B,
           "decisions": dec, "leaves": leaves}
    out.write_text(json.dumps(doc))
    for name, v in dec.items():
        print(f"batch {B}: {name}: drawn {v['drawn']}, scored {v['scored']}; take {v['take']} ({v['n_new']} leaves)")
    print(f"written {out} ({len(leaves)} leaves) sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
