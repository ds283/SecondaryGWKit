"""levin-phase-floor 08 Part C, sine-component leaf measurement, step 2: the strata and their seeded orders. New here,
after Part A's select_sample_08.py (a record), changed in its population, strata and what it keeps.

Population: out/population/population_leaves.npz, rows of class "f1" (the calls whose knots are on f[1], the prompt's
"sine component"), V/pi below 1e3 (where v4 can reference). Leaves of V/pi >= 1e3 are counted, not sampled.
Strata: knot band (1-4, 5-19) x V/pi band (Part A's: 10-20, 20-60, 60-1e3), both rtols pooled (Part A's deviation 13).
The seed is read from state/seeds_sine.json (key "sample_sine"), written there before this runs; each stratum's order is
``numpy.random.default_rng([seed, s]).permutation(n)`` over the stratum's leaves in the npz's row order, s the stratum's
position in STRATA. **The whole order** of every stratum is written, in order, with each leaf's call and census record,
to state/sample_sine_order.json (saved before any leaf is solved); the run takes leaves from the head of each order.
Usage: python -B select_sine.py
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import ROOT, header_dict, sha256  # noqa: E402

KBANDS = ("1-4", "5-19")
VBANDS = ("10-20", "20-60", "60-1e3")
STRATA = [f"{k}|{v}" for k in KBANDS for v in VBANDS]
FKEYS = ("start", "end", "value", "value_own", "knot_K_08", "knot_Q_08", "knot_D_08", "knot_term_08",
         "declared_resolution", "budget_err", "delta1", "delta2", "convergence_ratio", "abserr", "V")
IKEYS = ("depth", "knots_inside_08", "knot_m_08", "value_kind", "region")


def kb(m):
    return "1-4" if 1 <= m < 5 else "5-19" if 5 <= m < 20 else "other"


def vb(V):
    x = V / math.pi
    return "<10" if x < 10 else "10-20" if x < 20 else "20-60" if x < 60 else "60-1e3" if x < 1e3 else ">=1e3"


def main():
    out = ROOT / "state" / "sample_sine_order.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    seeds_p = ROOT / "state" / "seeds_sine.json"
    seed = json.loads(seeds_p.read_text())["sample_sine"]
    npz = ROOT / "out" / "population" / "population_leaves.npz"
    calls_p = ROOT / "out" / "population" / "population_calls.json"
    A = np.load(npz)
    calls = json.loads(calls_p.read_text())["calls"]
    f1 = A["cls"] == "f1"
    lab = np.array([f"{kb(int(m))}|{vb(float(V))}" for m, V in zip(A["knots_inside_08"], A["V"])])
    counted = Counter(lab[f1].tolist())
    doc = {"header": header_dict(__file__, inputs=[seeds_p, npz, calls_p]), "seed": seed, "strata": {},
           "f1_leaves_by_band": dict(counted),
           "not_sampled": {k: v for k, v in counted.items() if k.split("|")[1] in ("<10", ">=1e3") or
                           k.split("|")[0] == "other"}}
    for s, name in enumerate(STRATA):
        idx = np.nonzero(f1 & (lab == name))[0]
        order = idx[np.random.default_rng([seed, s]).permutation(len(idx))] if len(idx) else idx
        rows = []
        for pos, j in enumerate(order.tolist()):
            c = calls[int(A["call"][j])]
            cen = {k: float(A[k][j]).hex() for k in FKEYS}
            cen.update({k: int(A[k][j]) for k in IKEYS})
            rows.append({"pos": pos, "id": f"{name}#{pos:04d}", "row": j, "call": int(A["call"][j]), "uid": c["uid"],
                         "index": c["index"], "label": c["label"], "rtol": c["rtol"], "census": cen})
        doc["strata"][name] = {"index": s, "n_population": int(len(idx)), "order": rows}
    out.write_text(json.dumps(doc))
    out.chmod(0o444)
    for name in STRATA:
        st = doc["strata"][name]
        first = st["order"][:3]
        print(f"{name}: population {st['n_population']:,}; first {[r['id'] + ' ' + r['uid'] + '#' + str(r['index']) for r in first]}")
    print(f"f1 leaves by band: {doc['f1_leaves_by_band']}")
    print(f"not sampled: {doc['not_sampled']}")
    print(f"written {out} sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
