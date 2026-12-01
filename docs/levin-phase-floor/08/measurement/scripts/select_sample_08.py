"""levin-phase-floor prompt 08 Part A (section 2.3): the leaf sample's seeded order, by stratum. New in 08 Part A.

Population: out/bc_trusted_leaves.npz (every returned trusted Levin leaf of 07d's census), V/pi below 1e3 (where v4 can
reference). Strata: knot band (0, 1-4, 5-19, 20-59, 60+, unread) x call kind (g, a) x V/pi band (10-20, 20-60, 60-1e3),
both rtols pooled. The seed is read from state/seeds_08.json (key "sample_bm"), written there before this runs; each
stratum's order is ``numpy.random.default_rng([seed, s]).permutation(n)`` over the stratum's leaves in the npz's order,
s the stratum's position in STRATA. The first ``KEEP`` of each order are written, in order, with each leaf's call and
census record, to state/sample_bm_order.json (the selection, saved before any leaf is solved). The batches are taken
from the head of each order: batch 1 the first ``BATCH1``; later batches continue each order where a stratum has fewer
than 40 scored leaves.
Usage: python -B select_sample_08.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict, sha256  # noqa: E402

KBANDS = ("0", "1-4", "5-19", "20-59", "60+", "unread")
KINDS = ("g", "a")
VBANDS = ("10-20", "20-60", "60-1e3")
STRATA = [f"{k}|{c}|{v}" for k in KBANDS for c in KINDS for v in VBANDS]
KEEP = 400
BATCH1 = 48


def main():
    out = ROOT / "state" / "sample_bm_order.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    seeds_p = ROOT / "state" / "seeds_08.json"
    seed = json.loads(seeds_p.read_text())["sample_bm"]
    npz = ROOT / "out" / "bc_trusted_leaves.npz"
    calls_p = ROOT / "out" / "bc_calls.json"
    A = np.load(npz)
    calls = json.loads(calls_p.read_text())["calls"]
    lab = np.array([f"{b}|{k}|{v}" for b, k, v in zip(A["kband"], A["kind"], A["vband"])])
    doc = {"header": header_dict(__file__, inputs=[seeds_p, npz, calls_p]), "seed": seed, "strata": {}}
    for s, name in enumerate(STRATA):
        idx = np.nonzero(lab == name)[0]
        order = idx[np.random.default_rng([seed, s]).permutation(len(idx))] if len(idx) else idx
        rows = []
        for j in order[:KEEP].tolist():
            c = calls[int(A["call"][j])]
            rows.append({"row": j, "uid": c["uid"], "index": c["index"], "rtol": c["rtol"], "kind": c["kind"],
                         "group": c["group"],
                         "census": {"start": float(A["start"][j]).hex(), "end": float(A["end"][j]).hex(),
                                    "value_own": float(A["value_own"][j]).hex(), "value": float(A["value"][j]).hex(),
                                    "delta1": float(A["delta1"][j]).hex(), "delta2": float(A["delta2"][j]).hex(),
                                    "convergence_ratio": float(A["convergence_ratio"][j]).hex(),
                                    "budget_err": float(A["budget_err"][j]).hex(),
                                    "declared_resolution": float(A["declared_resolution"][j]).hex(),
                                    "depth": int(A["depth"][j]), "V": float(A["V"][j]).hex(),
                                    "knots_all": int(A["knots_all"][j]), "share": float(A["share"][j])}})
        doc["strata"][name] = {"index": s, "n_population": int(len(idx)), "order": rows}
    out.write_text(json.dumps(doc))
    for name in STRATA:
        print(f"{name}: population {doc['strata'][name]['n_population']:,}")
    print(f"written {out} sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
