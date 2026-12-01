"""levin-phase-floor prompt 08 Part A (section 2.3): leaf_bm_08.py's spec for one batch. New in 08 Part A.

- **sample** BATCH LO HI: the leaves at positions [LO, HI) of every stratum's seeded order (state/sample_bm_order.json),
  each with its call's capture (the capture manifests under state/captures/, matched by unit and index; a call whose
  unit did not match the census is refused);
- **carriers**: every returned trusted Levin leaf with V/pi below 1e3 of the carrier calls (R2-28 h-1e-*-0-13757 #5,
  R:a:W2-0-12977-5 = h-1e-*-0-12977 #5, refs7's h-1e-8-0-33853 #4, h-1e-8-0-12591 #5, h-1e-8-3-37337 #1,
  h-1e-7-0-12977 #3, h-1e-8-0-33699 #4 and the control h-1e-8-3-13905 #2 and #3, each at both rtols), stratum
  "carrier|<uid>#<index>"; and the control's carrying leaf at 07c's code (diag5's 07c leaf k22 of h-1e-8-3-13905 #2,
  not a leaf of 07d's census, so measured at 07d's module without the census check: ``no_census_check``).
Writes state/bm_spec_<BATCH>.json; refuses to overwrite.
(v2: an optional STRATA_JSON, a list of strata names, restricts a batch to those strata.)
Usage: python -B make_bm_spec_08.py sample BATCH LO HI [STRATA_JSON] | carriers
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, TREE, header_dict  # noqa: E402

CARRIER_CALLS = [("0-13757", 5), ("0-12977", 5), ("0-33853", 4), ("0-12591", 5), ("3-37337", 1), ("0-12977", 3),
                 ("0-33699", 4), ("3-13905", 2), ("3-13905", 3)]


def captures():
    caps = {}
    for p in sorted((ROOT / "state" / "captures").glob("*/captures_*.json")):
        for e in json.loads(p.read_text())["captures"]:
            if e.get("error"):
                continue
            caps[(e["unit"], e["index"])] = e
    return caps


def cap_of(caps, uid, idx):
    e = caps.get((uid, idx))
    if e is None:
        raise SystemExit(f"{uid} #{idx}: no capture")
    if not e["matched"]:
        raise SystemExit(f"{uid} #{idx}: its unit did not match the census")
    return {k: e[k] for k in ("path", "offset", "length", "sha256")}


def main():
    mode = sys.argv[1]
    caps = captures()
    leaves = []
    if mode == "sample":
        batch, lo, hi = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        order = json.loads((ROOT / "state" / "sample_bm_order.json").read_text())
        only = set(json.loads(Path(sys.argv[5]).read_text())) if len(sys.argv) > 5 else None
        for st, v in order["strata"].items():
            if only is not None and st not in only:
                continue
            for pos, r in enumerate(v["order"][lo:hi], start=lo):
                leaves.append({"id": f"{st}#{pos:03d}", "stratum": st, "position": pos, "uid": r["uid"],
                               "index": r["index"], "capture": cap_of(caps, r["uid"], r["index"]),
                               "kw_override": None, "census": r["census"]})
        name = f"bm_spec_{batch}"
    elif mode == "carriers":
        A = np.load(ROOT / "out" / "bc_trusted_leaves.npz")
        calls = json.loads((ROOT / "out" / "bc_calls.json").read_text())["calls"]
        want = {(f"h-{rt}-{row}", i) for row, i in CARRIER_CALLS for rt in ("1e-7", "1e-8")}
        cidx = {ci for ci, c in enumerate(calls) if (c["uid"], c["index"]) in want}
        for j in np.nonzero(np.isin(A["call"], list(cidx)))[0].tolist():
            c = calls[int(A["call"][j])]
            if not A["Vpi"][j] < 1e3:
                continue
            leaves.append({"id": f"carrier|{c['uid']}#{c['index']}|{float(A['start'][j]).hex()}",
                           "stratum": f"carrier|{c['uid']}#{c['index']}", "uid": c["uid"], "index": c["index"],
                           "capture": cap_of(caps, c["uid"], c["index"]), "kw_override": None,
                           "census": {"start": float(A["start"][j]).hex(), "end": float(A["end"][j]).hex(),
                                      "value_own": float(A["value_own"][j]).hex(), "value": float(A["value"][j]).hex(),
                                      "delta1": float(A["delta1"][j]).hex(), "delta2": float(A["delta2"][j]).hex(),
                                      "convergence_ratio": float(A["convergence_ratio"][j]).hex(),
                                      "budget_err": float(A["budget_err"][j]).hex(),
                                      "declared_resolution": float(A["declared_resolution"][j]).hex(),
                                      "depth": int(A["depth"][j]), "V": float(A["V"][j]).hex(),
                                      "knots_all": int(A["knots_all"][j]), "share": float(A["share"][j])}})
        d5 = json.loads((TREE / "docs" / "levin-phase-floor" / "07d" / "diag5" / "out" / "leaves_diag5.json")
                        .read_text())["leaves"]["h-1e-8-3-13905|g2|07c"]
        k22 = [x for x in d5 if x["k"] == 22][0]
        leaves.append({"id": "carrier07c|h-1e-8-3-13905#2|k22", "stratum": "carrier07c|h-1e-8-3-13905#2",
                       "uid": "h-1e-8-3-13905", "index": 2,
                       "capture": cap_of(caps, "h-1e-8-3-13905", 2), "kw_override": None, "no_census_check": True,
                       "census": {"start": k22["start"], "end": k22["end"], "value_own": k22["value_own"],
                                  "value": k22["value"], "delta1": float(k22["term"]["parts"]["delta1"]).hex(),
                                  "delta2": None, "convergence_ratio": float(k22["term"]["parts"]["r"]).hex(),
                                  "budget_err": k22["D_budget_err"], "declared_resolution": None,
                                  "depth": k22["depth"], "V": float(k22["V_over_pi"] * math.pi).hex(),
                                  "knots_all": k22["n_knots"], "source": "diag5 leaves_diag5.json, 07c's leaf k22"}})
        name = "bm_spec_carriers"
    else:
        raise SystemExit("mode: sample | carriers")
    out = ROOT / "state" / f"{name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(json.dumps({"header": header_dict(__file__), "leaves": leaves}))
    print(f"{out}: {len(leaves)} leaves")


if __name__ == "__main__":
    main()
