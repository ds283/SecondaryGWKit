"""levin-phase-floor prompt 08 Part A (section 2.1, (Rb)): 30 census calls drawn from those holding a trusted Levin leaf
over 20 or more knots. New in 08 Part A.

Population (out/bc_calls.json, out/bc_trusted_leaves.npz): every census call with a returned trusted Levin leaf whose
reader count of knots inside is 20 or more, the carrier rows excluded (they are referenced already). A call's stratum is
the knot band of its trusted Levin leaf with the most knots (20-59, 60+) x its kind (only group calls hold such leaves,
table 1), both rtols pooled. Seed: state/seeds_08.json "rb". Each stratum's calls, sorted by (uid, index), are permuted by
``numpy.random.default_rng([seed, s]).permutation(n)``, s the stratum's position; the first 15 of each are drawn, and the
next 15 of each kept as reserves, in order. Writes state/selection_rb.json; refuses to overwrite.
Usage: python -B select_rb_08.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict  # noqa: E402

STRATA = ("20-59|g", "60+|g", "20-59|a", "60+|a")
N_PER = 15
CARRIER_ROWS = ("0-13757", "0-12977", "0-33853", "0-12591", "3-37337", "0-33699", "3-13905")


def main():
    out = ROOT / "state" / "selection_rb.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    seeds_p = ROOT / "state" / "seeds_08.json"
    seed = json.loads(seeds_p.read_text())["rb"]
    A = np.load(ROOT / "out" / "bc_trusted_leaves.npz")
    calls = json.loads((ROOT / "out" / "bc_calls.json").read_text())["calls"]
    kmax = {}
    for ci, k in zip(A["call"].tolist(), A["knots_all"].tolist()):
        if k >= 20 and k > kmax.get(ci, -1):
            kmax[ci] = k
    pop = {s: [] for s in STRATA}
    for ci, k in kmax.items():
        c = calls[ci]
        if any(c["uid"].endswith("-" + r) for r in CARRIER_ROWS):
            continue
        pop[f"{'60+' if k >= 60 else '20-59'}|{c['kind']}"].append(ci)
    doc = {"header": header_dict(__file__, inputs=[seeds_p]), "seed": seed, "strata": {}}
    for s, name in enumerate(STRATA):
        cis = sorted(pop[name], key=lambda ci: (calls[ci]["uid"], calls[ci]["index"]))
        perm = np.random.default_rng([seed, s]).permutation(len(cis)) if cis else []
        order = [cis[i] for i in perm][: 2 * N_PER]
        rows = [{"uid": calls[ci]["uid"], "index": calls[ci]["index"], "rtol": calls[ci]["rtol"],
                 "kind": calls[ci]["kind"], "group": calls[ci]["group"], "knots_max": kmax[ci],
                 "value": calls[ci]["value"], "abserr": calls[ci]["abserr"], "converged": calls[ci]["converged"],
                 "notify_label": calls[ci]["notify_label"]} for ci in order]
        doc["strata"][name] = {"n_population": len(cis), "drawn": rows[:N_PER], "reserves": rows[N_PER:]}
        print(f"{name}: population {len(cis):,}, drawn {len(rows[:N_PER])}")
    out.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
