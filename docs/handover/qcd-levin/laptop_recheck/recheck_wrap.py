"""Laptop orchestrator's re-run of prompt 26 review check 4's three rows, from a copy of the prompt's scripts.
Wraps replay26.compare to also record the replay's own Levin group values, so they can be compared with the store
by a reader that is not the prompt's."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
sys.argv = ["replay26", str(Path(__file__).resolve().parent / "spec_recheck.json")]
import replay26
orig = replay26.compare
def compare(stored, res):
    out = orig(stored, res)
    out["recheck_groups"] = [[s["z_max"].hex(), s["z_min"].hex(), g["label"], float(g["value"]).hex(),
                              float(g["abserr"]).hex(), bool(g["converged"])]
                             for s in res["metadata"]["WKB_Levin"]["subintervals"] for g in s["groups"]]
    out["recheck_totals"] = [float(res["total"]).hex(), float(res["total_abserr"]).hex(),
                             bool(res["total_converged"]), bool(res["total_within_request"])]
    return out
replay26.compare = compare
replay26.main()
