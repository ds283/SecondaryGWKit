"""levin-phase-floor 07d diag5 (new in diag5): compare the 29 leaf references re-derived by the recheck run
(out/refs_recheck/, commands that exited 0) with the first readings (out/refs/, written by commands that did not exit 0:
records 06 w1 and w3, stopped by SIGTERM, and the first run's refs-rest-w0, exit 1). Equal means: rule, ref, eps_ref,
sigma_hat, v4 ref/eps_ref/settled and, where taken, ref48's finest level and value, all equal (floats by hex).
Writes out/recheck_diag5.json; refuses to overwrite. Exit 1 if any differs or is missing.
Usage: python -I -B recheck_diag5.py
"""

import hashlib
import json
import sys
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
OUT = D5 / "out"


def key(r):
    k = {"rule": r["rule"], "ref": r["ref"], "eps_ref": r["eps_ref"], "sigma_hat": float(r["sigma_hat"]).hex(),
         "v4": [r["v4"]["ref"], r["v4"]["eps_ref"], r["v4"]["settled"]]}
    if "ref48" in r:
        k["ref48"] = [r["ref48"]["finest"], r["ref48"]["ref48"], r["ref48"]["eps48"]]
    return k


def main():
    out = OUT / "recheck_diag5.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    plan = json.loads((D5 / "state" / "plan_refs_diag5_recheck.json").read_text())["leaves"]
    rows, ok = [], True
    for lid, L in sorted(plan.items()):
        name = f"{L['code']}/{L['unit']}_g{L['index']}_L{L['k']:03d}.json"
        a, b = OUT / "refs" / name, OUT / "refs_recheck" / name
        if not b.exists():
            rows.append({"id": lid, "equal": False, "missing": True})
            ok = False
            continue
        ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
        eq = key(ra) == key(rb)
        ok &= eq
        rows.append({"id": lid, "equal": eq, "first": str(a), "first_sha256": hashlib.sha256(a.read_bytes()).hexdigest(),
                     "recheck": str(b), "recheck_sha256": hashlib.sha256(b.read_bytes()).hexdigest(),
                     "rule": ra["rule"], "key_first": key(ra), "key_recheck": key(rb)})
    out.write_text(json.dumps({"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "all_equal": ok,
                               "n": len(rows), "n_equal": sum(r["equal"] for r in rows), "rows": rows}, indent=1))
    print(f"{sum(r['equal'] for r in rows)} of {len(rows)} equal; all equal {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
