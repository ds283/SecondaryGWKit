"""levin-phase-floor prompt 07d section 6, Gate Z0's third clause, descriptive: how many of 07c's census calls pass
select_quiet_07d.py's pre-filter (a necessary condition for a call to be predicted untouched at 07d's code), and how they
fall in units. New in 07d, after select_quiet_07d.py found no candidate unit (out/cmd/11). Read only; checkpoint
summaries only (no pickle).

Per call (group and analytic), the pre-filter's tests, each counted where it fails: ``route_07a`` missing or in error;
``n_forced`` > 0 (a window piece or a guarded leaf: always Clenshaw-Curtis); ``n_no_build`` > 0; ``guard_07.n_windows``
> 0; the decision-0 solve closest to 6 pi (``min_margin_6pi_same``) with V below 10 pi. Writes OUT_JSON; prints the counts
by rtol and kind, and the units with the most calls that pass.
Usage: PYTHONPATH=<tree h>:<scripts> python -B quiet_calls_07d.py OUT_JSON
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import CHECKPOINT07C_SHA256, RUN07C, header, sha256  # noqa: E402
from select_quiet_07d import TEN_PI, fval  # noqa: E402

INDEX = HERE.parent / "state" / "index_07c.json"


def why(c):
    r = c.get("route_07a")
    if not isinstance(r, dict) or "error" in r:
        return "no_route_07a"
    out = []
    if r.get("n_forced"):
        out.append("forced")
    if r.get("n_no_build"):
        out.append("no_build")
    if (c.get("guard_07") or {}).get("n_windows"):
        out.append("window")
    m = r.get("min_margin_6pi_same")
    if m is not None and not (fval(m.get("V")) >= TEN_PI):
        out.append("V_below_10pi")
    return "+".join(out) or "passes"


def main():
    out_p = Path(sys.argv[1])
    ck = RUN07C / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Gate Z0 (3), 07c's census calls against the quiet "
                 "pre-filter (descriptive)", [INDEX])
    for l in hdr:
        print(l, flush=True)
    idx = json.loads(INDEX.read_text())
    if idx["checkpoint_sha256"] != CHECKPOINT07C_SHA256:
        raise SystemExit("the index is not of 07c's checkpoint")
    by = {}
    units = []
    with open(ck, "rb") as f:
        for uid, ent in idx["units"].items():
            f.seek(ent["offset"])
            d = json.loads(f.read(ent["length"]))["data"]
            n_pass = n = 0
            for kind, key in (("group", "calls"), ("analytic", "other_calls")):
                for c in d.get(key) or []:
                    w = why(c)
                    k = f"{d.get('rtol')}|{kind}"
                    by.setdefault(k, {})
                    by[k][w] = by[k].get(w, 0) + 1
                    n += 1
                    n_pass += w == "passes"
            units.append((n_pass, n, uid))
    units.sort(key=lambda t: (-t[0], t[1], t[2]))
    hist = {}
    for p, n, _u in units:
        hist[n - p] = hist.get(n - p, 0) + 1
    doc = {"header": hdr, "by_rtol_kind_reason": by, "units_by_calls_failing": dict(sorted(hist.items())),
           "top_units": units[:50]}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=1))
    for k, v in sorted(by.items()):
        print(f"{k}: {dict(sorted(v.items(), key=lambda kv: -kv[1]))}")
    print(f"units by the number of calls failing the pre-filter: {doc['units_by_calls_failing']}")
    print(f"top units (passing, calls, unit): {units[:10]}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
