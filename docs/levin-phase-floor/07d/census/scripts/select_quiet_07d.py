"""levin-phase-floor prompt 07d section 6, Gate Z0's third clause: candidates for the unit where the change does not act,
chosen from 07c's census by a rule fixed before any is run (this docstring). New in 07d. Read only, except the one file it
writes.

Why from 07c's census and not from the K0 units (07c's select_y0_units_07c.py chose its quiet unit from K0 at h): 07d's
change acts in a call iff it makes a Clenshaw-Curtis solve (section 1.4), and on Part A′'s replays 3,625 of 4,220 calls
make one. Every K0 unit holds 5-7 group calls and about 16 analytic calls; read from 07c's K0 run at h (the same code
paths up to the gate), 368 of its 2,110 calls make no Clenshaw-Curtis solve and have no solve with V below 10 pi, and no
K0 unit is such in every call. So the quiet unit is taken from 07c's census, predicted from 07c's own records, and then
verified at h by the clause's own runs (compare_07d.py ``instr`` prints each unit's calls with num_cc_solves > 0; if the
chosen unit has one, the clause is not met and the agent stops).

**The prediction.** A call of 07c's census is predicted untouched at 07d's code if, in 07a's diagnostics of the call
(the pickle's ``route_07a`` record, one entry per solve the call made through ``_adaptive_levin_subregion``, every
caller's): no solve is forced (flag bit 0: a window piece or a guarded leaf, which goes to Clenshaw-Curtis whatever V),
no solve went to Clenshaw-Curtis (flag bit 4, ``is_direct``), no solve has more than one build (flag bit 6), and every
solve's V (its build's raw phase variation, the quantity the gate reads) is finite and at least 10 pi. Then at 07d's code
every gate decision of the call is the Levin solve, as at 07c, so the call makes the same solves and no Clenshaw-Curtis
solve: num_cc_solves is 0. A unit is a candidate if it is ``done`` and every one of its Levin calls (group and analytic)
is predicted untouched.

**Pre-filter** (from the checkpoint summaries alone, to read few pickles): every call's ``route_07a`` summary has
``n_forced`` 0 and ``n_no_build`` 0, ``guard_07.n_windows`` 0, and its ``min_margin_6pi_same`` V at least 10 pi (or
absent). Then the pickle's per-solve record decides.

**The order** of the candidates: the most Levin calls with num_chase_noise_bisections > 0 at 07c (07c's stop counted a
bisection: its instrument's pass-through runs), then the most Levin calls, then the most group calls, then the least
07c census wall, then the unit name. The first is the quiet unit of Z0 (3); the list is kept.

Writes OUT_JSON (provenance, the rule, the counts, every candidate with its calls). Exits 1 if there is no candidate.
Usage: PYTHONPATH=<tree h>:<scripts> python -B select_quiet_07d.py OUT_JSON
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_k0 as CK  # noqa: E402  (06l's, unchanged)
from prov import CHECKPOINT07C_SHA256, RUN07C, header, sha256  # noqa: E402

TEN_PI = 10.0 * math.pi
INDEX = HERE.parent / "state" / "index_07c.json"


def fval(x):
    if isinstance(x, dict):
        return float.fromhex(x["hex"]) if "hex" in x else float(x.get("repr"))
    return None if x is None else float(x)


def prefilter(d):
    calls = (d.get("calls") or []) + (d.get("other_calls") or [])
    if not calls:
        return False
    for c in calls:
        r = c.get("route_07a")
        if not isinstance(r, dict) or "error" in r:
            return False
        if r.get("n_forced") != 0 or r.get("n_no_build") != 0:
            return False
        if (c.get("guard_07") or {}).get("n_windows"):
            return False
        m = r.get("min_margin_6pi_same")
        if m is not None and not (fval(m.get("V")) >= TEN_PI):
            return False
    return True


def main():
    out_p = Path(sys.argv[1])
    ck = RUN07C / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Gate Z0 (3), candidates for the unit where the change "
                 "does not act, from 07c's census", [INDEX])
    for l in hdr:
        print(l, flush=True)
    idx = json.loads(INDEX.read_text())
    if idx["checkpoint_sha256"] != CHECKPOINT07C_SHA256:
        raise SystemExit("the index is not of 07c's checkpoint")
    n_units = n_pre = 0
    cands = []
    with open(ck, "rb") as f:
        for uid, ent in idx["units"].items():
            if ent["status"] != "done":
                continue
            n_units += 1
            f.seek(ent["offset"])
            line = f.read(ent["length"])
            d = json.loads(line)["data"]
            if not prefilter(d):
                continue
            n_pre += 1
            p = ent["pickle"]
            prec = CK.load_pickle(RUN07C / p[0], p[1], p[2], p[3])
            recs = {e["index"]: e.get("record") for e in prec.get("route_07a") or [] if isinstance(e, dict)}
            calls = (d.get("calls") or []) + (d.get("other_calls") or [])
            ok = True
            detail = []
            for c in calls:
                rec = recs.get(c["index"])
                if rec is None:
                    ok = False
                    break
                flags = [int(x) for x in rec["flags"]]
                V = [float(v) for v in rec["V"]]
                nb = [int(x) for x in rec["n_builds"]]
                if any(fl & 1 for fl in flags) or any(fl & 16 for fl in flags) or any(fl & 64 for fl in flags) \
                        or any(n != 1 for n in nb) or any(not (v >= TEN_PI) for v in V):
                    ok = False
                    break
                detail.append({"index": c["index"], "label": c.get("notify_label"), "n_solves": len(V),
                               "V_min": min(V) if V else None, "num_chase_noise_bisections": c.get("num_chase_noise_bisections"),
                               "num_chase_stops": c.get("num_chase_stops"), "converged": c.get("converged"),
                               "num_regions": c.get("num_regions")})
            if not ok:
                continue
            n_counted = sum(1 for x in detail if (x["num_chase_noise_bisections"] or 0) > 0)
            cands.append({"unit": uid, "n_calls": len(detail), "n_group_calls": len(d.get("calls") or []),
                          "n_counted": n_counted, "wall_s_07c": ent["wall_s"], "calls": detail})
    cands.sort(key=lambda c: (-c["n_counted"], -c["n_calls"], -c["n_group_calls"], c["wall_s_07c"], c["unit"]))
    doc = {"header": hdr, "rule": __doc__.split("Writes ")[0].strip(), "checkpoint": str(ck),
           "checkpoint_sha256": CHECKPOINT07C_SHA256, "n_units_done": n_units, "n_prefiltered": n_pre,
           "n_candidates": len(cands), "quiet_unit": cands[0]["unit"] if cands else None, "candidates": cands}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; not overwritten")
    out_p.write_text(json.dumps(doc, indent=1))
    print(f"07c census units done {n_units}; pre-filtered {n_pre}; candidates {len(cands)}")
    for c in cands[:10]:
        print(f"  {c['unit']}: {c['n_calls']} Levin calls ({c['n_group_calls']} group), {c['n_counted']} with a counted "
              f"bisection at 07c, wall at 07c {c['wall_s_07c']:.2f} s, min V/pi "
              f"{min(x['V_min'] for x in c['calls']) / math.pi:.2f}")
    print(f"quiet unit {doc['quiet_unit']}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if cands else 1


if __name__ == "__main__":
    sys.exit(main())
