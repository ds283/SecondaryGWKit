"""levin-phase-floor prompt 07d section 6, Gate Z0's third and fourth clauses: the units, chosen by a rule fixed before
any is run (this docstring; new in 07d, after 07c's select_y0_units_07c.py, a record, not edited, whose form it keeps;
every difference from it is "prompt 07d"). Read only, except the two units files it writes.

- **The unit where the change acts** (clauses 3 and 4): row 0-12851 at 1e-7, ``g-1e-7-0-12851`` (run at h as
  ``h-1e-7-0-12851``), fixed by name. Its analytic call #20 is ``d:h-1e-7-0-12851|a20``, one of the four calls Part B's
  review replayed at the code commit (07d section 9.4.5's table): a call of Part A's (Ra) whose region route changed
  (Levin to Clenshaw-Curtis at 6 pi <= V < 10 pi), so num_cc_solves and num_cc_gate_route_changes are expected positive
  there. Chosen as the cheapest of the units holding one of the four review calls at 07c's census (5.79 s; R2-28's unit
  h-1e-7-0-13757 9.02 s, the W2 call's h-1e-7-0-12977 10.9 s, h-1e-7-0-12661 7.33 s). That the change acts in it at
  h (some call's num_cc_solves > 0) is read from the clause runs' own records (compare_07d.py prints each unit's acted
  calls); if it does not act, the clause is not met and the agent stops.
- **The unit where the change does not act** (clause 3). 07d's change acts in a call iff the call makes a
  Clenshaw-Curtis solve, and no unit of 07c's census is predicted untouched in every Levin call: select_quiet_07d.py
  (out/cmd/11) found no candidate among 18,560 units, and quiet_calls_07d.py (out/cmd/12) shows that no unit with a Levin
  call passes even the necessary pre-filter in every call (at most 20 of 23 calls). So the rule is:
  1. if some K0 unit at h (K0_H_DIR/units.jsonl, recorded ``done``, with at least one Levin call, not the unit above)
     has num_cc_solves 0 in every Levin call, the one with the most Levin calls in which 07c's stop counted a bisection
     (num_chase_noise_bisections > 0), then the most Levin calls, then the most group calls, then the first in 06k's K0
     order (07c's rule, by 07d's counts);
  2. otherwise, the K0 unit at h with the most Levin calls untouched (num_cc_solves 0), then the most untouched calls
     with a counted bisection, then the fewest Levin calls the change acts in, then the most group calls, then the first
     in 06k's K0 order. Clause 3 is then read on that unit as a whole and, for "where it does not act", on its
     untouched calls (each must be identical with the instruments on and off, as the whole unit must).
  A call whose four counts are missing at h is a fault: the script exits 1 and writes nothing.

Writes state/z0c3_units.json (the two units) and state/z0c4_units.json (the unit where the change acts), in run_k0.py's
form ({"units": [{"uid": "g-..."}]}, the K0 list's names), each with this rule's basis; prints the choice.

Usage: python -B select_z0_units_07d.py K0_H_DIR
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import H_TREE, WIDER, header, sha256  # noqa: E402

K0_UNITS = H_TREE / "docs" / "levin-phase-floor" / "06l" / "out" / "k0" / "units.json"
ACTS_UNIT = "g-1e-7-0-12851"  # prompt 07d
COUNTS = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")  # prompt 07d


def main():
    k0_dir = Path(sys.argv[1])
    src = k0_dir / "units.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 07d: Gate Z0's clause 3 and 4 units", [K0_UNITS, src])
    for l in hdr:
        print(l)
    order = [u["uid"] for u in json.loads(K0_UNITS.read_text())["units"]]
    recs = {}
    for line in open(src):
        r = json.loads(line)
        recs["g-" + r["unit"].split("-", 1)[1]] = r["data"]
    full, partial = [], []
    for pos, uid in enumerate(order):
        if uid == ACTS_UNIT or uid not in recs or recs[uid]["status"] != "done":
            continue
        d = recs[uid]
        cs = (d.get("calls") or []) + (d.get("other_calls") or [])
        if not cs:
            continue
        if any(c.get(k) is None for c in cs for k in COUNTS):
            raise SystemExit(f"{uid}: a call has no counts")
        unt = [c for c in cs if c["num_cc_solves"] == 0]
        n_counted = sum(1 for c in unt if (c.get("num_chase_noise_bisections") or 0) > 0)
        if len(unt) == len(cs):
            full.append((-n_counted, -len(cs), -len(d.get("calls") or []), pos, uid))
        partial.append((-len(unt), -n_counted, len(cs) - len(unt), -len(d.get("calls") or []), pos, uid))
    full.sort()
    partial.sort()
    n_with_call = len(partial)
    print(f"K0 units at h with a Levin call (not the acts unit): {n_with_call}; untouched in every call: {len(full)}")
    if full:
        quiet_unit, reading = full[0][4], "1: untouched in every Levin call"
    elif partial and partial[0][0] < 0:
        quiet_unit, reading = partial[0][5], "2: the most Levin calls untouched (no K0 unit is untouched in every call)"
    else:
        print("no K0 unit at h has an untouched Levin call: nothing written")
        return 1
    d = recs[quiet_unit]
    basis = {"rule": __doc__.split("Writes ")[0].strip(), "header": hdr, "acts_unit": ACTS_UNIT, "quiet_unit": quiet_unit,
             "reading": reading,
             "quiet_unit_calls": [(c["index"], c["notify_label"], *[c.get(k) for k in COUNTS], c.get("num_chase_stops"),
                                   c.get("num_chase_noise_bisections"), c.get("num_regions"))
                                  for c in (d.get("calls") or []) + (d.get("other_calls") or [])],
             "candidates_full": [c[4] for c in full],
             "candidates_partial_top": [{"unit": c[5], "untouched": -c[0], "untouched_with_counted_bisection": -c[1],
                                         "acted": c[2]} for c in partial[:20]],
             "acted_units": sorted(u for u in recs if any((c.get("num_cc_solves") or 0) > 0 for c in
                                                         (recs[u].get("calls") or []) + (recs[u].get("other_calls") or [])))}
    p3 = WIDER / "state" / "z0c3_units.json"
    p4 = WIDER / "state" / "z0c4_units.json"
    for p in (p3, p4):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwritten")
    p3.write_text(json.dumps({"basis": basis, "units": [{"uid": ACTS_UNIT}, {"uid": quiet_unit}]}, indent=1))
    p4.write_text(json.dumps({"basis": basis, "units": [{"uid": ACTS_UNIT}]}, indent=1))
    n_unt = sum(1 for c in basis["quiet_unit_calls"] if c[2] == 0)
    print(f"acts unit {ACTS_UNIT}; quiet unit {quiet_unit} by reading {reading}: {len(basis['quiet_unit_calls'])} Levin "
          f"calls, {n_unt} untouched (num_cc_solves 0)")
    print(f"K0 units at h where the change acts: {len(basis['acted_units'])}")
    print(f"wrote {p3} sha256 {sha256(p3)}")
    print(f"wrote {p4} sha256 {sha256(p4)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
