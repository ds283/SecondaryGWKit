"""levin-phase-floor prompt 08 section 6, Gate X0's third and fourth clauses: the units, chosen by the rule fixed before the
K0 run at the new code, state/x0c3_rule.md (its SHA-256 checked below; new in 08, after 07d's select_z0_units_07d.py, a
record, not edited, whose form it keeps; every difference from it is "prompt 08"). Read only, except the two units files
it writes.

The rule (state/x0c3_rule.md): the unit where the fix acts is ``g-1e-8-0-33853``, fixed by name. The unit where it does
not act is chosen from the K0 units at h (``done``, at least one Levin call, not that unit): (1) if some unit has
num_knot_checks 0 in every Levin call, the one with the most Levin calls given a non-empty knot list (X10's n_passed >
0), then the most Levin calls, then the most group calls, then the first in 06k's K0 order; (2) otherwise the unit with
the most untouched Levin calls, then the most untouched calls given a non-empty list, then the fewest acted calls, then
the most group calls, then the first in 06k's K0 order. A call whose four counts are missing at h is a fault: exit 1,
nothing written.

Writes state/x0c3_units.json (the two units) and state/x0c4_units.json (the unit where the fix acts), in run_k0.py's
form ({"units": [{"uid": "g-..."}]}, the K0 list's names), each with the rule's basis; prints the choice.

Usage: python -B select_x0_units_08.py K0_H_DIR
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import H_TREE, WIDER, header, sha256  # noqa: E402

K0_UNITS = H_TREE / "docs" / "levin-phase-floor" / "06l" / "out" / "k0" / "units.json"
RULE = WIDER / "state" / "x0c3_rule.md"  # prompt 08
RULE_SHA256 = "c458c0c184a26d0df432090d17952ac070a8e353f57c65dbcd05e812d7543b0a"  # prompt 08: written before the K0 run
ACTS_UNIT = "g-1e-8-0-33853"  # prompt 08
COUNTS = ("num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")  # prompt 08


def n_passed(c):
    return ((c.get("knots_08") or {}).get("x10") or {}).get("n_passed") or 0


def main():
    k0_dir = Path(sys.argv[1])
    src = k0_dir / "units.jsonl"
    if sha256(RULE) != RULE_SHA256:
        raise SystemExit(f"{RULE} has another SHA-256")
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: Gate X0's clause 3 and 4 units", [K0_UNITS, src, RULE])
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
        unt = [c for c in cs if c["num_knot_checks"] == 0]
        n_unt_list = sum(1 for c in unt if n_passed(c) > 0)
        n_group = len(d.get("calls") or [])
        if len(unt) == len(cs):
            full.append((-n_unt_list, -len(cs), -n_group, pos, uid))
        partial.append((-len(unt), -n_unt_list, len(cs) - len(unt), -n_group, pos, uid))
    full.sort()
    partial.sort()
    print(f"K0 units at h with a Levin call (not the acts unit): {len(partial)}; untouched in every call: {len(full)}")
    if full:
        quiet_unit, reading = full[0][4], "2.1: untouched in every Levin call"
    elif partial and partial[0][0] < 0:
        quiet_unit, reading = partial[0][5], "2.2: the most Levin calls untouched (no K0 unit is untouched in every call)"
    else:
        print("no K0 unit at h has an untouched Levin call: nothing written")
        return 1
    d = recs[quiet_unit]
    basis = {"rule": RULE.read_text(), "rule_sha256": RULE_SHA256, "header": hdr, "acts_unit": ACTS_UNIT,
             "quiet_unit": quiet_unit, "reading": reading,
             "quiet_unit_calls": [(c["index"], c["notify_label"], *[c.get(k) for k in COUNTS], n_passed(c), c.get("num_regions"))
                                  for c in (d.get("calls") or []) + (d.get("other_calls") or [])],
             "candidates_full": [{"unit": c[4], "untouched_with_list": -c[0], "calls": -c[1], "group": -c[2]} for c in full],
             "candidates_partial_top": [{"unit": c[5], "untouched": -c[0], "untouched_with_list": -c[1], "acted": c[2]}
                                        for c in partial[:20]],
             "acted_units": sorted(u for u in recs if any((c.get("num_knot_checks") or 0) > 0 for c in
                                                         (recs[u].get("calls") or []) + (recs[u].get("other_calls") or [])))}
    p3 = WIDER / "state" / "x0c3_units.json"
    p4 = WIDER / "state" / "x0c4_units.json"
    for p in (p3, p4):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwritten")
    p3.write_text(json.dumps({"basis": basis, "units": [{"uid": ACTS_UNIT}, {"uid": quiet_unit}]}, indent=1))
    p4.write_text(json.dumps({"basis": basis, "units": [{"uid": ACTS_UNIT}]}, indent=1))
    n_unt = sum(1 for c in basis["quiet_unit_calls"] if c[2] == 0)
    print(f"acts unit {ACTS_UNIT}; quiet unit {quiet_unit} by reading {reading}: {len(basis['quiet_unit_calls'])} Levin "
          f"calls, {n_unt} untouched (num_knot_checks 0), {sum(1 for c in basis['quiet_unit_calls'] if c[6] > 0)} given a "
          f"non-empty list")
    print(f"K0 units at h where the fix acts: {len(basis['acted_units'])}")
    print(f"wrote {p3} sha256 {sha256(p3)}")
    print(f"wrote {p4} sha256 {sha256(p4)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
