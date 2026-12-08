"""prompt 08 r34: a read-only look at the blocks1 pilot (state/capture/blocks1): Ray initialised or not; which per-call keys
are present (knot_08, cc_07d, chase_07c, refusals_07b, route_07a, guard_07) and in how many calls; any diagnostic error
recorded; each row's total and analytic_rad against R34's (state/replay_rows.json) in float.hex; each 2pt5 J4/Y4 block
matched by exactly one call; and the knot counts per row. Imports replay08_r34's load_units and block_call only.
Usage: PYTHONPATH=<tree>:<scripts/capture> python -B pilot_look_blocks1.py"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
Z = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal")
sys.path.insert(0, str(Z / "scripts" / "capture"))
from replay08_r34 import load_units, block_call  # noqa: E402
print(f"# script {Path(__file__).resolve()} sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")
rows = json.loads((Z / "state" / "replay_rows.json").read_text())["rows"]
units = load_units(Z / "state" / "capture" / "blocks1")
for e in [e for e in rows if e["block_row"]]:
    uid = f"h-1e-7-{e['R34']['shard']}-{e['R34']['serial']}"
    u, bye, hello = units[uid]
    print(f"== {uid} {e['key']}: status {u['status']}; ray_initialized {None if bye is None else bye.get('ray_initialized')}")
    print(f"   total {u['result']['total']['hex']} == R34 {u['result']['total']['hex'] == e['R34']['total']}; analytic_rad == R34 "
          f"{u['result']['analytic_rad']['hex'] == e['R34']['analytic_rad']}")
    calls = (u.get("calls") or []) + (u.get("other_calls") or [])
    keys = Counter(k for c in calls for k in ("knot_08", "cc_07d", "chase_07c", "refusals_07b", "route_07a", "guard_07") if k in c)
    print(f"   calls {len(calls)} (group {len(u.get('calls') or [])}, other {len(u.get('other_calls') or [])}); keys present {dict(keys)}")
    errs = [(c["index"], k) for c in calls for k, v in c.items() if isinstance(v, dict) and "error" in v]
    print(f"   diagnostic errors: {errs[:10]} ({len(errs)})")
    kt = Counter()
    for c in calls:
        ks = c.get("knot_08") or {}
        for k in ("num_knot_checks", "num_knot_values", "num_knot_solves"):
            kt[k] += ks.get(k) or 0
        kt[f"knots_supplied {ks.get('knots_supplied')}"] += 1
        kt["calls with a check"] += (ks.get("num_knot_checks") or 0) > 0
        kt["span reversed"] += bool(ks.get("span_reversed"))
    print(f"   knot counts {dict(kt)}")
    for blk in ("J4", "Y4"):
        rec = [r for r in e["records"] if r["path"] == f"analytic.2pt5.Levin.{blk}_data"][0]
        hits = block_call(u, rec["R34"], blk, "h")
        print(f"   2pt5 {blk}: matched by {len(hits)} call(s); knot_08 {[h.get('knot_08') for h in hits]}")
