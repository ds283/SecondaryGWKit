"""08 §9.3 basis: VKDH5's counts over Part A''s 4,294 replay records (read-only, from stdin on the Mac Studio).
Untouched = num_08_checks 0; each compared with 07d's record (keys_differing_from_record, leaves_equal_record)."""
import json
from collections import Counter
from pathlib import Path

R = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement-add/out/replays/VKDH5")
c = Counter()
tot = Counter()
odd = []
for p in sorted(R.glob("*.json")):
    d = json.loads(p.read_text())
    e = d["extra_08"]
    kind = "g" if p.name.startswith("cap_") or "_g" in p.name.rsplit("-", 1)[-1] or (
        d.get("notify_label", "").find("group") >= 0) else "a"
    for k, v in e.items():
        tot[k] += v
    tot["calls"] += 1
    tot["knots_supplied"] += bool(d["knots_supplied"])
    if not d["knots_supplied"]:
        odd.append(("no knots", p.name))
    ch, vc = e["num_08_checks"], e["num_08_value_changed"]
    if e["num_08_redeclared"] != ch or e["num_08_refusals"] != 0:
        odd.append(("counts", p.name, e))
    call_eq = not set(d["keys_differing_from_record"]) & {"value", "abserr", "converged", "num_regions", "max_depth"}
    if ch == 0:
        c[("untouched", kind, call_eq, d["leaves_equal_record"])] += 1
    else:
        c[("touched", kind, "K returned" if vc else "Q only", call_eq)] += 1
for k, v in sorted(c.items(), key=str):
    print(v, k)
print(dict(tot))
print("odd:", odd[:10], len(odd))
