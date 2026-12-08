"""Classify rescore_sine_own.py's 'problems': is declared_resolution the float sum fl(D + term)? Read only."""
import json, glob, collections
L = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/sine/out/leaves"
c = collections.Counter()
for f in sorted(glob.glob(L + "/b*/*.json")):
    r = json.load(open(f)); k = r["census"]
    D, t, dr = (float.fromhex(k[n]) for n in ("knot_D_08", "knot_term_08", "declared_resolution"))
    c["fl(D+t) == declared_resolution" if D + t == dr else "differs"] += 1
    if not r.get("settled"): c["unsettled"] += 1
print(dict(c))
