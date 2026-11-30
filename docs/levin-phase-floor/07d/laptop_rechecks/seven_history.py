# Read-only: the seven moved calls' value, abserr, converged and regions in each census 07..07d.
import json, sys
R = "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/"
runs = {"07": "levin-phase-floor-07-census-20261108T171137", "07a": "levin-phase-floor-07a-census-20261112T132744",
        "07b": "levin-phase-floor-07b-census-20261117T010200", "07c": "levin-phase-floor-07c-census-20261119T201419",
        "07d": "levin-phase-floor-07d-census-20261125T131837"}
calls = [("h-1e-8-3-13905", 2), ("h-1e-8-3-13905", 3), ("h-1e-8-0-33853", 4), ("h-1e-8-0-12591", 5),
         ("h-1e-8-3-37337", 1), ("h-1e-7-0-12977", 3), ("h-1e-8-0-33699", 4)]
units = {u for u, _ in calls}
out = {}
for tag, rd in runs.items():
    with open(R + rd + "/checkpoint.jsonl") as f:
        for line in f:
            u = line[10:60].split('"', 1)[0]
            if u in units:
                d = json.loads(line)["data"]
                for c in d.get("calls") or []:
                    if (u, c["index"]) in calls:
                        g = lambda x: x["hex"] if isinstance(x, dict) else (x.hex() if isinstance(x, float) else x)
                        out.setdefault(f"{u}#{c['index']}", {})[tag] = {"value": g(c["value"]), "abserr": g(c["abserr"]),
                            "converged": c.get("converged"), "regions": c.get("num_regions"), "label": c.get("notify_label"),
                            "num_cc_solves": c.get("num_cc_solves")}
print(json.dumps(out, indent=1))
