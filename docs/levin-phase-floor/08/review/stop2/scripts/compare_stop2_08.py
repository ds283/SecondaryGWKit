"""Orchestrator's own stop-2 comparer (08 Part C, from 07d's review stop2 compare_stop2.py, "prompt 08": the knot counts; earlier: 07d Part C; adapted from 07c's review stop2/scripts/compare_stop2.py, "prompt 07d":
the four cc counts reported, and B's unit names mapped from the re-run's tree prefix). Compares units' Levin calls (group
`calls` and analytic `other_calls`) by float.hex in value and abserr, and converged, num_regions, max_depth; and the unit's
total and total_abserr. usage: compare_stop2.py <A units.jsonl or checkpoint lines> <B units.jsonl>"""
import hashlib, json, sys
print("script", hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
print("A", sys.argv[1], hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
print("B", sys.argv[2], hashlib.sha256(open(sys.argv[2], 'rb').read()).hexdigest())
CC = ("num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")  # prompt 08: the knot counts in place of 07d's cc counts


def load(p):
    out = {}
    for line in open(p):
        d = json.loads(line); data = d.get("data", d)
        out["-".join(d["unit"].split("-")[1:])] = data  # rtol-shard-serial, whatever the tree prefix
    return out


def hx(x):
    if isinstance(x, dict): return x.get("hex")
    if isinstance(x, str): return x
    return float(x).hex() if x is not None else None


def calls(data):
    res = {}
    for kind in ("calls", "other_calls"):
        for c in data.get(kind) or []:
            cc = {k: c.get(k, "absent") for k in CC}  # prompt 08
            res[(kind, c["index"])] = ((hx(c["value"]), hx(c["abserr"]), c["converged"], c["num_regions"], c["max_depth"]),
                                       tuple(cc.get(k, "absent") if isinstance(cc, dict) else "absent" for k in CC))
    return res


A, B = load(sys.argv[1]), load(sys.argv[2])
for u in sorted(B):
    ca, cb = calls(A[u]), calls(B[u])
    diff = [k for k in ca if ca[k][0] != cb.get(k, ((None,),))[0]]
    ta = [hx(A[u].get("result", {}).get(f)) for f in ("total", "total_abserr")]
    tb = [hx(B[u].get("result", {}).get(f)) for f in ("total", "total_abserr")]
    acted = sum(1 for k in cb if isinstance(cb[k][1][0], int) and cb[k][1][0] > 0)
    untouched = [k for k in cb if cb[k][1][0] == 0]
    print(u, "calls A", len(ca), "B", len(cb), "keys equal", set(ca) == set(cb), "differing", len(diff),
          "totals equal", ta == tb, "(present", ta != [None, None], ")", "B acted", acted, "B untouched", len(untouched),
          "untouched differing", sum(1 for k in untouched if k in diff), "A counts", sorted({ca[k][1] for k in ca})[:3])
    for k in diff:
        print("   diff", k, "A", ca[k][0], "B", cb.get(k, (None, None))[0], "B counts", cb.get(k, (None, None))[1])
