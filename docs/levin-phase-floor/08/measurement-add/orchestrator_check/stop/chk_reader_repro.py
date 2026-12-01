"""08 Part A'' stop, orchestrator check A''.3 items 2 and 3 (read-only, from stdin on the Mac Studio, cwd the worktree).
Item 2: ten analytic calls' knot lists re-read by an independent closure search (5 Part A read, 5 it did not),
compared by hex with the agent's state/knots records. Item 3: three calls' VKD and VKDV records compared with
Part A's (replay, extra_08, leaves)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08")
A, ADD = M / "measurement", M / "measurement-add"
sys.path.insert(0, str(A / "scripts"))
import a2_loader_08 as A2L  # noqa: E402

RP = A2L.load("replay_07d")
NEED = {"mod_Gk", "mod_Tk", "k", "q", "r", "cs"}


def find_amps(fn, depth=0, seen=None):
    """Breadth through closures: the first closure dict holding all of NEED, or None."""
    seen = seen or set()
    if depth > 4 or id(fn) in seen or getattr(fn, "__closure__", None) is None:
        return None
    seen.add(id(fn))
    cl = dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))
    if NEED <= set(cl):
        return cl
    for v in cl.values():
        if callable(v) and hasattr(v, "__code__"):
            got = find_amps(v, depth + 1, seen)
            if got is not None:
                return got
    return None


def my_knots(rec):
    lo, hi = min(rec["x_span"]), max(rec["x_span"])
    grp = rec["theta"]["theta"].__self__
    ks, found = [], []
    for i, fn in enumerate(rec["f"]):
        cl = find_amps(fn)
        found.append(cl is not None)
        if cl is None:
            continue
        objs = list(zip(grp.phases, grp.coefficients)) + [
            (cl["mod_Gk"], cl["k"].k), (cl["mod_Tk"], cl["q"].k * cl["cs"]), (cl["mod_Tk"], cl["r"].k * cl["cs"])]
        for o, c in objs:
            co = o._corrections
            if co.x_star > 0:
                ks.append(math.log(co.x_star / c))
            if co.near is not None and c * math.exp(lo) < co.x_star:
                for it in (co._r_interp, co._ell_interp):
                    if it is not None:
                        ks.extend(float(B) - math.log(c) for B in np.asarray(it.breakpoints).ravel())
    return sorted(set(k for k in ks if lo < k < hi)), found


recs = {p.name: json.loads(p.read_text()) for p in sorted((ADD / "state" / "knots").glob("*.json"))}
an = [n for n, d in recs.items() if d["kind"] != "g"]
old = [n for n in an if recs[n]["old_read"] in (True, "True") and int(recs[n]["new_n"]) > 0][::97][:5]
new = [n for n in an if recs[n]["old_read"] not in (True, "True") and int(recs[n]["new_n"]) > 0][::97][:5]
print("item 2: the reader")
for n in old + new:
    v = json.loads((A / "out" / "replays" / "VKDV" / n).read_text())
    rec = RP.load_capture(v["capture"])
    mine, found = my_knots(rec)
    theirs = recs[n]["knots"]
    theirs = theirs if isinstance(theirs, list) else json.loads(theirs.replace("'", '"'))
    print(f"  {n}: Part A read {recs[n]['old_read']}; components found {found}; mine {len(mine)}, agent's "
          f"{len(theirs)}; equal by hex {[float.hex(x) for x in mine] == theirs}")
print("item 3: reproduction against Part A's records")
for n in ("a2_R_c-1e-7-0-13757-5.json", "cap_h-1e-8-0-33853_g4.json",
          [m for m in old][0]):
    for code in ("VKD", "VKDV"):
        a = json.loads((A / "out" / "replays" / code / n).read_text())
        b = json.loads((ADD / "out" / "replays" / code / n).read_text())
        eq = {k: a.get(k) == b.get(k) for k in ("replay", "extra_08", "leaves", "n_knots", "knots_supplied")}
        print(f"  {code} {n}: {eq}")
