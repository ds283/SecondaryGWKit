"""08 Part A'' stop, orchestrator check A''.3 item 5: A1 and A2 re-scored from the replay records and the references,
in exact Fractions (read-only, from stdin on the Mac Studio). Scored set: Part A's table 4 flag."""
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
A = MAIN / "var/levin-phase-floor-08/measurement"
ADD = MAIN / "var/levin-phase-floor-08/measurement-add"
sc = json.loads((MAIN / "var/levin-phase-floor-07d/measurement/out/tables/scores_07d.json").read_text())["calls"]
r7 = {}
for c in json.loads((MAIN.parent / "SecondaryGWKit-lpf08-6afe63f/docs/levin-phase-floor/07d/refs7/out/scores.json").read_text())["calls"]:
    uid, g = c["sid"].split("|g")
    r7[("-".join(uid.split("-")[-2:]), int(g))] = c
rb = json.loads((A / "out/refs/rb_refs.json").read_text())["calls"]
t4 = json.loads((A / "out/tables/t4_variants.json").read_text())["calls"]
codes = ["tree", "VKD", "VKDV", "VKDH5", "VKDH20", "VKDH60"]


def rec(code, fn):
    base = A / "out/replays/tree" if code == "tree" else ADD / "out/replays" / code
    return json.loads((base / fn).read_text())


fq = lambda s: F(float.fromhex(s))  # noqa: E731
a1 = {c: Counter() for c in codes}
a2 = {(c, o): Counter() for c in codes for o in ("VKD", "VKDV")}
far10 = Counter()
n = 0
for fn, row in sorted(t4.items()):
    if not row["scored"]:
        continue
    tr = rec("tree", fn)
    ref = sp = None
    if tr["sid"].startswith("a2:"):
        e = sc.get(json.loads(Path(tr["source"]["record"]).read_text())["sid"])
        if e:
            ref, sp = F(str(e["ref"])), F(e["spread"])
    else:
        cap = tr["capture"]
        key = ("-".join(cap["unit"].split("-")[-2:]), int(cap["index"]))
        e = r7.get(key) or rb.get(f"{key[0]}|g{key[1]}")
        if e:
            ref, sp = F(str(e["reference_30"])), F(e["spread"])
    if ref is None:
        raise SystemExit(f"{fn}: scored but no reference")
    n += 1
    err, val = {}, {}
    for c in codes:
        r = rec(c, fn)["replay"]
        val[c] = r["value"]
        err[c] = abs(fq(r["value"]) - ref)
        ab = fq(r["abserr"])
        a1[c]["unconverged" if not r["converged"] else ("honest" if err[c] <= ab else "dishonest")] += 1
    for c in codes:
        for o in ("VKD", "VKDV"):
            if c == o:
                continue
            k = ("same" if val[c] == val[o] else "closer" if err[c] < err[o] - 2 * sp
                 else "farther" if err[c] > err[o] + 2 * sp else "undecided")
            a2[(c, o)][k] += 1
        best = min(err["VKD"], err["VKDV"])
        if err[c] > 10 * best and err[c] - best > 2 * sp:
            far10[c] += 1
print("scored calls", n)
for c in codes:
    print(f"A1 {c}: {dict(a1[c])}")
for (c, o), v in a2.items():
    if v:
        print(f"A2 {c} against {o}: same {v['same']} / closer {v['closer']} / farther {v['farther']} / undecided {v['undecided']}")
print("A2 more than 10x the better of VKD and VKDV:", dict(far10))
