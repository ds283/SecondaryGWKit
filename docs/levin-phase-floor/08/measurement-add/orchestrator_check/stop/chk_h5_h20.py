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
pairs = [("VKDH5", "VKDH20"), ("VKDH5", "VKDV"), ("VKDH20", "VKDV"), ("VKDH5", "VKDH60"), ("VKDH20", "VKDH60")]
res = {p: Counter() for p in pairs}
far = {p: Counter() for p in pairs}
ratios = {p: [] for p in pairs}
best_of = Counter()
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
    val, err = {}, {}
    for c in codes:
        r = rec(c, fn)["replay"]
        val[c] = r["value"]
        err[c] = abs(fq(r["value"]) - ref)
    for a, b in pairs:
        if val[a] == val[b]:
            k = "same"
        elif err[a] < err[b] - 2 * sp:
            k = "a closer"
        elif err[a] > err[b] + 2 * sp:
            k = "b closer"
        else:
            k = "undecided"
        res[(a, b)][k] += 1
        if k in ("a closer", "b closer"):
            lo, hi = sorted([err[a], err[b]])
            ratios[(a, b)].append(float(hi / lo) if lo else float("inf"))
            if hi > 10 * lo:
                far[(a, b)][k] += 1
    # which of the five codes is decidedly closest (no other within 2*spread of it)
    cs = ["VKD", "VKDV", "VKDH5", "VKDH20", "VKDH60"]
    m = min(err[c] for c in cs)
    winners = [c for c in cs if err[c] <= m + 2 * sp]
    best_of[tuple(winners) if len(winners) < 5 else ("all within spread",)] += 1
for p in pairs:
    v = res[p]
    rs = sorted(ratios[p])
    med = rs[len(rs) // 2] if rs else None
    print(f"{p[0]} vs {p[1]}: same {v['same']} / {p[0]} closer {v['a closer']} / {p[1]} closer {v['b closer']} / undecided {v['undecided']}")
    print(f"   of the decided, the loser is >10x farther: {p[0]} loses {far[p]['b closer']}, {p[1]} loses {far[p]['a closer']}; median ratio {med:.3g}")
print("which codes are within 2*spread of the closest (count of calls):")
for k, v in best_of.most_common():
    print(f"   {v:4d}  {k}")
