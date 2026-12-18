"""handover prompt 26 section 1 item 4: the sample, by state/rules.md section 4, from out/rows_index.json (keys and
places only: no value, abserr or work count is read). Writes state/sample.json. Usage: python select26.py"""

import json
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
idx = json.loads((ROOT / "out" / "rows_index.json").read_text())


def keyval(r):
    return tuple(float.fromhex(x) for x in r["key"])


def classes_TF(r):
    out = []
    for f in r["fails"]:
        if f["places"]:
            for pt, side, fac in f["places"]:
                out.append((pt, side, fac))
        else:
            pt, side, fac = f["nearest"]
            out.append(("none:" + pt, side, fac))
    return out


def classes_ctrl(r):
    return [(pt, side, fac) for _, pt, side, fac in r["touching"]]


def select(rows, classes_of, limit):
    rows = sorted(rows, key=keyval)
    first = OrderedDict()  # (k, point, side, factor) -> first row
    for r in rows:
        k = keyval(r)[0]
        for c in classes_of(r):
            first.setdefault((k,) + c, r)
    per_k = {}
    for c, r in first.items():
        per_k.setdefault(c[0], []).append(c)
    side_order = {"above": 0, "below": 1}
    for k in per_k:
        per_k[k].sort(key=lambda c: (keyval(first[c]), c[1], side_order[c[2]], c[3]))
    order = []
    i = 0
    while any(i < len(v) for v in per_k.values()):
        for k in sorted(per_k):
            if i < len(per_k[k]):
                order.append(per_k[k][i])
        i += 1
    taken = []
    yields = []
    for c in order:
        r = first[c]
        if r["key"] in [t["key"] for t in taken]:
            yields.append((c, r["key"], "already taken"))
            continue
        if len(taken) >= limit:
            yields.append((c, r["key"], "not taken: limit reached"))
            continue
        taken.append(r)
        yields.append((c, r["key"], "taken"))
    return taken, yields, first


TF = [r for r in idx if r["flip"] == "True->False"]
CT = [r for r in idx if r["flip"] == "True->True" and r["partition"] == "gained"]
assert len(TF) == 65 and len(CT) == 666, (len(TF), len(CT))
s12, y12, f12 = select(TF, classes_TF, 12)
s4, y4, f4 = select(CT, classes_ctrl, 4)


def count_rows(first_map, rows, classes_of):
    out = {}
    for c in first_map:
        out[repr(c)] = sum(1 for r in rows if keyval(r)[0] == c[0] and c[1:] in classes_of(r))
    return out


sample = dict(
    rules_sha256=sys.argv[1] if len(sys.argv) > 1 else None,
    rows=[dict(key=r["key"], role="TF") for r in s12] + [dict(key=r["key"], role="control") for r in s4],
    TF_classes=[dict(cls=repr(c), first_row=k, outcome=o) for c, k, o in y12],
    TF_class_row_counts=count_rows(f12, TF, classes_TF),
    control_classes=[dict(cls=repr(c), first_row=k, outcome=o) for c, k, o in y4],
    control_class_row_counts=count_rows(f4, CT, classes_ctrl),
)
(ROOT / "state" / "sample.json").write_text(json.dumps(sample, indent=1))
print(json.dumps(sample, indent=1))
