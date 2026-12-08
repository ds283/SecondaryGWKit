"""levin-phase-floor prompt 08 Part D: every reference Part C's records hold for a call of its census, keyed by census
call ("<unit>|<kind>|<index>"). New in Part D. Read only (the worktree's copies of Part C's records).

Sources (docs/levin-phase-floor/08/): census/out/scores/x4_v4_scores.json (``calls`` and ``z``: ``ref``),
x4a_x6_scores.json (``u4_partA`` and ``u6``: ``ref``; ``u4_07a_rows``: the ratio only), x4b_scores.json (``calls``:
``ref``), x4c_scores.json (``rows``: the ratio only, at this census), review/refs8/out/scores.json (``calls``:
``reference_30``). Where a source gives a reference value, the ratio is recomputed by the scorer of Part D from it; where
it gives only a ratio, that ratio is carried (``ratio_only``). Two sources giving one call different values are both
kept. A reference read for a call is **transferred** to the call of the same row, kind and index at the other rtol iff
the census gives the two the same notify_label and the same x_span by hex (the same integrand), marked ``transferred``.
Writes OUT_JSON.
Usage: python -B gather_refs_d.py OUT_JSON
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, WT, header_d, sha256  # noqa: E402

D = WT / "docs/levin-phase-floor/08"
SRC = {
    "x4_v4": D / "census/out/scores/x4_v4_scores.json",
    "x4a_x6": D / "census/out/scores/x4a_x6_scores.json",
    "x4b": D / "census/out/scores/x4b_scores.json",
    "x4c": D / "census/out/scores/x4c_scores.json",
    "refs8": D / "review/refs8/out/scores.json",
}


def h_unit(u):
    return "h-" + u.split("-", 1)[1]


def main():
    out_p = Path(sys.argv[1])
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: the references of Part C's records", list(SRC.values()) +
                   [FF / "state/index/calls.jsonl"])
    refs = {}

    def add(name, src, ref=None, ratio=None, extra=None):
        refs.setdefault(name, []).append({"source": src, "ref": None if ref is None else str(ref),
                                          "ratio_reported": ratio, **(extra or {})})

    d = json.loads(SRC["x4_v4"].read_text())
    for e in d["calls"]:
        add(f"{h_unit(e['unit'])}|group|{e['index']}", "x4_v4:calls:" + e["sid"], e["ref"], e.get("ratio_g"))
    for e in d["z"]:
        add(f"{h_unit(e['unit'])}|{e.get('kind', 'group')}|{e['index']}", "x4_v4:z:" + e["sid"], e.get("ref"),
            e.get("ratio_g"))
    d = json.loads(SRC["x4a_x6"].read_text())
    for k, e in d["u4_partA"].items():
        if e.get("ref") is not None:
            add(f"{e['unit']}|{e['kind']}|{e['index']}", "x4a:u4_partA:" + k, e["ref"], e.get("ratio"))
    for k, e in d["u6"].items():
        add(f"{e['unit']}|{e.get('kind', 'group')}|{e['index']}", "x6:u6:" + k, e.get("ref"), e.get("ratio"))
    for k, e in d["u4_07a_rows"].items():
        add(f"{e['unit']}|{e.get('kind', 'group')}|{e['index']}", "x4a:u4_07a_rows:" + k, None, e.get("ratio"))
    d = json.loads(SRC["x4b"].read_text())
    for e in d["calls"].values():
        if e.get("ref") is not None or e.get("ratio") is not None:
            add(f"{e['unit']}|{e['kind']}|{e['index']}", "x4b:" + e.get("ref_key", "?"), e.get("ref"), e.get("ratio"))
    d = json.loads(SRC["x4c"].read_text())
    for e in d["rows"]:
        if e.get("census") and e.get("ratio") is not None:
            add(e["census"], "x4c:" + e["name"], None, e["ratio"])
    d = json.loads(SRC["refs8"].read_text())
    for e in d["calls"]:
        u, g = e["sid"].split("|")
        add(f"{u}|group|{int(g[1:])}", "refs8:" + e["sid"], e["reference_30"], None)
    # the census's calls: transfer to the other rtol's twin
    idx = {}
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        idx[f"{c['unit']}|{c['kind']}|{c['index']}"] = (c["notify_label"], tuple(c["x_span"]))
    missing = sorted(n for n in refs if n not in idx)
    out = {}
    for n, lst in refs.items():
        if n not in idx:
            continue
        out.setdefault(n, []).extend(lst)
        rt = n.split("-")[1] + "-" + n.split("-")[2]
        other = n.replace(f"h-{rt}-", "h-1e-8-" if rt == "1e-7" else "h-1e-7-", 1)
        if other in idx and idx[other] == idx[n]:
            out.setdefault(other, []).extend({**x, "transferred_from": n} for x in lst)
    doc = {"header": hdr, "n_calls": len(out), "not_census_calls": missing, "refs": out}
    out_p.write_text(json.dumps(doc, indent=1))
    n_direct = sum(1 for v in out.values() if any("transferred_from" not in x for x in v))
    print(f"{len(out)} census calls with a reference ({n_direct} read for the call itself); {len(missing)} names not "
          f"census calls: {missing[:6]}")
    print(f"wrote {out_p} {sha256(out_p)}")


if __name__ == "__main__":
    main()
