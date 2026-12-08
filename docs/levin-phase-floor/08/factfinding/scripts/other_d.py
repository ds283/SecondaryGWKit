"""levin-phase-floor prompt 08 Part D: for a cap run, every call of the unit and the unit's result against the cap-20
run (which equals the census, out/compare_d-cap20.json), by the paths that differ (compare_d.diff; timing keys
skipped), and the leaf arrays of every call by compare_d.arr_equal. New in Part D. Read only but for OUT_JSON.
Usage: python -B other_d.py CAP OUT_JSON
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_d import arr_equal, diff, load_pickle  # noqa: E402
from prov_d import FF, header_d, sha256  # noqa: E402


def load(cap):
    rd = FF / "out/runs" / f"d-cap{cap}"
    out = {}
    for l in open(rd / "units.jsonl"):
        m = json.loads(l)
        d = m["data"]
        pk = load_pickle(rd / m["worker"] / d["pickle"], d["pickle_offset"], d["pickle_length"])
        out[d["unit"]] = (m, d, pk)
    return out, rd / "units.jsonl"


def main():
    cap, out_p = int(sys.argv[1]), sys.argv[2]
    A, pa = load(20)
    B, pb = load(cap)
    hdr = header_d(__file__, f"levin-phase-floor 08 Part D: cap {cap} against cap 20, call by call", [pa, pb])
    res = {}
    for u in A:
        _, a, pka = A[u]
        _, b, pkb = B[u]
        r = {"result": diff(a.get("result"), b.get("result"), "result"), "calls": {}}
        for key, kind, rk in (("calls", "group", "regions"), ("other_calls", "analytic", "other_regions")):
            ca = {c["index"]: c for c in a.get(key) or []}
            cb = {c["index"]: c for c in b.get(key) or []}
            ra = {x["index"]: x for x in pka.get(rk) or [] if x is not None}
            rb = {x["index"]: x for x in pkb.get(rk) or [] if x is not None}
            for i in sorted(set(ca) | set(cb)):
                p = diff(ca.get(i), cb.get(i), f"{key}[{i}]")
                r["calls"][f"{kind}|{i}"] = {"paths": p, "leaves_equal": arr_equal(ra.get(i), rb.get(i))}
        keys = collections.Counter(x.split("/", 1)[1].split(":")[0] for v in r["calls"].values() for x in v["paths"])
        r["differing_keys_count"] = dict(keys)
        r["calls_differing_other_than_depth_max"] = sorted(
            k for k, v in r["calls"].items()
            if [x for x in v["paths"] if not x.split("/", 1)[1].startswith("depth_max:")] or not v["leaves_equal"])
        res[u] = r
    Path(out_p).write_text(json.dumps({"header": hdr, "cap": cap, "units": res}, indent=1))
    for u, r in res.items():
        print(u, "result diffs:", r["result"])
        print(" differing keys:", r["differing_keys_count"])
        print(" calls differing other than depth_max:", r["calls_differing_other_than_depth_max"])
    print(f"wrote {out_p} {sha256(out_p)}")


if __name__ == "__main__":
    main()
