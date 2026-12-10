"""levin-phase-floor prompt 09 Part A: Part D's compare_d.py, changed only where marked "prompt 09": it imports prov_09 (09's
paths) in place of prov_d, and its header names 09. Part D's text follows.

levin-phase-floor prompt 08 Part D: compare a run_units_d.py output (units.jsonl and its workers' region pickles) with
Part C's census (state/rules_d.md section 0). New in Part D. Read only.

Per unit: ``status``; ``result`` but for ``compute_time``; every call summary (``calls``, ``other_calls``) in every key
but the timing keys (``elapsed``, keys ending ``_s``); and, from the two pickle records, every returned leaf's arrays
(``regions``, ``other_regions``: each array by dtype, shape and bytes, NaN where NaN) and ``chase_07c``. With ``--calls``
(a list of "<kind>|<index>"), only those calls are compared and the rest of the unit is reported apart, call by call
(for the cap runs, where the cap's call is meant to differ). Writes OUT_JSON; prints one line per unit.
Usage: python -B compare_d.py RUN_OUT_DIR OUT_JSON [--expect-equal]
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_09 import CHECKPOINT08_SHA256, RUN08, header_09 as header_d, sha256  # noqa: E402  # prompt 09: prov_09 (Part D: prov_d)

SKIP_KEYS = {"elapsed", "recorded", "worker_pid", "compute_time"}


def skip(k):
    return k in SKIP_KEYS or k.endswith("_s")


def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if skip(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'replay' if k in b else 'census'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif a != b or type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        out.append(f"{path}: {str(a)[:80]} vs {str(b)[:80]}")
    return out


def arr_equal(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)):
            return False
        return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(arr_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(arr_equal(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float):
        return x.hex() == y.hex() if x == x else y != y
    return x == y


def load_pickle(path, off, ln, rsha=None):
    with open(path, "rb") as f:
        f.seek(off)
        blob = f.read(ln)
    if rsha is not None and hashlib.sha256(blob).hexdigest() != rsha:
        raise SystemExit(f"{path}@{off}: record SHA-256 differs")
    return pickle.loads(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_out")
    ap.add_argument("out_json")
    ap.add_argument("--expect-equal", action="store_true")
    ap.add_argument("--calls", default=None)
    args = ap.parse_args()
    run_out = Path(args.run_out)
    units_p = run_out / "units.jsonl"
    ck = RUN08 / "checkpoint.jsonl"
    hdr = header_d(__file__, "levin-phase-floor 09 Part A: a replay against 08's census"  # prompt 09: the title
                  , [units_p, ck])
    if hdr["inputs"][str(ck)] != CHECKPOINT08_SHA256:
        raise SystemExit("Part C's checkpoint SHA-256 differs")
    rep = {}
    for l in open(units_p):
        m = json.loads(l)
        rep[m["unit"]] = (m["worker"], m["data"])
    cen = {}
    with open(ck, "rb") as f:
        for line in f:
            if line[:200].find(b'"unit"') < 0:
                continue
            u = json.loads(line[: line.find(b",", line.find(b'"unit"'))] + b"}")["unit"]
            if u in rep:
                cen[u] = json.loads(line)["data"]
    only = None if args.calls is None else set(args.calls.split(","))
    res = {}
    n_eq = 0
    for u, (w, d1) in sorted(rep.items()):
        d0 = cen.get(u)
        if d0 is None:
            res[u] = {"equal": False, "why": "not in the census"}
            continue
        r = {"status": [d0.get("status"), d1.get("status")]}
        r["result_diffs"] = diff(d0.get("result"), d1.get("result"), "result")
        calls_d = {}
        for key in ("calls", "other_calls"):
            kind = "group" if key == "calls" else "analytic"
            a0 = {c["index"]: c for c in d0.get(key) or []}
            a1 = {c["index"]: c for c in d1.get(key) or []}
            for i in sorted(set(a0) | set(a1)):
                calls_d[f"{kind}|{i}"] = diff(a0.get(i), a1.get(i), f"{key}[{i}]") if i in a0 and i in a1 else ["missing"]
        p0 = load_pickle(RUN08 / d0["pickle"], d0["pickle_offset"], d0["pickle_length"], d0["pickle_record_sha256"])
        p1 = load_pickle(run_out / w / d1["pickle"], d1["pickle_offset"], d1["pickle_length"],
                         d1.get("pickle_record_sha256"))
        leaves_d = {}
        for key, kind in (("regions", "group"), ("other_regions", "analytic")):
            b0 = {x["index"]: x for x in p0.get(key) or [] if x is not None}
            b1 = {x["index"]: x for x in p1.get(key) or [] if x is not None}
            for i in sorted(set(b0) | set(b1)):
                leaves_d[f"{kind}|{i}"] = bool(i in b0 and i in b1 and arr_equal(b0[i], b1[i]))
        ch0 = {x["index"]: x for x in p0.get("chase_07c") or [] if x}
        ch1 = {x["index"]: x for x in p1.get("chase_07c") or [] if x}
        chase_eq = {f"group|{i}": arr_equal(ch0.get(i), ch1.get(i)) for i in sorted(set(ch0) | set(ch1))}
        sel = (lambda k: True) if only is None else (lambda k: k in only)
        r["calls_differing"] = {k: v[:12] for k, v in calls_d.items() if v and sel(k)}
        r["leaves_differing"] = [k for k, v in leaves_d.items() if not v and sel(k)]
        r["chase_differing"] = [k for k, v in chase_eq.items() if not v and sel(k)]
        r["n_calls"] = len(calls_d)
        r["n_calls_compared"] = sum(1 for k in calls_d if sel(k))
        r["n_leaf_sets_compared"] = sum(1 for k in leaves_d if sel(k))
        if only is not None:
            r["outside_selection"] = {"calls_differing": sorted(k for k, v in calls_d.items() if v and not sel(k)),
                                      "leaves_differing": sorted(k for k, v in leaves_d.items() if not v and not sel(k))}
        r["equal"] = (r["status"][0] == r["status"][1] == "done" and not r["result_diffs"] and not r["calls_differing"]
                      and not r["leaves_differing"] and not r["chase_differing"])
        n_eq += r["equal"]
        res[u] = r
        print(f"{u}: {'EQUAL' if r['equal'] else 'DIFFERS'}; calls {r['n_calls_compared']}/{r['n_calls']}, "
              f"differing {len(r['calls_differing'])}, leaf sets differing {len(r['leaves_differing'])}, result diffs "
              f"{len(r['result_diffs'])}" + ("" if only is None else f"; outside the selection {r['outside_selection']}"))
    out = {"header": hdr, "n_units": len(rep), "n_equal": n_eq, "units": res}
    Path(args.out_json).write_text(json.dumps(out, indent=1))
    print(f"{n_eq} of {len(rep)} units equal the census; wrote {args.out_json} {sha256(args.out_json)}")
    if args.expect_equal and n_eq != len(rep):
        sys.exit(3)


if __name__ == "__main__":
    main()
