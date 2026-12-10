"""levin-phase-floor 09, laptop orchestrator's re-runs compared (note §A.3 items 3, 5 and 6), read-only on the Mac Studio.
Each unit record key for key at every depth, timing keys skipped (``elapsed``, ``recorded``, ``worker_pid``,
``compute_time``, keys ending ``_s``), and the run-identity keys at the top level named in TOP_SKIP; floats compared as
the records hold them (hex strings, or floats by ==); then every returned leaf's arrays from the two pickle records
(``regions``, ``other_regions``, ``chase_07c``) by dtype, shape and bytes, as the agent's compare_09.py does.
- base (08's settings): against 08's census checkpoint record and pickle;
- (b), (c): against the agent's a-run-b and a-run-c records and pickles;
- numeric_quad with full_output: against the census (the harness's own census_compare, and the census pickle's
  numeric_quad sub-intervals re-read here) and against the agent's a-nq record (nq, sq, quad entries key for key).
Run: ssh macstudio-tunnel 'cd <main> && PYTHONPATH=<worktree> venv/bin/python -B -' < ck_compare.py
"""

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
RUN08 = MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219"
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
OC = MAIN / "var/levin-phase-floor-09/orchestrator_check"
TOP_SKIP = {"worker", "tree_head", "tree_status_short", "scripts_sha256", "budget_s", "pickle", "pickle_offset",
            "pickle_length", "pickle_record_sha256"}


def tim(k):
    return k in ("elapsed", "recorded", "worker_pid", "compute_time") or k.endswith("_s")


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if tim(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'mine' if k in a else 'theirs'}")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} vs {str(b)[:60]}")
    return out


def arr_equal(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.dtype == y.dtype and x.shape == y.shape
                and x.tobytes() == y.tobytes())
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(arr_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(arr_equal(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float):
        return x.hex() == y.hex() if x == x else y != y
    return x == y


def pk(path, off, ln, rsha=None):
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(ln)
    if rsha is not None and hashlib.sha256(b).hexdigest() != rsha:
        raise SystemExit(f"{path}: record SHA-256 differs")
    return pickle.loads(b)


def leaves(p0, p1):
    bad = []
    for key in ("regions", "other_regions", "chase_07c"):
        b0 = {x["index"]: x for x in p0.get(key) or [] if x}
        b1 = {x["index"]: x for x in p1.get(key) or [] if x}
        for i in sorted(set(b0) | set(b1)):
            if not (i in b0 and i in b1 and arr_equal(b0[i], b1[i])):
                bad.append(f"{key}[{i}]")
    n = sum(len([x for x in p0.get(k) or [] if x]) for k in ("regions", "other_regions", "chase_07c"))
    return n, bad


def load(p):
    return {json.loads(l)["unit"]: json.loads(l) for l in open(p)}


def compare(name, mine_dir, theirs, theirs_pickle_root):
    for u, m in sorted(load(mine_dir / "units.jsonl").items()):
        d1 = m["data"]
        t = theirs[u]
        d0 = t["data"] if "data" in t else t
        a = {k: v for k, v in d1.items() if k not in TOP_SKIP}
        b = {k: v for k, v in d0.items() if k not in TOP_SKIP}
        calls = diff(a.get("calls"), b.get("calls"), "calls") + diff(a.get("other_calls"), b.get("other_calls"),
                                                                     "other_calls")
        rest = diff({k: v for k, v in a.items() if k not in ("calls", "other_calls")},
                    {k: v for k, v in b.items() if k not in ("calls", "other_calls")})
        p1 = pk(mine_dir / m["worker"] / d1["pickle"], d1["pickle_offset"], d1["pickle_length"],
                d1["pickle_record_sha256"])
        p0 = pk(theirs_pickle_root(t) / d0["pickle"], d0["pickle_offset"], d0["pickle_length"],
                d0["pickle_record_sha256"])
        nl, bad = leaves(p0, p1)
        nc = len(d1["calls"]) + len(d1.get("other_calls") or [])
        print(f"{name} {u}: status {d1['status']}/{d0['status']}; calls {nc} (group {len(d1['calls'])}); "
              f"differing call paths {len(calls)} {calls[:4]}; other differing paths {len(rest)} {rest}; "
              f"leaf sets {nl}, differing {bad}")
        print(f"    total {d1['result']['total']['hex']} / {d0['result']['total']['hex']}; total_abserr "
              f"{d1['result']['total_abserr']['hex']} / {d0['result']['total_abserr']['hex']}; group values "
              f"{[c['value']['hex'] for c in d1['calls']][:3]}")


# --- base against 08's census
want = {json.loads(l)["unit"] for l in open(OC / "base/units.jsonl")}
cen = {}
with open(RUN08 / "checkpoint.jsonl") as f:
    for line in f:
        i = line.find('"unit": "')
        u = line[i + 9: line.index('"', i + 9)]
        if u in want:
            cen[u] = json.loads(line)
print("census records found", sorted(cen))
compare("base vs census", OC / "base", cen, lambda t: RUN08)

# --- (b), (c) against the agent's A-run records
for X, run in (("b", "a-run-b"), ("c", "a-run-c")):
    ag = load(MEAS / f"out/runs/{run}/units.jsonl")
    compare(f"({X}) vs agent's {run}", OC / X, ag, lambda t, run=run: MEAS / f"out/runs/{run}" / t["worker"])

# --- numeric_quad with full_output
ag = {json.loads(l)["unit"]: json.loads(l) for l in open(MEAS / "out/runs/a-nq/units.jsonl")}
for l in open(OC / "nq/units.jsonl"):
    r = json.loads(l)
    a = ag[r["unit"]]
    d = {k: diff(r[k], a[k], k) for k in ("nq", "sq", "quad", "numeric_quad", "status", "census_compare")}
    name, off, ln, rsha = r["pickle"] if "pickle" in r else (None, None, None, None)
    print(f"nq {r['unit']}: harness census_compare {r['census_compare']}; against the agent's a-nq record: "
          f"{ {k: (v[:4] if v else 'equal') for k, v in d.items()} }")
    for q in r["quad"]:
        if q["numeric_quad"]:
            print(f"    quad value {q['value']} abserr {q['abserr']} last {q['last']} neval {q['neval']} message "
                  f"{(q['message'] or 'None')[:70]!r}")
units_nq = {u["uid"]: u for u in json.loads((OC / "units_nq.json").read_text())["units"]}
for u, x in units_nq.items():
    name, off, ln, rsha = x["pickle"]
    rf = pk(RUN08 / name, off, ln, rsha)["result_full"]
    mine = [json.loads(l) for l in open(OC / "nq/units.jsonl") if json.loads(l)["unit"] == u][0]
    c = [(float(s["value"]).hex(), float(s["abserr"]).hex()) for s in rf["numeric_quad_subintervals"]]
    m = [(s["value"], s["abserr"]) for s in mine["nq"]]
    print(f"nq {u}: census pickle sub-intervals (scaled value, abserr) {c}; mine {m}; equal {c == m}")
