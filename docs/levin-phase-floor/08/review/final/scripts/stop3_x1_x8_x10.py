"""Orchestrator's review reader (levin-phase-floor 08 Part C, §C.2), independent of the census agent's scripts.
Written for 08 after 07d's review final/scripts/stop3_z1_z8.py ("prompt 08": X10 added; X1's untouched test is
num_knot_checks == 0; X8 maps each VKDH5 replay record to its census call by my own mapping and compares the three
counts by §1.4 and the list's SHA-256; the before is 07d's census only).

usage: python -I -B stop3_x1_x8_x10.py OUT_JSON

Inputs (each SHA-256 asserted or printed):
  - my extract of 08's census, final/extract_08.jsonl (extract.py, this review);
  - 07d's review's extract of 07d's census (read only; SHA-256 as 07d's review final/sha256.txt records);
  - Part A''s VKDH5 replay records, measurement-add/out/replays/VKDH5/ (read only), checked against the worktree's
    docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt (SHA-256 and size);
  - docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json (the lists' SHA-256s).

X10: on every 08 call, the census's knots_08.x10: supplied, n_passed == n_reader, sha256_passed == sha256_reader,
`equal` true, no reader error; x_span reversed recomputed from the call's x_span hex; calls given no list listed;
knots_supplied (the result's count) against x10.supplied. Holds iff every call given a list has equal lists and no
reader raised.
X1: every 08 call with num_knot_checks == 0 equals 07d's call at the same (unit, kind, index) in value hex, abserr hex,
converged, num_regions and max_depth; every row all of whose calls are untouched equals 07d's in total and
total_abserr hex. A call missing any of the four counts is a fault.
X8: each record's census call by my mapping: an "a2:" record names it in capture.census ("h-<rtol>-<shard>-<serial>|
<a|g><index>"); a "cap:" record by capture.unit and capture.index, a group call (capture.census.kind "g"). The mapping
is checked by the record's rtol (hex) against the unit's rtol, notify_label and x_span (hex). Compared: value, abserr
(hex), converged, num_regions, max_depth; num_knot_checks = extra_08.num_08_checks, num_knot_values =
extra_08.num_08_value_changed, num_knot_solves = extra_08.num_08_extra_solves, knots_supplied = not
extra_08.num_08_no_knots; the census list's SHA-256 (x10.sha256_passed) and length against knots_lists_add.json's
calls[sid] (knots_sha256, new_n) and the record's own knots_sha256 / n_knots.
"""
import collections, hashlib, json, os, sys
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")
FIN = M / "levin-phase-floor-08/review/final"
INPUTS = {"08": (FIN / "extract_08.jsonl", None),
          "07d": (M / "levin-phase-floor-07d/review/final/extract_07d.jsonl",
                  "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82")}
RDIR = M / "levin-phase-floor-08/measurement-add/out/replays/VKDH5"
KEPT = WT / "docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt"
KLA = WT / "docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json"
KC = ("num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")
EMPTY_SHA = hashlib.sha256(b"[]").hexdigest()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rep = {"script_sha256": sha(__file__), "inputs": {}}
print("script", rep["script_sha256"], flush=True)


def five(c):
    return (c["value"], c["abserr"], c["converged"], c["num_regions"], c["max_depth"])


def lines(which):
    p, want = INPUTS[which]
    h = sha(p)
    rep["inputs"][which] = [str(p), h]
    assert want is None or h == want, (which, h)
    with open(p) as f:
        head = json.loads(next(f))
        assert head.get("header") and head["census"] == which, head
        for line in f:
            r = json.loads(line)
            r["c"] = {(c["kind"], c["index"]): c for c in r.pop("calls")}
            yield r


B = {r["key"]: r for r in lines("07d")}
print("07d units", len(B), flush=True)

x10 = collections.Counter(); x10_bad = []; x10_nolist = []; x10_rev = []; x10_suppl_mismatch = []
x10_by = collections.defaultdict(collections.Counter)
x1 = collections.defaultdict(collections.Counter)
untouched_diff, keymis, labelmis, missing = [], [], [], []
rows = collections.Counter(); rows_diff = []
conv = collections.defaultdict(collections.Counter); conv_lists = {"newly_unconverged": [], "newly_converged": []}
D = {}  # what X8 needs of 08's calls
status_not_done = []
for d in lines("08"):
    k = d["key"]
    b = B[k]
    if d["status"] != "done" or b["status"] != "done":
        status_not_done.append(k)
    if set(d["c"]) != set(b["c"]):
        keymis.append(k)
    allu = True
    for ck, x in d["c"].items():
        cls = f"{d['rtol']} {ck[0]}"
        # X10
        t = x.get("x10")
        x10["calls"] += 1
        if t is None:
            x10_bad.append([d["unit"], list(ck), "no x10 record"]); continue
        if bool(x.get("knots_supplied")) != bool(t["supplied"]):
            x10_suppl_mismatch.append([d["unit"], list(ck)])
        xs = [float.fromhex(v["hex"]) for v in x["x_span"]]
        rev = xs[0] > xs[1]
        if rev or t["x_span_reversed"]:
            x10_rev.append([d["unit"], list(ck), rev, t["x_span_reversed"]])
        if not t["supplied"]:
            x10_nolist.append([d["unit"], list(ck)])
        else:
            x10["given"] += 1
            ok = (t["equal"] is True and t["reader_error"] is None and t["n_passed"] == t["n_reader"]
                  and t["sha256_passed"] == t["sha256_reader"] and t["sha256_passed"] is not None)
            x10["equal"] += ok
            if not ok:
                x10_bad.append([d["unit"], list(ck), t])
            lab = "group" if ck[0] == "group" else ("analytic J" if " J" in x["label"] else
                                                     "analytic Y" if " Y" in x["label"] else "analytic ?")
            x10_by[f"{d['rtol']} {lab}"]["calls"] += 1
            x10_by[f"{d['rtol']} {lab}"]["empty"] += t["n_passed"] == 0
            x10["empty_sha_consistent"] += (t["n_passed"] == 0) == (t["sha256_passed"] == EMPTY_SHA)
        # X1
        if any(x.get(n) is None for n in KC) or not x.get("has_count_keys"):
            missing.append([d["unit"], list(ck)])
        xb = b["c"].get(ck)
        if xb is not None and xb["label"] != x["label"]:
            labelmis.append([k, list(ck)])
        if x.get("num_knot_checks") == 0:
            x1[cls]["untouched"] += 1
            if xb is not None and five(xb) == five(x):
                x1[cls]["untouched_equal"] += 1
            else:
                untouched_diff.append([k, list(ck), five(xb) if xb else None, five(x)])
        else:
            allu = False
            x1[cls]["acted"] += 1
            x1[cls]["acted_equal_five"] += xb is not None and five(xb) == five(x)
        if xb is not None:
            conv[cls][f"{xb['converged']}->{x['converged']}"] += 1
            if xb["converged"] and not x["converged"]:
                conv_lists["newly_unconverged"].append([d["unit"], list(ck), x["abserr"], x.get("request"), xb["abserr"],
                                                        {n: x.get(n) for n in KC}])
            if x["converged"] and not xb["converged"]:
                conv_lists["newly_converged"].append([d["unit"], list(ck), x["abserr"], x.get("request"), xb["abserr"],
                                                      {n: x.get(n) for n in KC}])
        D[(d["unit"], ck)] = dict(five=five(x), label=x["label"], x_span=[v["hex"] for v in x["x_span"]],
                                  counts=[x.get(n) for n in KC], sha=t["sha256_passed"], n=t["n_passed"])
    nlev = len(d["c"])
    if allu:
        rows[f"{d['rtol']} untouched {'with' if nlev else 'without'} Levin calls"] += 1
        if (d["total"], d["total_abserr"]) == (b["total"], b["total_abserr"]):
            rows[f"{d['rtol']} untouched {'with' if nlev else 'without'} Levin calls, totals equal"] += 1
        else:
            rows_diff.append(k)
del B
rep["status_not_done"] = status_not_done
rep["X10"] = dict(counts=dict(x10), by_class={k: dict(v) for k, v in sorted(x10_by.items())}, failures=x10_bad[:50],
                  n_failures=len(x10_bad), no_list=x10_nolist, reversed=x10_rev, supplied_mismatch=x10_suppl_mismatch,
                  holds=not x10_bad and x10["given"] == x10["equal"])
rep["X1"] = dict(by_class={k: dict(v) for k, v in sorted(x1.items())},
                 untouched_total=sum(v["untouched"] for v in x1.values()),
                 untouched_differing=untouched_diff, rows=dict(rows), rows_differing=rows_diff,
                 units_with_call_key_mismatch=keymis, calls_label_differs=labelmis, calls_missing_a_count=missing,
                 holds=not untouched_diff and not rows_diff and not keymis and not missing)
rep["converged_transitions_vs_07d"] = {k: dict(v) for k, v in sorted(conv.items())}
rep["converged_lists"] = conv_lists

# X8
kept = {}
for l in open(KEPT):
    if l.startswith("#") or not l.strip():
        continue
    s, size, p = l.split()
    kept[Path(p).name] = (s, int(size), p)
KL = json.load(open(KLA))["calls"]
x8 = collections.Counter(); fails = []; aside = []; calls = collections.defaultdict(list)
files = sorted(os.listdir(RDIR))
x8["files"] = len(files)
x8["files_listed"] = len(kept)
x8["files_not_listed"] = len(set(files) - set(kept)); x8["listed_not_files"] = len(set(kept) - set(files))
for fn in files:
    raw = (RDIR / fn).read_bytes()
    if fn in kept:
        x8["file_sha_equal_list"] += hashlib.sha256(raw).hexdigest() == kept[fn][0] and len(raw) == kept[fn][1]
    r = json.loads(raw)
    cap = r["capture"]
    if r["sid"].startswith("cap:"):
        assert cap["census"]["kind"] == "g"
        unit, ck = cap["unit"], ("group", int(cap["index"]))
    else:
        cen = cap["census"]
        if not (isinstance(cen, str) and cen.startswith("h-") and "|" in cen):
            aside.append([fn, r["sid"], f"names no census call: {cen}"]); continue
        unit, c_ = cen.split("|")
        ck = ({"a": "analytic", "g": "group"}[c_[0]], int(c_[1:]))
    rt = unit.split("-")[1] + "-" + unit.split("-")[2]
    if r["rtol"] != float(rt).hex():
        aside.append([fn, r["sid"], f"rtol {r['rtol']} is not the census unit's {rt}"]); continue
    x = D.get((unit, ck))
    if x is None:
        fails.append([fn, unit, list(ck), "no such census call"]); continue
    x8["scored"] += 1
    if r["notify_label"] != x["label"] or [v if isinstance(v, str) else v for v in r["x_span"]] != x["x_span"]:
        fails.append([fn, unit, list(ck), "mapping: label or x_span differs", r["notify_label"], x["label"], r["x_span"],
                      x["x_span"]]); continue
    rp, e8 = r["replay"], r["extra_08"]
    r5 = (rp["value"], rp["abserr"], rp["converged"], rp["num_regions"], rp["max_depth"])
    rc = [e8["num_08_checks"], e8["num_08_value_changed"], e8["num_08_extra_solves"], not e8["num_08_no_knots"]]
    kl = KL.get(r["sid"])
    sha_ok = (kl is not None and x["sha"] == kl["knots_sha256"] == r["knots_sha256"] and x["n"] == kl["new_n"] == r["n_knots"])
    calls[(unit, ck)].append(r5)
    bad = []
    if x["five"] != r5:
        bad.append(["five", x["five"], r5])
    if x["counts"] != rc:
        bad.append(["counts", x["counts"], rc])
    if not sha_ok:
        bad.append(["list", x["sha"], x["n"], kl and kl["knots_sha256"], kl and kl["new_n"], r["knots_sha256"], r["n_knots"]])
    if bad:
        fails.append([fn, unit, list(ck)] + bad)
    else:
        x8["equal"] += 1
        x8["equal_acted"] += x["counts"][0] > 0
        x8["equal_untouched"] += x["counts"][0] == 0
        x8["equal_empty_list"] += x["n"] == 0
rep["X8"] = dict(counts=dict(x8), set_aside=aside, failures=fails, distinct_census_calls=len(calls),
                 calls_with_several_records=sum(len(v) > 1 for v in calls.values()),
                 calls_whose_records_differ=[list(k) for k, v in calls.items() if len(set(v)) > 1],
                 holds=not fails and x8["equal"] == x8["scored"] and x8["files_not_listed"] == 0
                 and x8["listed_not_files"] == 0 and x8["file_sha_equal_list"] == x8["files"])
Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
show = dict(rep); show["converged_lists"] = {k: v for k, v in conv_lists.items()}
print(json.dumps(show, indent=1)[:30000])
