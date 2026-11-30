"""Orchestrator's own stop-3 reader (levin-phase-floor 07d Part C, §C.2), independent of the census agent's scripts.
Written for 07d after 07c's review final/scripts/stop3_y1_y8.py, reading compact extracts instead of the checkpoints.

usage: python -I -B stop3_z1_z8.py OUT_JSON

Inputs (each SHA-256 asserted or printed):
  - my extract of 07d's census, final/extract_07d.jsonl (extract.py, this review);
  - 07c's review's extracts of 07c's and 07b's censuses (read only; SHA-256 as 07c's review final/sha256.txt records);
  - Part A''s replay records, measurement-a2/out/replays/V93T10/ (read only).

Z1: every 07d call with num_cc_solves == 0 equals 07c's call at the same (unit, kind, index) in value hex, abserr hex,
converged, num_regions and max_depth; and every row all of whose calls are untouched equals 07c's in total and
total_abserr hex. Counted by rtol and class.
Z8: each replay record names its census call (header.capture.census, "h-<rtol>-<shard>-<serial>|<a|g><index>");
the record's `census` field must equal 07c's call there (a check that the call is located), its notify_label must
equal 07d's, and 07d's call must equal the record's `replay` in the same five outputs. A record naming no census call
(R32's "r32:" capture) is counted and skipped.
Also: converged transitions against 07c's and 07b's by rtol and class, with the calls listed in each direction; the
four counts summed by rtol and class. Floats compared by hex string only.
"""
import collections, hashlib, json, os, sys
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
FIN = M / "levin-phase-floor-07d/review/final"
E07C = M / "levin-phase-floor-07c/review/final"
INPUTS = {"07d": (FIN / "extract_07d.jsonl", None),
          "07c": (E07C / "extract_07c.jsonl", "df174c7f2d5659497e65040de6785e09847ea3fcd6ec9562cdb9ae6a40f165d1"),
          "07b": (E07C / "extract_07b.jsonl", "7654ed52183fc90b24f5abcdd5c788f87ec43910e0560bded1592bd65d79aa80")}
RDIR = M / "levin-phase-floor-07d/measurement-a2/out/replays/V93T10"
CC = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rep = {"script_sha256": sha(__file__), "inputs": {}}
print("script", rep["script_sha256"], flush=True)


def five(c):
    return (c["value"], c["abserr"], c["converged"], c["num_regions"], c["max_depth"])


def load(which):
    p, want = INPUTS[which]
    h = sha(p)
    rep["inputs"][which] = [str(p), h]
    assert want is None or h == want, (which, h)
    units = {}
    with open(p) as f:
        head = json.loads(next(f))
        assert head.get("header") and head["census"] == which, head
        for line in f:
            r = json.loads(line)
            assert r["key"] not in units
            r["c"] = {(c["kind"], c["index"]): c for c in r.pop("calls")}
            units[r["key"]] = r
    print(which, "units", len(units), "sha256", h, flush=True)
    return units


D, C, B = load("07d"), load("07c"), load("07b")
rep["unit_sets_equal"] = set(D) == set(C) == set(B)
rep["status_not_done_07d"] = sorted(k for k in D if D[k]["status"] != "done")

z1 = collections.defaultdict(collections.Counter)
ccsum = collections.defaultdict(collections.Counter)
untouched_diff, keymis, labelmis, missing = [], [], [], 0
rows_untouched = rows_untouched_eq = 0; rows_untouched_diff = []
conv = {"07c": collections.defaultdict(collections.Counter), "07b": collections.defaultdict(collections.Counter)}
lists = {(w, d): [] for w in ("07c", "07b") for d in ("newly_unconverged", "newly_converged")}
for k, d in D.items():
    c, b = C[k], B[k]
    if set(d["c"]) != set(c["c"]) or set(d["c"]) != set(b["c"]):
        keymis.append(k)
    allu = True
    for ck, x in d["c"].items():
        cls = f"{d['rtol']} {ck[0]}"
        if any(x.get(n) is None for n in CC):
            missing += 1
        for n in CC:
            ccsum[cls][n] += x.get(n) or 0
            ccsum[cls][n + " calls>0"] += bool(x.get(n))
        ccsum[cls]["calls"] += 1
        xc = c["c"].get(ck)
        if xc is not None and xc["label"] != x["label"]:
            labelmis.append([k, list(ck)])
        if x.get("num_cc_solves") == 0:
            z1[cls]["untouched"] += 1
            if xc is not None and five(xc) == five(x):
                z1[cls]["untouched_equal"] += 1
            else:
                untouched_diff.append([k, list(ck), five(xc) if xc else None, five(x)])
        else:
            allu = False
            z1[cls]["acted"] += 1
            z1[cls]["acted_equal_five"] += xc is not None and five(xc) == five(x)
        for w, o in (("07c", xc), ("07b", b["c"].get(ck))):
            if o is None:
                continue
            conv[w][cls][f"{o['converged']}->{x['converged']}"] += 1
            if o["converged"] and not x["converged"]:
                lists[(w, "newly_unconverged")].append([d["unit"], list(ck), x["label"], x["abserr"], o["abserr"],
                                                        x["value"], {n: x.get(n) for n in CC}])
            if x["converged"] and not o["converged"]:
                lists[(w, "newly_converged")].append([d["unit"], list(ck), x["label"], x["num_regions"], x["max_depth"],
                                                      o["num_regions"], o["max_depth"]])
    if allu:
        rows_untouched += 1
        if (d["total"], d["total_abserr"]) == (c["total"], c["total_abserr"]):
            rows_untouched_eq += 1
        else:
            rows_untouched_diff.append(k)

rep["z1_by_class"] = {k: dict(v) for k, v in sorted(z1.items())}
rep["z1_untouched_total"] = sum(v["untouched"] for v in z1.values())
rep["z1_untouched_differing"] = untouched_diff
rep["z1_rows_all_untouched"] = rows_untouched
rep["z1_rows_all_untouched_totals_equal"] = rows_untouched_eq
rep["z1_rows_all_untouched_totals_differ"] = rows_untouched_diff
rep["z1_holds"] = not untouched_diff and not rows_untouched_diff and not keymis and missing == 0
rep["units_with_call_key_mismatch"] = keymis
rep["calls_label_differs_from_07c"] = labelmis
rep["calls_missing_a_count"] = missing
rep["cc_counts_by_class"] = {k: dict(v) for k, v in sorted(ccsum.items())}
rep["converged_transitions"] = {w: {k: dict(v) for k, v in sorted(t.items())} for w, t in conv.items()}
rep["converged_lists"] = {f"{w} {d}": v for (w, d), v in lists.items()}

# Z8
z8 = collections.Counter(); fails = []; calls = collections.defaultdict(list)
for f in sorted(os.listdir(RDIR)):
    r = json.load(open(RDIR / f))
    cen = r["header"]["capture"]["census"]
    if not cen.startswith("h-"):
        z8["skipped_not_a_census_call " + cen] += 1
        continue
    unit, call = cen.split("|")
    _, rt, sh, se = unit.split("-", 1)[0], *unit.split("-", 1)[1].rsplit("-", 2)
    key = f"{sh}-{se}@{rt}"
    ck = ({"a": "analytic", "g": "group"}[call[0]], int(call[1:]))
    x, xc = D[key]["c"].get(ck), C[key]["c"].get(ck)
    z8["records"] += 1
    if x is None or xc is None:
        fails.append([f, cen, "call not in census"]); continue
    cr = r["census"]
    if five(xc) != (cr["value"], cr["abserr"], cr["converged"], cr["num_regions"], cr["max_depth"]):
        fails.append([f, cen, "record's census field is not 07c's call", five(xc)]); continue
    if r["notify_label"] != x["label"]:
        fails.append([f, cen, "label differs", r["notify_label"], x["label"]]); continue
    rp = r["replay"]
    r5 = (rp["value"], rp["abserr"], rp["converged"], rp["num_regions"], rp["max_depth"])
    calls[cen].append(r5)
    if five(x) == r5:
        z8["equal"] += 1
        z8["equal_and_acted"] += bool(x.get("num_cc_solves"))
        z8["equal_and_untouched"] += x.get("num_cc_solves") == 0
    else:
        fails.append([f, cen, "07d", five(x), "replay", r5, {n: x.get(n) for n in CC}])
rep["z8"] = dict(z8)
rep["z8_distinct_census_calls"] = len(calls)
rep["z8_calls_with_several_records"] = sum(len(v) > 1 for v in calls.values())
rep["z8_calls_whose_records_differ"] = [k for k, v in calls.items() if len(set(v)) > 1]
rep["z8_failures"] = fails
rep["z8_holds"] = not fails and z8["equal"] == z8["records"]

out = Path(sys.argv[1])
out.write_text(json.dumps(rep, indent=1))
show = {k: v for k, v in rep.items() if k != "converged_lists"}
show["converged_list_lengths"] = {k: len(v) for k, v in rep["converged_lists"].items()}
print(json.dumps(show, indent=1)[:20000])
