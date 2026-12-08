"""levin-phase-floor prompt 08, refs8: 07d refs7's scripts/x1_capture_refs7.py (copied byte for byte into
scripts/from_07d_refs7/) copied, changed only where marked "refs8" (its title). It runs from this records directory's
scripts/, which hold 08's census harness (var/levin-phase-floor-08/census/scripts/) byte for byte but for the depth
check in prov.py and refs_common.py (marked "refs8"), so prov.TREES["h"] is this worktree at 2fe8c438 (08's code,
51ed6f69, module b472367d...), the worker is 08's census worker (its instruments on by default, as the census ran),
and ROWS_JSON this directory's state/rows.json (aa523d28..., copied from 08's census). The selection's census_*
fields are 08's census records (extract_refs8.py), so each capture is matched to 08's census bit for bit. refs7's
text follows.

levin-phase-floor prompt 07d, refs7: 07d Part A's scripts/x1_capture_07d.py (a record; copied unchanged into
scripts/from_07d_measurement/) copied, changed only where marked "refs7" (its title). It runs from this records
directory's scripts/, which hold 07d's census harness byte for byte (var/levin-phase-floor-07d/census/scripts/), so
prov.TREES["h"] is this worktree at 80804e75 (07d's code, 2e6fee05, module 90e2cd3a...), the worker is 07d's census
worker, and ROWS_JSON this directory's state/rows.json (aa523d28..., copied from 07d's census). The selection's census_*
fields are 07d's census records (extract_refs7.py), so each capture is matched to 07d's census bit for bit. 07d Part A's
text follows.

levin-phase-floor prompt 07d Part A: 07c Part A's scripts/x1_capture_07c.py (a record) copied, changed only where marked
"prompt 07d" (its title, and units sharing a k_key run in one worker, at most 20; the parent variant is not used). It runs from this records directory's
scripts/, so prov.TREES["h"] is this worktree at 49ce9642 (07c's code) and ROWS_JSON this directory's state/rows.json
(aa523d28..., 07c's census copy). 07c Part A's text follows.

levin-phase-floor prompt 07c Part A: 07b Part A's scripts/x1_capture_07b.py (a record) copied, changed only where marked
"prompt 07c" (its title). It runs from this records directory's scripts/, so prov.TREES["h"] is this worktree at 2fd979fd
(07b's code) and ROWS_JSON this directory's state/rows.json (aa523d28..., 07b's census copy). 07b Part A's text follows.

levin-phase-floor prompt 07b Part A: 07a census scripts/x1_capture_07a.py copied, changed only where marked "prompt 07b"
(its title). The tree h is prov.TREES["h"], this worktree at 436ed5d4 (07a's code). 07a's text follows.

levin-phase-floor prompt 07a section 6, the user's references (state/ruling_w5.md): 07's census x1_capture.py (a record,
not edited), changed only where marked "prompt 07a": the tree is h (prov.TREES["h"]); a selection entry's unit is
h-<rtol>-<shard>-<serial>; ``--variant parent`` installs the parent's module (prov.PARENT_VARIANT_07A, its SHA-256
checked) in every worker, as Gate W0's K0 run did, and then each capture is matched to the entry's 07 census record
(``census07_*``) instead of its h record (``census_*``); the title names 07a. The worker is this census's, unchanged since
the census ran (section 6's diagnostics on, as in the census). 07's text follows.

levin-phase-floor prompt 07 section 6, V4: 06m's census copy of 06g's x1_capture.py (a record), changed only where
marked "prompt 07": the header's title names 07. It runs at 07's tree g (prov.TREES["g"], e182bc7a) with this
census's harness, unchanged since the census ran; ROWS_JSON is 06g's rows.json, which the census read too. 06g's text
follows.

levin-phase-floor prompt 06g section 5 (the references): copied from 06h's census
scripts/x1_capture.py (docs/levin-phase-floor/06h/census/scripts/, a record, not edited; its copy is in
state/scripts_06h_census_reference/), which is 06c's, changed only where marked "prompt 06g": ROWS_JSON is
the census agent's state/rows.json (read only, its SHA-256 checked), each unit's budget is its g census
record's ``budget_s`` (select_refs.py; 300 s in the main pass), and the header names 06g. It runs at g
(prov.TREES["g"], the code worktree at 1c5336e) with the census agent's harness (worker.py, harness.py,
rebuild.py, dispatch.py, spscan.py, prov.py), copied unchanged. 06c's text follows.

levin-phase-floor prompt 06c section 5, X1: capture the inputs of the selected calls, after the
run. New in 06c.

X1's 24 calls are known only once g has run ("moved" compares g with 06b), and capturing every
candidate's inputs during the run, as 06b's W2 did for its 975, would take about 1.35 MB per call
over tens of thousands of candidates. So the run captures nothing, and this script re-runs, at g,
each selected call's unit in a fresh census worker (worker.py, the producer cache, the same 300 s
budget, the scan and W3 as in the run), with the unit's ``"capture"`` list naming the selected
calls. The worker pickles each listed call's span, integrand ``f``, phase dict ``theta`` and
keyword arguments as the call saw them, with its value, abserr, num_regions, max_depth and
converged. The capture **counts only if** that record equals the census run's call bit for bit
(value and abserr by hex; num_regions, max_depth, converged), which Gate X0's third clause (the new
code is deterministic) leads one to expect; a call whose capture does not match is reported and
its reference is not computed from it.

Input SELECTION_JSON: a list of entries {"unit": "g-<rtol>-<shard>-<serial>", "index", "notify_label",
"census_value", "census_abserr" (hex), "census_num_regions", "census_max_depth",
"census_converged", ...}; any other keys are carried. One worker per unit, at most six at once.
Writes OUT_DIR/<worker>/ (spec, emit, log, inputs pickle) and OUT_JSON: the entries, each with
its capture's {"dir", "pickle", "offset", "length", "sha256"} and ``capture_matches_census``.

Usage: PYTHONPATH=<tree g> python -B x1_capture.py SELECTION_JSON OUT_DIR OUT_JSON [--workers N]
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import PYTHON, TREES, WIDER, header, sha256  # noqa: E402
from prov import LQ_SHA256_07APARENT, PARENT_VARIANT_07A  # noqa: E402  prompt 07a
import refs_common as RC  # noqa: E402  prompt 06g

BUDGET_S = 300.0
UNITS_PER_WORKER = 20  # prompt 07d
ROWS_JSON = RC.ROWS  # prompt 06g: the census agent's rows.json, read only (06c: WIDER / "state" / "rows.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("out_dir")
    ap.add_argument("out_json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--variant", default=None, choices=("parent",))  # prompt 07a
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most six workers")
    # the captured records hold functions pickled by reference to g's modules, and are unpickled
    # here to be matched to the census (out/cmd/11, the first development capture, stopped there)
    if os.environ.get("PYTHONPATH") != str(TREES["h"][0]):  # prompt 07a
        raise SystemExit("PYTHONPATH must be the tree h")
    vspec = None  # prompt 07a
    if args.variant == "parent":
        if sha256(PARENT_VARIANT_07A) != LQ_SHA256_07APARENT:
            raise SystemExit("the parent's module has another SHA-256")
        vspec = {"name": "parent", "path": str(PARENT_VARIANT_07A.resolve()), "sha256": LQ_SHA256_07APARENT}
    pre = "census07_" if vspec else "census_"  # prompt 07a: the census record the capture must match
    for l in header(Path(__file__).resolve(), f"levin-phase-floor 08 refs8: the calls moved past the sum captured at h, variant {args.variant} (06c X1 capture)", [Path(args.selection), ROWS_JSON]):  # prompt 06g; prompt 07: the title; prompt 07b: the title; prompt 07c: the title; prompt 07d: the title; refs7: the title; refs8: the title
        print(l)
    sel = json.loads(Path(args.selection).read_text())
    if sha256(ROWS_JSON) != RC.ROWS_SHA256:  # prompt 06g
        raise SystemExit(f"{ROWS_JSON}: sha256 is not {RC.ROWS_SHA256}")
    rows = json.loads(ROWS_JSON.read_text())["rows"]
    by_key = {f"{r['shard']}-{r['serial']}": r for r in rows}
    by_unit = {}
    for e in sel:
        by_unit.setdefault(e["unit"], []).append(e)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    pending = []
    # prompt 07d: units sharing a k_key run in one worker (at most UNITS_PER_WORKER, in sorted order), as the census ran
    # them, so that the integrand cache is built once per worker; every unit's capture is still matched to its census
    # record bit for bit.
    groups = {}
    for uid, ents in sorted(by_unit.items()):
        parts = uid.split("-")
        groups.setdefault(by_key[f"{parts[-2]}-{parts[-1]}"]["k_key"], []).append((uid, ents))
    worker_units = []
    for kk in sorted(groups):
        g = groups[kk]
        for j in range(0, len(g), UNITS_PER_WORKER):
            worker_units.append(g[j:j + UNITS_PER_WORKER])
    for i, chunk in enumerate(worker_units):  # prompt 07d
      units_ = []  # prompt 07d
      for uid, ents in chunk:  # prompt 07d
        parts = uid.split("-")  # "g-1e-7-<shard>-<serial>": the rtol holds a "-" (06b's deviation 20)
        tree, shard, serial, rtol = parts[0], parts[-2], parts[-1], "-".join(parts[1:-2])
        if tree != "h" or rtol not in ("1e-7", "1e-8"):  # prompt 07a
            raise SystemExit(f"{uid}: not an h unit")
        R = by_key[f"{shard}-{serial}"]
        u = {
            "uid": uid,
            "tree": "h",  # prompt 07a
            "rtol": rtol,
            "row": R["name"],
            "names05": R["names05"],
            "shard": R["shard"],
            "serial": R["serial"],
            "k_key": R["k_key"],
            "budget": ents[0].get("census_unit_budget_s", BUDGET_S),  # prompt 06g: the g census record's budget_s
            "scan": rtol == "1e-7",
            "w3": rtol == "1e-7",
            "capture": [[e["index"], e["notify_label"]] for e in sorted(ents, key=lambda e: e["index"])],
        }
        units_.append(u)  # prompt 07d
      if True:  # prompt 07d: one spec per worker
        name = f"C{i:02d}"
        wdir = out_dir / name
        wdir.mkdir()
        spec = {
            "tree": "h",  # prompt 07a
            "name": name,
            "units": units_,  # prompt 07d
            "out_dir": str(wdir),
            "emit_fd": None,
            "emit_file": str(wdir / "emit.jsonl"),
            "rows_sha256": sha256(ROWS_JSON),
            "w2_capture_sha256": None,
            "variant": vspec,  # prompt 07a
        }
        (wdir / "spec.json").write_text(json.dumps(spec, indent=1))
        pending.append((name, wdir))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TREES["h"][0])  # prompt 07a
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    running = {}
    rc = {}
    while pending or running:
        while pending and len(running) < args.workers:
            name, wdir = pending.pop(0)
            log = open(wdir / "worker.log", "ab")
            running[name] = subprocess.Popen(
                [str(PYTHON), "-B", str(HERE / "worker.py"), str(wdir / "spec.json")],
                cwd=str(WIDER), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
            log.close()
            print(f"{name}: pid {running[name].pid}", flush=True)
        for name, p in list(running.items()):
            if p.poll() is not None:
                rc[name] = p.returncode
                del running[name]
        time.sleep(0.5)
    print(f"exit codes {rc}")
    # read back
    import hashlib

    out = []
    for name in sorted(rc):
        wdir = out_dir / name
        units, bye = {}, None
        for line in open(wdir / "emit.jsonl"):
            m = json.loads(line)
            if m["kind"] == "unit":
                units[m["data"]["unit"]] = m["data"]
            elif m["kind"] == "bye":
                bye = m
        for uid, d in units.items():
            inp = {e["index"]: e for e in (d.get("x1_inputs") or [])}
            for e in by_unit[uid]:
                r = dict(e)
                r["capture_worker"] = name
                r["capture_unit_status"] = d["status"]
                r["capture_ray_initialized"] = None if bye is None else bye["ray_initialized"]
                ent = inp.get(e["index"])
                if ent is None or ent.get("error"):
                    r["capture_error"] = "not captured" if ent is None else ent["error"]
                    r["capture_matches_census"] = False
                    out.append(r)
                    continue
                with open(wdir / ent["pickle"], "rb") as f:
                    f.seek(ent["offset"])
                    blob = f.read(ent["length"])
                if hashlib.sha256(blob).hexdigest() != ent["sha256"]:
                    raise RuntimeError(f"{uid} {e['index']}: capture blob sha256 differs")
                rec = pickle.loads(blob)
                r.update({"dir": str(wdir), "pickle": ent["pickle"], "offset": ent["offset"], "length": ent["length"], "sha256": ent["sha256"]})
                got = (rec["value"], rec["abserr"], rec["num_regions"], rec["max_depth"], rec["converged"], rec["notify_label"])
                want = (e[pre + "value"], e[pre + "abserr"], e[pre + "num_regions"], e[pre + "max_depth"], e[pre + "converged"], e["notify_label"])  # prompt 07a: h's or 07's
                r["capture_record"] = {"value": rec["value"], "abserr": rec["abserr"], "num_regions": rec["num_regions"],
                                       "max_depth": rec["max_depth"], "converged": rec["converged"]}
                r["capture_matches_census"] = got == want
                r["capture_error"] = None
                out.append(r)
    Path(args.out_json).write_text(json.dumps(out, indent=1))
    n_ok = sum(1 for r in out if r["capture_matches_census"])
    print(f"captured and matching the census bit for bit: {n_ok} of {len(sel)}")
    for r in out:
        print(f"   {r['unit']} {r['index']}: matches {r['capture_matches_census']}; error {r.get('capture_error')}; ray_initialized {r['capture_ray_initialized']}")
    print(f"wrote {args.out_json} sha256 {sha256(args.out_json)}")
    return 0 if n_ok == len(sel) and len(out) == len(sel) else 1


if __name__ == "__main__":
    sys.exit(main())
