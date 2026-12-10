"""levin-phase-floor prompt 09 Part A: Part D's run_units_d.py, changed only where marked "prompt 09": ``--atol-variant-09
b|c`` sets every worker spec's ``atol_variant_09``; ``--rtol-div-09 JSON`` (a map unit -> divisor, units named as in the
units file) sets each unit's ``rtol_div_09`` (worker.py, prompt 09); the title names 09. Part D's text follows.

levin-phase-floor prompt 08 Part D (section 10): Part C's run_k0.py (refs8's copy) copied as run_units_d.py, changed
only where marked "prompt 08 Part D": ``--depth-max-d N`` sets every worker spec's ``depth_max_d`` (the cap, a harness
variant), ``--instrument-d-atol`` its ``instrument_d_atol`` (D-atol's instrument; worker.py); the title names Part D.
Part C's text follows.

levin-phase-floor prompt 08 section 6, Gate X0: copied from 07d's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 08": the one tree is ``h`` (08's; the default); the variant ``parent`` is the parent's
two modules, prov.PARENT_VARIANT_08 (state/variants/levin_quadrature_parent.py, git show d4056584:..., its SHA-256
checked against prov.LQ_SHA256_08PARENT, 07d's census module 90e2cd3a...) and, under the spec's ``qsi``,
prov.PARENT_QSI_VARIANT_08 (state/variants/QuadSourceIntegral_parent.py, git show d4056584:..., checked against
prov.QSI_SHA256_08PARENT, 33cb161e...), installed by variant_loader in place of h's modules (Gate X0's K0 run);
``--no-instrument`` also sets the spec's ``instrument_08`` false (X9's and X10's instrument off with 07a's, 07b's and
07c's, Gate X0's third clause); the title names 08. 07d's text follows.

levin-phase-floor prompt 07d section 6, Gate Z0: copied from 07c's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 07d": the one tree is ``h`` (07d's; the default); the variant ``parent`` is the parent's
module, prov.PARENT_VARIANT_07D (state/variants/levin_quadrature_parent.py, git show ca1d8cfa:..., its SHA-256 checked
against prov.LQ_SHA256_07DPARENT, 07c's census module d141a80b...), installed by variant_loader in place of h's module
(Gate Z0's K0 run); ``--no-instrument`` is 07c's, unchanged (07d adds no instrument: its four counts are the code's
own); the title names 07d. 07c's text follows.

levin-phase-floor prompt 07c section 6, Gate Y0: copied from 07b's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 07c": the one tree is ``h`` (07c's; the default); the variant ``parent`` is the parent's
module, prov.PARENT_VARIANT_07C (state/variants/levin_quadrature_parent.py, git show cff4237f:..., its SHA-256 checked
against prov.LQ_SHA256_07CPARENT, 07b's census module 8956c7b6...), installed by variant_loader in place of h's module
(Gate Y0's K0 run); ``--no-instrument`` also sets the spec's ``instrument_07c`` false (07a's diagnostics, 07b's
rate-rule instrument and 07c's stop instrument off, Gate Y0's third clause); the title names 07c. 07b's text follows.

levin-phase-floor prompt 07b section 6, Gate U0: copied from 07a's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 07b": the one tree is ``h`` (07b's; the default); the variant ``parent`` is the parent's
module, prov.PARENT_VARIANT_07B (state/variants/levin_quadrature_parent.py, git show 7b82a0cd:..., its SHA-256 checked
against prov.LQ_SHA256_07BPARENT, 07a's census module 4ea1948b...), installed by variant_loader in place of h's module
(Gate U0's K0 run); ``--no-instrument`` sets the spec's ``instrument_07a`` and ``instrument_07b`` false (07a's diagnostics
and 07b's rate-rule instrument off, Gate U0's third clause); the title names 07b. 07a's text follows.

levin-phase-floor prompt 07a section 6, Gate W0: copied from 07's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 07a": the one tree is ``h`` (the default); the variant ``parent`` is the parent's
module, prov.PARENT_VARIANT_07A (state/variants/levin_quadrature_parent.py, git show dadd63a0:..., its SHA-256 checked
against prov.LQ_SHA256_07APARENT), installed by variant_loader in place of h's module (Gate W0's K0 run); ``--no-instrument``
sets the spec's ``instrument_07a`` false (section 6's diagnostics off, Gate W0's third clause); the title names 07a.
07's text follows.

levin-phase-floor prompt 07 section 6, Gate V0: copied from 06m's census scripts/run_k0.py (a record, not edited),
changed only where marked "prompt 07": ``--tree`` (g, the default, or p) names the tree the units run at (the parent p
for V0's K0 run, g for V0's third clause and for re-running chosen units); the units file names 06m's census units
(``g-<rtol>-<shard>-<serial>``) and each is run as ``<tree>-<rtol>-<shard>-<serial>``; PYTHONPATH must be that tree;
the title names 07. 06m's text follows.

levin-phase-floor prompt 06m section 5, Gate M0: copied from 06l's scripts/run_k0.py (a record, not edited), changed
only where marked "prompt 06m": the title names 06m. It is run with VARIANT ``tree`` only (no variant installed: the
tree's own AdaptiveLevin/levin_quadrature.py, 06m's code). 06l's text follows.

levin-phase-floor prompt 06l, Gate K0: copied from 06k's scripts/run_k0.py (a record; its copy is in
state/scripts_06k_reference/), changed only where marked "prompt 06l": the variant ``routeB`` is accepted (06k's
route variants are not in this directory), and the title names 06l. 06k's text follows.

levin-phase-floor prompt 06k, Gate K0: run a list of census units at the tree with one variant of
``AdaptiveLevin/levin_quadrature.py`` loaded (or with the tree's own module), in 06g's census worker.
New in 06k (after 06c's x1_capture.py and 06g's run_census.py).

Each unit's spec is ``run_census.plan``'s (budget 300 s; ``scan`` and ``w3`` at 1e-7; no capture),
taken from 06g's rows.json. The units are grouped one worker per (rtol, k_key), each worker's units
in rows.json's order, as the census groups them; at most six workers run at once. Each worker's
spec carries ``"variant"`` ({name, path, sha256}) unless VARIANT is ``tree`` (no variant: the tree's
module, as 06g's census ran). Writes OUT_DIR/<worker>/ (spec, emit, log, region pickle) and
OUT_DIR/units.jsonl (one line per unit: {"unit", "worker", "data"}, the worker's emitted record).
Exits 1 unless every unit reports ``done``.

Usage: PYTHONPATH=<tree> python -B run_k0.py VARIANT UNITS_JSON OUT_DIR [--workers N]
       VARIANT is tree, identity, route1, route2 or route3
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import PYTHON, TREES, WIDER, header, sha256  # noqa: E402
from prov import LQ_SHA256_07APARENT, PARENT_VARIANT_07A  # noqa: E402  prompt 07a
from prov import LQ_SHA256_07BPARENT, PARENT_VARIANT_07B  # noqa: E402  prompt 07b
from prov import LQ_SHA256_07CPARENT, PARENT_VARIANT_07C  # noqa: E402  prompt 07c
from prov import LQ_SHA256_07DPARENT, PARENT_VARIANT_07D  # noqa: E402  prompt 07d
from prov import LQ_SHA256_08PARENT, PARENT_QSI_VARIANT_08, PARENT_VARIANT_08, QSI_SHA256_08PARENT  # noqa: E402  prompt 08
import refs_common as RC  # noqa: E402
import run_census as RCN  # noqa: E402

VARIANTS = ("tree", "identity", "route1", "route2", "route3", "route2lit")  # prompt 06k: route2lit after stop 1
VARIANTS = ("tree", "identity", "routeB")  # prompt 06l
VARIANTS = ("tree", "parent")  # prompt 07a: h's own module, or the parent's installed in its place


def variant_spec(name):
    if name == "tree":
        return None
    if name == "parent":  # prompt 07a: the parent's module, from state/variants/, its SHA-256 checked; prompt 07d: 07d's
        # prompt 08: 07d's check (PARENT_VARIANT_07D against LQ_SHA256_07DPARENT, 07c's module) and its return are
        # replaced by 08's below: the same path now holds 07d's module (LQ_SHA256_08PARENT)
        got = sha256(PARENT_VARIANT_08)  # prompt 08: the parent's levin_quadrature.py
        if got != LQ_SHA256_08PARENT:  # prompt 08
            raise SystemExit(f"{PARENT_VARIANT_08} has sha256 {got}, not the parent's {LQ_SHA256_08PARENT}")  # prompt 08
        got_q = sha256(PARENT_QSI_VARIANT_08)  # prompt 08: and its QuadSourceIntegral.py
        if got_q != QSI_SHA256_08PARENT:  # prompt 08
            raise SystemExit(f"{PARENT_QSI_VARIANT_08} has sha256 {got_q}, not the parent's {QSI_SHA256_08PARENT}")  # prompt 08
        return {"name": name, "path": str(PARENT_VARIANT_08.resolve()), "sha256": got,  # prompt 08
                "qsi": {"path": str(PARENT_QSI_VARIANT_08.resolve()), "sha256": got_q}}  # prompt 08
    p = HERE / "variants" / f"levin_quadrature_{name}.py"
    return {"name": name, "path": str(p.resolve()), "sha256": sha256(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=VARIANTS)
    ap.add_argument("units_json")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tree", default="h", choices=sorted(TREES))  # prompt 07; prompt 07a: h
    ap.add_argument("--depth-max-d", type=int, default=None)  # prompt 08 Part D
    ap.add_argument("--instrument-d-atol", action="store_true")  # prompt 08 Part D
    ap.add_argument("--atol-variant-09", default=None, choices=("b", "c"))  # prompt 09
    ap.add_argument("--rtol-div-09", default=None)  # prompt 09: JSON {unit: divisor}
    ap.add_argument("--no-instrument", action="store_true")  # prompt 07a: section 6's diagnostics off; prompt 07b: and 07b's
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most six workers")
    if os.environ.get("PYTHONPATH") != str(TREES[args.tree][0]):  # prompt 07: the tree named (06m: g)
        raise SystemExit(f"PYTHONPATH must be the tree {args.tree}")
    vspec = variant_spec(args.variant)
    inputs = [Path(args.units_json), RC.ROWS] + ([Path(vspec["path"])] if vspec else [])
    inputs += [Path(vspec["qsi"]["path"])] if vspec and vspec.get("qsi") else []  # prompt 08
    inputs += [Path(args.rtol_div_09)] if args.rtol_div_09 else []  # prompt 09
    rdiv_09 = {}  # prompt 09
    if args.rtol_div_09:  # prompt 09: keyed as the units file names them, g-<rtol>-<shard>-<serial>
        rdiv_09 = {f"{args.tree}-" + k.split("-", 1)[1]: float(v) for k, v in json.loads(Path(args.rtol_div_09).read_text())["rtol_div"].items()}
    for l in header(Path(__file__).resolve(), f"levin-phase-floor 09 Part A: atol_variant_09 {args.atol_variant_09}, rtol_div_09 {args.rtol_div_09}; census units at the tree {args.tree} under the variant {args.variant}, instrument_07a, instrument_07b, instrument_07c and instrument_08 {not args.no_instrument}, depth_max_d {args.depth_max_d}, instrument_d_atol {args.instrument_d_atol}", inputs):  # prompt 08: the title  # prompt 07d: the title (07c: 07c); prompt 07: the title (06m: 06m; 06l: 06l)
        print(l)
    if sha256(RC.ROWS) != RC.ROWS_SHA256:
        raise SystemExit("rows.json sha256 differs")
    print(f"# variant {json.dumps(vspec)}")
    want = [u["uid"] for u in json.loads(Path(args.units_json).read_text())["units"]]
    if any(not w.startswith("g-") for w in want):  # prompt 07: the units file names 06m's census units
        raise SystemExit("every unit in the units file must be g-<rtol>-<shard>-<serial>")
    want = [f"{args.tree}-" + w.split("-", 1)[1] for w in want]  # prompt 07: run as <tree>-<rtol>-<shard>-<serial>
    print(f"# tree {args.tree}: {TREES[args.tree][0]} at {TREES[args.tree][1]}")
    rows_doc = json.loads(RC.ROWS.read_text())
    plans = RCN.plan(rows_doc, tree=args.tree)  # every unit of the census, as run_census builds them (prompt 07: at the tree named)
    by_uid = {}
    order = []
    for rt in RCN.RTOLS:
        for wname, units in plans[rt]:
            for u in units:
                by_uid[u["uid"]] = (rt, wname, u)
                order.append(u["uid"])
    missing = [u for u in want if u not in by_uid]
    if rdiv_09 and set(rdiv_09) - set(want):  # prompt 09
        raise SystemExit("rtol_div_09 names units not in the units file")  # prompt 09
    if missing:
        raise SystemExit(f"units not in the census plan: {missing[:5]}")
    wantset = set(want)
    groups = {}
    for uid in order:  # the census's order: per rtol, worker by worker, rows.json's order within
        if uid in wantset:
            rt, wname, u = by_uid[uid]
            if uid in rdiv_09:  # prompt 09
                u = dict(u, rtol_div_09=rdiv_09[uid])  # prompt 09
            groups.setdefault(wname, []).append(u)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    pending = []
    for wname, units in groups.items():
        name = f"{args.variant}-{wname}"
        wdir = out_dir / name
        wdir.mkdir()
        # prompt 07: the spec's tree is the tree named (06m: "g")
        spec = {"tree": args.tree, "name": name, "units": units, "out_dir": str(wdir), "emit_fd": None,
                "emit_file": str(wdir / "emit.jsonl"), "rows_sha256": sha256(RC.ROWS), "w2_capture_sha256": None,
                "variant": vspec, "instrument_07a": not args.no_instrument,  # prompt 07a
                "instrument_07b": not args.no_instrument,  # prompt 07b
                "instrument_07c": not args.no_instrument,  # prompt 07c
                "instrument_08": not args.no_instrument,  # prompt 08
                "depth_max_d": args.depth_max_d,  # prompt 08 Part D
                "instrument_d_atol": args.instrument_d_atol,  # prompt 08 Part D
                "atol_variant_09": args.atol_variant_09}  # prompt 09
        (wdir / "spec.json").write_text(json.dumps(spec, indent=1))
        pending.append((name, wdir, [u["uid"] for u in units]))
    print(f"# {len(want)} units in {len(pending)} workers: " + ", ".join(f"{n} ({len(us)})" for n, _, us in pending), flush=True)
    env = RCN.worker_env(args.tree)  # prompt 07
    running, rc, t_start = {}, {}, time.time()
    while pending or running:
        while pending and len(running) < args.workers:
            name, wdir, uids = pending.pop(0)
            log = open(wdir / "worker.log", "ab")
            running[name] = (subprocess.Popen([str(PYTHON), "-B", str(HERE / "worker.py"), str(wdir / "spec.json")],
                                              cwd=str(WIDER), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT), wdir, uids, time.time())
            log.close()
            print(f"{name}: pid {running[name][0].pid} ({len(uids)} units)", flush=True)
        for name, (p, wdir, uids, t0) in list(running.items()):
            if p.poll() is not None:
                rc[name] = (p.returncode, wdir, uids, time.time() - t0)
                print(f"{name}: exit {p.returncode} after {time.time() - t0:.1f} s", flush=True)
                del running[name]
        time.sleep(0.5)
    got = {}
    bye = {}
    refused = []
    with open(out_dir / "units.jsonl", "w") as fo:
        for name, (code, wdir, uids, wall) in sorted(rc.items()):
            for line in open(wdir / "emit.jsonl"):
                m = json.loads(line)
                if m["kind"] == "unit":
                    d = m["data"]
                    got[d["unit"]] = d["status"]
                    fo.write(json.dumps({"unit": d["unit"], "worker": name, "data": d}) + "\n")
                elif m["kind"] == "bye":
                    bye[name] = {"ray_initialized": m["ray_initialized"], "modules_foreign": m["modules_foreign"],
                                 "modules_by_root": m["modules_by_root"]}
                elif m["kind"] == "refused":
                    refused.append((name, m.get("why")))
    n_done = sum(1 for u in want if got.get(u) == "done")
    print(f"exit codes {{{', '.join(f'{k}: {v[0]}' for k, v in sorted(rc.items()))}}}")
    print(f"refused: {refused}")
    for name, b in sorted(bye.items()):
        print(f"bye {name}: ray_initialized {b['ray_initialized']}; foreign modules {b['modules_foreign']}; by root {b['modules_by_root']}")
    print(f"units done {n_done} of {len(want)}; not done {[u for u in want if got.get(u) != 'done']}; wall {time.time() - t_start:.0f} s")
    print(f"wrote {out_dir / 'units.jsonl'} sha256 {sha256(out_dir / 'units.jsonl')}")
    ok = n_done == len(want) and all(v[0] == 0 for v in rc.values()) and not refused and all(
        not b["ray_initialized"] and not b["modules_foreign"] for b in bye.values()) and len(bye) == len(rc)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
