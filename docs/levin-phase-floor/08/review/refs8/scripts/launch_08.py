"""levin-phase-floor prompt 08 section 6: write Gate X0's plan and launch 06j's driver run_06j.py (07d's copy, unchanged)
on it as one registered, detached run (campaign levin-phase-floor, prompt 08, slug k0). Copied from 07d's census
launch_07d.py (a record, not edited), with its plan replaced, each change marked "prompt 08". The launch itself is 07d's,
unchanged. 08 section 6 takes no new reference.

Plan ``k0`` (Gate X0, slug ``k0``), stage by stage, each stage after the one before, never more than six computing
processes:
1. ``k0_run_parent``: 06k's 100 K0 units (docs/levin-phase-floor/06l/out/k0/units.json, in the tree h) run by run_k0.py in
   the tree h with the parent's two modules installed (variant ``parent``: state/variants/levin_quadrature_parent.py,
   git show d4056584:..., 90e2cd3a..., byte-identical to 07d's census module; and state/variants/
   QuadSourceIntegral_parent.py, git show d4056584:..., 33cb161e..., byte-identical to 07d's census tree's), the
   diagnostics and 08's instrument on, six workers, into state/k0/parent (stop_on_fail);
2. ``k0_compare_parent``: compare_08.py ``whole`` against 07d's census into out/k0/compare_x0b.json (X0's second clause);
3. ``k0_run_h``: the same 100 units at h (h's own modules, b472367d... and 9bf305e2..., code 51ed6f69's), six workers,
   X10's check on, into state/k0/h: the census's own unit timings at h for its cost projection, and the unit the third
   clause chooses;
4. ``k0_compare_h``: compare_08.py ``calls`` against 07d's census into out/k0/compare_k0_h_calls.json (descriptive: X1's
   classing on those units, before the census; X10 on the K0 calls);
5. ``x0_select``: select_x0_units_08.py on state/k0/h: the units of the third and fourth clauses, by the rule written
   before this run (state/x0c3_rule.md) (state/x0c3_units.json, state/x0c4_units.json);
6. ``x0c3_run``: X0's third clause, the two units (one where the fix acts, h-1e-8-0-33853, fixed by name; one where it
   does not, chosen from the K0 units at h) run at h with the instruments on and, at the same time in fresh workers, off,
   into state/x0c3/on and state/x0c3/off (at most four workers);
7. ``x0c3_compare``: compare_08.py ``instr`` on the two into out/x0c3/compare_instr.json;
8. ``x0c4_run``: X0's fourth clause, the unit where the fix acts run at h twice, in two fresh workers at once, into
   state/x0c4/run1 and state/x0c4/run2;
9. ``x0c4_compare``: compare_08.py ``det`` on the two into out/x0c4/compare_det.json.

(07d's text follows, unchanged.)

levin-phase-floor prompt 07d section 6: write Gate Z0's plan and launch 06j's driver run_06j.py (07c's copy, unchanged)
on it as one registered, detached run (campaign levin-phase-floor, prompt 07d, slug k0). Copied from 07c's census
launch_07c.py (a record, not edited), with its plan replaced, each change marked "prompt 07d". The launch itself is 07c's,
unchanged. 07d section 6 takes no new reference.

Plan ``k0`` (Gate Z0, slug ``k0``), stage by stage, each stage after the one before, never more than six computing
processes:
1. ``k0_run_parent``: 06k's 100 K0 units (docs/levin-phase-floor/06l/out/k0/units.json, in the tree h) run by run_k0.py in
   the tree h with the parent's module installed (variant ``parent``: state/variants/levin_quadrature_parent.py, git show
   ca1d8cfa:..., d141a80b..., byte-identical to 07c's census module), the diagnostics on, six workers, into
   state/k0/parent (stop_on_fail);
2. ``k0_compare_parent``: compare_07d.py ``whole`` against 07c's census into out/k0/compare_z0b.json (Z0's second clause);
3. ``k0_run_h``: the same 100 units at h (h's own module, 90e2cd3a..., code 2e6fee05's), six workers, into state/k0/h:
   the census's own unit timings at h for its cost projection, and the unit the third clause chooses;
4. ``k0_compare_h``: compare_07d.py ``calls`` against 07c's census into out/k0/compare_k0_h_calls.json (descriptive: Z1's
   classing on those units, before the census);
5. ``z0_select``: select_z0_units_07d.py on state/k0/h: the units of the third and fourth clauses, by the rule in its
   docstring (state/z0c3_units.json, state/z0c4_units.json);
6. ``z0c3_run``: Z0's third clause, the two units (one where the change acts, h-1e-7-0-12851, fixed by name; one where it
   does not, chosen from the K0 units at h) run at h with the instruments on and, at the same time in fresh workers, off,
   into state/z0c3/on and state/z0c3/off (at most four workers);
7. ``z0c3_compare``: compare_07d.py ``instr`` on the two into out/z0c3/compare_instr.json;
8. ``z0c4_run``: Z0's fourth clause, the unit where the change acts run at h twice, in two fresh workers at once, into
   state/z0c4/run1 and state/z0c4/run2;
9. ``z0c4_compare``: compare_07d.py ``det`` on the two into out/z0c4/compare_det.json.

(07c's text follows, unchanged.)

levin-phase-floor prompt 07c section 6: write Gate Y0's plan and launch 06j's driver run_06j.py (07b's copy, unchanged)
on it as one registered, detached run (campaign levin-phase-floor, prompt 07c, slug k0). Copied from 07b's census
launch_07b.py (a record, not edited), with its plan replaced, each change marked "prompt 07c". The launch itself is 07b's,
unchanged. 07c section 6 takes no new reference.

Plan ``k0`` (Gate Y0, slug ``k0``), stage by stage, each stage after the one before, never more than six computing
processes:
1. ``k0_run_parent``: 06k's 100 K0 units (docs/levin-phase-floor/06l/out/k0/units.json, in the tree h) run by run_k0.py in
   the tree h with the parent's module installed (variant ``parent``: state/variants/levin_quadrature_parent.py, git show
   cff4237f:..., 8956c7b6..., byte-identical to 07b's census module), the diagnostics on, six workers, into
   state/k0/parent (stop_on_fail);
2. ``k0_compare_parent``: compare_07c.py ``whole`` against 07b's census into out/k0/compare_y0b.json (Y0's second clause);
3. ``k0_run_h``: the same 100 units at h (h's own module, d141a80b..., code 67b5af74's), six workers, into state/k0/h:
   the census's own unit timings at h for its cost projection, and the unit the third clause chooses;
4. ``k0_compare_h``: compare_07c.py ``calls`` against 07b's census into out/k0/compare_k0_h_calls.json (descriptive: Y1's
   classing on those units, before the census);
5. ``y0_select``: select_y0_units_07c.py on state/k0/h: the units of the third and fourth clauses, by the rule in its
   docstring (state/y0c3_units.json, state/y0c4_units.json);
6. ``y0c3_run``: Y0's third clause, the two units (one where the fix acts, h-1e-8-0-33929, fixed by name; one where it
   does not, chosen from the K0 units at h) run at h with the instruments on and, at the same time in fresh workers, off,
   into state/y0c3/on and state/y0c3/off (at most four workers);
7. ``y0c3_compare``: compare_07c.py ``instr`` on the two into out/y0c3/compare_instr.json;
8. ``y0c4_run``: Y0's fourth clause, the unit where the fix acts run at h twice, in two fresh workers at once, into
   state/y0c4/run1 and state/y0c4/run2;
9. ``y0c4_compare``: compare_07c.py ``det`` on the two into out/y0c4/compare_det.json.

(07b's text follows, unchanged; its plan is replaced by the plan above.)

levin-phase-floor prompt 07b section 6: write Gate U0's plan and launch 06j's driver run_06j.py (07a's copy, unchanged)
on it as one registered, detached run (campaign levin-phase-floor, prompt 07b, slug k0). Copied from 07a's census
launch_07a.py (a record, not edited), with its plan replaced, each change marked "prompt 07b". The launch itself is 07a's,
unchanged. 07a's plan ``references`` is not offered (07b section 6 takes no new reference).

Plan ``k0`` (Gate U0, slug ``k0``), stage by stage, each stage after the one before, never more than six computing
processes:
1. ``k0_run_parent``: 06k's 100 K0 units (docs/levin-phase-floor/06l/out/k0/units.json, in the tree h) run by run_k0.py in
   the tree h with the parent's module installed (variant ``parent``: state/variants/levin_quadrature_parent.py, git show
   7b82a0cd:..., 4ea1948b..., byte-identical to 07a's census module), the diagnostics on, six workers, into
   state/k0/parent (stop_on_fail);
2. ``k0_compare_parent``: compare_07b.py ``whole`` against 07a's census into out/k0/compare_u0b.json (U0's second clause);
3. ``k0_run_h``: the same 100 units at h (h's own module, 8956c7b6..., code 5e19c4b6's), six workers, into state/k0/h:
   the census's own unit timings at h for its cost projection, and the unit the third clause chooses;
4. ``k0_compare_h``: compare_07b.py ``calls`` against 07a's census into out/k0/compare_k0_h_calls.json (descriptive: U1's
   classing on those units, before the census);
5. ``u0_select``: select_u0_units_07b.py on state/k0/h: the units of the third and fourth clauses, by the rule in its
   docstring (state/u0c3_units.json, state/u0c4_units.json);
6. ``u0c3_run``: U0's third clause, the two units (one where the fix acts, h-1e-8-3-14501, fixed by name; one where it
   does not, chosen from the K0 units at h) run at h with the instruments on and, at the same time in fresh workers, off,
   into state/u0c3/on and state/u0c3/off (at most four workers);
7. ``u0c3_compare``: compare_07b.py ``instr`` on the two into out/u0c3/compare_instr.json;
8. ``u0c4_run``: U0's fourth clause, the unit where the fix acts run at h twice, in two fresh workers at once, into
   state/u0c4/run1 and state/u0c4/run2;
9. ``u0c4_compare``: compare_07b.py ``det`` on the two into out/u0c4/compare_det.json.

(07a's text follows, unchanged; its plans are replaced by the plan above.)

levin-phase-floor prompt 07a section 6: write Gate W0's plan and launch 06j's driver run_06j.py (07's copy, unchanged) on
it as one registered, detached run (campaign levin-phase-floor, prompt 07a, slug k0). Copied from 07's census
launch_07.py (a record, not edited), with its plans replaced, each change marked "prompt 07a". The launch itself is 07's
(06m's, 06l's, 06k's), unchanged: ``runregistrykit.begin`` first (manifest, script run_06j.py), then
``nohup sh -c '<driver>; exit $?'`` in a new session, stdin from /dev/null, stdout and stderr into the run directory, the
sh pid recorded with ``Run.heartbeat(pid=...)``; the driver replaces it with its own.

Plan ``k0`` (Gate W0, slug ``k0``), stage by stage, each stage after the one before, never more than six computing
processes:
1. ``k0_run_parent``: 06k's 100 K0 units (docs/levin-phase-floor/06l/out/k0/units.json, in the tree h) run by run_k0.py in
   the tree h with the parent's module installed (variant ``parent``: state/variants/levin_quadrature_parent.py, git show
   dadd63a0:..., 4e5da371..., byte-identical to 07's census tree e182bc7a's), the diagnostics on, six workers, into
   state/k0/parent (stop_on_fail: if the run itself fails, nothing further runs);
2. ``k0_compare_parent``: compare_07a.py ``whole`` against 07's census into out/k0/compare_w0b.json (W0's second clause);
3. ``k0_run_h``: the same 100 units at h (h's own module, 4ea1948b..., code 1ec734d7's), six workers, into state/k0/h:
   the census's own unit timings at h for its cost projection, and the units the third clause chooses from;
4. ``k0_compare_h``: compare_07a.py ``calls`` against 07's census into out/k0/compare_k0_h_calls.json (descriptive: the
   classing of section 6's comparison on those units, before the census);
5. ``w0_select``: select_w0_units_07a.py on state/k0/h: the units of the third and fourth clauses, by the rule in its
   docstring (state/w0c3_units.json, state/w0c4_units.json);
6. ``w0c3_run``: W0's third clause, the two units (one with a window, one with a route change) run at h with the
   diagnostics on and, at the same time in fresh workers, off, into state/w0c3/on and state/w0c3/off (at most four
   workers);
7. ``w0c3_compare``: compare_07a.py ``instr`` on the two into out/w0c3/compare_instr.json;
8. ``w0c4_run``: W0's fourth clause, the window unit run at h twice, in two fresh workers at once, into state/w0c4/run1
   and state/w0c4/run2;
9. ``w0c4_compare``: compare_07a.py ``det`` on the two into out/w0c4/compare_det.json.

Plan ``references`` (the user's references at the W5 stop, state/ruling_w5.md item 2; slug ``references``), as 07's plan
``references`` (launch_07.py, the user's ruling at 07's stop 4): one stage, one reading at a time (each reading's tool runs
six worker processes), FCC r1 and r2 on each of the four calls of out/refs/inputs.json, QAWO r1 and r2 on those whose QAWO
readings project at 30 minutes or less (out/refs/refs_projection.json, its ``readings``), each call's readings in the
tool's own order, the calls cheapest first, each reading by 06g's one_reading.py (unchanged) in its own process,
PYTHONPATH the tree h then this directory, into out/refs/readings/<sid>-<impl>-r<res>.json; run_06j.py's run backstop
as 07's (report past 30 minutes, stop at a projected finish of 48 h).

Usage (from var/levin-phase-floor-07a/census/): python -B scripts/launch_07a.py k0|references
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import runregistrykit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import refs_common as RC  # noqa: E402
from prov import (A3V2_DIGEST, CHECKPOINT07_SHA256, H_SHA, H_TREE, LQ_SHA256_07AH, LQ_SHA256_07APARENT,  # noqa: E402
                  PARENT_VARIANT_07A, RUN07, sha256)
from prov import CHECKPOINT07A_SHA256, LQ_SHA256_07BH, LQ_SHA256_07BPARENT, PARENT_VARIANT_07B, RUN07A  # noqa: E402  prompt 07b
from prov import CHECKPOINT07B_SHA256, LQ_SHA256_07CH, LQ_SHA256_07CPARENT, PARENT_VARIANT_07C, RUN07B  # noqa: E402  prompt 07c
from prov import CHECKPOINT07C_SHA256, LQ_SHA256_07DH, LQ_SHA256_07DPARENT, PARENT_VARIANT_07D, RUN07C  # noqa: E402  prompt 07d
from prov import CHECKPOINT07D_SHA256, LQ_SHA256_08H, LQ_SHA256_08PARENT, QSI_SHA256_08H, QSI_SHA256_08PARENT, RUN07D  # noqa: E402  prompt 08

PYTHON = str(RC.PYTHON)
TREE = str(H_TREE)  # prompt 07a
SCRIPTS = str(HERE)
SCRIPT = HERE / "run_06j.py"
K0_UNITS = H_TREE / "docs" / "levin-phase-floor" / "06l" / "out" / "k0" / "units.json"  # prompt 07a: in the tree h


def py(script, *args):
    return [PYTHON, "-B", str(HERE / script), *[str(a) for a in args]]


def plan_k0_07a():  # prompt 07a (07b: not used; kept for the record)
    return {"label": "k0", "stages": [
        {"name": "k0_run_parent", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            {"name": "41_k0_run_parent", "pythonpath": TREE,
             "argv": py("run_k0.py", "parent", K0_UNITS, "state/k0/parent", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_parent", "max_parallel": 1, "jobs": [
            {"name": "51_k0_compare_parent_whole", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/parent/units.jsonl",
             "argv": py("compare_07a.py", "whole", "state/k0/parent", "out/k0/compare_w0b.json", "--processes", 6)}]},
        {"name": "k0_run_h", "max_parallel": 1, "jobs": [
            {"name": "61_k0_run_h", "pythonpath": TREE,
             "argv": py("run_k0.py", "tree", K0_UNITS, "state/k0/h", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_h", "max_parallel": 1, "jobs": [
            {"name": "71_k0_compare_h_calls", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("compare_07a.py", "calls", "state/k0/h", "out/k0/compare_k0_h_calls.json", "--processes", 6)}]},
        {"name": "w0_select", "max_parallel": 1, "jobs": [
            {"name": "75_w0_select", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("select_w0_units_07a.py", "state/k0/h")}]},
        {"name": "w0c3_run", "max_parallel": 2, "jobs": [
            {"name": "81_w0c3_on", "pythonpath": TREE, "requires": "state/w0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/w0c3_units.json", "state/w0c3/on", "--workers", 2, "--tree", "h")},
            {"name": "82_w0c3_off", "pythonpath": TREE, "requires": "state/w0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/w0c3_units.json", "state/w0c3/off", "--workers", 2, "--tree", "h",
                        "--no-instrument")}]},
        {"name": "w0c3_compare", "max_parallel": 1, "jobs": [
            {"name": "85_w0c3_compare_instr", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/w0c3/off/units.jsonl",
             "argv": py("compare_07a.py", "instr", "state/w0c3/on", "state/w0c3/off", "out/w0c3/compare_instr.json")}]},
        {"name": "w0c4_run", "max_parallel": 2, "jobs": [
            {"name": "91_w0c4_run1", "pythonpath": TREE, "requires": "state/w0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/w0c4_units.json", "state/w0c4/run1", "--workers", 1, "--tree", "h")},
            {"name": "92_w0c4_run2", "pythonpath": TREE, "requires": "state/w0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/w0c4_units.json", "state/w0c4/run2", "--workers", 1, "--tree", "h")}]},
        {"name": "w0c4_compare", "max_parallel": 1, "jobs": [
            {"name": "95_w0c4_compare_det", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/w0c4/run2/units.jsonl",
             "argv": py("compare_07a.py", "det", "state/w0c4/run1", "state/w0c4/run2", "out/w0c4/compare_det.json")}]},
    ]}


def plan_k0():  # prompt 07b
    return {"label": "k0", "stages": [
        {"name": "k0_run_parent", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            {"name": "41_k0_run_parent", "pythonpath": TREE,
             "argv": py("run_k0.py", "parent", K0_UNITS, "state/k0/parent", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_parent", "max_parallel": 1, "jobs": [
            {"name": "51_k0_compare_parent_whole", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/parent/units.jsonl",
             "argv": py("compare_07b.py", "whole", "state/k0/parent", "out/k0/compare_u0b.json", "--processes", 6)}]},
        {"name": "k0_run_h", "max_parallel": 1, "jobs": [
            {"name": "61_k0_run_h", "pythonpath": TREE,
             "argv": py("run_k0.py", "tree", K0_UNITS, "state/k0/h", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_h", "max_parallel": 1, "jobs": [
            {"name": "71_k0_compare_h_calls", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("compare_07b.py", "calls", "state/k0/h", "out/k0/compare_k0_h_calls.json", "--processes", 6)}]},
        {"name": "u0_select", "max_parallel": 1, "jobs": [
            {"name": "75_u0_select", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("select_u0_units_07b.py", "state/k0/h")}]},
        {"name": "u0c3_run", "max_parallel": 2, "jobs": [
            {"name": "81_u0c3_on", "pythonpath": TREE, "requires": "state/u0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/u0c3_units.json", "state/u0c3/on", "--workers", 2, "--tree", "h")},
            {"name": "82_u0c3_off", "pythonpath": TREE, "requires": "state/u0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/u0c3_units.json", "state/u0c3/off", "--workers", 2, "--tree", "h",
                        "--no-instrument")}]},
        {"name": "u0c3_compare", "max_parallel": 1, "jobs": [
            {"name": "85_u0c3_compare_instr", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/u0c3/off/units.jsonl",
             "argv": py("compare_07b.py", "instr", "state/u0c3/on", "state/u0c3/off", "out/u0c3/compare_instr.json")}]},
        {"name": "u0c4_run", "max_parallel": 2, "jobs": [
            {"name": "91_u0c4_run1", "pythonpath": TREE, "requires": "state/u0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/u0c4_units.json", "state/u0c4/run1", "--workers", 1, "--tree", "h")},
            {"name": "92_u0c4_run2", "pythonpath": TREE, "requires": "state/u0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/u0c4_units.json", "state/u0c4/run2", "--workers", 1, "--tree", "h")}]},
        {"name": "u0c4_compare", "max_parallel": 1, "jobs": [
            {"name": "95_u0c4_compare_det", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/u0c4/run2/units.jsonl",
             "argv": py("compare_07b.py", "det", "state/u0c4/run1", "state/u0c4/run2", "out/u0c4/compare_det.json")}]},
    ]}


def plan_k0_07c():  # prompt 07c
    return {"label": "k0", "stages": [
        {"name": "k0_run_parent", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            {"name": "41_k0_run_parent", "pythonpath": TREE,
             "argv": py("run_k0.py", "parent", K0_UNITS, "state/k0/parent", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_parent", "max_parallel": 1, "jobs": [
            {"name": "51_k0_compare_parent_whole", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/parent/units.jsonl",
             "argv": py("compare_07c.py", "whole", "state/k0/parent", "out/k0/compare_y0b.json", "--processes", 6)}]},
        {"name": "k0_run_h", "max_parallel": 1, "jobs": [
            {"name": "61_k0_run_h", "pythonpath": TREE,
             "argv": py("run_k0.py", "tree", K0_UNITS, "state/k0/h", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_h", "max_parallel": 1, "jobs": [
            {"name": "71_k0_compare_h_calls", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("compare_07c.py", "calls", "state/k0/h", "out/k0/compare_k0_h_calls.json", "--processes", 6)}]},
        {"name": "y0_select", "max_parallel": 1, "jobs": [
            {"name": "75_y0_select", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("select_y0_units_07c.py", "state/k0/h")}]},
        {"name": "y0c3_run", "max_parallel": 2, "jobs": [
            {"name": "81_y0c3_on", "pythonpath": TREE, "requires": "state/y0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/y0c3_units.json", "state/y0c3/on", "--workers", 2, "--tree", "h")},
            {"name": "82_y0c3_off", "pythonpath": TREE, "requires": "state/y0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/y0c3_units.json", "state/y0c3/off", "--workers", 2, "--tree", "h",
                        "--no-instrument")}]},
        {"name": "y0c3_compare", "max_parallel": 1, "jobs": [
            {"name": "85_y0c3_compare_instr", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/y0c3/off/units.jsonl",
             "argv": py("compare_07c.py", "instr", "state/y0c3/on", "state/y0c3/off", "out/y0c3/compare_instr.json")}]},
        {"name": "y0c4_run", "max_parallel": 2, "jobs": [
            {"name": "91_y0c4_run1", "pythonpath": TREE, "requires": "state/y0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/y0c4_units.json", "state/y0c4/run1", "--workers", 1, "--tree", "h")},
            {"name": "92_y0c4_run2", "pythonpath": TREE, "requires": "state/y0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/y0c4_units.json", "state/y0c4/run2", "--workers", 1, "--tree", "h")}]},
        {"name": "y0c4_compare", "max_parallel": 1, "jobs": [
            {"name": "95_y0c4_compare_det", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/y0c4/run2/units.jsonl",
             "argv": py("compare_07c.py", "det", "state/y0c4/run1", "state/y0c4/run2", "out/y0c4/compare_det.json")}]},
    ]}


def plan_k0_07d():  # prompt 07d
    return {"label": "k0", "stages": [
        {"name": "k0_run_parent", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            {"name": "41_k0_run_parent", "pythonpath": TREE,
             "argv": py("run_k0.py", "parent", K0_UNITS, "state/k0/parent", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_parent", "max_parallel": 1, "jobs": [
            {"name": "51_k0_compare_parent_whole", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/parent/units.jsonl",
             "argv": py("compare_07d.py", "whole", "state/k0/parent", "out/k0/compare_z0b.json", "--processes", 6)}]},
        {"name": "k0_run_h", "max_parallel": 1, "jobs": [
            {"name": "61_k0_run_h", "pythonpath": TREE,
             "argv": py("run_k0.py", "tree", K0_UNITS, "state/k0/h", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_h", "max_parallel": 1, "jobs": [
            {"name": "71_k0_compare_h_calls", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("compare_07d.py", "calls", "state/k0/h", "out/k0/compare_k0_h_calls.json", "--processes", 6)}]},
        {"name": "z0_select", "max_parallel": 1, "jobs": [
            {"name": "75_z0_select", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("select_z0_units_07d.py", "state/k0/h")}]},
        {"name": "z0c3_run", "max_parallel": 2, "jobs": [
            {"name": "81_z0c3_on", "pythonpath": TREE, "requires": "state/z0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/z0c3_units.json", "state/z0c3/on", "--workers", 2, "--tree", "h")},
            {"name": "82_z0c3_off", "pythonpath": TREE, "requires": "state/z0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/z0c3_units.json", "state/z0c3/off", "--workers", 2, "--tree", "h",
                        "--no-instrument")}]},
        {"name": "z0c3_compare", "max_parallel": 1, "jobs": [
            {"name": "85_z0c3_compare_instr", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/z0c3/off/units.jsonl",
             "argv": py("compare_07d.py", "instr", "state/z0c3/on", "state/z0c3/off", "out/z0c3/compare_instr.json")}]},
        {"name": "z0c4_run", "max_parallel": 2, "jobs": [
            {"name": "91_z0c4_run1", "pythonpath": TREE, "requires": "state/z0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/z0c4_units.json", "state/z0c4/run1", "--workers", 1, "--tree", "h")},
            {"name": "92_z0c4_run2", "pythonpath": TREE, "requires": "state/z0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/z0c4_units.json", "state/z0c4/run2", "--workers", 1, "--tree", "h")}]},
        {"name": "z0c4_compare", "max_parallel": 1, "jobs": [
            {"name": "95_z0c4_compare_det", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/z0c4/run2/units.jsonl",
             "argv": py("compare_07d.py", "det", "state/z0c4/run1", "state/z0c4/run2", "out/z0c4/compare_det.json")}]},
    ]}


def plan_k0_08():  # prompt 08
    return {"label": "k0", "stages": [
        {"name": "k0_run_parent", "max_parallel": 1, "stop_on_fail": True, "jobs": [
            {"name": "41_k0_run_parent", "pythonpath": TREE,
             "argv": py("run_k0.py", "parent", K0_UNITS, "state/k0/parent", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_parent", "max_parallel": 1, "jobs": [
            {"name": "51_k0_compare_parent_whole", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/parent/units.jsonl",
             "argv": py("compare_08.py", "whole", "state/k0/parent", "out/k0/compare_x0b.json", "--processes", 6)}]},
        {"name": "k0_run_h", "max_parallel": 1, "jobs": [
            {"name": "61_k0_run_h", "pythonpath": TREE,
             "argv": py("run_k0.py", "tree", K0_UNITS, "state/k0/h", "--workers", 6, "--tree", "h")}]},
        {"name": "k0_compare_h", "max_parallel": 1, "jobs": [
            {"name": "71_k0_compare_h_calls", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("compare_08.py", "calls", "state/k0/h", "out/k0/compare_k0_h_calls.json", "--processes", 6)}]},
        {"name": "x0_select", "max_parallel": 1, "jobs": [
            {"name": "75_x0_select", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/k0/h/units.jsonl",
             "argv": py("select_x0_units_08.py", "state/k0/h")}]},
        {"name": "x0c3_run", "max_parallel": 2, "jobs": [
            {"name": "81_x0c3_on", "pythonpath": TREE, "requires": "state/x0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/x0c3_units.json", "state/x0c3/on", "--workers", 2, "--tree", "h")},
            {"name": "82_x0c3_off", "pythonpath": TREE, "requires": "state/x0c3_units.json",
             "argv": py("run_k0.py", "tree", "state/x0c3_units.json", "state/x0c3/off", "--workers", 2, "--tree", "h",
                        "--no-instrument")}]},
        {"name": "x0c3_compare", "max_parallel": 1, "jobs": [
            {"name": "85_x0c3_compare_instr", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/x0c3/off/units.jsonl",
             "argv": py("compare_08.py", "instr", "state/x0c3/on", "state/x0c3/off", "out/x0c3/compare_instr.json")}]},
        {"name": "x0c4_run", "max_parallel": 2, "jobs": [
            {"name": "91_x0c4_run1", "pythonpath": TREE, "requires": "state/x0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/x0c4_units.json", "state/x0c4/run1", "--workers", 1, "--tree", "h")},
            {"name": "92_x0c4_run2", "pythonpath": TREE, "requires": "state/x0c4_units.json",
             "argv": py("run_k0.py", "tree", "state/x0c4_units.json", "state/x0c4/run2", "--workers", 1, "--tree", "h")}]},
        {"name": "x0c4_compare", "max_parallel": 1, "jobs": [
            {"name": "95_x0c4_compare_det", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": "state/x0c4/run2/units.jsonl",
             "argv": py("compare_08.py", "det", "state/x0c4/run1", "state/x0c4/run2", "out/x0c4/compare_det.json")}]},
    ]}


BACKSTOP_S = 172800.0  # prompt 07a: as 07's references run


def plan_references():  # prompt 07a: the user's references (state/ruling_w5.md item 2)
    inputs = json.loads((ROOT / "out" / "refs" / "inputs.json").read_text())["inputs"]
    proj = json.loads((ROOT / "out" / "refs" / "refs_projection.json").read_text())["calls"]
    if set(inputs) != set(proj) or len(inputs) != 4:
        raise SystemExit("the inputs and the projection do not name the same four calls")
    cost = {s: sum(proj[s]["projection"][f"{i}_r{r}"]["with_margin_s"] for i, r in proj[s]["readings"]) for s in proj}
    (ROOT / "out" / "refs" / "readings").mkdir(parents=True, exist_ok=True)
    jobs = []
    for sid in sorted(proj, key=lambda s: (cost[s], s)):
        e = inputs[sid]
        for impl, res in proj[sid]["readings"]:
            jobs.append({"name": f"{sid}-{impl}-r{res}", "pythonpath": f"{TREE}:{SCRIPTS}", "requires": e["path"],
                         "projected_s": proj[sid]["projection"][f"{impl}_r{res}"]["with_margin_s"],
                         "argv": py("one_reading.py", e["path"], impl, res, f"out/refs/readings/{sid}-{impl}-r{res}.json",
                                    "--sid", sid, "--unit", e["unit"], "--index", e["index"], "--rtol", e["rtol"],
                                    "--workers", 6)})
    return {"label": "references", "backstop_s": BACKSTOP_S, "check_after_s": 1800.0,
            "stages": [{"name": "readings", "max_parallel": 1, "jobs": jobs}]}


PURPOSES = {  # prompt 07a
    "k0": ("levin-phase-floor prompt 07a section 6 on the Mac Studio (mps026298; Python 3.13.16): Gate W0's second, third "
           f"and fourth clauses. (2) In the worktree {TREE} (h, at Part C's dispatch SHA {H_SHA[:8]}, code 1ec734d7's) with "
           f"the parent's AdaptiveLevin/levin_quadrature.py installed in place of h's by variant_loader (git show dadd63a0, "
           f"sha256 {LQ_SHA256_07APARENT[:8]}, byte-identical to 07's census tree e182bc7a's; {PARENT_VARIANT_07A}): 06k's "
           f"100 K0 census units (docs/levin-phase-floor/06l/out/k0/units.json, sha256 {sha256(K0_UNITS)[:8]}) re-run with "
           "07's census harness as changed for 07a, then each unit compared bit for bit with 07's census "
           f"({RUN07.name}, checkpoint {CHECKPOINT07_SHA256[:8]}) with 07a's new keys set aside. Then the same 100 units "
           f"at h (levin_quadrature.py {LQ_SHA256_07AH[:8]}) for the census's cost projection, compared call by call with "
           "07's; (3) one unit with a window (z12's row, h-1e-8-1-2174) and one with a route change (chosen from the K0 "
           "units at h by select_w0_units_07a.py's rule) run at h with section 6's diagnostics on and off, compared bit "
           "for bit; and (4) the window unit run twice at h in two fresh workers and compared bit for bit. Every unit "
           f"reads 06's certified scratch copy of A3 v2 read-only (fingerprint {A3V2_DIGEST[:8]}) on a stand-in "
           "ShardedPool, 300 s per unit. No census. At most six computing processes; Ray-free, no lock, no store built, "
           "nothing written in a tree"),
}
PURPOSES["references"] = (  # prompt 07a
    "levin-phase-floor prompt 07a section 6 on the Mac Studio (mps026298; Python 3.13.16): the user's references at the W5 "
    "stop (state/ruling_w5.md: 'Yes, W5 gated only, and take references for both calls'), by 07's V4 method: "
    "tools/filon_reference.py's readings (d37e633b, as 07's) of rows 3-678 and 1-34599, group calls 2 (G+q-r) and 3 (G-q+r), "
    "captured at h and checked bit for bit against 07a's census and, with the parent's module, against 07's "
    "(out/refs/check_captures_h.json, out/refs/check_captures_07.json; one integrand per row and index, the same at both "
    "rtols, out/refs/integrands.json); FCC r1 and r2 on all four, QAWO r1 and r2 where projected at 30 minutes or less "
    "(out/refs/refs_projection.json, 737 s in all with margin); one reading at a time, six worker processes each, one "
    "process per reading (06g's one_reading.py); stopped only at a projected finish of 48 h. Ray-free, no store opened, "
    "nothing written in a tree")
PURPOSES = {  # prompt 07b
    "k0": ("levin-phase-floor prompt 07b section 6 on the Mac Studio (mps026298; Python 3.13.16): Gate U0's second, third "
           f"and fourth clauses. (2) In the worktree {TREE} (h, at Part C's dispatch SHA {H_SHA[:8]}, code 5e19c4b6's) with "
           f"the parent's AdaptiveLevin/levin_quadrature.py installed in place of h's by variant_loader (git show 7b82a0cd, "
           f"sha256 {LQ_SHA256_07BPARENT[:8]}, byte-identical to 07a's census module; {PARENT_VARIANT_07B}): 06k's "
           f"100 K0 census units (docs/levin-phase-floor/06l/out/k0/units.json, sha256 {sha256(K0_UNITS)[:8]}) re-run with "
           "07a's census harness as changed for 07b, then each unit compared bit for bit with 07a's census "
           f"({RUN07A.name}, checkpoint {CHECKPOINT07A_SHA256[:8]}) with 07b's new keys set aside. Then the same 100 units "
           f"at h (levin_quadrature.py {LQ_SHA256_07BH[:8]}) for the census's cost projection, compared call by call with "
           "07a's; (3) one unit where the fix acts (h-1e-8-3-14501, fixed by name) and one where it does not (chosen from "
           "the K0 units at h by select_u0_units_07b.py's rule) run at h with the instruments on and off, compared bit for "
           "bit; and (4) the first unit run twice at h in two fresh workers and compared bit for bit. Every unit reads 06's "
           f"certified scratch copy of A3 v2 read-only (fingerprint {A3V2_DIGEST[:8]}) on a stand-in ShardedPool, 300 s per "
           "unit. No census. At most six computing processes; Ray-free, no lock, no store built, nothing written in a tree"),
}
SCOPES = {  # prompt 07a
    "k0": ("docs/levin-phase-floor/06l/out/k0/units.json (100 units, in the tree h, read only), state/w0c3_units.json (2 "
           "units) and state/w0c4_units.json (1 unit), the last two written by the run's stage 5; outputs under "
           "var/levin-phase-floor-07a/census/: state/k0/parent, state/k0/h, state/w0c3/on, state/w0c3/off, state/w0c4/run1, "
           "state/w0c4/run2, out/k0/, out/w0c3/, out/w0c4/, out/cmd/k0"),
}

SCOPES["references"] = ("4 captured calls (out/refs/inputs.json), up to 16 readings; outputs out/refs/readings/, "  # prompt 07a
                         "out/cmd/references")
SCOPES = {  # prompt 07b
    "k0": ("docs/levin-phase-floor/06l/out/k0/units.json (100 units, in the tree h, read only), state/u0c3_units.json (2 "
           "units) and state/u0c4_units.json (1 unit), the last two written by the run's stage 5; outputs under "
           "var/levin-phase-floor-07b/census/: state/k0/parent, state/k0/h, state/u0c3/on, state/u0c3/off, state/u0c4/run1, "
           "state/u0c4/run2, out/k0/, out/u0c3/, out/u0c4/, out/cmd/k0"),
}
PURPOSES = {  # prompt 07c
    "k0": ("levin-phase-floor prompt 07c section 6 on the Mac Studio (mps026298; Python 3.13.16): Gate Y0's second, third "
           f"and fourth clauses. (2) In the worktree {TREE} (h, at Part C's dispatch SHA {H_SHA[:8]}, code 67b5af74's) with "
           f"the parent's AdaptiveLevin/levin_quadrature.py installed in place of h's by variant_loader (git show cff4237f, "
           f"sha256 {LQ_SHA256_07CPARENT[:8]}, byte-identical to 07b's census module; {PARENT_VARIANT_07C}): 06k's "
           f"100 K0 census units (docs/levin-phase-floor/06l/out/k0/units.json, sha256 {sha256(K0_UNITS)[:8]}) re-run with "
           "07b's census harness as changed for 07c, then each unit compared bit for bit with 07b's census "
           f"({RUN07B.name}, checkpoint {CHECKPOINT07B_SHA256[:8]}) with 07c's new keys set aside. Then the same 100 units "
           f"at h (levin_quadrature.py {LQ_SHA256_07CH[:8]}) for the census's cost projection, compared call by call with "
           "07b's; (3) one unit where the fix acts (h-1e-8-0-33929, fixed by name) and one where it does not (chosen from "
           "the K0 units at h by select_y0_units_07c.py's rule) run at h with the instruments on and off, compared bit for "
           "bit; and (4) the first unit run twice at h in two fresh workers and compared bit for bit. Every unit reads 06's "
           f"certified scratch copy of A3 v2 read-only (fingerprint {A3V2_DIGEST[:8]}) on a stand-in ShardedPool, 300 s per "
           "unit. No census. At most six computing processes; Ray-free, no lock, no store built, nothing written in a tree"),
}
SCOPES = {  # prompt 07c
    "k0": ("docs/levin-phase-floor/06l/out/k0/units.json (100 units, in the tree h, read only), state/y0c3_units.json (2 "
           "units) and state/y0c4_units.json (1 unit), the last two written by the run's stage 5; outputs under "
           "var/levin-phase-floor-07c/census/: state/k0/parent, state/k0/h, state/y0c3/on, state/y0c3/off, state/y0c4/run1, "
           "state/y0c4/run2, out/k0/, out/y0c3/, out/y0c4/, out/cmd/k0"),
}
PURPOSES = {  # prompt 07d
    "k0": ("levin-phase-floor prompt 07d section 6 (Part C, the census agent) on the Mac Studio (mps026298; Python 3.13.16): "
           f"Gate Z0's second, third and fourth clauses. (2) In the worktree {TREE} (h, at Part C's dispatch SHA {H_SHA[:8]}, "
           f"code 2e6fee05's, variant V93T10) with the parent's AdaptiveLevin/levin_quadrature.py installed in place of h's by "
           f"variant_loader (git show ca1d8cfa, sha256 {LQ_SHA256_07DPARENT[:8]}, byte-identical to 07c's census module; "
           f"{PARENT_VARIANT_07D}): 06k's 100 K0 census units (docs/levin-phase-floor/06l/out/k0/units.json, sha256 "
           f"{sha256(K0_UNITS)[:8]}) re-run with 07c's census harness as changed for 07d, then each unit compared bit for "
           f"bit with 07c's census ({RUN07C.name}, checkpoint {CHECKPOINT07C_SHA256[:8]}) with 07d's four new count keys "
           f"set aside. Then the same 100 units at h (levin_quadrature.py {LQ_SHA256_07DH[:8]}) for the census's cost "
           "projection, compared call by call with 07c's; (3) one unit where the change acts (h-1e-7-0-12851, fixed by "
           "name) and one where it does not (chosen from the K0 units at h by select_z0_units_07d.py's rule) run at h with "
           "the instruments on and off, compared bit for bit; and (4) the first unit run twice at h in two fresh workers "
           "and compared bit for bit. Every unit reads 06's certified scratch copy of A3 v2 read-only (fingerprint "
           f"{A3V2_DIGEST[:8]}) on a stand-in ShardedPool, 300 s per unit. No census. At most six computing processes; "
           "Ray-free, no lock, no store built, nothing written in a tree"),
}
SCOPES = {  # prompt 07d
    "k0": ("docs/levin-phase-floor/06l/out/k0/units.json (100 units, in the tree h, read only), state/z0c3_units.json (2 "
           "units) and state/z0c4_units.json (1 unit), the last two written by the run's stage 5; outputs under "
           "var/levin-phase-floor-07d/census/: state/k0/parent, state/k0/h, state/z0c3/on, state/z0c3/off, state/z0c4/run1, "
           "state/z0c4/run2, out/k0/, out/z0c3/, out/z0c4/, out/cmd/k0"),
}
PURPOSES = {  # prompt 08
    "k0": ("levin-phase-floor prompt 08 section 6 (Part C, the census agent) on the Mac Studio (mps026298; Python 3.13.16): "
           f"Gate X0's second, third and fourth clauses and the projection's input. (2) In the worktree {TREE} (h, at Part "
           f"C's dispatch SHA {H_SHA[:8]}, code 51ed6f69's, variant VKDH5) with the parent's two modules installed in place "
           f"of h's by variant_loader (git show d4056584: AdaptiveLevin/levin_quadrature.py sha256 {LQ_SHA256_08PARENT[:8]}, "
           f"byte-identical to 07d's census module, and ComputeTargets/QuadSourceIntegral.py sha256 {QSI_SHA256_08PARENT[:8]}, "
           f"byte-identical to 07d's census tree's): 06k's 100 K0 census units (docs/levin-phase-floor/06l/out/k0/units.json, "
           f"sha256 {sha256(K0_UNITS)[:8]}) re-run with 07d's census harness as changed for 08, then each unit compared bit "
           f"for bit with 07d's census ({RUN07D.name}, checkpoint {CHECKPOINT07D_SHA256[:8]}) with 08's new keys set aside. "
           f"Then the same 100 units at h (levin_quadrature.py {LQ_SHA256_08H[:8]}, QuadSourceIntegral.py "
           f"{QSI_SHA256_08H[:8]}) with X10's knot-list check on, for the census's cost projection, compared call by call "
           "with 07d's; (3) one unit where the fix acts (h-1e-8-0-33853, fixed by name) and one where it does not (chosen "
           "from the K0 units at h by state/x0c3_rule.md, written before this run) run at h with the instruments on and "
           "off, compared bit for bit; and (4) the first unit run twice at h in two fresh workers and compared bit for bit. "
           "Every unit reads 06's certified scratch copy of A3 v2 read-only (fingerprint "
           f"{A3V2_DIGEST[:8]}) on a stand-in ShardedPool, 300 s per unit. No census. At most six computing processes; "
           "Ray-free, no lock, no store built, nothing written in a tree"),
}
SCOPES = {  # prompt 08
    "k0": ("docs/levin-phase-floor/06l/out/k0/units.json (100 units, in the tree h, read only), state/x0c3_units.json (2 "
           "units) and state/x0c4_units.json (1 unit), the last two written by the run's stage 5; outputs under "
           "var/levin-phase-floor-08/census/: state/k0/parent, state/k0/h, state/x0c3/on, state/x0c3/off, state/x0c4/run1, "
           "state/x0c4/run2, out/k0/, out/x0c3/, out/x0c4/, out/cmd/k0"),
}
HEARTBEAT_MEANS = ("Refreshed by the launcher once with the sh pid, by the driver at start with its own pid, at each "
                   "command's start and end, and every 60 s by a thread of the driver while its process lives.")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else None
    if label not in PURPOSES:
        raise SystemExit(f"usage: launch_08.py {'|'.join(PURPOSES)}")  # prompt 08
    plan = {"k0": plan_k0_08}[label]()  # prompt 08: 08's plan  # prompt 07a; prompt 07b: k0 only; prompt 07c: 07c's plan; prompt 07d: 07d's
    plan_p = ROOT / "state" / f"plan_{label}.json"
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists; not overwritten")
    plan_p.write_text(json.dumps(plan, indent=1))
    n = sum(len(st["jobs"]) for st in plan["stages"])
    argv = [PYTHON, "-B", str(SCRIPT), "--run-dir", "<run dir>", "--plan", str(plan_p)]
    run = runregistrykit.begin(
        campaign="levin-phase-floor", prompt="08", slug=label, purpose=PURPOSES[label], argv=argv, cwd=str(ROOT),  # prompt 07b; prompt 07d: "07d"; prompt 08: "08"
        script=str(SCRIPT), unit="commands", expected_units=n, checkpoint=True, results=None, scope=SCOPES[label],
        heartbeat_means=HEARTBEAT_MEANS)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    stdout = open(run.stdout_path, "ab")
    stderr = open(run.stderr_path, "ab")
    command = " ".join(shlex.quote(a) for a in [PYTHON, "-B", str(SCRIPT), "--run-dir", run.path, "--plan", str(plan_p)]) + "; exit $?"
    child = subprocess.Popen(["nohup", "sh", "-c", command], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                             stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True)
    stdout.close()
    stderr.close()
    run.heartbeat(pid=child.pid, stage="launched (detached sh started)")
    print(f"run id      {run.id}")
    print(f"run dir     {run.path}")
    print(f"plan        {plan_p} ({n} commands)")
    print(f"sh pid      {child.pid}")
    print(f"command     {command}")
    print(f"launcher    pid {os.getpid()}, exiting without waiting")


if __name__ == "__main__":
    main()
    sys.exit(0)
