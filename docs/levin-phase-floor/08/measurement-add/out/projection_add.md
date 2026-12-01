# levin-phase-floor 08, Part A″: the projection (prompt §9.2.4), written before any run

Written 2026-12-01T11:38Z by the measuring agent on the Mac Studio, before the knot pass and before any variant run.
**Rule (§9.2.4 and the brief): within 12 hours, continue; beyond 12 hours is a stop.**

## What runs

| run (slug) | what | plan | projected wall |
|---|---|---|---|
| `add-knots` | the knot pass: every one of Part A's 4,294 calls read by Part A's reader and by the extended reader, compared; six parts | `state/plan_add-knots.json` | 1.7 min (0.1 s a call + 30 s; the smoke read 25 calls in about 1 s after imports) |
| `add-replay` | VKD, VKDV, VKDH5, VKDH20, VKDH60 on the 4,294 calls, a stage a code, six parts each; VKD and VKDV first, stop on a call that does not reproduce Part A's record | `state/plan_add-replay.json` | **3.10 h** (37.1–37.2 min a stage) |
| scoring | tables A1–A4 and the leaf-level A2 from the records | — | minutes, unregistered only if below ten minutes (a smoke on a subset first) |

## How the replay is projected (`scripts/plan_add.py`)

Each job's projection is the sum of Part A's own walls (its replay records, `out/replays/<code>/`, the field `wall_s`)
over the calls of its part (sid j to part j % 6, as Part A), at the matching code: VKD's walls for VKD, VKDV's for VKDV
and each hybrid. The 1,760 analytic calls Part A's reader did not read are now given knots, and their cost under a
knot variant is not known: they are taken at **3×** their Part A wall (Part A's analytic calls with knots cost 1.061×
the tree's; 3× is a deliberate over-estimate). Every job is then multiplied by a **margin of 1.5**. A stage's wall is
its longest part; the run's is the sum over stages.

Part A's sums of walls (CPU seconds over the 4,294 calls): tree 3,854.7 s, VKD 7,365.4 s, VKDV 7,372.9 s (group 795 calls
6,376.5 s; analytic read 1,739 calls 514.3 s; analytic unread 1,760 calls 482.1 s). Part A's replay of seven codes (with
VCKR at 5.8× the tree's group wall) took 2 h 54 min of wall in one registered run.

**Projected: 3.10 h for the replay, about 3.2 h in all. Within 12 hours: continue.**

The plan's backstop is 12 h (`backstop_s`), divisor 6 (`run_add.py`, Part A's driver): the run stops itself if its
projected finish passes 12 h.
