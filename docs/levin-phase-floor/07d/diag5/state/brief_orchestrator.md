# levin-phase-floor 07d, diag5: why 07d understates on five converged census calls — the orchestrator's brief

Written 2026-11-30 by the Mac Studio orchestrator of 07d Part C. The user's words, relayed by the laptop orchestrator,
verbatim: "Yes, please diagnose the five calls before the records commit".

You are a fresh-context measuring agent. You write records only, never production code. Read this whole brief before
running anything.

## 0. Where things are

- **Worktree (read only):** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`, detached at `80804e75`.
  Its code is `2e6fee05`, 07d's code: `AdaptiveLevin/levin_quadrature.py` SHA-256 `90e2cd3a…` (V93T10: CC₉₃ with the
  nested estimate |CC₁₈₅ − CC₉₃| and a noise term κ·s_own; the gate `CC_GATE_PHASE_VARIATION` moved from 6π to 10π).
- **07c's code** is the parent `ca1d8cfa`. Between `ca1d8cfa` and `2e6fee05` the only production file that differs is
  `AdaptiveLevin/levin_quadrature.py`. 07c's module is
  `git --no-optional-locks show ca1d8cfa:AdaptiveLevin/levin_quadrature.py`, SHA-256 `d141a80bf0484058a0d7f625926b2e283a4bb64114bc84ccfd81339a6f249be6`.
  Write it to `diag5/state/variants/` and load it with the variant loader 07d's records use
  (`var/levin-phase-floor-07d/measurement-a2/scripts/variant_loader.py`, `install(path, sha256)` before anything imports
  `AdaptiveLevin`). Check its SHA-256 before use.
- **Python:** `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B`, with `PYTHONPATH=<worktree>` (plus your
  scripts directories). Python 3.13.16.
- **Records root:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/` (call it `V`).

## 1. The calls

Five converged group calls where 07d's census value is off the reference by more than 07d's own abserr, and a control
where the reverse holds. From refs7 (`V/refs7/out/scores.json`, `scores.md`; reference = split FCC r2, decided):

| call (refs7 unit, group index) | census key | ratio 07c | ratio 07d | regions 07c → 07d |
|---|---|---|---|---|
| `h-1e-8-0-33853` #4 | `0-33853@1e-8` | 0.00018 | 4.177 | 41 → 16 |
| `h-1e-8-0-12591` #5 | `0-12591@1e-8` | 0.1054 | 2.872 | 124 → 52 |
| `h-1e-8-3-37337` #1 | `3-37337@1e-8` | 0.00033 | 2.987 | 87 → 55 |
| `h-1e-7-0-12977` #3 | `0-12977@1e-7` | 0.000027 | 2.348 | 189 → 132 |
| `h-1e-8-0-33699` #4 | `0-33699@1e-8` | 0.0449 | 1.676 | 24 → 15 |
| control `h-1e-8-3-13905` #2 | `3-13905@1e-8` | 3.785 | 0.00092 | 39 → 67 |

(`#3` of 13905 is the same integrand as `#2`, with every reading equal; diagnose `#2` only.) No call has a chase stop
at either code.

## 2. Inputs (all read only)

- **The captures:** `V/refs7/state/capture/C00`, `C01` (`inputs_C*.pkl`, `regions_C*.pkl`, `spec.json`, `emit.jsonl`),
  with `V/refs7/out/capture_refs7.json` and `capture_check_refs7.json`. Each reproduced 07d's census record bit for bit.
  Each capture's SHA-256 is of its blob at (`offset`, `length`) in the inputs pickle, not of the whole file. The refs7
  agent's `scripts/x1_capture_refs7.py` and `check_capture_refs7.py` show how a capture is loaded and replayed.
- **The call references:** `V/refs7/out/scores.json` (`ref` 30 digits as `value_30` pieces in
  `V/refs7/out/refs/readings/`), with the spread.
- **The census records:**
  - 07d: run `/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837/`
    (`checkpoint.jsonl` SHA-256 `529ed915…`), with my index `V/review/final/index07d.json` (byte offset, length and
    SHA-256 of each unit's line; each line's `data.pickle`, `pickle_offset`, `pickle_length` and
    `pickle_record_sha256` give its region arrays). `V/review/final/scripts/newly_unconverged.py` reads both censuses
    this way: copy its `unit()`.
  - 07c: run `…/var/runs/levin-phase-floor-07c-census-20261119T201419/` (`33d94ce2…`), with
    `var/levin-phase-floor-07c/review/final/index07c.json`.
- **07d Part A′'s machinery** (`V/measurement-a2/scripts/`, and its log `V/measurement-a2/log.md`):
  - `replay_a2.py`, with Part A's `replay_07d.py` helpers (`StopInstrument`, `leaf_records`, `load_capture`): the
    per-leaf records (span, depth, type, value, value_own, budget_err, total_err, own_err, abserr, phase_err,
    truncation, node error, delta1, delta2, r, trusted, …) and the I6 instrument (`made`, `checks`, `removed`);
  - `leaf_a2.py`: per leaf, V as the driver computes it, CC₄₇/CC₉₃/CC₁₈₅, each rule's Chebyshev coefficients, its
    standardChop cutoff and plateau, s_own, and the knots by kind (`production_edges`). **Caution:** it was written at
    07c's tree, where `force_direct=True` gives CC₄₇; at 07d's tree that solve gives CC₉₃. Check what you call.
  - `decl93_a2.py`: the declaration a V93-family module itself makes on a CC leaf;
  - `leafref_v4.py` with its rule `V/measurement-a2/state/refs_rule_leaf_v4.txt` (fixed; do not change the rule);
  - `variant_loader.py`, `run_leaves_a2.py`, `run_07d.py`, `launch_07d.py`.
- **The precedent for exactly this kind of dissection:** Part A′'s addendum item B, `V/measurement-a2/addendum/`
  (`scripts/dissect_b.py`, `quarter_b.py`, `check_b_region.py`, `ref48_add.py`; the rule `state/rule_ref48_add.md`
  §A.2, 48-point Gauss–Legendre at 512 and 1,024 panels a piece, 2,048 where the last doubling still moves; the result
  `out/dissect_b.md`). Read it first: it dissected a call that one variant made dishonest, region by region.

Copy every script you use into `diag5/scripts/` (byte for byte, SHA-256 recorded source and copy), and mark each change
you make "diag5", with its diff in `diag5/out/diff_*.txt`, as the refs7 agent did.

## 3. What to do

1. **Replays.** Replay each of the six calls from its capture, in-process, Ray-free:
   - **at 07d's code** (the worktree's module, which the census ran) with the leaf instrument on;
   - **at 07c's code** (07c's module through the variant loader), with the same instrument.

   Each replay must equal its own census record bit for bit, compared by `float.hex`: value, abserr, converged,
   num_regions, max_depth, and the returned regions' arrays where the census stored them; at 07d also the four counts
   (`num_cc_solves`, `num_cc_gate_route_changes`, `num_cc_noise_set`, `num_cc_resampled`). The 07c replay is compared
   with **07c's** census record. **An instrument must not change anything it observes:** wrap module attributes as
   pass-throughs, or use an instrumented copy of a module whose every non-instrument line is unchanged (show the diff).
   **A replay that does not reproduce is a stop** (§5).

2. **Per leaf, under each code,** for every returned leaf:
   - its span [a, b], its V/π as the driver computes it, its depth, its value;
   - its route (Levin or CC), and whether the gate changed it: for a 07d CC leaf, whether 6π ≤ V < 10π (07c's gate would
     have sent it to Levin). Tie this to `num_cc_gate_route_changes` (the count is per call; say how your per-leaf
     reading adds up to it, or why it cannot);
   - its declared error and **which term set it, read from the solve itself, not recomputed**:
     - for CC at 07d: the pair |CC₁₈₅ − CC₉₃|, the round-off floor, or κ·s_own; and for κ·s_own, whether standardChop
       found a plateau or the 8-coefficient fallback was used;
     - for CC at 07c: the pair |CC₄₇ − CC₂₄| or the floor;
     - for Levin: δ₁/(1 − r) (or the residual), the phase term, or truncation;

     If you recompute any term, check it equal by hex to the value the solve used;
   - the number of table knots strictly inside the leaf (`tools.filon_reference.production_edges`).

3. **Map 07d's leaves onto 07c's tree.** For each 07d leaf: the 07c leaves inside its span, how many, their depths, and
   whether 07c refined it further (finer), returned it as-is, or held it inside a coarser leaf. This needs only the two
   census records' region arrays; check it against the replays.

4. **Leaf references.**
   - Take v4 references (`leafref_v4.py`, rule unchanged) for 07d's leaves. Where v4 is unsettled or its verdict is
     undecided, use the 48-point rule of the addendum's `rule_ref48_add.md` §A.2.
   - **Which leaves:** at least those that together carry the gap between the call's true error (v07d − ref_call) and
     its declared error. Start with the leaves 07c refined further and 07d did not, and with any leaf whose declaration
     is far below its share of the call's error. If the projection allows it (§4), reference **every** returned 07d leaf
     of the five calls and of the control, since only then is the sum check complete. Referencing 07c's leaves too is
     your call where it sharpens the comparison.
   - **For each leaf referenced,** give its true error over its declared error, with the reference's own stated error
     (eps_ref), and a verdict by the v4 rule's item 6 (bounded, understates or undecided).
   - **The sum check.** Do the signed leaf errors, Σ(value − ref) over 07d's leaves, add up to the call's error,
     v07d − ref_call (from refs7), within the summed eps_ref and refs7's spread? Check first how the call's value is
     assembled from its leaves (an exact sum of leaf values, or not). If they do not add up, or you referenced only a
     subset, say so plainly and by how much.

5. **Classify each of the five calls.** Which of these explains it?
   - (a) a CC leaf on a route-changed span whose pair93 plus κ·s_own understates (knots, structure, an unresolved
     oscillation);
   - (b) a Levin leaf whose declaration understates;
   - (c) the stop's assembly: the node term, the converged test, or cancellation in the summed declaration;
   - (d) something else.

   More than one may apply; give the shares of the call's error. Then say what the five have in common, what the
   control does differently, and what that suggests for the fix. **Make no code change**, not even in a variant
   that you then run to test the suggestion.

**Say plainly where the evidence stops short of a conclusion.** An inference is labelled as one.

## 4. Projection first

Before any step projected to take more than 10 minutes, project its wall-clock (probe a few leaves, as
`measurement-a2/scripts/probe_v4_cost.py` and the addendum's `probe_cost_add.py` did) at ≤ 6 worker processes.
- **If the whole task is projected over 3 h wall, stop before launching and report** the projection and what you would
  drop to fit (§5).
- A step over 10 minutes runs as a **registered, detached run** `levin-phase-floor-07d-diag5-<UTC timestamp>` under
  `runregistrykit` (CLAUDE.md, "Long-running jobs"), as refs7's `launch_refs7.py` and `run_07d.py` did: manifest first,
  stdout and stderr in the run directory, pid recorded. Launch it, check once that it started, and wait for it with a
  background loop on `kill -0 <pid>`, never a pattern match and never a poll that re-reads output.

## 5. Stops

Stop, write what you have to `diag5/log.md`, and return to me (do not work around it) if:
- a replay does not reproduce its census record bit for bit;
- the whole task is projected over 3 h;
- a protected input's hash changes;
- you would need to write anywhere outside the paths in §6, change production code, or change a fixed rule.

I relay stops to the user. You cannot ask the user anything directly.

## 6. Rules

- **Writes:** only under `V/diag5/` and the registered run directory, if any. Nothing in the worktree, the main
  checkout's tracked files, `/tmp` or a scratchpad. Write 07c's module copy under `V/diag5/state/variants/`.
- **Git:** read only, and always with `--no-optional-locks`. No git command that writes, in any tree. Do not commit.
- **No Ray and no rehearsal lock.** Nothing here needs either. Never run `ray stop`.
- **Cores:** at most 6 worker processes at any time.
- **Protected and untouched:**
  - R29–R33's stores (`var/datastores/levin-phase-floor-07*-r*`);
  - 07a's–07d's census, K0 and references run directories;
  - A3 v2 and its scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`;
  - `var/levin-phase-floor-07/`, `-07a/`, `-07b/`, `-07c/`;
  - 07d's `measurement/`, `measurement-a2/`, `census/`, `rehearsal/`, `review/` and `refs7/` (including refs7's pickles).

  Hash the inputs you read before and after, as refs7's `hashes_refs7.sh` did, and record both.
- **Floats** are compared by `float.hex`; scoring uses exact `Fraction`s.
- **Nothing is copied to the laptop.**

## 7. What to leave

- `diag5/log.md`, laid out like `V/refs7/log.md`:
  - what shipped;
  - each step and its verdict;
  - **deviations from this brief, each classed `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or
    `UNINTENDED DRIFT`**;
  - the verification performed;
  - observations not acted on;
  - proposed issues.
- `diag5/out/`:
  - a per-call table (both codes: value, abserr, ratio, regions, depth, leaves Levin/CC, the four counts, error
    shares);
  - a leaf table per call (§3 items 2–4), as `.md` and `.json`;
  - `classification.md` (§3 item 5).
- `diag5/KEPT_ON_MAC_STUDIO.txt`: every pickle and every file over 2 MB, each with SHA-256 and size.
- `diag5/COPY_BACK.txt`: everything else under `diag5/` and the run directory's records, each with SHA-256 and size.
  No pickles. Mark a file still being appended to as volatile.

Return a report of at most 600 words: the stop if any; the per-call classification with the leaf numbers that carry it;
what is common; the sum check; the deviations; the two lists' SHA-256.
