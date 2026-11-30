# levin-phase-floor 07d, refs7: references for seven census calls — log of the refs7 agent

**Subject:** the seven converged group calls whose values moved between 07c's census and 07d's census by more than the
sum of both codes' abserrs (the brief's table). Capture each at 07d's code, check it bit for bit against 07d's census, take
07d Part A's reference readings of it (split FCC r1/r2, QAWO r1/r2 where projected at 30 min or less), and score both codes.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7`
detached at `80804e75` (07d's code `2e6fee05`, `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`, `tools/filon_reference.py`
`d37e633b…`, the file 07d Part A recorded). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/refs7/`.
Started 2026-11-26T13:19:08Z (`state/started_utc.txt`); scored 13:46:31Z.
**Commit:** none (records committed by the orchestrator).

**Result: 07d UNDERSTATES ON FIVE OF THE SEVEN CALLS, ALL CONVERGED, ALL DECIDED.** On `h-1e-8-0-33853` #4,
`h-1e-8-0-12591` #5, `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3 and `h-1e-8-0-33699` #4, 07d's value is off the reference by
1.68–4.18 times its own abserr, while 07c's is within 0.11 of its abserr (four within 0.045). On the other two calls,
`h-1e-8-3-13905` #2 and #3 (one integrand: every reading equal digit for digit), 07c understates (3.79) and 07d is honest
(0.00092). Every call is decided: the spread is 1.5e-7 to 5.3e-6 of |v07c − v07d|, under the 0.1 required. 07d's change
made these five converged calls dishonest.

## What shipped

Records only; no production code changed, nothing written in the worktree.
- `scripts/`: 07d's census harness (`var/levin-phase-floor-07d/census/scripts/`) copied whole, byte for byte
  (`out/scripts_07d_census_sha256_{source,as_copied}.txt`, equal); 07d Part A's scripts used here copied unchanged into
  `scripts/from_07d_measurement/` (`out/scripts_07d_measurement_sha256_{source,as_copied}.txt`, equal); and refs7's own:
  - new: `extract_refs7.py` (the seven calls from both checkpoints), `check_capture_refs7.py` (an independent check of the
    captures), `hashes_refs7.sh` (the read-only inputs before and after), `score_refs7.py` (the readings' checks and the
    scores);
  - copied from Part A, changed only where marked "refs7", each diff in `out/diff_*_refs7.txt`: `x1_capture_refs7.py`,
    `leafref_refs7.py`, `refs_feats_refs7.py`, `refs_inputs_refs7.py`, `refs_projection_refs7.py`, `plan_refs_refs7.py`,
    `launch_refs7.py`;
  - copied from Part A unchanged: `one_reading_07d.py`, `run_07d.py`.
- `state/`: `selection_refs7.json`, the captures (`capture/C00`, `capture/C01`), `rows.json` (copied from 07d's census,
  `aa523d28…`), the readings' inputs (`refs/inputs/*.pkl`) and specs (`refs/specs/*.json`), `plan_refs.json`, purpose and scope.
- `out/`: `commands.log` and `cmd/` (records 01–11, and the run's 21 commands under `cmd/refs7/`),
  `census_calls_refs7.json`, `capture_refs7.json`, `capture_check_refs7.json`, `refs/inputs_r7.json`,
  `refs/refs_projection_refs7.json`, `refs/readings/` (21 files, 28 readings), `refs7_results.json`, **`scores.json`** and
  **`scores.md`**.
- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB) and `COPY_BACK.txt` (everything else under this directory,
  and the run directory's records), each file with SHA-256 and size.
- Registered run `levin-phase-floor-07d-refs7-20261126T132734`: `done`, 21/21 commands exit 0, 13:27:34Z–13:44:48Z (17 min
  14 s against 18 min projected).

## Predictions and verdicts

- **The premises: hold.** From both checkpoints (SHA-256 checked before reading; record 02, `out/census_calls_refs7.json`):
  all six units are `done` at both codes; all seven calls are converged at both; each call's `notify_label` and `x_span`
  (hex) are the same at 07c and 07d; each `group` is the brief's; each ratio |v07c − v07d| / (e07c + e07d), recomputed
  exactly, is the brief's to the digits given (2.2079, 2.2079, 2.1213, 1.4717, 1.3539, 1.1409, 1.0247).
- **Each capture checks: holds, 7 of 7** (record 03): at h, no variant, two census workers (one per `k_key`, as the census
  ran), 3 min 05 s. `float.hex` of value and abserr, `converged`, `num_regions`, `max_depth` and `notify_label` equal 07d's
  census record. `check_capture_refs7.py` (record 04b) re-reads each blob (SHA-256 checked) and finds the same, plus the
  captured `x_span` equal to the census's, the tool's route `B` for each, and Ray uninitialised.
- **Projection: 0.30 h ≤ 2 h, holds** (record 06b). Part A's model, unchanged and read from the same files: 28 readings
  (21 commands), job wall 2,726 s, longest reading 419 s; three at a time × 1.2 gives 1,090 s. No QAWO reading was dropped.
  The run took 17 min 14 s.
- **Every reading checks: holds, 28 of 28** (record 09, `score_refs7.py`). Run `done`, exit 0; all 21 commands exit 0; the
  tool's SHA-256 `d37e633b…` in every reading and on disk now; each input's SHA-256 equal to its capture's and to the file
  now; each split-FCC spec and `leafref_refs7.py` unchanged since; QAWO's sid, unit, index, route (B) and Ray (uninitialised)
  as planned; split FCC one piece spanning exactly the captured `x_span`, at split ratio 1.8 (0 split edges added: no
  segment's rate varies by more than 1.8), both resolutions; each QAWO `value_30` rounds to its `value_hex`.
- **The scores** (`out/scores.json`, `out/scores.md`; reference = fccsplit-r2; ratios exact `Fraction`s, shown rounded):

| call | group | reference (fccsplit-r2) | spread | spread / abs(dv) | decided | ratio 07c | ratio 07d | understates |
|---|---|---|---|---|---|---|---|---|
| `h-1e-8-3-13905` #2 | G+q-r | 1.01025815691426918614e-22 | 1.37e-35 | 3.75e-6 | yes | 3.785 | 0.000917 | 07c |
| `h-1e-8-3-13905` #3 | G-q+r | 1.01025815691426918614e-22 | 1.37e-35 | 3.75e-6 | yes | 3.785 | 0.000917 | 07c |
| `h-1e-8-0-33853` #4 | G-q-r | -7.20063992616839375951e-25 | 1.0e-37 | 3.79e-6 | yes | 0.000180 | 4.177 | **07d** |
| `h-1e-8-0-12591` #5 | G-q+r | -1.06488546335388906642e-23 | 1.14e-36 | 4.31e-6 | yes | 0.1054 | 2.872 | **07d** |
| `h-1e-8-3-37337` #1 | G+q+r | 8.32005438162387028429e-26 | 1.54e-38 | 5.33e-6 | yes | 0.000326 | 2.987 | **07d** |
| `h-1e-7-0-12977` #3 | G+q+r | -2.57199697275919672685e-24 | 1.76e-37 | 3.96e-7 | yes | 0.0000273 | 2.348 | **07d** |
| `h-1e-8-0-33699` #4 | G-q-r | 2.89105234639353169721e-26 | 1.21e-40 | 1.51e-7 | yes | 0.04486 | 1.676 | **07d** |

  In each case one code's value sits on the reference (within 0.034 |Δv|, four of the seven within 2e-4) and the other is off by
  essentially the whole |Δv|. The abserrs barely moved between the codes (e07c/e07d 0.67–1.40). Every call also meets
  Part A's own "scored" rule (spread ≤ min(e)/100; spread/min(e) is 3.9e-7 to 2.0e-5).
- **The readings agree.** Every call's four readings lie within 5.3e-6 |Δv| of one another (and within 2.0e-5 of min(e)).
  They pair by resolution, not by method: fccsplit-r1 and QAWO-r1 agree to 1.4e-7 |Δv| or better, and fccsplit-r2 and
  QAWO-r2 to 1.6e-7 |Δv| or better, on all seven. So the spread is the r1-to-r2 step, and both methods' r2 readings
  give the same answer. None disagrees.
- **#2 and #3 of `h-1e-8-3-13905`:** all four readings are equal digit for digit (30 digits), and the census values and
  abserrs are equal at both codes. I did not show the integrands identical (deviation 12); the readings are consistent with
  their being so.

## Deviations from the brief

1. **Part A's worktree (`-lpf07d-49ce964`) has been removed**, so `leafref_refs7.py`'s and `plan_refs_refs7.py`'s `TREE` is
   this worktree. Its `tools/filon_reference.py` is the same file (`d37e633b…`, checked by `leafref_refs7.py` itself, by
   records 01 and 10, and in every reading). **STRUCTURALLY REQUIRED.**
2. **The harness is 07d's census's, not Part A's.** Part A's scripts directory holds 07c's census worker (it captured at
   07c's code). A capture here must reproduce 07d's census, so `scripts/` is 07d's census harness byte for byte, with its
   `prov.py` (tree h = this worktree), and Part A's capture and reading scripts are added beside it. **IMPLEMENTATION CHOICE.**
3. **Renamed copies.** Part A's `launch_07d.py` and `score_07d.py` share names with different census files, and its
   `leafref_07d.py` and `plan_refs_07d.py` had to change (deviation 1); so each changed script is a `*_refs7.py` copy, changed
   only where marked "refs7", with its diff in `out/`. `refs_feats_refs7.py` imports `split_steep` from `leafref_refs7` (the
   function unchanged). **IMPLEMENTATION CHOICE.**
4. **The captures come from `out/capture_refs7.json`,** not a replay manifest (Part A captured through `replay_07d.py`'s
   manifest; there is no replay here). `refs_inputs_refs7.py` and `plan_refs_refs7.py` read each call's pickle, offset,
   length and SHA-256 from it, the SHA-256 checked on read as before. **IMPLEMENTATION CHOICE.**
5. **The run's backstop was 7,200 s** (the brief's 2 h), where Part A's was its start + 34.5 h less now. It did not fire.
   Everything else in the plan is Part A's. **IMPLEMENTATION CHOICE.**
6. **An independent capture check was added** (`check_capture_refs7.py`), beyond `x1_capture`'s own tuple: the `x_span` and
   the tool's route too. **IMPLEMENTATION CHOICE.**
7. **Scripts of the brief's list not run:** `make_capture.py` (06b's W2 capture-list writer; the selection here is
   `extract_refs7.py`'s), `check_captures.py` (the region-array check against a census; the brief's tuple and deviation 6's
   check are used instead), `refs_costA_07d.py` (Route A's cost; all seven are Route B, and its output was read from Part
   A), `run_refs.py` and `launch_refs.py` (06g's driver; Part A's refs run used `launch_07d.py` and `run_07d.py`), and Part
   A's `score_07d.py` (deviation 10). **IMPLEMENTATION CHOICE.**
8. **Three faults of my own scripts, each corrected before any output was used:**
   - `check_capture_refs7.py` v1 read value and abserr as floats; the capture records them as hex strings. It stopped
     (record 04, exit 1) before writing anything; v2 (record 04b) reads both forms.
   - `refs_projection_refs7.py` v1 had a comment inside its title call (a syntax error; record 06, exit 1, nothing
     written); v2 is record 06b.
   - `refs_inputs_refs7.py` had the same fault, found by an `ast` parse before it ran.
   **UNINTENDED DRIFT.**
9. **The capture was not registered:** it took 3 min 05 s, under the brief's ~10 minutes. **IMPLEMENTATION CHOICE.**
10. **The scorer is new (`score_refs7.py`), not Part A's `score_07d.py`.** Part A's scores codes over its own sets; its
    reference rule is kept exactly (fccsplit-r2, else fcc-r2; spread = max − min over every reading). Two differences:
    - **The readings are checked** (tool, input, call, route, Ray, `value_30` against `value_hex`). Part A's `my_refs` read
      the values without checking them; the coordinator asked for the checks.
    - **The spread is computed exactly** from the 30-digit strings (Decimal, 60 digits), and the "decided" test is made on
      it as a `Fraction`. Part A's `float(max − min)` (mpmath at 40 digits) is recorded beside it as `spread_partA_float`.
    **IMPLEMENTATION CHOICE.**
11. **No smoke readings were taken** before the launch (Part A took two, its deviation 17); the run's first commands served.
    **IMPLEMENTATION CHOICE.**
12. **#3 of `h-1e-8-3-13905` was read although its integrand may equal #2's.** The brief allowed skipping it only on a
    shown identity, which was not shown; it cost one extra fccsplit and two QAWO readings. **IMPLEMENTATION CHOICE.**

13. **The copy-back lists were written twice.** v1 (record 12) hashed `out/commands.log` before `rec.sh` appended that
    command's own record, so its line for the log was stale at once. v2 (record 12b) lists `out/commands.log` and its
    own record without SHA-256 or size, as volatile; v1's lists are kept in `state/superseded/`. **UNINTENDED DRIFT.**

## Verification performed

- **Before (record 01) and after (record 10), identical but for times:** the scratch copy checks against
  `docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256` (5 of 5 OK; `shasum` warns of one line not in its format,
  the file's last line, the text "scratch copy: identical to preflight", and exits 0); 07d's census checkpoint `529ed915…`
  and 07c's `33d94ce2…`; the module `90e2cd3a…` and the tool `d37e633b…`; the worktree at `80804e75` with
  `status --short --ignored` empty; the main checkout at `28ebaf07` on `handover-remedial`, clean.
- **Captures:** 7 of 7 bit for bit (records 03, 04b); Ray uninitialised in both capture workers and in the check.
- **Readings:** 28 of 28 check (record 09); Ray uninitialised in every QAWO reading.
- **Registry:** before the launch, 114 runs, all finished (record 08a); after, 115, all finished, refs7 `done` 21/21
  (record 11). One check after the launch, none during the run. No Ray process and no run process left after it.
- **Process limit:** three readings at a time with two workers each; nothing else of mine computed during the run.
- **Floats** compared by `float.hex`; scores in exact `Fraction`s.

## Observations not acted on

1. **07d's change makes five converged census calls dishonest** (ratios 1.68–4.18), each of which 07c gets right. Each 07d
   value moves by 2.5e-8 to 1.7e-7 relative while its abserr stays within a factor 1.5 of 07c's. This is the finding the
   brief asked to flag; it should become a §3 issue on 07d's board (the orchestrator's to open).
2. **07c understates on `h-1e-8-3-13905` #2/#3** (ratio 3.79), and 07d fixes it. So the seven split 2 for 07d, 5 against it.
3. **`h-1e-7-0-12977` #3's relative move is 1.73e-7, not about 3–4e-8.** The brief's "about 3–4e-8" holds for the six 1e-8
   calls (2.5e-8 to 3.7e-8); this one is at rtol 1e-7.
4. **The two resolutions differ by more than the two methods do:** fccsplit and QAWO agree at each resolution to about 1.5e-7
   |Δv|, while r1 and r2 differ by about 4e-6 |Δv| (about 1.3e-13 relative). The spread is dominated by resolution, not
   method.

## State handed on

- Run `levin-phase-floor-07d-refs7-20261126T132734`: `done`, exit 0, 21/21. No run of mine is live; no lock was taken; no Ray
  was started.
- The worktree is unchanged (`status --short --ignored` empty at record 12a, the last check before the lists); the main
  checkout is unchanged.
- `KEPT_ON_MAC_STUDIO.txt` lists the 11 pickles and `state/rows.json` (over 2 MB); `COPY_BACK.txt` lists the rest
  (record 12b), `out/commands.log` and record 12b's own file as volatile, without SHA-256.
