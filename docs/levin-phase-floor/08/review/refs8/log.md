# levin-phase-floor 08, Part C review, refs8: references for the calls moved past the sum — log of the refs8 agent

**Subject:** the orchestrator's step 5 (the user's word at stop 3: *"Yes, please go ahead with your proposed six steps"*):
references, by 07d refs7's method, for the census calls whose values moved past the sum of the two codes' abserrs
between 07d's census and 08's. Capture each at 08's code with 08's census harness, check it bit for bit against 08's
census, project the readings, and stop before any reading (the brief's planned stop).
**Commit:** none (records committed by the orchestrator).
**Status: DONE.** Captured and checked, projected (the planned stop), read on the coordinator's word, scored.

Run on the Mac Studio (mps026298), Python 3.13.16, from the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`
detached at `2fe8c438` (code `51ed6f69`, VKDH5; `AdaptiveLevin/levin_quadrature.py` `b472367d…`,
`ComputeTargets/QuadSourceIntegral.py` `9bf305e2…`, `tools/filon_reference.py` `d37e633b…`). Records:
`/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/`. Started 2026-12-04T09:59:48Z
(`state/started_utc.txt`); at the stop 10:29Z.

**Result: 07d's census UNDERSTATES ON ALL 55 CALLS; 08's is honest on all 55. Every call decided, every reading
checks.** On each of the 55 calls moved past the sum, 07d's value is off the reference by 1.68–22.4 times its own
abserr (median 3.08), while 08's is within 0.0030 of its abserr (median 1.1e-4). Every call is decided by refs7's
rule (spread / |v07d − v08| 4.8e-11 to 7.5e-5, under 0.1) and meets Part A's rule too (spread / min(e) ≤ 6.2e-4). In
each, 08's value sits on the reference (within 0.0019 |Δv|) and 07d's is off by the whole |Δv|. So the moves past
the sum are 08 correcting 07d's dishonest values, not 08 making new errors. The list holds (55 = the census
agent's, entry for entry); every capture checks (55/55); 54 integrands; 214 readings, all checked.

## What shipped (to the stop)

- `scripts/`: 08's census harness (`var/levin-phase-floor-08/census/scripts/`) copied whole, 296 files
  (`out/scripts_08_census_sha256_{source,as_copied}.txt`, equal; list `da9d41d2…`); refs7's 14 scripts in
  `scripts/from_07d_refs7/` and 08 Part A's `run_08.py`, `launch_08.py` in `scripts/from_08_measurement/`, byte for byte
  (`out/scripts_07d_refs7_sha256_*`, `out/scripts_08_measurement_sha256_*`, equal).
  - changed in the copied harness, marked "refs8": `prov.py` and `refs_common.py`, the depth assert only
    (`parents[3]` → `parents[4]`);
  - changed copies, marked "refs8": `x1_capture_refs8.py` (title), `run_refs8.py` and `launch_refs8.py` (08 Part A's,
    CWD this worktree; driver name), `refs_inputs_refs8.py`, `refs_feats_refs8.py`, `leafref_refs8.py`,
    `refs_projection_refs8.py` (refs7's: file names, set `r8`, TREE, loader module, titles);
  - new: `extract_refs8.py`, `hashes_refs8.sh`, `plan_capture_refs8.py`, `check_capture_refs8.py`, `group_refs8.py`.
- `state/`: `selection_refs8.json` (55), `rows.json` (`aa523d28…`, from 08's census), the capture's plan, purpose and
  scope, `capture/C00`–`C05`, `grouping_refs8.json`, `selection_readings_refs8.json` (54), `refs/inputs/*.pkl` (54),
  `superseded/`.
- `out/`: `commands.log`, `cmd/` (records 00–10, and the capture run's `cmd/refs8-capture/`), `census_calls_refs8.json`,
  `capture_refs8.json`, `capture_check_refs8.json`, `refs/inputs_r8.json`, `refs/refs_projection_refs8.json`,
  `hashes_{before,stop}.txt`, `run08_files_{before,stop}.txt`, `refs8-capture_results.json`.
- Registered run `levin-phase-floor-08-refs8-capture-20261204T100715`: `done`, exit 0, 1/1, 10:07:15Z–10:25:02Z
  (1,066 s against 1,000 s projected); stderr empty.

## Predictions and verdicts (to the stop)

- **The list: holds** (record 02b). Both checkpoints' SHA-256 checked; all 18,560 units done at 08; 289,482 calls
  compared (group and analytic), exact `Fraction`s of the hex values, |v08 − v07d| > e08 + e07d: **55** (18 at 1e-7, 37
  at 1e-8), all group, all converged under both codes, label and `x_span` the same at both codes; equal to the census
  agent's list (`summary.json`) entry for entry in unit, kind, index, label, `x_span`, atol, rtol, both values, both
  abserrs, both `converged`.
- **Every capture checks: holds, 55 of 55** (records 05, 06b). x1_capture's tuple (value and abserr by hex, num_regions,
  max_depth, converged, notify_label) 55/55; `check_capture_refs8.py` independently: from the blob, the same plus
  `x_span` and the knot list given (`kw["knots"]`, digested as X10 does) against the census's `n_passed` and
  `sha256_passed`; from the capture worker's own call summary, the same plus the four counts (`num_knot_checks`,
  `num_knot_values`, `num_knot_solves`, `knots_supplied`) and X10's record (supplied, n_passed, sha256_passed, n_reader,
  sha256_reader, equal, x_span_reversed); route B; unit `done`; Ray uninitialised in the check and in all six workers.
  Descriptive: each capture's whole call summary equals the census's but for `elapsed` and `knots_08.x10.reader_s`
  (timings), on all 55.
- **Grouping by integrand** (`state/grouping_refs8.json`): the SHA-256 of the worker's pickle (`harness._GroupPickler`)
  of {f, theta, x_span} is equal only for `h-1e-7-3-663` #2 and `h-1e-8-3-663` #2; they are read once (as the 1e-7
  call). Every other candidate twin has distinct digests and is read on its own: `33843` #1 and `34030` #1 at both
  rtols, `1750` #4 and `37657` #6 at both rtols, `12975` #2/#3, `13489` #2/#3. **54 integrands.**
- **Projection** (record 09; refs7's model unchanged, read from the same two files): 54 integrands, all Route B; 214
  readings in 160 commands (54 split-FCC commands at r1+r2, 106 QAWO); job wall 24,089 s (6.69 h); longest reading
  1,345 s; **three at a time x two workers (six worker processes) x 1.2: 9,636 s = 2.68 h**; with 07c's measured 0.65
  on split FCC, 2.05 h. Two QAWO r2 readings are dropped by the 30-minute rule (`h-1e-8-1-2263` #6, 3,060 s;
  `h-1e-7-1-2229` #4, 2,530 s); their split FCC r1/r2 and QAWO r1 are kept.

## Deviations from the brief (to the stop)

1. **Record 00's copy of refs7's scripts failed** (zsh did not split the list); redone under bash (00b). The harness
   copy in the same record succeeded. **UNINTENDED DRIFT.**
2. **`hashes_refs8.sh` v1 called the GNU `stat` on the PATH** (its `-f` differs); v2 calls `/usr/bin/stat` (01b). v1's
   outputs are in `state/superseded/`; its v2 comment line was added after 01b ran (comment only). **UNINTENDED DRIFT.**
3. **The depth assert in `prov.py` and `refs_common.py`** (`parents[4]`): `review/refs8/scripts` is one level deeper
   than the census's `census/scripts`; record 02 stopped on it before writing anything. **STRUCTURALLY REQUIRED.**
4. **The driver and launcher are 08 Part A's (cwd the worktree)**, renamed `run_refs8.py` and `launch_refs8.py` (the
   harness has its own `launch_08.py`); refs7's ran in the records directory. **STRUCTURALLY REQUIRED** (the brief's
   cwd rule).
5. **The capture was registered and detached** (projected past ten minutes: the k_key 1:102 worker held 19 units, 802 s
   of census unit wall); its plan's backstop was 3,600 s. refs7's capture (3 min) was not registered.
   **IMPLEMENTATION CHOICE.**
6. **`check_capture_refs8.py` v1's identity digest** used `ray.cloudpickle.dumps`, which cannot pickle the groups'
   local `lru_cache` wrapper; it stopped (record 06) before writing anything. v2 uses the worker's own pickler. **UNINTENDED DRIFT.**
7. **The independent check reads the capture worker's emitted call summary** as well as the blob, to check the knot
   counts and X10's record, which the blob does not hold; and compares the whole summary descriptively.
   **IMPLEMENTATION CHOICE.**
8. **The integrand-identity digest** is the worker's pickle of exactly what the tool reads of a call ({f, theta,
   x_span}); a different pickle of an equal integrand would only cost an extra reading, never merge two different ones.
   **IMPLEMENTATION CHOICE.**
9. **Two commands were run outside `rec.sh`** to look at the capture's record layout (read only; the first failed to
   unpickle without the scripts on the path). Nothing was written. **IMPLEMENTATION CHOICE.**

## Verification performed (to the stop)

- **Hashes before (01b) and at the stop (10), equal line for line:** the scratch copy 5/5 OK against its
  certification; 08's census run directory, all 150 files equal to `census_run_files.sha256` (checkpoint `8817b441…`);
  07d's checkpoint `529ed915…`; the modules and the tool; 08's census scripts list, `rows.json`, `summary.json`,
  `values_past_the_sum.md`, `census_run_files.sha256`, `log.md`; refs7's scripts list; the projection's two inputs;
  the worktree at `2fe8c438` with `status --short --ignored` empty; the main checkout at `28ebaf07`, clean.
- **Registry:** 133 runs all finished before the capture; the capture run `done` 1/1; checked once after launch.
- Ray uninitialised in every capture worker and in every check; no lock; at most six worker processes; no
  `__pycache__` anywhere in the records.

## Observations not acted on (to the stop)

1. Five of the 55 are refs7's calls (`h-1e-8-0-33853` #4, `h-1e-8-0-12591` #5, `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3,
   `h-1e-8-0-33699` #4), now moved past the sum again between 07d and 08; their Route B features equal refs7's to every
   digit. They are read afresh here, as the brief asks; refs7's readings of the same integrands may serve as a cross-check.
2. The 1e-7/1e-8 twins `33843` #1 and `34030` #1 have equal values and abserrs at both codes and equal knot lists, but
   distinct integrand digests; why the pickles differ was not examined.

## State handed on (at the stop)

Nothing running. No lock; no Ray. The readings are not planned or launched: on the word, `plan_refs_refs8.py` (refs7's,
with the set `r8`, TREE this worktree, `leafref_refs8.py`, label `refs8`, and a backstop to be fixed above the
projection), then `launch_refs8.py refs8 …`. `KEPT_ON_MAC_STUDIO.txt` and `COPY_BACK.txt` are written at the end.

## After the stop: the readings launched (on the coordinator's word)

- **The coordinator's word** (10:30Z): projection accepted (2.68 h at six workers; captures 55/55; 54 integrands, the
  `663` #2 pair read once on shown identity), within the user's word at stop 3 ("projected first"); plan as described,
  backstop 14,400 s, one registered detached run, slug `refs8`.
- Record 11: `plan_refs_refs8.py` (refs7's, changed only where marked "refs8") wrote `state/plan_refs.json`
  (`f8abd349…`): 160 commands over 54 integrands (54 split FCC r1+r2, 106 QAWO), two workers each, three at a time,
  longest projected first; projected job wall 24,089 s, 2.68 h at three at a time x1.2; backstop 14,400 s, divisor 3;
  the two dropped QAWO r2 readings are recorded under `qawo_dropped`. `one_reading_07d.py` copied byte for byte from
  `from_07d_refs7/` into `scripts/`.
- Record 12a: the registry, 134 runs, all finished. Record 12: `launch_refs8.py refs8 …` at 10:31:24Z: run
  `levin-phase-floor-08-refs8-20261204T103124`, `sh` pid 74871, driver pid 74876.
- Record 12b, the one check (7 s after): `running` 0/160; three commands started (`r8-h-1e-8-2-34702-g5-qawo-r2`,
  `r8-h-1e-8-1-2263-g6-qawo-r1`, `r8-h-1e-8-3-35036-g1-fccsplit`); stderr empty; the worktree's `status --short
  --ignored` empty. Nine child processes under the three commands (six pool workers; the other three taken to be the
  spawn context's resource trackers, not checked).

### Deviations after the stop (numbered on)

10. **The readings' backstop is 14,400 s, not refs7's 7,200 s** (the coordinator's word): the projection (9,636 s)
    exceeds 7,200 s, so refs7's backstop would stop the run; (Rb) used 14,400 s for the same reason (08 Part A's
    deviation 10). **IMPLEMENTATION CHOICE.**
11. **The plan records the QAWO readings dropped by the 30-minute rule** (`qawo_dropped`), a key refs7's plan did not
    have; the rule itself is refs7's, unchanged. **IMPLEMENTATION CHOICE.**

## The readings and the scores (on the coordinator's resume)

- **The run** `levin-phase-floor-08-refs8-20261204T103124`: `done`, exit 0, 160/160, every command exit 0, stderr
  empty, 10:31:24Z–13:42:01Z (3 h 11 m against 2.68 h projected; summed command wall 34,221 s against 24,089 s
  projected; record 13). `out/references_monitor.log` has three lines (11:01–11:21Z), all for
  `r8-h-1e-8-2-34702-g5-qawo-r2`, which ran 3,372 s against 1,345 s projected; the backstop never came near (P ≤ 9,206 s).
  The longest readings were all QAWO: 34702 #5 r2 3,372 s, 2263 #6 r1 1,881 s, 2229 #4 r1 1,638 s, 37657 #6 r2
  1,617 / 1,570 s.
- **Every reading checks: holds, 214 of 214** (record 14, `score_refs8.py`, one process). Checks:
  - the tool's SHA-256 `d37e633b…` in every reading and on disk now;
  - each input's SHA-256 equal to its capture's and to the file now; each spec and `leafref_refs8.py` unchanged since;
  - QAWO's sample, unit, index, route (B) and Ray (uninitialised) as planned;
  - split FCC: one piece spanning exactly the captured `x_span` (of the read call and of every call scored on it), at
    split ratio 1.8, both resolutions;
  - each QAWO `value_30` rounds to its `value_hex`;
  - the two dropped QAWO r2 readings neither planned nor present.
- **The scores** (`out/scores.json`, `out/scores.md`): reference fccsplit-r2 on all 54 integrands; spread exact; ratios
  exact `Fraction`s (shown rounded here).
  - **Decided: 55 of 55** (spread / |Δv| 4.8e-11 to 7.5e-5); Part A's rule met on 55 of 55 (spread / min(e) 1.1e-9 to 6.2e-4).
  - **Understates: 07d on 55, 08 on none, both on none.** Ratio at 07d 1.676 (`h-1e-8-0-33699` #4) to 22.38
    (`h-1e-*-0-34030` #1), median 3.08; at 08 6.9e-8 to 0.00293 (`h-1e-8-1-35368` #4), median 1.1e-4.
  - (v07d − ref)/|Δv| is ±1 (−1.0019 to 1.0004) and (v08 − ref)/|Δv| lies within ±0.0019 on every call.
  - abserr 08 / 07d is 0.40 to 5.78: 08 is honest whether or not its abserr grew.
- **The readings agree.** As in refs7, the r1-to-r2 step sets the spread: fccsplit-r2 and QAWO-r2 agree to 2.6e-6 |Δv|
  or better (to 1.6e-7 on 49 of the 52 integrands with both; the three others are 35368 #4,
  35361 #4 and 35036 #1, at 1.0e-6 to 2.6e-6), while r1 readings sit up to 7.5e-5 |Δv| away (35361 #4, 35368 #4).
- **Equal census records read alike.** Five pairs have equal census records at both codes: 33843 #1 and 34030 #1 at
  both rtols, 12975 #2/#3, 13489 #2/#3 and 663 #2 at both rtols. For every pair the readings are equal digit for digit,
  both where the pair was read twice (four pairs, digests distinct) and where it was read once (663).
- **refs7's five calls.** For each of refs7's calls among the 55, this reference equals refs7's to all 30 digits, and so
  does the ratio at 07d. A cross-check of both runs and of the integrand: the same captured integrand at 07d's and
  08's code, and the same tool.

| # | call | group | move/sum | reference (fccsplit-r2) | spread/abs(dv) | decided | Part A | ratio 07d | ratio 08 | understates |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `h-1e-7-0-33843|g1` | G+r | 8.245 | 2.03619768293470449966e-28 | 5.13e-11 | yes | yes | 21.07 | 6.912e-08 | 07d |
| 2 | `h-1e-8-0-33843|g1` | G+r | 8.245 | 2.03619768293470449966e-28 | 5.13e-11 | yes | yes | 21.07 | 6.912e-08 | 07d |
| 3 | `h-1e-7-0-34030|g1` | G+r | 7.663 | -2.01880492586438761351e-28 | 4.78e-11 | yes | yes | 22.38 | 9.381e-08 | 07d |
| 4 | `h-1e-8-0-34030|g1` | G+r | 7.663 | -2.01880492586438761351e-28 | 4.78e-11 | yes | yes | 22.38 | 9.381e-08 | 07d |
| 5 | `h-1e-8-0-33739|g5` | G-q+r | 6.203 | -4.51465684236988675900e-24 | 1.26e-06 | yes | yes | 15.25 | 7.954e-06 | 07d |
| 6 | `h-1e-8-1-37657|g6` | G-q-r | 4.691 | -5.13164641315669764523e-26 | 2.61e-06 | yes | yes | 10.74 | 1.446e-05 | 07d |
| 7 | `h-1e-8-1-35266|g6` | G-q-r | 3.208 | -1.30827183080513410407e-25 | 8.3e-07 | yes | yes | 7.329 | 0.0009193 | 07d |
| 8 | `h-1e-8-1-10990|g4` | G+q-r | 2.536 | 1.70251510923382186848e-25 | 5.75e-07 | yes | yes | 5.241 | 0.0005877 | 07d |
| 9 | `h-1e-8-1-2263|g6` | G-q-r | 2.482 | 1.30082666262860472711e-25 | 3.8e-06 | yes | yes | 4.805 | 0.001038 | 07d |
| 10 | `h-1e-7-1-37657|g6` | G-q-r | 2.37 | -5.13164641315669764523e-26 | 2.61e-06 | yes | yes | 10.74 | 5.086e-05 | 07d |
| 11 | `h-1e-8-0-12678|g4` | G-q-r | 2.066 | 3.06758525545208470490e-25 | 2.3e-06 | yes | yes | 5.316 | 4.071e-05 | 07d |
| 12 | `h-1e-8-0-12956|g4` | G-q-r | 2.063 | 2.22092333523229100336e-25 | 2.57e-06 | yes | yes | 5.141 | 4.564e-05 | 07d |
| 13 | `h-1e-8-3-34157|g1` | G+q+r | 2.025 | -2.59061795552907926852e-26 | 4.2e-06 | yes | yes | 3.039 | 7.861e-05 | 07d |
| 14 | `h-1e-8-0-33853|g4` | G-q-r | 1.97 | -7.20063992616839375951e-25 | 3.79e-06 | yes | yes | 4.177 | 0.0007204 | 07d |
| 15 | `h-1e-7-0-12677|g4` | G+q-r | 1.969 | -1.38101639234825908213e-24 | 8.29e-07 | yes | yes | 2.762 | 0.0001149 | 07d |
| 16 | `h-1e-8-0-34020|g4` | G-q-r | 1.847 | -2.95093675119292947778e-25 | 7.95e-07 | yes | yes | 4.307 | 7.873e-05 | 07d |
| 17 | `h-1e-8-2-21780|g5` | G-q+r | 1.765 | -1.81525276885469047907e-26 | 1.33e-06 | yes | yes | 4.299 | 0.0001704 | 07d |
| 18 | `h-1e-7-1-11268|g5` | G-q+r | 1.732 | 2.72212087562671112070e-25 | 3.22e-06 | yes | yes | 3.082 | 5.513e-05 | 07d |
| 19 | `h-1e-8-1-11081|g6` | G-q-r | 1.591 | 1.53136728023741291590e-25 | 7.25e-07 | yes | yes | 3.693 | 2.057e-05 | 07d |
| 20 | `h-1e-8-2-21848|g3` | G+q+r | 1.559 | 1.03608673848297585833e-26 | 2.86e-06 | yes | yes | 2.312 | 0.0005701 | 07d |
| 21 | `h-1e-8-0-33814|g5` | G-q+r | 1.478 | -1.19457937663679043757e-23 | 4.94e-07 | yes | yes | 2.971 | 6.521e-05 | 07d |
| 22 | `h-1e-8-0-1956|g4` | G-q-r | 1.458 | -3.72377824606170792694e-24 | 3.36e-06 | yes | yes | 3.217 | 0.000122 | 07d |
| 23 | `h-1e-8-1-35361|g4` | G+q-r | 1.428 | 3.02502404561975625938e-26 | 7.54e-05 | yes | yes | 3.979 | 0.000838 | 07d |
| 24 | `h-1e-8-2-21681|g5` | G-q+r | 1.416 | -1.75796239113542988366e-26 | 3.27e-07 | yes | yes | 2.593 | 0.0004355 | 07d |
| 25 | `h-1e-8-0-12591|g5` | G-q+r | 1.4 | -1.06488546335388906642e-23 | 4.17e-06 | yes | yes | 2.872 | 4.047e-05 | 07d |
| 26 | `h-1e-7-3-34434|g1` | G+q+r | 1.397 | -1.78063986439107653408e-26 | 3.7e-06 | yes | yes | 2.825 | 0.0001737 | 07d |
| 27 | `h-1e-7-0-2006|g4` | G+q-r | 1.392 | -1.53335205965343644755e-24 | 2.97e-06 | yes | yes | 4.284 | 7.574e-05 | 07d |
| 28 | `h-1e-7-1-34520|g5` | G-q+r | 1.375 | 2.32153798147460911828e-25 | 3.06e-06 | yes | yes | 5.525 | 1.242e-05 | 07d |
| 29 | `h-1e-8-0-12975|g2` | G+q-r | 1.356 | 3.53822019743068460416e-24 | 1.87e-06 | yes | yes | 3.054 | 0.0003287 | 07d |
| 30 | `h-1e-8-0-12975|g3` | G-q+r | 1.356 | 3.53822019743068460416e-24 | 1.87e-06 | yes | yes | 3.054 | 0.0003287 | 07d |
| 31 | `h-1e-7-0-33980|g4` | G+q-r | 1.321 | 2.14775942160368989695e-24 | 2.72e-06 | yes | yes | 2.606 | 0.0001123 | 07d |
| 32 | `h-1e-8-1-35368|g4` | G+q-r | 1.312 | -6.19062832070488881637e-26 | 7.03e-05 | yes | yes | 8.909 | 0.002931 | 07d |
| 33 | `h-1e-8-3-37337|g1` | G+q+r | 1.292 | 8.32005438162387028429e-26 | 5.33e-06 | yes | yes | 2.987 | 0.0003111 | 07d |
| 34 | `h-1e-7-1-35404|g6` | G-q-r | 1.284 | 8.48598686440976185884e-26 | 2.62e-06 | yes | yes | 6.903 | 1.659e-05 | 07d |
| 35 | `h-1e-8-0-12723|g3` | G+q+r | 1.284 | 1.29073381432893734601e-23 | 1.53e-06 | yes | yes | 2.855 | 0.0001882 | 07d |
| 36 | `h-1e-7-3-34192|g4` | G-q-r | 1.271 | 2.27950642532430478446e-25 | 1.42e-06 | yes | yes | 2.463 | 1.124e-05 | 07d |
| 37 | `h-1e-7-1-11248|g5` | G-q+r | 1.255 | -1.87346369133425137609e-25 | 1.7e-06 | yes | yes | 2.99 | 0.0001922 | 07d |
| 38 | `h-1e-8-1-1750|g4` | G-q-r | 1.181 | 6.20907420027278200848e-27 | 3.83e-06 | yes | yes | 2.268 | 4.297e-05 | 07d |
| 39 | `h-1e-7-1-1750|g4` | G-q-r | 1.181 | 6.20907420027278200848e-27 | 3.83e-06 | yes | yes | 2.268 | 3.552e-05 | 07d |
| 40 | `h-1e-8-1-1849|g4` | G-q-r | 1.163 | -9.36542667578441284530e-26 | 2.03e-06 | yes | yes | 2.52 | 0.0002241 | 07d |
| 41 | `h-1e-7-3-663|g2` | G-r | 1.16 | 9.24208837605832777896e-28 | 1.1e-08 | yes | yes | 3.077 | 7.305e-06 | 07d |
| 42 | `h-1e-8-3-663|g2` | G-r | 1.16 | 9.24208837605832777896e-28 | 1.1e-08 | yes | yes | 3.077 | 7.305e-06 | 07d |
| 43 | `h-1e-7-0-12977|g3` | G+q+r | 1.146 | -2.57199697275919672685e-24 | 3.96e-07 | yes | yes | 2.348 | 0.0001487 | 07d |
| 44 | `h-1e-7-1-11119|g5` | G-q+r | 1.138 | 4.74984871893462235443e-25 | 9.08e-08 | yes | yes | 2.105 | 2.143e-05 | 07d |
| 45 | `h-1e-8-1-20691|g4` | G-q-r | 1.137 | -2.07569860876067244620e-26 | 1.49e-07 | yes | yes | 3.482 | 0.0001274 | 07d |
| 46 | `h-1e-7-1-35388|g5` | G-q+r | 1.115 | -1.57019306291446962996e-25 | 4.27e-07 | yes | yes | 2.492 | 0.0002084 | 07d |
| 47 | `h-1e-8-0-33831|g4` | G-q-r | 1.107 | 5.14756094352231302616e-25 | 1e-06 | yes | yes | 3.284 | 0.0001323 | 07d |
| 48 | `h-1e-8-3-35036|g1` | G+q+r | 1.106 | 1.74428366224578775616e-22 | 1.04e-05 | yes | yes | 2.045 | 1.229e-05 | 07d |
| 49 | `h-1e-7-1-2229|g4` | G+q-r | 1.083 | -1.86742571980612183380e-25 | 1.44e-06 | yes | yes | 3.08 | 0.0001137 | 07d |
| 50 | `h-1e-8-3-13508|g4` | G-q-r | 1.071 | -1.05106396801565416926e-24 | 2.01e-06 | yes | yes | 2.052 | 5.931e-05 | 07d |
| 51 | `h-1e-8-2-34702|g5` | G-q+r | 1.06 | -1.90489132024455214821e-26 | 3.59e-07 | yes | yes | 2.237 | 0.0001392 | 07d |
| 52 | `h-1e-8-2-21970|g5` | G-q+r | 1.031 | 1.18441457344062545359e-26 | 5.6e-07 | yes | yes | 2.957 | 0.0001153 | 07d |
| 53 | `h-1e-8-3-13489|g2` | G+q-r | 1.005 | -1.62722959048328790336e-22 | 2.72e-06 | yes | yes | 1.815 | 0.0001131 | 07d |
| 54 | `h-1e-8-3-13489|g3` | G-q+r | 1.005 | -1.62722959048328790336e-22 | 2.72e-06 | yes | yes | 1.815 | 0.0001131 | 07d |
| 55 | `h-1e-8-0-33699|g4` | G-q-r | 1.001 | 2.89105234639353169721e-26 | 1.54e-07 | yes | yes | 1.676 | 9.399e-05 | 07d |

### Deviations after the readings (numbered on)

12. **The scorer is rewritten (`score_refs8.py`), not edited.** refs7's checks and rules are kept exactly. The codes,
    the call-to-integrand map, the dropped QAWO readings and the cross-checks differ throughout, so it is a new file
    after `score_refs7.py`; its diff is in `out/diff_score_refs8.txt`. **IMPLEMENTATION CHOICE.**
13. **Descriptive additions to the scores** (not part of any verdict): the equal-census-record pairs' readings compared,
    and refs7's references of its five calls compared with these. **IMPLEMENTATION CHOICE.**
14. **The readings ran beside another agent's work** (the coordinator's `review/sine` measurement was running at the
    capture's launch). It did not change any value (the readings are deterministic; refs7's five references are
    reproduced to 30 digits), but it may have slowed the run, which took 3 h 11 m against 2.68 h projected. **IMPLEMENTATION CHOICE**
    (the coordinator's scheduling, recorded).
15. **Hashes after** (record 16) were written by `hashes_refs8.sh` with the label `after`; the brief's "before and
    after" is records 01b and 16, with record 10 (the stop) between them. **IMPLEMENTATION CHOICE.**

## Verification performed (final)

- **Hashes before (01b), at the stop (10) and after (16): equal line for line.** This covers:
  - the scratch copy, 5/5 OK;
  - 08's census run directory, all 150 files (checkpoint `8817b441…`), and 07d's checkpoint `529ed915…`;
  - the modules `b472367d…` and `9bf305e2…`, and the tool `d37e633b…`;
  - 08's census scripts (296 files), `rows.json`, `summary.json`, `values_past_the_sum.md`, `census_run_files.sha256`
    and `log.md`;
  - refs7's scripts, and the projection's two inputs;
  - the worktree at `2fe8c438` (`status --short --ignored` empty), and the main checkout at `28ebaf07`, clean.
- **The harness copy** differs from 08's census harness in `prov.py` and `refs_common.py` alone (record 15,
  `diff -rq`), each by the one depth line; every changed copy's diff is in `out/diff_*_refs8.txt`.
- **Registry:** 135 runs, all finished (record 16b). Both refs8 runs are `done`. The capture was checked once after its
  launch and the readings once after theirs; no polling in between. No refs8 process is left, and no Ray process.
- **Ray** uninitialised in every capture worker, every check and every QAWO reading; no lock taken. The census
  workers' and the readings' processes were at most six computing at a time. Each readings command also had a
  non-computing child, taken to be the spawn context's resource tracker but not checked. Everything else ran in one process.
- **Floats** compared by `float.hex`; scores in exact `Fraction`s; spreads exact.
- No `__pycache__` in the records; nothing written in the worktree.

## Observations not acted on (final)

3. **08's change repairs every one of the 55 moves past the sum.** The moves are 07d's understatements removed: 07d
   is dishonest on all 55 (ratios 1.68–22.4), 08 honest on all 55 (≤ 0.0030). Among the 55 are refs7's five calls, which
   07d already understated (refs7 observation 1, its §3 issue). For the orchestrator's board: 50 further 07d
   understatements on converged census calls, found here; and no new dishonesty at 08 among the calls that moved.
4. **The largest 07d understatements are the fast `G+r` group** (`h-1e-*-0-33843` #1 21.1, `h-1e-*-0-34030` #1 22.4, at
   k = 3.05e7/Mpc), with relative moves of 3.7e-5, far above the others' 1.2e-8 to 1.6e-6.
5. **QAWO's cost model under-projected its longest readings.** The worst was 34702 #5 r2, 3,372 s against 1,345 s
   (2.5×), past the 30-minute cap that admitted it; the run as a whole took 1.19× its projection.
6. **The 1e-7/1e-8 twins whose pickles differ** (33843, 34030, 1750, 37657) give equal readings where their census
   records are equal; why their pickles differ was not examined (observation 2).

## State handed on (final)

- Runs `levin-phase-floor-08-refs8-capture-20261204T100715` (`done`, 1/1) and
  `levin-phase-floor-08-refs8-20261204T103124` (`done`, 160/160), both exit 0. Nothing of mine is running; no lock;
  no Ray.
- The worktree and the main checkout are unchanged.
- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB) and `COPY_BACK.txt` (everything else here and in the
  two run directories), each with SHA-256 and size, are written as the last record (17). `out/commands.log` and record
  17's own file are listed as volatile, without SHA-256 (refs7's deviation 13). Commit nothing.
