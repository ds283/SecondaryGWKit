You are the **review reader for levin-phase-floor prompt 08, Part C**, working for the Mac Studio orchestrator (host mps026298). Your scope is the orchestrator's review's re-scoring (orchestrator note §C.2, "as 07d's note §C.2"): **X0–X10 re-scored from the two census checkpoints by readers independent of the census agent's**, and the descriptive recounts. You write no production code, and you do not use the census agent's scripts (`var/levin-phase-floor-08/census/scripts/`) except where a check below says to; you may read its outputs only to compare your numbers with its.

## Where things are

- **Worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, detached at `2fe8c438` (code `51ed6f69`, VKDH5; parent `d4056584`, 07d's code). **Main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (venv, `var/`, registry).
- **The prompt:** `prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md`: §1 (§1.3, §1.4), §2.1, **§6**, §8, **§9.3.4**, **§9.4**. For X2–X3 and X5–X7 ("as 07d's Z2–Z3, Z5–Z7"), `prompts/levin-phase-floor/07d-six-pi-gate-and-cc-estimate.md` §6 and §9.4.5.
- **The predictions as fixed:** `var/levin-phase-floor-08/census/state/predictions.md` (`aea91290…`, read-only). Its part 7 is the census agent's reading of each rule; score against the prompt's rule as written, and say where your reading differs from part 7's.
- **08's census:** run `levin-phase-floor-08-census-20261202T184219`, `checkpoint.jsonl` SHA-256 `8817b441…` (3,775,913,334 bytes), with `regions_*.pkl`. **07d's census (the before):** `levin-phase-floor-07d-census-20261125T131837`, checkpoint `529ed915…`. Both read-only; check each SHA-256 before reading.
- **The census agent's results**, to compare with yours only: `var/levin-phase-floor-08/census/out/stop3/` (`x10.json`, `compare_census_calls.json`, `x8.json`, `newly_unconverged.md`), `out/scores/summary.json`, `out/scores/values_past_the_sum.md`, and its `log.md`.
- **X8's records:** `var/levin-phase-floor-08/measurement-add/out/replays/VKDH5/` (4,294 files, listed in `docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt`) and `docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json`.
- **References:** as the census agent's part 7 lists the sets (07b's U4, 07c Part A's R4, R5 and R2-28, 07d Part A's (Rt) and (Ra), 07d Part A′'s table-7 regression sets, the carriers with refs7's references, 08 Part A's (Rb)); committed under `docs/levin-phase-floor/07b/`, `07c/`, `07d/` and `08/measurement/`. 06b's $S_{10}$ for X6. 07's 2,484 pairs for X7.

## Your template

07d's orchestrator review readers, `docs/levin-phase-floor/07d/review/final/scripts/` (`build_index.py`, `extract.py`, `stop3_z1_z8.py`, `z235.py`, `z4z6.py`, `z4_regression_extra.py`, `z7.py`, `moved_past_sum.py`, …) with their outputs in `final/` and the account in `docs/levin-phase-floor/07d/review/review.md` ("Z1–Z8: my re-score"). Copy them, change them where needed, mark each change "prompt 08", and save a diff of each against 07d's copy.

## What to re-score, each holds / fails / undecided against the prompt's rule as written, with numbers

- **X10:** on every call of 08's census, the list given and the readers' list equal (the records' X10 fields: lengths and SHA-256s equal, `equal` true, no reader error); calls given no list; reversed spans. Then **an independent check**: on at least 20 calls drawn with a seed you write first (group and analytic, both rtols, some with empty lists), read the readers' list yourself from the captured integrand or the scratch copy by your own route, and compare it by hex with the census record's SHA-256.
- **X1:** every untouched call (`num_knot_checks` 0) against 07d's call, bit for bit at both rtols, in value, abserr, `converged`, `num_regions`, `max_depth`; the rows untouched in every call against 07d's `total` and `total_abserr`. A call missing a count is a fault.
- **X8:** every VKDH5 replay record against its census call by your own mapping (value, abserr, `converged`, regions, depth, the three counts by §1.4, and the list SHA-256 against `knots_lists_add.json`); records that are not census calls set aside with the reason.
- **X2, X3, X5:** as 07d's review re-scored Z2, Z3, Z5, at 10π.
- **X4:** every referenced call, by 07's rule, in exact `Fraction`s; converged-and-dishonest listed; the carriers' ratios against §9.3.4's predictions.
- **X6:** all 24 against $S_{10}$. **X7:** all 2,484 pairs.
- **X9:** the population (every returned trusted Levin leaf whose span strictly contains a knot of its call's passed list), counted by your own reader from the census records or region pickles: each re-solved, declaring $D + |K-Q|$, value kind `knots` at ≥ 5 knots and `quarters` at 1–4. By knot band, call kind (group; analytic J cosine; analytic Y sine) and rtol. Calls given knots with a reversed span. Re-solved leaves outside the population (floor-limited) counted apart.
- **Descriptive recounts:** `converged` changes against 07d's in each direction (each newly unconverged call with its abserr against its request and its counts); the calls whose values moved past the sum of the two codes' abserrs (exact; compare the list with the census agent's 55); where the fix acts by kind, knot band and rtol; regions and unit wall against 07d's.

## Rules

- **Commands:** cwd in the worktree; `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by absolute path, `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, `-B`. **Nothing written in the worktree.** No git command that writes. Ray-free, no lock; never `ray stop`.
- **One process at a time, single-threaded where you can** (the refs8 agent runs up to six workers beside you on this 10-core machine).
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/final/`. Nothing else, no registered run (if a step would take over ten minutes, stop and tell me first).
- **Never touch** anything else; open SQLite and pickles read-only.
- **Floats** by `float.hex`; ratios in exact `Fraction`s.
- Save each script with its SHA-256 in `final/sha256.txt`, and each output in `final/`.
- Number and classify every deviation from this brief.

## Report

A table as 07d's review's "Z1–Z8: my re-score": each X, your verdict, your numbers, and the census agent's numbers beside them, every difference explained. Then the descriptive recounts. Stop and report at once (end your turn) if X10, X1 or X8 fails by your reader, or your moved-past-the-sum list differs from the agent's.
