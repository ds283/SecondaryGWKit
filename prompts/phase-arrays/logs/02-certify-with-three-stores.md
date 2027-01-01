# Log 02 — certify with three stores

**Prompt:** [`02-certify-with-three-stores.md`](../02-certify-with-three-stores.md)
**Commit:** *"Certify the array functions with three stores"*
**Model:** Claude Sonnet 5.6 for the builds, in a session on the Mac Studio; Claude Opus 5.6 for the checks and the record
**Date:** 2026-12-31 and 2027-01-01
**Result:** complete. **All three stores are bit-identical to the old ones, and the source integrals take 7.2, 3.5 and 3.4 times less time.** P1, P2 and P3 held. All eight test roots pass. No issue opened or closed.

## Answers

In [`CERTIFICATION.md`](../CERTIFICATION.md), which opens with them. In short:

- **Q1.** Every value is bit-identical, in every class and value table. Only `reused` differs, in 28, 28 and 32 rows of `GkWKBIntegration`.
- **Q2.** Summed `compute_time`: 46,534 → 6,486 s on `QCD_Consistent`, 10,821 → 3,055 s on LambdaCDM, 145,639 → 42,887 s on `QCD_Cosmology`. Wall time: 2 h 14 min → 23 min, 33 → 11 min, 6 h 54 min → 2 h 6 min.
- **Q3.** No row with a Levin part is slower. 250, 192 and 239 rows without one are, by at most 0.19 s.
- **Q4.** Levin takes 63 %, 39 % and 93 % of the time, the analytic check 34 %, 60 % and 6 %.

## What shipped

- [`CERTIFICATION.md`](../CERTIFICATION.md), and [`certification/`](../certification/) with the outputs, the scripts and the run directories. [`STATUS.md`](../certification/STATUS.md) there is the builds' own account, step by step.
- [`certification/recheck/`](../certification/recheck/): the stores compared again by separate code, and the rows split by whether they have a Levin part.
- The board, the campaign's row in [`INDEX.md`](../../INDEX.md) and [`UNFORMATTED_RECORDS.md`](../../../docs/UNFORMATTED_RECORDS.md). No production code.

## Deviations from the prompt

| What | Class |
|---|---|
| "After" is `d4f58fffb`, not 01a's commit. It differs from that only in a comment and a docstring, outside `prompts/` and `docs/` | IMPLEMENTATION CHOICE |
| The check in §1 of the changed files used `--name-only`, and compared the list with the one at 01a's commit: the same 16 files | IMPLEMENTATION CHOICE |
| Scripts that the earlier certification did not have: `cost_report.py`, `times_report.py`, `memory_report.py`, `wait_and_watch.sh` | IMPLEMENTATION CHOICE |
| The workers' memory was recorded once a minute in all three builds. The prompt does not ask for it; 01a's log does, for `QCD_Cosmology` | IMPLEMENTATION CHOICE |
| The values were compared a second time, by separate code | IMPLEMENTATION CHOICE |
| The six readers of `qcd-consistent-eos` 04 §2.5 and its direct solution were not run. This prompt takes §2.1 to §2.3 of that recipe. The direct solution, in its §2.1, tests the model, which the old store's record already does, and these values are the same bits | IMPLEMENTATION CHOICE |

## Verification performed

- **Before the builds:** the 15 old store files and 3 readings match their SHA-256; the lock was free and no run was live.
- **After them:** the lock is free, the registry has 180 runs, all finished, and the builds' worktree is gone. Each new store's fingerprint has no problems and equals the one its run recorded. The 18 new files still match their SHA-256.
- **The copy:** all 88 files match [`COPY_BACK_SHA256.txt`](../certification/COPY_BACK_SHA256.txt).
- **The comparison,** twice: the tool run again gives the same bytes, and the separate code finds no row on one side only.
- **All eight test roots pass,** on the laptop, at `d4f58fffb`: 1,830 tests, 2 of them skipped. AdaptiveLevin 171, Collocation 26, ComputeTargets 887, CosmologyModels 74, LiouvilleGreen 156, ObjectFactories 304, RunDrivers 137, tools 75. ComputeTargets was run module by module and `test_quadsource_integral` class by class; the count equals what discovery finds. **One test, `test_gk_wkb_phase.TestRhoIsGone.test_no_module_imports_or_names_the_retired_path`, failed in the main checkout and passes on a clean export of the same commit.** In the main checkout it also read the worktrees under `.claude/`, whose `docs/` it does not skip

## Observations not acted on

- **The rows without a Levin part that became slower** take under 0.5 s each. Why was not looked into. At most it costs 4 s of a build.
- **The warnings in C's log differ in number,** 12 lines before and 8 after. They are not a count of integrals: Python prints a warning once for each worker, and Ray 2.59 folds repeated lines. The convergence flags in the two stores are the same.
- **Build C spilled 2 GB of Ray's objects to disk,** which the old one did not. Both `QCD_Cosmology` builds did as well. Values are not affected.
- **On LambdaCDM the analytic check is now 60 % of a source integral.** README §6 notes the same growth. A kernel for the one-loop integral does not need the check.

- **`TestRhoIsGone`'s scan reads other worktrees.** It skips `docs/`, `prompts/`, `var/` and `venv/` at the repository root, but not `.claude/`. It fails in any checkout that has worktrees there. Fixed in a commit of its own, after this one.

## State handed to the next prompt

The campaign is complete. Later builds can run on this code. `handover` 29a is next on that campaign's board, and is not written. What could still be gained is in README §6; none of it is planned.
