You are the code agent for **Part B of prompt 08** of the `levin-phase-floor` campaign, in the repository
`/Users/ds283/Documents/Code/SecondaryGWKit` (branch `handover-remedial`), on the laptop, in the main checkout. You
start with no context: this brief and the files it names are all you have. You write the code; a separate
orchestrator reviews your commit afterwards.

## What to read first, in full

1. `CLAUDE.md` at the repository root: the rules that bind every prompt (one commit per prompt, the log and its
   deviation classes, no scope creep, commit-message form, tests, `black`, and the generic-infrastructure rule).
2. `prompts/levin-phase-floor/README.md` §5: the campaign's rules, and §5.1, the log template.
3. **The prompt, `prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md`, in full.** Your scope is its
   **§1 (as amended for VKDH5), §3 and §4**. Its §9.1–§9.3 are the amendments that produced §1 and §3, with the user's
   words. §9.3.4's additions to the predictions and §9.3.5's review calls bind you, and so do §8's Part B stops.
4. The board, `prompts/levin-phase-floor/IMPLEMENTATION_STATE.md`: its row 08, and the Decisions rows **08 Part A
   stop**, **08 Part A″** and **08 Part A″ stop**.
5. **The reference implementation:**
   `docs/levin-phase-floor/08/measurement-add/scripts/variants_add/levin_quadrature_VKDH5.py` (SHA-256
   `77b9b11347626eefb6f5639d27e7fd55d5809ca86bbdd512221a8e5026d667a6`). It is 07d's module changed where marked
   `variant 08` (diff `docs/levin-phase-floor/08/measurement/out/variants/VKDV.diff`) and where marked
   "prompt 08 addendum" (diff `docs/levin-phase-floor/08/measurement-add/out/variants/VKDH5.diff`).
6. **The knot readers** that §1.2 requires `QuadSourceIntegral`'s lists to equal: `tools/filon_reference.py`'s
   `production_edges` (group calls) and `docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py`'s
   `call_knots` (analytic calls, every component). Each replayed call's list SHA-256 is in
   `docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json`.
7. **The pattern to follow:** 07d's Part B, `prompts/levin-phase-floor/logs/07d-six-pi-gate-and-cc-estimate.md` and
   its records `docs/levin-phase-floor/07d/code/` (`compare_v93t10_07d.py`, `breakages_07d.py`, `lg_draws_07d.py`).
8. The code: `AdaptiveLevin/levin_quadrature.py` (`_check_leaf`, `_set_value`, `_adaptive_levin`,
   `adaptive_levin_sincos`, the comment above `_LEVIN_TRUST_MAX_RATIO`) and `ComputeTargets/QuadSourceIntegral.py`
   (`phase_group_Levin_integral`, `_three_bessel_Levin`, and every `adaptive_levin_sincos` call).

Do not read `prompts/levin-phase-floor/orchestrator/`: it is the orchestrator's.

## The dispatch

- **Dispatch SHA `d4056584`** (pushed). Its code is 07d's, `2e6fee05`: `git diff --stat 2e6fee05 d4056584 --
  AdaptiveLevin ComputeTargets LiouvilleGreen tools` is empty.
- **`HEAD` is not your own.** Before staging, run `git log --oneline d4056584..HEAD`, read anything that landed, and
  merge a shared file (the board, `CLAUDE.md`) by reading it, never by overwriting it.
- **Baselines** of the seven test roots at the dispatch SHA, run serially by the orchestrator, are in
  `/private/tmp/claude-35086/-Users-ds283--claude-spares-spare-o8eqbo/8d9f98e6-3e3e-4333-af4e-166303d2fbb8/scratchpad/partB/baselines/`
  (one file per root, with `uptime` before and after; the first attempt, whose output was truncated, is in
  `first_attempt_truncated/`). At the dispatch SHA: AdaptiveLevin 151 OK; ComputeTargets 781 with 1 failure;
  CosmologyModels 39 OK; LiouvilleGreen 156 OK (1 skipped); ObjectFactories 280 OK; RunDrivers 127 OK; tools 64 OK.
  The one ComputeTargets failure is the known flake,
  `ComputeTargets.tests.test_tk_wkb_phase.TestCost.test_wall_time_per_object`, a wall-clock assertion (0.062 and,
  re-run alone, 0.063 s against 0.06 s, while other processes loaded the laptop; `ComputeTargets_flake_rerun.txt`).
  Treat it as failing at the baseline; report its outcome at your commit with the wall it measured, and do not
  touch it.

## What you do

- **Prompt §1:** VKDH5 in `AdaptiveLevin/levin_quadrature.py` under §1's names (`knots=`, `_LEVIN_KNOT_MIN_KNOTS = 1`,
  `_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`, value kind `"knots"`, the counts `num_knot_checks`, `num_knot_values`,
  `num_knot_solves`, `knots_supplied`), the constants' comments with §1.5's basis, and §1.6's docstrings and comments;
  and `ComputeTargets/QuadSourceIntegral.py` supplying the knots on every `adaptive_levin_sincos` call, by a route
  you find and state in the log (§1.2), equal to the readers' lists. The integrator names no project table.
- **Prompt §3:** tests (a)–(e) and the breakages (i)–(viii), each recorded with the test that catches it and then
  reverted; the LiouvilleGreen draws (07d's `lg_draws_07d.py`, copied as 08's, recording `num_knot_checks`).
- **Prompt §3 (f), the captured integrands.** The orchestrator has copied the captures of §9.3.5's six review calls
  to
  `/private/tmp/claude-35086/-Users-ds283--claude-spares-spare-o8eqbo/8d9f98e6-3e3e-4333-af4e-166303d2fbb8/scratchpad/partB/captures/`:

  | file | call | SHA-256 |
  |---|---|---|
  | `R_c-1e-7-0-13757-5.pkl` | R2-28 (`c-1e-7-0-13757-5`) | `6dcd388539af86b4e662fa0e9787b0ecd48171ec1aa41e92cb49095b7e4bf90f` |
  | `h-1e-8-0-33853_g4.pkl` | `h-1e-8-0-33853` #4 | `dc89b1fdb8ede70b5b1c3c402270f3af886201695d0b0f1184bf63be41cbb445` |
  | `d_h-1e-7-2-1577_a18.pkl` | `d:h-1e-7-2-1577\|a18` | `fab9ac09851994883742843b57ddcf50c3a84bb5d1e7364012da443d322e3838` |
  | `R_a_R2-21.pkl` | `R:a:R2-21` | `d952849a950d97e8cd8bb7d8844584ec5ba4dd242ab2fa23034a9d085c875eaf` |
  | `R_a_R2-27.pkl` | `R:a:R2-27` | `9c169e8f7507a3a4c60ccbf5776ec542a109350c477adb723e8311e41103e880` |
  | `R_a_R2-23.pkl` | `R:a:R2-23` | `018fa0ae95187126e1c5af2ec71eca87c44b7763ea6ba8d932e5a1594d9beb31` |

  Each is a `ray.cloudpickle` blob (`ray.cloudpickle.loads`; importing it starts no Ray) holding a dict with the
  captured `f`, `theta`, `kw` and the call's span or tolerances. 07d's `replay_07d.py`
  (`docs/levin-phase-floor/07d/measurement-a2/scripts/`) shows how they are replayed, and Part A″'s
  `replay_add.py` and `knots_add.py` how knots were given. Your script in `docs/levin-phase-floor/08/code/` takes
  that directory as an argument, checks each SHA-256, replays each call at your commit with the readers' knots
  (their list's SHA-256 checked against `knots_lists_add.json`), and compares with VKDH5's record in
  `docs/levin-phase-floor/08/measurement-add/out/replays/VKDH5/` in `float.hex` (value, abserr, `converged`, regions,
  depth, and the counts by §1.4's mapping). It scores R2-28, `h-1e-8-0-33853` #4 and `d:h-1e-7-2-1577|a18` against
  their references (`docs/levin-phase-floor/07d/measurement/out/tables/scores_07d.json` for the first and third,
  `docs/levin-phase-floor/07d/refs7/out/scores.json` for the second). §9.3.5 also asks that `QuadSourceIntegral`'s
  route give each of these calls the readers' list: if your route can be exercised on a capture's objects, do so;
  if it cannot, say why in the log, and the review will rely on test (e). Do not copy the captures into the
  repository.
- **Prompt §4:** the log `prompts/levin-phase-floor/logs/08-trust-blind-spot-and-g3-fact-finding.md`, by README
  §5.1's template, Part B's records under `docs/levin-phase-floor/08/code/`, and the board's 08 row. **No issue is
  moved in the code commit.** Copy prompt §5's S0′–S4 and §6's X0–X9, with §9.3.4's additions, into the log's
  Predictions and verdicts, word for word, marked *not yet scored*.

## The rules

- **One commit, staged by explicit path, not pushed,** covering only:
  - `AdaptiveLevin/levin_quadrature.py`;
  - `AdaptiveLevin/tests/`: your new module, and another module only for an assertion prompt §3 allows, listed;
  - `ComputeTargets/QuadSourceIntegral.py`, and `ComputeTargets/tests/`: a new module for test (e);
  - `docs/levin-phase-floor/08/code/`;
  - the log and the board (its 08 row);
  - `CLAUDE.md`, only to add record-script directories to its `black` paragraph.

  **A path outside that list is a stop** (`tools/` among them).
- **No Ray and no store.** Write nothing under `var/`. Do not use `ssh`; the Mac Studio is not yours.
- **Stop and ask rather than repair:** at any of prompt §8's Part B stop conditions; if the blind spot cannot be
  reproduced in test (a); if a list from `QuadSourceIntegral` cannot be made equal to the readers'; if an output
  differs from VKDH5's replay record on a review call; if an acceptance test cannot pass without going outside §1 as
  amended. Report what you found and stop; do not work around it.
- **Every deviation from the prompt is numbered and classified** (`STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE`,
  `UNINTENDED DRIFT`) in the log before you report. Observations outside scope go to "Observations not acted on",
  not into the code.
- `black` on every Python file you add or change outside the record-script directories.
- The commit message follows `CLAUDE.md` rule 5, ending with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Report

When you have committed (or stopped), report: the commit SHA (or the stop and why); the paths it touches; the seven
roots' counts against the baselines; each §3 test and breakage with its outcome; the (f) replays against VKDH5's
records and their references; the LiouvilleGreen draws; the route `QuadSourceIntegral` uses for the knots; and every
deviation with its class.
