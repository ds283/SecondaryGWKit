# levin-phase-floor 08 Part C: the Mac Studio orchestrator's review (§C.2)

**Pass.** R34's S0′–S4 hold, and the census's X0–X10 hold. My own readers re-scored each one, independently of the
rehearsal and census agents' scripts.
- **R2-28 is honest** at 0.000132 (1e-7) and 0.000133 (1e-8), against 1.1001 at 07d, as §9.3.4 predicted.
- **No call is converged and dishonest** among the 930 referenced scorings.
- **The 55 calls moved past the sum** of the two codes' abserrs were referenced (refs8). **07d understates on all 55**
  (1.676–22.38). **08 is honest on all 55** (at most 0.00293).
- **The sine-component leaf measurement** (§C.1) drew 480 leaves (f[1], the Y calls).
  - **Against 08's declaration** (the leaf's `budget_err`, e′₀₈): 207 bounded, 0 understate, 273 undecided. The largest
    decided ratio is 0.224.
  - **Against D + |K − Q| alone:** 12 leaves understate, up to 9.16. On each of them `budget_err` is 5.7–129 × D + |K − Q|.
  - **K against Q:** 64 K closer, 101 Q closer, 315 undecided.
  - The user accepted the sine agent's deviations 10 and 11 (2026-12-08). Nothing is re-run.
- **No stop** of §8 or §C.1 arose.

The setup:
- **Code:** `51ed6f69` (VKDH5). Its parent `d4056584` holds 07d's code.
- **Worktree:** `SecondaryGWKit-lpf08-2fe8c43`, detached at `2fe8c438`. It was clean with `--ignored` at every check and
  at the end.
- **Main checkout:** `28ebaf07`, clean.
- **Dates:** 2026-12-02 to 2026-12-07 (UTC).

## The user's words at the stops (relayed by the laptop session)
- **Dispatch:** the Part C dispatch, and "Try again" after the rehearsal agent's usage-limit break.
- **Stop 1:** "Yes, please continue".
- **Stop 2:** "Yes, please accept these readings and launch the census".
- **Stop 3:** "Yes, please go ahead with your proposed six steps". The six steps:
  1. X10;
  2. X1;
  3. X8, where any of the first three failing is a stop;
  4. X2–X9;
  5. the review, with references for the calls moved past the sum;
  6. the sine-component leaf measurement.
- **The sine agent's questions:**
  - "Yes, please send those answers, as you recommend. Fix the naming error at the records commit."
  - "As Part A: settled+decided", on what "scored" means.
  - "Launch now", for the run beside the KYLoopTransport job.
- **The final report:** "Yes, accept both and start the copy-back", accepting the sine agent's deviations 10 and 11
  (2026-12-08). Nothing is re-run.

## Protected inputs (`checks/`, `scripts/hash_protected.sh`)
Hashed before dispatch, at stop 2, at stop 3 and at the end.
- **4,458 recorded files,** all OK each time:
  - R33's store (5 files);
  - 07d's census run directory (149) and its K0 run directory (5);
  - A3 v2's scratch copy (5);
  - VKDH5's 4,294 replay records.
- **61,913 further files.** The listing (`67089a25…`) is byte-identical at every check, with no `-wal` or `-shm` file.
  These are:
  - R29–R32 and A3 v2;
  - 07's to 07c's census run directories;
  - refs7's and diag5's run directories;
  - 08's `measurement/` and `measurement-add/`.

At the end (`checks/protected_final_summary.txt`, 2026-12-07 11:25:57–11:26:41Z), after every agent had finished: the
4,458 all OK, the 61,913 byte-identical (listing `67089a25…`), and no `-wal` or `-shm`. Each agent also hashed its own
inputs before and after, and found them equal.

## R34 against R33 (`rehearsal/`; my checks in `stop1/notes.md`)
- **The run:** `levin-phase-floor-08-r34-08-20261202T103054`, `done`, exit 0, 10:30:54Z–11:26:13Z.
  - Its argv equals R33's except the five names.
  - Its fingerprint is `1b332ffa…`. My re-run without `--write` gives the same, with no problems.
- **S0′ holds:** `git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'` lists only `CLAUDE.md`. I re-ran it myself.
- **Outside `QuadSourceIntegral`** (my readers, 07d's stop-1 readers copied unchanged):
  - 360,462 value-table rows are identical;
  - the remaining differences are of the four volatile kinds only.
- **Inside it:**
  - 864 rows: 328 identical, 536 moved;
  - `total_converged` neither gained nor lost;
  - no record's `converged` flipped;
  - no row moved past the sum of its two abserrs.
  - Four group records moved past the sum of their abserrs (1.019–1.145), each in a row that holds S3.
- **§9.3.4's row prediction holds** (the agent's replay, `levin-phase-floor-08-r34-replay-20261202T135335`, which
  reproduces 13,177 of 13,177 Levin records and 864 of 864 rows):

  | | a call with a knot check | no call with one |
  |---|---|---|
  | rows moved | 536 | 0 |
  | rows unmoved | 25 | 303 |

- **S3 holds, exactly:** 864 scored, 0 violations, largest 0.0447. 21 rows declare less, and none of them fails S3.
- **S1 holds:** 12 of 12, largest 0.0477 (w10).
- **S2 holds:** 5.66e-5 and 1.57e-4 (R33's were 0.0186 and 0.167).
- **S4 holds:** 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4. Each block was given 7 knots and none was checked.
- **The readers** on R34 exit 0, 6 of 6, and leave the store unchanged.
- **The lock** was released at 15:04:10Z, with no Ray process left (`checks/lock_after_rehearsal.txt`,
  `checks/ray_processes_after_rehearsal.txt`).

## X0 (stop 2; `stop2/notes.md`)
- **(1) The parent's code is 07d's,** as S0′.
- **(2) The harness at the parent reproduces 07d's census.**
  - My own re-runs of `h-1e-7-1-14039` and `h-1e-8-3-37323` equal 07d's census in every Levin call and in both totals.
  - Their knot counts are absent, never 0.
- **(3) The instrument changes nothing.**
  - The quiet unit is `h-1e-8-1-14543`, chosen by calls. This is reading 2.2, the agent's deviation 6, STRUCTURALLY
    REQUIRED, which the user accepted.
  - The unit where the fix acts is `h-1e-8-0-33853`.
- **(4) The new code is deterministic.** I ran `h-1e-8-0-34019` twice at h.
  - Both runs are identical, and equal the agent's K0 record.
  - Its 13 untouched calls equal 07d's.
  - Its call #1 is K0's one newly unconverged call.
- **(5) The projection:** 132,046 s central and 148,666 s at the highest margin.
  - My crude check from the K0 walls gave 154,093 s, within 48 h.
- **`census/state/predictions.md`:** `aea91290…`, mode 0444, written before the census and unchanged at the end.
  - Its six verbatim blocks equal the prompt's lines (`stop2/predictions_verbatim.txt`).

## The census
Run `levin-phase-floor-08-census-20261202T184219`:
- `done`, exit 0, from 2026-12-02T18:42:19Z to 2026-12-04T08:48:59Z (137,200 s, 38.1 h);
- 18,560 of 18,560 units, 0 in error, 0 over budget, `stderr.log` empty;
- checkpoint `8817b441…`, 3,775,913,334 bytes.

The registry records `git_head` 28ebaf07, because the driver's cwd is the main checkout's `var/`. This is the agent's
deviation 9. The workers' own records show h at `2fe8c438`.

## X1–X10: the review reader's re-score (`final/`)
These readers are independent of the census agent's. They are 07d's review readers, copied and marked "prompt 08", each
with its diff in `final/diffs/` and its SHA-256 in `final/sha256.txt` (57 files). They work from their own byte index
and extract of 08's checkpoint (`extract_08.jsonl`, `234c0b4e…`). The before is 07d's review's extract (`4515eb51…`).

| | Verdict | The reader's numbers | Agent's |
|---|---|---|---|
| **X10** (`stop3_x1_x8_x10.out`) | holds | 289,482 calls, every list given equal to the readers' (lengths, SHA-256s, no reader error). 0 calls given no list; 0 reversed spans, recomputed from the `x_span` hex. 126,976 empty lists, all analytic | same |
| X10, independent (`x10_independent.out`) | holds | 24 calls drawn with seed 804081204, fixed before the draw. Each list was read by the reader's own closure walk of Part A″'s captured integrands. All 24 equal the census's SHA-256 and `knots_lists_add.json`, and every region's count of knots inside equals the pickle's | — |
| **X1** | holds | 194,859 untouched calls, all equal to 07d's in the five outputs (1e-7: 88,187 analytic and 9,185 group; 1e-8: 88,181 and 9,306). 5,242 untouched rows, all with equal totals (4,430 with no Levin call; 812 with Levin calls). 0 calls missing a count | same |
| **X8** | holds | 4,294 files, each matching the KEPT list. 4,293 scored over 4,278 distinct census calls (1,323 acted, 2,970 untouched), all equal in the five outputs, the counts and the list SHA-256. `R:r31` names `r32:h-1e-7-3-122` and is set aside | same |
| **X2** (`x235.out`) | holds | 0 returned Levin leaves hold a sign change. 3,122 calls have one, all in CC leaves (2,734 `ends` listings) | holds (the agent tallies the window leaves instead: 1,682 / 526 / 526) |
| **X3** | holds | 0 violations; 784 phases skipped, all `zero_rate`, none with a sign change | holds (30,205 scored, a denominator the reader does not form) |
| **X4** (`x4x6.out`, `x4_summary.out`, `x4_tie.out`) | holds | 930 scorings over 508 distinct calls; **0 converged and dishonest**. Part A″'s set: 492 scored, all ratios ≤ 1, `c-1e-8-3-13490-2` unconverged at 0.0035. The same calls at 07d: 480 honest, 12 dishonest. Largest converged ratio 0.8878 (`h-1e-7-1-35390` a15) | 491 honest + 1 unconverged; largest 0.888; the agent leaves U4's 6 unscored by the agreement rule, all honest in the reader's |
| X4 carriers (§9.3.4) | as predicted | R2-28 0.000132 / 0.000133 (07d 1.10). `R:a:W2-0-12977-5` 0.00033 / 0.00215. refs7's seven at both rtols 9.90e-7 to 0.00072. (Rb) `h-1e-*-2-21710` #3 6.36e-5 (07d 1.097) | same |
| **X5** | holds | 0 CC solves with a Levin half, 0 non-forced partitions, 0 guarded regions; 16,340 forced (07d 16,340) | same |
| **X6** | holds | 24 of 24 honest and converged; 1.64e-6 to 0.00137 (07d 1.81e-5 to 0.964) | same |
| **X7** (`x7.out`) | holds | 2,484 of 2,484 pairs with r_g ≤ 1; largest 0.1104 (07d 0.433); 3 pairs with an unconverged member | same |
| **X9** (`x9.out`) | holds | 1,520,517 returned trusted Levin leaves over ≥ 1 knot. Every one is re-solved, declares D + \|K−Q\| (T by hex) and has the right value kind. Its own D′ equals `knot_D_08` by hex on all 1,597,384 re-solved returned leaves | same in every band |

Two further checks:
- **X4's references and call mapping together:** on all 498 rows of Part A″'s set, the reader's ratio at 07d's census
  equals Part A″'s `by.tree.ratio`, and its ratio at 08's equals `by.VKDH5.ratio`.
- **The 40 analytic calls given knots and newly referenced** are all honest, the largest 0.562. These are the
  sine-component calls of Part A″'s set.

## Where the fix acts (descriptive; the two recounts agree)
**Acted calls** (`num_knot_checks` > 0), 1e-7 / 1e-8:
- group: 28,140 / 28,019 of 37,325;
- J: 9,663 / 9,667 of 53,708;
- Y: 9,566 / 9,568 of 53,708.

**By knot band**, checks / values / interval solves (1e-7; 1e-8 is within 4 % in every cell):

| Kind | 1–4 | 5–19 | 20–59 | 60+ |
|---|---|---|---|---|
| group | 179,632 / 0 / 698,899 | 367,507 / 367,507 / 4,318,686 | 140,386 / 140,386 / 4,413,341 | 86,595 / 86,595 / 10,513,967 |
| J | 9,956 / 0 / 36,458 | 3,160 / 3,160 / 24,156 | — | — |
| Y | 9,865 / 0 / 35,974 | 3,011 / 3,011 / 23,001 | — | — |

- At 1–4 knots the leaf keeps Q, so it returns no value of its own.
- **X9's population by band** (both rtols):
  - group: 341,235 / 724,287 / 268,317 / 141,079;
  - J: 16,904 / 6,208;
  - Y: 16,579 / 5,908.
- **Outside X9's population:** 76,867 re-solved leaves returned floor-limited (group 70,472, J 3,126, Y 3,269).
- **Share of a call's abserr declared by its re-solved leaves:** median 0.958 / 0.915 for group calls, and 0.004–0.005
  for analytic calls.
- **Analytic calls with abserr unchanged:** 35,801 of 38,464 acted analytic calls keep their abserr bit-identical to
  07d's. This is the census agent's issue 3, and was first seen as R34's 25 unmoved rows.

## Convergence against 07d's
- **7 newly unconverged,** all 1e-8 group calls just over their request. Their regions and depth are as at 07d:

  | Call | abserr / request | checks / values / solves |
  |---|---|---|
  | 0-2281 #2 and #3 | 1.000222 | 33 / 27 / 1,345 |
  | 0-34019 #1 | 1.000031 | 34 / 24 / 408 |
  | 0-38941 #4 | 1.003268 | 49 / 30 / 1,129 |
  | 1-35228 #4 | 1.000102 | 28 / 19 / 532 |
  | 3-34155 #4 | 1.004734 | 44 / 26 / 485 |
  | 3-38797 #4 | 1.000843 | 53 / 26 / 1,506 |

- **3 newly converged:** 0-12720 #4, 1-10926 #6 and 3-38017 #4. These are three of 07d's ten newly unconverged
  (its mechanism (C), node-limited).
- **Unconverged under both codes:** 1 at 1e-7 and 12 at 1e-8.
- **Rows' `total_converged`:** 3 gained, 6 lost.
- **abserr against 07d's:**
  - untouched calls: 1.0;
  - analytic acted calls: median 1.0, max 1.41;
  - group acted calls: median 1.006–1.007, min 0.235, max 22.5.

## The calls moved past the sum, and who understates (`refs8/`, `refs8_check/`)
- **The calls.** 55 group calls (18 at 1e-7, 37 at 1e-8), all converged under both codes, moved by 1.001–8.245 × the
  sum.
  - The reader's list (`final/compare_moved_past_sum.out`) and mine (`refs8_check/score_refs8_own.py`) are each the
    agent's 55, call for call.
  - Rows: 4 move past 07d's `total_abserr`, by 2.87 and 2.82 (0-33843 and 0-34030 at both rtols).
- **The run:** `levin-phase-floor-08-refs8-20261204T103124`, by the refs8 agent with refs7's method:
  - `done`, 160 of 160 commands exit 0, 3 h 11 m against 2.68 h projected, Ray-free;
  - 55 captures at h, each checked bit for bit against 08's census;
  - 54 integrands, one read once for its 1e-7/1e-8 twin, with the identity shown;
  - split FCC r1/r2 on all; QAWO r1/r2 where projected at 30 minutes or less (2 r2 readings dropped).
- **My own scorer** (`refs8_check/score_refs8_own.out`) is independent of the agent's, and agrees with it on every call.
  - It checks every reading's tool hash, input hash and QAWO fields: 0 problems.
  - The reference is fccsplit-r2, with the spread taken exactly.
  - **55 of 55 decided** (spread/|Δv| ≤ 7.5e-5).
  - **07d understates on all 55:** |v − ref|/abserr from 1.676 (`h-1e-8-0-33699` #4) to 22.38 (`h-1e-*-0-34030` #1),
    median 3.08.
  - **08 is honest on all 55:** at most 0.00293 (`h-1e-8-1-35368` #4).
  - On every call (v07d − ref)/|Δv| is ±1 to within 0.0019: 08's value sits on the reference, and 07d's is off by the
    whole move.
- **What it adds.** Five of the 55 are refs7's 07d understatements. **The other 50 are further 07d understatements on
  converged census calls,** not referenced before. None of the 55 is a new dishonesty at 08.
- **The largest:** the fast `G+r` group, `h-1e-*-0-33843` #1 (21.1) and `h-1e-*-0-34030` #1 (22.4), at
  k = 3.05e7/Mpc.

## The sine-component leaf measurement (`sine/`, §C.1, `[08-addendum-k-unmeasured-on-sine-component-leaves]`)
This is Part A's B-M measurement of K and Q against a leaf reference: 07d Part A′'s v4, else the 48-point rule. It is
taken on the trusted Levin leaves of 08's census's Y calls, whose knots are on f[1] (the prompt's "sine component"; see
observation 3). It uses the knots the census supplied.

**The agent and the run:**
- **Seed:** 203309421, written before the draw. Each stratum's whole seeded order was saved before any solve.
- **Component:** read per call by Part A″'s reader. f[1] only, on all 2,353 captured calls.
- **Projection:** 3.8 h on an idle machine, against the 12 h stop.
- **Run:** `levin-phase-floor-08-sine-run-20261207T092949`, beside the KYLoopTransport job, on the user's "Launch now".
  - `done`, 42 of 42 commands exit 0, 09:29:49Z–11:16:04Z (1 h 46 m), Ray-free.
- **Captures:** 2,064 units, 2,353 calls, each equal to 08's census in all nine fields, the blob SHA-256 and the knots
  SHA-256.
- **Leaves:** all 480 drawn leaves reproduce, and each re-formed K, Q and m equals the census's by hex.
- **Batches:** batch 1 drew 288 leaves.
  - Top-up 2 drew 192 more, positions 48–143 of the two 60–10³ strata.
  - Top-up 3 drew none: the scored shares were 4.2 % and 9.7 %, both under 10 %.
  - The two 60–10³ strata end below 40 scored and are reported with their counts.
- **References:** every drawn leaf settled. ref48 442, ref48 inside `one_leaf` 9, v4 26, and v4 where ref48 still
  moved at 2,048 3.

**The tables** (`sine/out/tables/tables_sine.md`). Each declaration cell is bounded / understates / undecided, then the
largest decided |te|/decl, over every settled leaf:

| stratum (knots \| V/π) | drawn | scored | vs e′₀₈ | vs e′₀₈ + \|K−Q\| | vs D + \|K−Q\| | K / Q closer / undecided |
|---|---|---|---|---|---|---|
| 1-4 \| 10-20 | 48 | 48 | 48/0/0; 0.0967 | 48/0/0; 0.0905 | 47/1/0; 1.11 | 14/28/6 |
| 1-4 \| 20-60 | 48 | 43 | 43/0/5; 0.143 | 43/0/5; 0.141 | 39/1/8; 3.63 | 11/18/19 |
| 1-4 \| 60-10³ | 144 | 6 | 6/0/138; 0.152 | 6/0/138; 0.150 | 0/2/142; 9.16 | 0/0/144 |
| 5-19 \| 10-20 | 48 | 48 | 48/0/0; 0.0457 | 48/0/0; 0.0425 | 48/0/0; 0.471 | 22/23/3 |
| 5-19 \| 20-60 | 48 | 48 | 48/0/0; 0.0723 | 48/0/0; 0.0711 | 45/2/1; 3.51 | 16/23/9 |
| 5-19 \| 60-10³ | 144 | 14 | 14/0/130; 0.224 | 14/0/130; 0.193 | 7/6/131; 2.67 | 1/9/134 |
| **all** | 480 | 207 | **207/0/273**; 0.224 | 207/0/273; 0.193 | **186/12/282**; 9.16 | 64/101/315 |

- **What "scored" means.** The agent's deviation 10: a leaf is scored when it is settled and its verdict against e′₀₈
  is decided. On the user's word, this is "As Part A: settled+decided".
- **e′₀₈ against the literal form.** e′₀₈ is 08's `budget_err`, which already holds D + |K − Q|. The literal
  e′ + |K − Q| adds |K − Q| a second time, and D + |K − Q| leaves out `budget_err`'s other terms.
- **The noise-floor screen** (the agent's deviation 11) moves one undecided leaf to "at the noise floor". It changes no
  decided verdict.
- **The returned value against the other:** 85 closer, 80 farther, 2 the same, 313 undecided.
- **Why so much is undecided at 60–10³.** There the reference's eps is about 10¹¹ × e′₀₈ (median), so most leaves
  cannot be decided. Part A's f[0] analytic leaves at 60–10³ show the same picture: 5 and 11 of 144 bounded.
- **Not sampled:** 8,586 f[1] leaves at V/π ≥ 10³ were counted only.
- **The f[1] population against f[0]** is nearly equal in every band (T3).
  - The census agent's J/Y split agrees with the per-component reading: the Y calls' knots are on f[1], and the J calls'
    on f[0].

**My check** (`sine_check/rescore_sine_own.py`, `.out`, `notes.md`) is independent of the agent's `tables_sine.py`.
- It re-forms every verdict in exact Fractions from the leaf records' census hex values and final references. Every
  cell above equals the agent's, and each leaf's verdicts equal the worker's.
- The value returned is K at 5 or more knots, else Q, on every leaf.
- `knot_term_08` is |K − Q| exactly; `declared_resolution` is fl(D + |K − Q|); and `budget_err` ≥ D + |K − Q| on every
  leaf.

**The 12 leaves where D + |K − Q| understates:**
- They are in 12 calls: `h-1e-7-1-11272` #14, `h-1e-8-2-21680` #14, `h-1e-7-1-35471` #18, `h-1e-8-2-21860` #18,
  `h-1e-7-3-944` #18, `h-1e-8-3-1212` #16, `h-1e-8-2-35063` #16, `h-1e-8-3-13806` #16, `h-1e-8-1-11141` #16,
  `h-1e-7-0-2240` #16, `h-1e-8-2-38634` #16 and `h-1e-8-1-11154` #16.
- They have 3, 4 or 6 knots, and ratios from 1.11 to 9.16.
- On each, e′₀₈ is 5.7–129 × D + |K − Q|, and the ratio against e′₀₈ is 0.0086–0.224.
- So on the f[1] leaves, **08's declaration is honest on every decided leaf only because of `budget_err`'s terms beyond
  D + |K − Q|.** This is not attributed. It bears on `[08-addendum-k-unmeasured-on-sine-component-leaves]`, whose
  measurement this is.

## Cost
- **R34:** 55.3 min against R33's 27.9. The `QuadSourceIntegral` stage took 53 m 4 s against 25 m 41 s (2.07×), with
  1.002× the summed regions.
- **The census:** 137,200 s (38.1 h).
  - That is 1.039 of the central projection, inside the highest margin, and 1.727× 07d's 79,457 s.
  - §9.3.3 estimated about 49 h.
  - Regions are 1.0011× 07d's; summed unit wall is 2.085× (2.121 at 1e-7, 2.051 at 1e-8).
  - The largest unit took 88.7 s (`0-12783@1e-8`), against 74.8 s at 07d.
- **refs8:** 3 h 11 m.
- **The sine run:** 1 h 46 m (projected 3.8 h on an idle machine).
- **Disk:** 71 GiB free at stop 3, down from 86 GiB at dispatch.

## The agents
- **The rehearsal agent:** 8 deviations, all accepted.
  - 1, 6 and 7 are STRUCTURALLY REQUIRED: `s0prime.py`'s tree checks rewritten for 08's commits; the replay's knot
    counts; S4 comparing keyword arguments without `knots`.
  - 3 is UNINTENDED DRIFT, corrected.
  - The rest are IMPLEMENTATION CHOICEs.
- **The census agent:** 17 deviations, all accepted.
  - 1, 2, 6 and 9 are STRUCTURALLY REQUIRED. 6 is the quiet unit, accepted by the user.
  - 8 and 12 (failed attempts, each re-run) are UNINTENDED DRIFT, harmless.
  - The rest are IMPLEMENTATION CHOICEs.
- **The review reader:** 10 deviations, all accepted.
  - 1–4 are first attempts, each kept and re-run (UNINTENDED DRIFT, harmless). The first is X10's independent route
    missing the J calls' `f[0]` = `Levin_f`.
  - 6 and 7 are STRUCTURALLY REQUIRED: `ray.cloudpickle` imported to unpickle captures, with no Ray started; the X10
    draw from Part A″'s captured calls.
  - The rest are IMPLEMENTATION CHOICEs.
- **The refs8 agent:** 15 deviations, all accepted.
  - 3 and 4 are STRUCTURALLY REQUIRED.
  - 1, 2 and 6 are UNINTENDED DRIFT, each stopped before writing or redone.
  - 10 is the 14,400 s backstop, on my word.
  - The rest are IMPLEMENTATION CHOICEs.
- **The sine agent:** 24 deviations.
  - 12 is STRUCTURALLY REQUIRED (the user's word): v4 and ref48 split at the census's knots.
  - 7, 9, 15, 17, 18, 22 and 23 are UNINTENDED DRIFT, each harmless and re-run or corrected.
    - 7 is a `git status` run in the worktree without `--no-optional-locks`. It can refresh the index's stat cache, and
      it breaks the brief's git rule. The worktree is still clean at `2fe8c438`.
  - The rest are IMPLEMENTATION CHOICEs.
  - **10** ("scored" decided against e′₀₈) and **11** (the noise-floor screen on K against Q) are **accepted on the
    user's word**, "Yes, accept both and start the copy-back" (2026-12-08). Nothing is re-run. The tables carry each
    form side by side. The run's top-up and ref48 decisions were taken on e′₀₈.

**Issues proposed (none opened here; for the laptop and the board):**
- **The rehearsal agent** (`rehearsal/issues.md`):
  1. analytic calls re-solved on their knots that keep their abserr bit-identical;
  2. QuadSourceIntegral's stage at 2.07×;
  3. 48 group records and 21 rows declaring less.
- **The census agent** (`census/issues.md`):
  1. the seven newly unconverged 1e-8 group calls;
  2. the 55 calls moved past the sum;
  3. 35,801 of 38,464 analytic acted calls with abserr bit-identical;
  4. 76,867 floor-limited re-solved leaves outside X9's population;
  5. four untouched rows differing only in the harness's diagnostics;
  6. the cost.
- **From refs8:** 50 further 07d understatements on converged census calls, all repaired at 08 (observation 3). QAWO's
  cost model under-projected its longest reading by 2.5× (observation 5).
- **The sine agent** (`sine/issues.md`): none. Its stop-1 naming issue was dropped on the user's word. What its tables
  show is in its log's observations: the 60–10³ strata mostly undecided, and the 12 D + |K − Q| understatements.

## Observations
1. **R34's two-fold QSI stage cost carried into the census** (unit wall 2.085×) with regions nearly unchanged. The extra
   work is the knot-interval solves: about 20 million per rtol on group calls.
2. **The census agent's report slip at stop 2** ("15" for the 10 untouched calls given a non-empty list in the quiet unit).
   The agent explained it, and its record was right.
3. **The naming of the "sine component".** `adaptive_levin_sincos` integrates f[0] sin θ + f[1] cos θ. The population
   called the sine component (f[0] = 0, knots on f[1]) therefore multiplies cos θ. The user ruled that this is not an
   issue, that the laptop fixes the prose at the records commit, and that the population is named by index here.
4. **Nine re-solved leaves record no declared resolution** (NaN). They are floor-limited, outside X9's population, and
   in three calls unconverged under both codes: `h-1e-*-0-14051` #6 and `h-1e-8-0-14312` #5.
5. **After 08** (note §0 item 7): A3 v2's scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/` can be retired.
   That is for the user and the laptop; I did not touch it.

## State at the end
- **The lock** is free, and no Ray process of `/tmp/ray-sgk` is running (`checks/lock_final.txt`,
  `checks/ray_processes_final.txt`). The file's first line is my own failed command: `status` takes no `--project`.
- **The registry** holds 136 runs, all finished (`checks/registry_final.txt`).
- **The worktree** is at `2fe8c438`, with `status --short --ignored` empty. **The main checkout** is at `28ebaf07`,
  clean (`checks/worktree_final.txt`, `checks/main_final.txt`).
- **Scope** (`checks/scope_final.txt`): since the dispatch marker, only these were written:
  - `var/levin-phase-floor-08/rehearsal/`, `census/` and `review/`;
  - R34's five store files;
  - the r34, r34-replay, k0, census, refs8-capture, refs8 and sine-run run directories, and R34's launch log.
- **Disk:** 66 GiB free.
- **Nothing is committed.** The copy-back and the records commit are the laptop's (§C.4). The agents list what stays on
  the Mac Studio in their `KEPT_ON_MAC_STUDIO.txt` files, and what copies back in their `COPY_BACK.txt` files.
