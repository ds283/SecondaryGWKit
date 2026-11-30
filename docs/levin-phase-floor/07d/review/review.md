# levin-phase-floor 07d Part C: the Mac Studio orchestrator's review (§C.2)

**Pass.** R33's S0′–S4 hold, and the census's Z0–Z8 hold. My own readers re-scored each one, independently of the
rehearsal and census agents' scripts.
- **R2-28** is converged and dishonest at 1.1001 of its abserr at both rtols, as §9.4.5 predicted. It is reported against
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`, assigned to 08.
- **No stop** of §8, §9.4.7 or §C.1 arose.

The setup:
- **Code:** `2e6fee05` (V93T10); its parent is `ca1d8cfa`, whose code is `67b5af74`'s.
- **Worktree:** `SecondaryGWKit-lpf07d-80804e7`, detached at `80804e75`. It was clean with `--ignored` at every check and
  at the end.
- **Main checkout:** `28ebaf07`, clean.
- **Dates:** 2026-11-25 to 2026-11-26 (UTC).

## The user's words at the stops (relayed by the laptop session)
- **Dispatch:** "The Mac Studio is free; dispatch Part C".
- **Review records:** "Yes, it can write its review records there" (this directory).
- **Stop 1:** "Yes, continue the rehearsal agent through S1–S4 and release".
- **Stop 2:** "Yes, accept the Z0(3) reading and launch the census".
- **Stop 3:** "Yes, go ahead with Z1 and Z8, then scoring".

## Protected inputs (`checks/`, `scripts/hash_protected.sh`)
They were hashed before dispatch, at stop 2 and at stop 3.
- **4,379 recorded files,** all OK each time:
  - R32's store;
  - 07c's census run directory (149 files);
  - A3 v2's scratch copy;
  - V93T10's 4,220 replay records.
- **80,983 further files.** The listings are byte-identical across the three checks, with no `-wal` or `-shm` file.
  - R29's, R30's and R31's stores, and A3 v2;
  - 07a's and 07b's census run directories;
  - 07d's `measurement/` and `measurement-a2/`;
  - 07c's `compare_census_calls.calls.jsonl`.

The census agent hashed its own inputs before, at stop 2, after the census and at the end, and found every one EQUAL.

## R33 against R32 (`rehearsal/`)
The rehearsal had already passed at stop 1; `rehearsal/notes.md` holds its review.
- **The replay of R33's records** (run `levin-phase-floor-07d-r33-replay-20261125T085632`) matches R33's store
  (`rehearsal/replay_check_own.txt`):
  - 864 of 864 rows;
  - 3,105 of 3,105 group records, 710 of them twins resolved by the group label;
  - 10,072 of 10,072 analytic blocks.
- **The four counts** in R33:

  | Calls | CC solves | Gate route changes | Noise term set | Resampled |
  |---|---|---|---|---|
  | Group | 568,477 | 89,036 | 513,022 | 0 |
  | Analytic | 78,415 | 13,149 | 4,256 | 0 |

- **S3 holds, exactly** (`rehearsal/s1234_exact.txt`, Fractions):
  - rows: 571 moved, 0 violations, largest ratio 0.0369;
  - group records: 0 violations, largest ratio 0.737.
- **S1 holds:** 12 of 12; the worst is 0.0586 (w06).
- **S2 holds:** 0.0186 and 0.167.
- **S4 holds:** 1.31e-4, 4.12e-4, 2.21e-5 and 4.69e-4.

The lock was released at 09:39:23Z with no Ray process left. R32 is unchanged.

## Z0 (stop 2; `stop2/notes.md`)
- **(1) The parent's code is 07c's,** as S0′: the diff from 07c's code lists only `CLAUDE.md`.
- **(2) The harness reproduces 07c's census:** 100 of 100 K0 units at the parent are bit-identical to it (2,110 calls).
  - My re-runs of `h-1e-7-3-1040` and `h-1e-8-0-12617` at the parent also equal 07c's census.
  - Their four counts are absent, never 0.
- **(3) The instrument changes nothing,** on both units:
  - `h-1e-7-0-12851`, where the change acts;
  - the quiet unit `h-1e-7-2-1634`, whose 20 analytic calls are untouched and 3 group calls acted.

  The quiet unit is the agent's deviation 4 (STRUCTURALLY REQUIRED), which the user accepted. No unit with a Levin
  call is untouched in every call.
- **(4) The new code is deterministic:** `h-1e-7-0-12851` run twice is identical.
  - My re-runs: `h-1e-8-0-13772`, run twice, is identical.
  - It equals the agent's K0 record.
  - Its 4 untouched calls equal 07c's.
- **(5) The projection:** 81,345 s central and 86,663 s at the highest margin.
- **`state/predictions.md`:** `4a79e565…`, mode 0444, written at 10:30:34Z, before the census.
  - Its four copied blocks equal the prompt's lines 736–761, 1162–1199, 1236–1240 and 782–786.
  - It is unchanged at the end.

## The census
Run `levin-phase-floor-07d-census-20261125T131837`:
- `done`, exit 0, from 2026-11-25T13:18:37Z to 2026-11-26T11:22:54Z (79,457 s);
- 18,560 of 18,560 units, 0 in error, 0 over budget, `stderr.log` empty;
- checkpoint `529ed915…`, 3,414,675,409 bytes;
- every worker ran module `90e2cd3a` from h at `80804e75`, with no variant and no Ray.

The registry records `git_head` 28ebaf07 for the driver, because the driver's cwd is the main checkout's `var/`. This
is the agent's deviation 11. The workers' own records show h at `80804e75`.

## Z1–Z8: my re-score (`final/`)
My readers are listed with their SHA-256 in `final/sha256.txt`. They work from my own byte index and extract of 07d's
checkpoint (`final/scripts/build_index.py`, `extract.py`). The before is 07c's review's extracts of 07c's and 07b's
censuses, read-only, with SHA-256s as 07c's review records.

| | My verdict | My numbers | Agent's |
|---|---|---|---|
| **Z1** (`stop3_z1_z8.out`) | holds | 67,497 untouched calls, all equal to 07c's in the five outputs: 31,182 analytic and 2,574 group at 1e-7; 31,182 and 2,559 at 1e-8. The 4,430 rows untouched in every call all equal 07c's totals; each has no Levin call. 0 calls lack a count | same |
| **Z8** (`stop3_z1_z8.out`) | holds | 4,219 records over 4,204 distinct census calls, all equal in the five outputs (3,624 acted, 595 untouched). The record `R:r31` names R32's `r32:h-1e-7-3-122`, not a census call, and is set aside. Each record's `census` field equals 07c's call at the key its header names | same |
| **Z2** (`z235.out`) | holds | 0 returned Levin leaves holding a sign change; 3,122 calls with a sign change, all CC leaves (2,734 `ends` listings) | holds |
| **Z3** (`z235.out`) | holds | 0 violations; 784 phases skipped, all `zero_rate`, none with a sign change | holds |
| **Z4** (`z4z6.out`) | holds | 432 scorings, 426 distinct calls (190 + 122 + 120 (Rt/Ra)). Converged and dishonest: only R2-28's four entries, 1.1001226 (1e-7) and 1.1001241 (1e-8). Unconverged: `c-1e-8-3-13490-2` (0.0035). Largest otherwise 0.9644 (`R2-08~o`; 07c's census 0.8051). (Rt)/(Ra): 120 of 120 honest, largest 0.8878 | same verdicts; the agent leaves 6 calls unscored by Part A's agreement rule, all honest in mine |
| **Z5** (`z235.out`) | holds at 10π | 0 CC solves with a Levin half, 0 non-forced partitions, 0 guarded regions; 16,340 forced partitions (07c 18,238) | same |
| **Z6** (`z4z6.out`) | holds | 24 of 24 honest and converged, largest 0.9637 (07c's census 0.828) | same |
| **Z7** (`z7.out`) | holds | 2,484 of 2,484 pairs with r_g ≤ 1, largest 0.4330 (row 3-34923 #1; 07c 0.4671); 3 pairs have an unconverged member | same |

Further checks:
- **`R:a:W2-0-12977-5`** (`z4_regression_extra.out`) is honest at 0.04976 against 0.0498 predicted. All 296 scored calls
  of Part A's regression sets were scored the same way; only R2-28's four entries are dishonest.
- **Every Part A ratio taken at 07c's census** equals Part A's `by.tree.ratio`. That ties each reference and each call
  mapping together.

## Where the change acts, routes and convergence (descriptive; my recount agrees with the agent's)
- **Acted calls:** 221,985 of 289,482 (76.7%).
  - Clenshaw–Curtis solves: 13,698,101.
  - Noise term set: 11,610,586 (84.8%).
  - Resampled: 0.
- **Route changes:** 2,343,980 regions in 194,400 calls, all Levin → Clenshaw–Curtis.
- **`converged` against 07c's** (group calls only; analytic calls all stay converged):
  - 10 newly unconverged, 1 at 1e-7 and 9 at 1e-8, all budget misses;
  - 172 newly converged;
  - unconverged calls fall from 178 to 16.
- **Against 07b's:** 10 newly unconverged (the same ten) and 365 newly converged.
- **Rows' `total_converged`:** 124 gained and 10 lost.
- **Values moved past the sum of the two codes' abserrs:** 7 group calls, all converged under both, by 1.02–2.21×.
- **Row totals:** 13,582 differ from 07c's; 14 move past 07c's `total_abserr`, the largest by 1.111× (0-10462 at both
  rtols).

## Cost
- Wall: 79,457 s (22.07 h). That is 0.977 of the central projection, 1.844× 07c's census, and below §9.4.4's central
  figure of about 28 h.
- Regions: 0.904 of 07c's.

## The agents
- **The rehearsal agent:** 21 deviations, all accepted.
  - Deviation 1 (the wrong launcher named in my dispatch) is my error.
  - Deviations 3 and 13 were UNINTENDED DRIFT, redone and harmless.
- **The census agent:** 22 deviations, all accepted.
  - 4 (the quiet unit) and 11 (the registry's head) are STRUCTURALLY REQUIRED.
  - 14 (two failed attempts, re-run) is UNINTENDED DRIFT, harmless.
  - The rest are IMPLEMENTATION CHOICEs.
- **Issues proposed by the census agent** (`census/issues.md`):
  1. the noise term inflating declarations up to 57,180×;
  2. the seven calls moved past the sum;
  3. the ten budget misses;
  4. the largest honest ratios rising toward 1;
  5. unit-level clauses being vacuous;
  6. `route_07a.min_margin_6pi_same` now reading 10π.
- **Issues proposed by the rehearsal agent:** see `rehearsal/issues.md`.

## Observations
1. **My Z1–Z8 readers are 07c's review's,** with these changes:
   - copied and marked "prompt 07d": `build_index.py`, `extract.py` and `z235.py`;
   - rewritten after 07c's: `stop3_z1_z8.py`, `z7.py` and `z4z6.py` (adapted from `y4y6.py`, adding (3) Rt/Ra);
   - new: `z4_regression_extra.py` and `moved_past_sum.py`.
2. **Z4's largest converged ratio** outside R2-28 rose from 0.805 to 0.964. Z6's rose from 0.828 to 0.964. Neither is
   attributed (the dispatch), and both stay below 1.
3. **`R:a:W2-1-2174-2~o`** rose from 0.0013 at 07c to 0.330. It is honest, and descriptive only.
4. **The ten newly unconverged group calls** (`final/newly_unconverged.md`, asked by the laptop) are unreferenced. Three
   mechanisms account for them:
   - **(A) Six calls (14051 at both rtols, 14312, 12660, 12858, 33925): every leaf is floor-limited** under the noise
     term. The round-off term is 0.86–1.17 of abserr, and the declarations on unchanged CC intervals rose 3.5–8.5×.
   - **(B) 11248 #4: one chase-stopped CC leaf** declares max(residual, δ₁)/(1 − r) at r = 0.99974. That is
     `[07c-stopped-leaf-declaration-overstates]`, assigned to 08.
   - **(C) Three calls (12720, 10926, 38017): node-limited stops** at 1.0002–1.0006 of the request. That is
     `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`.

## State at the end
- **The lock** is free, and no Ray process of `/tmp/ray-sgk` is running (`final/lock_at_review.txt`,
  `final/ray_processes_at_review.txt`).
- **The registry** holds 114 runs, all finished (`final/registry_at_review.txt`).
- **Nothing is committed.**

## Addendum: references for the seven calls moved past the sum (`refs7/`, the user's word)
The user's words, verbatim: "Yes, if it's short, take references for the seven calls now."

**07d understates on five converged calls.** 07d's fix made five calls dishonest that 07c's code had honest:
- `h-1e-8-0-33853` #4 at 4.18;
- `h-1e-8-0-12591` #5 at 2.87;
- `h-1e-8-3-37337` #1 at 2.99;
- `h-1e-7-0-12977` #3 at 2.35;
- `h-1e-8-0-33699` #4 at 1.68.

On the other two, `h-1e-8-3-13905` #2 and #3 (twins at q = r), 07c understates at 3.79 and 07d is honest. None of the seven is referenced, so Z4 could not see them.

**The run:** `levin-phase-floor-07d-refs7-20261126T132734`, by the refs7 agent:
- `done`, 21 of 21 commands exit 0, 17 min 14 s (18 min projected), Ray-free;
- seven captures at h, each matching 07d's census bit for bit;
- 28 readings: fccsplit r1 and r2 and QAWO r1 and r2 per call.

**My own scorer** (`refs7/scripts/score_refs7_own.py`, `refs7/score_refs7_own.out`) is independent of the agent's and agrees with it on every number.
- **The reference** is fccsplit-r2, with every reading's tool and input hashes checked.
- **Decided:** all seven, with spread/|Δv| at most 5.3e-6.
- **On each call one code is right:** its value lies within 0.034 |Δv| of the reference, and the other code's is off by the whole move.

| call | ratio 07c | ratio 07d | understates | regions 07c → 07d | CC solves / route changes / noise set (07d) |
|---|---|---|---|---|---|
| `h-1e-8-3-13905` #2 | 3.785 | 0.00092 | 07c | 39 → 67 | 318 / 60 / 302 |
| `h-1e-8-3-13905` #3 | 3.785 | 0.00092 | 07c | 39 → 67 | 318 / 60 / 302 |
| `h-1e-8-0-33853` #4 | 0.00018 | 4.177 | **07d** | 41 → 16 | 110 / 7 / 108 |
| `h-1e-8-0-12591` #5 | 0.1054 | 2.872 | **07d** | 124 → 52 | 290 / 49 / 269 |
| `h-1e-8-3-37337` #1 | 0.00033 | 2.987 | **07d** | 87 → 55 | 206 / 54 / 194 |
| `h-1e-7-0-12977` #3 | 0.000027 | 2.348 | **07d** | 189 → 132 | 635 / 104 / 516 |
| `h-1e-8-0-33699` #4 | 0.0449 | 1.676 | **07d** | 24 → 15 | 79 / 14 / 79 |

**Where the error is.** On each of the five, 07d stops with fewer regions and less depth than 07c, with no chase stop at either code: its declarations let refinement end before the error met them. The leaf that carries the understatement is not identified here. Part A's open issues on Levin and Clenshaw–Curtis declarations on knotted group leaves are candidates; none is shown.

**What this means for the predictions.**
- **The prediction behind Z6 and Z7 fails on these calls:** "the calls not replayed rest on" Part A′'s finding that no replayed call is newly converged and dishonest. These five were converged at both codes and became dishonest at 07d, all outside Part A′'s replays.
- **The scored predictions still hold as written:** Z4, Z6 and Z7 do not cover these calls.
