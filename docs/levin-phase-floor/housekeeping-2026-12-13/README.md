# Housekeeping after `levin-phase-floor` closed, 2026-12-13

On the user's word of 2026-12-13, the day after the campaign closed (`0995cdc0`), the items the
close had left on the Mac Studio (mps026298) were removed. Nothing on the laptop was touched.

## Stores retired

Each store was retired with `python -m runregistrykit store retire`, which deletes a store's files
and keeps its sidecar as a tombstone. The retirement records the files it deleted, and the
store's fingerprint as recomputed just before deletion. The three tombstone sidecars are copied
here under `sidecars/`. Each copy matches the SHA-256 taken on the Mac Studio.

| Store | Path on the Mac Studio | Fingerprint at retirement | Run naming it |
|---|---|---|---|
| R34 | `var/datastores/levin-phase-floor-08-r34*` | `1b332ffa…` (matched) | `levin-phase-floor-08-r34-08-20261202T103054` |
| R35 | `var/datastores/levin-phase-floor-09-r35*` | `1b332ffa…` (matched) | `levin-phase-floor-09-r35-09-20261212T204046` |
| A3 v2 copy | `var/levin-phase-floor-09/a3v2_copy/handover-A3-v2-lambdacdm*` | `0e32f24a…` (matched) | none |

- **R34 and R35 had no registry sidecars.** Each was first given one with `store create`, as was
  done after 07 (`housekeeping-2026-11-10/`). Its fingerprint was then written with
  `store fingerprint --write`, and only then was it retired.
- **R35 was fingerprinted and retired from the 09 worktree `SecondaryGWKit-lpf09-9ac989a`.** The
  Mac Studio's main checkout (`48b93a2c`) predates `5573c5e8`, so it does not declare the
  `QuadSourceIntegral` columns that R35 holds: `numeric_quad_converged` and
  `total_within_request`. That checkout refuses to read the store. The worktree contains
  `5573c5e8`.
- **The A3 v2 copy was 09's gate-G4 working copy.** The original store,
  `var/datastores/handover-A3-v2-lambdacdm*`, is untouched.

## Worktrees removed

The worktrees `SecondaryGWKit-lpf09-9380f80` (09 Part A) and `SecondaryGWKit-lpf09-9ac989a`
(09 Part C) were removed with `git worktree remove`, without `--force`. Both were checked clean
first: no modified, untracked or ignored files, apart from `__pycache__/` left by the
fingerprinting.

## Kept

- The original A3 v2 store.
- Every run directory and launch log.
- The rest of `var/levin-phase-floor-09/`: `copy_records/`, `measurement/`, `orchestrator_check/`,
  `rehearsal/` and `review_c/`.
- The rehearsal stores R30 to R32 (`levin-phase-floor-07a-r30`, `-07b-r31`, `-07c-r32`), which
  still have no sidecars. R29 and R33 were kept at first and retired later the same day; see
  below.

The `KEPT_ON_MAC_STUDIO.txt` lists of 08 and 09 are left as written. This note records where the
stores they name went.

## R29 and R33, retired later the same day

On the user's further word, R29 and R33 were retired in the same way: a sidecar from
`store create`, then `store fingerprint --write`, then `store retire`. The main checkout reads
both stores. The two tombstone sidecars are under `sidecars/`. Each copy matches the SHA-256
taken on the Mac Studio.

| Store | Path on the Mac Studio | Fingerprint at retirement | Run naming it |
|---|---|---|---|
| R29 | `var/datastores/levin-phase-floor-07-r29*` | `1b332ffa…` (matched) | `levin-phase-floor-07-r29-guard-rule-a-20261108T123429` |
| R33 | `var/datastores/levin-phase-floor-07d-r33*` | `1b332ffa…` (matched) | `levin-phase-floor-07d-r33-07d-20261125T024452` |
