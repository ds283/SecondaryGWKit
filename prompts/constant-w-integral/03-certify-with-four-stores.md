# Prompt 03 — certify with four stores

**Campaign:** [`README.md`](README.md) · **Board item:** **C5** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2027-01-01, before 01; **updated the same day at `92cbe79fb`,** after 02 landed.
**Where it runs:** the Mac Studio, under the rehearsal lock: four builds, about an hour and a quarter in all. The record is committed on the laptop.
**Changes production:** no. **Commits:** one, of records. **Recommended model:** Sonnet for the builds, Opus for the record.

01 gives the constant-$w$ integral a stage and a table of its own. 02 takes the old column away. This prompt shows with whole stores that the new rows hold what the old column held, and that nothing else moved.

**What the user decides from it:** whether the campaign closes and later builds run on this code.

## 0. Before it starts

- **`handover` prompt 29a must be finished on the Mac Studio,** or the user must say that 03 may run beside it. 29a is Ray-free and **takes no rehearsal lock, so a free lock does not show that the machine is free:** read `runregistrykit list` too. Its runs use six processes, and would spoil the times of Q7.
- **Do not move the checkout while 29a uses it.** It runs there at its own commit, `d008e9732`.
- **The commits must be on `origin`.** On 2027-01-01 01 and 02 were on the laptop only. Push on the user's word.

## 1. The two sides

**Before:** `phase-arrays-02-consistent` and `phase-arrays-02-lcdm`, built at `d4f58fffb`, and their readings `C` and `L` under `var/phase-arrays-02/readings/`, on the Mac Studio. SHA-256 in [`KEPT_ON_MAC_STUDIO.txt`](../phase-arrays/certification/KEPT_ON_MAC_STUDIO.txt). A mismatch is a stop.

**This campaign must be the only change since.** 01's parent is `9b7da16ae`. `git diff --name-only d4f58fffb 9b7da16ae -- . ':!prompts' ':!docs'` listed one file on 2027-01-01, again after 02 landed: the test `ComputeTargets/tests/test_gk_wkb_phase.py`. So the kept stores are the *before* side. Later commits on the branch do not matter, because both worktrees are at fixed commits.

## 2. The builds

The recipe is [`phase-arrays` 02](../phase-arrays/02-certify-with-three-stores.md) §2 and what it cites: the checks before anything, the lock, the arguments, the launch, one check that it started, the reading. Its scripts are in [`certification/scripts/`](../phase-arrays/certification/scripts/). Names: campaign `constant-w-integral`, prompt 03, stores `constant-w-03-{C1,L1,C2,L2}`, output `var/constant-w-integral-03/`. Six workers, so that the times compare.

**Two detached worktrees,** one at 01's commit, `725b7b96c`, and one at 02's, `92cbe79fb`. This text is newer than both: read it in the checkout. Each store is built and read in the worktree of its own commit, because neither tree reads the other's stores.

| Slug | Tree | `--models` | $k$ [1/Mpc] | New stage | Expected wall time |
|---|---|---|---|---|---|
| C1 | 01 | `QCD_Consistent` | 2e6 to 3e8 | **on** | 29 min: 23, and the check a second time |
| L1 | 01 | `LambdaCDM` | 1e5 to 1e6 | **on** | 16 min: 11, and the same |
| C2 | 02 | `QCD_Consistent` | 2e6 to 3e8 | **on** | 23 min |
| L2 | 02 | `LambdaCDM` | 1e5 to 1e6 | **not given** | 6 min |

*On* means `--constant-w-integral-queue` after the `--`. L2 leaves it out on purpose, to test the default.

**The scripts need more than new names.** `launch_build.sh`, `read_store.sh`, `compare.sh` and `fingerprint_new.sh` each have one worktree written in, and `compare.sh` the older campaign's readings. In the copies, the worktree and both readings are arguments, and the launch script passes extra arguments through to `main.py`. Check each launch's recorded command line for the right commit and the flag.

**In that order. Read and compare each before the next. A value that differs stops the sequence.**

## 3. Questions this prompt must answer

The record opens with these, answered with numbers.

| # | Question | What answers it |
|---|---|---|
| **Q1** | Does every new row equal the old column beside it: `value`, `abserr` and `converged`? How many rows, and how many differ? | one script over C1 and over L1, §3.1 |
| **Q2** | Is there one new row for every source integral, and no other? | the same |
| **Q3** | Is everything else in C1 and L1 bit-identical to the kept stores? | `--compare` with `C` and `L` |
| **Q4** | Is everything that `QuadSourceIntegral` keeps, and every other class, bit-identical in C2 and L2? | the same |
| **Q5** | Are C2's new rows bit-identical to C1's? | `--compare C1 C2` |
| **Q6** | Does the extract script run on C2 with the curve and on L2 without it? Is C2's CSV column `analytic_rad` the old store's? | §3.2 |
| **Q7** | How long do a source integral and a whole build take with the check and without? | the rows' times and the run records |

**3.1 Q1's script** pairs a `QuadSourceIntegral` row with a `ConstantWSourceIntegral` row by the physical values of the model, $k$, $q$, $r$, both redshifts and both tolerances, in the reading or in the store. **Not by reference digest:** the old row names horizon-exit times of $k$, $q$ and $r$ and the new one names the wavenumbers, so the digests never agree. It compares floats by `float.hex`. `abserr` and `converged` are in the old row's `metadata["analytic"]`.

**3.2 Q6** runs `extract_QuadSourceIntegral_data.py` from the worktree of 02, under the lock, since it starts Ray. The old CSV comes from the kept store, in a third worktree at `d4f58fffb`.
- **Give every run the same `--seed` and the same `--models`:** the script draws the $(k, q, r)$ it plots at random. First check that the two sides wrote the same set of `integral_data.csv` files.
- **Compare `analytic_rad` row by row,** matched by `z_response` and `z_source_max`. C2's file also has `analytic_abserr` and `analytic_converged`, which the old one has not.
- **On L2** it must print "no ConstantWSourceIntegral rows were found", and the three `analytic_*` columns must be empty.
- Look at one plot of each: the curve "Constant $w=1/3$" on C2, and none on L2.

**Predictions, fixed now:**
- **P1.** 1,062 new rows in C1 and in C2, 864 in L1, **none in L2.** Every one equals the old column, bit for bit.
- **P2.** C1 and L1 against the kept readings: no difference in any computed value. `ConstantWSourceIntegral` is in one reading only. `reused` in `GkWKBIntegration`'s metadata depends on scheduling and may differ.
- **P3.** C2 and L2 against the kept readings: as P2, and in `QuadSourceIntegral` every row differs in the key `analytic` of `metadata` and in nothing else; the columns `b`, `analytic_rad` and `analytic_compute_time` are in one reading only.
- **P4.** So every comparison with a kept reading exits 1. **Exit 2 is a stop.**
- **P5.** The summed `compute_time` of `QuadSourceIntegral` falls by what the old rows record as `analytic_compute_time`: by 34 % on `QCD_Consistent` and by 60 % on LambdaCDM.

## 4. Acceptance

P1 to P4 hold, and Q6 is yes. P5 is a measurement: if it fails, the record says why, and the certificate stands.

## 5. Stop and ask if

- The lock is held (exit 3), a kept file does not match its SHA-256, 29a is still running, or the machine is not free for the time needed.
- Any value differs. Do not build the next store. Keep what there is, and report the first class that differs.

## 6. The record, the log and the commit

`CERTIFICATION.md`, opening with the answers, and `certification/` with outputs, scripts and run directories, as [`phase-arrays`](../phase-arrays/CERTIFICATION.md) has them; new scripts listed in [`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md); the log in `logs/`, in README §5's format; the board; the campaign's row in [`prompts/INDEX.md`](../INDEX.md). The new stores are kept.
Subject: *"Certify the constant-w integral with four stores"*.
