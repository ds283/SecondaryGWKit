# Prompt 02 — certify with three stores

**Campaign:** [`README.md`](README.md) · **Board item:** **A4** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-30, at `a03a4b189`, before 01. **Amended the same day:** it runs after 01a and certifies both. P3 and C's wall time were restated when 01a landed, from [its ten rows](measurements/01a/rows.txt).
**Where it runs:** the Mac Studio, under the rehearsal lock: three builds, up to about 10 hours, and probably much less (§2). The record is committed on the laptop.
**Changes production:** no. **Commits:** one, of records. **Closes:** nothing. **Recommended model:** Sonnet for the builds, Opus for the record.

01 changes how nearly every value of the source integral is computed, and 01a how often. Their own check was ten rows of one store. This prompt builds three whole stores with both and compares every value with the stores that the old code built.

**What the user decides from it:** whether later builds, `qcd-consistent-eos` 05 first, run on this code.

## 1. The two sides

- **Before:** `consistent-eos-04-lcdm`, `consistent-eos-04-qcd` and `consistent-eos-04-consistent`, on the Mac Studio, and their readings `L`, `Q` and `C` under `var/qcd-consistent-eos-04/readings/`. All were made at `6fec29e73`. SHA-256 in [`KEPT_ON_MAC_STUDIO.txt`](../qcd-consistent-eos/certification/KEPT_ON_MAC_STUDIO.txt). A mismatch is a stop.
- **After:** the same three builds at 01a's commit.
- **01 and 01a must be the only changes between them.** `git diff --stat 6fec29e73 HEAD -- . ':!prompts' ':!docs'` lists their files and no others. If anything else is there, stop: the before side must then be built again at 01's parent.

## 2. The builds

[`04-certify-and-compare-the-source-integral.md`](../qcd-consistent-eos/04-certify-and-compare-the-source-integral.md) §2.1 to §2.3 is the recipe: the checks before anything, the worktree beside the checkout, the lock, the arguments, the launch, one check that it started, and the reading. Its scripts are in
[`certification/scripts/`](../qcd-consistent-eos/certification/scripts/). Change the names: campaign `phase-arrays`, prompt 02, stores `phase-arrays-02-{consistent,lcdm,qcd}`, output `var/phase-arrays-02/`. Everything else is the same, the six workers included, so that the times compare.

| Slug | `--models` | $k$ [1/Mpc] | Old wall time | New |
|---|---|---|---|---|
| C | `QCD_Consistent` | 2e6 to 3e8 | 2 h 14 min | about 25 min: the integrals 17 min on six workers, from 01a's ten rows, and the 5 min or so that the old build spent on the rest |
| L | `LambdaCDM` | 1e5 to 1e6 | 33 min | not predicted |
| Q | `QCD_Cosmology` | 2e6 to 3e8 | 6 h 54 min | not predicted: $H$ gains only 2 times there |

**In that order.** C has the prediction, and a failure there is known soonest. Read and compare each store before the next build starts. **A value that differs stops the sequence.**

## 3. Questions this prompt must answer

The record opens with these, answered with numbers.

| # | Question |
|---|---|
| Q1 | Is every value of each store bit-identical, class by class and value table by value table? |
| Q2 | For each cosmology, how do the summed `compute_time`, `WKB_Levin_elapsed` and `analytic_compute_time` of the `QuadSourceIntegral` rows compare, and the wall time? |
| Q3 | Is any row slower than before? Which, and by how much? |
| Q4 | What does a source integral's time now consist of, on each cosmology: Levin, analytic check, the rest? |

**Predictions, fixed now:**
- **P1.** `--compare`, with no `--pair`, finds no difference in any computed value of any class, in all three pairs. The one exception is the key `reused` in `GkWKBIntegration`'s metadata, which depends on scheduling (24 rows on LambdaCDM and 34 on `QCD_Cosmology` last time). So exit 1 is expected, and exit 2 is a stop. Unlike last time, no class is on one side only.
- **P2.** `WKB_Levin_evaluations` and `WKB_Levin_num_regions` have the same sums on both sides: 685,628 and 86,256 on `QCD_Consistent`. The solver visits the same regions.
- **P3.** On `QCD_Consistent` the summed `compute_time` falls from 46,534 s by a factor between 6 and 9. *01a's ten rows took 7.6 times less than stored, between 4.4 and 9.5 times row by row. A straight line through them, applied to the 1,062 stored times, gives 6,150 s, a factor of 7.6. For 01 alone the prediction was 3 to 5.*

## 4. Acceptance

P1 and P2 hold. P3 is a measurement: if it fails, the record says why, and the certificate stands. Record Q2 whatever it is.

## 5. Stop and ask if

- The lock is held (exit 3), a kept file does not match its SHA-256, or the machine is not free for the time needed.
- Any value differs. Do not build the next store. Keep both and report the first class that differs.

## 6. The record, the log and the commit

`CERTIFICATION.md`, with outputs, scripts and run directories under `certification/`, as [`qcd-consistent-eos`](../qcd-consistent-eos/CERTIFICATION.md) has them; new scripts listed in [`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md); the log in `logs/`; the board; the campaign's row in [`prompts/INDEX.md`](../INDEX.md). The new stores are kept.
Subject: *"Certify the array functions with three stores"*.
