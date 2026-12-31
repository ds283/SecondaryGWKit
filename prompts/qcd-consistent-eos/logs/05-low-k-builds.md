# Log 05 — the two QCD cosmologies at low $k$

**Prompt:** [`05-low-k-builds.md`](../05-low-k-builds.md)
**Commit:** *"Build the two QCD cosmologies at low k"*
**Model:** Claude Sonnet 5.6 (Part A, on the Mac Studio); Claude Opus 5.6 (Part B and the record)
**Date:** 2026-12-30 and 2026-12-31
**Result:** complete, after a stop. P1 and P4 held. P2 held on `QCD_Consistent` and missed on `QCD_Cosmology`; P3 missed in 3 of 25 triangles. **The large low-$k$ differences are in the stores. The `QCD_Cosmology` store is wrong by up to 4.2 % in one triangle, through the ripple of $G$ that the user accepted on 2026-12-30.**

## What shipped

- **[`LOW_K.md`](../LOW_K.md)**, which opens with the answers, and **`certification-05/`**: Part A's scripts, outputs and run records, and the laptop's checks.
- **[`measure_low_k.py`](../measure_low_k.py)** and [`measure_low_k.txt`](../measure_low_k.txt).
- **AUDIT §13.** No production code, no test, no tool.

## The stop

Prompt §5 says to stop and ask if a store departs from the direct solution by more than ten times P2's figure. `QCD_Cosmology` did, by 42 times. The work stopped with nothing written or committed, and the user was told on 2026-12-31. **The user:** *"Yes, write the record and commit it on `one-loop-reference`. I don't currently see a need to do anything about this, apart from recording that it exists."*
The cause was shown after that answer, and before this record.

## The launches and the lock

On `mps026298`, from the worktree `SecondaryGWKit-ce05` at `5bc255c84`. Command lines: `certification-05/runs/*.launch.txt`; lock: [`lock.log`](../certification-05/runs/lock.log).

| Build | Run | Launched (UTC) | pid | Last heartbeat | State |
|---|---|---|---|---|---|
| CL | `qcd-consistent-eos-05-CL-20261230T093212` | 12-30 09:32:12 | 20909 | 14:17:59 | `done`, exit 0 |
| QL | `qcd-consistent-eos-05-QL-20261230T141950` | 12-30 14:19:50 | 44500 | 12-31 15:56:40 | `done`, exit 0 |

The lock was acquired at 09:32 on the 30th, given each driver's pid and the readers' (69288), and released at 16:11 on the 31st with no Ray process left.

## Deviations from the prompt

**Part A** ([`STATUS.md`](../certification-05/STATUS.md))
- **IMPLEMENTATION CHOICE — `shape.py` and `times.py`** are 04's `p2_check.py` and `q7_cost.py` adapted. `times.py` failed once on a stage time printed in days, and was corrected and run again.

**Part B**
- **STRUCTURALLY REQUIRED — the record is on `one-loop-reference`,** not on `consistent-eos-03`, by the user's word. That branch has production changes that the builds have not (arrays in the phases and the cosmologies). The direct solution ran on it, and gives every figure of `plan-checks/low_k.txt`'s P3 to its printed digits.
- **STRUCTURALLY REQUIRED — `measure_low_k.py` gives the solver the integral's own upper limit.** `low_k.py`'s `modes` does not (LOW_K.md, "The predictions"). Its first run copied the mistake, and showed 100 % at early times on both stores. That is how it was found.
- **IMPLEMENTATION CHOICE — the readings were copied to a scratch directory on the laptop** and checked against their SHA-256. They are not committed.
- **IMPLEMENTATION CHOICE — three checks that the prompt did not ask for,** to find which side was wrong and why: `step_in_h.py`, `interval_by_interval.py` and `splined_g.py`.
- **IMPLEMENTATION CHOICE — the direct solution at four times its steps** for the five triangles with $q=r=k$.
- **IMPLEMENTATION CHOICE — `handover`'s board has a dated line** on `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`, because this measures what it said was unmeasured.

## Verification performed

- **All 50 copied files match the Mac Studio's list,** and both readings their recorded SHA-256.
- **Q2, the row flags and the summed times were recomputed from the stores' own files** by code that shares nothing with `measure_low_k.py`. The flags are equal and the table agrees in every digit shown.
- **The cause was tested in both directions:** the splined $G$ gives the store's wrong value for a response below the step, and the right one above it.
- **Every laptop script was run again after it was tidied,** and gave the same output.
- The run registry, the lock and the Mac Studio's checkout were checked from the laptop after Part A ended.
- `black --check` is clean on the laptop's scripts. Part A's are left as they ran (`docs/UNFORMATTED_RECORDS.md`).
- The diff touches only `prompts/` and `docs/`, so no test root was run.

## Observations not acted on

- **1411 of 6175 rows on `QCD_Cosmology` are not converged,** all but 4 below the step at 10 keV. Outside three triangles they are right to 2.5e-4, up to $k(1+z)/H = 10^5$. Why the integrator gives up there was not looked for.
- **1.5e-4 between store and direct solution on `QCD_Cosmology`,** at all early times, in the triangles that hold $k = 10^5$. Inside P2.
- **04's 3.2e-3 at (2.449e7, 2e6, 2.449e7) on `QCD_Cosmology`** may be a step's ripple too. Not tested.

## State handed on

- **This campaign has no prompt left.** `handover` 29a follows, on `QCD_Consistent` (D5).
- **The two stores and their readings are kept on the Mac Studio:** [`KEPT_ON_MAC_STUDIO.txt`](../certification-05/KEPT_ON_MAC_STUDIO.txt).
- **The production range and density of $k$ is still open** (`[04-the-production-k-grid-was-chosen-for-a-pbh-spike]`).

## Added after the commit, 2026-12-31

In a second commit, *"Show that the ripple in G is a choice of pair"*, on the user's word: *"Yes, add the result and test script to the record. We should also document somewhere that for a model where `c_s^2(z)` has features in the way that `QCD_Cosmology` has, one either needs a fine enough source grid to resolve it, or your approach based on finding the right pair of independent solutions."*

- **[`smooth_pair.py`](../certification-05/laptop_recheck/smooth_pair.py)** and its output, and LOW_K.md's "The ripple is in the split, not in $G$". It runs `splined_g.py`'s test unchanged on the stored rows with another partner solution.
- **The advice for other models** is in that section and in the docstring of `GenericEOSBase.discontinuity_temperatures_GeV`, with a pointer beside $G$'s splines in `GkSourcePolicyData.py`. **IMPLEMENTATION CHOICE:** these are the only changes outside `prompts/` and `docs/`, a docstring and a comment. No code changes: each file parses to the same syntax tree without its docstrings.
- **The feature that makes the error in $G$ is the jump in $H$,** not one in $c_s^2$, which is not in $G$'s equation. The advice covers both, since $c_s^2$ is in $T$'s.
