# The constant-$w$ source integral as an object of its own

**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md) · **Planning check:** [`plan-checks/`](plan-checks/)
**Planned:** 2027-01-01, at `d008e9732`, on the user's word.

## 1. Why this exists

Each `QuadSourceIntegral` row computes its source integral twice: once from the model's own $T$ and $G$, giving `total`, and once from a formula for constant $w$, giving `analytic_rad`. The second is a comparison. It does not enter `total`, its error or its flags.

**It is a different calculation from the row's, and it is stored in the row.** It depends on neither $T$ nor $G$ nor either policy, so it need not be computed again when they change. Yet it is, with every row; it cannot be left out, and it cannot be added later to a store that lacks it. Since [`phase-arrays`](../phase-arrays/CERTIFICATION.md) it takes 60 % of a row's time on LambdaCDM, 34 % on `QCD_Consistent` and 6 % on `QCD_Cosmology`.

**This campaign makes it an object,** `ConstantWSourceIntegral`, with its own key, table and stage in `main.py`, and removes it from `QuadSourceIntegral`.

### 1.1 What the calculation is

**It is the whole source time integral, the same quantity as `total`, for a universe of constant $w = (1-b)/(3(1+b))$, at any $b$.** It is not a closed form. It is the boxed R14 of [`docs/spec/04-source-integral.md`](../../docs/spec/04-source-integral.md), from the author's notes (NUM 06 p. 7):

- $T_q$, $T_r$ and $G$ are written as Bessel functions, which is exact at constant $w$;
- that leaves integrals over conformal time of three Bessel functions, such as $\int d\eta\,\eta^{1/2-b}J_{b+1/2}(k\eta)\,J_{b+1/2}(qc_s\eta)\,J_{b+1/2}(rc_s\eta)$, and the same with $Y_{b+1/2}(k\eta)$ and with order $b+5/2$ on $q$ and $r$;
- **those are done numerically,** between finite limits, by `scipy.quad` at small $\eta$ and Levin beyond.

**The background model enters in one place:** the conformal times of `z_source_max` and `z_response`, which are the limits and the argument outside. $H(z)$ is not followed in between. So on LambdaCDM or QCD it is what the constant-$w$ formula gives between the model's own conformal times. It is radiation because `main.py` sets `b_value = 0.0`.

### 1.2 Where Domènech's formula is

**Only in the tests.** Three things in the repository compute this integral:

| | Where | What is closed | Valid for |
|---|---|---|---|
| **R14**, `analytic_integral` | `ComputeTargets/QuadSourceIntegral.py`, since `67ddcac04` (2024-10-31). **Production** | nothing: three-Bessel integrals, numerically | any $b$, finite limits |
| Kohri and Terada | `ComputeTargets/tests/kohri_terada.py` | everything, by $\sin$, $\cos$, Si and Ci | $b = 0$ |
| **Domènech** | `ComputeTargets/tests/domenech.py`, since `c414451b9` (2026-09-20, written by Claude in `handover` 01) | the three-Bessel integrals, by Legendre functions | any $b$, but only as $k\eta\to\infty$, with an error of order $1/(k\eta)$ that is not uniform in $q$ and $r$ |

`domenech.py` also integrates Domènech's formula numerically at finite $k\eta$, before the limit is taken. **That is R14 again, reached from his papers and evaluated by separate code, and the two agree to 7e-13 or better:** nine cases at $b = 0$ and nine at $b = 0.2$ ([`r14_vs_domenech.txt`](plan-checks/r14_vs_domenech.txt)). Every difference is within the two sides' own error bounds.

**No test compares those two.** `test_domenech_oracle` compares Domènech with `total`, and `test_quadsource_integral` compares `total` with R14. Prompt 01 adds the direct one.

Domènech's closed form is **not** brought into production here. It would be fast, but at the redshifts stored the $1/(k\eta)$ error is not small for every triangle: 5 % of the envelope at $q/k = 0.01$, $k\eta = 3200$, by that module's own figures.

## 2. Scope

**In scope**
- The class, its factory and tag table, its stage and flag in `main.py`, its place in the fingerprint, the inventory and the fixtures.
- The removal of `b`, `analytic_rad`, `analytic_compute_time` and `metadata["analytic"]` from `QuadSourceIntegral`, and of the Bessel phases from its payload.
- `extract_QuadSourceIntegral_data.py`, the one live script that reads `analytic_rad` from a store.
- A certificate by stores (`CLAUDE.md` rule 7).

**Out of scope**
- **The calculation itself.** It moves, and no value changes.
- **Its tolerances** (§6).
- **The 400 and more record scripts** under `docs/` and `prompts/` that name `analytic_rad`. They belong to the trees they ran on.
- **Reading old stores.** An old store is read at the SHA that wrote it.
- A value of $b$ other than 0 in `main.py`. The key holds $b$, so a second value needs no change of schema.

## 3. The design

| | |
|---|---|
| **Name** | `ConstantWSourceIntegral`, in `ComputeTargets/ConstantWSourceIntegral.py` and `ObjectFactories/ConstantWSourceIntegral.py` |
| **Key** | the background model; $b$; the **wavenumbers** $k$, $q$, $r$; `z_response`; `z_source_max`; `atol`; `rtol`; its tags |
| **Not in the key** | any $T$, $G$, `QuadSource` or `GkSource` row, either policy, any exit time |
| **Values** | `value`, `abserr`, `converged`, `eta_source_max`, `eta_response`, `compute_time`, `metadata` |
| **Tag** | the run label only. The rest of what distinguishes a row is in its key |
| **Shard** | by $k$, as `QuadSourceIntegral` |
| **Stage** | `--constant-w-integral-queue`, for the same $(k, q, r)$ and redshifts as the source integrals, and independent of every other stage but the background |

- **Wavenumbers, not exit times.** `QuadSourceIntegral` is keyed on exit times because its parents are. This calculation reads only $k$, $q$ and $r$. Keyed on exit times, its rows would be lost to a change in the tolerance of a root it never uses.
- **`abserr` and `converged` become columns.** Today they are inside a JSON column, so a reader of `analytic_rad` is not told when it is unconverged, which it was on 605 of 6,080 rows of A3 v2's seam band (`handover`'s `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]`).
- **The row's `b` goes with it.** `total` does not depend on $b$.

## 4. The prompts

| # | Prompt | Where | What it does | Written? |
|---|---|---|---|---|
| 01 | [The new object](01-the-new-object.md) | laptop, no Ray | the object and its stage, **with the old column still in place** | ✍️ yes |
| 02 | [Remove the old column](02-remove-the-old-column.md) | laptop, no Ray | `QuadSourceIntegral` without it; the extract script reads the new rows | ✍️ yes |
| 03 | [Certify with four stores](03-certify-with-four-stores.md) | Mac Studio, under the lock | stores at 01's commit and at 02's: new value against old column, and `total` against the stores of `phase-arrays` | ✍️ yes |

**Why two commits of code.** At 01's commit one store holds both numbers, each computed by its own stage. That is the only tree on which they can be compared row by row, and it stays available after 02 has landed.

**The stores to compare with already exist:** `phase-arrays-02-consistent` and `phase-arrays-02-lcdm`, and their readings, on the Mac Studio. No production code has changed since they were built, at `d4f58fffb`. **If any lands before 01, 03 must build its own** (03 §1).

## 5. Rules and acceptance

[`CLAUDE.md`](../../CLAUDE.md)'s campaign conventions apply: one commit per prompt; a log in `logs/` that classifies every deviation; the board, and [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) when an issue moves, in the same commit; nothing fixed that the prompt did not ask for. Also:

- **The calculation is moved, not rewritten.** The bodies of `analytic_integral` and the four `_three_bessel_*` functions are the same text before and after, imports apart. Show it with `git diff --color-moved`.
- **A bit that differs is a stop, not a tolerance.**
- **The reasons go in the code.** The class says what it computes, where the background enters, and why its key has no parent row (§1.1, §3). Someone reading it will not read this file.
- **Run the eight test roots at once, each as its own process,** with `OMP_NUM_THREADS=1`, and ComputeTargets split by module into three or four parts. Every test runs; the count must equal what discovery finds.

**Log format:** front matter (Prompt, Commit, Model, Date, Result), then `## Answers`, `## What shipped`, `## Deviations from the prompt`, `## Verification performed`, `## Observations not acted on`, `## State handed to the next prompt`.

**The campaign is complete when** every new value equals the old column bit for bit, every other value equals the stores of `phase-arrays` bit for bit, the extract script draws with and without the new rows, and all eight test roots pass.

## 6. After this campaign

- **Its tolerances.** They stay those of the source integrals, so that 03 can compare bits. That leaves `qsi-phase-groups`' `[06-analytic-rad-is-computed-at-the-callers-tolerance]` open: a reference should be computed at a fixed pair of its own. Once it is an object that is a change of two arguments in `main.py`. What the pair should be needs a measurement, and so does whether it cures the unconverged rows of §3.
- **The one-loop design** ([`ONE-LOOP-DESIGN.md`](../../docs/one-loop-planning/ONE-LOOP-DESIGN.md) §8) keeps `QuadSourceIntegral` rows for a few triangles, partly for this comparison. Afterwards the two can be chosen separately, and a kernel stage that calls the source integral does not pay for the check.
- **Domènech's closed form** (§1.2) could serve at large $k\eta$, where R14's Levin integrals cost most. Nothing needs it yet.

## 7. Decisions

| # | Question | State |
|---|---|---|
| D1 | A flag, or an object of its own | **Decided 2027-01-01,** on the user's word: an object. |
| D2 | Is the new stage on or off by default | **Decided 2027-01-01,** on the user's word: off. It is a check and nothing depends on it. 03 passes the flag explicitly. |
| D3 | The name | **Decided 2027-01-01,** on the user's word: `ConstantWSourceIntegral`. It is not exactly a radiation solution, and the key allows any $b$. |
| D4 | Key on wavenumbers or exit times | **Proposed: wavenumbers** (§3). |
| D5 | Certify on `QCD_Cosmology` too | **Proposed: no.** The cosmology enters this calculation only through two conformal times, and `QCD_Consistent` is the target. `QCD_Cosmology` is the 2-hour build. |
