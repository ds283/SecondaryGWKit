# Prompt 14 — B2a: give the realistic $T$ production's Liouville–Green construction

> **SUPERSEDED 2026-12-17 by prompt 25, on the user's word. Do not dispatch.** Part A stopped at a
> §5 stop on 2026-12-13 ([`logs/14-…`](logs/14-self-consistent-realistic-t.md)). Production's
> Liouville–Green `omega` was off at $O(x^{-2})$ away from radiation, which led to the phase repair
> (prompts 16–24). That repair deleted the construction this prompt asks for (`build_and_store`, the
> $\rho$ path), so the prompt cannot resume as written. Prompt 25 re-takes its question at the
> repaired code. The prompt is kept as written, as the record of what was asked.

**Campaign:** [`README.md`](README.md) · **Board item:** **B2a**, added 2026-10-29 between B2 and
E1 (not in the original plan) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-10-29, on the user's decision of the same day: a small prompt ahead of E1.
**Refreshed:** 2026-12-13, after `levin-phase-floor` closed, on the user's word. What changed is
in §0.2; nothing of the design was dropped.
**Where it runs:** on the laptop, in a git worktree of its own, Ray-free, with no datastore and no
lock, like B2. Orchestrated from the laptop ([`orchestrator/prompt-14.md`](orchestrator/prompt-14.md)).
**In two parts, two commits**, as B2:
- **Part A (§1): the fixture.** Test fixtures only. One commit.
- **Part B (§2): B2's attribution re-taken** on that fixture with the $T$ terms re-cut. A
  registered run of about 1–1.5 hours of wall time at two cells at once (§2.5), then the
  references of §2.6, then one records commit.

**Closes, in the records commit, if §4's acceptance items 6 and 7 hold:**
`[13-the-tlg-term-depends-on-the-levin-subdivision]`.
**Narrows:** `[00-tk-lg-truncation-floor]` (`GkTk-remedial`) and
`[07-lg-derivative-truncation-at-handover]` (`source-remediation`).
**Recommended model:** **Opus**.

**Read first.** Every path is read at the dispatch SHA.
1. This board's §3: `[13-the-tlg-term-depends-on-the-levin-subdivision]` **with its narrowings of
   2026-10-27 and 2026-11-20**, which are the reason for this prompt. `GkTk-remedial`'s
   `[00-tk-lg-truncation-floor]`, with its narrowing by B2.
2. [`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md): §0, §1, §4 and **§4.7**.
   Then [`docs/handover/b2/probe13/README.md`](../../docs/handover/b2/probe13/README.md) and the
   probe's three outputs.
3. [`docs/handover/B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md), all of it: B2's `R` and `E`
   ladders re-run at `levin-phase-floor` 07c's code, the Filon references on `R|together|980` and
   `R|together|1e8`, the cost, and the commit that raised it. Its scripts under
   [`docs/handover/b2-at-head/scripts/`](../../docs/handover/b2-at-head/scripts/), above all
   `ref_gqr.py`, `ref_1e8.py`, `build_1e8.py` and `score_1e8.py`, which §2.6 reuses.
4. [`prompts/handover/13-score-the-unmasked-residue.md`](13-score-the-unmasked-residue.md) §2, and
   [`logs/13-score-the-unmasked-residue.md`](logs/13-score-the-unmasked-residue.md): its
   deviations and its "Records at their own SHA".
5. `docs/handover/b2/scripts/`: `b2_cells.py` (above all `HybridT`, `apply_hybrid`, `build_case`,
   `run_cell`), `b2_checks.py`, `b2_driver.py`, `b2_launch.py`, `b2_tables.py`, and
   `probe13.py`. Part B's scripts are successors of these.
6. `ComputeTargets/tests/test_tk_source_functions.py`: the module docstring (the "exact" and "LG"
   fixtures and why they differ), `Fixture`, `exact_functions`, `LG_functions`,
   `closed_form_residual`, `test_omega_matches_phase_derivative` and
   `test_LG_truncation_error_of_the_exact_envelope`.
7. `ComputeTargets/tests/test_tk_wkb_phase.py`: `build_and_store`, `_Shared.build_radiation` and
   `TestRadiationValue`. **This runs production's own `TkWKBIntegration` producer offline**, on
   exact initial data, and is the construction Part A should reach for (§1.1).
8. `ComputeTargets/TkWKBIntegration.py`: the class docstring and `store()`. The phase is
   $\theta_T = -[k\,\tau_s + \rho_T]$ from $z_{\rm init}$. The amplitude comes from `friction_F`.
   `sin_coeff`, `cos_coeff` and `deltaTheta` are matched to the numeric $T$, $T'$ at
   $z_{\rm init}$. The stored `theta_residual` follows `levin-phase-floor` 06.
9. `ComputeTargets/TkSourceFunctions.py`: `M`, `dlnM_dz`, `omega`, `phase`, and the module
   docstring's account of the amplitude and the phase. `ComputeTargets/primitive_phase.py`:
   `theta_deriv`.
10. `ComputeTargets/tests/test_quadsource_integral.py`: `Case`, `production_fixture` and
    `exact_with_the_geometry_of`, as B2 left them.
11. Campaign [`README.md`](README.md) §0.4, §5 and §5.1; `CLAUDE.md`, "Long-running jobs — the run
    registry".

**It changes no production code.** Part A edits test fixtures; Part B adds `docs/` scripts and a
section of a document.

**Gate** (check, and save the output in the log):
- you are in the worktree the orchestrator names, at the dispatch SHA, with `git status --short`
  empty there;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on this host;
- `docs/handover/b2/scripts/b2_cells.py` hashes `0a8ae0eb…`;
- the code is `levin-phase-floor` 09's: `git diff --stat 5573c5e8 <dispatch SHA> -- AdaptiveLevin
  ComputeTargets LiouvilleGreen Quadrature config` is empty;
- the seven roots' counts, taken by the orchestrator at the dispatch SHA, are in hand.

---

## 0. Why this exists

B2 attributed the seam's residue on a realistic fixture whose $T$ is **internally inconsistent**:
- its stored amplitude and phase are the **exact** Bessel ones (`Fixture.exact_functions`);
- its `omega` and `dlnM_dz` are the **Liouville–Green** closed forms.

The Levin driver oscillates with the stored phase but takes its derivative from `omega`. Where the
two disagree, its result depends on how finely it subdivides, and its error estimate cannot see
that. That is `[13-…]`, confirmed by a probe on 2026-10-27 (SEAM-RESIDUE.md §4.7). Taking the
derivative from the phase removes every interaction, to $\le4\times10^{-10}$. In B2's driver,
about $1.5\times10^{-4}$ of the `together`-980 residue was the artefact.

**At `levin-phase-floor` 07c's driver the artefact in $N$ is small, but the declared errors are
not honest** (B2-AT-HEAD.md §1–§3). The driver now subdivides far enough that the mismatch moves
$N$ at `together` 980 by only $4.5\times10^{-8}$. But on that cell the `G+q+r` and `G-q+r` calls
sit $5.3\times10^3$ and $1.2\times10^3$ times their declared errors from a Filon reference, and
`G+q+r` says it converged. With the derivative taken from the phase, both agree with the reference
inside their declared errors. So on B2's fixture an $A_i$ or $B_i$ cannot be read against its
error: the error is not a bound.

**Production does not have the inconsistency.** `TkWKBIntegration` stores
$\theta_T = -[k\,\tau_s + \rho_T]$ with $\rho_T$ integrated from the same $\omega_{\rm eff}$ that
`TkSourceFunctions.omega` returns, and its amplitude from the same friction integral that
`dlnM_dz` differentiates. Its $T$ differs from the exact one by the **Liouville–Green truncation**,
in amplitude and phase as well as in the derivatives: `[00-tk-lg-truncation-floor]`'s $x_i^{-3}$
law. B2 could not measure that half, because its fixture's amplitude and phase were exact.

So this prompt:
- gives the realistic $T$ production's construction, consistent by construction (Part A);
- re-takes B2's attribution on it, with $T$'s Liouville–Green terms re-cut so that **every
  hybrid is itself consistent** (Part B).

E1 and E2 trade the source spline against exactly this truncation, so they need this number.
**This reason stands whatever the driver does to the mismatch**: the $x_i^{-3}$ half of the
truncation has never been measured in $N$, on any fixture.

### 0.1 Since B2

The Levin driver has changed: every `levin-phase-floor` prompt from 06b to 09 landed between B2
and this prompt, and that campaign is closed. The code at dispatch is 09's (the Gate checks it).
09 added two row-level columns and changed no computed value (`CLAUDE.md` rule 7's pair, R35
against R34), so the values are 08's computation. B2's numbers, and B2-AT-HEAD's at 07c's code,
are therefore context, not a column: everything here is computed at the dispatch SHA. §2.4's
controls say how far the driver change alone moved the exact cells and B2's `R`.

### 0.2 What the refresh of 2026-12-13 changed

- §0 and Read first item 3: B2-AT-HEAD.md, which was taken after this prompt was written.
- The Gate: the code is checked to be 09's.
- §2.4: two more controls, against B2-AT-HEAD's cells.
- §2.5: the run's length, from B2-AT-HEAD §5 and §7.6 (about 6,000 s of cell time, not 10
  minutes).
- §2.6: Filon references for the new `R`'s `G±q±r` calls at `together` 980 and $10^8$, as
  B2-AT-HEAD took for B2's `R`. They test this prompt's premise: that a consistent fixture makes
  the declared errors honest.
- §3: A3 v2 can no longer serve a real-row check. It predates the producers' stored phase
  (`levin-phase-floor` 06), and no tree after 06 opens it.
- §4 and §5: acceptance item 7, for the references; `[13-…]` closes only if items 6 and 7 hold.
- Part A (§1) is unchanged, and nothing else in §2–§5 changed.

---

## 1. Part A — production's $T$ in the realistic flavour

Work only in the worktree, with `PYTHONPATH=.` on every command.

### 1.1 The construction

`Case(exact=False)`'s transfer functions get their WKB samples **from production's construction**,
not from the exact Bessel decomposition:
- the phase $\theta_T = -[k\,\tau_s + \rho_T](z_{\rm init}\to z) + \Delta\theta$, from the same
  $\omega_{\rm eff}$ as `TkSourceFunctions.omega`;
- the amplitude from the model's own `friction_F`, the one `dlnM_dz` differentiates. The
  realistic $T$ is therefore read against the fixture's `FakeModel` itself, not against
  `exact_envelope_model()`;
- `sin_coeff`, `cos_coeff` and $\Delta\theta$ matched to the exact $T$ and $T'$ at $z_{\rm init}$,
  as `TkWKBIntegration.store()` matches them to the numeric solution there;
- `theta_residual` as production stores it since `levin-phase-floor` 06.

**The preferred route is production's own code**: drive `TkWKBIntegration`'s `compute()` payload
and `store()` offline, as `test_tk_wkb_phase.build_and_store` does, and capture the stored values
as the fixture's `Tk_WKB`. If `Case`'s `FakeModel` cannot drive the producer, there are two
fallbacks:
- give the fixture a background the producer can run on;
- reproduce the producer's formulas in the fixture, and show at one configuration that they agree
  with `build_and_store` to its own declared accuracy.

Say which route was taken, and why. `LG_functions` is **not** the construction: its `sin_coeff` is
arbitrary and its phase starts at 0. It is not matched.

**Unchanged:** the numeric $T$ samples (exact), production's seam (`drop_first_WKB_sample=True`),
the table `cs_tau` with $z_{\rm init}$ off a node, and Part A of B2's $G$. `Fixture.exact_functions`
and its tests stay as they are; the exact-envelope fixture is still what tests the amplitude's
*assembly*.

### 1.2 Tests

1. **New tests**, each named in the log:
   - (a) **consistency:** on one cheap `Case(exact=False)`, over each realistic $T$'s WKB region,
     $\max|\,\texttt{phase.theta\_deriv}(\log) - \omega\,(1+z)\,| / |\omega\,(1+z)|$ and the same
     for $\texttt{dlnM\_dz}$ against a finite difference of $\log M$. Bound each from its
     provenance (the residual spline's derivative error on this grid), and quote the measured
     value. **This is the fixture's measure of production's own mismatch.** It is what the
     2026-10-27 narrowing could not give;
   - (b) **the matching:** at $z_{\rm init}$, the realistic $T$'s Liouville–Green value and
     derivative equal the exact $T$ and $T'$, to the matching's arithmetic;
   - (c) **the truncation is the physical one:** against the exact $T$, the realistic $T$'s
     error over its WKB region, as a fraction of the envelope, is what
     `TestRadiationValue`'s $x_i^{-3}$ law gives at the fixture's hand-over $x_T\approx19.1$,
     within a stated factor.
2. **Existing tests whose numbers move** are listed with old and new values. **A test that fails
   is a stop**; do not change its tolerance, report the margin.
3. **Deliberate breakage**, each recorded and reverted:
   - build the realistic $T$'s phase from the exact Bessel phase again: (a) must fail;
   - perturb $\Delta\theta$ by $10^{-3}$: (b) must fail;
   - read the realistic $T$ against `exact_envelope_model()`: (a)'s amplitude half or (c) must
     fail. Say which.
4. **The seven roots** at the end, serially. A count that falls is a stop; a rise equals the tests
   added.

### 1.3 Part A's commit

`black` on every touched `.py` file. **One commit on the worktree's branch**, staged by explicit
path: test modules under `ComputeTargets/tests/`, the log
`logs/14-self-consistent-realistic-t.md` (Part A's half), and the board (B2a's row and item,
"Part A landed"; no issue moves). No push, no merge, no rebase. Then **stop and report**: the
orchestrator reviews Part A before Part B starts.

---

## 2. Part B — B2's attribution, re-taken

### 2.1 The script

Successors of B2's scripts, under the worktree's `var/handover-14/scripts/` (gitignored), copied
back to `docs/handover/b2a/scripts/` byte-identical in the records commit. They import what still
holds from `docs/handover/b2/scripts/b2_cells.py` and from `realistic_large_x.py`, and build every
case through `Case` at the dispatch SHA. A4's scripts cannot be imported at `HEAD` (B2's log).

### 2.2 The objects and the terms

B2's objects (E, E′, R, five add-one, five remove-one: 13 per rung) and B2's ladder (A2's `RUNS`,
16 rungs: **208 cells**). The terms change in one place: **$T$'s Liouville–Green accessors are
split by what is consistent with what**, so that no hybrid pairs a phase with another phase's
derivative, or an amplitude with another amplitude's log-derivative:

| term | accessors | was, in B2 |
|---|---|---|
| `f` | `QuadSource.functions.source` | `f` |
| `Tnum` | `T.T`, `T.dT_dz` | `Tnum` |
| `Tphase` | `T.phase`, `T.omega` | `phase` in `Trep`, `omega` in `TLG` |
| `Tamp` | `T.M`, `T.dlnM_dz` | `M` in `Trep`, `dlnM_dz` in `TLG` |
| `G` | `Gk.phase`, `Gk.sin_amplitude` | `G` |

`Tphase` and `Tamp` each carry both the Liouville–Green truncation and the consumer's re-spline of
the stored samples. B2 measured the re-spline below $10^{-10}$ in $N$; say if that no longer holds.
Completeness and disjointness are proven as B2 proved them, bit for bit (prompt 13 §2.2).

### 2.3 What is computed

As prompt 13 §2.3: $D$, $A_i$, $B_i$, both interactions, and the geometry control $N_{E'}-N_E$,
each with its error. §2.3's additivity rule is unchanged. **The expectation**, fixed here before
the run: with every hybrid consistent, $A_i = B_i$ to within the declared errors for every term
at every rung. If that fails anywhere, report where; do not explain it away.

### 2.4 Before the launch

Saved under `var/handover-14/state/`:
1. **Construction:** R's $T$ objects are Part A's, at every rung; R's $G$ is B2's.
2. **Completeness and disjointness** at `together` 980.
3. **Determinism** and **transparency**, as B2.
4. **Controls:**
   - E against B2's E cells (its checkpoint, `var/runs/handover-13-residue-20261027T110832/`,
     in the main checkout), rung by rung. Any difference is the Levin driver's change since B2.
     Record it against the declared errors, without judging it;
   - E against A2's exact column, as B2 did;
   - **E against B2-AT-HEAD's E cells** (`docs/handover/b2-at-head/cells/`, at 07c's code), rung
     by rung: the driver's change from 07c to 09. Recorded, not judged;
   - **B2's `R` object, re-run at the dispatch SHA at `together` 980 and $10^8$, against
     B2-AT-HEAD's `R` cells there and against its references** (`b2-at-head/reference/`,
     `b2-at-head/reference-1e8/`). B2's `R` is no longer one of Part B's objects, so these two
     cells run apart from the ladder, with B2's unchanged `b2_cells.py`, and are recorded beside
     it. They say whether 08's driver is still dishonest on the inconsistent fixture, which is the
     baseline §2.6's references are read against;
   - the geometry control at `together` 980.
5. **The stationary-point scan,** as B2. A sign change is a stop.
6. **`state/terms.md`:** §2.2's mapping and §2.3's rule and expectation, written last, before the
   launch. **Run no cell of the ladder before it exists**, smoke tests included. Test the scripts
   on a rung outside the ladder instead, for example `together` at $x_{\rm resp} = 300$, and say
   which.

### 2.5 The run

Registered as B2's was: campaign `handover`, prompt `14`, slug `residue-lg`. Detached; at most two
cells at once; a one-hour budget per cell. **Verify in one check that it started, and stop.**

**Its length.** B2's run of 208 cells took 10 minutes. At 07c's driver B2's `R`
ladder took 821 s against B2's 68.5 s, and `R|together|1e8` alone about 480 s
(B2-AT-HEAD.md §4, §7.6). From those ratios the run is about 6,000 s of cell time, roughly 1–1.5 h
of wall time at two cells at once, dominated by the `together` $10^8$ cells. 08's driver may move
that; the estimate in the manifest is taken from §2.4's two `R` cells, at the dispatch SHA. The
one-hour budget per cell stays: a cell over it is `not reached`, as in B2, and is reported.

### 2.6 The references, after the run

B2-AT-HEAD found the declared errors dishonest on B2's inconsistent fixture and honest once the
derivative was consistent. **This prompt's fixture is consistent by construction, so its declared
errors should be honest. That is tested, not assumed.** With B2-AT-HEAD's scripts as successors
(`ref_gqr.py` for 980; `build_1e8.py`, `ref_1e8.py` and `score_1e8.py` for $10^8$), take Filon
references (`tools/filon_reference.py`, route B, four readings) for the four `G±q±r` calls of the
new `R` at `together` 980 and at `together` $10^8$, and score each call by B2-AT-HEAD §7.2's rule:
honest, dishonest or between. Ray-free, on the laptop, not part of the registered run's cells;
a registered run of its own (slug `refs-lg`), detached, with a projection first. B2-AT-HEAD's
readings took 43 minutes at $10^8$.

**The expectation**, fixed in `state/terms.md` with §2.3's: every referenced call honest. A call
that is dishonest is reported in §8 with its ratio, and `[13-…]` is narrowed rather than closed.

### 2.7 What to write down

**`docs/handover/SEAM-RESIDUE.md` gains §8**, dated, additive: B2's §0–§7 stay as written. §8
contains:
- what changed (the fixture, the term split, the driver since B2 and since 07c) and the
  controls, B2's `R` at 980 and $10^8$ among them;
- the table of §1, re-taken: $D$ and the five terms per shape, with errors, and additivity per
  rung against the expectation of §2.3;
- `together` at 980 again: what carries its residue now;
- **the Liouville–Green truncation in $N$** (`Tphase` + `Tamp`) against the `f` term, per shape
  and rung. That is the comparison E1 and E2 are planned on;
- test (a)'s mismatch, as the bound on production's;
- §2.6's references: each `G±q±r` call's true error over its declared error, beside B2-AT-HEAD's
  for B2's `R`;
- what this still does not cover. B2's §7 list stands, less its items on the stored $T$ being
  exact Bessel and on `TLG`'s per-term value.

Beside it, under `docs/handover/b2a/`: `scripts/`, `out/` (tables and state).

---

## 3. What this prompt does not do

- No production code: not `TkWKBIntegration.py`, `TkSourceFunctions.py`, `QuadSourceIntegral.py`,
  `phase_groups.py` or `AdaptiveLevin/`. **Supplying Levin's derivative from the phase in
  production is not this prompt's business**: production is consistent by construction, and test
  (a) measures by how much.
- No real-store measurement. A3 v2 cannot serve one: its `TkWKBValue` rows predate the
  producers' stored phase (`levin-phase-floor` 06), and no tree after 06 opens it. If test (a)
  bounds production's mismatch below $10^{-8}$ relative, the records commit records that the
  real-row check is not needed for E1's purpose. Otherwise it opens a §3 issue for it, to be taken
  on the rows of `handover`'s next production build.
- It does not edit B2's scripts, B2's sections of SEAM-RESIDUE.md, or any other record.
- No hand-over depth, grid density or remedy is chosen.

---

## 4. Acceptance

**Part A**
1. The realistic $T$ is production's construction, by the route §1.1 names.
2. Tests (a)–(c) pass, with (a)'s measured mismatch quoted. The breakages are caught; every moved
   number is listed.
3. The seven roots: none falls; `ComputeTargets` rises by the tests added.

**Part B**
4. The run is registered and `done`; every cell is `ok` or `not reached`. `state/terms.md` is
   older than the manifest, and no ladder cell ran before it existed.
5. Completeness holds bit for bit; the controls are recorded.
6. $A_i = B_i$ for every term at every rung within the declared errors, or every exception is
   reported.
7. §2.6's references are taken and scored; every call is honest, or every exception is reported.
8. SEAM-RESIDUE.md §8; board, issues and `docs/OPEN_ISSUES.md` per §5.

---

## 5. Stop conditions, the log, the board

**Stop and ask** if:
- the Gate fails;
- an existing test fails after Part A;
- the producer cannot be driven offline **and** its formulas cannot be shown equal to it;
- completeness fails, or a hybrid cannot be built without a production change;
- the stationary-point scan finds a sign change;
- a cell raises for any reason other than its budget;
- anything needs Ray, a datastore, the lock or the Mac Studio.

**The log:** `logs/14-self-consistent-realistic-t.md`, in `qcd-background-audit` README §5.1's
form, with every deviation classified. Part A writes its half and Part B completes it.

**The records commit**, on the worktree's branch after the run, holds:
- `docs/handover/b2a/` and SEAM-RESIDUE.md §8; the log completed;
- the board: B2a's row and item, §3 and §4. `[13-…]` moves to §4 if acceptance items 6 and 7
  hold; otherwise it is narrowed with what failed;
- dated narrowing notes on `[00-tk-lg-truncation-floor]` (`GkTk-remedial`) and
  `[07-lg-derivative-truncation-at-handover]` (`source-remediation`), pointing at §8;
- `docs/OPEN_ISSUES.md` corrected by counting;
- a §3 issue for anything found and not fixed, the real-row check included if §3 requires it.

The copied scripts are records. If they are not `black`-clean, say so in the log: the
orchestrator lists `docs/handover/b2a/scripts/` in `CLAUDE.md` with the user's agreement. Commit
messages per `CLAUDE.md`. No push, no merge.
