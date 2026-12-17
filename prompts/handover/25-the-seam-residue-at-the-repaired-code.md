# Prompt 25 — the seam's residue at the repaired code

**Campaign:** [`README.md`](README.md) · **Board item:** **25**, from the re-plan of 2026-12-17
(README §3, "Re-planned 2026-12-17"). It replaces B2a; prompt 14 is superseded by it.
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-17, on the user's word, after the phase repair (prompts 20–24) landed.
**Where it runs:** on the laptop, in a git worktree of its own, Ray-free, with no datastore and no
lock. Orchestrated from the laptop ([`orchestrator/prompt-25.md`](orchestrator/prompt-25.md)).
**May run at the same time as** prompts 26 (on the Mac Studio, read-only) and 27 (on the laptop,
in its own worktree). It shares no file with them except the board and `docs/OPEN_ISSUES.md`.
**In two parts, two commits**, as B2 and prompt 14:
- **Part A (§1): production's producers in the realistic fixture.** Test fixtures only. One
  commit.
- **Part B (§2): B2's attribution re-taken** on that fixture. A registered run (§2.5), then the
  references of §2.6, then one records commit.

**Closes, in the records commit, if §4's acceptance items hold:**
- `[13-the-tlg-term-depends-on-the-levin-subdivision]` (this board), if items 6 and 7 hold;
- `[00-tk-lg-truncation-floor]` (`GkTk-remedial`) and `[07-lg-derivative-truncation-at-handover]`
  (`source-remediation`), if item 8 holds. The user's decision of 2026-12-17: these two close only
  once the Liouville–Green term is shown gone **in $N$**, not on prompt 22's representation
  figures alone.

**Narrows:** `[05-numeric-region-is-now-the-accuracy-floor]` and
`[06-source-spline-residual-vs-handover]` (`source-remediation`), with the per-term figures that
prompt 28 trades against depth.
**Recommended model:** **Opus**.

---

## The decision questions

The record opens with a direct answer to each, a number where there is one.

1. **Part A.** Does production's repaired $T$ producer, driven offline on the realistic fixture,
   reproduce the exact $T$ to the solver's level? What is the worst error, as a fraction of the
   envelope, over the WKB region? And the same for $G$, if its producer can be driven (§1.1).
2. **Part A.** Does `TestAnalyticOracle.test_realistic_fixtures` pass, at its unchanged
   thresholds, with Part A's fixture? Prompt 14 stopped on its cell `b=0.2 q-smooth x_resp=100`:
   Levin part $9.032\times10^{-4}$ of scale against `REALISTIC_LEVIN_THRESHOLD = 5e-4`. Give that
   cell's number now.
3. **Part B.** Per shape and rung, how much of the seam's residue $D$ is in each term: `f`,
   `Tnum`, `Tphase`, `Tamp`, `G`? Which term bounds $D$ at each rung?
4. **Part B.** Is the Liouville–Green term gone from $N$? That is, are `Tphase` and `Tamp` at or
   below the level fixed in `state/terms.md` (§2.3) at every rung?
5. **Part B.** Are the declared errors honest? Each referenced `G±q±r` call is scored honest,
   dishonest or between, by B2-AT-HEAD §7.2's rule.
6. **Part B.** Do `Tphase` and `G` stay flat in $x_{\rm resp}$ up to $10^8$, where the ladder
   reaches it? Large $x$ means a late response, deep inside the horizon at $z_{\rm response}$
   (README §7 **D2**, decided 2026-12-17). The fixtures' own $x$ are regression only.

---

## Read first

Every path is read at the dispatch SHA.
1. This board's §3: `[13-the-tlg-term-depends-on-the-levin-subdivision]` with its narrowings. The
   board preamble's paragraph "Re-planned 2026-12-17", and its table of which prompt owns which
   issue. `GkTk-remedial`'s `[00-tk-lg-truncation-floor]` and `source-remediation`'s
   `[07-lg-derivative-truncation-at-handover]`, `[05-numeric-region-…]` and
   `[06-source-spline-…]`.
2. **Prompt 14 and its log** ([`14-self-consistent-realistic-t.md`](14-self-consistent-realistic-t.md),
   [`logs/14-…`](logs/14-self-consistent-realistic-t.md)), and
   `docs/handover/b2a/measurement/omega_scaling.out`. This prompt keeps prompt 14's Part B design
   and replaces its Part A. Prompt 14's stop was the Liouville–Green `omega`'s $O(x^{-2})$ error
   at $b \ne 0$, which the repair removed.
3. [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §1–§3 and §6;
   [`docs/handover/T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) (Q5's
   $c_2$ control and the consumer's figures); [`docs/handover/G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md)
   (Q12); [`docs/handover/CERTIFICATION.md`](../../docs/handover/CERTIFICATION.md) (prompt 24).
4. [`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §0, §1, §4 and §4.7;
   [`docs/handover/B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md), all of it, and its scripts
   under `docs/handover/b2-at-head/scripts/`, above all `ref_gqr.py`, `ref_1e8.py`,
   `build_1e8.py` and `score_1e8.py`, which §2.6 reuses.
5. [`13-score-the-unmasked-residue.md`](13-score-the-unmasked-residue.md) §2 and its log's
   deviations; `docs/handover/b2/scripts/` (`b2_cells.py`: `HybridT`, `apply_hybrid`,
   `build_case`, `run_cell`; `b2_checks.py`, `b2_driver.py`, `b2_launch.py`, `b2_tables.py`).
   Part B's scripts are successors of these. `docs/handover/realistic_large_x.py`: `RUNS` and
   `REALISTIC_CEILING`.
6. `ComputeTargets/tests/test_quadsource_integral.py`: the module docstring, `Case`,
   `production_fixture`, `exact_with_the_geometry_of` and `TestAnalyticOracle`.
   `ComputeTargets/tests/test_g_phase_reanchor.py`: `_TableCsTauFixture`.
   `ComputeTargets/tests/test_tk_source_functions.py`: the module docstring (since prompt 22 the
   fixtures store `M`, `dlnM_dz` and `omega`), `Fixture`, `exact_functions`, `LG_functions`,
   `LG_amplitude`, `one_piece`.
7. **The producers' stand-ins:** `ComputeTargets/tests/tk_exact_phase_standin.py` (`run_T`,
   `prepare_T`, `with_friction`, `const_w_model`, `FakeRay`) and
   `ComputeTargets/tests/gk_exact_phase_standin.py` (`run_G`, `prepare_G`, `g_functions`). They
   drive the shipped `TkWKBIntegration` and `GkWKBIntegration` payloads and `store()` offline.
   `ComputeTargets/tests/test_tk_wkb_phase.py`'s module docstring says what they replaced.
8. `ComputeTargets/TkWKBIntegration.py` and `ComputeTargets/TkSourceFunctions.py`: the class and
   module docstrings, the match at $z_{\rm init}$, the pieces, and what the consumer splines.
   `ComputeTargets/exact_phase.py`: `cached_exact_phase` and its key.
9. Campaign [`README.md`](README.md) §5 and §5.1; `CLAUDE.md`, "Long-running jobs — the run
   registry"; [`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md).

**It changes no production code.** Part A edits test fixtures; Part B adds `docs/` scripts and a
section of a document.

**Gate** (check, and save the output in the log):
- you are in the worktree the orchestrator names, at the dispatch SHA, with `git status --short`
  empty there;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on this host;
- `docs/handover/b2/scripts/b2_cells.py` hashes `0a8ae0eb…`;
- the eight roots' counts, taken by the orchestrator at the dispatch SHA, are in hand.

---

## 0. Why this exists

B2 attributed the seam's residue by term, on a realistic fixture whose $T$ was internally
inconsistent: exact Bessel amplitude and phase, Liouville–Green `omega` and `dlnM_dz`. The Levin
driver oscillates with the stored phase and takes its derivative from `omega`, so its result
depended on how finely it subdivided, and its error estimate could not see that (`[13-…]`).
B2-AT-HEAD then found the declared errors dishonest on that fixture, and honest once the
derivative was consistent.

Prompt 14 was to give the realistic $T$ production's construction, which was Liouville–Green and
consistent by construction. It stopped at Part A. At $b \ne 0$ the Liouville–Green `omega` differs
from the exact phase rate at $O(x^{-2})$, and the realistic $T$ inherited a frozen phase offset
($-2.84\times10^{-3}$ rad at $b = 0.2$). That was a production defect, not a fixture one. It led to
the phase repair.

**The repair changed what this measurement is for.** Production's $T$ and $G$ now sit on the
exact non-oscillatory phase (prompts 21–23). Prompt 22's Q5: $|c_2| \le 8.9\times10^{-8}$ of
$\omega$. Prompt 23's Q12, on LambdaCDM against a tight reference: $T$ at $1.45\times10^{-9}$ and
$G$ at $7.19\times10^{-10}$ of the envelope. And since prompt 22, the fixture in
`test_quadsource_integral.py` stores the exact `M`, `dlnM_dz` and `omega` that the consumer
splines, so its realistic $T$ is consistent too. But it is not production's *producer*: its samples
are written by the fixture, not by `TkWKBIntegration`.

So this prompt:
- puts production's producers into the realistic fixture, so that it is production's end to end
  for $T$, and for $G$ if its producer can be driven (Part A);
- re-takes B2's attribution with the terms prompt 14 designed (Part B). Its main question is
  whether the Liouville–Green term is gone **in $N$**, and what is left.

**What is left is what prompt 28 trades against depth.** With the Liouville–Green term removed,
the terms at the seam that depend on depth are on the numerical side: the source spline `f` and the
numerical $T$. They shrink as the hand-over moves shallower. Prompt 28 measures that trade, scored
on this prompt's fixture and against this prompt's attribution. This prompt chooses no depth.

### 0.1 Since B2, and since prompt 14

The Levin driver changed from `levin-phase-floor` 06b to 09, and the phase repair changed $T$ and
$G$ from producer to consumer. B2's numbers, and B2-AT-HEAD's at 07c's code, are context, not a
column: everything here is computed at the dispatch SHA. §2.4's controls say how far the code
change alone moved the exact cells and B2's `R`.

---

## 1. Part A — production's producers in the realistic fixture

Work only in the worktree, with `PYTHONPATH=.` on every command.

### 1.1 The construction

`Case(exact=False)`'s transfer functions get their WKB rows **from production's producer**:
`TkWKBIntegration`'s payload and `store()`, driven offline as `tk_exact_phase_standin.run_T` does,
on the realistic case's own background. It is matched at $z_{\rm init}$ to the fixture's $T$ and
$T'$ there, as production matches it to the numeric solution. The rows the producer stores (`M`,
`dlnM_dz`, `omega`, the phase and its pieces) become the fixture's `Tk_WKB`. `TkSourceFunctions`
is then built on them exactly as `Case` builds it today.

**The same for $G$, if it can be driven:** `GkWKBIntegration` through
`gk_exact_phase_standin.run_G`, and `GkSourceFunctions` built on its rows. Today the realistic $G$
is built by `GkSourcePolicyData._build_phase` on a `CumulativeTable` of $1/H$, with
`bessel_phase`'s modulus as amplitude and `compute_analytic_G` as its numeric branch
(`test_quadsource_integral.py`'s module docstring). If $G$'s producer cannot drive the realistic
case, keep $G$ as it is and say why. That is not a stop: Part B measures the `G` term either way,
and prompt 29 owns $G$'s geometry.

**If `Case`'s `FakeModel` cannot drive a producer**, either:
- give the fixture a background the producer can run on, for instance the stand-ins'
  `const_w_model` at the same $w$; or
- show at one configuration per $b$ that the stand-in background and `FakeModel` give the same
  $H$, $c_s^2$, $\tau$ and friction to the precision the producer needs, and drive the producer on
  the stand-in.

Say which route was taken, and why. **Unchanged:** the numeric $T$ samples (exact), production's
seam (`drop_first_WKB_sample=True`), the table `cs_tau` with $z_{\rm init}$ off a node, and the
fixture's hand-over depth ($x_T \approx 19$). `Fixture.exact_functions`, `LG_functions` and their
tests stay as they are.

### 1.2 Tests

1. **New tests**, each named in the log:
   - (a) **the producer reproduces the exact $T$:** over each realistic $T$'s WKB region, its
     stored $T$ and $T'$ against the fixture's exact Bessel $T$ and $T'$, as a fraction of the
     envelope. Bound it from prompt 22's figures (stored rows within $7.6\times10^{-13}$ of the
     envelope on its stand-ins) with a stated margin, and quote the measured value. If $G$'s
     producer is driven, the same for $G$ against `gk_exact_phase_standin.exact_G`;
   - (b) **the consumer is consistent:** `phase.theta_deriv` against `omega`$(1+z)$, and `dlnM_dz`
     against a finite difference of $\log M$, over the WKB region. Bound each from the consumer's
     splines on this grid, and quote the measured value. This is prompt 14's test (a), on
     production's rows;
   - (c) **the matching:** at $z_{\rm init}$ the realistic $T$'s value and derivative equal the
     exact $T$ and $T'$, to the matching's arithmetic.
2. **Existing tests whose numbers move** are listed with old and new values.
   `TestAnalyticOracle.test_realistic_fixtures` is listed cell by cell, with prompt 14's cell
   (`b=0.2 q-smooth x_resp=100`) singled out. **A test that fails is a stop**; do not change its
   tolerance, report the margin.
3. **Deliberate breakage**, each recorded and reverted:
   - build the realistic $T$'s rows with a Liouville–Green `omega` (`LG_amplitude`'s) in place of
     the producer's: (b) must fail;
   - perturb the producer's match at $z_{\rm init}$ by $10^{-3}$ rad: (a) and (c) must fail;
   - drive the producer on a background with $w$ off by $10^{-3}$: (a) must fail.
4. **The eight roots** at the end, serially. A count that falls is a stop; a rise equals the tests
   added.

### 1.3 Part A's commit

`black` on every touched `.py` file. **One commit on the worktree's branch**, staged by explicit
path: test modules under `ComputeTargets/tests/`, the log `logs/25-the-seam-residue-at-the-repaired-code.md`
(Part A's half), and the board (25's row and item, "Part A landed"; no issue moves). No push, no
merge, no rebase. Then **stop and report**: the orchestrator reviews Part A before Part B starts.

---

## 2. Part B — B2's attribution, re-taken

### 2.1 The scripts

Successors of B2's scripts, under the worktree's `var/handover-25/scripts/` (gitignored), copied
back to `docs/handover/residue-25/scripts/` byte-identical in the records commit. They import what
still holds from `docs/handover/b2/scripts/b2_cells.py` and from `realistic_large_x.py`, and build
every case through Part A's `Case` at the dispatch SHA.

### 2.2 The objects and the terms

B2's objects (E, E′, R, five add-one, five remove-one: 13 per rung) and B2's ladder (A2's `RUNS`,
16 rungs: **208 cells**), with `REALISTIC_CEILING` as B2 had it: a cell above it is `not reached`.
The terms are prompt 14's, split so that no hybrid pairs a phase with another phase's derivative,
or an amplitude with another amplitude's log-derivative:

| term | accessors | was, in B2 |
|---|---|---|
| `f` | `QuadSource.functions.source` | `f` |
| `Tnum` | `T.T`, `T.dT_dz` | `Tnum` |
| `Tphase` | `T.phase`, `T.omega` | `phase` in `Trep`, `omega` in `TLG` |
| `Tamp` | `T.M`, `T.dlnM_dz` | `M` in `Trep`, `dlnM_dz` in `TLG` |
| `G` | `Gk.phase`, `Gk.sin_amplitude` | `G` |

`Tphase` and `Tamp` now carry the exact phase's error and the consumer's splines of its rows, and
no Liouville–Green truncation. If `TkSourceFunctions` has accessors since prompt 22 that the hybrid
must also replace to stay consistent (a piece or segment accessor, for example), add them to the
right row and say so. Completeness and disjointness are proven as B2 proved them, bit for bit
(prompt 13 §2.2).

### 2.3 What is computed

As prompt 13 §2.3: $D$, $A_i$, $B_i$, both interactions, and the geometry control $N_{E'}-N_E$,
each with its error. §2.3's additivity rule is unchanged.

**The expectations**, fixed in `state/terms.md` before the run:
- with every hybrid consistent, $A_i = B_i$ within the declared errors, for every term at every
  rung;
- `Tphase` and `Tamp`, each as a fraction of the rung's scale, are below a level **fixed in
  `terms.md` before the run**, with its basis: Part A's measured (a) and (b), carried into $N$
  with a margin of at most 10. That level is the test of decision question 4;
- nothing is expected of `f`, `Tnum` and `G`. Their sizes are the measurement.

If an expectation fails anywhere, report where; do not explain it away.

### 2.4 Before the launch

Saved under `var/handover-25/state/`:
1. **Construction:** R's $T$ objects, and $G$'s if driven, are Part A's at every rung.
2. **Completeness and disjointness** at `together` 980.
3. **Determinism** and **transparency**, as B2.
4. **Controls:**
   - E against B2's E cells (its checkpoint, `var/runs/handover-13-residue-20261027T110832/`,
     in the main checkout, read only), rung by rung. Any difference is the code's change since
     B2. Record it against the declared errors, without judging it;
   - E against A2's exact column, as B2 did;
   - E against B2-AT-HEAD's E cells (`docs/handover/b2-at-head/cells/`), rung by rung, recorded
     and not judged;
   - **B2's `R` object, re-run at the dispatch SHA at `together` 980 and $10^8$, against
     B2-AT-HEAD's `R` cells there and against its references** (`b2-at-head/reference/`,
     `b2-at-head/reference-1e8/`), with B2's unchanged `b2_cells.py`. These two cells run apart
     from the ladder and are recorded beside it. They say whether today's driver is still
     dishonest on the inconsistent fixture, which is the baseline §2.6's references are read
     against. If B2's harness no longer runs at the dispatch SHA, say why and skip this control;
     that is not a stop;
   - the geometry control at `together` 980.
5. **The stationary-point scan,** as B2. A sign change is a stop.
6. **`state/terms.md`:** §2.2's mapping, and §2.3's rule and expectations with their numbers,
   written last, before the launch. **Run no cell of the ladder before it exists**, smoke tests
   included. Test the scripts on a rung outside the ladder, for example `together` at
   $x_{\rm resp} = 300$, and say which.

### 2.5 The run

Registered: campaign `handover`, prompt `25`, slug `residue`. Detached; at most two cells at once;
a one-hour budget per cell, and a cell over it is `not reached`. **Verify in one check that it
started, and stop.**

**Its length.** At 07c's driver B2's `R` ladder took 821 s, and `R|together|1e8` alone about
480 s (B2-AT-HEAD §4, §7.6), so prompt 14 estimated about 6,000 s of cell time. The code has
changed since. The manifest's estimate is taken from §2.4's two `R` cells at the dispatch SHA, and
stated before the launch.

### 2.6 The references, after the run

**The fixture is consistent by construction, so its declared errors should be honest. That is
tested, not assumed.** With B2-AT-HEAD's scripts as successors (`ref_gqr.py` for 980;
`build_1e8.py`, `ref_1e8.py` and `score_1e8.py` for $10^8$), take Filon references
(`tools/filon_reference.py`, route B, four readings) for the four `G±q±r` calls of the new `R`, at
`together` 980 and at `together` $10^8$. Score each call by B2-AT-HEAD §7.2's rule: honest,
dishonest or between. Ray-free, on the laptop, as a registered run of its own (slug `refs`),
detached, with a projection first. B2-AT-HEAD's readings took 43 minutes at $10^8$.

**The expectation**, fixed in `state/terms.md` with §2.3's: every referenced call honest. A
dishonest call is reported in §8 with its ratio, and `[13-…]` is narrowed rather than closed.

### 2.7 What to write down

**`docs/handover/SEAM-RESIDUE.md` gains §8**, dated, additive: §0–§7 stay as written. §8 opens with
the direct answers to the six decision questions, then:
- what changed since B2: the fixture (Part A's route), the term split, the code since B2 and since
  07c; and the controls, B2's `R` at 980 and $10^8$ among them;
- the table of §1, re-taken: $D$ and the five terms per shape and rung, with errors, and
  additivity per rung against §2.3's expectations;
- `together` at 980 again: what carries its residue now;
- **the Liouville–Green term in $N$:** `Tphase` + `Tamp` against the level in `terms.md`, and
  against `f` and `Tnum`, per shape and rung. This is the comparison prompt 28 is planned on;
- `Tphase` and `G` against $x_{\rm resp}$ up to $10^8$ (decision question 6);
- Part A's (a) and (b), as the bound on production's representation in this fixture;
- §2.6's references: each `G±q±r` call's true error over its declared error, beside
  B2-AT-HEAD's for B2's `R`;
- what this still does not cover. B2's §7 list stands, less its items on the stored $T$ being
  exact Bessel and on `TLG`'s value. Add: the numeric $T$ samples are exact, so production's
  `TkNumericIntegration` error is not in `Tnum`; the hand-over sits at the fixture's depth, not
  where `find_phase_extremum` puts it; the grid is uniform, not production's.

Beside it, under `docs/handover/residue-25/`: `scripts/` and `out/` (tables and state).

---

## 3. What this prompt does not do

- No production code: not `TkWKBIntegration.py`, `TkSourceFunctions.py`, `GkWKBIntegration.py`,
  `GkSourcePolicyData.py`, `QuadSourceIntegral.py`, `phase_groups.py`, `exact_phase.py`,
  `Collocation/` or `AdaptiveLevin/`.
- No real-store measurement, and nothing on QCD. QCD's flags are prompt 26's; the acceptance
  build is prompt 32's.
- It does not edit B2's or prompt 14's scripts, B2's sections of SEAM-RESIDUE.md, or any other
  record.
- No hand-over depth, grid density or remedy is chosen. Those are prompts 28–30.

---

## 4. Acceptance

**Part A**
1. The realistic $T$, and $G$ if driven, are production's producers' rows, by the route §1.1
   names.
2. Tests (a)–(c) pass, with their measured values quoted. The breakages are caught; every moved
   number is listed, prompt 14's cell among them.
3. The eight roots: none falls; `ComputeTargets` rises by the tests added.

**Part B**
4. The run is registered and `done`; every cell is `ok` or `not reached`. `state/terms.md` is
   older than the manifest, and no ladder cell ran before it existed.
5. Completeness holds bit for bit; the controls are recorded.
6. $A_i = B_i$ for every term at every rung within the declared errors, or every exception is
   reported.
7. §2.6's references are taken and scored; every call is honest, or every exception is reported.
8. `Tphase` and `Tamp` are below `terms.md`'s level at every rung reached, or every exception is
   reported.
9. SEAM-RESIDUE.md §8, opening with the six answers; board, issues and `docs/OPEN_ISSUES.md` per
   §5.

---

## 5. Stop conditions, the log, the board

**Stop and ask** if:
- the Gate fails;
- an existing test fails after Part A;
- $T$'s producer cannot be driven on the realistic case **and** neither fallback of §1.1 can be
  shown equal to it;
- completeness fails, or a hybrid cannot be built without a production change;
- the stationary-point scan finds a sign change;
- a cell raises for any reason other than its budget;
- anything needs Ray, a datastore, the lock or the Mac Studio.

**The log:** `logs/25-the-seam-residue-at-the-repaired-code.md`, in `qcd-background-audit` README
§5.1's form, with every deviation classified. Part A writes its half and Part B completes it.

**The records commit**, on the worktree's branch after the runs, holds:
- `docs/handover/residue-25/` and SEAM-RESIDUE.md §8; the log completed;
- the board: 25's row and item, §3 and §4. `[13-…]` moves to §4 if acceptance items 6 and 7 hold;
  otherwise it is narrowed with what failed;
- on their own boards, dated: `[00-tk-lg-truncation-floor]` and
  `[07-lg-derivative-truncation-at-handover]` closed if item 8 holds, otherwise narrowed;
  `[05-numeric-region-…]` and `[06-source-spline-…]` narrowed with §8's figures for `Tnum` and `f`,
  and left to prompt 28;
- `docs/OPEN_ISSUES.md` corrected by counting;
- a §3 issue for anything found and not fixed.

The copied scripts are records. If they are not `black`-clean, add
`docs/handover/residue-25/scripts/` to `docs/UNFORMATTED_RECORDS.md` in the same commit, and say
so in the log. Commit messages per `CLAUDE.md`. No push, no merge.
