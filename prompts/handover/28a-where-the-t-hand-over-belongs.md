# Prompt 28a — where the $T$ hand-over belongs

**Campaign:** [`README.md`](README.md) · **Board item:** **28a**, D9's optimisation for $T$, from the
re-plan of 2026-12-20 (README §3, "Re-planned 2026-12-20") · **Board:**
[`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-20, after prompt 28 landed (`e6fc7b1f3`, its SHA recorded in `13d0b01ee`).
**Where it runs:** **on the Mac Studio**, in its checkout at the dispatch SHA, Ray-free. It uses no
datastore and no lock. Its runs take most of a day, and the Mac Studio is always on; prompt 28's
Part B, run on the laptop, lost ten cells to a sleep (re-planned 2026-12-20, by the user). It is
orchestrated by a Claude Code session on the Mac Studio, started from the laptop
([`orchestrator/prompt-28a.md`](orchestrator/prompt-28a.md)), possibly from a session that did not
orchestrate 28. **It writes only under `var/handover-28a/`** and its registered runs' directories,
and runs no git command that writes. The laptop copies the records back and commits them.
**Changes production:** no. **Changes tests:** no. Its records commit adds `docs/` scripts, a record
and a log.
**It amends prompt 28.** Prompt 28 measured $T$'s hand-over at the nine extrema between $z_{e2}$ and
$z_{e4}$, and the user chose the shallowest, the minimum #1 (README §7 **D9**). But the measurement
stopped where the exact phase's domain stops, $z_{e2}$, and $|D|$ was still falling there. D9 asks
for the hand-over's place to be **optimised**, balancing the numerical fidelity reachable on each
side of it, with a hand-over a fixed number of e-folds inside the horizon considered beside one at
an extremum, and with the same method then applied to $G$. This prompt does that for $T$, and writes
the method down so that prompt 29 can apply it to $G$.
- **Part A (§1): the hand-over on production's models.** On LambdaCDM and QCD at production's 50
  $k$, with the exact phase's domain top raised, at every candidate point: each side's error as the
  consumer receives it.
- **Part B (§2): $D$ end to end, shallower.** On prompt 25's fixture, $D$ and its five terms with
  $T$'s depth scanned up towards horizon crossing, at $b = 0$ and $b = 0.2$.

**It ends in two decisions of the user's** (§3.3), put to them before the records commit: the
method, which prompt 29 will apply to $G$, and $T$'s hand-over place, which stays provisional until
prompt 30 fixes one remedy for both sectors (the user's sequence of 2026-12-20, README §7 D9).

**Owns:** nothing that closes here. It re-measures `[05-numeric-region-…]` and
`[06-source-spline-…]` (`source-remediation`, assigned to prompt 30) and this board's
`[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]` (I1) and
`[28-q-smooths-f-term-does-not-move-with-the-t-depth]` (I3), and narrows each with what it finds.
**Recommended model:** **Opus**.

---

## The decision questions

The record (§3) opens with a direct answer to each, with a number where there is one, traced to an
output. "Not established" is an answer, with its reason.

1. **The domain top.** With `TOP_EFOLDS` at 1 and at 0, on LambdaCDM and QCD at the 50 $k$, does
   the exact phase solve? For each top, give per $k$:
   - whether `build_exact_phase` returns or raises, and the reason it raises;
   - $K$'s own error at the top and at $z_{e2}$, against a re-solve at a tighter $K$ tolerance;
   - $K$'s $2\theta$ admixture against depth, from $z_{e5}$ up to the top;
   - Radau's step count.

   Does raising the top change anything below $z_{e2}$? Give the largest change in $\alpha$ and in
   $R$ between the raised top and today's top, at the nodes from $z_{e2}$ down to $z_{e6}$.
2. **The candidate points.** Per $(\text{model}, k)$, list:
   - every extremum of the numerical $T$, maxima and minima, from the highest top that solves down
     to $z_{e4}$;
   - the fixed depths $N \in \{0, 0.25, 0.5, \dots, 3.5\}$ e-folds inside the horizon that lie below
     that top.

   For each, give $x_T$ and its margin below the top. **Across $k$, how much does $x_T$ vary at a
   fixed $N$, and at a fixed extremum?** That is the uniformity a fixed phase buys.
3. **The numerical side at each point.** As prompt 28 Q2 and Q3 read it: $f$'s source spline, and
   the numerical $T$'s solver error and consumer spline, in $T$ and $dT/dz$, per envelope, over the
   region and its last e-fold, with the radians per grid interval at the switch node.
4. **The representation side at each point.** As prompt 28 Q4 reads it, and also split:
   - the consumer's error against the tight reference, from the point down to $z_{e6}$, in $T$ and
     $dT/dz$, and whether it holds prompt 18's bar;
   - **its parts:** the error of the consumer's splines of $\ln M$, of $(1+z)\,d\ln M/dz$ and of
     $\phi$, each against the representation evaluated directly, at the nodes and log-midpoints of
     the first e-fold below the point and over the rest;
   - the match's continuity, the Liouville–Green diagnostic, and $\omega^2$'s sign at the point;
   - on QCD, every declared point newly inside the WKB band, and the consumer's error on its
     interval and above it.

   **Where do the two sides cross?** For each model, the depth at which the representation side's
   worst error first exceeds the numerical side's, in $T$ and in $dT/dz$.
5. **Position against density.** At three points per model (today's stop, the minimum #1, and the
   point where the two sides cross in Q4), read Q3's numerical side again with production's grid
   refined by two over the last e-fold above the switch node and the overlap below it. How much
   does halving the interval move each figure, beside how much moving the point does?
6. **$D$ against depth, up towards horizon crossing.** On prompt 25's fixture, give $D$ and its five
   terms per depth, $b$, shape and rung (§2.2). Does $|D|$ reach a minimum, and at what $N$? Which
   term bounds it there, and which term grows above it? Do `Tphase` and `Tamp` stay below prompt
   25's levels at every depth?
7. **The controls and the references.**
   - With `TOP_EFOLDS` at 2, do Part A's points from prompt 28 reproduce prompt 28's figures, and do
     Part B's cells at $N = 2.25$ and $N = 3.5$ reproduce prompt 28's checkpoint bit for bit?
   - With the top raised, by how much do the same cells move?
   - Are R's declared errors honest at the shallowest depth reached and at the depth of least
     $|D|$?
8. **The method.** Write down the procedure that chose among the points, so that prompt 29 can
   apply it to $G$:
   - the quantities it needs on each side of the hand-over, and how each is measured;
   - at least two criteria for combining them, each stated so that it picks a point mechanically.
     For example: the shallowest point at which the representation side still holds prompt 18's
     bar on both models; or the point that minimises the larger of the two sides' worst consumer
     errors; or the fixture's least median $|D|/S_N$. For each criterion, the point it picks on each
     model;
   - which parts of it are particular to $T$, and what $G$ will need instead: it is assembled from
     runs at many $z_{\rm source}$, and its hand-over is in $z_{\rm response}$ per source.

   **The user chooses the method.**
9. **$T$'s hand-over place.** List the options: D9's minimum #1; the point each criterion of Q8
   picks; and today's stop, for reference. Give each its figures from Q3–Q6. List what each would
   move in production (§0.1), including what it moves for $G$ through anything the two sectors
   share. **The user chooses**, provisionally: prompt 30 fixes one remedy for $T$ and $G$ together,
   after prompt 29.

---

## Read first

Every path is read at the dispatch SHA.
1. **The plan and the decision being amended.** README §3, "Re-planned 2026-12-20"; §6 item 4;
   §7 **D2**, **D8** and **D9** entire, with D9's sequence of 2026-12-20. The board's preamble
   paragraphs on prompts 28 and 34.
2. **Prompt 28, entire:** [`28-the-t-hand-over-depth-after-the-repair.md`](28-the-t-hand-over-depth-after-the-repair.md),
   its log, and its record [`docs/handover/T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md) with
   [`t-stop-depth/`](../../docs/handover/t-stop-depth/): `scripts/` (this prompt's scripts are their
   successors), `out/state/terms.md`, `out/tables_partA.md`, `out/tables_partB.md` and `issues.md`.
3. **The issues it re-measures:** `[05-…]` and `[06-…]` on `source-remediation`'s board, with every
   narrowing; this board's `[28-…]` I1 and I3, and
   `[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]` and
   `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, which are the
   representation side's known weaknesses. `[17-kc-with-no-boundary-condition-…]` is Inert because
   the junction stays at $z_{e5}$; this prompt does not move it.
4. **The exact phase.** [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md)
   §1. `ComputeTargets/exact_phase.py`: the module docstring, `TOP_EFOLDS`, the settings dict (its
   `int(TOP_EFOLDS)`), `build_exact_phase` and its domain check. `Collocation/kummer_ivp.py`.
   `CosmologyConcepts/wavenumber.py`: `WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS` and
   `_solve_horizon_exit`.
5. **The consumer's representation side.** `ComputeTargets/TkSourceFunctions.py`, `_build_WKB` and
   its comments on the $\ln M$ and $(1+z)\,d\ln M/dz$ splines. `ComputeTargets/TkWKBIntegration.py`,
   `_match`.
6. The code that sets the place, as prompt 28 §0.1 lists it, and `ComputeTargets/handover.py`.
7. Campaign [`README.md`](README.md) §5 and §5.1; `CLAUDE.md`, "Long-running jobs — the run
   registry"; [`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md).

**Gate** (check, and save the output in the log):
- you are in the Mac Studio's checkout, `/Users/ds283/Documents/Code/SecondaryGWKit`, at the
  dispatch SHA, with `git status --short` empty there;
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on this host;
- `docs/handover/t-stop-depth/scripts/` hashes as `docs/handover/t-stop-depth/out/script_hashes.md`
  records;
- `uptime`, saved: the Mac Studio may be loaded by other work, and the projections allow for it.

---

## 0. What this amends, and what it stands in for

### 0.1 Why

Prompt 28 found, on the fixture, $|D|$ least at its shallowest depth at 20 of 32 cells, and on the
models, $f$'s spline error falling from $2$–$3\times10^{-4}$ at today's stop to $1$–$3\times10^{-6}$ at
the minimum #1, as $x_T^{5.1}$. The two terms that bound $D$, `f` and `Tnum`, are on the numerical
side, and both fall as the hand-over moves shallower. The representation's terms, `Tphase` and
`Tamp`, grew 20–80 times from $N = 3.5$ to 2.25 but stayed at 0.04 of prompt 25's levels. Nothing
measured has yet stopped $D$ falling. What stopped the scan was the exact phase's domain top,
$z_{e2}$, and the user has ruled that a choice, not a principle: `TOP_EFOLDS = 2` was prompt 17's
one e-fold of margin above $z_{e3}$ (D9).

**What is expected to stop it**, and is measured here, not assumed: toward horizon crossing the
exact phase stops being non-oscillatory. $K$'s $2\theta$ admixture grows, the non-oscillatory phase
stops being unique, and the consumer's splines of $\ln M$, $(1+z)\,d\ln M/dz$ and $\phi$ begin to
carry oscillation. The spline error that a shallower hand-over removes from the numerical side
reappears on the representation side. The best place is where the two meet, and the grid's density
there is a second lever on the numerical side.

### 0.2 The stand-ins

At the dispatch SHA. **This prompt changes no production file.** Each stand-in is in the harness's
own process, and the log lists every one:
1. **The exit-time object**, prompt 28's: it forwards every attribute of the real one, except
   that `z_exit_subh_e3` is $\max(z_{e3}, z_{\rm init})$ (the user's ruling of 2026-12-18). It also
   answers `z_exit_subh_e0` and any depth production does not store, from production's own
   `_solve_horizon_exit(cosmology, k, offset_subh=N)` at production's tolerances. Production stores
   whole depths 1–6 only (`WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS`), and `z_exit` is depth 0.
2. **`TOP_EFOLDS`**, set to 1 or 0 in the harness's process, not in the file, as prompt 28 set
   `K_TOL`. Its value is part of the exact phase's cache key (`top_efolds` in the settings), so the
   solves at each top are cached apart. **Whole numbers only:** the settings take
   `int(TOP_EFOLDS)`, so a fractional top would need a production change, which this prompt does
   not make. Say so in the record.
3. **A fixed-depth point.** Production stops at the extremum `find_phase_extremum` returns. For a
   point at a fixed $N$, the harness ends the production-level row at $z_{eN}$, with $(T, T')$ there
   from the production-level dense replica. That is how prompt 28 took the minima (its log,
   deviation 5).
4. **Part B's in-process `Exit` swap**, prompt 28's, approved by the user on 2026-12-18.

Anything else that refuses a point is a finding if it is a `KummerSolveError` at a raised top
(Q1), and a stop (§6) otherwise.

---

## 1. Part A — the hand-over on production's models

Ray-free, no store. Scripts under `var/handover-28a/scripts/` in the Mac Studio's checkout,
successors of prompt 28's `d28_*.py`. The laptop copies them to
`docs/handover/t-hand-over-place/scripts/` byte-identical for the records commit.

### 1.1 The set-up

Prompt 28 §1.1's, unchanged: the two models by prompt 17's route, the 50 $k$, the sector $T$, and
the numerical $T$ at production's, tight and tightest levels. Prompt 28's envelope definitions are
kept: copy them into this prompt's `terms.md` unchanged.

### 1.2 The domain tops, and the points

- **The tops:** `TOP_EFOLDS` $\in \{2, 1, 0\}$. 2 is the control (§1.4). A top that raises at a $k$
  is recorded with the reason; the scan at that $(\text{model}, k)$ continues at the next top down.
- **The points:** Q2's, below the highest top that solves at that $(\text{model}, k)$: every
  extremum from the top down to $z_{e4}$, found as prompt 28 found them, and every fixed $N$ in
  steps of 0.25.

### 1.3 What is read at each point

Prompt 28 §1.3 (a)–(c), at every point and the highest top that solves, with these additions:
- **(c), split** as Q4 says. The parts are each read against the representation evaluated directly
  (`TkWKBIntegration`'s own values on the pieces), so that a spline's error is not confused with
  the representation's.
- **$K$ against depth** (Q1): its own error and its admixture at each point, not only at the stop.
- **Density** (Q5): at Q5's three points per model, (a) and (b) again on the refined grid. The
  harness forms the refined nodes; production's grid is not changed.
- **The crossing** (Q4): read off (a)–(c), per model and $k$.

### 1.4 The controls

All recorded, none judged:
- at `TOP_EFOLDS = 2`, prompt 28's nine extrema per $(\text{model}, k)$ reproduce prompt 28's
  Part A figures (`t-stop-depth/out/run-prod/`), bit for bit where the inputs are unchanged;
- today's stop against `numeric_T_stop`, bit for bit;
- at the raised tops, the change at prompt 28's points (Q1's last part).

### 1.5 Part A's run

Registered: campaign `handover`, prompt `28a`, slug `place-prod`. Detached, with a projection from
two timed $k$ stated first. **`state/terms.md` (§2.4) exists before it launches.** Verify in one
check that it started, and stop.

---

## 2. Part B — $D$ against depth, shallower, on prompt 25's fixture

### 2.1 The scripts

Successors of prompt 28's `d28_cells.py`, `d28_fixture_driver.py` and `d28_launch_fixture.py`. The
depth and $b$ are set as prompt 28 set them. The fixture's exact phase takes §0.2's `TOP_EFOLDS`.
**No test module changes.** $G$'s seed stays at `G_SEED_EFOLDS_SUBH`.

### 2.2 The ladder

- **Depths:** $N \in \{0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.5\}$. At $b = 0$, $x_T = e^N/\sqrt3$,
  from 0.95 at $N = 0.5$ to 5.5 at 2.25. 2.25 and 3.5 are the controls against prompt 28.
- **The top:** the fixture's exact phase at `TOP_EFOLDS = 0`. If it does not solve there at some
  $(b, N)$, use 1 and record the depths it cannot reach. If neither solves, stop and ask.
- **$b \in \{0, 0.2\}$**, and A2's 16 rungs, as prompt 28 had them. `not reached` and
  `not reachable` as there.

### 2.3 The objects and the terms

Prompt 28 §2.3's, unchanged: E′, R and the five E′+$i$ at every cell; E and the five R−$i$ at
`together` 980 and each shape's top reached rung; the oracles once per $b$; completeness and
disjointness proven bit for bit at `together` 980 at $N = 0.5$ and $N = 2.25$, at both $b$.

### 2.4 Before any launch: `state/terms.md`

Under `var/handover-28a/state/`, written last before Part A's launch and older than every manifest.
No point of Part A and no ladder cell of Part B runs before it exists, smoke tests included. Test the
scripts off the ladder and off the 50 $k$, and say on what. It holds:
1. prompt 28's envelope definitions, copied unchanged, and (c)'s split;
2. prompt 28 §2.3's mapping and prompt 25's additivity rule;
3. **the expectations, each with its basis:**
   - at `TOP_EFOLDS = 2`, Part B's cells at $N = 2.25$ and $3.5$ equal prompt 28's checkpoint bit for
     bit;
   - `Tphase` and `Tamp` stay below $L_{\rm phase} = 1.5\times10^{-7}$ and
     $L_{\rm amp} = 1.7\times10^{-8}$ of the scale. These are prompt 25's levels, kept, and not
     re-derived after any cell runs;
   - $A_i = B_i$ within the declared errors wherever both are computed;
   - **a prediction for where the two sides cross**, with its basis. For example: the numerical
     side falls as $x_T^{5.1}$ (prompt 28); the representation side's spline error grows with the
     $2\theta$ admixture, which grows as $x_T$ falls. It is a prediction to test, not a model to fit;
4. **the criteria of Q8**, stated before any cell runs, so that the point each picks is read off the
   tables, not chosen after them;
5. the projection of each run, from timed cells at the dispatch SHA.

### 2.5 The checks before Part B's launch

Prompt 28 §2.5's, at every $(b, N)$: construction, completeness, determinism and transparency, the
stationary-point scan, and the control of §2.4 item 3 at `together` 980 and $10^8$.

### 2.6 The run

Registered: campaign `handover`, prompt `28a`, slug `place-fixture`. Detached, at most two cells at
once, a one-hour budget per cell. **Verify in one check that it started, and stop.**

### 2.7 The references, after the run

Filon references for R's four `G±q±r` calls at `together` 980, at the shallowest $N$ reached and at
the $N$ of least median $|D|$ (if that is 2.25 or deeper, at $N = 1.0$ instead), at both $b$: 16 calls.
Prompt 28's `refs_d28_*.py` as successors, scored by B2-AT-HEAD §7.2's rule. Registered (slug
`refs`), detached, with a projection first. The expectation, fixed in `terms.md`, is every call
honest.

---

## 3. What to write down

### 3.1 The record

Written on the Mac Studio as `var/handover-28a/T-HAND-OVER-PLACE.md`, with the log as
`var/handover-28a/log.md` and `var/handover-28a/issues.md`. The laptop places them as
**`docs/handover/T-HAND-OVER-PLACE.md`**, the log and `docs/handover/t-hand-over-place/issues.md`.
The record is dated. It opens with the direct answers to Q1–Q9, then:
- Q1's table per top, model and $k$;
- per point and model: $x_T$, each side's figures, and the crossing. LambdaCDM's range over $k$;
  QCD per $k$ where the facts vary;
- Q5's density table beside the position table;
- Part B's tables: $D$ and the five $A_i$ per $(b, N, \text{shape}, \text{rung})$, with errors, and
  additivity where tested; $D$ against $x_T$, the least $|D|$ marked;
- the expectations of `terms.md`, each held or not;
- the controls and the references;
- **the method** (Q8), written to be read by prompt 29 without this record's tables;
- §3.3's options;
- **what this does not cover:** $G$ (prompt 29); a fractional domain top, which needs a production
  change; the junction ($z_{e5}$); the stop's root tolerance (C1); the fixture's uniform grid,
  exact samples and constant $w$; and $x_{\rm resp} \le 10^8$.

Beside it, `docs/handover/t-hand-over-place/`: `scripts/`, `out/` and `issues.md`. Write links as
they will read from `docs/handover/`. **What `out/` keeps** is open
(`[28-which-outputs-a-record-keeps-is-not-decided]`). Gather under `var/handover-28a/out/` the
checkpoints, state, tables and run metadata; per-cell outputs stay in the run directories on the
Mac Studio unless the user asks for them.

### 3.2 Additive, and nothing else rewritten

T-STOP-DEPTH.md and every earlier record stay as written.

### 3.3 The decisions, put to the user

1. **The method:** Q8's criteria, each with the point it picks on each model. The user chooses
   which, or another.
2. **$T$'s place:** Q9's options, each with its figures and what it moves. The user chooses,
   provisionally until prompt 30.

**Recommend nothing.** The laptop session puts both to the user before the records commit, and the
commit records the choices as README §7 **D10**.

---

## 4. What this prompt does not do

- No production code and no test module. In particular, not `exact_phase.py`'s `TOP_EFOLDS`,
  `integration_tools.py`, `TkNumericIntegration.py`, `TkWKBIntegration.py`, `TkSourceFunctions.py`,
  `wavenumber.py` or `main.py`.
- Nothing on $G$ (prompt 29) and no remedy (prompt 30).
- Not the junction depth. `[17-kc-…]` stays Inert.
- No store, no Ray, no lock. On the Mac Studio, nothing written outside `var/handover-28a/` and the
  runs' directories, and no git command that writes.
- No cost argument (README §0.4). Cost is recorded as a fact, never a reason for a place.

---

## 5. Acceptance

**Part A**
1. The run is registered and `done`. Every (model, $k$) is `ok`, or reported with its reason.
2. Today's stop reproduces `numeric_T_stop` bit for bit, and §1.4's control at
   `TOP_EFOLDS = 2` holds or every difference is attributed.
3. Q1 is answered at both raised tops, and Q3–Q5 at every point, with the reference's own error
   beside every figure.
4. §0.2's stand-ins are the only production behaviour stood in for, and the log lists them.

**Part B**
5. Both runs are registered and `done`, or every cell not `ok` is accounted for. `state/terms.md` is
   older than every manifest.
6. Completeness holds bit for bit at §2.3's four points, and §2.5's checks are saved.
7. The controls at $N = 2.25$ and $3.5$ hold, or every difference is attributed.
8. Every expectation in `terms.md` is held, or every exception is reported.
9. The 16 references are taken and scored.

**The record**
10. T-HAND-OVER-PLACE.md opens with Q1–Q9, each consistent with its tables. The method stands on
    its own. §3.3's options carry their figures and no recommendation.
11. The laptop's records commit: board, issues and `docs/OPEN_ISSUES.md`, per §6, with the user's
    decisions recorded as D10.

---

## 6. Stop conditions, the log, the board

**Stop and ask** if:
- the Gate fails;
- the exact phase raises at `TOP_EFOLDS = 2` anywhere prompt 28 found it solving;
- anything refuses a point for a reason other than a `KummerSolveError` at a raised top;
- today's stop does not reproduce `numeric_T_stop` bit for bit;
- a test module or a production file would have to change;
- completeness fails, or the stationary-point scan finds a sign change;
- a cell raises for a reason other than its budget or reachability;
- the fixture's exact phase solves at neither raised top;
- anything needs Ray, a datastore or the lock;
- a write would fall outside `var/handover-28a/` and the runs' directories, or a git command would
  write.

**The log:** `var/handover-28a/log.md`, placed as `logs/28a-where-the-t-hand-over-belongs.md`, in
`qcd-background-audit` README §5.1's form, with every deviation classified.

**The records commit** is the laptop session's, after the copy-back and the user's decisions. It
holds:
- `docs/handover/t-hand-over-place/` and `docs/handover/T-HAND-OVER-PLACE.md`;
- the log;
- the board: 28a's row, item E2, §3 and §4;
- **the decisions as README §7 D10**, dated, with the evidence linked;
- `[05-…]` and `[06-…]` narrowed with the new figures on `source-remediation`'s board, still
  assigned to prompt 30; I1 and I3 narrowed, or closed if a measurement here settles them;
- a §3 issue for anything found and not fixed, in `issues.md` and on the board;
- `docs/OPEN_ISSUES.md`, corrected by counting.

The copied scripts are records. If they are not `black`-clean, add
`docs/handover/t-hand-over-place/scripts/` to `docs/UNFORMATTED_RECORDS.md` in the same commit.
Commit messages follow `CLAUDE.md`. No push without the user's word.
