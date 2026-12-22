# Prompt 29 — where the $G$ hand-over belongs

**Campaign:** [`README.md`](README.md) · **Board item:** **29** (D1, B4's measurement, and D9's optimisation for
$G$) · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-22, after prompt 28a landed (`32521189e`) and D10 was corrected (`56751b53f`).
**Where it runs:** **on the Mac Studio**, in its checkout at the dispatch SHA, Ray-free, with no datastore and no
lock, as 28a ran ([`orchestrator/prompt-29.md`](orchestrator/prompt-29.md)). **It writes only under
`var/handover-29/`** and its registered runs' directories, and runs no git command that writes. The laptop copies
the records back and commits them.
**Changes production:** no. **Changes tests:** no.
**Recommended model:** **Opus**.

Prompt 28a measured where $T$ should hand over from the numerical solution to the exact phase, and the user placed it
at $N = 1.5$ e-folds inside the horizon, provisionally (README §7 **D10**). This prompt does the same for the
Green's function $G_k(z_s, z_r)$, by the same method, and prompt 30 then builds one remedy for both.

- **Part A (§1): the geometry.** Which representation each response row uses, today and under the candidate
  arrangements, on the grids that ship.
- **Part B (§2): both sides on production's models.** The error of the numerical and of the represented $G$, as the
  consumer receives them, against depth.
- **Part C (§3): end to end on prompt 25's fixture.** $G$'s term of $D$ against $G$'s depth, with $T$ held at
  $N = 1.5$, and whether the two sectors' errors stay independent.

**It ends in decisions of the user's** (§4.3): $G$'s place and arrangement, and **D7**.

**Owns:** the measurements for `[03-numeric-g-consumer-spline-is-the-dominant-error-near-the-hand-over]`
(`tolerance-convergence`), `[03-the-g-crossover-is-one-super-horizon-node-on-every-complete-row]`,
`[03-gksource-wkb-holes-above-the-primary-run]`, `[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]`
and `[28a-t-and-g-share-one-top-efolds]`. Prompt 30 keeps their remedies.

---

## 0. What a reader of 28a needs to know about $G$

### 0.1 Two redshifts, and four settings

$T$ is one solution per $k$. $G$ is a function of a source redshift $z_s$ and a response redshift $z_r \le z_s$:
one run per $z_s$, sampled at many $z_r$. The source integral reads it the other way round, at **one $z_r$, as a
function of $z_s$**. So a **row** here is one $(k, z_r)$, and the consumer's splines run over $z_s$, across runs.
Depth $N$ always means e-folds inside the horizon; say of which redshift, $N_s$ or $N_r$.

Four settings make today's hand-over. The numbers in brackets are depths.

| setting | what it does | where |
|---|---|---|
| the **stop** | each numerical run ends at the first maximum of $G$ in $z_r$, searched from $N_r = 3$, or from $z_s$ if deeper. It seeds the phase there | `GkNumericIntegration.py:138` |
| the **switch** (3.5) | sources above it are seeded from their numerical run; sources below it start on the phase at $z_s$, with $G = 0$, $G' = 1$ | `main.py:466` |
| the **cut** (4) | the deepest source with a numerical run | `main.py:2058` |
| the **sample limit** (3) | seeded rows are sampled at $z_r \le \min(z_{e3}, z_{\rm init})$ | `main.py:2344` |

They were chosen before the phase was repaired. README §2 (q) argued their trade-offs from the Liouville–Green
truncation, which production no longer has: since prompt 23 the phase is Kummer's exact one. Do not carry that
argument forward.

### 0.2 Two facts checked when this was written

- **$G$ has no turning point near the horizon.** $T$'s $\omega_{\rm eff}^2$ is negative at $N \le 0.75$, and D10 keeps clear
  of it. For $G$ at production's 50 $k$, $(1+z)^2\omega_{\rm eff}^2 = e^{2N}$ on LambdaCDM to four figures at every depth from
  $N = -2$ to 1.5. On QCD it is positive at all 50 $k$ from $N = -1$ to 1.5 (at least 0.027 at $-1$ and 0.89 at 0), and
  negative at 23 of 50 at $N = -2$. So $T$'s practical limit does not carry over, and the scan goes outside the horizon.
- **A single depth may remove the overlap problem altogether.** Suppose the stop, the switch, the cut and the sample
  limit all sit at one depth $N$. Then a row with $z_r \ge z_{eN}$ is numerical at every source, and a row with
  $z_r < z_{eN}$ is on the phase at every source: seeded above $z_{eN}$, started at the source below it. No row
  would be `mixed`, so there would be no crossover to choose, no overlap to size and no hole, and D7 would have nothing
  left to decide. **This is an argument, not a measurement.** Q2 tests it on the shipping grids. What it leaves to
  measure is the join: the consumer's splines in $z_s$ cross $z_{eN}$, where seeded rows meet rows started on the phase (Q5).

### 0.3 The candidate arrangements

| name | stop | switch | cut | sample limit |
|---|---|---|---|---|
| **today** | first maximum below 3 | 3.5 | 4 | $\min(3, \text{stop})$ |
| **joined($N$)** | the fixed depth $N$ | $N$ | $N$ | $N$ |
| **shifted($N$)** | first maximum below $N$ | $N + 0.5$ | $N + 1$ | $\min(N, \text{stop})$ |

`shifted(3)` is today. `shifted` keeps today's design and moves it; `joined` drops the overlap. Both are measured,
because D9 asks for a fixed depth to be compared with an extremum.

### 0.4 The stand-ins

No production file changes. Everything below is in the harness's own process, and the log lists each one.
1. **The exit-time object** of 28a (`d28a_common.ExitTimes`), which also answers depths production does not store, from
   `_solve_horizon_exit(cosmology, k, offset_subh=N)`. For $G$, `z_exit_subh_e3` answers the arrangement's sample
   limit, because `GkWKBIntegration.py:435` refuses a sample above it.
2. **The exact phase's top, for $G$'s solve only:** `TOP_EFOLDS` set to 1, 0 or $-1$ around the $G$ solve. It takes
   whole numbers only, so for a given $N$ use the nearest whole depth at or above (shallower than) it. The top is in
   the cache key, so solves are kept apart. Rounding can put a depth equal to
   its top just above it, where a read is refused (28a met this at $N = 1$): use the next top up there. $T$'s solve keeps the top its control used.
3. **The stop.** For `joined`, $(G, G')$ at $z_{eN}$ from the production-level run's dense replica, as 28a did for $T$.
   For `shifted`, production's own search, begun at $N$. If it misbehaves where it starts
   (`[28a-the-stop-search-jumps-its-window-where-omega-is-small]`), record that and find the maximum by scanning, as 28a did.
4. **The switch, the cut and the sample limit**, formed by the harness as `main.py` forms them.
5. **The fixture's seed**, `realistic_producers.G_SEED_EFOLDS_SUBH`, set in-process to Part C's $N$, with the exit-time
   object of item 1 for the fixture's $G$.

If a point needs any other stand-in, stop and ask.

---

## The decision questions

The record opens with a direct answer to each, with its number and the output it comes from. "Not established" is an
answer, with its reason. Q2 is Part A; Q3 is a set of solves made after it; Q1 and Q4 to Q6 are Part B; Q7 and Q8 Part C.

1. **Today's hand-over.** On production's default grids, for each $k$: at which $N_r$ do rows stop being read from the
   numerical $G$? In those rows, how many radians of $G$'s phase in $z_s$ does the deepest source-grid interval span, and what error does the
   consumer receive there? Is the 1e-04 to 9e-03 of `[03-numeric-g-consumer-spline-…]` still what a consumed
   row carries, and in how many consumed rows? On `mixed` rows the crossover is a super-horizon node: how large is the
   error of each side there?
2. **The geometry of each arrangement.** For today, `joined($N$)` and `shifted($N$)`: how many consumed rows are numerical,
   `mixed` and on the phase? How many `mixed` rows are `minimal`, `incomplete` or without overlap? How many source
   intervals does the overlap hold, at least? How many holes? How many rows have too few nodes to spline
   (`MIN_SPLINE_DATA_POINTS`), and is any of them consumed? **Does `joined($N$)` have no `mixed` row at any $N$, on both
   models?** Give the count, and every exception.
3. **The solve above $z_{e2}$.** Does $G$'s exact phase solve with its top at 1, 0 and $-1$, at all 50 $k$ on both
   models? Give $K$'s own error and its $2\theta$ admixture against depth. Does raising the top change any value
   below $z_{e2}$? If it fails at $-1$, at how many $k$, and with what reason?
4. **The two sides against depth.** At each $N$, on each model:
   - **the numerical side**, $E_{\rm num}$: over consumed numerical rows, the worst error of the consumer's spline of $G$ in
     $z_s$, and the solver's own part of it;
   - **the represented side**, $E_{\rm rep}$: over consumed rows on the phase, the worst error of the consumer's $G$, and of
     the phase rate in $\log(1+z_s)$ that the Levin quadrature reads.

   At what $N$ does one overtake the other? How much does each vary with $k$, and which $(z_s, z_r)$ carries the worst?
5. **What sets the represented side's error.** Split it: the splines of $\ln A$ and of $\varphi_G$ in $z_s$, against the stored
   rows evaluated directly, and the stored rows against the reference. Separately:
   - **at the join**: the step in $\ln A$ and $\varphi_G$ between seeded and started rows at $z_{eN}$, and the error in the
     intervals beside it;
   - **near the diagonal**, $z_s \to z_r$, where the spline ends;
   - **outside the horizon**, where the seeded rows are read;
   - **on QCD**, beside each declared point, in $z_s$ and in $z_r$.
6. **Position against density, and fixed depth against extremum.** At today's place, at $N = 1.5$ and at the crossing of Q4, how
   much does halving the source grid's interval move each side, against how much moving $N$ does? At equal $N$, does
   `shifted` differ from `joined` in either side's error? How much does $G$'s phase at the stop vary with $z_s$ under each?
7. **End to end.** With $T$ at $N = 1.5$, how do $A_G$ and $|D|$ move with $G$'s depth, in the median and at the largest,
   and at which rung? At which depths is $G$ the bounding term? Is $A_G$ ever above the largest of $T$'s four terms?
8. **Are the two sectors independent?** Over §3.3's grid of $(N_T, N_G)$, does $A_G$ depend on $N_T$, and do the terms
   still sum to $D$ within their errors? If so, the two depths may be chosen separately. If not, say where and by how much.
9. **The criteria's picks.** For each criterion of `terms.md` (§1.4), on each model and the fixture, the depth it picks and
   how flat it is around the pick. What does $N = 1.5$, $T$'s place, cost against each pick?
10. **What each option moves in production**, as 28a §7.2 tabulated for $T$: settings, checks that would refuse, stored rows,
    and what becomes unreachable or unnecessary.

---

## Read first

At the dispatch SHA:
1. README §7 **D7**, **D9**, **D10**; §2 (p), (q); §3's rows for 29–31.
2. [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md): the answers, **§4 (the method)**, §5 and §7. Its scripts in
   [`t-hand-over-place/scripts/`](../../docs/handover/t-hand-over-place/scripts/) and `out/state/terms.md`.
   This prompt's scripts are their successors.
3. [`HANDOVER-MECHANISM.md`](../../docs/handover/HANDOVER-MECHANISM.md) §2 and §6, whose line numbers have drifted; and
   [`g-policy/READING.md`](../../docs/handover/g-policy/READING.md) §1 Q2–Q3 and §3, with
   `g-policy/scripts/q2q3_geometry.py`, which Part A extends.
4. [`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) and
   [`g-exact-phase/scripts/`](../../docs/handover/g-exact-phase/scripts/): `ge_common.py` drives $G$'s producer and consumer without
   Ray.
5. The issues above, and `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`,
   `[23-q4s-rule-chose-unsplit-…]`, `[25-the-g-term-…]`, `[28a-the-consumers-omega-is-worst-at-its-first-node]`.
6. The code: `GkNumericIntegration.py`, `GkWKBIntegration.py` (`Gk_WKB_payload`), `GkSource.py`
   (`assemble_GkSource_values`), `GkSourcePolicyData.py`, `exact_phase.py`; `main.py:434–471`, `:2040–2100`,
   `:2313–2423`, `:3296–3304`; `ComputeTargets/tests/realistic_producers.py`, `gk_exact_phase_standin.py`.
7. README §5 and §5.1; `CLAUDE.md`, the run registry.

**Gate** (saved in the log): the checkout is at the dispatch SHA and clean; `./venv/bin/python -m runregistrykit list`
shows nothing `running` or stale on this host; the scripts of 28, 28a, 23 and 27 that you import hash as their records
say; `uptime`.

---

## 1. Part A — the geometry

1. **Reproduce first.** `q2q3_geometry.py`'s scopes `a3v2`, `prod-lcdm` and `prod-qcd`, unchanged: every count of READING.md
   §3.2 must come back. `a3v2` already equals the stored census of A3 v2 in every cell, so no store is read here.
2. **Then each arrangement**, on `prod-lcdm` and `prod-qcd`, every $k$ and every response node, by the same route: the numerical
   runs through the production integrator, the rows through `assemble_GkSource_values`, the crossover through
   `_classify_crossover`. `joined($N$)` and `shifted($N$)` at $N \in \{0, 0.5, 1, 1.5, 2, 2.5, 3\}$.
3. Report **consumed** rows (`main.py:3296–3304`) apart from the rest.

### 1.4 Before Parts B and C: `state/terms.md`

It is written before any point of Part B or cell of Part C runs, and nothing in it is edited after a result is
seen. It holds:
- **the envelope:** errors in $G$ are divided by the exact amplitude $A(z_s; z_r)$ of the reference; errors in the phase rate by
  the reference's rate. Say how the amplitude is defined for a numerical row, and use one definition for both sides;
- **the bar:** ten times the solver's own error over the same samples, as prompt 18 has it;
- **the criteria**, 28a §4's, restated for $G$. $E_f$ belongs to $T$ and falls away:
  - *the bar*: the shallowest $N$ at which the represented side holds it at no fewer $k$ than today;
  - *minimax*: the $N$ of least median over $k$ of $\max(E_{\rm num}, E_{\rm rep})$; and separately the $N$ of least **largest**
    value over $k$, because 28a found that a median hides the $k$ that never improve;
  - *the crossing*: the shallowest $N$ from which, at every deeper $N$, the median $E_{\rm rep}$ is at most the median $E_{\rm num}$;
  - *the fixture*: the $N$ of least median $|A_G|/S_N$, and of least largest $|A_G|/S_N$;
- **the expectations, each with its basis:** Q2's no-`mixed` argument; the phase values below $z_{e2}$ unchanged by the top (28a,
  for $T$); $A_G$ independent of $N_T$ (28a's table B.10, at one $N_G$); and the numerical side falling with the fourth power
  of the radians per interval. They are predictions to test;
- the projection of each run, from timed cells off the lists.

---

## 2. Part B — both sides on production's models

### 2.1 The set-up

- **Models, grids and $k$:** 28a's, by prompt 17's route: LambdaCDM and QCD on their own version-2 source grids, the response grid
  `main.py` makes from each, and production's 50 $k$.
- **The numerical $G$** through `numeric_with_phase_cut`'s undecorated function: at production's tolerances for $G$, at "tight",
  100 times tighter, and at "tightest", ten times tighter again. If the integrator cannot reach a level, say what it reached.
  The reference is the tight run; its own error is tight against tightest.
- **Depths:** `joined($N$)` at $N \in \{-1, -0.5, 0, 0.25, \dots, 3.5\}$ (steps of 0.25 from 0), and today. `shifted($N$)` at
  $N \in \{0.5, 1, 1.5, 2, 2.5\}$. One numerical run per $(k, z_s)$ serves every depth, read from its dense
  replica.
- **Rows:** every consumed response node with $-1.5 \le N_r \le 4.5$; the node nearest $N_r = 5$ and 6; and two much
  deeper nodes, one of them the lowest that production uses. The rows either side of each candidate $z_{eN}$ are where the two sides
  meet, so none is skipped.
- **Sources:** every source node, for the splines. Score at log-midpoints, each with its own run at the tight level: every
  interval within one e-fold of $z_r$, of $z_{eN}$, of the top node and of a QCD declared point, and at least every tenth
  interval elsewhere. State the count. The references at midpoints are new solves, never an interpolation.

If the projection is long, run it. If it exceeds three days, tell the user the figure before launching; do not thin the
lists on your own.

### 2.2 What is read

- **The numerical side:** production's `numeric_Gk` spline, built by `GkSourcePolicyData` on the row, at the midpoints. Report the worst
  over the row, the worst over its deepest e-fold in $z_s$, the radians per interval there, and the solver's own part.
- **The represented side:** `GkWKBIntegration` for each source, seeded or started as the arrangement says, then production's assembly
  and consumer, driven as `ge_common.py` and `gk_exact_phase_standin.g_functions` drive them. Report the worst error in $G$, in
  the phase rate, and Q5's split.
- **At the join:** build the source nearest $z_{eN}$ both ways, seeded and started, and difference $\ln A$ and $\varphi_G$ (mod
  $2\pi$). Report beside it the seed's own numerical error, which is what the step is expected to be.
- **`omega_WKB_sq`'s sign** at every anchor, and every production check that would refuse a point. A refusal is a fact for Q10, not a stop.
- **Density** (Q6): both sides again at the three places, with the harness halving the source interval over the last e-fold
  above $z_{eN}$ and over the e-fold above $z_r$.

### 2.3 The controls

- Today's stop, by the harness, equals prompt 23's seeded anchors bit for bit in the 100 cells.
- Under today's arrangement the represented side reproduces prompt 23's Q2 figures on its cells, or each difference is attributed to a
  commit.
- `[03-numeric-g-consumer-spline-…]`'s table is reproduced at its rungs, to its printed figures, before any new number is
  compared with it.

### 2.4 The run

Registered: campaign `handover`, prompt `29`, slug `g-prod`. Detached. One check that it started, then stop.

---

## 3. Part C — end to end on prompt 25's fixture

### 3.1 The cells

Successors of 28a's `d28a_cells.py`. **$T$ at $N_T = 1.5$**, its top as 28a had it (0). $G$'s seed at
$N_G \in \{0, 0.5, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5\}$, and $-0.5$ if the fixture's grid reaches far enough above it.
$b \in \{0, 0.2\}$. A2's 16 rungs per $b$, as 28a had them.

At every $(b, N_G, \text{rung})$: $E'$, $R$, and $E'{+}G$, which gives $A_G$. $T$'s four terms and $R{-}G$ hold $G$ exact, so
they should not depend on $N_G$: take them from 28a's checkpoint at $N_T = 1.5$ where it has them and compute the rest once. Prove it by recomputing
all of them at `together` 980 at the shallowest and deepest $N_G$, at both $b$, bit for bit.

### 3.2 What the fixture does not see, and one addition

On these rungs $z_r$ is far below every hand-over, so every row is on the phase, and the fixture's numerical $G$ is the exact
one. **So §3.1 measures the represented side alone.** It cannot show the numerical side's error, and a depth it prefers is not a balance.
Say so in the record beside every fixture pick.

The numerical side matters at small $x_r$. So add, on `T-first` and `together`, at $x_{\rm resp} \in \{3, 10, 30, 100\}$ and both $b$: $R$ with
$G$'s row numerical, built as production's consumer builds it from production-level runs on the fixture's grid, beside $R$ with the
row on the phase at each $N_G$ that allows it, and $E'$. The difference is the numerical $G$'s error in the total, at the depth of that
$z_r$. State the radians per interval on the fixture's grid beside production's, since the two grids differ. Test whether the
fixture can be built there off the list. If it cannot at some $x_{\rm resp}$, record why; if at none, the answer is "not
established", with the reason. That is not a stop.

### 3.3 Independence

$(N_T, N_G) \in \{1, 1.5, 2.25\} \times \{0.5, 1.5, 2.5\}$ at each shape's 980 rung and at `together` $10^8$, both $b$: $E'$, $R$ and every
$E'{+}i$. Report $A_G$ against $N_T$, each $T$ term against $N_G$, and $D - \sum A_i$ against its error by prompt 25's additivity rule.

### 3.4 Before the launch, and the run

- Construction, completeness and disjointness, determinism, and the stationary-point scan, as 28a §2.5 had them, at every $(b, N_G)$.
- **The control:** at $(N_T, N_G) = (1.5, 3.5)$ the cells equal 28a's checkpoint
  (`t-hand-over-place/out/run-fixture/checkpoint.jsonl`) bit for bit.
- Registered, slug `g-fixture`. Detached, at most two cells at once, one hour per cell.

### 3.5 The references

Filon references for $R$'s four `G±q±r` calls, at `together` 980 and `q-smooth` 980, at the shallowest $N_G$ and at $N_G = 1.5$, both
$b$: 32 calls. `q-smooth` is included because 28a's references left it out and its largest errors sat there. Scored by
[B2-AT-HEAD](../../docs/handover/B2-AT-HEAD.md) §7.2's rule. Slug `g-refs`, registered, with a projection first.

---

## 4. What to write down

### 4.1 The record

`var/handover-29/G-HAND-OVER-PLACE.md`, placed by the laptop as `docs/handover/G-HAND-OVER-PLACE.md`, with `log.md` and `issues.md`.
It opens with Q1–Q10, then the tables: the geometry per arrangement; each side against depth, median and largest over $k$; Q5's split; the
join; density; $A_G$ and $|D|$ per $(b, N_G, \text{rung})$; the independence grid; the controls and references; each expectation held or
not; and what this does not cover. Plain language: a reader who has read D10 and not this prompt should follow the answers.

Gather checkpoints, state, tables and run metadata under `var/handover-29/out/`. Per-cell outputs stay on the Mac Studio, listed in
`KEPT_ON_MAC_STUDIO.txt`.

### 4.2 Additive

Earlier records stay as written.

### 4.3 The decisions, put to the user before the commit

1. **$G$'s arrangement and depth**, on each model: today's, `joined` or `shifted`, at which $N$. Each option with its figures from
   Q2–Q8, and what $G$ at $T$'s 1.5 gives.
2. **D7**, what to do with a $(k, z_r)$ that $G$ cannot represent. If Q2 finds none under the chosen arrangement, say that the
   question no longer arises there, and what check would keep it so.
3. **Anything Q8 finds** that ties $T$'s depth to $G$'s.

**No criterion is preferred beforehand and nothing is recommended** (D10). The commit records the choices as README §7 **D11**.

---

## 5. What this prompt does not do

- No production code, no test module, no remedy (prompt 30), and no change to $T$'s place, though Q8 may give a reason to
  revisit it.
- Not the source grid's density criterion. Q6 measures what density would buy.
- Not the junction, at $z_{e5}$.
- No store, no Ray, no lock. Cost is recorded and is no reason for a place (README §0.4).

## 6. Acceptance

1. Every run is registered and `done`, each cell `ok` or reported with its reason. `terms.md` is older than the manifests of Parts B and C.
2. Part A reproduces READING.md §3.2, and §2.3's and §3.4's controls hold or every difference is attributed.
3. Q1–Q10 are answered, each traced to an output, with the reference's own error beside every error.
4. §0.4's stand-ins are the only ones, and the log lists them.
5. The 32 references are taken and scored.
6. The user's decisions are recorded as D11 in the laptop's records commit, with the board, the issues and `docs/OPEN_ISSUES.md`.

## 7. Stop and ask if

- the Gate fails, or Part A does not reproduce READING.md §3.2;
- a control fails and the difference cannot be attributed;
- a stand-in outside §0.4 is needed, or a production file or test module would have to change;
- $G$'s phase raises with its top at 1. At 0 or $-1$ a `KummerSolveError` is a finding: record it and go on with the points
  the next top down reaches;
- completeness fails, or the stationary-point scan finds a sign change;
- anything needs Ray, a datastore or the lock, or a write would fall outside `var/handover-29/` and the runs' directories;
- the prompt is wrong about the code. Say what is right.

**The log** is `var/handover-29/log.md`, placed as `logs/29-where-the-g-hand-over-belongs.md`, in README §5.1's form, with every deviation
classified. **The records commit** is the laptop session's, and holds: the record, `docs/handover/g-hand-over-place/` (`scripts/`, `out/`,
`issues.md`, `review.md`), the log, D11, the boards of this campaign and `tolerance-convergence`, `docs/OPEN_ISSUES.md` corrected by
counting, and `docs/UNFORMATTED_RECORDS.md` if the scripts are not `black`-clean. No push without the user's word.
