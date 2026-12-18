# Prompt 28 — the $T$ hand-over depth after the repair

**Campaign:** [`README.md`](README.md) · **Board item:** **28**, E1 and E2's measurement, from the
re-plan of 2026-12-17 (README §3, "Re-planned 2026-12-17") · **Board:**
[`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-18, after prompt 25 landed (`c53204b67`). Prompts 26 and 27 had landed too.
**Where it runs:** on the laptop, in a git worktree of its own, Ray-free. It uses no datastore and
no lock, and does not use the Mac Studio. Orchestrated from the laptop
([`orchestrator/prompt-28.md`](orchestrator/prompt-28.md)).
**Changes production:** no. **Changes tests:** no. It adds `docs/` scripts, a record and a log.
**In two parts.** Each is a registered run. Part B also takes its references in a third run. There
is one records commit at the end:
- **Part A (§1): the stop on production's models.** On LambdaCDM and QCD at production's 50 $k$, at
  each candidate stop: the source spline $f$, the numerical $T$ and its consumer spline, and the
  exact representation and its consumer splines.
- **Part B (§2): $D$ end to end against depth.** On prompt 25's realistic fixture, with $T$'s depth
  scanned, at $b = 0$ and $b = 0.2$, on A2's large-$x_{\rm resp}$ ladder. $D$ and its five terms at
  every depth.

**It ends in the user's decision on the $T$ stop window** (§3.3), which the orchestrator puts to
the user before the records commit.

**Owns:**
- `[05-numeric-region-is-now-the-accuracy-floor]` and `[06-source-spline-residual-vs-handover]`
  (`source-remediation`), for the decision. Prompt 30 owns the remedy;
- `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]` (this board),
  which goes **Inert** if the decision leaves the junction at $z_{e5}$.

§5 says how each moves.
**Recommended model:** **Opus**.

---

## The decision questions

The record (§3) opens with a direct answer to each, with a number where there is one, traced to an
output. "Not established" is an answer, with its reason.

1. **The stops.** On LambdaCDM and QCD at the 50 $k$, list the candidate stops between $z_{e2}$ and
   $z_{e4}$ (§1.2). For each, give:
   - $x_T$;
   - whether today's search reaches it;
   - its margin below $z_{e2}$, the exact phase's domain top, in e-folds and in radians of $T$'s
     phase;
   - which of QCD's declared points lie between it and $z_{e6}$.

   Which stop is today's, and does it reproduce prompt 17's table?
2. **$f$ on the grid that ships.** Per stop, give the source spline's worst error as a fraction of
   $f$'s local envelope, over the all-smooth region and over its last e-fold. Give also the radians
   of $f$'s phase per grid interval at the switch node. How does the error scale with $x_T$?
3. **$T_{\rm num}$.** Production's numerical $T$ has an error of its own, at production's
   tolerances against a tight run. Its consumer spline has another, between nodes. Give both per
   stop, in $T$ and in $dT/dz$, each as a fraction of the envelope.
4. **The exact representation at each stop.** Production's `TkWKBIntegration`, matched there and
   read through `TkSourceFunctions`, against the tight numerical $T$ from the stop down to
   $z_{e6}$: does it hold prompt 18's bar, $10\times$ the numerical solution's own error? Also give,
   at the stop:
   - $K$'s own error;
   - $K$'s $2\theta$ admixture;
   - the match's continuity;
   - whether the Liouville–Green validity diagnostic fires.

   On QCD, what does a declared point newly inside the WKB band cost the consumer?
5. **$D$ against depth.** On prompt 25's fixture, give $D = N_R - N_{E'}$ and its five terms per
   depth, $b$, shape and rung. Where is $D$ least? Which term bounds it at each depth?
6. **What limits the shallow end.** Do `Tphase` and `Tamp` stay below prompt 25's levels at every
   depth? Is any term other than `f` and `Tnum` growing as the stop moves shallower? If $D$ falls
   all the way to the shallowest depth measured, say what stops it going further: the margin below
   $z_{e2}$, $K$, the match, a declared point, or nothing measured.
7. **The controls and the references.**
   - Does Part B at today's fixture depth reproduce prompt 25's cells?
   - Do the oracles certify E at both $b$?
   - Are R's declared errors still honest at the extreme depths?
8. **The decision.** List the options for the $T$ stop window. Give each its measured $D$, its terms
   and its representation figures. List what each would move in production (§0.1) and on QCD.
   State as a fact which option gives the least $D$ on each shape, $b$ and model. **The user
   chooses.**

---

## Read first

Every path is read at the dispatch SHA.
1. **The plan and the prior measurement.**
   - README §2 (c), (d) and (j), §3 "Re-planned 2026-12-17", §6 item 4, and §7 **D2** and **D8**
     with D8's note of 2026-12-17 ("The depth reopened in the shallower direction").
   - The board's preamble paragraphs on prompts 25–27 and the re-plan's table of which prompt owns
     which issue.
2. **The issues this prompt owns.**
   - `source-remediation`'s `[05-numeric-region-…]` and `[06-source-spline-…]`, with every
     narrowing. `[06-…]`'s table is the stale trade-off of README §2 (d).
   - This board's `[17-kc-with-no-boundary-condition-…]` and
     `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]`. The second is context: it is $G$'s,
     and not this prompt's.
3. **What the repair left.** [`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md)
   §8 entire, with the note after §8.0. [`docs/handover/residue-25/`](../../docs/handover/residue-25/):
   `scripts/` (`r25_cells.py`, `r25_checks.py`, `r25_driver.py`, `r25_launch.py`, `r25_tables.py`,
   `refs_*.py`) and `out/state/terms.md`. Part B's scripts are successors of these.
4. **The exact phase and its domain.**
   [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §1.
   `ComputeTargets/exact_phase.py`: the module docstring, `JUNCTION_EFOLDS`, `TOP_EFOLDS`,
   `build_exact_phase`, `stop_set`. [`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §5.3
   and §6, and `hybrid-phase/terms.md` §1.4: the bar, the numerical levels, and the admixture
   self-fit. [`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md) §3 (production's
   stops per $k$).
5. **Production's offline route on its own models.** Prompt 17's
   `docs/handover/collocation-domain/scripts/p2_backgrounds.py`: `build_model`, `exit_times`,
   `numeric_T_stop`. Prompt 22's `docs/handover/t-exact-phase/scripts/te_prod.py` and
   `te_common.py`. `ComputeTargets/tests/tk_exact_phase_standin.py` (`Exit`, `prepare_T`,
   `run_T`, `reference_T`).
6. **The code that sets the depth** (§0.1):
   - `ComputeTargets/TkNumericIntegration.py`, the stop window;
   - `LiouvilleGreen/integration_tools.py`, `find_phase_extremum`;
   - `Quadrature/integrators/numeric_with_phase_cut.py`, its `stop_search_window_z_begin`;
   - `main.py`'s $T$ WKB work list;
   - `ComputeTargets/TkWKBIntegration.py`: the sample guard in the constructor, and `Tk_WKB_payload`;
   - `ComputeTargets/handover.py` and `ComputeTargets/QuadSource.py` (`compute_quad_source`, and
     `QuadSourceFunctions`'s spline).
7. **The fixture.** `ComputeTargets/tests/test_quadsource_integral.py`'s module docstring and
   `Case`. `ComputeTargets/tests/test_tk_source_functions.py`'s `Fixture`, whose `efolds_subh` is
   the fixture's depth. `ComputeTargets/tests/realistic_producers.py`, entire: `G_SEED_EFOLDS_SUBH`
   is $G$'s depth, and it stays where it is. `docs/handover/realistic_large_x.py`: `RUNS`,
   `REALISTIC_CEILING`, `scaled_shape`, `fixture_x_max`, `seed_fixtures`.
8. Campaign [`README.md`](README.md) §5 and §5.1; `CLAUDE.md`, "Long-running jobs — the run
   registry"; [`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md).

**Gate** (check, and save the output in the log):
- you are in the worktree the orchestrator names, at the dispatch SHA, with `git status --short`
  empty there;
- `./venv/bin/python -m runregistrykit list`, run from the main checkout, shows nothing `running`
  or stale on this host;
- `docs/handover/residue-25/scripts/r25_cells.py` hashes `b280e560…`, the hash prompt 25's cell
  records carry;
- the orchestrator has given you the eight roots' counts, taken at the dispatch SHA.

---

## 0. Why this exists

**The trade E1 and E2 were to make has lost one side.** Before the repair, a shallower hand-over was
worse, because the Liouville–Green truncation grew as $x_T^{-3}$ in amplitude and $x_T^{-4}$ in the
derivative pieces. A deeper one was worse because the source spline and the numerical $T$ read
more oscillation per grid interval (README §2 (c), (d)). The phase repair put $T$ on the exact
non-oscillatory phase. Prompt 25 found the Liouville–Green term gone from $N$:
- `Tphase` and `Tamp` are at most $2.9\times10^{-10}$ of the scale;
- what is left is `f`, up to $3.4\times10^{-3}$ in $N$, and `Tnum`, up to $1.4\times10^{-4}$.

Both of those shrink as the stop moves shallower. D8 weighed a deeper hand-over ($e^5$) and kept
today's. **Nobody has measured a shallower one.** The user reopened the depth in that direction on
2026-12-17.

**What could go wrong shallower is now on the representation's side**, and it is measured here,
not assumed small:
- the exact phase's domain ends at $z_{e2}$;
- $K$ carries any start error upward as a $2\theta$ admixture;
- production's match is made at a stop where $x_T$ is a few, not fifteen;
- on QCD, a stop that moves up can put a declared point below it, inside the WKB band. Above
  QCD's discontinuity, R1's ripple is aliased by the consumers' splines.

**Scored at large response $x$** (README §7 **D2**, decided 2026-12-17). A large $x_{\rm resp}$ is a
late response, deep inside the horizon at $z_{\rm response}$, and independent of $x_T$
(README §2 (j)). The fixtures' own $x$ are regression only.

### 0.1 Where production sets $T$'s depth

At the dispatch SHA (the orchestrator checks the lines). **This prompt changes none of them.** The
decision of §3.3 says which ones prompt 30 moves.

| What | Where | What a shallower stop needs of it |
|---|---|---|
| the stop's search window, $[z_{e3}, z_{e6}]$ | `TkNumericIntegration.py:149–150` | its start moves up |
| the stop: the first **maximum** below the window's start | `find_phase_extremum`, `integration_tools.py:15` | nothing, if the stop stays a maximum |
| the WKB row's grid top, $\min(z_{e3}, z_{\rm init})$ | `main.py:1599` | becomes $z_{\rm init}$ |
| the producer's guard: no sample above $z_{e3}$ | `TkWKBIntegration.py:522` | moves with the window |
| the exact phase's domain top $z_{e2}$, and junction $z_{e5}$ | `exact_phase.py`, `TOP_EFOLDS`, `JUNCTION_EFOLDS` | nothing, while the stop is below $z_{e2}$ |
| the consumers' switch node and overlap | `handover.py`, `HANDOVER_OVERLAP_NODES`; `QuadSource.py` | nothing: they follow $z_{\rm init}$ |
| the numerical $T$'s samples, $z_{\rm suph,e5}$ down to $0.85\,z_{e6}$ | `main.py:1372–1374` | nothing |

**$G$'s depth is prompt 29's and is not moved here.** That covers $G$'s own window
(`GkNumericIntegration.py:138–139`), L2 (`main.py:466`), and the $z_{e3}$ tests in
`GkWKBIntegration.py:435` and `GkSource.py:265`. In Part B the fixture's $G$ stays seeded at
`G_SEED_EFOLDS_SUBH` $= 3.5$ at every $T$ depth.

**The one production refusal a shallower stop meets is the guard at `TkWKBIntegration.py:522`.**
- It reads `k.z_exit_subh_e3` from the exit-time object it is given.
- At the dispatch SHA nothing else on $T$'s producer path reads that attribute. The exact phase
  reads $z_{e2}$ and $z_{e5}$ only.

So the harness drives the producer with an exit-time object of its own that forwards every
attribute of the real one, except that `z_exit_subh_e3` is $\min(z_{e3}, z_{\rm init})$. That is
the value the remedy would give `main.py:1599`, so nothing changes for a stop at or below $z_{e3}$.
**This is the only production behaviour the harness stands in for.** Say so in the log. Anything
else that refuses a shallower stop is a stop (§6).

### 0.2 What this prompt can and cannot see

- **Part A** is production's code on production's models and grid. It measures each ingredient at
  each stop, but no integral.
- **Part B** is the integral end to end, on the fixture. The fixture's grid is uniform, its numerical
  $T$ and $f$ samples are exact, and it is constant-$w$ (prompt 25 §8.7).
- So the two parts bridge each other. Part A records, at each stop, the radians of $f$ and of $T$
  per interval of production's grid. Part B records the same for the fixture's grid at the same
  $x_T$. §3 sets them side by side.

---

## 1. Part A — the stop on production's models

Ray-free, no store. Scripts under the worktree's `var/handover-28/scripts/`. They are copied to
`docs/handover/t-stop-depth/scripts/` byte-identical in the records commit.

### 1.1 The set-up

- **The models** are prompt 17's, by its route (`p2_backgrounds.build_model`):
  - LambdaCDM(Planck2018) on its version-2 source grid;
  - QCD_Cosmology(Planck2018, `max_z` = 1e20) on the version-2 grid at its own anchor.
- **The $k$:** all 50 of production's, `logspace` from $10^5$ to $3\times10^8$/Mpc.
- **The sector:** $T$ only.
- **The numerical $T$ at three levels**, as `hybrid-phase/terms.md` §1.4 sets them. Each run uses
  `numeric_with_phase_cut`'s undecorated function, as `numeric_T_stop` sets it up:
  - production's tolerances, `atol` $10^{-13}$ and `rtol` $3\times10^{-11}$;
  - "tight", $(10^{-15}, 3\times10^{-13})$;
  - "tightest", $(10^{-16}, 3\times10^{-14})$.

  The own error at production's level is production against tight, and the reference's own error
  is tight against tightest (README §5 rule 8). The tight run is the reference wherever this part
  says "the reference". Where a reading needs it between nodes, use a dense evaluation of the tight
  solution. Say how it is obtained: production's integrator returns samples, not a dense solution.

### 1.2 The stops

**The candidate stops are the maxima of production's numerical $T$ with $z_{e4} \le z \le z_{e2}$**,
per $k$. A maximum is the extremum today's search returns. Each one is production's own stop for a
window starting just above it. Find them by production's route: call `numeric_with_phase_cut` at
production's tolerances with `stop_search_window_z_begin` at $z_{e2}$. Move the window's start just
below each stop found, and call again, until the stop falls below $z_{e4}$.
- **Today's stop is the first maximum below $z_{e3}$.** It must equal `numeric_T_stop`'s at the
  dispatch SHA bit for bit, and prompt 17's table to its printed figures.
- **Minima**, the other extrema, would double the resolution in $x_T$, but today's search cannot
  return them. Add them, labelled "not reachable by today's search", if the harness can find them
  without a production change: for instance, by `find_phase_extremum` on $-T$ over the tight
  solution. Take their $(T, T')$ from the production-level solution if it can be evaluated there.
  Say how this was done. Otherwise list maxima only, and say why.
- Record per (model, $k$, stop):
  - $z$, $x_T = k\,c_s\tau$, and the e-folds inside the horizon;
  - the margin below $z_{e2}$, in e-folds and in radians of $k\,c_s\tau$;
  - every QCD declared point between the stop and $z_{e6}$, and whether it lies above or below
    the junction.

### 1.3 What is read at each stop

**(a) $f$, the source spline.** On the diagonal $q = r = k$, which has the most oscillation per
interval at the bottom of the all-smooth region (`[06-…]`'s measure):
- $f$'s samples are `compute_quad_source`'s, on production's grid. They are computed from the
  production-level numerical $T$ at the grid's nodes, from the top of the source range down to the
  stop's switch node and `HANDOVER_OVERLAP_NODES` below it.
- They are splined as `QuadSourceFunctions` splines them.
- The spline is compared, at nodes and at log-midpoints, with $f$ from the reference $T$.
- The error is a fraction of $f$'s local envelope. **`terms.md` defines the envelope before the
  run**, and it is the same at every stop.

Rebuild the spline per stop, because its end changes with the stop. Report:
- the worst error over the region;
- the worst over its last e-fold above the switch node;
- the radians of $f$'s phase per grid interval at the switch node.

**(b) $T_{\rm num}$.**
- **The solver's own error:** at the grid's nodes, production level against the reference, from
  the top down to the switch node and the overlap.
- **The consumer's spline:** `TkSourceFunctions`' numerical branch, on the production-level row as
  production's consumer holds it for that stop. It is read at log-midpoints against the reference.

Give both in $T$ and in $dT/dz$, per envelope, over the region and over its last e-fold. Give also
the radians of $T$'s phase per grid interval at the switch node.

**(c) The representation.** This is production's `TkWKBIntegration` on the exact phase:
- matched at the stop to the production-level $(T, T')$ there;
- sampled on the grid's nodes below the stop (`main.py:1599`'s set, with its top as §0.1 gives it);
- driven offline as `te_prod.py` drives it, with §0.1's exit-time object;
- read through `TkSourceFunctions`;
- compared with the reference $T$ from the stop down to $z_{e6}$, at nodes and at log-midpoints,
  in $T$ and in $dT/dz$.

Against prompt 18 §5.3's bar ($10\times$ the solver's own error over the same samples), report per
stop:
- the worst error per envelope, and whether it holds the bar;
- **$K$'s own error at the stop**, from a re-solve at a tighter $K$ tolerance (for instance
  $10^{-13}$). It is set in the harness's own process: patch `exact_phase`'s constant there, not in
  the file. Do not let the re-solve reach the cache;
- **$K$'s $2\theta$ admixture** at the stop, by prompt 18 §6's self-fit over the window from the
  stop down one cycle and more. Report it beside $\max(\delta_j, B)$;
- **the match:** $T$ and $T'$ continuous at the stop to the matching's arithmetic, and the
  piece-0 $(B, \delta)$;
- **the Liouville–Green diagnostic** `WKB_violation_efolds_subh`: whether it fires, and where;
- **on QCD**, every declared point between the stop and $z_{e6}$ that is inside the WKB band at this
  stop but numerical at today's. Give the consumer's error over the interval above it: R1's ripple,
  as `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]` measured it.

**(d) The bridge.** At each stop: the radians of $f$ and of $T$ per interval of production's grid,
and per interval of the fixture's uniform 100-per-decade grid at the same $x_T$.

### 1.4 The controls

All are recorded, and none is judged:
- today's stop against `numeric_T_stop` (bit for bit) and prompt 17's table (printed figures);
- (c) at today's stop on LambdaCDM against prompt 23's Q12, $T$ at $1.45\times10^{-9}$ of the
  envelope against its tight reference. On QCD, against $1.391\times10^{-4}$. A difference is
  explained or reported;
- (a) at today's stop against `[06-…]`'s real-row figure, $1.4\times10^{-5}$–$1.4\times10^{-4}$.
  That figure was taken on the superseded grid, so it is context, not a test.

### 1.5 Part A's run

Registered: campaign `handover`, prompt `28`, slug `depth-prod`. Detached, with a projection from
two timed $k$ (one on each model) stated first. **`state/terms.md` (§2.4) exists before it
launches**: it holds Part A's envelope definition as well as Part B's terms. Verify in one check
that it started, and stop.

---

## 2. Part B — $D$ against depth, on prompt 25's fixture

### 2.1 The scripts

Successors of `docs/handover/residue-25/scripts/`, under `var/handover-28/scripts/`. The two changes
of substance are the depth and $b$. Both are harness-level:
- **The depth:** the harness seeds `Case._fixtures` with `Fixture(w, k=kk, x_max=…,
  efolds_subh=N)`, as `seed_fixtures` seeds them with today's default.
- **$b$:** `w_of_b(b)` in place of `build_case`'s fixed $b = 0$.
- **No test module changes.** If either needs one, stop and ask.
- **The guard:** for $N < 3$ the realistic $T$'s producer meets the guard of §0.1. Its exit-time
  object is §0.1's, built from the stand-in's `Exit`.

### 2.2 The ladder

- **Depths:** $N \in \{2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0\}$ e-folds inside the horizon.
  $N = 3.5$ is the fixture's depth today. Record $x_T$ for each $(N, b)$.
  - At $b = 0$, $x_T = e^N/\sqrt3$: from 5.5 at $N = 2.25$ to 31.5 at $N = 4$, with 19.1 at 3.5.
  - At $b = 0.2$ it is 18.73 at 3.5.
  - The fixture places $z_{\rm init}$ at $N$, not at an extremum. Production's match takes any
    $(T, T')$, so this is not a defect. Part A's stops are what production would take.
- **$b \in \{0, 0.2\}$.**
- **Shapes and rungs:** A2's `RUNS` with `REALISTIC_CEILING`, as prompt 25 had them: 16 rungs per
  $(b, N)$.
  - A cell above the ceiling is `not reached`.
  - At $b = 0.2$, a rung the fixture's Liouville–Green region cannot reach is `not reachable`, with
    the assertion's numbers. That is not a stop.
  - If no rung above $x_{\rm resp} = 10^4$ is reachable at $b = 0.2$, stop and ask: D2's large-$x$
    scoring would then be $b = 0$ alone.

### 2.3 The objects and the terms

The terms are prompt 25's (`terms.md` there): `f`, `Tnum`, `Tphase`, `Tamp` and `G`, with their
accessors, and `segment_for` in none.
- **At every $(b, N, \text{shape}, \text{rung})$:** E′, R, and the five add-one objects E′+$i$.
  They give $D$ and every $A_i$.
- **At `together` 980 and at each shape's top reached rung, per $(b, N)$:** also E and the five
  remove-one objects R−$i$. They give every $B_i$, both interactions and the geometry control
  $N_{E'} - N_E$. Additivity is tested there, by prompt 25's rule.
- **The oracles score E**, once per $b$ at every rung, at $N = 3.5$. E's values do not depend on $N$
  beyond its partition, and the geometry control says by how much.
  - At $b = 0$: KT's eq. (22), as A2's exact column.
  - At $b = 0.2$: the Domènech target object, with its $O(1/x)$ error beside it (README §2 (i)).
    Where that error exceeds E's distance from it, say so; it is a limit of the instrument.

Completeness and disjointness are proven as prompt 25 proved them, bit for bit. Prove them at
`together` 980 at $N = 2.25$ and $N = 4.0$, at both $b$.

### 2.4 Before any launch: `state/terms.md`

Saved under `var/handover-28/state/`, written last before Part A's launch, and older than both
manifests. **No ladder cell of Part B and no stop of Part A runs before it exists**, smoke tests
included. Test the scripts off the ladder, for example on `together` at $x_{\rm resp} = 300$, and on
one $k$ not among the 50. Say which. It holds:
1. Part A's envelope definition for (a), and the definitions of (b) and (c) as §1.3 gives them.
2. §2.3's mapping and prompt 25's additivity rule.
3. **The expectations, each with its basis:**
   - **at $N = 3.5$, $b = 0$, Part B's E′ and R cells equal prompt 25's checkpoint bit for bit.**
     Any difference is attributed to a named commit since `fa91dc6a8`, or reported;
   - `Tphase` and `Tamp`, each as a fraction of the rung's scale, stay below prompt 25's levels
     $L_{\rm phase} = 1.5\times10^{-7}$ and $L_{\rm amp} = 1.7\times10^{-8}$ at every depth and
     both $b$. These are prompt 25's numbers, kept. They are not re-derived after any cell runs;
   - $A_i = B_i$ within the declared errors wherever both are computed;
   - **a prediction for `f` and `Tnum` against $x_T$**, with its basis. For example, a cubic
     spline's interior error scales as the fourth power of the radians per interval, so as $x_T^4$
     at a fixed density. It is a prediction to test, not a model to fit. Where it fails, report
     where.
4. The projection of each run, from timed cells at the dispatch SHA.

### 2.5 The checks before Part B's launch

Saved under `var/handover-28/state/`, as prompt 25 §2.4 did them:
- construction at every $(b, N)$;
- completeness (§2.3);
- determinism and transparency;
- the stationary-point scan at every $(b, N)$. A sign change is a stop;
- the control of §2.4 item 3, first bullet, at `together` 980 and $10^8$.

### 2.6 The run

Registered: campaign `handover`, prompt `28`, slug `depth-fixture`. Detached, with at most two
cells at once and a one-hour budget per cell. A cell over the budget is `not reached`. The
manifest's estimate comes from §2.4 item 4. **Verify in one check that it started, and stop.**

### 2.7 The references, after the run

R's declared errors were honest at $N = 3.5$ (prompt 25 §8.6). The depth moves the integrand, so
this is re-tested at the two ends. Take Filon references (`tools/filon_reference.py`, route B, four
readings) for R's four `G±q±r` calls at `together` 980:
- at $N = 2.25$ and at $N = 4.0$;
- at both $b$;
- 16 calls in all.

Use prompt 25's `refs_*.py` as successors. Score each call by B2-AT-HEAD §7.2's rule. The run is
registered (slug `refs`), detached, with a projection first; prompt 25's 980 calls took 767 s for
four. **The expectation**, fixed in `terms.md`, is every call honest. A dishonest call is reported
with its ratio, and is not a stop.

---

## 3. What to write down

### 3.1 The record

**`docs/handover/T-STOP-DEPTH.md`**, dated. It opens with the direct answers to Q1–Q8, then:
- Part A's per-stop tables, per model. LambdaCDM's facts are nearly $k$-independent (prompt 17 §3),
  so give its range over $k$. Give QCD per $k$ where the facts vary;
- the bridge of §1.3 (d);
- Part B's tables: $D$ and $A_f$, $A_{\rm Tnum}$, $A_{\rm Tphase}$, $A_{\rm Tamp}$, $A_G$ per
  $(b, N, \text{shape}, \text{rung})$, each with its error, and additivity where it was tested;
- $D$ against $x_T$ per shape, rung and $b$. Mark the depth where $|D|$ is least, and the term that
  bounds $D$ at each depth;
- the expectations of `terms.md`, each held or not, with every exception;
- the controls and the references;
- §3.3's options;
- **what this does not cover:**
  - $G$'s depth (prompt 29);
  - the numerical $G$'s consumer spline (`[03-numeric-g-consumer-spline-…]`);
  - in Part B, the uniform grid, the exact numerical-$T$ and $f$ samples, constant $w$, and
    $x_{\rm resp} \le 10^8$;
  - the stop's root tolerance (C1, prompt 30);
  - the stop's effect on the source grid's density criterion (README §0.3; `qcd-background-audit`).

Beside it, `docs/handover/t-stop-depth/`: `scripts/`, `out/` (tables, state, the three runs'
manifests, status, logs and checkpoints) and `issues.md`.

### 3.2 Additive, and nothing else rewritten

SEAM-RESIDUE.md, prompt 25's records and every earlier record stay as written.

### 3.3 The decision, put to the user

§3 of the record lists the options for $T$'s stop window, each with:
- the stop it gives on each model;
- its $D$, the bounding term and the representation figures;
- what it moves in §0.1's table;
- what it puts in the WKB band on QCD.

At least these:
- **(a)** today's, $[z_{e3}, z_{e6}]$;
- **(b)** a window starting at the measured best depth $z_{eN^*}$;
- **(c)** the shallowest whose representation holds the bar on both models, if that differs
  from (b);
- **(d)** a stop at an extremum other than a maximum, if the minima were measured and one is better.
  That needs a change to `find_phase_extremum`, which is C1's surface.

**Recommend nothing.** The orchestrator puts the options to the user before the records commit, and
the commit records the choice.

---

## 4. What this prompt does not do

- No production code. In particular, not `TkNumericIntegration.py`, `integration_tools.py`,
  `TkWKBIntegration.py`, `TkSourceFunctions.py`, `exact_phase.py`, `QuadSource.py`,
  `QuadSourceIntegral.py`, `main.py`, `Collocation/` or `AdaptiveLevin/`.
- No test module, and no fixture default. `efolds_subh` and $b$ are set by the harness.
- Nothing on $G$'s depth, overlap or levers (prompt 29), and no remedy (prompt 30).
- No store, no Ray, no lock, no Mac Studio.
- No cost argument (README §0.4). Cost is recorded as a fact. It is never a reason for a depth.

---

## 5. Acceptance

**Part A**
1. The run is registered and `done`. Every (model, $k$) is `ok`, or reported with its reason.
2. Today's stop reproduces `numeric_T_stop` bit for bit on every (model, $k$).
3. (a)–(d) are read at every stop, with the reference's own error beside every figure.
4. §0.1's exit-time object is the only production behaviour stood in for, and the log says so.

**Part B**
5. Both runs are registered and `done`. Every cell is `ok`, `not reached` or `not reachable`.
   `state/terms.md` is older than every manifest, and no ladder cell ran before it existed.
6. Completeness holds bit for bit at the four points of §2.3, and the checks of §2.5 are saved.
7. The $N = 3.5$, $b = 0$ control holds, or every difference is attributed or reported.
8. Every expectation in `terms.md` is held, or every exception is reported.
9. The 16 references are taken and scored.

**The record**
10. T-STOP-DEPTH.md opens with Q1–Q8, each a number where there is one, each consistent with the
    tables under it. §3.3's options carry their figures and no recommendation.
11. Board, issues and `docs/OPEN_ISSUES.md`, per §6, with the user's decision recorded.

---

## 6. Stop conditions, the log, the board

**Stop and ask** if:
- the Gate fails;
- the producer, the consumer or the exact phase refuses a stop for any reason other than §0.1's
  guard. This includes a `KummerSolveError`;
- today's stop does not reproduce `numeric_T_stop` bit for bit;
- a test module or a production file would have to change;
- completeness fails, or the stationary-point scan finds a sign change;
- a cell raises for any reason other than its budget or reachability;
- no rung above $10^4$ is reachable at $b = 0.2$;
- anything needs Ray, a datastore, the lock or the Mac Studio.

**The log:** `logs/28-the-t-hand-over-depth-after-the-repair.md`, in `qcd-background-audit` README
§5.1's form, with every deviation classified.

**The records commit**, on the worktree's branch after the user's decision, holds:
- `docs/handover/t-stop-depth/` and `docs/handover/T-STOP-DEPTH.md`;
- the log;
- the board: 28's row, items E1 and E2, §3 and §4;
- **the decision as README §7 D9**, dated, with its evidence linked;
- on `source-remediation`'s board, dated, `[05-…]` and `[06-…]`:
  - **closed**, if the user keeps today's window on this evidence (README §6 item 4: "a recorded
    decision that it stays where it is, with the same evidence");
  - otherwise **narrowed** with §3's figures, and **assigned to prompt 30**, with an
    `**Assigned (date):**` line;
- `[17-kc-with-no-boundary-condition-…]` **Inert**, if the decision leaves the junction at $z_{e5}$.
  Otherwise it stays open for prompt 30, with a note;
- a §3 issue for anything found and not fixed, in `issues.md` and on the board;
- `docs/OPEN_ISSUES.md`, corrected by counting.

The copied scripts are records. If they are not `black`-clean, add
`docs/handover/t-stop-depth/scripts/` to `docs/UNFORMATTED_RECORDS.md` in the same commit, and say so
in the log. Commit messages follow `CLAUDE.md`. No push, no merge.
