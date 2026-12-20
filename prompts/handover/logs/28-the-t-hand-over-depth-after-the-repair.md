# Log 28 — The $T$ hand-over depth after the repair

**Prompt:** prompts/handover/28-the-t-hand-over-depth-after-the-repair.md
**Commit:** one records commit on `handover-28-depth`, made 2026-12-20 from `f88fc000d` after the
user's decision, *"Record handover prompt 28, the T hand-over depth"*. It holds this log; a
commit cannot name its own SHA, so `git log` gives it. Not pushed, rebased or merged.
**Model:** Opus 5.5
**Date:** 2026-12-18 (Gate and scripts) to 2026-12-20 (record)
**Result:** COMPLETE WITH DEVIATIONS. Part B's main run is `failed` in the registry, because the
laptop slept; a registered top-up run supplies its ten cells (deviation 16). The prediction of
`terms.md` §B.3 item 4 is not held (the record's §4). **Decided 2026-12-20 by the user** (README §7
**D9**): option (d), the minimum #1, now, and a later prompt optimises where the hand-over
happens, for $T$ and $G$ alike.

**Where:** the laptop (`mps026088`, Python 3.13.16). Worktree
`/Users/ds283/Documents/Code/SecondaryGWKit-handover-28`, branch `handover-28-depth`, dispatch SHA
`f88fc000d`. `./venv` is a symlink to the main checkout's venv. Ray-free; no datastore, no lock and
no Mac Studio.

---

## What shipped

**No production file and no test module changed.** `git status --short` lists only `docs/` and
`prompts/` paths, plus `docs/UNFORMATTED_RECORDS.md`.

- **The record:** [`docs/handover/T-STOP-DEPTH.md`](../../../docs/handover/T-STOP-DEPTH.md). It is
  dated 2026-12-20 and opens with Q1–Q8, with §3.3's options (a)–(d) in its §3. It recommends
  nothing.
- **[`docs/handover/t-stop-depth/`](../../../docs/handover/t-stop-depth/):**
  - **`scripts/`:** byte-identical copies of the 16 scripts under `var/handover-28/scripts/`;
    `out/script_hashes.md` lists each with the record that certifies it:

    | part | scripts |
    |---|---|
    | Part A | `d28_common.py`, `d28_prod.py`, `d28_prod_driver.py`, `d28_prod_launch.py` |
    | Part B | `d28_cells.py`, `d28_checks.py`, `d28_fixture_driver.py`, `d28_fixture_launch.py` |
    | the top-up | `d28_topup_driver.py`, `d28_topup_launch.py` |
    | the references | `build_d28.py`, `refs_d28_driver.py`, `refs_d28_launch.py`, `refs_d28_time.py` |
    | the readers | `refs_d28_score.py` (the scorer), `d28_tables.py` (the tables) |

  - **`out/`:**
    - the tables: `tables_partA.md`, `tables_partB.md`, `summary.json`, `refs.md`,
      `refs_scores.json`, `script_hashes.md`;
    - `state/`, a copy of `var/handover-28/state/`: `terms.md`, the Gate, the 43 checks with their
      logs, `projection_partB.md`, `refs_projection.md`, `refs_timing.json`;
    - `offladder/` and `offlist/`, the off-ladder and off-list tests;
    - `run-prod/`, `run-fixture/`, `run-fixture-topup/` and `run-refs/`: each run's `manifest.json`,
      `status.json`, `stdout.log`, `stderr.log`, `checkpoint.jsonl` and `summary.json` where there
      is one, with a `RUN_ID` file naming the run, and the run's `cells/` where it has one (Part A,
      Part B and the top-up; the references' run has none).

    `out/` is 104 MB (deviation 24).
  - **`issues.md`:** I1–I6 (I5 and I6 on the user's word).
- **`docs/UNFORMATTED_RECORDS.md`:** `docs/handover/t-stop-depth/scripts/` added. `d28_checks.py`
  is not `black`-clean as it ran; the other 15 are.
- **The board** (`prompts/handover/IMPLEMENTATION_STATE.md`): 28's row, E1 and E2, and six §3
  issues. **`docs/OPEN_ISSUES.md`:** six rows; 140 → 146, counted.
- **The decision**, README §7 **D9**, recorded 2026-12-20 with the user's words quoted exactly.
  Since today's window is not kept (prompt §6):
  - `[05-…]` and `[06-…]`, on `source-remediation`'s board, **narrowed** with §3's figures and
    **assigned to prompt 30**, each with an `**Assigned (2026-12-20):**` line saying the
    replanning may move it and that D9 widens the remedy;
  - `[17-kc-…]` **Inert**, since the junction stays at $z_{e5}$; its index row moved to §3.
  - `docs/OPEN_ISSUES.md`: the two rows re-labelled and the one moved, so the count stays 146.
- **`README.md`:** §7 D9 only. The plan rows for 29–34 are not changed: the orchestrator replans
  them with the user, in a commit of their own.

**The registered runs** (main checkout's `var/runs/`):

| run | state | units | manifest |
|---|---|---|---|
| `handover-28-depth-prod-20261219T000813` | `done` | 100/100 `ok` | 2026-12-19T00:08:14 |
| `handover-28-depth-fixture-20261219T083139` | **`failed`**, exit 2 | 2,190 `ok`, 10 `not reached` | 2026-12-19T08:31:39 |
| `handover-28-depth-fixture-topup-20261220T075320` | `done` | 10/10 `ok` | 2026-12-20T07:53:21 |
| `handover-28-refs-20261220T081846` | `done` | 64/64 | 2026-12-20T08:18:47 |

`terms.md` was written at 2026-12-19T00:08:07, before every manifest.

**The one production behaviour stood in for is §0.1's exit-time object.** The prompt set
`z_exit_subh_e3` to $\min(z_{e3}, z_{\rm init})$; the user ruled
$\max(z_{e3}, z_{\rm init})$ (deviation 1).
- **Part A** drives `TkWKBIntegration` with `d28_common.ExitAtStop`. It forwards every attribute of
  the real exit-time object except that one.
- **Part B** gives the fixture the same object by swapping `tk_exact_phase_standin.Exit` in
  process, with `mock.patch.object(ts, "Exit", …)` in `d28_cells.ExitSwap`. The user approved this
  (deviation 2).
- **Nothing else** was stood in for. No refusal other than the guard at `TkWKBIntegration.py:522`
  was met, and no `KummerSolveError` was raised.

---

## Deviations from the prompt

### 1. The exit-time object's rule is $\max$, not $\min$ — STRUCTURALLY REQUIRED

§0.1 set `z_exit_subh_e3` to $\min(z_{e3}, z_{\rm init})$. On LambdaCDM at $k = 2\times10^6$, an
off-list test, the guard at `TkWKBIntegration.py:522` then still refused the stops at
$x_T = 5.76$ and 9.10, which are above $z_{e3}$: under $\min$ the guard's threshold stays at
$z_{e3}$.

The question went to the user, who answered on 2026-12-18: *"Go with `max(z_e3, z_init)`, then.
That seems harmless to me."*

With $\max$:
- the guard's threshold is $z_{\rm init}$ for a stop above $z_{e3}$;
- it is $z_{e3}$ exactly at and below $z_{e3}$, so today's stop is unaffected. Control: bit for bit
  at 100/100.

### 2. Part B's exit-time object is an in-process swap of the stand-in's `Exit` — STRUCTURALLY REQUIRED

The fixture's producer builds its exit-time object from `tk_exact_phase_standin.Exit`. Changing
that object needs either a test-module change, which is a stop, or a swap in process. The user
approved the swap (*"Part B's route. Yes, that's allowed."*).

The construction check records the swap's effect at every $(b, N)$. It changes the exit time if
and only if $z_{\rm init} > z_{e3}$.

### 3. The next window starts a quarter cycle below each stop found — IMPLEMENTATION CHOICE

§1.2 says to move the window's start "just below each stop found".
- **Alternatives:** a fixed $\Delta\log(1+z)$, or the stop itself.
- **Why the stop itself fails:** a start at the stop can return the same extremum again.
- **Why a fixed step fails:** it can skip an extremum at large $k$.
- **The pick:** a quarter cycle, $\pi/2$ in $k\,c_s\tau$. It is always past the extremum just found
  and short of the next one. All 50 $k$ give four maxima on both models.

### 4. Today's maximum taken from today's $[z_{e3}, z_{e6}]$ window — IMPLEMENTATION CHOICE

The walk and today's search could disagree only by root placement. Today's stop is therefore
computed by `numeric_T_stop`'s own call, compared bit for bit, and identified with the walk's
maximum #4.

### 5. The minima's payload — IMPLEMENTATION CHOICE

The minima need a production-level row that ends at the minimum. That row is production's payload
with the stop fields (`stop_z`, $T$, $T'$) replaced by the minimum's.
- The minimum's $(T, T')$ comes from the production-level dense replica, which equals production's
  samples bit for bit.
- The alternative was the tight solution's values. It was rejected because §1.2 asks for
  production's level wherever it can be evaluated.

### 6. The admixture window is at least 4 cycles and 33 points — IMPLEMENTATION CHOICE, measured

§1.3 (c) says "one cycle and more". The window was measured off the 50 $k$ before `terms.md`
(§A.3), on LambdaCDM $2\times10^6$ and QCD $3\times10^7$:

| window | LambdaCDM figure | QCD figure |
|---|---|---|
| 1 cycle | $10^{-8}$–$10^{-6}$, spurious: the fit is degenerate | up to 4.5 |
| 2 cycles | about $10^{-12}$ | about $10^{-8}$ |
| 4 cycles or more | $3$–$5\times10^{-14}$, stable | about $10^{-10}$, stable |

- **The pick:** at least 4 cycles (`ADM_MIN_CYCLES`). The 33 points are prompt 18 §6's fit
  (`FIT_MIN_POINTS`, degree 20).
- **A stretch shorter than that** gives no figure, recorded with its cycle count: 7–20 QCD $k$ per
  stop, and none on LambdaCDM.

### 7. The envelope's definitions — IMPLEMENTATION CHOICE

These are fixed in `terms.md` §A.2 before the run: the $\pm\pi/2$ window in $x$ over a fine set
per $k$, and $M$ and $M\omega$ for (c). The alternatives (a global maximum, or a fixed window in
$z$) were rejected:
- a global maximum hides a local loss;
- a window in $z$ is not comparable across $k$.

### 8. Production's objects through `FakeRay`, `Labels` and `_Proxy` — IMPLEMENTATION CHOICE

The real `TkNumericIntegration` and `QuadSource` objects are constructed with stand-ins for their
Ray-facing arguments, by prompt 22's `te_prod.py` route, so their code runs unedited.

### 9. `compute()` not called; its checks read directly — IMPLEMENTATION CHOICE

The objects' `compute()` dispatches to Ray. Its two checks are read directly instead: $\omega^2$ at
$z_{\rm init}$, and the WKB criterion. They are recorded as `compute_checks`. None would refuse.

### 10. The $b = 0.2$ oracle's normalisation — IMPLEMENTATION CHOICE

At $b = 0.2$, predicted $= -(I_{\rm target} - \text{head})/k^2$, with the head
$0 \to x_{\rm min}$ by `domenech.I_quadrature`. The $O(1/x)$ figure (measured at $b = 0$) and the
scale $1/(c_s\min(u,v)x)$ are recorded beside it.

The first draft omitted the head. An off-ladder test caught that before `terms.md` was written.

### 11. The references' projection: prompt 25's figure first, then timed — IMPLEMENTATION CHOICE

`terms.md` carries prompt 25's 3,070 s because the refs scripts did not exist yet; it says so.
Before the launch, `refs_d28_time.py` timed one call ($b = 0.2$, $N = 2.25$, `G+q+r`, 1,267 edges,
246 s for four readings). That gave a projection of 3,207 s, 1.04 of `terms.md`'s. The run took
3,320 s.

### 12. Determinism and transparency at the four completeness points — IMPLEMENTATION CHOICE

§2.5 does not say where. They were taken at `together` 980 at $N \in \{2.25, 4\}$ and both $b$, the
same four points as completeness. Together with completeness that is 60 bit-identical comparisons,
with 0 differences.

### 13. Construction builds only the planned objects — IMPLEMENTATION CHOICE

Each $(b, N)$'s construction check builds the objects the plan runs: 136 per $(b, N)$, and 148 at
$N = 3.5$. It does not build all 13 at every rung. 0 problems.

### 14. "16 rungs" is prompt 25's `LADDER` — IMPLEMENTATION CHOICE

`REALISTIC_CEILING` puts `q-smooth`'s ceiling at $10^5$. Prompt 25's ladder, which §2.2 names ("as
prompt 25 had them"), runs `q-smooth` to $10^7$. The ladder was taken, giving 16 rungs; the ceiling
would give 14. Every rung was reachable at every $(b, N)$.

### 15. `d28_common.py` left unchanged after Part A — IMPLEMENTATION CHOICE

Part B needed provenance for its own dependencies. Editing `d28_common.py` would have changed a
hash in Part A's records after the fact. Instead, Part B's records hash their dependencies
themselves (`scripts_sha256`). `d28_common.py` is `6297b98c…` throughout.

### 16. The top-up run — STRUCTURALLY REQUIRED

The main run is `failed`: ten cells went over their one-hour budget while the laptop slept (§6 of
the record). Acceptance item 5 asks for every cell `ok`, `not reached` or `not reachable`, which
the main run meets. It also asks for the run `done`, which it does not.

On the user's word (*"Yes, please do that"*), the ten were re-run by copies of the driver and
launcher, `d28_topup_driver.py` and `d28_topup_launch.py`. The copies add only `--cells`; the cell
script is the same. They ran in a run of their own, `depth-fixture-topup`, which is `done`.
- The main run's records were not touched.
- `d28_tables.py` uses a top-up cell only where the main run's is `not reached`, and checks that.

### 17. A timing script of its own for the references — IMPLEMENTATION CHOICE

`refs_d28_time.py` times one call through the driver's own reading path. The alternative, a dry
run of the driver, would have registered a partial run.

### 18. The scorer written after the run — IMPLEMENTATION CHOICE

`refs_d28_score.py` follows prompt 25's `refs_score.py` and was written after the references ran.
It reads the refs checkpoint and the main run's R cells; each cell's JSON is checked against its
`cell_json_sha256`. Its hash is `8715791a1adce748…`. Its output does not carry the hash, so
`out/script_hashes.md` records it.

### 19. 332 cells' normalisation formed by the tables script — UNINTENDED DRIFT, kept

`d28_cells.reference` forms $I_{\rm target}(b = 0.2)$ and the head first, and then the $O(1/x)$
figure beside them at $b = 0$. On `T-first`, $(u, v) = (10, 12)$ gives $c_s|u - v| \ge 1$, outside
the Gervois–Navelet cases. The $b = 0$ evaluation raised `OutsideGervoisNavelet`, and the handler
left `predicted` `None`.
- **Affected:** all 332 $b = 0.2$ `T-first` cells. Their `total`, `numeric_quad` and `WKB_Levin`
  are unaffected, as are `I_target` and `head`, which are in the record. Off-ladder tests were on
  `together` only, so they did not catch it.
- **What was done:** `d28_tables.complete_normalisation` forms
  `predicted` $= -(I_{\rm target} - \text{head})/k^2$ from the record, with the cell's own
  arithmetic. It is checked to reproduce `predicted` bit for bit on all 768 $b = 0.2$ cells that
  have it. The scale $1/(c_s\min(u,v)x)$ is formed beside it; the $b = 0$ figure stays absent
  (table B.7).
- **Not done:** the cells were not re-run, and the records were not re-stamped. The reference
  cancels in every difference, so $D$, $A_i$ and $B_i$ do not depend on it.

### 20. The sleep was longer than first stated, and nine walls are contaminated — UNINTENDED DRIFT, corrected

The coordinator's note gave the sleep as 09:57:43 to about 15:30 and named two cells whose walls
it contaminated. `pmset -g log` puts the full wake at **16:42:38** ("DarkWake to FullWake … Using
AC"). Nine `ok` cells of the main run overlap the sleep: the two named, and seven more, all $b = 0$,
$N = 3$, `together` (record §6). `d28_tables.py` excludes from the cost tables every main-run cell
whose span overlaps 09:57:43–16:42:38. Values are unaffected.

### 21. Part A's provenance records a draft of `d28_cells.py` — UNINTENDED DRIFT, kept

`d28_common.SCRIPTS` lists `d28_cells.py`, so Part A's records hash it (`cef7b2461c7e466a…`).
That was a draft of Part B's cell, edited afterwards to `e446ec35…`, the version Parts B, the
top-up and the references ran.
- Part A did not import it: `d28_prod*.py` never names it.
- The draft is not kept. `scripts/` holds `e446ec35…`.
- The records are not re-stamped (CLAUDE.md, provenance).

### 22. The options read at the nearest fixture depth — IMPLEMENTATION CHOICE

The fixture places $z_{\rm init}$ at $N$, not at an extremum, so no fixture depth is an option's
stop. $|D|$ is quoted at the nearest $N$ in $x_T$: 3.25 (and 3.5) for (a), 2.75 for (b) and 2.25
for (d).
- **Alternative:** to interpolate $D$ in $x_T$. Rejected: $D$ changes sign between depths
  (table B.1), and an interpolant would be a model.

### 23. Options (b) and (c) — IMPLEMENTATION CHOICE

- **(b):** a window from $z_{e2.25}$, since $N^* = 2.25$ at 20 of 32. With maxima only, it gives
  #2. Any start between $z_{e2}$ and #2 gives the same stop.
- **(c):** read two ways, both stated as facts: "holds wherever today's holds" and "fails at no
  more $k$ than today's". Neither gives a stop distinct from (a). The bar's literal reading,
  holding at every QCD $k$, is met by no stop, today's included.

### 24. The runs' `cells/` copied into `out/`, on the user's word — IMPLEMENTATION CHOICE

§3.1 lists the checkpoints, manifests, status and logs, and those were copied first. The `cells/`
directories hold each cell's full JSON, with its `.out` and `.err`, and were at first left out: §3.1
does not list them, and `out/` was already 47 MB with the checkpoints (Part B's 15 MB, the
references' 24 MB). Part A's per-stop figures are only in its `cells/`, so this went to the
orchestrator as a question.

**The user's answer (2026-12-20):** "for now, move the cells into `out/`". They were **copied**,
not moved: the registry's run directories stay as they are.
- `out/run-prod/cells/`: 300 files, 24 MB;
- `out/run-fixture/cells/`: 6,590 files, 34 MB;
- `out/run-fixture-topup/cells/`: 30 files, 160 KB;
- the references' run has no `cells/`.

**Checked:** `diff -rq` finds each copy identical to its run directory's `cells/`. `d28_tables.py`
run on `out/run-prod`, `out/run-fixture` and `out/run-fixture-topup` reproduces `summary.json` byte
for byte, and `tables_partA.md` and `tables_partB.md` except for line 3 of each, which names the
directory it read.

**`out/` is now 104 MB** (106,196 KB by `du -sk`); `docs/handover/t-stop-depth/` as a whole is
104 MB. The user's further point, which outputs should be kept, is under "Observations not acted
on".

### 25. A tables script, `d28_tables.py` — IMPLEMENTATION CHOICE

It reads the four run directories and prompt 25's checkpoint, and writes `tables_partA.md`,
`tables_partB.md` and `summary.json`, the last carrying its own hash. The record's figures are
read from those outputs.

Choices it fixes, each stated in its table:
- **B.6:** a term is "at its floor" when $|A| \le$ its declared error, or $\le |N_{E'} - N_E|$
  where that was computed.
- **B.7:** "within the target's $O(1/x)$" means E's distance is at most the larger of the $b = 0$
  figure and the scale.

---

## Verification performed

### The Gate (`out/state/gate.txt`, 2026-12-18 16:58:24 GMT)

- **Worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-handover-28` at
  `f88fc000d1d307504b71f063b8c0161c160defd5`, branch `handover-28-depth`. `git status --short`
  was empty.
- **`r25_cells.py`:** `b280e560127db1cfbd574ff0cedd9606aead7b257b7bff5f280f4d7ab8469544`, equal to
  prompt 25's records.
- **`runregistrykit list`** (main checkout): 133 runs, 131 finished, 2 `unknown` (`a3-pilot` and
  `a3-pilot-resume`, which predate the registry). Nothing `running` or stale.
- **The eight roots' counts** at the dispatch SHA, from the orchestrator:

  | root | tests |
  |---|---|
  | AdaptiveLevin | 171 |
  | Collocation | 26 |
  | ComputeTargets | 861 |
  | CosmologyModels | 39 |
  | LiouvilleGreen | 156 |
  | ObjectFactories | 295 |
  | RunDrivers | 137 |
  | tools | 75 |

  No root was re-run: no file under any root changed, so the counts stand by construction.

### What the scripts were tested on

All of these ran before `terms.md` existed, off the ladder and off the list:
- **Part A:** off-list cells LambdaCDM $k = 2\times10^6$ and QCD $2\times10^5$, $3\times10^7$ and
  $2.5\times10^8$. Every stop was `ok`, and today's was bit for bit. The driver was tested in
  `offlist/driver_test/`.
- **Part B:** `together` at $x_{\rm resp} = 300$, at $N = 2.25$ for both $b$ (`t_*.json`). E at
  $b = 0.2$ at $x = 300$ and $3\times10^7$ (`ref_*.json`). The driver in `offladder/driver_test/`;
  the timing in `offladder/timing/`.
- **The top-up driver:** in `offladder/topup_test/`.
- **The references driver:** at `together` 300 in `offladder/refs_test/`.

### The checks of §2.5 (`out/state/check_*`), all exit 0, all HOLD

- **Construction**, at all 16 $(b, N)$:
  - every rung reachable, including $b = 0.2$ above $10^4$;
  - 136 objects per $(b, N)$ and 148 at 3.5, with 0 problems;
  - the exit swap changes the exit time if and only if $z_{\rm init} > z_{e3}$;
  - 10 rungs per $(b, N)$ have Part A's (a) over the $7.6\times10^{-12}$ bar, recorded and not
    scored, as in prompt 25.
- **Completeness, determinism and transparency** at the four points: 60 bit-identical
  comparisons, 0 differences.
- **Stationary-point scan** at all 16 $(b, N)$: 108 or 112 groups each, 0 sign changes.
- **Control** at $N = 3.5$, $b = 0$, `together` 980 and $10^8$: E′ and R bit-identical to prompt
  25's checkpoint, recorded at `4b4fdc51c`, in `total`, `total_abserr`, `numeric_quad`, `WKB_Levin`
  and `Levin_regions`.

### Projections against outcomes

| run | projection | outcome |
|---|---|---|
| Part A | about 2,100 s of cell time | 1,746 s |
| Part B | `terms.md` 9.7 h at two at once; re-derived before launch as 10.4–10.9 h (1.08–1.13 of it) | 56,368 s of uncontaminated cell time |
| the top-up | 255 s | 261 s |
| the references | 3,207 s | 3,320 s |

The machine before each later launch:
- **the top-up:** AC power, 88 % and charging, sleep prevented, load 12.7/23.3, `corespotlightd`
  at about 210 % CPU;
- **the references:** AC, 98 % and charging, load 9.2/11.7/14.8.

### Acceptance (§5), item by item

1. **Part A registered and `done`; every (model, $k$) `ok`:** yes, 100/100.
2. **Today's stop bit for bit:** yes, 100/100.
3. **(a)–(d) read at every stop, with the reference's own error beside each figure:** yes,
   tables A.2–A.3.
4. **§0.1's object the only production behaviour stood in for, and the log says so:** yes, above.
5. **Both Part B runs registered and `done`:** **not as written.** The main run is `failed` (sleep),
   and the top-up is `done` and supplies its ten (deviation 16). Every cell is `ok` after the
   top-up: 2,200/2,200. `terms.md` is older than every manifest, and no ladder cell ran before it.
6. **Completeness bit for bit, and the checks saved:** yes.
7. **The $N = 3.5$, $b = 0$ control:** yes, 16 of 16 rungs bit for bit.
8. **Every expectation held, or every exception reported:**
   - 1 held;
   - 2 held, with 7 *undecided*, listed;
   - 3 held;
   - 4 **not held**, where and by how much in the record's §4;
   - 5 held.
9. **The 16 references taken and scored:** yes, 16 of 16 honest, the largest true/declared 0.0178.
10. **T-STOP-DEPTH.md opens with Q1–Q8, consistent with its tables; §3.3 carries figures and no
    recommendation:** yes.
11. **The board, the issues and the index:** done, with the decision recorded as D9 (2026-12-20).

---

## Observations not acted on

- **I1** `[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]`: at QCD
  $k = 3.70\times10^5$, stop #2, $dT/dz$ is 10 times the bar on the interval holding
  $z = 1.1872\times10^{10}$.
- **I2** `[28-the-b02-target-is-farther-from-e-than-its-own-o1x-at-x-980]`: at $b = 0.2$, E is
  outside the target's own $O(1/x)$ at the three 980 rungs and at `T-first` $10^5$.
- **I3** `[28-q-smooths-f-term-does-not-move-with-the-t-depth]`: `q-smooth`'s $A_f$ is flat in
  depth, contrary to `terms.md` item 4's basis.
- **I4** `[28-the-2theta-self-fit-reads-1e-7-to-8e-4-at-some-qcd-k-at-every-stop]`: prompt 18's
  self-fit reads $10^{-7}$–$10^{-3}$ on QCD where its window ends at a declared point. That does not
  agree with (c).
- **Prompt 23's Q12 control in $dT/dz$** reads 1.12× (LambdaCDM) and 1.21× (QCD) Q12's figure,
  while $T$ agrees to 4 figures. It is reported, not explained (record Q7). No issue was opened at
  first, because §1.4 says controls are recorded and not judged. **Opened 2026-12-20 on the
  user's word** as I5, `[28-the-dt-dz-control-is-12-to-21-percent-above-prompt-23s-q12]`, with the orchestrator's
  check that `TkSourceFunctions.py` is unchanged since prompt 23's `1f53628bb`. Not investigated.
- **`d28_checks.py` is not `black`-clean** as it ran. Its directory is in
  `docs/UNFORMATTED_RECORDS.md`.
- **Which outputs a record keeps.** With the runs' `cells/` copied, `out/` is 104 MB (deviation 24).
  The user, 2026-12-20: "We should revisit the question of which outputs should be kept, though,
  so that we are not pointlessly storing data". That is a question for the campaign's record
  conventions, not for this prompt, so nothing was done here. **Opened 2026-12-20 on the user's
  word** as I6, `[28-which-outputs-a-record-keeps-is-not-decided]`.

---

## State handed to the next prompt

- **The decision is D9** (README §7, 2026-12-20): option (d), the minimum #1, now; a later prompt
  optimises where the hand-over happens, balancing the solver's and the representation's fidelity
  on both sides, for $T$ and $G$ alike, and considers a hand-over a fixed number of e-folds inside
  the horizon, not only at an extremum. The user said $z_{e2}$ (`TOP_EFOLDS = 2`) is not a point of
  principle, so that optimisation may raise the exact phase's domain top. Each option's figures are
  in T-STOP-DEPTH.md §3.
- **The sequence from prompt 29 is to be replanned** by the orchestrator with the user. This commit
  does not change the plan rows. `[05-…]` and `[06-…]` are assigned to prompt 30 for now.
- **Per option, what prompt 30 would move**, from §0.1's table:
  - (b): `TkNumericIntegration.py:149–150`, `main.py:1599` and `TkWKBIntegration.py:522`;
  - (d): the same and `find_phase_extremum`.
- **The stops' depths** on production's models: #1 2.30–2.33 e-folds, #2 2.75–2.78, today's #4
  3.28–3.30. The margins below $z_{e2}$ are 0.30–0.33, 0.75–0.78 and 1.28–1.30 e-folds.
- **QCD's newly-in-band declared points** per stop are in table A.6. I1 is the one that fails the
  bar.
- **For prompt 29:** $G$ stayed at 3.5 throughout Part B. `G`'s term does not move with $T$'s depth
  ($\le 2.6\times10^{-9}$ of $S_N$ at every $N$).
