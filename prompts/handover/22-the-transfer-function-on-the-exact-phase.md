# Prompt 22 — the transfer function on the exact phase, end to end

**Campaign:** [`README.md`](README.md) · **Board item:** **22**, the third of the phase repair's prompts
(README §7 **D8**; [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4) ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-15, after prompt 21 landed (`cebacc347`) and the user had seen its result.

**Where it runs:** on the laptop, in a worktree of its own at the dispatch SHA. Orchestrated on the laptop
([`orchestrator/prompt-22.md`](orchestrator/prompt-22.md)).
**Uses:** no Ray, no lock, no datastore on disk beyond `StoreFixtures/`. Production's LambdaCDM and QCD backgrounds
are built Ray-free, as prompts 17–21 built them.
**Changes production:**
- `TkWKBIntegration` (compute and store) builds $T$ from the exact phase, `ComputeTargets/exact_phase.py`, and
  re-matches it at every declared point below its anchor;
- a new child table `TkWKBPiece`, new columns on `TkWKBValue`, and the factory, the lookup key, the sharding and
  datastore configuration, the inventory and `FINGERPRINT_FORMAT` to match;
- `TkSourceFunctions` and `PrimitivePhase`: splines split at every declared point;
- `QuadSourceIntegral.build_partition`: every declared point inside a transfer function's oscillatory range is a
  partition edge;
- the $T$ half of the $\rho$ path is retired. **$G$ stays on $\rho$ until prompt 23, bit for bit** (§2.6).

**Commits:** one commit, made by the orchestrator after review. It holds the code, the tests, the records, the log,
the board and `docs/OPEN_ISSUES.md`.
**Closes** `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` (design §6), on Q5's evidence. It
writes three of the code comments D8 requires (§2.7).
**Recommended model:** **Opus**.

---

## 0. Why this exists

Prompt 21 wrote the adapter: one solve per (model, $k$, sector) of Kummer's equation for the exact non-oscillatory
phase, read through `ExactPhase.read`. Nothing in production calls it yet. This prompt puts the transfer function on
it, from the producer to the last consumer, in one commit. Design §4 says why producer, storage and consumers land
together: a producer that stores pieces its consumer ignores is wrong on QCD at the commit between them.

What it builds is what prompt 19 measured and the user chose (README §7 D8, option (d) with R1):
- **the representation** of design §1.2: production's matching formula at the anchor with the exact $\omega$ and
  $d\ln\omega/dz$, then a re-match at every declared point below it;
- **the consumers** of design §1.3: cubic splines in $\log(1+z)$ of $\varphi$, of the amplitude $M$ and of
  $d\ln M/dz$, split at every declared point, with $\omega = \sqrt A + \varphi'$.

**What makes it right is that it reproduces prompt 19's Part 4** for $T$, on all 50 $k$ of both models, through the
code production will run: `TkWKBIntegration.compute` and `.store`, then `TkSourceFunctions`. That is this prompt's
acceptance. The constant-$w$ controls of prompt 16 then show that the $x^{-2}$ error of
`[14-the-lg-frequency-…]` is gone from $T$.

**This prompt makes no rehearsal pair.** `CLAUDE.md` invariant 7 certifies a prompt that changes how values are
computed by a rehearsal pair. Design §4 gives that certificate to prompt 24, for $T$ and $G$ together: a store made
between 22 and 23 holds $T$ on the exact phase and $G$ on $\rho$, and a certificate of it would certify a
half-repair. Record this in the log as `STRUCTURALLY REQUIRED`, citing design §4. What this prompt does certify is
that nothing outside $T$ moves (Q6).

### 0.1 What writing this prompt found

1. **$\varphi$ must be formed from small terms.** On piece $j$ the stored phase is
   $\Theta_j = -[k\,x.{\rm delta}(z_{a_j}, z) + R_{a_j} - R(z)] + \delta_j$, and the consumer's $\varphi$ is
   $\Theta + k\,x.{\rm delta}(z_{\rm init}, z)$. Prompt 19's harness formed that sum in floats
   (`p4_consumers.py`, `cols["phi"]`), which quantises $\varphi$ to an ulp of $k\,x$:
   `[02-consumer-phi-below-the-storage-granularity]`, which `levin-phase-floor` prompt 06 removed from production by
   storing $\varphi$ from its small terms. The same is possible here, exactly.
   - `CumulativeTable.delta(a, b)` is a node term plus two end partials, and the end partial at a point depends only
     on that point (`ComputeTargets/cumulative_table.py:368-447`). So in exact arithmetic
     $x.{\rm delta}(z_{\rm init}, z) = x.{\rm delta}(z_{\rm init}, z_{a_j}) + x.{\rm delta}(z_{a_j}, z)$.
   - Then $\varphi_j(z) = c_j + \delta_j - R_{a_j} + R(z)$, with $c_j = k\,x.{\rm delta}(z_{\rm init}, z_{a_j})$, a
     constant per piece, reduced modulo $2\pi$ exactly (`exact_leading_phase`, `reduce_exactly_mod_2pi`).
   - **$c_j$ is not a new kind of quantity.** It is the leading phase $k\tau_s$ at the break point, read from the
     same $k$-independent double-double table that every sample's leading term comes from, so it is exactly as
     accurate as today's leading term. $R$ stays the small correction ($R' = \alpha_{\rm lead}\,{\rm expm1}(y)$,
     `Collocation/kummer_ivp.py`), as $\rho$ was. The form "$k\tau_s$ plus a small correction" is kept on every piece.
   - **The re-match is the one other place the phase is evaluated**, and the harness did it in floats too
     (`bp_rep.py:82-83`, `k * float(xs.delta(z_a, z))`). At a QCD point that costs about an ulp of $k\,x$ in
     $\delta_j$, ~$10^{-12}$ rad at $k = 3\times10^8$, and it grows with $k$. Production forms the piece above's
     phase at $u$ exactly and reduces it modulo $2\pi$ before taking its sine and cosine (§2.2).
   - Changing $c_j$ by whole turns changes no value of $T$; $\varphi$ jumps between pieces anyway, which is why the
     splines are split. §2.2 requires this form and a test shows it is exact (§2.9).
2. **Which samples end a piece is measured first.** Design §3 leaves open whether the source grid's straddling pair
   (a quarter interval either side of each declared point, `CosmologyConcepts/wavenumber.py:113-126`) can end each
   piece in place of Part 4's side samples at $u \pm 2\sigma$. That decides whether `TkWKBPiece` holds end samples
   at all. It can be measured in prompt 19's own harness before any production code changes (§2.1, Q4), so it is
   measured there first.
3. **Most of $T$'s samples are already stops.** `main.py` builds the background on the source grid
   (`main.py:1221-1234`) and samples $T$ at source-grid nodes below $\min(z_{e3}, z_{\rm init})$
   (`main.py:1590-1615`). So every $T$ sample in $K$'s band is on the adapter's stop set, and every one below the
   junction is read from $K_c$ directly. Only the anchor $z_{\rm init}$, which is off the grid, needs a short
   integration. `[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]` asks whether a
   sparser stop set would do. This prompt measures that for $T$ (Q10) and changes nothing in the adapter: the
   choice is the user's.
4. **Several test modules are built on $T$'s $\rho$ path:** `test_tk_wkb_phase`, `test_t_phase_reanchor`,
   `test_tk_source_functions`, the $T$ parts of `test_stored_phase_residual` and `test_gauss_order_key`, and
   `wkb_reference`. Each test is rewritten on the exact phase if what it guards still exists, or removed with the
   $\rho$ path if it does not, and the log lists every one with which and why (§2.9). The radiation control,
   `TestRadiationValue`, scores today's $T$ against a floor of the Liouville–Green representation. On the exact phase
   there is no such floor, so it becomes a test against zero.

### 0.2 The questions this prompt must answer

The record document's §1 answers each question in order. Each answer opens with yes, no, or a number, and names the
output it comes from.

| # | Question | Answered by | Form |
|---|---|---|---|
| Q1 | Do production's stored $T$ rows reproduce prompt 19's representation (`bp_rep.Rep`) on all 100 cells of Part 4? | §2.8 | the largest $\lvert\Delta T\rvert/{\rm env}$ and $\lvert\Delta T'\rvert/({\rm env}\,\omega)$ at the stored samples, per model; yes/no within the bar; the pieces' $B_j$, $\delta_j$ and anchors against `Rep`'s |
| Q2 | Does production's consumer reproduce Part 4's option (d) consumer, and what does it hand on against the tight reference? | §2.8 | per model, the largest difference from the harness's consumer at Part 4's off-node points, yes/no within the bar; the worst error against the tight reference for $T$ and $dT/dz$, beside Part 4's (LambdaCDM $1.17\times10^{-7}$, $6.02\times10^{-8}$; QCD $1.46\times10^{-4}$, $2.40\times10^{-4}$) |
| Q3 | Is $T$ continuous across every re-match? | §2.8, §2.9 | the largest $\lvert\Delta T\rvert/{\rm env}$ and $\lvert\Delta T'\rvert/({\rm env}\,\omega)$ between the two pieces at a point, per model; at each point $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$ (`Rep`'s `B_equiv`) beside prompt 19's $-2.37\times10^{-9} = -(\Delta H/H)^2/8$ (HYBRID-BREAKPOINTS §5.2, R1) |
| Q4 | Can the source grid's straddling pair end each piece in place of the side samples at $u \pm 2\sigma$? | §2.1 | yes/no by the rule in `rules.md`; the worst consumer error for $T$ and $dT/dz$ with each, per model |
| Q5 | Is `[14-the-lg-frequency-…]` gone from $T$? | §2.8, the constant-$w$ controls | the fitted $c_2$ of `TkSourceFunctions.omega` and `.dlnM_dz` at $w = 1/3, 2/9, 1/5, 1/9$, beside prompt 16's production figures ($0.0550013$ at $w = 2/9$) and $L_x$'s ($\le 1.1\times10^{-7}$) |
| Q6 | Does anything outside $T$ change? | §2.8 | yes/no; $n$ of $n$ stored $G$ values identical in `float.hex` before and after, on the stated sample; $n$ of $n$ `PrimitivePhase` readings on $G$'s use identical |
| Q7 | Is every declared point inside a transfer function's oscillatory range a partition edge, and does no phase group span one? | §2.9 | yes/no; the test, and the mutation it was seen to fail on |
| Q8 | Does a failed solve fail the $T$ object loudly, naming its store id, $k$ and sector, with nothing stored? | §2.9 | yes/no for each of the adapter's four refusals |
| Q9 | Does $T$ survive the store? | §2.9 | yes/no: a `TkWKBIntegration` written through the factory to a `StoreFixtures` store and read back builds a `TkSourceFunctions` identical in every `float.hex`; the key holds the adapter's settings and not `rho_gauss_order`; `FINGERPRINT_FORMAT` before and after |
| Q10 | What does a $T$ object cost now, and what would the sparse stop set cost and change? | §2.8, the cost | per model, medians and ranges of wall time per object (compute and store, then `TkSourceFunctions`) against today's; the same with the sparse stop set; the largest change in a stored $T$ value the sparse set makes, over the envelope |

---

## 1. Read first

1. README §7 **D8**, and [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md), all of it. §1.2 is
   the representation, §1.3 the consumers, §3 the storage, the side samples, the overturned test and the partition,
   §5 the comments table, §6 what happens to the issues.
2. [`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md), §2 and §6, then
   `ComputeTargets/exact_phase.py`: `cached_exact_phase`, `build_exact_phase` (its `stops` argument),
   `ExactPhase.read`/`read_t`, `PhaseReading`, the stop set and its `side` rules, `exact_phase_settings()`, the
   refusal and its note. This prompt calls it as it is. **A change to the adapter is a stop** unless it is a
   defect in it, found and shown.
3. Production's $T$ today:
   - `ComputeTargets/TkWKBIntegration.py`: `compute` and `store` (the matching formula, the exact phase per sample,
     `theta_residual`), the `TkWKBValue` constructor, the `rho_gauss_order` accessor;
   - `Quadrature/integrators/WKB_phase_function.py`: its $T$ path, which this prompt retires, and how a WKB task
     reaches `cached_phase_residual` with the model proxy and `store_id`;
   - `ObjectFactories/TkWKBIntegration.py`: `register`, the lookup (`rho_gauss_order` at :184 and :341), `store`,
     `validate_on_startup`, `inventory_spec`, and the value table (:985 on);
   - `config/datastore.py` (:74-168) and `config/sharding.py` (:22-23): where a table is declared, grouped, batched
     and sharded;
   - `config/fingerprint.py:49` (`FINGERPRINT_FORMAT = 6`), `ObjectFactories/tests/test_store_fingerprint_golden.py`
     and `test_fingerprint_format_guard.py`;
   - `main.py:1585-1625`, the $T$ WKB work item, and `main.py:3856-3900`, where `TkSourceFunctions` gets its inputs.
4. Production's consumer:
   - `ComputeTargets/TkSourceFunctions.py`: the module docstring, `_build_WKB` (:488-560), `M`, `dlnM_dz`, `omega`,
     `T`, `dT_dz`, `crossover_z`, `_check_friction_samples`, `_check_phase_sign`;
   - `ComputeTargets/primitive_phase.py`: `PrimitivePhase` (:172), `exact_leading_phase` (:609),
     `reduce_exactly_mod_2pi` (:675);
   - `ComputeTargets/cumulative_table.py:368-447`: `delta_parts`, `node_term`, `node_limbs`, `delta`, which §0.1
     item 1 rests on;
   - `ComputeTargets/QuadSourceIntegral.py`: `_phase_group_knots` (:167; break points become knots at :213; it
     reads a phase's spline through `_spline_knots`) and `build_partition` (:310-564).
5. The test this prompt rewrites: `ComputeTargets/tests/test_primitive_phase.py:644-754`,
   `TestBreakPointKnotsBuyWhatTheSamplesResolve`, and the measurement behind it
   (`docs/qcd-background-audit/consumer_knot_scheme_scan.py`).
6. The harness the code must reproduce, in `docs/handover/hybrid-breakpoints/scripts/`:
   - `bp_rep.py`: `Bg.local`, `Piece`, `Rep` (the anchor match, then the re-match at each point, :185-293);
   - `p4_consumers.py`: `T_part` (:277-449): the band, the off-node points, the tight reference, `side_samples`,
     `split_splines`, `consumer_d`, and `option_d`, which drives the solvers;
   - `from_18/from_17/p2_backgrounds.py`: `match` (production's matching formula) and `model_bundle`.
7. [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.2 (the re-matched constants), §7.3 and §8 (Part 4),
   and `out/p4_consumers_shard{0..4}of5.{txt,json}`, `out/p5_readings_part4.txt`: the numbers Q1–Q3 compare with.
8. [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md) §0 and its control arm
   (`docs/handover/exact-phase/scripts/`): how $c_2$ was fitted on constant-$w$ stand-ins, which Q5 repeats.
9. The stand-ins: `ComputeTargets/tests/exact_phase_standin.py` (prompt 21's `ConstWModel`, `NullPointCosmology`,
   `StandinExit`) and `ComputeTargets/tests/test_numeric_break_points.py:164-230` (`_JumpCosmology`), and the
   fake-Ray pattern of `ComputeTargets/tests/test_tk_wkb_phase.py:223-290` (`_FakeRay`, `build_and_store`).
10. `StoreFixtures/real_store_fixtures.py`: a small real store, no Ray, for the round trip.

**Gate:**
- `git status --short` is empty in the worktree, and `./venv/bin/python -m runregistrykit list`, run in the main
  checkout, shows nothing `running` or stale.
- The eight test roots' counts are taken at the dispatch SHA (`CLAUDE.md`), and recorded in the log.
- `ComputeTargets/exact_phase.py` exists, and `grep -rn "exact_phase" --include='*.py' .` outside `docs/`,
  `prompts/` and `ComputeTargets/tests/` finds only the module.
- `out/p4_consumers_shard{0..4}of5.json` hold 100 $T$ cells, 50 per model. Re-run one QCD cell live
  (`p4_consumers.py --model QCD --k …`) and check that its printed $T$ line equals the shard's. That is the control.
- In every one of the 100 cells, $z_{\rm init}$ (today's numerical stop) lies inside the adapter's domain, below
  $z_{e2}$. If one does not, stop.
- Part 4's sample nodes (`nodes` in `T_part`) are production's source grid, carrying the straddling pair at each
  declared point. Check it on one QCD cell against `CosmologyConcepts/wavenumber.py`'s construction. If they are
  not, Q4 is measured on production's grid, and the log says so.

---

## 2. What to do

### 2.1 First: the end samples (Q4), and the "before" records

**Before changing any production code:**
1. Write `docs/handover/t-exact-phase/state/rules.md`: Q4's rule, the bars of §2.8, the cells, the comparison rules.
   The log records its mtime and SHA-256. Nothing that reads prompt 19's numbers runs before it.
2. **Q4.** In a script of this prompt's own (importing the harness read-only through `bp_common`, as prompt 21's
   scripts did; never edit the copies), run Part 4's $T$ part on all 100 cells twice: as Part 4 ran it, and with
   `side_samples` removed, so that each piece ends at the source grid's last node before a point. Read both at
   Part 4's off-node points against the tight reference.
   - **The rule, fixed here:** the straddling pair is taken **only if**, for each model and for each of $T$ and
     $dT/dz$, its worst error over the band is no larger than the side samples', compared at three significant
     figures. Otherwise the side samples are kept.
   - Report the worst per model and quantity with each, and the cells where the two differ most.
   - This decides §2.3's piece table. With the pair, `TkWKBPiece` holds no end samples.
3. **The "before" records for Q6 and Q10,** at the dispatch SHA: §2.8's $G$ sample stored through today's code,
   every value in `float.hex`, and today's $T$ cost on the cost cells.

### 2.2 The producer: `TkWKBIntegration`

**The solve.** The WKB task calls `cached_exact_phase(model, k_exit, "Tk", z_grid, store_id)` inside the Ray
worker, so the per-worker cache serves it (design §2, P2). `z_grid` is the model's own grid, as prompt 21 takes it.
Whatever crosses Ray is a plain payload; the remote function is a thin wrapper of a plain function that the tests
drive through `._function`, as `WKB_phase_function`'s tests do. Where the new task lives is your choice; record it.

**The representation, design §1.2, as `bp_rep.Rep` builds it:**
- **Piece 0** is anchored at $z_{\rm init}$, read with the adapter's short integration. $(B_0, \delta_0)$ come from
  production's matching formula, with the exact $\omega$ and $d\ln\omega/dz$ from the reading in place of the
  Liouville–Green ones, and $T_{\rm init}$, $T'_{\rm init}$ as today.
- **At every declared point $u$ below the anchor** and above the lowest sample (from
  `_cosmology_break_points(…, kind=BREAK_POINT_ALL)`, as the adapter takes them; never a literal):
  - $T$ and $T'$ from the piece above: its state read at $u + \sigma$ (`side="hi"`), its phase, friction integral
    and $1 + z$ at $u$ (`Rep`'s `z_phase`). **Its phase at $u$ is formed exactly** (`exact_leading_phase` over the
    piece above's span, with its small terms) and reduced by `reduce_exactly_mod_2pi` before any sine or cosine:
    never `k * float(delta)` as the harness formed it (§0.1 item 1);
  - matched with the lower side's $\omega$, $d\ln\omega/dz$, $\epsilon$ and $c_s^2$ at $u - \sigma$ (`side="lo"`);
  - the new piece anchored at $z(u)$, with $R_a = R(u - \sigma)$ and $H_a = H(u - \sigma)$.
- **On piece $j$:** $T = B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}e^{F(z_{a_j}, z)}\sin(\Theta_j)$.
- **The phase** is formed exactly, as §0.1 item 1 says: $\Theta_j$ from `exact_leading_phase` with the leading
  primitive $c_s\tau$ (`cs_tau`) and the small terms, reduced by `reduce_exactly_mod_2pi`; and
  $\varphi_j = c_j + \delta_j - R_{a_j} + R(z)$, with $c_j$ reduced exactly. **$\varphi$ is never the float
  difference of two numbers of size $k\,x$.**

**Per sample, the value row holds** (design §3): the amplitude $M$ (with $e^F$), $d\ln M/dz$, the exact $\omega$,
$\varphi$ (in `theta_residual`, which keeps its name or is renamed; your choice, recorded), $\Theta$ as
`theta_div_2pi`/`theta_mod_2pi`, the piece index, and $T$ itself in `T_WKB`. The other columns keep their meaning,
or the log says what each became.

**The refusal (P3).** A `KummerSolveError` from the adapter fails the object: it propagates, with the adapter's note
naming the store id, $k$ and sector, and nothing is stored. No fallback to $\rho$, and no partial row.

### 2.3 Storage: the piece table, the columns, the key, the fingerprint

- **`TkWKBPiece`**, a child table of `TkWKBIntegration`, sharded with it by `k`: one row per piece, holding its
  index, its top and bottom $z$, its anchor $z_{a_j}$, $B_j$, $\delta_j$, $c_j$, $R_{a_j}$, $H_{a_j}$, and, if Q4
  keeps the side samples, its end samples at $u \pm 2\sigma$ ($t$, $M$, $d\ln M/dz$, $\varphi$, $\omega$). **The end
  samples are not `redshift` rows**: they lie $2\times10^{-12}$ apart in $t$, and a redshift row is identified to
  $10^{-7}$ relative.
- **The new value columns** of §2.2, on `TkWKBValue`.
- **The key.** `rho_gauss_order` leaves `TkWKBIntegration`'s key and its `inventory_spec` leaves. The adapter's
  settings enter both, from `exact_phase_settings()`: the work item and every lookup read the same values, as
  `rho_gauss_order` is read today. Nothing in the key is a literal.
- **The factory** writes and reads the pieces with the object, in its transaction; a lookup returns them with the
  values. `validate_on_startup` and the value reads (`ObjectFactories/tests/test_value_reads_parent_key.py`) follow.
- **The configuration:** `config/datastore.py` (factory, group `tk-wkb`, batch size) and `config/sharding.py`.
  Per-table facts go through the factory's `register()` or `config/`; the datastore layer is not touched
  (`datastorekit` is not this repository's).
- **`FINGERPRINT_FORMAT`** moves from 6 to 7, with a new golden file. `StoreFixtures/real_store_fixtures.py`,
  `tools/inventory_report.py` and their tests follow. `extract_TkWKB_data.py` is updated to read the new columns, so
  that it does not crash on a new store.
- Schema changes are free here: nothing is backfilled, and old stores are read at their own SHA (design §7). No
  reader learns the old schema.

### 2.4 The consumer: `TkSourceFunctions` and a segmented `PrimitivePhase`

Build design §1.3's $T$ consumer, as `p4_consumers.T_part` builds it (`split_splines`, `consumer_d`):
- cubic splines in $\log(1+z)$ of $\varphi$, $M$ and $d\ln M/dz$, **one set per piece**, from the piece's stored
  samples and its end samples (or the straddling pair, if Q4 took it);
- $\Theta = -k\,c_s\tau.{\rm delta}(z_{\rm init}, z) + \varphi$, with `PrimitivePhase`'s exact leading term as today;
- $\omega = \sqrt A + \varphi'$, $T = M\sin\Theta$, $dT/dz = M(d\ln M/dz\,\sin\Theta + \omega\cos\Theta)$.

**`PrimitivePhase` learns segments.** Each segment is a spline on a closed interval between two declared points,
evaluated there as the one-sided limit from inside. A read exactly at a point says which side it wants, or is
refused; a read in no segment is refused. `QuadSourceIntegral` must be able to hand each sub-interval its segment.
How is your choice; record it.
- **A `PrimitivePhase` of one segment is today's, bit for bit.** $G$ uses it (`GkSource`, `GkSourcePolicyData`) and
  must not move (Q6). A test compares the two on $G$'s inputs in `float.hex`.
- `_phase_group_knots` reads every segment's knots.

The accessors `QuadSourceIntegral` calls (`T`, `dT_dz`, `M`, `dlnM_dz`, `omega`, `phase`, `crossover_z`) keep their
signatures. `_check_friction_samples` and `_check_phase_sign` are kept if they still check something true, adapted
if their premise changed, and the log says which.

**`TestBreakPointKnotsBuyWhatTheSamplesResolve` is rewritten, not deleted** (design §3). It measured per-segment
splines 5.0× worse than one spline for a smooth $\varphi$. Under the repair $\varphi$ jumps by $\Delta\delta_j$ at
each re-match, which is the case its own positive control says segmenting fixes. The rewritten test shows both: on a
smooth $\varphi$ one spline is better; on a $\varphi$ that jumps at a point, one spline is wrong by the jump and
segments recover it. Its docstring says why the production choice changed.

### 2.5 Partition edges for $T$

In `QuadSourceIntegral.build_partition`, every declared point inside $T_q$'s or $T_r$'s oscillatory range becomes a
partition edge. The composed phase jumps there, and `adaptive_levin_sincos` assumes a smooth phase on its span.
Prompt 19 Part 2 measured Levin only on windows above a point, so this is correct by construction, not by
measurement; a test pins it (Q7). The points still come only from the cosmology's declaration. $G$'s edges are
prompt 23's: do not add them here.

### 2.6 Retiring the $T$ half of the $\rho$ path

**Goes:** `WKB_phase_function`'s $T$ path; `TkWKBIntegration`'s `rho_gauss_order` and every use of $\rho$ for $T$;
`TkSourceFunctions`' reliance on a stored $\rho$-based residual; the $T$-only tests of them (§2.9).

**Stays, untouched:**
- `cached_phase_residual`, `phase_residual.py` and `WKB_phase_function`'s $G$ path, which prompt 23 retires;
- `phase_residual_integrand` as `main.py`'s `source_grid_spacing_profile` uses it (`main.py:785-940`), for both
  sectors. **It builds the source grid**, so a change to it changes every stored value. If prompt 23 will need it
  moved, say so in `issues.md`;
- `main.py`'s solver label, which prompt 23 updates (design §4). `main.py` changes here only where $T$'s
  construction needs it, and `test_main_plumbing` passes.

**$G$ must not move.** A shared helper changed for $T$ keeps $G$'s results bit for bit, and Q6 checks it.

### 2.7 The comments D8 requires

Design §5's rows for this prompt. Each is short, at the code it shapes, and names its issue. Every figure traces to
its source, and the log lists each figure with that source.

1. **`TkWKBIntegration`, the re-match:** the amplitude carries $\sqrt H$, so without a re-match it jumps by
   $\tfrac12\Delta H/H$ at a discontinuity; the re-match moves $B$ by exactly $\sqrt{H_-/H_+}$, leaving $-2.37\times10^{-9}$, the square root's
   second-order term (HYBRID-BREAKPOINTS §5.2, R1; design §5 rounds it to $2.4\times10^{-9}$). `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`.
2. **`TkSourceFunctions`/`PrimitivePhase`, the segmented splines:** split per piece because $\delta_j$ and $B_j$
   jump at a re-match; why this overrides `TestBreakPointKnotsBuyWhatTheSamplesResolve`.
   `[19-the-ripple-…]`. Also say here that $\varphi$ is formed from small terms and why (§0.1 item 1,
   `[02-consumer-phi-below-the-storage-granularity]`).
3. **`QuadSourceIntegral.build_partition`:** declared points are edges because the composed phase jumps there;
   Levin's extra work above a discontinuity, up to 79×, is open.
   `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]`.

Use each issue's full slug from the board.

### 2.8 The records: reproduction, controls, $G$ unchanged, cost

Write `docs/handover/t-exact-phase/scripts/`. Build both backgrounds as `p2_backgrounds.model_bundle` builds them,
importing the harness's copies read-only. Each output names its script's SHA-256 and the git SHA it ran at.

**The reproduction of Part 4 (Q1–Q3), all 100 $T$ cells.** For each cell:
1. Take Part 4's inputs: today's $z_{\rm init}$, $T_{\rm init}$, $T'_{\rm init}$ (`today["z_stop"]`, `["v"]`,
   `["vp"]`), the band, the off-node points, and the tight reference, recomputed as `T_part` computes them.
2. Run production: `TkWKBIntegration.compute` through its plain function, `.store` with the fake-Ray stand-in, on
   production's sample list for that $k$ (`main.py:1590-1615`'s truncation of the source grid). Then build
   `TkSourceFunctions` from the stored object, through a store round trip on at least one cell per model.
3. Run the harness's `Rep` and `consumer_d` on the same cell (with Q4's choice of end samples).
4. Compare:
   - **Q1:** the stored rows against `Rep` at every stored sample, and each piece's $B_j$, $\delta_j$, anchor;
   - **Q2:** production's consumer against `consumer_d` at every off-node point; and each against the tight
     reference, as Part 4 scored it;
   - **Q3:** at every declared point, the two pieces' $T$ and $T'$ at $u$, and $B_j$ against the un-re-matched
     constant carried across (`Rep`'s `B_equiv`).
- **The bars,** fixed in `rules.md` before the run: production against the harness, $10^{-9}$ of the envelope for
  $T$ and of ${\rm env}\,\omega$ for $T'$, in both Q1 and Q2. **Basis:** the consumer is linear in the phase and
  the amplitude, and prompt 21 held the adapter to $10^{-9}$ of the harness in $\alpha$, $p$, $R$ and $d\ln M/dz$
  (its worst $1.25\times10^{-10}$, in $p$). **A reading over its bar is a stop.** Do not loosen a bar after seeing
  the numbers. Differences from $\varphi$'s exact formation (§0.1 item 1) are expected and are far below it;
  report their size.
- **Report beside each worst value** Part 4's own number for the cell, and where in the band it falls (above a
  discontinuity, holding one, below every one), as `p5_readings_part4.txt` reports it.

**The constant-$w$ controls (Q5).** Repeat prompt 16's control fit (EXACT-PHASE-PROTOTYPE §0) on prompt 21's
`ConstWModel` at $w = 1/3, 2/9, 1/5, 1/9$, with production's `TkSourceFunctions.omega` and `.dlnM_dz` as they now
are: fit $c_2$ over $x = 10$–$1000$ as prompt 16 did. The issue is gone if $\lvert c_2\rvert$ is at the solver's
level, against $(1-m^2)/(8m^2)$ before. State the threshold in `rules.md` with its basis (prompt 16's $L_x$,
$\le 1.1\times10^{-7}$, and $K$'s tolerance), before the run.

**$G$ unchanged (Q6).** On a sample fixed in `rules.md` (at least C1's and C2's $k$ on QCD and one LambdaCDM $k$,
with a seeded and a pure-WKB $G$), store $G$ through today's `GkWKBIntegration.compute`/`.store` Ray-free, at the
dispatch SHA (§2.1) and after. Every value identical in `float.hex`. Then the same for `GkSourcePolicyData`'s
`PrimitivePhase` readings at a stated list of points.

**The cost (Q10).** On a stated sample of cells, at least ten per model, spread over $k$, in one process each, best
of three, on the same machine under the same load:
- today's $T$ object (compute and store), then today's `TkSourceFunctions`, at the dispatch SHA;
- the new $T$ object and consumer, with the adapter's cache cleared before each object;
- the same with the sparse stop set of `[21-the-fixed-stop-set-…]`: $t_j$, $t_{\rm top}$ and the side stops only,
  through `build_exact_phase(…, stops=…)`, in a script only. Report the largest change it makes to a stored $T$,
  over the envelope. **Production keeps the fixed stop set.**

**If a run is expected to take more than an hour, stop and ask.** It would then need the run registry. Shard as
prompt 19 did if that helps.

### 2.9 Tests

No Ray, no store beyond `StoreFixtures/`. The new and rewritten tests together run in under 90 s on the laptop.

**The stand-ins:**
- prompt 21's `ConstWModel`, at $w = 1/3$ and at $w \ne 1/3$, with its exact Bessel solution for $T$;
- **a stand-in cosmology whose background is discontinuous at a declared point,** none of which exists today: $w$
  (so $c_s^2$ and $\epsilon$) and $H$ both jump at one point, built on `ConstWModel`'s pattern with
  `_JumpCosmology`'s declaration. Its reference is a tight numerical solve of $T$'s equation, split at the point
  with $T$ and $T'$ continuous (each piece at `rtol` $10^{-13}$ or tighter), or closed forms if you find them.
  State which in its docstring;
- prompt 21's `NullPointCosmology`, for a point where nothing jumps.

**The tests:**
- **Radiation, against zero.** At $w = 1/3$, the stored $T$ against $3(\sin x - x\cos x)/x^3$, below and above the
  junction. This replaces `TestRadiationValue`'s floor; its docstring says why.
- **Constant $w \ne 1/3$, against the exact $T$**, and `TkSourceFunctions.omega` against the exact phase rate: no
  $c_2/x^2$ term (Q5, in miniature).
- **The re-match.** On the jump stand-in: $T$ and $T'$ continuous at the point; $T$ on each side against the
  reference; the consumer across the point against the reference. On the null stand-in: the re-match leaves $B$
  and $\delta$ unchanged to the rounding.
- **$\varphi$ is exact.** On a stand-in with a point, $\Theta$ rebuilt from the stored $\varphi$ and the leading
  term in exact arithmetic equals `exact_leading_phase`'s $\Theta_j$ to within a stated number of ulps of $\varphi$.
- **The segmented `PrimitivePhase`:** a one-segment phase equals today's in `float.hex`; reads at a point need a
  side; a read between segments is refused.
- **`TestBreakPointKnotsBuyWhatTheSamplesResolve`**, rewritten as §2.4 says.
- **The partition (Q7).** On a stand-in with a point inside $T_q$'s oscillatory range: the point is an edge, and no
  phase group spans it. A point outside every oscillatory range is not added.
- **The refusal (Q8).** For each of `MAX_DEPTH`, `STRICT_TEST`, `STEP_CAP` and `RADAU_FAILED`, reached through the
  $T$ task as prompt 21's tests reached them: the exception, its note naming the store id, $k$ and sector, and no
  object stored.
- **The store (Q9).** A round trip through `StoreFixtures.real_store_fixtures`, pieces included, gives a
  `TkSourceFunctions` identical in `float.hex`; a lookup with different adapter settings misses; the golden
  fingerprint test passes at format 7.
- **The break points come from the declaration.** A cosmology that declares nothing gives one piece; changing the
  declaration changes the pieces.

**The tests built on $T$'s $\rho$ path** (§0.1 item 4): rewrite each on the exact phase if what it guards still
exists; remove it if its subject is gone. The log has one line per test: kept, rewritten, or removed, and why.
Nothing is removed without that line.

**Each new test is seen to fail** on a mutation of what it guards, in a scratch copy; the log records the mutation.
At least: the re-match removed; a declared point dropped from the partition's edges; the adapter's settings dropped
from the key; $\varphi$ formed as a float difference; a failed solve's object stored.

**Thresholds:** the measured worst with a stated margin, at least ten times the reference's own error, each with its
basis in a comment.

### 2.10 The suites

All eight roots, run before and after. Every count change is explained in the log, test by test: added, rewritten,
removed. `black --check` is clean on every new and changed file.

---

## 3. What to report

**`docs/handover/T-ON-THE-EXACT-PHASE.md`:**
- **§1, the answers:** Q1–Q10 in order, each opening with a direct answer and its number, traced to an output.
- **§2, what production now does:** the task, the representation, the pieces, the columns and key, the consumer,
  the partition, and what of the $\rho$ path is gone and what stays for prompt 23.
- **§3, Q4:** the end-sample measurement and the rule's verdict.
- **§4, the reproduction:** the worst values per model against the bars, with Part 4's beside them, by location.
- **§5, the controls and $G$.**
- **§6, the cost**, with the sparse stop set beside it.
- **§7:** what prompt 23 inherits (the segmented `PrimitivePhase`, the piece-table pattern, the partition code, the
  helpers), and anything found and not acted on.

**The records:**
- `docs/handover/t-exact-phase/scripts/` and `state/rules.md`;
- `docs/handover/t-exact-phase/out/`, each output naming its script's SHA-256 and the git SHA it ran at;
- `docs/handover/t-exact-phase/issues.md`, holding anything found and not acted on. The orchestrator opens issues on
  the board.

---

## 4. Acceptance

1. The Gate holds, and `state/rules.md` predates every output that reads prompt 19's numbers (mtime and SHA-256 in
   the log).
2. **Q4** was measured before any production change, and the piece table follows its verdict.
3. **The reproduction:** all 100 cells; every reading of Q1 and Q2 within its bar; Q3 reported at every point.
4. **Q5:** $\lvert c_2\rvert$ under its threshold at every $w$, so `[14-the-lg-frequency-…]` closes.
5. **Q6:** $G$'s values and `PrimitivePhase` readings identical in `float.hex`.
6. **$\varphi$** is formed from small terms, and the test of it passes.
7. **No break point, standoff or adapter setting is a literal** in the changed production code.
8. **The three comments of §2.7 are present,** each naming its issue, and every figure in them traces to its source.
9. **The tests:** every new test seen to fail on its mutation; every test of §0.1 item 4 accounted for in the log.
10. **The suites:** every test passing (bar `CLAUDE.md`'s known wall-clock flake in `ComputeTargets`, re-run once
    if it fails), every count change explained. `black --check` clean.
11. **Nothing outside scope changed.** `git diff --stat <dispatch SHA>` lists only the files §2 names, their tests,
    `docs/handover/t-exact-phase/`, `docs/handover/T-ON-THE-EXACT-PHASE.md` and the log. `ComputeTargets/exact_phase.py`
    and `Collocation/` are unchanged.

---

## 5. Stop conditions, the log, the commit

**Stop and ask if:**
- the Gate fails, or the live control does not reproduce Part 4's line;
- a reading of Q1 or Q2 exceeds its bar, or Q5's threshold is not met;
- any $G$ value moves (Q6);
- the adapter or `Collocation` needs a change that is not a shown defect;
- the piece table cannot be written without a change to `datastorekit`;
- anything needs Ray, a store outside `StoreFixtures/` or the lock, or a run is expected to take more than an hour;
- a test threshold cannot be set with the reference's own error ten times below it;
- `phase_residual_integrand` would have to change.

**The log:** `prompts/handover/logs/22-the-transfer-function-on-the-exact-phase.md`, in the form of this campaign's
earlier logs. Every deviation is classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or
`UNINTENDED DRIFT`, including the deferred rehearsal pair (§0). It records:
- the suite counts before and after, and every count change, test by test;
- `rules.md`'s mtime and SHA-256;
- each test's mutation and its failure;
- every figure in the three comments, with its source;
- the worst values of Q1–Q3 and Q10, and Q4's verdict.

**The commit** is the orchestrator's, after review. It holds the code, the tests, the records, the log, the board's
row and item for 22, the closing of `[14-the-lg-frequency-…]`, the moves design §6 makes once the comments are in,
anything `issues.md` opens, and `docs/OPEN_ISSUES.md` to match.
