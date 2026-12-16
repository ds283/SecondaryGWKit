# Prompt 24 — certify the phase repair with rehearsal pairs

**Campaign:** [`README.md`](README.md) · **Board item:** **24**, the last of the phase repair's prompts (README §7
**D8**; [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4) ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-16, after prompt 23 landed (`1f53628bb`) and its follow-ups. The last follow-up removes
`GkSource`'s cycle-count rectifier, on the user's decision of 2026-12-16. Prompt 24 is written after the user saw
prompt 23's result.

**Where it runs:**
- **Part A** runs on the laptop, in a worktree of its own: the comparison tool and the predictions. No Ray and no lock.
- **Part B** runs on the Mac Studio, under the rehearsal lock: four builds and the comparisons. It is dispatched only
  after Part A's commit is pushed, and only inside a window the user gives.

Orchestrated from the laptop ([`orchestrator/prompt-24.md`](orchestrator/prompt-24.md)).

**Changes production:** no. Part A changes `tools/store_value_diff.py` and its tests only. Part B changes nothing in
the tree.

**Commits:** two, each made by the orchestrator after review:
- Part A's code commit: the tool, its tests, `state/predictions.md` and the Part A log section;
- Part B's records commit: the records, the log, the board and `docs/OPEN_ISSUES.md`.

**Closes:** nothing by itself. It certifies prompts 22 and 23 (CLAUDE.md rule 7), which design §4 deferred to here.
If it certifies, the orchestrator records the phase repair as complete on the board. Any issue Part B finds is
opened, and does not block the certificate unless it is a stop (§5).

**Recommended model:** **Opus** for Part A. Part B is mechanical and runs on the Mac Studio, so **Sonnet** suffices
there.

---

## 0. Why this exists

Prompts 22 and 23 changed how production computes $T$ and $G$ on their WKB branches:
- the exact phase, re-matched at declared points;
- per-piece storage;
- the consumers' splines of $\ln$ amplitude;
- $G$'s declared points as partition edges in `QuadSourceIntegral`.

They retired the $\rho$ path, and with it a key column and a solver label. Both prompts were Ray-free. Their records
compare production's own code against prompt 19's references on stand-in and real backgrounds. **Neither built a
store.** CLAUDE.md rule 7 says what a store-level certificate is: a rehearsal pair, one before the change and one
after, compared by physical identity with `tools/store_value_diff.py`. Every value outside the classes the change
is meant to touch must be bit-identical, and the differences inside them are tabulated.

### 0.1 What writing this prompt found

1. **The rehearsal scope never reaches a declared point.** `RunDrivers/quadsource_atol_sweep.py --build --rehearsal`
   builds LambdaCDM only: three $k$ over $10^5$–$10^6$/Mpc, `zend 250`. LambdaCDM declares no break points. So a
   LambdaCDM pair certifies the single-piece path only. It never exercises a re-match, a piece ≥ 1, the consumers'
   behaviour at a point, or a partition edge from $G$.
   - The pieces live on QCD. Prompt 23's real-background cells that re-match are QCD $k$ index 22, $3.6405\times10^6$,
     and above (the 50-point grid $10^5$–$3\times10^8$). Its log found 162 of 165 values on piece 1 at index 22.
   - **So this prompt builds two pairs:** LambdaCDM at the rehearsal scope, and QCD at a scope that crosses its points
     (§2.3). Both are launched through `RunDrivers/scoped_pipeline_run.py`, which has `--models` and `--k-min`,
     `--k-max` and `--k-count`. It is unchanged between the before tree and HEAD (`git diff --stat 261f53eb0 HEAD --
     RunDrivers/` lists neither launcher's code). So both trees run the same driver with the same arguments.
2. **The two trees' schemas differ, so neither tree can read the other's store.** At HEAD:
   - `TkWKBIntegration` and `GkWKBIntegration` key on the `ep_*` columns (`ObjectFactories/exact_phase_key.py`), not
     `rho_gauss_order`;
   - their phase solver is the `IntegrationSolver` row labelled `exact-phase-stepping0`, not the $\rho$ table's;
   - `TkWKBPiece` and `GkWKBPiece` are new tables;
   - `GkWKBValue` and `GkSourceValue` have new columns, and since the rectifier's removal `GkSourceValue` has no
     `raw_theta_div_2pi`.

   `tools/store_value_diff.py` reads both stores with the code it runs under. It tolerates a column the code declares
   and a store lacks (levin-phase-floor 06 §1.5). It refuses anything else, exit 2. Memory and CLAUDE.md agree that no
   reader learns an old schema: **an old store is read at its own SHA.** So the comparison is split:
   - each store is **read at the tree that wrote it** into a canonical reading;
   - the two readings are compared by a reader that needs no factory.

   Both trees pin the same `datastorekit`, `raypoolkit` and `runregistrykit`. `git diff 261f53eb0 HEAD --
   requirements.txt` is empty, so the inventory reading is the same code at both.
3. **The identities differ by design, and the difference cascades.** A WKB integration's identity holds its key
   columns and its solver's reference digest. Every row that names it (`GkSource` through its parents,
   `GkSourcePolicyData`, `QuadSourceIntegral`, …) holds its digest. **Without a declared pairing, every WKB row and
   every descendant is "only in one store",** and nothing is compared. Design §4 asks the tool to "pair rows across a
   replaced identity leaf". This means:
   - a declared, exact substitution on identity leaves;
   - the reference digests recomputed bottom-up from the substituted identities, so the pairing reaches the
     descendants;
   - every substitution reported with the rows it paired.
4. **`QuadSource` reads numerical $T$ only.** `compute_quad_source(model, z_sample, Tq: TkNumericIntegration, Tr:
   TkNumericIntegration)` reads `Tq.values` and `Tr.values`. So the design's prediction is that it is bit-identical.
   Part A confirms this for every class from the code (§1.2), not from this note.
5. **The "before" tree is `261f53eb0`,** prompt 22's parent (`git log -1 d5810a082^`). It holds every production
   change before the phase repair's first value-moving prompt. **R35**, `levin-phase-floor-09-r35-09-20261212T204046`
   (kept on the Mac Studio, fingerprint `1b332ffa…`), was built at `9ac989ae`. Prompts 20 and 21 lie between the two
   trees:
   - prompt 20 moved four Chebyshev primitives out of `AdaptiveLevin/levin_quadrature.py` into `Collocation/`;
   - prompt 21 added the exact-phase adapter, which production does not call before prompt 22.

   Prompt 20's harness found its primitives bit-identical in 32 of 32 runs, but **no store certified prompts 20–21.**
   This prompt builds its own LambdaCDM "before" at `261f53eb0`, and also compares it with R35 (§2.4, B-R35). That
   comparison costs no build, and certifies prompts 20–21 at store level.
6. **What the rectifier's removal moves.** `GkSourceValue.theta_div_2pi` is now the producer's count, and
   `raw_theta_div_2pi` is gone. The before store's `theta_div_2pi` is rectified, and the after store's is not.
   - This is a predicted difference in a class that moves anyway (prompt 23 moved $G$'s WKB values).
   - **G_WKB and every consumer value are unaffected,** because the consumer unwraps φ_G itself and G_WKB depends on
     θ mod 2π. The removal's own record shows the consumer's readings bit-identical before and after on the stand-in.

### 0.2 The questions this prompt must answer

Each record opens with direct numeric answers to these, in order.

- **Q1. Is everything outside the phase repair's classes bit-identical?** This covers the background, the redshift
  rows and source grids, numerical $T$ and numerical $G$ and their values, `QuadSource`, and every other class §1.2
  places outside. The answer is yes or no for each pair, with the count of rows compared per class and the volatile
  kinds excluded (§2.5).
- **Q2. Does every row pair?** Every row of each store must be paired, or be predicted to exist in one store only:
  - the $\rho$ solver row (before only);
  - the `exact-phase-stepping0` row (after only);
  - the piece tables (after only).

  The answer is counts per class, with every unpredicted unpaired row listed.
- **Q3. How far did the WKB classes and their descendants move?** Per class and per column, by model, by $k$ and, in
  the piece-bearing classes, by piece: the count that differ, and the largest $|\Delta|$ and $|\Delta|/|a|$. Each is
  set beside its prediction (§1.3).
- **Q4. On QCD, did the re-match reach the store?** Count the pieces per object and the values per piece in
  `TkWKBPiece`/`GkWKBPiece`, set against the declared points each object's WKB range contains. Count the partition
  regions per `QuadSourceIntegral` row before and after, and say how many of the after rows' extra edges are $G$'s
  declared points.
- **Q5. Did prompts 20–21 move any stored value?** Compare R35 with the LambdaCDM "before". The answer is yes or no
  per class, with the volatile kinds excluded as in levin-phase-floor 09.
- **Q6. What did it cost?** Each build's wall time and each stage's time, before against after, per model. Set them
  beside prompt 23's Q10 estimate: $T$ about 2×, $G$ about 1.3–1.5×, and a first-of-$k$ solve up to 3.6 s.

---

## 1. Part A — on the laptop: the tool and the predictions

### 1.1 Read first

- CLAUDE.md in full, especially rule 7, "The datastore layer…", "Long-running jobs" and "The shared rehearsal lock".
- `tools/store_value_diff.py` and `tools/tests/` for it; `datastorekit.store_inventory`'s public functions
  (`read_inventory`, `read_records`, `reference_digest`, `canonical_json`, `inventory_classes`,
  `inventory_specs`), at the pinned tag.
- `ObjectFactories/exact_phase_key.py`; `ObjectFactories/{Tk,Gk}WKBIntegration.py` at HEAD and at `261f53eb0`
  (`git show 261f53eb0:<path>`); `ObjectFactories/GkSource.py` at both.
- `docs/handover/T-ON-THE-EXACT-PHASE.md` §7 and `docs/handover/G-ON-THE-EXACT-PHASE.md` §7. These list what prompt
  24 inherits.
- levin-phase-floor 09's Part C record: [`docs/levin-phase-floor/09/rehearsal/log.md`](../../docs/levin-phase-floor/09/rehearsal/log.md)
  and `verification.md`. Follow its form, its volatile kinds and its reader runs.

### 1.2 The dependency table

Write `docs/handover/certification/state/dependencies.md` before any code. Give one row per class of the inventory at
each tree: what it is computed from (its compute's inputs, by class), and whether it can move under prompts 22–23 and
the rectifier's removal. Each row cites a file and line at HEAD.
- **Outside:** the class reads nothing the phase repair changed. Its values must be bit-identical (Q1).
- **Inside:** it is a WKB class or reads one, directly or through a descendant.

Name every key column, solver row and table that exists at one tree only.

### 1.3 The predictions, fixed before any build

Write `docs/handover/certification/state/predictions.md`, recording its SHA-256 in the log at the code commit:
- **P1.** Every "outside" class is bit-identical in both pairs, and so is every class in B-R35. The volatile kinds of
  §2.5 are excluded.
- **P2.** The only unpaired rows are those of §0.2 Q2, by count per pair. Derive the counts from the scope where
  possible: one $\rho$ solver row and one exact-phase row per store, and the piece tables' counts from the after
  store.
- **P3.** For each "inside" class and column: the largest move expected, with its source in prompts 22 and 23's
  records. Give separate figures for LambdaCDM, single-piece only, and QCD, pieces included.
  - `GkSourceValue.theta_div_2pi` is predicted to move wherever the rectifier shifted a count or prompt 23 moved
    the producer's count.
  - `raw_theta_div_2pi` is predicted to be a before-only column.

  A move beyond its prediction is reported and explained in Part B. It is a stop only in an "outside" class.
- **P4.** On QCD, every object whose WKB range contains a declared point has one piece more than the points it
  contains. On LambdaCDM every object has one piece.

### 1.4 The tool

Teach `tools/store_value_diff.py` two things. **Everything it does today stays as it is,** including its exit codes
and its two-store mode.
1. **A reading of one store, at its own tree.** `--read STORE --out READING` writes the canonical reading of one
   store: every class's rows by identity, with their values and their value tables' rows. It reads exactly what the
   two-store mode reads today, through the same public inventory functions, and adds nothing that needs this tree's
   factories beyond the inventory's own reading. The file is JSON lines, compressed if large.
   - **It must run at `261f53eb0`.** Show this by copying the HEAD tool file into a worktree at `261f53eb0` and reading
     a store built there with `StoreFixtures/real_store_fixtures`. The tool file then has no import the before tree
     lacks.
   - Record the worktree, the fixture and the reading's SHA-256.
2. **A comparison of two readings, with declared pairings.** `--compare READING_A READING_B [--pair SPEC ...]`
   compares two readings as the two-store mode compares two stores, with the same report and the same `--json`. A
   `--pair` spec declares an exact substitution on identity leaves:
   - a key column present in one reading and not the other, dropped or mapped;
   - a referenced row replaced by another, such as the $\rho$ solver row by the exact-phase row, named by its identity
     in each reading.

   The reference digests are then recomputed bottom-up from the substituted identities, so that the pairing reaches
   every descendant. Rules:
   - **exact substitution only,** never fuzzy matching;
   - a spec that pairs no row is an error;
   - every spec is reported with the classes it touched and the rows it paired;
   - a row whose identity collides after substitution is unmatchable, named, and makes the result not
     value-identical;
   - the digest recomputation uses `datastorekit`'s public `reference_digest` and `canonical_json`. If it cannot be
     done through the public API, **stop and ask**. `datastorekit` is never patched here.
3. **Tests** in `tools/tests/`, Ray-free and through `StoreFixtures/`:
   - `--read` of a fixture store, then `--compare` of two readings of it, is value-identical. Its exit code and report
     equal the two-store mode's.
   - Fixtures that differ by a key column and a solver row pair completely under the right `--pair`. Without it, the
     same rows and all their descendants are reported unpaired.
   - A wrong `--pair` (pairs nothing; makes a collision) is an error or unmatchable as above.
   - A changed value in a descendant is found through the substitution.

   Each test is seen to fail on its mutation.
4. **The `--pair` specs for this prompt** are written into `predictions.md` §P2 as command-line text, from the
   dependency table. Part B uses them verbatim.

### 1.5 Part A's acceptance

1. `dependencies.md` and `predictions.md` exist. `predictions.md`'s SHA-256 is in the log at the code commit.
2. The tool's new modes pass their tests. Each test is seen to fail on its mutation. The two-store mode's tests pass
   unchanged.
3. The `261f53eb0` reading works, and its worktree is recorded.
4. The `tools` root passes and so does every root whose tests import the tool. `black --check` is clean on the
   changed files.
5. `git diff --stat <dispatch SHA>` lists only `tools/store_value_diff.py`, `tools/tests/`,
   `docs/handover/certification/state/` and the log.

**Then stop.** The orchestrator reviews, commits, and puts the Mac Studio window to the user before Part B.

---

## 2. Part B — on the Mac Studio, under the lock

### 2.1 Before anything

- `./venv/bin/python -m runregistrykit list`, and report anything running or stale.
- The lock: `acquire` per CLAUDE.md, purpose naming this prompt. **Exit 3 is a stop.**
- **The window.** The orchestrator's dispatch names the latest time the Mac Studio may be busy. Launch no build whose
  expected end, by the §2.2 estimates, is later than that time. A build is never stopped to make room; the order of
  §2.3 puts the builds with known cost first.
- Two worktrees, each on a detached HEAD: `SecondaryGWKit-cert24-before` at `261f53eb0`, and
  `SecondaryGWKit-cert24-after` at Part A's pushed code commit. Each gets the venv symlink of
  `worktree-venv-symlink`. Both stay clean throughout: `git status --short --ignored` empty but for the symlink.

### 2.2 The cost, known before launch

- **LambdaCDM, before:** R35 took 53.4 min at the same scope (`QuadSourceIntegral` 51 min of it).
- **LambdaCDM, after:** expect 55–70 min. The WKB stages are a small share, and with no declared point the
  partition does not change.
- **QCD:** never built at this scope. The QCD "before" measures it, and the QCD "after" is expected within ~1.5× of
  it. Record both.

### 2.3 The builds, in this order

Every build uses `PYTHONPATH=. ./venv/bin/python RunDrivers/scoped_pipeline_run.py`, registered (`--register`,
`--purpose`, `--campaign handover`, `--prompt 24`), detached per CLAUDE.md "Launch", `--cpus 6`, with `set-pid` at
each launch. Check each launch **once**, then end the turn until it ends. Never poll.

| # | Store | Tree | Scope |
|---|---|---|---|
| L-b | `var/datastores/handover-24-lcdm-before.sqlite` | before | `--models LambdaCDM --k-min 1e5 --k-max 1e6 --k-count 3`, `-- --zend 250` and the rest of R35's `main.py` arguments |
| L-a | `var/datastores/handover-24-lcdm-after.sqlite` | after | the same arguments |
| Q-b | `var/datastores/handover-24-qcd-before.sqlite` | before | `--models QCD_Cosmology --k-min 3.6405e6 --k-max 3e8 --k-count 3`, the same `main.py` arguments |
| Q-a | `var/datastores/handover-24-qcd-after.sqlite` | after | the same arguments |

- **R35's `main.py` arguments** are those `quadsource_atol_sweep.py --build --rehearsal` passes: its manifest in
  `docs/levin-phase-floor/09/rehearsal/runs/` and `build_main_argv`. Reproduce them exactly, and record both
  argument lists and their diff.
  - **If L-b's scope cannot be made identical to R35's through `scoped_pipeline_run.py`,** build L-b and L-a with
    `quadsource_atol_sweep.py --build --rehearsal` instead. It too is unchanged between the trees. Say which was
    used.
- **The QCD scope** is three $k$: index 22 of prompt 23's grid, a middle value, and $3\times10^8$. Before launching
  Q-b, check Ray-free at the after tree that each $k$'s $T$ and $G$ WKB ranges contain at least one of QCD's
  declared points. Record the check. If one does not, choose the nearest $k$ that does, and say so.
- The pair order (L-b, L-a, then Q-b, Q-a) means the LambdaCDM certificate exists even if the window ends before the
  QCD pair.

### 2.4 The readings and comparisons

After each pair, run these, each at the tree its store was written by:
- `--read` of each store, with outputs under `var/handover-24/readings/`;
- `--compare` of the two readings, with `predictions.md`'s `--pair` specs, giving text and `--json`;
- **B-R35:** `--compare` of R35's reading (read at `9ac989ae`, in a worktree of its own) against L-b's, with no
  `--pair`. This answers Q5.

Then:
- the fingerprint of each after store, by `runregistrykit store fingerprint`, set against `FINGERPRINT_FORMAT` 8's
  classes;
- **the readers** on each after store, as levin-phase-floor 09 ran them on R35: `extract_GkSource_data.py`,
  `extract_QuadSourceIntegral_data.py` and the rest of its list. Each exits 0, and the store is byte-identical before
  and after them.
- Q4's counts from the after stores' piece tables and `QuadSourceIntegral` metadata;
- Q6 from each run's `status.json` and stage timings.

### 2.5 The volatile kinds

These are levin-phase-floor 08/09's: timing, the job-name label and `parents_digest`. `rho_reuse` exists in the
before stores only, and so falls under P2. Any other kind of difference in an "outside" class is a P1 failure.

### 2.6 Release

Once every reader is done and `ray-processes` lists nothing, `release` the lock, each as its own shell command.
Then `runregistrykit list` again. Keep the four stores on the Mac Studio and list them in
`KEPT_ON_MAC_STUDIO.txt` with SHA-256 and size, as R35's record does.

---

## 3. What to report

**`docs/handover/CERTIFICATION.md`:**
- **§1, the answers:** Q1–Q6, each opening with its direct answer and numbers, traced to an output.
- **§2, the predictions against the outcome:** P1–P4, one line each, with held or failed.
- **§3, the tables of Q3:** per pair, per class and column.
- **§4, QCD's pieces and partitions (Q4).**
- **§5, prompts 20–21 (Q5).**
- **§6, the cost (Q6).**
- **§7, what the certificate covers and does not.** For example, it does not cover the production scope's
  `zend 0.1`, or $k$ outside the two scopes.

**The records:** `docs/handover/certification/`:
- `state/` (Part A's two files);
- `scripts/`, byte-identical to what ran, and added to CLAUDE.md's black paragraph by the orchestrator;
- `out/`, with each output naming its provenance (tree, store, reading SHA-256);
- `runs/`, holding each run's manifest, status and logs;
- `issues.md`.

Readings and JSON reports over 2 MB stay on the Mac Studio, listed in `KEPT_ON_MAC_STUDIO.txt`.

---

## 4. Acceptance

1. Part A's acceptance (§1.5), at its commit.
2. The lock was acquired, `set-pid` given at each launch, and released after the readers, each step in the log with
   its time.
3. **P1 holds in every comparison made,** B-R35 included.
4. **P2 holds:** no unpredicted unpaired row.
5. Every P3 move within its prediction, or explained.
6. **P4 holds** on QCD.
7. Every reader exits 0, and each store is byte-identical before and after.
8. Both worktrees stayed clean, and no store but the four new ones was written. R35 is read-only, checked by its
   hashes against its `KEPT` list.
9. The registry lists every run `done` and nothing `running`.

---

## 5. Stop conditions, the log, the commits

**Stop and ask if:**
- the lock is held (exit 3), or a build would end after the window;
- **any "outside" class differs** in any comparison, B-R35 included;
- an unpredicted unpaired row appears;
- the digest recomputation needs anything but `datastorekit`'s public API;
- a build fails, or QCD's scope cannot reach a declared point at any $k$ in $3.6\times10^6$–$3\times10^8$;
- a reader fails or changes a store.

A P3 move beyond its prediction is not a stop. It is reported with its location and explained.

**The log:** `prompts/handover/logs/24-certify-the-phase-repair.md`, with Part A's section written before the code
commit and Part B's after. Every deviation is classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or
`UNINTENDED DRIFT`. It records:
- `predictions.md`'s SHA-256;
- each test's mutation and failure;
- the suite counts;
- the two trees' SHAs and the worktrees;
- every launch's argv and pid;
- the lock's steps;
- every comparison's exit code;
- the window and when each build ended.

**The commits** are the orchestrator's, after review, as the header says. The records commit holds:
- the board's row and item for 24;
- the phase repair's completion line;
- anything `issues.md` opens;
- `docs/OPEN_ISSUES.md` to match.
