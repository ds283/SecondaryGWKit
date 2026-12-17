# Log 24 — Certify the phase repair with rehearsal pairs

**Prompt:** `prompts/handover/24-certify-the-phase-repair.md`, read at the dispatch SHA `b99d38bdb`.

# Part A — on the laptop: the tool and the predictions

**Commit:** none (dispatch rule). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent.
**Date:** 2026-12-16, about 14:35–15:20 UTC. Context was compacted once, while the dependency table's citations were
being gathered.
**Result:** COMPLETE WITH DEVIATIONS, no stop. Part B was not started: no Ray, no lock, no builds, no Mac Studio.

**The trees and worktrees:**
- **The worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-handover-24`, on `handover-24-cert`, at `b99d38bdb`
  (`b99d38bdbd314cb4942ab5b7665e2ed7e1d29c5f`), the same at the start and the end. The venv is the main checkout's,
  symlinked.
- **The before tree:** `261f53eb0` (`261f53eb055f7de9eb634d23b166d534bc975eaf`), prompt 22's parent.
  - It was read in a detached worktree at `/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-24-scratch/before-261f53eb0`,
    with the venv symlinked: once for the code reading, once for the `--read` check (§3 below).
  - It was removed with `git worktree remove` at the end. `git worktree list` then shows only the main checkout,
    `-handover-14` and `-handover-24`.
- **Both trees** pin `datastorekit` v0.5.0, `raypoolkit` v0.3.0 and `runregistrykit[stores]` v0.2.0, and so does
  `9ac989ae`, R35's tree, an ancestor of `261f53eb0`.
- **Not touched:**
  - `IMPLEMENTATION_STATE.md`, `docs/OPEN_ISSUES.md` and the orchestrator files;
  - every production module;
  - the main checkout's tracked files;
  - `../SecondaryGWKit-handover-14`.

## Recorded before code, and before the tool's final edit

| file | written | last modified (UTC) | SHA-256 |
|---|---|---|---|
| `docs/handover/certification/state/dependencies.md` | first, before any code | 15:02:20 (deviation 8) | `6f92b54e02ddfd6bf967de88460d73077c55039c2b6f89eed2b0432e8f72367e` |
| `docs/handover/certification/state/predictions.md` | before the tool's final edit | **15:07:08** | **`b3e2e8c9fa77ea57f41f276bbd371e694cd8bdfa450bc264ede32e53a7fed242`** |
| `tools/store_value_diff.py`, final | — | 15:07:33 (the docstring), 15:13:50 (deviation 10) | `f3d8276b2f53888d2e9cd223b68070e38500933bef914e028f821bf3e083037b` |
| `tools/tests/test_store_value_diff_readings.py` | — | 14:59:42 | `d3042cd557acdc0f3b387e715a00ed123410a6f693fa6f5b265450ba416d6345` |

`predictions.md` is 17,405 bytes. Its last change, two citation line numbers, was at 15:07:08, before the tool's final
edits.

## What shipped

**`tools/store_value_diff.py`.** Everything it did is unchanged: the two-store mode, its report and `--json`, and
exit codes 0/1/2. The 65 tests the `tools` root held at `b99d38bdb` pass unchanged. Two modes are added:

```
python -m tools.store_value_diff --read STORE.sqlite --out READING          # .gz: gzip
python -m tools.store_value_diff --compare READING_A READING_B [--pair SPEC ...] [--json] [--classes ...] [--max-rows N]
```

### `--read`

`--read` writes a canonical JSON-lines reading of what the two-store mode reads.

**The format.**
- **A header**, naming the format, version, store, class order, `not_compared` and `absent_columns`.
- **Per class:**
  - a class line: replicated, tagged, parents, parent sets with their member classes, each leaf's kind, compared
    columns, unmatched messages, unresolvable columns, and value tables;
  - record lines: digest, key in the spec's field order, and tags;
  - member lines: each parent set's resolved members;
  - row lines: compared values by the record's digest;
  - value lines: the parent's digest, the named rows' digests, the ordinals, and the values.

**Encoding and properties.**
- **Values** are encoded losslessly: a float as `float.hex`, a string as `["s", …]`, a reference as
  `["r", class, digest]`, and int, bool and None natively. Any other type is refused.
- **It is canonical:** sorted lines, no serials, and gzip with `mtime=0` and no name.
- **It refuses to overwrite** an existing output.
- **It imports nothing the before tree lacks.** It runs at `261f53eb0` (§3).

### `--compare`

`--compare` loads two readings and gives the two-store mode's report through the same code. `compare_stores` was
split into a reader and `_compare_reads`, and both modes use the latter. A class or value table held by one reading
only is reported (`class_only_in`, `table_only_in`), and its rows as in one reading only.

### `--pair KIND:CLASS:A_LEAVES->B_LEAVES`

The grammar is in the module docstring.

**The two kinds of spec.**
- **`key`** replaces key leaves that one reading has and the other has not. Either side may be empty.
- **`row`** redirects every reference to A's one row with those leaves onto B's one row.

**How a substitution is made.**
- **Bottom-up.** Every digest is recomputed bottom-up in A's class order through `reference_digest` and
  `canonical_json`. This covers key parents, polymorphic parents, parent-set members (re-sorted, set digest
  recomputed), non-key reference columns, and value rows' named rows and parents.
- **A self-check first.** Both readings' digests are recomputed with no substitution, and must equal the stored ones.

**What is refused, and what is reported.**
- **Refused, exit 2:** a spec that pairs no row; a row spec that does not select exactly one row on each side; a
  column that is not a leaf where the spec says; a key spec on a column both readings have.
- **Collisions** are named in `pairings`, make the rows unmatchable, and make the result not value-identical.
- **The report:** every spec, with the classes it touched and the rows and value rows it paired, in the text and in
  `--json` (`pairings`).

### The specs (predictions.md §P2, verbatim)

```
--pair 'key:TkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'key:GkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'row:IntegrationSolver:label=wkb-primitive,stepping=4->label=exact-phase,stepping=0'
```

### The predictions, in one line each

- **P1.** Every outside class is bit-identical in L and Q, and every class is in B-R35, volatile kinds excluded.
  `QuadSource` is outside: it reads numerical $T$ only, though G record §7 lists it among the movers.
- **P2.** The only unpaired rows per pair are:
  - `IntegrationSolver`, one in each store (`wkb-primitive`/4 and `exact-phase`/0);
  - every `TkWKBPiece` and `GkWKBPiece` row, after only. On L, 3 and 3,477 if the scope reproduces R35's.
- **P3.**
  - Closed-form, numerical and parent-derived columns: 0.
  - Phase columns: by $\epsilon_\theta$. LambdaCDM $T$ $1.3\times10^{-4}$ rad, $G$ $1.3\times10^{-8}$; QCD $T$
    $9.9\times10^{-3}$, $G$ $1.4\times10^{-3}$.
  - Amplitudes: by $\epsilon_M$, from prompt 19 §7.3.
  - `theta_div_2pi` and `theta_residual`: on a piece $\ge1$ by whole cycles, unbounded.
  - `GkSourceValue.theta_div_2pi` moves where the rectifier or the producer moved the count.
  - `raw_theta_div_2pi` is before only.
  - `QuadSourceIntegral.numeric_quad` is 0; `WKB_Levin` and `total` by $\max(\text{repair}, \text{tolerance})$.
- **P4.** On LambdaCDM every object has one piece. On QCD an object has $1+n$, $n$ the declared points strictly
  inside its WKB range. On QCD only, the new partition edges are the declared points inside a factor's oscillatory
  range.

## The tests and their mutations

**The new module.** `tools/tests/test_store_value_diff_readings.py` holds 7 tests, Ray-free, on `StoreFixtures`
full stores.
- **The before-like store** is HEAD's full store with these changes:
  - the `ep_*` columns and their indexes are dropped;
  - `rho_gauss_order INTEGER NOT NULL DEFAULT 4` is added and indexed;
  - there are no piece tables;
  - the WKB rows name a new solver row, `wkb-primitive`/4.
- It is read with wrapped factories: the WKB `register()` and `inventory_spec()` with `rho_gauss_order` as the leaf,
  no `extra_values`, and no piece factories.
- **The after store** is the full store with its WKB rows on `exact-phase`/0.

**The tests:**
- **(r1) `test_r1_read_then_compare_is_the_two_store_mode`:**
  - `--read` then `--compare` gives the two-store mode's exit code and printed report, text, `--json` and
    `--max-rows 1`, on identical stores (exit 0) and on stores one ulp apart (exit 1). The Python reports are equal.
  - Re-reading gives the same bytes. Two equal stores differ only in the header. An existing output is refused,
    exit 2.
- **(r2a) `test_r2_before_and_after_pair_under_the_specs`:**
  - Under the three specs, exit 1. Every class is identical but `IntegrationSolver`, which has one row only in A and
    one only in B.
  - Every WKB row pairs, with 0 differing and no column present in one side only. The piece tables are reported
    only in B.
  - Each spec's report holds: records substituted 3 and 2; the T spec reaches `QuadSourceIntegral`, the G spec
    `GkSource` (6 of 6 value rows), `GkSourcePolicyData` and `QuadSourceIntegral`; the solver spec pairs 3 + 2 WKB rows.
- **(r2b) `test_r2_without_the_specs_the_wkb_rows_and_descendants_are_unpaired`:** with no spec, every row of
  `TkWKBIntegration`, `GkWKBIntegration`, `GkSource`, `GkSourcePolicyData` and `QuadSourceIntegral` is only in one
  reading, and no value row of theirs is compared.
- **(r2c) `test_r2_the_key_specs_alone_leave_the_solver_references`:** with the key specs only, the WKB rows pair but
  differ, in their solver columns only.
- **(r3a) `test_r3_a_spec_that_pairs_nothing_is_an_error`:** each of these is exit 2 with an empty stdout:
  - `rho_gauss_order=5` (pairs no row);
  - a row spec naming no row ("0 records");
  - a column that is not a leaf in A;
  - an unparsable value;
  - an unknown class;
  - a malformed spec.
- **(r3b) `test_r3_a_collision_is_unmatchable_and_named`:** two `TkWKBIntegration` rows differ only by
  `rho_gauss_order` (4 and 5), with equal tags, and two specs map both to the same `ep_*`. The collision is named in
  `pairings`, the rows are unmatchable ("share identity", "share one identity"), and the result is exit 1 and
  NOT value-identical.
- **(r4) `test_r4_a_changed_descendant_is_found_through_the_substitution`:** the after store has a
  `QuadSourceIntegral.total` one ulp higher and a `GkSourceValue.theta_div_2pi` changed. Both are found as 1 differing
  row, in that column only, under B's identity (`Tq_WKB` keyed on `ep_*`).

**Each mutation** was applied to the final tool by
`/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-24-scratch/mutations/mutate.py`, and the module was run.
Logs are under the same directory as `M*.log`. The tool was restored from `store_value_diff.py.orig` after each, and
its SHA-256 was checked equal to the final one.

| mutation | what it does | tests that fail, with the failure |
|---|---|---|
| M1-lossy-float | a float is written as `float.hex(float(f"{x:.15g}"))` | r1 (`(0, …) != (1, …)`: the ulp is lost); r4 (`True is not false`) |
| M2-gzip-mtime | gzip `mtime=None` | r1 (re-read bytes differ in the gzip header) |
| M3-identity-without-leaves | a loaded record's identity ignores its leaves | r1, r2a, r2b (`version` rows "share one identity") |
| M4-no-parent-set-recompute | a parent set keeps its old digest | r2a (`GkSource` rows only in A); r4 (`0 != 1`) |
| M5-no-row-redirect | a row spec does not redirect references | r2a, r3b (exit 2, "pairs no row"); r4 (`ValueError`) |
| M6-no-pairs-nothing-check | no error for a spec pairing nothing | r3a (`1 != 2` for `rho_gauss_order=5`) |
| M7-no-collision-check | collisions not detected | r3b (`[] != ['TkWKBIntegration']`) |
| M8-key-columns-kept | a key spec's columns stay compared | r2a (`['rho_gauss_order'] != []`) |
| M9-references-dropped-with-key-columns | the solver columns are dropped from the compared columns with the key columns | r2c (`0 != 3`); r2a, r3b, r4 (the solver spec pairs nothing) |
| M10-value-row-parent-not-mapped | a value row keeps its old parent identity | r2a (`GkSource` value rows unpaired); r4 (`0 != 1`) |

Every one of the 7 tests fails under at least one mutation.

## §1.4 item 1: the tool at `261f53eb0`

**The script:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-24-scratch/read_at_261f53eb0.sh`. Its last
run's output is `read_at_261f53eb0.out`, beside it. It is repeatable from the main checkout:
```
sh var/handover-24-scratch/read_at_261f53eb0.sh /Users/ds283/Documents/Code/SecondaryGWKit-handover-24/tools/store_value_diff.py
```

**What it does:**
1. It makes the detached worktree `var/handover-24-scratch/before-261f53eb0` at `261f53eb0` and symlinks the venv.
2. It copies the HEAD tool file over the worktree's own (SHA-256 `f3d8276b…`).
3. It builds **that tree's `StoreFixtures.real_store_fixtures.build_full_store`**, with its default rows: `rho_gauss_order`
   10, no piece tables. The fixture is built twice, at `var/handover-24-scratch/before-fixture/{a,b}/full-store.sqlite`.
4. It runs `PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --read …` in the worktree.
5. It compares the two readings with `--compare`, and the two stores with the two-store mode, both at `261f53eb0`.
6. It restores the worktree's tool file and runs `git worktree remove`.

**Results:**
- **Both reads succeeded.** Each reading holds 21 classes, 55 records, 55 rows, 38 value rows and 2 member lines.
- **The reading:**
  `/Users/ds283/Documents/Code/SecondaryGWKit/var/handover-24-scratch/readings/before-261f53eb0-full-store.jsonl.gz`,
  SHA-256 **`d88a37ec60a7327fad39fa6b01ac6230250dda59339725ffd634fe2e0c3c6752`**. The same bytes came from two
  separate runs, each with the fixture rebuilt.
- **The second build's reading** has SHA-256 `7d3bbe5c…`. It differs only in the header's store path.
- **At `261f53eb0`, `--compare` of the two readings gave exit 0,** and so did the two-store mode on the two stores.
  The two JSON reports are byte-identical (both `8551cad9…`), and value-identical in 21 classes.
- **The worktree was removed** ("0 left").

**The same reading across the trees.** The before-fixture reading was compared with a HEAD full-store reading
(`readings/head-b99d38bdb-full-store.jsonl.gz`, `0f53a604…`). The HEAD reading was built from a scratchpad store
whose path its header still names. The comparison used `key:{Tk,Gk}WKBIntegration:rho_gauss_order=10->…ep_*…`, and
gave exit 1. Output: `readings/cross-tree-compare-before-fixture-vs-head-fixture.txt`, `ea91a5de…`.
- Every class but three is value-identical.
- **`TkWKBIntegration` and `GkWKBIntegration`:** every row pairs, with 0 differing. Only the piece tables, in B only,
  and the new columns, in B only, differ.
- **`GkSource`:** every row and value row pairs. `raw_theta_div_2pi` is in A only, and `amplitude`, `omega` and
  `piece_index` are in B only.
- **The specs paired** 12 and 20 rows.

## The suites

The only test root that imports `tools.store_value_diff` is `tools/tests` (grep over all eight roots).
- `PYTHONPATH=. ./venv/bin/python -m unittest discover -s tools/tests -t .`: **72 tests OK**, against 65 at
  `b99d38bdb`, plus the 7 new ones.
- `./venv/bin/python -m black --check tools/store_value_diff.py tools/tests/test_store_value_diff_readings.py`: 2
  files would be left unchanged.

## `git diff --stat b99d38bdb`, and the untracked files

```
 tools/store_value_diff.py | 1110 ++++++++++++++++++++++++++++++++++++++++++++-
 1 file changed, 1097 insertions(+), 13 deletions(-)

git status --short --untracked-files=all:
 M tools/store_value_diff.py
?? docs/handover/certification/state/dependencies.md
?? docs/handover/certification/state/predictions.md
?? prompts/handover/logs/24-certify-the-phase-repair.md
?? tools/tests/test_store_value_diff_readings.py
```

## Deviations from the prompt

1. **P3's move sizes come from prompt 19's record, not from prompts 22 and 23's.** `STRUCTURALLY REQUIRED`.
   - Prompts 22 and 23 compared new production against `Rep`, never against the old production's stored values. So
     their records hold no old-to-new figure.
   - The repair's size is prompt 19's `HYBRID-BREAKPOINTS.md` §7.3, lines 433–441, which 22 and 23 inherit.
   - Every other P3 statement cites 22's or 23's records, or `eba7455b6`. Among them: which columns move, what they
     hold, the pieces, the rectifier counts, and $T$ unchanged under 23.
2. **The parent-set digest is recomputed by the layer's own rule.** `IMPLEMENTATION CHOICE`.
   - The rule: the members sorted with None as "", and `reference_digest({"fields", "members"}, (), False)`. That
     equals the digest `read_records` takes for an untagged mapping.
   - It uses only the public `reference_digest` and `canonical_json`. The rule itself is reproduced from the layer's
     documented behaviour, and is not called.
   - **The guard:** every reading's digests are recomputed with no substitution and must equal the stored ones, or
     nothing is compared. Mutation M4 shows a test sees it.
   - **Flagged for the orchestrator** against the stop "the digest recomputation needs anything but `datastorekit`'s
     public API". In my reading this is not that stop: no private function or attribute is used.
3. **The report's new keys.** `IMPLEMENTATION CHOICE`. `class_only_in` and `table_only_in` appear only in
   `--compare`, and only when one reading lacks the class or table. `pairings` appears only with `--pair`. With
   neither, the readings' report is key for key the two-store mode's (r1).
4. **`read_store` gained fields.** `IMPLEMENTATION CHOICE`. They are additive: `order`, `tagged`, `parent_sets`,
   `members` and `leaf_kinds`. `compare_stores` was split into a reader and `_compare_reads`. The 65 earlier tests
   pass unchanged.
5. **A key spec's columns leave the compared columns on both sides.** `IMPLEMENTATION CHOICE`. They are compared
   through the substituted identity, so `rho_gauss_order` and the `ep_*` columns are not reported as columns in one
   store only (M8).
6. **A reading is never overwritten:** an existing `--out` is exit 2. `IMPLEMENTATION CHOICE`.
7. **The tests' "before" store is built from HEAD's full store by SQL and read with wrapped factories.**
   `IMPLEMENTATION CHOICE`. The tests must run at HEAD, Ray-free. A genuine `261f53eb0` reading was paired across the
   trees separately (§3 above).
8. **`dependencies.md` was corrected after code began.** `UNINTENDED DRIFT`.
   - One citation, `main.py:4303`–`4307` → `4304`–`4308`, was fixed by `sed -i` at 15:02:20, after the tool's code
     and tests existed. That is why its birth and mtime are 15:02:20.
   - Its content was otherwise written before any code.
   - `predictions.md` had two citation corrections, both before the tool's final edit.
9. **The solver label in the spec.** `STRUCTURALLY REQUIRED`. The prompt names the after solver
   `exact-phase-stepping0`, but the stored row is `label` `exact-phase` with `stepping` 0
   (`ComputeTargets/exact_phase_solver.py:18`–`25`; `main.py:4304`–`4308`). The spec names the stored leaves.
10. **`OSError` is caught only in the new modes.** `IMPLEMENTATION CHOICE`. In `--read` and `--compare` it is exit 2.
    The two-store mode lets it propagate, as before.
11. **The main repository's shared `.git/info/exclude` was touched.** `UNINTENDED DRIFT`, reverted. While the before
    worktree was set up, a `venv` line was appended to it and removed at once. The file ends as it began.

## Observations not acted on

- **Refusal messages print a doubled prefix,** "store_value_diff: store_value_diff: …". `main` prefixes every error,
  and the tool's own `ValueError`s already carry the prefix. This is the existing pattern (`b99d38bdb`'s unknown-class
  error does the same), and it was followed rather than changed.
- **The column-presence wording** says "the other store's files do not hold it" also when comparing readings.
- **The reading's size at R35's scale** is an estimate, not measured. `GkSource`'s member lines are about 291 sets
  × about 1,159 members × 3 digests, tens of MB uncompressed, and the value lines are about 360k. Writing builds the
  whole reading in memory, a few hundred MB. Use `.gz`.
- **G record §7 (lines 340–344) lists `QuadSource`** among the classes that move. The code says it is outside
  (`ComputeTargets/QuadSource.py:120`–`121`), so predictions.md P1 predicts it bit-identical and says so.
- **`numeric_quad` on QCD** is predicted 0. One mechanism could move it by quad's own tolerance in a row that gains an
  edge: `total_log_width` is a sum of floats (`ComputeTargets/QuadSourceIntegral.py:854`). It is recorded in P3.

## State handed to Part B

- The specs are in `predictions.md` §P2, as one command-line fragment.
- **R35 is to be read at `9ac989ae`:** the HEAD tool file copied into a worktree there, as the `261f53eb0` check did.
  Same pins, and `9ac989ae` is an ancestor of `261f53eb0`.
- **Uncommitted in the worktree:** `tools/store_value_diff.py`, `tools/tests/test_store_value_diff_readings.py`,
  `docs/handover/certification/state/{dependencies,predictions}.md` and this log.

## Orchestrator review (2026-12-16)

Six of six checks passed. The orchestrator's own files are under the main checkout's
`var/handover-24-scratch/review/`. What the orchestrator did itself, beyond reading:
- **`dependencies.md` against the code.** Checked at `b99d38bdb` and `261f53eb0`:
  - three outside classes, `QuadSource`, `TkNumericIntegration` and `GkNumericIntegration`;
  - three inside classes, `TkWKBIntegration`, `GkWKBIntegration` and `GkSource`, with `GkSourcePolicyData`'s and
    `QuadSourceIntegral`'s entry points.

  The findings:
  - `QuadSource` reads numerical $T$ only (`compute_quad_source`'s signature and `:120`–`121`), and neither of its
    files changes between the trees.
  - The source grid's functions in `source_grid_density.py` are AST-equal, docstrings aside, to
    `261f53eb0:ComputeTargets/phase_residual.py`'s, every definition of the module.
  - `main.py`'s only non-comment changes are that import and the phase solver.
  - **One correction made:** the table called `ComputeTargets/GkNumericIntegration.py` "unchanged". It changes in
    one comment, as `TkNumericIntegration.py` does. Its row and the "comments only" list now say so. The verdict,
    outside, stands.
- **`predictions.md` predates the tool's last edit:** 15:07:08 against 15:13:50. Its SHA-256 equals the log's.
  - P3's figures trace to `HYBRID-BREAKPOINTS.md` lines 437–441. Its rectifier counts trace to log 23 lines
    384–388, and $T$ unchanged under 23 to the G record lines 79–83.
  - Deviation 1 is accepted as `STRUCTURALLY REQUIRED`. Old-to-new is old-to-`Rep` (prompt 19) plus `Rep`-to-new,
    and prompts 22 and 23 bound the second at $\le 7.6\times10^{-13}$.
- **The tool at `261f53eb0`.**
  - The run: a fresh detached worktree at `261f53eb0` (in the session scratchpad, since removed), with the HEAD tool
    copied in and that tree's `build_full_store` defaults.
  - The first reading differed from the log's only in the header's `store` path. Rebuilt at the log's fixture path,
    the reading's SHA-256 is `d88a37ec60a7327fad39fa6b01ac6230250dda59339725ffd634fe2e0c3c6752`, equal to the log's
    (`before-261f53eb0-full-store.orchestrator.jsonl.gz`).
- **The pairing,** built independently of the tests, as two trees each reading its own store:
  - **Tree A** is the worktree.
  - **Tree B** is `b99d38bdb` with the key column `ep_top_efolds` renamed `ep_top_count`
    (`treeB-exact_phase_key.patch`).
  - Both stores are the full fixture with the WKB rows pointed at a solver row of their own: `exact-phase`/0 in A,
    `wkb-alt`/7 in B (`build_pair.py`).

  The results (`pairing/`):
  - With `--pair 'key:…:ep_top_efolds=2->ep_top_count=2'` on both WKB classes and the row spec, every row and
    every value row pairs and is identical. The only rows left are the two solver rows, one in each reading
    (exit 1). The 3 + 2 WKB rows are substituted, and 16 rows paired by the key spec.
  - Without `--pair`, every WKB row, piece and value is unpaired, and so is every row of `GkSource`,
    `GkSourceValue`, `GkSourcePolicyData` and `QuadSourceIntegral`.
  - A one-ulp change planted in `QuadSourceIntegral.total` in B is found under the substituted identity:
    $|\Delta| = 2.22\times10^{-16}$.
- **Mutations**, written by the orchestrator, not taken from `mutate.py`:
  - **M4′:** parent-set members are not mapped. It fails r2 and r4.
  - **M7′:** the collision check is disabled. It fails r3b.
  - Afterwards the tool's SHA-256 is back to `f3d8276b…`, and the module passes.
- **Scope and suites.**
  - `git diff --stat b99d38bdb` lists the tool only. The untracked files are the new test, the two state files
    and this log.
  - Only `tools/tests` imports the tool. That root ran **72 tests, OK**.
  - `black --check` is clean on both Python files.
- **Deviation 2, the parent-set digest,** is accepted as not the "public API" stop:
  - only `reference_digest` is called;
  - the reproduced sort rule is guarded by the no-substitution recompute, which must equal every stored digest
    before anything is compared.

  It is put to the user with Part A's result.

---

# Part B — on the Mac Studio, under the lock

**Commit:** none on the Mac Studio (dispatch rule). The orchestrator copied `var/handover-24/` back and made the
records commit after its review, below. This section is the session's draft, `LOG_PART_B_DRAFT.md`, as it wrote it,
but for this line, the heading and the link paths.
**Model:** Claude Sonnet 5.5, in a Claude Code session on the Mac Studio (mps026298), dispatched by the orchestrator.
**Dates:** 2026-12-16 18:09 UTC to 2026-12-17 19:15 UTC.
**Result:** COMPLETE WITH DEVIATIONS, no stop. P1, P2 and P4 held; P3 held with exceedances in inside classes
(`CERTIFICATION.md` §2). Q1–Q6 answered.

## The trees and worktrees

Each a detached worktree of the main checkout, with the venv symlinked; the main checkout was at `3329c5da7` and clean
throughout, and no git command that writes to it was run but `git worktree add` and `git worktree remove`.
- before: `/Users/ds283/Documents/Code/SecondaryGWKit-cert24-before` at `261f53eb055f7de9eb634d23b166d534bc975eaf`;
- after: `…-cert24-after` at `3329c5da7a8a9357522208b588445d3d9aa7e7c6`;
- r35: `…-cert24-r35` at `9ac989aeda4b5c8a828d21896ce409a8fc6a4c99`.

To read at `before` and `r35`, the after tree's `tools/store_value_diff.py` (SHA-256 `f3d8276b…`) was copied over each
worktree's own and restored with `git checkout --` before removal. `git status --short --ignored` showed only
`venv` in each worktree at the end, and after the restoration. All three worktrees were removed.

## The window

The user said the Mac Studio "won't be busy now" and gave no end time. The window was treated as open. **Estimates
against actuals** (§2.2; end = last heartbeat of the run, exit = the waiter's release):

| build | estimate | launched (UTC) | ended | wall |
|---|---|---|---|---|
| L-b | 53.4 min (R35) | 16 Dec 18:13:02 | 19:08:38 (exit seen 19:09:38) | 55 m 35 s |
| L-a | 55–70 min | 19:09:51 | 19:44:01 (19:44:24) | 34 m 9 s |
| Q-b | "never built"; unknown | 19:44:40 | 17 Dec 12:25:58 (12:26:45) | 16 h 41 m 18 s |
| Q-a | within ~1.5× of Q-b | 17 Dec 12:26:54 | 17:58:06 (17:58:35) | 5 h 31 m 11 s |
| R35 rebuild (fifth, approved) | 53.4 min | 17:58:55 | 18:52:59 (18:53:30) | 54 m 2 s |

## The lock's steps (all exit 0; each its own shell command, output by `>>`)

| step | time (UTC) |
|---|---|
| status / ray-processes (look) | 16 Dec 18:07 |
| acquire (purpose: handover prompt 24 Part B, four builds and readers) | 16 Dec 18:12:50 |
| set-pid 7555 (L-b) | 18:13:30 |
| set-pid 19730 (L-a) | 19:10:20 |
| set-pid 26423 (Q-b) | 19:45:10 |
| set-pid 15842 (Q-a) | 17 Dec 12:27:23 |
| set-pid 52701 (R35 rebuild) | 17:59:26 |
| `ray-processes`: none listed | 19:12 |
| release | 19:12:39 |
| status after: free; ray processes none | just after 19:12:39 |

The lock was held for the five builds, the readings, the comparisons and the readers (09's precedent: no per-reader
`set-pid`). `runregistrykit list` at the end: 150 runs, all finished, none running; the five new runs are `done`, exit 0.

## Every launch's argv and pid

[`certification/out/argv_comparison.txt`](../../../docs/handover/certification/out/argv_comparison.txt) holds main.py's argv for each run and the
diff against R35's. The drivers, from `scripts/launch_build.sh` and `scripts/launch_r35_rebuild.sh`, detached by
`nohup … &` with stdin from `/dev/null` and output into `certification/runs/*.launch.log`:
- L-b, L-a, Q-b, Q-a: `RunDrivers/scoped_pipeline_run.py --k-min K1 --k-max K2 --k-count 3 --cpus 6 --models M
  --register SLUG --purpose … --campaign handover --prompt 24 -- --database … --job-name handover-24-SLUG --shards 4
  --zend 250 --source-samples-log10z 100`; pids 7555, 19730, 26423, 15842. L: `1e5`–`1e6`, `LambdaCDM`. Q: `3.6405e6`–`3e8`,
  `QCD_Cosmology`.
- R35 rebuild: `RunDrivers/quadsource_atol_sweep.py --build --rehearsal --database …/handover-24-r35-rebuild.sqlite
  --job-name handover-24-r35-rebuild --atol 1e-32 --rtol 1e-7 --cpus 6 --register r35-rebuild --purpose … --campaign
  handover --prompt 24`; pid 52701. R35's own argv, but for the names and `--campaign`/`--prompt`.

## Every comparison's exit code

| comparison | exit (text) | exit (`--json`) | files |
|---|---|---|---|
| L: L-b against L-a, three `--pair` specs | 1 | 1 | `out/L.*` |
| Q: Q-b against Q-a, three `--pair` specs | 1 | 1 | `out/Q.*` |
| B-R35: rebuild against L-b, no `--pair` | 1 | 1 | `out/B-R35.*` |

The readings: five, `readings/{L-b,L-a,Q-b,Q-a,R35rebuild}.jsonl.gz`, each exit 0, at 18:54–18:55 on 17 Dec.

## The checks the prompt's §2.4 and §4 ask for

- **Stores:** the five stores' files hashed before the readings and after the readers: `cmp` equal. No store but the five
  new ones was written. A listing of `var/datastores` before and after is not needed: the only new files are the five
  stores' (25 files).
- **R35:** no store files existed to hash (see deviation 1); the sidecar `levin-phase-floor-09-r35.manifest.json` has the
  same SHA-256 (`5c09a997…`) as at the start of the session.
- **Fingerprints** (`out/fingerprint_*.txt`): the after stores at the after tree, format 8: L-a `8d0feb91dfd0c60f…`,
  Q-a `ed54c3bf78523a19…`, each equal to the digest in its run's `status.json`. The before stores and the rebuild at their
  own tree, format 6: L-b and the rebuild `1b332ffa948a3dbd…` (R35's), Q-b `2c71970d108635ed…`. `store fingerprint` is
  read-only here (no `--write`).
- **Readers** (`out/readers_L-a.txt`, `out/readers_Q-a.txt`; `readers/`): the six `extract_*.py` of levin-phase-floor 09
  on each after store, at the after tree, `--ray-address local`, model `LambdaCDM` on L-a and `QCD_Cosmology` on Q-a.
  12 of 12 exit 0; each store byte-identical (SHA-256, mtime, size, no journal) before and after each reader; 0
  Tracebacks. The readers' outputs: 407 MB under `readers/`.
- **Q4's counts, Q6's times:** `out/q4_*.txt`, `out/q6_cost.txt`.

## Deviations from the prompt

1. **R35 was gone; B-R35 is made against a rebuild.** `STRUCTURALLY REQUIRED`. R35's store was retired on
   2026-12-13T08:27:33Z. The user approved (through the orchestrator) a fifth build at `9ac989ae`, with R35's driver and
   argv, to `var/datastores/handover-24-r35-rebuild.sqlite`. Its fingerprint equals R35's; no value is thereby
   certified. B-R35 certifies prompts 20–21 for that rebuild.
2. **The scope was reached through `scoped_pipeline_run.py`, not the sweep driver.** `IMPLEMENTATION CHOICE`, as §2.3
   allows if the scope is identical in value. The k sample is the same `np.logspace(…).tolist()`; `main.py`'s
   `DEFAULT_QUADRATURE_ATOL/RTOL` are `1e-32`/`1e-7`, the values the sweep driver substitutes. The two drivers' texts
   differ; see `out/argv_comparison.txt`.
3. **A fifth build and a dozen extra scripts.** `IMPLEMENTATION CHOICE`. Records are in `certification/scripts/`:
   `classify_diff.py`, `q3_analysis.py`, `q4_pieces.py`, `qsi_worst.py`, `qsi_beyond.py`, `q6_cost.py`, `rdlib.py`,
   `qcd_scope_check.py`, `compare.sh`, `read_store.sh`, `launch_*.sh`, `run_all_readers.sh`,
   `run_readers_worktree.sh`. The last is 09's with one line changed (`--models` takes `$READERS_MODEL`, so the QCD
   store could be read).
4. **QCD scope check.** `IMPLEMENTATION CHOICE`. `scripts/qcd_scope_check.py` (prompt 22/23's harness) found at each of
   the three $k$ at least two declared points inside both $T$'s and $G$'s WKB range ($3.64\times10^6$ and $3.30\times10^7$:
   2 each; $3\times10^8$: 3 each). `out/qcd_scope_check.out`.
5. **A stray `find /` ran in the background early on.** `UNINTENDED DRIFT`. A system-wide search for R35's files was
   started at about 18:09, before L-b launched, and reported done only later. It read the disk, wrote nothing. It may have
   overlapped L-b's start. The effect on L-b's timing is not visible: its `QuadSourceIntegral` (3,204 s) is within 4% of
   the R35 rebuild's (3,114 s) and R35's (3,075 s).
6. **The `stat` on PATH is GNU's.** `IMPLEMENTATION CHOICE`. As 09's script warns: `/usr/bin/stat -f` used. One KEPT-file
   draft was written with the wrong `stat` and rewritten at once.
7. **A shell loop mis-split a spec string under zsh** (`set -- $spec`), at the first reading. `UNINTENDED DRIFT`; the first
   attempt failed at once with exit 2, wrote no reading, and its outputs were deleted before the rerun.
8. **Peak memory of the classifier.** `IMPLEMENTATION CHOICE`. Q's full `--json` is 2.3 GB; `classify_diff.py` loads it
   (peak 6.5 GB). Left as is (`issues.md` §4).

## Observations not acted on

- `issues.md` §2–§5: prediction exceedances, cost observations, the tool's JSON size, the misleading 100% progress line.
- The wording of `predictions.md` for G's piece-0 "no change" is consistent with the store: `GkWKBValue.theta_div_2pi`
  moved in no piece-0 row, in either pair.
- No package was patched; no `ray stop`; no store was written by a reader or a reading.

## State handed back

- `var/handover-24/`: `CERTIFICATION.md` (draft), this file, `certification/` (`scripts/`, `out/`, `runs/`,
  `issues.md`), `readings/`, `readers/`, `KEPT_ON_MAC_STUDIO.txt`, `SHA256SUMS`.
- The five stores stay under `var/datastores/handover-24-{lcdm,qcd}-{before,after}*` and `…-r35-rebuild*`.
- Lock: free. Registry: nothing running. Worktrees: removed. Main checkout: clean, at `3329c5da7`.

## Orchestrator review of Part B (2026-12-17)

Seven of seven checks passed; `docs/handover/CERTIFICATION.md` §8.1 records each. The orchestrator's scripts and
outputs are under `docs/handover/certification/review/`. They ran on the Mac Studio after the lock's release,
Ray-free, reading only the five readings and, for check 5's recount, Q-a's four shards through `sqlite3` opened
read-only and immutable; the 25 store files' SHA-256 equal the `KEPT` list's afterwards.

**What the review found that Part B did not report.**
- **Every P3 exceedance is explained** (`CERTIFICATION.md` §8.2), and none by the off-grid $k$ the draft proposed:
  - `QuadSourceIntegral`: cancellation inside `WKB_Levin`, and two moved $T$ factors where P3 took one;
  - QCD `G_WKB`: an amplitude move, below a declared point only, which prompt 23's $1.423\times10^{-4}$ against the
    tight reference puts almost wholly in the before tree;
  - `Levin_z_dtheta_dlogz`: $1.36\times10^{-3}$ relative, with `Levin_z` unmoved;
  - `GkSourceValue.theta_div_2pi`: equal to the before tree's `raw_theta_div_2pi` on every piece-0 row, both pairs.
- **QCD's `total_converged` flips in 92 rows** (65 lost, 27 gained), all in rows whose partition gained sub-intervals;
  opened as `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`.
- **Q6's saving** is half the Levin work on LambdaCDM, and on QCD a per-evaluation cost this record cannot separate
  from the machine's load.

**The orchestrator's changes to Part B's drafts.** `CERTIFICATION.md`: the heading and status line, pointers to §8
in Q3, Q6 and P3, and §8, which is new. The log: the heading, the commit line and one link (above). Both drafts are
otherwise as written.

**Deviations of the orchestrator's own.**
1. **The readers' outputs and `SHA256SUMS` are not committed.** `IMPLEMENTATION CHOICE`. 407 MB in 6,948 files; the
   prompt keeps only files over 2 MB on the Mac Studio, but committing these would make the records 160 times their
   size for outputs no check reads. They stay under `var/handover-24/` on both machines; `SHA256SUMS` is named by its
   SHA-256 in `CERTIFICATION.md` §8.
2. **`certification/review/` is added to the records**, and to CLAUDE.md's black paragraph with `scripts/`.
   `IMPLEMENTATION CHOICE`: the review's figures need their scripts beside them.
3. **A zsh word-splitting slip in the orchestrator's first `qsi_work.py` loop** (`set -- $p`), the same as Part B's
   deviation 7. `UNINTENDED DRIFT`: the three runs failed at once on a missing file, and their output was
   overwritten by the rerun.

**Issues.** Opened on the board's §3 (and indexed): `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`,
`[24-store-value-diffs-json-report-writes-every-differing-value-row]`,
`[24-the-registry-reads-100-percent-while-quadsource-integrals-run-for-hours]`. Nothing is closed.
