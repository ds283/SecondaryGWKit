# Prompt 27 — the $G$ policy's contract and vocabulary (B3 + C2)

**Campaign:** [`README.md`](README.md) · **Board item:** **27**: B3 and C2, from the re-plan of 2026-12-17
(README §3, "Re-planned 2026-12-17") · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-17, after the phase repair (prompts 20–24) landed and the user agreed the re-plan.

**Where it runs:**
- **Part A** runs on the laptop, in a worktree of its own. It is a reading. It changes no production file. It needs
  no Ray, no store beyond `StoreFixtures/` and no lock.
- **Part B** runs in the same worktree, after the user's choice. If a stored value can move under the chosen option,
  its rehearsal pair (§3.4) runs on the Mac Studio under the rehearsal lock, in a window the user gives.

Orchestrated from the laptop ([`orchestrator/prompt-27.md`](orchestrator/prompt-27.md)). It may run at the same time
as prompt 25 (laptop, its own worktree) and prompt 26 (Mac Studio, read-only). §6 says where they meet.

**Changes production:** not in Part A. In Part B, yes: the policy objects, `GkSourcePolicyData`, `main.py`'s policy
stage, the two readers, the factories, `config/`, and `StoreFixtures/`. **Datastore keys change, which is free**
(README §2 (o), C2; the user's standing rule). No computed value may move unless the user chooses an option that
moves one (§2.3).

**Commits:** two, each made by the orchestrator after review:
- Part A's records commit: the reading, the Part A half of the log, the board's row;
- Part B's code commit: the code, the tests, the log completed, the board, the issues and `docs/OPEN_ISSUES.md`.
  A rehearsal pair, if one is needed, adds its records to that commit or, if it runs later, to a third.

**Closes, in Part B:**
- `[03-gksource-policy-accepts-a-value-that-raises]` and `[03-quadsource-policy-vocabulary-differs]`, under every
  option (C2 is decided);
- `[03-gk-classification-is-diagnosed-and-ignored]`, under every option, once its contract holds where the cause is
  known (§2.3).

**Does not close:** `[03-the-g-crossover-is-one-super-horizon-node-on-every-complete-row]` (prompt 29) and
`[03-gksource-wkb-holes-above-the-primary-run]` (prompt 31). Both describe the geometry the producers make, not the
policy that reads it, so removing the policy does not make them moot. If Part B renames what they name, it adds a
dated note to each saying where the thing now lives. If Part A finds that removal *would* make either moot, it says
so with the reason, and the user decides.

**Recommended model:** **Opus** for both parts.

> **Re-scoped 2026-12-18, after Part A, on the user's decision. §8 governs Part B; where §2.3, §3, §5 items 5–12
> and §7 disagree with it, §8 is right.** Part B is **C2 alone**. B3, the classifier's route tests and the dump go
> to prompt 30, with the layer's removal, once prompt 29 has said what is to replace it. No option of §2.3 is
> taken. Part A (§1, §2, §5 items 1–4) stands as written and as run (`5301e4a05`).

---

## 0. Why this exists

README §2 (o) and (p) recorded two defects on one surface in 2026-09:
- **(o), C2:** the policy vocabulary is inconsistent, and one legal value raises. `GkSourcePolicy` accepts
  `"maximize-numeric"`; `_classify_crossover` branches on `"maximize-WKB"` and `"minimize-WKB"` and raises on
  anything else. So the maximise-numeric branch cannot be reached by any value the constructor accepts.
  `QuadSourcePolicy` spells it a third way. Both constructors lose the offending value from their warning.
- **(p), B3:** the $G$ classification is diagnosed and then ignored. `_classify_crossover` can return
  `quality = "incomplete"` or `type = "fail"`, and nothing acts on either until `build_partition` raises about
  regions, far downstream. `_classify_crossover` has no test. The dump of incomplete rows is not gated on its flag.

**C2 was decided by the user on 2026-12-17: delete `maximize-numeric` and its unreachable branch.** The user added
that `GkSourcePolicy` may not be needed at all after the phase repair, and likewise any $T$ equivalent. So before B3
is built, this prompt asks whether the layer still decides anything. B3 is worth building only on a layer that
stays.

### 0.1 What writing this prompt found

These are readings at `e091b90c4`. Part A confirms each at the dispatch SHA, with its line numbers, before relying
on it.

1. **`GkSourcePolicyData` is two things.** It is a *classifier*: `apply_GkSource_policy` returns `type`,
   `quality`, `crossover_z`, `Levin_z` and metadata. And it is **$G$'s consumer**: `functions` builds the numeric
   $G$ spline, the WKB phase and log-amplitude splines and the declared points (`_create_functions`, prompt 23).
   The consumer is load-bearing and is not a policy. "Removing the layer" can only mean removing the classifier and
   the policy objects. The consumer moves or stays; it cannot go.
2. **Only `type` and `crossover_z` reach a computed value**, through `QuadSourceIntegral`:
   - `build_partition` takes $G$'s partition edge from them (`QuadSourceIntegral.py:358-371`): smooth above
     `crossover_z`, oscillatory below, on a `mixed` row;
   - the numeric-quadrature path refuses a `type` other than `numeric` or `mixed` (`:1836`).

   `quality` gates no work. Its readers are `_classify_Levin`'s early return, `main.py`'s summary statistics, the
   incomplete dump, and a plot label in the readers. `Levin_z` is diagnostic only since `source-remediation`
   prompt 10 (`apply_GkSource_policy`'s comment), and `Levin_threshold` sets nothing else.
3. **`numeric_policy` has one reachable value.** Every caller passes `"maximize-WKB"` (`main.py:4321-4344`,
   `config/defaults.py:210-222`, `extract_GkSource_data.py:856-864`, `extract_QuadSourceIntegral_data.py:1196-1204`).
   Only the fixture store writes `"maximize-numeric"` (`StoreFixtures/real_store_fixtures.py:465`, `:481`), for its
   identity tests.
4. **There is no $T$ policy.** $T$'s switch node is determined, not chosen: `ComputeTargets/handover.py`'s
   `handover_switch_node`, the largest source-grid node strictly below $z_{\rm init}$. The only $T$-side policy
   object is `QuadSourcePolicy`, and its own docstring says no computation reads its fields. It keys
   `QuadSourceIntegral` (`quad_policy_serial`) and records which policy a row was made under.
5. **`main.py` builds two policies of each kind and uses one.** It creates `GkSource_policy_1pt5`,
   `GkSource_policy_5pt0`, `QuadSource_policy_1pt5` and `QuadSource_policy_5pt0`. They differ only in
   `Levin_threshold`, which is diagnostic. Every stage reads the `1pt5` pair; the `5pt0` pair is threaded through
   `run_pipeline` and, as far as a grep shows, read by nothing.
6. **The ungated dump has moved.** It is now `validate_GkSourcePolicy_work`, `main.py:3227-3228`, which fires
   `dump_incomplete_GkSourcePolicy.remote(obj)` on any `incomplete` row whether `--dump-incomplete` was given or not.
   The other dump path is gated (`:3143`).
7. **Where `maximize-WKB` puts the crossover is not this prompt's question.** On A3 v2 it was one super-horizon node
   on every complete row (`[03-the-g-crossover-…]`). Whether that is a good place for $G$ to change representation
   after the repair is prompt 29's measurement. **This prompt must not move `crossover_z` by a single bit.** Under
   every option, the crossover each `GkSource` gets after Part B equals the one it gets today.
8. **`ComputeTargets/tests/test_quadsource_integral.py` stands in for `GkSourcePolicyData`** (its class at `:212`:
   "as the integral reads it: type, crossover_z, Levin_z, functions"). Prompt 25 builds its fixture there. §6 says
   what follows.

### 0.2 The questions Part A must answer

Each answer opens the reading's §1, as a direct statement, with a number or a line reference where it has one.

- **Q1.** Which outputs of the classifier and the policy objects reach a stored, computed value, and through which
  lines? A table: output, every reader in production (`main.py`, `ComputeTargets/`, the two readers,
  `extract_common.py`, `tools/`, `config/`), and what each reader changes.
- **Q2.** Is the crossover a *choice* or a *consequence*? Given a `GkSource`, can today's `crossover_z` be computed
  by a rule with no policy argument, bit for bit? Show it on every `GkSource` the fixtures can build, and say which
  candidate bands `_classify_crossover` actually walks on them. If some `GkSource` has more than one candidate a
  policy could choose between, list it.
- **Q3.** Which of `_classify_crossover`'s routes can today's producers reach? There are five: `fail`; `numeric`
  incomplete; `WKB` incomplete; `mixed` with no overlap; and the `minimal` fallback that is reported as a success.
  For each, read the producer geometry in `main.py` (L1 and L2 of README §2 (q), B1's overlap, the repair's anchors)
  and say whether the grid that ships can produce it. Build a `GkSource` that takes each route, for the tests.
- **Q4.** What does `QuadSourcePolicy` do besides key `QuadSourceIntegral`? What would deleting it change: keys,
  foreign keys, the fingerprint, the readers, the tests?
- **Q5.** Is the `5pt0` pair read anywhere? If not, what would removing it change?
- **Q6.** What does `Levin_z` cost and serve? Who reads it, and what would removing it and `Levin_threshold` change?
- **Q7.** Under each option of §2.3, which stored tables' rows, keys and values change. Name the tables whose
  *values* could move, if any, and why. Say whether a rehearsal pair is needed.

---

## 1. Read first

Every path is read at the dispatch SHA.
1. This board's §3 entries for the three issues it closes and the two it does not (header), and §2's items B3, B4,
   C2 and D1.
2. README §2 (o), (p) and (q); §3's B3 and C2 rows and the prose under them; §7 **D7**, with its deferral to prompt 29.
3. [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §0, §1.2, §1.3 and §4's row
   for prompt 23: what the repair did to $G$'s representation and consumer.
4. [`docs/handover/POLICY-GEOMETRY.md`](../../docs/handover/POLICY-GEOMETRY.md) §3, §5, §6 and §8, and
   `docs/handover/a3-v2/policy-geometry/issues.md`: A3's census of the classifier on a real store.
5. The code:
   - `MetadataConcepts/GkSourcePolicy.py`, `MetadataConcepts/QuadSourcePolicy.py`;
   - `ComputeTargets/GkSourcePolicyData.py`, all of it;
   - `ComputeTargets/GkSource.py`: how `primary_WKB_largest_z` and `numeric_smallest_z` are set, and its warnings;
   - `ComputeTargets/QuadSourceIntegral.py`: `build_partition` and the numeric-quadrature path;
   - `ComputeTargets/handover.py`: the switch node;
   - `main.py`: the policy objects' creation, the `GkSourcePolicyData` stage (queue, validate, dump, statistics), the
     `QuadSourceIntegral` builder that reads the row;
   - `ObjectFactories/GkSourcePolicy.py`, `ObjectFactories/GkSourcePolicyData.py`, `ObjectFactories/QuadSourcePolicy.py`,
     `ObjectFactories/QuadSourceIntegral.py`; `config/datastore.py`, `config/sharding.py`, `config/fingerprint.py`;
   - `extract_common.py`, `extract_GkSource_data.py`, `extract_QuadSourceIntegral_data.py`, `tools/inventory_report.py`;
   - `StoreFixtures/real_store_fixtures.py` and `StoreFixtures/standin_pool.py`.
6. The tests that name these objects. `grep -l 'GkSourcePolicy\|numeric_policy\|crossover_z\|QuadSourcePolicy'` over
   `ComputeTargets/tests` and `ObjectFactories/tests` lists about thirty. Above all:
   `ComputeTargets/tests/test_gk_source_policy.py`, `test_quadsource_integral.py`, `test_quadsource_policy_main.py`,
   `ObjectFactories/tests/test_quadsource_policy_key.py`, `test_quadsource_policy_foreign_key.py`,
   `test_exact_identity_lookups.py` and `test_store_fingerprint_golden.py`.
7. `CLAUDE.md`: the campaign conventions and rule 7 on certifying values. The user's rule on old stores: an old
   store is read at its own SHA, and no reader learns an old schema (§3.1).
8. [`24-certify-the-phase-repair.md`](24-certify-the-phase-repair.md) §0.1 items 2 and 3, and §2.3–§2.5: how a pair
   is built and compared when identities change. Needed only if §3.4 calls for a pair.

**Gate** (check, and save the output in the log):
- you are in the worktree the orchestrator names, at the dispatch SHA, with `git status --short` empty there;
- `./venv/bin/python -m runregistrykit list`, run in the main checkout, shows nothing `running` or stale on this
  host;
- the eight roots' counts, taken by the orchestrator at the dispatch SHA, are in hand.

---

## 2. Part A — the reading

**It changes no file outside `docs/handover/g-policy/`, the log and the board's row.** Scripts go under the
worktree's `var/handover-27/scripts/` (gitignored) and are copied byte-identical to
`docs/handover/g-policy/scripts/` in Part A's commit, with their outputs under `out/`.

### 2.1 What to do

1. Confirm §0.1's eight readings at the dispatch SHA, each with its lines. A reading that does not hold is
   reported, with what holds instead.
2. Answer Q1, Q4, Q5 and Q6 by reading, with every reader listed.
3. Answer Q2 and Q3 with code. Build `GkSource` objects Ray-free: from `StoreFixtures/real_store_fixtures` where a
   real geometry is needed, and by hand where a route needs a geometry no fixture has. Call `_classify_crossover`
   directly. For Q2, write the policy-free rule as a function in your script, and compare its result with
   `_classify_crossover`'s `crossover_z` on every object, by `==` on the floats and on the `redshift` store ids.
4. Answer Q7 for each option of §2.3.

### 2.2 The record

`docs/handover/g-policy/READING.md`, dated:
- §1: Q1–Q7, answered directly;
- §2: the reader table of Q1;
- §3: the routes of Q3, each with the geometry that reaches it and whether the grid that ships can;
- §4: the options of §2.3 as the reading leaves them, each with what it changes, what it costs in files, and
  whether it moves a stored value;
- §5: what the reading could not establish.

### 2.3 The options to put to the user

Part A ends by setting these out, as the reading leaves them. It recommends none. It says what each one changes.

- **(i) Keep the layer; B3 and C2.**
  - C2: delete `"maximize-numeric"`, `"minimize-WKB"` and the branch; one spelling of `numeric_policy` in both
    policy classes; each warning keeps the offending value.
  - B3: a row whose classification is `fail` or `incomplete` is refused at the point of detection. The refusal
    names the policy, $(k, z_{\rm response})$ and the geometric reason. Where it is refused is Part A's
    recommendation from Q3, for the user to approve: in `apply_GkSource_policy`, or where `main.py` takes the row
    for the source integral (`:385`).
  - `_classify_crossover`'s missing tests: one per route of Q3, and one that pins `maximize-WKB`'s choice on a
    fixture.
  - The dump at `main.py:3227-3228` gated on `--dump-incomplete`.
- **(ii) Remove the classifier and both policy objects.** Possible only if Q2 says the crossover is a consequence.
  - $G$'s consumer, `functions`, moves to where `QuadSourceIntegral` can build it from the `GkSource`.
  - The crossover is computed by Q2's rule, bit-identical to today's.
  - `GkSourcePolicy`, `GkSourcePolicyData`'s policy key, `QuadSourcePolicy` and the `5pt0` pair go, with their
    tables, factories, keys and fingerprint entries. `Levin_z` and `Levin_threshold` go unless the user keeps them.
  - **B3's contract does not go with the layer.** A `GkSource` that cannot be represented must still be refused
    where that is known, now wherever its representation is built. The tests of (i) move with it. So (ii)
    *subsumes* B3; it does not make it moot.
- **(iii) Anything between that the reading shows.** For example: keep `GkSourcePolicyData` as $G$'s stored consumer
  row but drop the policy objects and `numeric_policy`; or keep the classifier and delete `QuadSourcePolicy` alone.

### 2.4 Part A's commit and the stop

`black` on any `.py` file Part A writes outside `docs/handover/g-policy/scripts/`. There should be none. Then a
log entry, the board's row ("Part A landed; awaiting the user's choice"), and **stop**. The orchestrator reviews,
commits and puts §2.3 to the user. **Part B does not start without the user's choice in the user's words.**

---

## 3. Part B — the chosen option

### 3.1 Rules for every option

- **C2 is done under every option:** the value `"maximize-numeric"` and the branch for `"minimize-WKB"` are gone
  from the tree. Under (i) and (iii), one spelling of `numeric_policy` remains if the field remains, and each warning
  keeps the offending value. `StoreFixtures/real_store_fixtures.py`'s rows that use the deleted value change to a
  legal value, and the identity tests that needed two distinct policies keep two distinct policies.
- **`crossover_z` does not move**, on any `GkSource`, under any option (§0.1 item 7). A test pins it on the fixtures
  of Q2.
- **No version-aware reader.** A table that goes is gone from the factories, `config/` and the readers. Nothing
  learns to read a store written before Part B; such a store is read at its own SHA.
- **The datastore layer is `datastorekit`'s.** Tables and keys change through this repository's factories and
  `config/`. A change that needs `datastorekit` itself is a stop.
- **Design reasons go into short code comments** at the code, citing the issue slugs: why a refusal sits where it
  does, why the crossover is computed as it is, why a table is gone.
- **Tests.** Each new or moved test is mutated once and must fail: say how, in the log. Existing tests whose subject
  is deleted are deleted, each named in the log with the reason. Existing tests whose numbers move are listed with
  old and new values. A test that fails otherwise is a stop.

### 3.2 What to do

The option's own work, as §2.3 states it and as the user chose it. Where the user's choice adds to or changes §2.3,
the user's words are the specification, quoted in the log.

### 3.3 The suites

The eight roots, serially, at the end. A count that falls is a stop, unless every lost test is one the log names
as deleted with its subject. A rise equals the tests added.

### 3.4 Whether a rehearsal pair is needed

`CLAUDE.md` rule 7: a prompt that changes how values are computed certifies them with a rehearsal pair. Decide it
from the diff, not from intent, and write the decision into `state/predictions.md` before any build:
- **If no function that computes or stores a value changes,** beyond adding a refusal that fires only on a route
  Q3 found unreachable on the grid that ships, no pair is needed. The log records the decision and the diff that
  justifies it, as `STRUCTURALLY REQUIRED`. This is the expected case under (i).
- **Otherwise a pair is needed.** This is the expected case under (ii) and (iii), because the partition's input
  moves to a new place and keys change.
  - Write the predictions first: every stored value bit-identical; the deleted tables absent; the changed keys and
    identities listed, table by table.
  - Say how rows are matched across the changed identities. Prompt 24 met the same problem (its §0.1 items 2 and 3:
    each store is read at the tree that wrote it, and the readings are compared). Use `tools/store_value_diff.py`
    as prompt 24 left it, with `--json-summary`; volatile columns are reported apart. If the tool cannot match the
    rows, that is a stop: the tool's change is its own prompt.
  - **The scope is prompt 24's LambdaCDM pair, L-b and L-a** (its §2.3: `RunDrivers/scoped_pipeline_run.py`,
    `--models LambdaCDM --k-min 1e5 --k-max 1e6 --k-count 3`, with R35's `main.py` arguments). A QCD pair is added
    only if the diff touches a path only declared points exercise, and the predictions say why. Prompt 24's QCD
    after-build took about sixteen hours. **The orchestrator puts any
    QCD build's cost to the user before it is launched.**
  - The pair runs on the Mac Studio, under the rehearsal lock, registered and detached, inside a window the user
    gives. It is orchestrated as prompt 24's Part B was.

---

## 4. What this prompt does not do

- It does not move `crossover_z`, choose where $G$ changes representation, or size the overlap. That is prompt 29
  (D1, B4's measurement, D7) and prompt 30.
- It does not change `GkSource`'s producers, the WKB or numeric integrations, the exact phase, `Collocation/` or
  `AdaptiveLevin/`.
- It does not change `TkSourceFunctions` or $T$'s switch node.
- It does not decide D7. B3 is correct under all three of D7's end states (README §7 **D7**).
- It does not edit another campaign's records or a committed record script.

---

## 5. Acceptance

**Part A**
1. §0.1's eight readings are confirmed or corrected, each with its lines.
2. Q1–Q7 are answered in READING.md §1, directly, with Q2's comparison and Q3's routes run in code.
3. §2.3's options are set out with what each changes, and Part A recommends none.
4. Nothing outside `docs/handover/g-policy/`, the log and the board's row changed.

**Part B**
5. The user's choice is quoted in the log, and the diff does that and nothing more.
6. `"maximize-numeric"` and the `"minimize-WKB"` branch are gone. Under (i) or (iii), one spelling remains and each
   warning keeps its value.
7. `crossover_z` is pinned by a test and equals today's on every fixture.
8. A row the classification cannot represent is refused where the cause is known, with its reason, under whichever
   option; each route of Q3 has a test, and each test was mutated and failed.
9. Under (i), the dump is gated on its flag.
10. The eight roots: no count falls except by named deletions; the rise equals the tests added.
11. §3.4's decision is written before any build, and, if a pair ran, its comparison matches the predictions.
12. Board, issues and `docs/OPEN_ISSUES.md` as §7 says.

---

## 6. Running beside prompts 25 and 26

- **Prompt 26** is read-only on the Mac Studio and shares no file with this prompt but the board and
  `docs/OPEN_ISSUES.md`. If this prompt's rehearsal pair runs while 26 runs, they share the Mac Studio but not the
  lock: 26 takes none.
- **Prompt 25** runs on the laptop in its own worktree. It shares the board and `docs/OPEN_ISSUES.md`, and **one
  test module**: `ComputeTargets/tests/test_quadsource_integral.py`, whose stand-in for `GkSourcePolicyData`
  (§0.1 item 8) Part B under (ii) or (iii) may have to change, and in which prompt 25 builds its fixture. Part B
  changes that module only as far as the option requires, and says so in the log. Whichever of 25 and 27 lands
  second merges the other's change to it by reading both sides, and re-runs both prompts' tests in it.
- Neither prompt edits the other's records.

---

## 7. Stop conditions, the log, the board

**Stop and ask if:**
- the Gate fails;
- Part A is done (always: the user chooses the option);
- Q2 finds a `GkSource` whose crossover no policy-free rule reproduces, and the user chose (ii) or (iii);
- `crossover_z` or any other stored value would move under the chosen option, and the user did not choose that;
- a test fails, other than one whose subject Part B deletes;
- a change to `datastorekit`, `raypoolkit` or `runregistrykit` is needed;
- `tools/store_value_diff.py` cannot match rows across the changed identities;
- anything needs Ray, a store outside `StoreFixtures/` or the lock, outside §3.4's pair.

**The log:** `prompts/handover/logs/27-the-g-policys-contract-and-vocabulary.md`, in the form of prompt 23's, with
every deviation classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`. It records:
- the Gate's output, and the suite counts before and after, test by test where a count changes;
- §0.1's readings as confirmed or corrected;
- the user's choice, quoted;
- each test's mutation and its failure;
- §3.4's decision and, if a pair ran, its run ids, fingerprints and comparison summary.

**The board and the index**, in Part B's commit:
- the row and item for 27, and B3's and C2's items;
- `[03-gksource-policy-accepts-a-value-that-raises]`, `[03-quadsource-policy-vocabulary-differs]` and
  `[03-gk-classification-is-diagnosed-and-ignored]` moved to §4, each with what closed it;
- a dated note on `[03-the-g-crossover-…]` and `[03-gksource-wkb-holes-…]` if Part B renamed what they name;
- a §3 issue for anything found and not fixed;
- `docs/OPEN_ISSUES.md` to match, its count and date corrected.

The copied scripts are records. If they are not `black`-clean, add `docs/handover/g-policy/scripts/` to
[`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md) in Part A's commit. Commit messages per
`CLAUDE.md`. No push, no merge.

---

## 8. Part B as re-scoped (2026-12-18)

### 8.1 The user's decision

Part A ([`READING.md`](../../docs/handover/g-policy/READING.md), `5301e4a05`) found that the classifier decides
nothing: Q2's rule, with no policy argument, reproduces `crossover_z` bit for bit on every `GkSource` examined. The
user's reply to the options, in their words:

> It's true that currently `GkSourcePolicy` makes no active decision and serves no purpose. It has a single
> implementation and it does the same thing for all `Gk` rows. The question is whether we need a policy step at all,
> or whether there is a clearly correct version of the calculation that we would always want to apply.

> In principle the LG start point is now decoupled from the end-point of the numerical integration. So there are two
> separate questions: how far *inside* the horizon should the numerical integration go, in order to provide a good
> initial condition for the integration of the Kummer equation back out to `k/aH ~ 1`, and how close should
> `k/aH = 1` should the LG representation take over, in order to produce the best downstream output.
>
> Neither of those seems to need a *post-integration* policy step. These are questions about how to *build* each
> row, not how to post-process its output.

> None of C2 (i)-(iii) seem to quite address the main issue, if we do agree.

The orchestrator answered that the user's framing holds, with three qualifications:
- the absence of coverage gaps comes from `main.py`'s scheduling (L1–L3), not from the repair, and A3 v2 had it
  before the repair;
- the exact phase's domain as built is $[z = 0.1, z_{e2}]$ (`PHASE-REPAIR-DESIGN.md` §1.2), so where LG can usefully
  start is still a measurement;
- a coverage invariant survives as a construction-time assertion, which is B3's content once the layer goes.

It set out two routes: **(a)** remove the post-hoc step now, with an interim rule; **(b)** do only C2 in 27, and
fold the layer's removal into prompt 30. The user chose:

> I think probably (b) is the most economical option; we are better off designing the interface when we know what it
> is supposed to do and how it must work.

> Do C2 in Part B; outline looks right, draft it

On Part A's questions 3 and 4 the user said:

> But presumably we never expect to get a refusal event now?

> I think the incomplete-row dump is there to be switched on if it's wanted. It isn't enabled as part of normal
> operations. Depends whether we think incomplete rows can ever occur.

The orchestrator answered that on rows the integral reads, none is expected and none was found on any scope.
However, the top response node is `fail` whenever $(N-1) \bmod 12 + 1 < 5$, which gives 50 rows on `main.py`'s
default LambdaCDM grid, all of them unconsumed. It also answered that neither dump path can run today
(READING.md §1 Q3, log observation 1). Both questions go to prompt 30 with B3.

### 8.2 What Part B does

C2, as §3.1 states it for a field that remains, and nothing else:
1. **`GkSourcePolicy`.** `"maximize-numeric"` leaves `_allowed_numeric_policies`. `"maximize-WKB"` is the one
   legal value.
2. **`_classify_crossover`.** The branches for any value other than `"maximize-WKB"` are deleted (READING.md §4 (i):
   `GkSourcePolicyData.py:541-551` at `5301e4a05`). This includes the `"minimize-WKB"` branch and the `raise` that
   `"maximize-numeric"` reached. What `"maximize-WKB"` computes does not change by a bit.
3. **`QuadSourcePolicy`.** Its vocabulary becomes the same single value with the same spelling, and
   `"maximize_numeric"` goes.
4. **Both constructors' warnings name the value they rejected**, not the default they substitute.
5. **`ObjectFactories/GkSourcePolicy.py` stores what the constructor accepted** (log observation 3: today `build`
   inserts the raw `numeric_policy` before the constructor substitutes the default, so the row and the object
   disagree). Do the same for `ObjectFactories/QuadSourcePolicy.py` if it has the same shape.
6. **`StoreFixtures/real_store_fixtures.py`**'s rows that use a deleted value (`:465`, `:481` at `5301e4a05`) take
   the legal value. The identity tests that needed two distinct policies keep two. They are told apart by another
   field the key already carries (`Levin_threshold` or `label`), and the log says which and why.
7. **`crossover_z` is pinned first.** Write a test on Q2's fixtures (the hand-built `GkSource`s of
   `docs/handover/g-policy/scripts/q3_routes.py` §2 whose route returns a crossover, and at least one with more than
   one candidate). It is written before any production change, and passes at the dispatch SHA and at the end.
8. **Tests for C2.**
   - Each constructor warns with the offending value and keeps the legal one.
   - The factory's stored row equals the object it returns.
   - No spelling other than `"maximize-WKB"` is accepted by either class.

   Each new test is mutated once and must fail; say how in the log.

**Not in Part B** (all prompt 30's, after 29):
- B3's refusal and where it sits;
- `_classify_crossover`'s route tests (R1–R10);
- the dump, neither gated nor repaired;
- the `fail` comment at `GkSourcePolicyData.py:421`;
- the top-of-grid `fail` rows;
- `Levin_z` and `Levin_threshold`;
- `QuadSourcePolicy`'s and the `5pt0` pair's deletion;
- `main.py`.

`ComputeTargets/tests/test_quadsource_integral.py` is not touched: its stand-in carries no `numeric_policy`, and
prompt 25 has landed.

### 8.3 Values, keys and the pair

Every production `GkSourcePolicy` and `QuadSourcePolicy` row is `"maximize-WKB"` (§0.1 item 3), so no production key
and no stored value changes. The fixture store's rows and the fingerprints its tests pin do change. Each pinned
value that moves is listed in the log, old and new. **No rehearsal pair:** no function that computes a value
changes, beyond deleting branches no production value reaches. `state/predictions.md` records this decision and the
diff that justifies it, before any production change (§3.4's rule, kept).

### 8.4 Acceptance for Part B

These replace §5's items 5–12:
- **5.** The user's decision (§8.1) is quoted in the log, and the diff is §8.2 and nothing more.
- **6.** `grep -rn 'maximize-numeric\|maximize_numeric\|minimize-WKB'` over the code, `config/`, `StoreFixtures/` and
  the tests finds nothing. Records under `docs/` and `prompts/` may still name the values.
- **7.** `crossover_z` is pinned by a test, which passes at the dispatch SHA and at the end.
- **8.** Each constructor's warning names the value it rejected. The factory stores the accepted value. Each new test
  was mutated and failed.
- **9.** The eight test roots: no count falls except by tests the log names as deleted with their subjects, and the
  rise equals the tests added.
- **10.** `state/predictions.md` predates every production change and says no pair is needed, with its reason.
- **11.** The board and the index, as §8.5 says.

### 8.5 The board and the index, in Part B's commit

- `[03-gksource-policy-accepts-a-value-that-raises]` and `[03-quadsource-policy-vocabulary-differs]` move to §4,
  each with what closed it.
- `[03-gk-classification-is-diagnosed-and-ignored]` stays open. It was assigned to prompt 30 in the re-scope commit.
- Part A's log observations not taken up by §8.2 are opened as §3 issues, or added to an existing entry as a dated
  note:
  - observations 1 and 2 (the dump; the `fail` comment): a note on `[03-gk-classification-…]`;
  - observation 4 (POLICY-GEOMETRY's 7 `fail` rows explained): a note on the issue that observation 6 opens.
    `POLICY-GEOMETRY.md` is another prompt's record and is not edited;
  - observation 5 (`wkb_reference.PRODUCTION_Z_INIT_LAMBDACDM` is stale): a new issue;
  - observation 6 (the default LambdaCDM grid stores unconsumed `fail` rows at its top response node): a new issue,
    assigned to prompt 29/30;
  - observation 7 (`_classify_Levin` builds the phase twice): a new issue, assigned to prompt 30 with `Levin_z`.
- The rows for 27, B3 and C2.
- `docs/OPEN_ISSUES.md` to match, with its count and date corrected.
