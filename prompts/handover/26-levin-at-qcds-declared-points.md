# Prompt 26 — Levin at QCD's declared points

**Campaign:** [`README.md`](README.md) · **Board item:** **26**, planned in the re-plan of 2026-12-17 (README §3,
"Re-planned 2026-12-17") · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-17, after prompt 24 certified the phase repair and its follow-up commits landed.

**Where it runs:** on the **Mac Studio**, in its main checkout, **read-only and Ray-free**. It needs no lock and
builds no store. It reads prompt 24 Part B's QCD and LambdaCDM stores and their readings, which stay on the Mac
Studio. Orchestrated there, as prompt 15 was ([`orchestrator/prompt-26.md`](orchestrator/prompt-26.md)). The
records commit is made on the laptop.

**Runs beside 25 and 27.** Prompts 25 and 27 may run at the same time on the laptop, each in a worktree of its own.
26 shares no host, file or run with them. They meet only on the board and `docs/OPEN_ISSUES.md`, at landing:
whichever lands second resolves both by reading both sides, and re-counts the index.

**Changes production:** no. It writes only under `var/handover-26/` on the Mac Studio; the records are copied back.

**Closes, if §6's acceptance holds:** nothing by itself. It answers
`[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]` and measures
`[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]` in a real
`QuadSourceIntegral` for the first time. Each is **closed** if its answer needs no code change. Otherwise each is
**narrowed** to the remedy, and the remedy is a separate prompt (26R) with its own rehearsal pair.
`[08-quadsource-knots-read-through-private-attributes]` (`levin-phase-floor`) is narrowed only if §3 finds a failing
group that received no knots.

**Recommended model:** **Opus**. The work is analysis, and §1's questions need judgement about what a flag means.

---

## The decision questions

The record (§5) opens with a direct, numeric answer to each, traced to an output. "Not established" is an answer,
with its reason.

- **Q1. Where are the failing groups?** For each of the 65 rows that went `total_converged` True→False, and each
  failing group in it (76 groups: one in 56 rows, two in 8, four in 1):
  - which declared point it sits against (QCD's discontinuity at $z\approx8.64\times10^{11}$, the kink at
    $1.19\times10^{10}$, or another), and which side;
  - which factor's point made the edge ($T_q$, $T_r$ or $G$);
  - the sub-interval's width in $\log(1+z)$, and in cycles of the group's phase.

  Is every failing group in a sub-interval that touches a declared point?
- **Q2. Are the failing groups' values right?** For a sample (§3.2), each failing group's value against an
  independent reference. The **true error** is compared with three things:
  - the group's own declared `abserr`;
  - its atol share;
  - the row's request, $\max(\mathrm{rtol}\,|{\rm total}|, A_{\rm row})$.
- **Q3. Is the row's total right when the flag says unconverged?** For the sampled rows: the total's true error
  against `total_abserr` and against the request. Is `total_within_request` true in a row where `total_converged`
  is false, and is it right to be?
- **Q4. What does `total_converged` mean now?** Prompt 24's numbers: in QCD it moves 65 True→False and 27
  False→True; `total_within_request` moves 5 True→False and 10 False→True; LambdaCDM's `total_converged` does not
  move. From Q1–Q3:
  - does a False `total_converged` mark rows whose value is wrong, or groups that stopped early with a right value?
  - is `total_within_request` the better flag for a consumer?

  This is a statement of fact for the user. It changes no flag.
- **Q5. Ripple or edge?** Is a failing group's difficulty the $2\theta$ ripple of R1 above the discontinuity?
  That is `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, which is Inert. Or is it
  the re-match edge itself: a short sub-interval, a small atol share, or a group whose phase is nearly flat across
  the sub-interval? Say which, per group class, with the measurement that decides it.
- **Q6. The 27 rows that flipped False→True.** Which groups failed in Q-b and no longer exist or no longer fail in
  Q-a? Do they sit at the same points? Answered from the readings alone (§2). No reference is taken at the before
  tree.
- **Q7. Levin's work above and below a point.** In the real rows, Levin's work in a sub-interval just above each
  declared point against one just below it: evaluations and regions per unit $\log(1+z)$, and per cycle. Read from
  the stored group metadata. Set it beside prompt 19's 0.23–78.9 (R1, in $f$ evaluations, on its windows). Is
  `[19-levins-work-…]`'s cost visible in production, and how large?
- **Q8. The options.** If Q2–Q4 find a value that is wrong, or a flag that misleads a consumer, list the remedies,
  each with what this prompt measured for it. For example: a floor on the width of a sub-interval at a point; an
  atol share by width rather than equal; merging a short sub-interval into its neighbour; reporting
  `total_within_request` as the row's flag. **Recommend none.** The choice is the user's, and the remedy is 26R.

---

## Read first

Every path is read at the dispatch SHA.

1. The board's §3: `[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]`,
   `[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]` with its notes of
   2026-12-15 and 2026-12-16, and `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`.
   `levin-phase-floor`'s board: `[08-quadsource-knots-read-through-private-attributes]`.
2. [`docs/handover/CERTIFICATION.md`](../../docs/handover/CERTIFICATION.md), all of it, above all §1 Q4, §4, §7 and
   §8.3. Its records under `docs/handover/certification/`:
   - `out/PROVENANCE.md`, for the trees, stores and readings;
   - `KEPT_ON_MAC_STUDIO.txt`, the stores' and readings' SHA-256;
   - `review/scripts/qsi_flips.py`, `qsi_groupnorm.py` and `qsi_work.py`, which read the readings and are the
     starting point for §2;
   - `review/out/qsi_flips_Q.txt`, `qsi_groupnorm_Q.txt` and `qsi_work.txt`.
3. [`docs/handover/HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) and
   `docs/handover/hybrid-breakpoints/issues.md`: the ripple, R1 and R2, and the 0.23–78.9 work ratio.
4. `ComputeTargets/QuadSourceIntegral.py`:
   - `build_partition`, with its comment on declared points as edges;
   - `phase_group_Levin_integral`, for the atol share each group's call is given ($\mathrm{atol}_{\rm sub}/n_{\rm
     groups}$) and the per-group metadata it stores;
   - the row's `metadata` (`WKB_Levin.subintervals[].groups[]`, `partition.declared_points`, `A_row`);
   - the docstrings of `total_converged` and `total_within_request`.
5. `tools/filon_reference.py`: the module docstring, the captured-call format, and routes A and B.
6. The Ray-free replay of a real row: `levin-phase-floor` 09's worker,
   `docs/levin-phase-floor/09/measurement/scripts/h/worker.py`, and its `refs_common.py`. It rebuilds a stored
   `QuadSourceIntegral` row from its store without Ray, and can capture each group's call.
   `levin-phase-floor` 08's `docs/levin-phase-floor/08/measurement/scripts/capture_worker_08.py` is the capture
   these grew from. §3's scripts are successors of these, not edits.
7. Campaign [`README.md`](README.md) §0.4, §5 and §5.1. `CLAUDE.md`, "Long-running jobs — the run registry".

---

## Gate

Check each item and save its output in the log.

- You are in the Mac Studio's main checkout at the dispatch SHA, and `git status --short` is empty.
- `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale on this host.
- `./venv/bin/python -m raypoolkit.rehearsal_lock status` is recorded. This prompt does not take the lock and
  starts no Ray. A held lock is **not** a stop, but say who holds it: the machine is then loaded, and §3's
  projection must allow for it.
- Prompt 24's stores and readings are present and unchanged. The SHA-256 of these files equal
  `KEPT_ON_MAC_STUDIO.txt`:
  - `var/datastores/handover-24-qcd-after.sqlite` and its four shards;
  - `var/datastores/handover-24-qcd-before.sqlite` and its four shards;
  - `var/handover-24/readings/Q-a.jsonl.gz`, `Q-b.jsonl.gz` and `L-a.jsonl.gz`.
- **No computed value has changed since prompt 24's after tree.** `git log --oneline 3329c5da7..<dispatch SHA> --
  AdaptiveLevin Collocation ComputeTargets CosmologyModels LiouvilleGreen ObjectFactories Quadrature config`
  lists only commits the log names and classifies as value-neutral. On 2026-12-17 these were `ba909d0fd` (readers),
  `57b4756b6` (factory declarations), `37506f389` (a cache key), `abd32dbaa` (tests) and `42da6b311` (a refusal of
  degenerate nodes). Any other commit there is a stop.
- The dispatch SHA opens Q-a: `./venv/bin/python -m runregistrykit store fingerprint
  var/datastores/handover-24-qcd-after.sqlite`, without `--write`, equals
  `docs/handover/certification/out/fingerprint_qcd-after.txt`.
- Disk free is recorded.

---

## 0. Why this exists

Prompt 24 certified the phase repair. Every value outside the WKB classes was bit-identical, and every move inside
them was within its prediction or explained. One thing it did not explain: on QCD, the flag `total_converged` went
True→False in 65 of 1,161 `QuadSourceIntegral` rows, and False→True in 27.

Every flip is in a row whose partition gained sub-intervals at the declared points: 769 rows gained them, and none
of the 392 rows whose partition did not change flipped. In the 65 rows, a new group's Levin call reports itself
unconverged, where none did before. LambdaCDM declares no points, and its flag does not move.

The values moved within P3's bars, so prompt 24 did not count this as a failure. But a consumer that gates on the
flag now sees 76 QCD rows unconverged where it saw 38. The flag is either telling the truth about a value, or it
is noise from short sub-intervals at the new edges. Which one it is decides whether anything needs changing before
the acceptance build (prompt 32) reads QCD's flags (README §6 item 8).

The same edges carry `[19-levins-work-…]`'s cost question. Prompt 19 measured it on windows in a harness: Levin's
work above a QCD point was up to 79 times a window below. The repair took option (d) with R1 with that open (README
§7 **D8**). Prompt 24's stores are the first real rows to carry those edges. Their stored group metadata hold the
work, so Q7 costs nothing but reading.

---

## 1. Rules before any listing

Write `var/handover-26/state/rules.md` **before any listing, ranking or reference is computed.** Save its SHA-256 in
the log. It fixes:

1. **The row keys.** A row is matched between Q-b and Q-a by $(k, q, r, z_{\rm response})$, by hex, as
   `qsi_flips.py` does.
2. **A group's place.** Its sub-interval's `z_max` and `z_min`. The nearest declared point is taken from the row's
   `partition.declared_points`, with its factor. "Touches a point" means a sub-interval edge equal to a declared
   point's $z$ under the same rounding the partition used. Say what that rounding is, from `build_partition`.
3. **Cycles.** $|\theta(z_{\min})-\theta(z_{\max})|/2\pi$, from the group's own phase in the replay (§3). It is not
   estimated from $k$.
4. **The sample for §3.2.** Choose it by a rule written here, from the keys alone, before any value or error is
   looked at. A rule that fits:
   - from the 65 rows, sorted by $(k, q, r, z_{\rm response})$ as hex, each $k$'s rows in turn, take the first
     row of each (point, side, factor) class, and stop at 12 rows;
   - as controls, take 4 rows of the 666 True→True rows that gained edges, by the same rule.

   State the classes and the count each yields.
5. **"Honest"** is B2-AT-HEAD §7.2's rule. A call is honest when $|{\rm value}-{\rm ref}|+{\rm scatter}$ is at
   most its declared error. It is dishonest when $|{\rm value}-{\rm ref}|-{\rm scatter}$ exceeds it, and between
   otherwise. The scatter is the reference's four readings' spread. Quote the rule in `rules.md`.
6. **The expectations**, fixed here before the references are taken (P-26):
   - every failing group in a sub-interval that touches a declared point;
   - failing groups' values honest, or within the row's request;
   - every sampled row's total within its request.

   A failed expectation is reported, not explained away.

---

## 2. Part 1 — the readings (no replay)

Read `var/handover-24/readings/Q-a.jsonl.gz`, `Q-b.jsonl.gz` and `L-a.jsonl.gz` with successors of the review's
scripts, under `var/handover-26/scripts/`. These need no store, no factory and no tree but Python.

1. **Every group of every row:** its sub-interval's $z$ bounds and width in $\log(1+z)$, nearest point, factor and
   side, `converged`, `abserr`, `value`, `regions`, `evaluations`, `elapsed`, `stationary_points`, `window_pieces`
   and `guarded_regions`. Write them as one table, `out/groups_Q-a.csv` (gzipped if over 2 MB), and the same for
   Q-b.
2. **Q1's location part.** The 76 failing groups by point, side and factor, and by sub-interval width. Is every
   one at a point?
3. **Q6.** For each of the 27 False→True rows: the failing groups in Q-b, and what their $z$ range holds in Q-a.
   For the 11 False→False rows, the same in one table.
4. **Q7.** Per declared point and $k$: the sub-interval just above it and the one just below, in the same row.
   For each, evaluations and regions per unit $\log(1+z)$, as a ratio above/below over all rows. Give the median,
   quartiles and maximum, and set them beside prompt 19's 0.23–78.9. LambdaCDM's L-a gives the baseline for a row
   with no points.
5. **The atol shares.** Per failing group: its share, $\mathrm{atol}_{\rm sub}/n_{\rm groups}$ as
   `phase_group_Levin_integral` forms it, against the shares of the row's other groups. Where the stored metadata do
   not hold a share, it is recomputed in §3's replay, and this item says so.

---

## 3. Part 2 — the replay and the references

### 3.1 The replay

A Ray-free replay of a stored Q-a row at the dispatch SHA, by successors of `levin-phase-floor` 09's worker. The
replay has three jobs:
- rebuild the row's integrand from the store;
- recompute the row, and check that its `total`, `total_abserr`, both flags and every group's `value` and
  `abserr` **equal the stored ones bit for bit**;
- capture each group's Levin call in `filon_reference`'s format, with its atol share, its `knots_supplied`, and its
  phase at the sub-interval's ends.

Run it first on two control rows, and save the timings. **A row that does not reproduce bit for bit is a stop.** It
means the Gate's value-neutral list is wrong, or the replay is not production's call.

Then replay all 65 rows, without references, for Q1's cycles and §2 item 5's shares. Say whether every failing
group received knots. A failing group with none bears on `[08-…]`.

### 3.2 The references

For the sample of §1 item 4 (12 rows and 4 controls):
- **every group call of every sub-interval that touches a point**, and the failing groups wherever they are;
- **two references per call:**
  - (a) the same Levin call at $\mathrm{rtol}/100$ and atol share $/100$, as a cheap screen;
  - (b) `tools/filon_reference.py`, the route its docstring gives for the phase (A for a Bessel block, B for a
    cosmological group), four readings, its own verdict recorded.

  Where (a) and (b) disagree by more than (b)'s scatter, (b) is the reference, and the disagreement is reported.

Score each call by §1 item 5's rule. Each sampled row's true total error is the sum over its referenced calls of
(value − reference), plus the declared errors of the calls not referenced, added in quadrature and stated
separately. It is set against `total_abserr` and against the request.

**Before the run:** a projection from the two control rows' timings, in the log. A projected run over 30 minutes is
registered: campaign `handover`, prompt `26`, slug `refs-qcd`, detached, with its manifest written first and
`--cpus 6` or fewer worker processes (the Mac Studio's convention). Verify in one check that it started, and end the
turn (CLAUDE.md rule 4). A projected run over 6 hours is a stop: the sample is then cut to fit, by the rule's own
order, and the cut is reported.

---

## 4. What this prompt does not do

- No production change. Not `QuadSourceIntegral.py`, `AdaptiveLevin/`, `build_partition`, the flags or their
  docstrings. A remedy is 26R, with its own rehearsal pair (CLAUDE.md rule 7).
- No build, no Ray, no lock, no store written. Prompt 24's stores are read-only, checked by their hashes before and
  after.
- No reference at the before tree. Q6 is answered from the readings.
- It does not re-score prompt 24's P3, or re-open its certificate.
- It recommends no remedy, and no flag for consumers to read. Q4 and Q8 state facts and options.

---

## 5. What to write down

Under `var/handover-26/`, copied back to the laptop by the orchestrator:

- **`verification.md`**, which becomes `docs/handover/QCD-LEVIN-AT-POINTS.md`. It opens with Q1–Q8, each a direct
  numeric answer traced to an output. Then:
  - the tables of §2;
  - the references of §3.2, one line per call (row, sub-interval, group, value, reference, true error, declared
    error, share, request, verdict);
  - P-26 against the outcome, one line each;
  - what this does not cover: three $k$ and `zend 250`, as prompt 24's scope; no before-tree references.
- **`state/`** (`rules.md` and the sample), **`scripts/`** byte-identical to what ran, **`out/`** with each output
  naming its tree, store and reading by SHA-256, and **`runs/`**, the registered run's manifest, status and logs.
- **`log.md`**, which becomes `logs/26-levin-at-qcds-declared-points.md`, in README §5.1's form. Every deviation is
  classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.
- **`issues.md`**: anything found and not acted on.

Files over 2 MB stay on the Mac Studio, listed with SHA-256 and size in `KEPT_ON_MAC_STUDIO.txt`. The copied scripts
are records. If they are not `black`-clean, the orchestrator adds `docs/handover/qcd-levin/scripts/` to
[`docs/UNFORMATTED_RECORDS.md`](../../docs/UNFORMATTED_RECORDS.md) in the records commit.

---

## 6. Acceptance

1. The Gate held, and its outputs are in the log.
2. `rules.md` predates every listing and reference. Its SHA-256 is in the log.
3. Every Q-a row replayed reproduces its stored values bit for bit.
4. Q1–Q8 are answered, each traced to an output.
5. The sample is the rule's. Every sampled call has both references, or the reason one is missing.
6. Prompt 24's stores and readings are byte-identical before and after. `find var -newer <marker>` lists only
   `var/handover-26/` and the registered run's directory.
7. The registry lists the run `done`, and nothing `running`.

**How the issues move** (the orchestrator's records commit, on the evidence):
- `[24-qcds-re-match-edges-…]` is **closed** if every sampled row's total is within its request and no failing group
  is dishonest beyond its row's request. It is then closed with Q4's statement of what the flag means. Otherwise it
  is **narrowed** to what Q8 lists, and the user chooses 26R or not.
- `[19-levins-work-…]` is **closed** with Q7's numbers if the user accepts the cost they show. Otherwise it is
  narrowed to them. Either way, its "not measured in a real `QuadSourceIntegral`" is answered.
- `[08-quadsource-knots-…]` gets a dated note only if §3.1 found a failing group with no knots.

---

## 7. Stop conditions, the log, the board

**Stop and ask** if:
- the Gate fails;
- a replayed row does not reproduce its stored values bit for bit;
- a capture needs a change to production code, or to `datastorekit`, which is never patched here (CLAUDE.md);
- anything needs Ray, the lock, a build or a write outside `var/handover-26/` and its run directory;
- the projection exceeds 6 hours even after the sample is cut;
- a reference's readings disagree beyond its own scatter in more than a quarter of the calls.

A dishonest call, or a failed expectation, is **not** a stop. It is the finding, and it is reported.

**The records commit** is the orchestrator's, on the laptop, in one commit by explicit path:
- `docs/handover/QCD-LEVIN-AT-POINTS.md`, and the records under `docs/handover/qcd-levin/`;
- the log;
- the board: 26's row and item, and §3/§4 as §6 says;
- `levin-phase-floor`'s board, if `[08-…]` gets a note;
- `docs/OPEN_ISSUES.md`, with the count and date corrected by counting;
- `orchestrator/README.md`'s row for 26;
- `docs/UNFORMATTED_RECORDS.md`, if the scripts need it.

Commit messages per `CLAUDE.md`. No push without the user's word.
