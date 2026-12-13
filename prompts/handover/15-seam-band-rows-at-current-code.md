# Prompt 15 — the seam-band rows the oracle disagrees with, at A3 v2's code and at today's

**Campaign:** [`README.md`](README.md) · **Board item:** **15**, outside workstreams A–E. It answers
the one open question that would put a production build before E1 ·
**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-13, on the user's decision of the same day: a read-only look at
`[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`'s rows, run beside prompt 14,
before deciding whether `handover`'s next production build goes in before E1.
**Where it runs:** on the Mac Studio, in a Claude Code session there, as 11 did. **It commits
nothing there.** Everything it writes is under `var/handover-15/`. Orchestrated on the Mac Studio
([`orchestrator/prompt-15.md`](orchestrator/prompt-15.md)); the records commit is made on the
laptop.
**Uses:** no Ray, no lock, no store write, no pipeline code. SQLite `mode=ro` on A3 v2's primary
and four shards; `json` reads of `levin-phase-floor` 08's census records.
**Closes, in the records commit, if §4's acceptance item 4 holds:**
`[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`. **Otherwise narrows it.**
**Recommended model:** **Opus**. Mostly a census, but §2's bounds are read off other records
before the rows are seen, and that needs care.

**Read first.** Every path is read at the dispatch SHA.
1. This board's §3: `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`, the reason
   for this prompt.
2. [`docs/handover/A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §5, above all
   §5.4 (the population) and **§5.6** (the oracle comparison, its strata, and what it says it
   cannot separate). [`docs/handover/a3-v2/seam/scripts/seam_census.py`](../../docs/handover/a3-v2/seam/scripts/seam_census.py):
   how a row's $k$, $q$, $r$, $z_{\rm response}$, `total`, `analytic_rad` and `metadata` are read
   from A3 v2 with `sqlite3` and `json` alone. This prompt's reader follows it.
3. [`docs/handover/SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §0 and §1: the seam's
   residue on the realistic fixture, $D$ per shape and rung, as a fraction of $N$. One of §2's
   bounds is read from it.
4. `levin-phase-floor` 08's census, which re-evaluated **every** A3 v2 row at 08's code:
   - [`docs/levin-phase-floor/08/census/verification.md`](../../docs/levin-phase-floor/08/census/verification.md)
     and [`KEPT_ON_MAC_STUDIO.txt`](../../docs/levin-phase-floor/08/census/KEPT_ON_MAC_STUDIO.txt);
   - [`docs/levin-phase-floor/07d/census/scripts/harness.py`](../../docs/levin-phase-floor/07d/census/scripts/harness.py)'s
     docstring, and `worker.py`'s `summarise_result` and `summarise_stored`: what a unit
     rebuilds in-process and what it records;
   - [`docs/levin-phase-floor/08/factfinding/scripts/index_d.py`](../../docs/levin-phase-floor/08/factfinding/scripts/index_d.py)'s
     docstring: `rows.jsonl`, one line per unit, the census's result by hex.
5. `ComputeTargets/QuadSourceIntegral.py`: the docstring of `evaluate_QuadSource_integral`, and how
   `analytic_rad` is formed. It is a constant-$w$, $b = 0$ oracle. Its own deficit on LambdaCDM
   grows towards matter–radiation equality (§5.6 of the verification).
6. Campaign [`README.md`](README.md) §0.4 and §5; `CLAUDE.md`, "Long-running jobs — the run
   registry".

**Gate** (check, and save to `out/gate_15.txt`):
- the dispatch commit is on `origin/handover-remedial`, and the Mac Studio's checkout is at it
  (the laptop orchestrator fast-forwards it; this prompt runs no git command that writes);
- `git status --short` is empty;
- on the Mac Studio, `./venv/bin/python -m runregistrykit list` shows nothing `running` or stale;
- `./venv/bin/python -m runregistrykit store show var/datastores/handover-A3-v2-lambdacdm.sqlite`
  gives A3 v2, fingerprint `0e32f24a…`;
- `var/levin-phase-floor-08/factfinding/state/index/rows.jsonl` hashes `5e608395…`, and its
  `header.json` names the census checkpoint
  `var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl` at `8817b441…`, which
  hashes so;
- there is no `var/handover-15/`.

---

## 0. Why this exists

In A3 v2's seam band ($z_{\rm response} > 10^5$, 6080 rows), $|{\rm total}/{\tt analytic\_rad}-1|$
has a median of $5.3\times10^{-4}$ and a maximum of **96.9** (verification §5.6). Nobody has
looked at those rows. They might be rows where `analytic_rad` passes close to a zero of its
oscillation, which would make the ratio large while `total` is fine. Or they might be the worst
stored `total`s on the grid.

**Why it matters now.** E1 and E2 tune the hand-over depth against terms of $10^{-4}$–$10^{-3}$ of
$N$, measured on three fixture shapes. If real seam-band rows carry errors of order one from some
other cause, tuning under them is README §2 (b)'s masking argument again. So the answer decides
whether `handover`'s next production build goes in before E1. **This prompt does not decide
that.** It gives the user the evidence.

**Why no build is needed to answer it.** `levin-phase-floor` 08's census re-evaluated all 9280 of
A3 v2's `QuadSourceIntegral` rows, at both `rtol = 1e-7` and `1e-8` (18,560 units), at 08's code,
Ray-free, from A3 v2's stored inputs. Its index `rows.jsonl` holds each unit's `total`,
`total_abserr`, `total_converged` and `analytic_rad`. **08's code computes what today's does**:
08a–08c changed text only, and 09 added two row-level columns and changed no value, as its
`CLAUDE.md` rule 7 pair (R35 against R34) certified. The census's code is after B1. So each A3 v2
row exists twice: as stored, before B1 and before every `levin-phase-floor` change; and as
re-evaluated at today's computation.

**What the census is not.** It is not a build. It read A3 v2's stored numeric rows and re-ran some
producers and consumers in-process. §1 step 2 establishes which, from the harness and its records,
so that the report says exactly what "today's code" covers.

---

## 1. Steps

Make `var/handover-15/{out,scripts,state}`. Save every command and its output. Run commands with
variable arguments through `bash`. Scripts are `./venv/bin/python -I`, `sqlite3`, `json`, `math`
and `numpy` only; nothing from the pipeline is imported.

1. **The Gate.**
2. **What the census rebuilt.** From `harness.py`, `worker.py`, the census's `verification.md` and
   one unit's record in the checkpoint, state which objects each unit **rebuilt in-process at 08's
   code** (`QuadSource`, the WKB producers, `GkSource`, `GkSourcePolicyData`, the transfer
   functions' consumers) and which it **read from A3 v2 as stored** (the numeric $T_k$ and $G_k$
   rows, the grids). Quote the lines. Write it to `state/census_scope.md`. If you cannot establish
   it from the records, stop and ask.
3. **The join.** Read every A3 v2 `QuadSourceIntegral` row (the reader of Read first item 2):
   shard, serial, $k$, $q$, $r$, $z_{\rm response}$, `total`, `total_abserr`, `total_converged`,
   `analytic_rad`, and from `metadata` the partition's sub-intervals (regime, method,
   `clamp_gaps_log1pz`) and `analytic`'s `abserr` and `converged`. Join `rows.jsonl` on its `row`
   field (`<shard>-<serial>`), separately for `rtol_s` `1e-7` and `1e-8`. **Checks**, each a stop
   if it fails:
   - 9280 A3 v2 rows; 9280 census units at each `rtol`, each `done`; the join one to one;
   - for every unit, the census checkpoint's stored-row record (`summarise_stored`'s `total`)
     equals A3 v2's `total` bit for bit, so the join pairs a row with its own re-evaluation.
   Record how often the census's `analytic_rad` differs from A3 v2's, and by how much.
4. **`state/rules.md`, before any row is listed.** Write §2's definitions and fill in its two
   bounds from their sources, with the numbers and where each came from. Hash it into the log.
   **Compute no listing, ranking or class before it exists.** The distributions §2 needs for the
   bounds (decade percentiles over all rows) may be computed first, and their script saved.
5. **The listing.** By §2, at three trees: **A** (A3 v2 as stored), **H7** (the census at
   `1e-7`) and **H8** (at `1e-8`).
6. **The classes and the table** (§3).

---

## 2. The definitions (copied into `state/rules.md`)

For a seam-band row at one tree, with that tree's `total` and `analytic_rad`:
- $\rho = |{\rm total}/{\tt analytic\_rad} - 1|$, 11's statistic, kept for continuity;
- $\delta = |{\rm total} - {\tt analytic\_rad}|$;
- **the local envelope** $E$: the largest $|{\tt analytic\_rad}|$ among the row and the rows of the
  same $(k, q, r)$ at the two $z_{\rm response}$ nodes on each side of it, by position in that
  triple's list ordered by $z_{\rm response}$ (fewer at the ends; record the count). $E$ is from
  the same tree. Matching is by stored identity (serials), never by comparing floats recovered
  from $\log(1+z)$;
- $\sigma = \delta / E$.

**The listing:** every seam-band row with $\rho > 0.1$ at A or at H7, and the 20 largest $\sigma$
at A and at H7. One list, the union, each row reported at A, H7 and H8.

**The bound $\tau$, per decade of $z_{\rm response}$**, fixed in `rules.md` before the list is
read. It is a conservative statement of what a sound row may carry there:
$$\tau = 10\times\max\big(\tau_{\rm seam},\ \tau_{\rm oracle}({\rm decade})\big).$$
- $\tau_{\rm seam}$: the largest $|D|/|N|$ over every shape and rung of SEAM-RESIDUE.md §1, with
  $|N| = 9/8$ (§1's $D$ is in units of $N$; its largest is `together` 980's
  $3.623\times10^{-3}$). It is the seam's whole residue on the realistic fixture, the largest error
  the seam is known to carry.
- $\tau_{\rm oracle}$: the 99th percentile of $\rho$ at A over the decade's rows with **no Levin
  sub-interval** (verification §5.6, stratum 0). Those rows do not touch the seam; what they
  carry is the oracle's own deficit and the smooth quadrature's error. **In a decade with fewer
  than 20 such rows** (on verification §5.6's counts, every decade below $10^{10}$: $10^9$ has 12),
  $\tau_{\rm oracle}$ is the 99th percentile of
  $\sigma$ at A over **all** the decade's seam-band rows, and the decade is marked `*`
  **oracle-limited**: there the bound is read off the population it judges, which is weaker, and
  the table says so.
- The factor 10 is the margin: the bound is meant to be generous, and it is stated rather than
  tuned.

**The classes**, at each tree:
- **N — near a zero of the oracle:** $\sigma \le \tau$, and either
  $|{\tt analytic\_rad}| \le E/10$ or `analytic_rad` changes sign between the row and a neighbour.
  `total` is fine; only the ratio is large.
- **D — a deviation:** $\sigma > \tau$. `total` is further from the oracle than the seam and the
  oracle explain.
- **U — unresolved:** neither. Reported with its numbers, not argued into N or D.

---

## 3. What to report

**`out/rows_15.csv`** (the listing; one line per row with shard, serial, $k$, $q$, $r$,
$z_{\rm response}$, decade, and at each of A, H7 and H8: `total`, `analytic_rad`, $\rho$,
$\delta$, $E$, $\sigma$, class, `total_abserr`, `total_converged`), and **`out/seam_rows_15.txt`**:
1. **The census's scope**, from step 2, in three lines.
2. **The bounds** of `rules.md`, per decade, with their sources.
3. **Counts:** by decade, the rows listed and their classes N / D / U at A, H7 and H8.
4. **Every row with $\rho > 1$ at A** (the 96.9 and the 20.5 among them): its class at A and at H7,
   and its $\sigma$ at both.
5. **Every D row at H7**, with the records that bear on it, stated and not explained:
   - `total_converged` and `total_abserr` against $\delta$;
   - the move from H7 to H8 against the two `total_abserr`s (a row that moves beyond them is
     quadrature-limited);
   - `analytic`'s `abserr` and `converged` at A (is the oracle itself unconverged?);
   - A's clamp gaps and the number of oscillatory factors in its last Levin sub-interval;
   - from the census checkpoint's record of the unit (3.8 GB; stream it, one line at a time): the
     group calls' maximum depth and regions, from `calls`, and the partition's `handover` record
     if the record holds one. At the planning check a unit's `result` held no partition; say
     where you found it, or that it is not recorded.
6. **Beside verification §5.6:** the seam-band median and maximum of $\rho$ at H7 and H8, and
   §5.6's stratum-0 median, re-taken at H7.

**`out/verification.md`**, written as a new document `docs/handover/SEAM-BAND-ROWS.md`, with links
relative to `docs/handover/`: what was run, the Gate, the scope, the bounds, the tables above, and
**what this settles and what it does not**. It recommends nothing about the build.

**`out/issues.md`**, for anything found and not acted on.

---

## 4. Acceptance

1. The Gate holds; the census's scope is stated from its records.
2. The join holds for all 9280 rows at both `rtol`s, the stored totals bit for bit.
3. `state/rules.md` exists before any listing (its mtime and its hash in the log), and every bound
   in it names its source.
4. **For the closing of `[11-…]`:** at H7 every listed row is N, or every D and U row is reported
   with the records of §3 item 5. If any row is D or U at H7, the issue is narrowed to those rows,
   not closed.
5. A3 v2, its sidecar, the census's run directory and Part D's index are byte-identical before and
   after (their SHA-256 in `state/`).

---

## 5. Stop conditions, the log, the records

**Stop and ask** if:
- the Gate fails;
- the census's scope cannot be established from its records;
- the join fails anywhere, or a stored total is not bit-identical;
- a bound's source does not hold what §2 says it does;
- anything needs Ray, the lock, a store write, a git command that writes, or pipeline code.

**The log:** `var/handover-15/log.md`, in `qcd-background-audit` README §5.1's form, with every
deviation classified. It lands as `logs/15-seam-band-rows-at-current-code.md`.

**The records commit** is the laptop orchestrator's, after the review: `var/handover-15/`'s `out/`,
`scripts/` and `state/` to `docs/handover/a3-v2/seam-rows/` (a CSV over 2 MB gzipped, with its
SHA-256); `SEAM-BAND-ROWS.md`; the log; the board's row and item for 15, and `[11-…]` closed or
narrowed per acceptance item 4; `docs/OPEN_ISSUES.md` corrected by counting; anything
`issues.md` opens. The scripts are records, left as run; if they are not `black`-clean, the
orchestrator asks the user before listing `docs/handover/a3-v2/seam-rows/scripts/` in `CLAUDE.md`.
