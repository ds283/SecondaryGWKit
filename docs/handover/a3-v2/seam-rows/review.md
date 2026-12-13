# Review: `handover` prompt 15, the seam-band rows at A3 v2's code and at today's

**Orchestrator:** the Mac Studio session (`mps026298.phys.susx.ac.uk`), on Claude Opus 5.5, 2026-12-13.
**Review rules:** `prompts/handover/orchestrator/prompt-15.md` §3.
**Dispatch SHA:** `c9a59b066dfcdace110d51ffd343a1250e47617f`.
**Agent:** one fresh-context Opus subagent. It asked no question and did not stop.

My readers and their outputs are in [`review/`](review/), with their SHA-256 in `review/SHA256SUMS`. None of them
imports the agent's scripts or the pipeline. Each opens A3 v2 `mode=ro`.

## Verdict

**PASS on checks 2–8. Check 1 holds for the agent, but one item is put to the user.**

- **The agent stayed in scope.** `HEAD` is the dispatch SHA and `git status --short` is empty. Under `var/`, the agent
  wrote only `var/handover-15/`.
- **But `find var -newer <marker>` also lists three other paths.** They are three `levin-phase-floor` stores (R30, R31
  and R32) retired by `runregistrykit store retire` between 09:07:36 and 09:08:58 UTC. That was 17–32 s after the
  marker, and two minutes before the agent's first output.
  - Their sidecars record the retirement as levin-phase-floor's close, on the user's word of 2026-12-13, run from a
    worktree at `0f4f04df`.
  - That worktree is not this checkout's: `git worktree list` shows only the main checkout.
  - It is a write from outside this dispatch, and it touches none of prompt 15's inputs. I have not ruled on it; it is
    the user's to rule on, as prompt 03's check 5 was.

## The Gate, re-read before dispatch (note §1)

The full output is in `review/orch_gate.txt`, taken at 09:07:59Z.

| Item | Result |
|---|---|
| `HEAD` | `c9a59b066dfc…` |
| `git status --short` | empty |
| `origin/handover-remedial` | `c9a59b06` by `rev-parse`, by `branch -r --contains` and by `ls-remote`, with no fetch |
| `runregistrykit list` | 145 runs, 145 finished; none `running` or stale |
| `store show` | A3 v2, fingerprint `0e32f24a2dc2f4c9…`, `problems: none` |
| `rows.jsonl` | `5e608395…`, 18,560 lines |
| `header.json` | names the checkpoint at `8817b441…` |
| checkpoint SHA-256 | `8817b441…` (`review/orch_inputs_before.txt`) |
| `var/handover-15/` | absent |
| free disk | 59 GiB |

- **Marker:** a scratchpad file was touched at 2026-12-13 09:08:26.35 UTC, immediately before the dispatch.
- **Input mtimes and sizes before dispatch:** 207 files, in `review/orch_mtimes_before.txt`.

## Check 1: scope

```
$ git rev-parse HEAD; git status --short
c9a59b066dfcdace110d51ffd343a1250e47617f
(empty)
$ find var -newer <marker> -not -path 'var/handover-15*'
var
var/datastores
var/datastores/levin-phase-floor-07b-r31.manifest.json
var/datastores/levin-phase-floor-07c-r32.manifest.json
var/datastores/levin-phase-floor-07a-r30.manifest.json
```

- **The three manifests.** Each sidecar's `retired` block reads:
  - `state retired`, with `when` 09:08:43, 09:08:51 and 09:08:58 UTC;
  - `git_head 0f4f04df`, fingerprint `matched`;
  - reason: "levin-phase-floor close, on the user's word of 2026-12-13: superseded rehearsal store … retired from a
    worktree at 0f4f04df, the parent of 09's 5573c5e8, whose code declares the store's columns";
  - history: `create` at 09:07:36, 09:07:42 and 09:07:46 (`git_head c9a59b06`), then `retire`.
- **The stores' database files are gone.** That is what `store retire` does; the sidecars are left as the records.
  The mtime diff is in `review/orch_mtimes_after.txt`.
- **The agent did not do this.**
  - The retirement ended at 09:08:58Z. The agent's first output, `gate_absent_before_mkdir.txt`, is at 09:10:55Z.
  - `var/handover-15` names R30–R32 nowhere except the registry listing in `gate_15.txt`.
- **`var/handover-15/`** holds 58 paths newer than the marker, and nothing else of the agent's is outside it.

**Verdict:** holds for the agent; the literal criterion is broken by an outside write, which is put to the user.

## Check 2: the inputs are unchanged

```
$ shasum -a 256 <A3 v2's 5 files> <sidecar> rows.jsonl header.json checkpoint.jsonl   # before 09:08, after 09:4x
diff: identical (review/orch_inputs_before.txt, review/orch_inputs_after.txt)
$ stat mtimes and sizes of A3 v2, its sidecar, the census run directory and Part D's index
identical for all of them (the only differences are R30–R32, check 1)
$ diff state/protected_before.txt state/protected_after.txt; diff … protected_final.txt
identical (164 lines; 160 files)
-journal, -wal, -shm files in var/datastores: 0
```

- **`store fingerprint` without `--write`, at `HEAD`, exits 1 and reads nothing** (`review/orch_fp.txt`). A3 v2
  predates the columns this code declares:
  - `theta_residual` on `TkWKBValue`, `GkWKBValue` and `GkSourceValue`, added in `dc9d28cb`;
  - `numeric_quad_converged` and `total_within_request` on `QuadSourceIntegral`, added in 09's `5573c5e8`.
- **At `0f4f04df` it also refuses**, on the `theta_residual` columns (`review/orch_fp_0f4f.txt`).
- **At `9f66622d`, the parent of `dc9d28cb`, it reads the store.** I extracted that tree's code into my scratchpad by
  `git archive 9f66622d -- <code dirs> | tar -x`, which writes nothing to the repository. Run from there:
  ```
  $ ./venv/bin/python -m runregistrykit store fingerprint var/datastores/handover-A3-v2-lambdacdm.sqlite --runs-root var/runs
  digest:   0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56     (exit 0)
  ```
  The store's SHA-256 were unchanged after both runs.

**Verdict: PASS.** The fingerprint is `0e32f24a…`. It was taken from a tree that can read the store, because `HEAD`
cannot.

## Check 3: the census's scope

- **`state/census_scope.md` quotes these lines, and I read each against the committed scripts:**
  - `harness.py` 63–66 (the `compute_QuadSource_integral.remote` stand-in), 31–37 (the producer stand-ins) and 74–75
    (read-only, `ReadOnlyMiss`);
  - `rerun.py` 5–11 (producers re-run from A3 v2's stored initial data);
  - `prov.py` 268–271 (route B, 06's certified scratch copy);
  - `worker.py` 666 (`"partition": …` in `summarise_result`).
- **The scripts' SHA-256 equal those the checkpoint record names:** `harness.py` `17f66120…`, `rebuild.py`
  `dd6aafca…`, `rerun.py` `6efcfa11…` and `worker.py` `a2e598e7…`.
- **The docstring agrees with the statement.** It says the census stood in `compute_QuadSource_integral`,
  `WKB_phase_function`, `assemble_GkSource_values` and `apply_GkSource_policy`, ran each in-process, and wrote no
  store. So the census rebuilt `QuadSourceIntegral`, `QuadSource`, the WKB producers, `GkSource` and
  `GkSourcePolicyData`, and the transfer-function consumers. It read the numeric $T_k$ and $G_k$, the WKB initial data,
  the grids and the background as stored, through the certified copy.
- **The partition is recorded only in the worker pickles' `result_full`, not in the checkpoint.** That agrees with the
  note's planning fact.

**Verdict: PASS.**

## Check 4: the join

The seed was written down before any selection (`review/orch_seed.txt`, 09:09:58Z): `SEED = 1513`. It picks:
- the seam-band row of largest ρ at A;
- the largest ρ at A in decade $10^8$, which is the 20.5 row. The amendment at 09:10:07Z, made before any selection,
  says why;
- 8 more by `random.Random(1513).sample`.

`review/orch_check4.py` reads A3 v2, `rows.jsonl`, and the whole checkpoint, streamed:

```
A3 v2 rows: 9280
units at 1e-7: 9280; keys equal A3 v2's: True
units at 1e-8: 9280; keys equal A3 v2's: True
units not done: 0
seam-band rows 6080; rho max 96.93742445621533 at (0, 33627); 1e8-decade max 20.523703811772336 at (1, 10932)
checkpoint tree-h records: 18560 {'1e-7': 9280, '1e-8': 9280}
checkpoint keys equal A3 v2's: {'1e-7': True, '1e-8': True}
stored.total mismatches (hex string or bits): 0
```

The ten rows, with A3 v2's `total` and the checkpoint's `stored.total` at both rtols, all bit-equal:

```
0-33627  z=1.1040e+10 rhoA=96.94    A=0x1.958dad057243cp-64   ck7=ck8=same  H7=-0x1.f5ea644a12e80p-71
1-10932  z=2.3041e+08 rhoA=20.52    A=-0x1.45477d9cb3440p-73  ck7=ck8=same  H7=0x1.0cf3c1cc0f8b8p-77
2-33399  z=1.9199e+11 rhoA=0.05868  A=0x1.2964712aff0adp-65   ck7=ck8=same
3-34085  z=1.7445e+05 rhoA=0.004845 A=0x1.11d727c32d788p-74   ck7=ck8=same
1-20364  z=5.2926e+12 rhoA=5.1e-06  A=-0x1.778430078d0b7p-51  ck7=ck8=same
0-12691  z=1.5919e+06 rhoA=5.1e-04  A=-0x1.584ded7da6c8cp-54  ck7=ck8=same
1-10846  z=3.6545e+09 rhoA=0.05897  A=0x1.a3283694f93fep-67   ck7=ck8=same
1-20655  z=1.1040e+10 rhoA=0.002741 A=-0x1.8665b298c111dp-56  ck7=ck8=same
0-33958  z=6.3400e+06 rhoA=0.08584  A=-0x1.0160463a02871p-70  ck7=ck8=same
3-7      z=1.0099e+15 rhoA=6.5e-07  A=-0x1.ebe5ccf83041fp-65  ck7=ck8=same
```

The full lines are in `review/orch_check4.txt`.

**Verdict: PASS.** The join is one to one at both rtols. The stored total is bit-identical on all 18,560 units, not
only on the ten.

## Check 5: `rules.md` came first

- **`state/rules.md`** has mtime 2026-12-13 09:19:33.48Z and SHA-256 `5f1549498fd0…`. That equals the hash in
  `log.md` (line 181) and in `out/rules_hash_15.txt`.
- **The outputs written before it** are `gate`, `step2_*`, `step3_*`, `join_15` (09:16), `distributions_15` (09:18)
  and `tau_15` (09:19:01). None is a listing, ranking or class. They hold counts, percentiles and the bounds, which
  prompt §1 step 4 allows.
- **The first listing,** `rows_15.csv` and `listing_15.txt`, is at 09:20:37.9Z.
- **Each bound names its source.** τ_seam names SEAM-RESIDUE §1 and §3 Table 2, with HANDOVER-B1 §2 for $N$.
  τ_oracle names `distributions_15.txt`, whose no-Levin counts reproduce §5.6's.
- **τ_seam, re-derived by me** from SEAM-RESIDUE.md §1: the largest $|D|$ is `together` 980's $+3.623\times10^{-3}$,
  and Table 1 is "N + 9/8", so $|N| = 9/8$. That gives τ_seam = $3.2204\times10^{-3}$, which equals `rules.md`'s.
- **τ_oracle, re-derived by me** (`review/orch_check56.txt`):
  ```
  decade 1e10: n=576 n0=85 p99 rho_A(no Levin) = 0.0003228607236430432     (rules.md: 3.2286e-04)
  decade 1e5:  n=576 n0=0  p99 sigma_A(all)    = 0.9251336901754252        (rules.md: 9.2513e-01, the 1e5* row)
  my tau per decade: 9.25134, 8.30258, 8.12376, 9.59132, 7.89016, then 0.0322044 for 1e10 to 1e16   (rules.md: same)
  ```

**Verdict: PASS.**

## Check 6: the classes

`review/orch_check56.py` is my own reader. It builds the triples by stored serials, orders them by stored `z`, takes a
window of ±2 nodes, and applies §2's classes with my own τ. The five rows are:
- the 96.9 row;
- the 20.5 row;
- 2-21499, the maximum ρ at H7;
- one D row and one U row at H7, drawn by `Random(1513)` from `rows_15.csv`'s classes.

```
0-33627 A : rho=96.94  E=2.054359e-18 sigma=4.223917e-02 class=D | agent same | agree=True
0-33627 H7: rho=0.0724 E=2.054359e-18 sigma=3.154735e-05 class=N | agent same | agree=True
1-10932 A : rho=20.52  E=2.208634e-21 sigma=6.403192e-02 class=N | agent same | agree=True
1-10932 H7: rho=0.00893 E=2.208634e-21 sigma=2.786013e-05 class=N | agent same | agree=True
2-21499 A : rho=17.77  E=1.363446e-19 sigma=2.494235e-02 class=N | agent same | agree=True
2-21499 H7: rho=20.17  E=1.363446e-19 sigma=2.830695e-02 class=N | agent same | agree=True
2-33459 A : rho=1.041  E=3.586528e-19 sigma=3.233293e-01 class=D | agent same | agree=True
2-33459 H7: rho=1.039  E=3.586528e-19 sigma=3.228386e-01 class=D | agent same | agree=True
2-21744 A : rho=1.029  E=6.109603e-22 sigma=8.397758e-01 class=U | agent same | agree=True
2-21744 H7: rho=1.021  E=6.109603e-22 sigma=8.335130e-01 class=U | agent same | agree=True
class disagreements over all 824 listed rows x {A,H7}: 0
my class counts over the whole seam band at H7: {'U': 2389, 'N': 3649, 'D': 42}   (class_all_15.txt: 3649 / 42 / 2389)
```

"Agree" means the same class, and E and σ equal to a relative tolerance of 1e-12.

**Verdict: PASS.** The five rows agree, and so does every listed row's class at A and H7.

## Check 7: the issue movement matches the evidence

- **Acceptance item 4 does not hold by its first branch.** 41 listed rows are D at H7 and 35 are U.
- **`issues.md` item 1 proposes that `[11-…]` narrows; it does not propose closing it.**
- **Every D and U row at H7 is in `out/seam_rows_15.txt`.** These are the 41 listed D rows, the unlisted D row 3-809,
  and the 35 listed U rows. A regex search over the file found none missing. `out/records_15.txt` holds item 5's
  records for each.
- **One headline claim, re-checked from A3 v2** (`review/orch_check7.py`). Of the 42 D rows at H7, none has
  `metadata.analytic.converged` True at A. δ_H7 exceeds A's `analytic.abserr` on exactly 1-10806 (1.778×) and
  1-10841 (1.657×), as `issues.md` says.

**Verdict: PASS.**

## Check 8: the records

- **`log.md` has every heading of `logs/11-a3-v2-seam-record.md`.** Log 11's last heading is "State handed to the next
  step". Log 15's is "State handed to the next prompt", which is `qcd-background-audit` README §5.1's own wording.
- **The log classifies 12 deviations:** 1 `STRUCTURALLY REQUIRED`, 7 `IMPLEMENTATION CHOICE` and 3
  `UNINTENDED DRIFT`. Item 12 is recorded as not being a deviation.
- **`out/verification.md` is written as `docs/handover/SEAM-BAND-ROWS.md`.**
  - Its links are `a3-v2/seam-rows/…`, `HANDOVER-B1.md`, `SEAM-RESIDUE.md` and `../../prompts/handover/README.md`.
  - The three that point outside `seam-rows/` resolve from `docs/handover/`.
  - Each `a3-v2/seam-rows/…` target exists under `var/handover-15/`.
- **`out/issues.md` exists.**
- **Nothing recommends a build.** A search for "recommend", "should" and "build" finds only:
  - "This document recommends nothing about the production build";
  - the census's `rebuild_*` names;
  - §"Not settled" on E1 and E2, which states what is not settled and draws no conclusion.

**Verdict: PASS.**

## Observations for the laptop's records commit (not acted on)

1. **`store fingerprint` at `HEAD` cannot read A3 v2** (check 2). Any later fingerprint of A3 v2 needs a tree before
   `dc9d28cb`. I used `9f66622d`.
2. **By the letter of §2, 2389 seam-band rows are U at H7, and 2354 of them are unlisted.** U is "neither", and a row
   with small σ that is not near a zero is U. The agent itemised all D rows and the listed U rows, which acceptance
   item 4 reads as the listing. It is recorded in `class_all_15.txt` and the log (deviation 3).
3. **Files the laptop should handle with care:**
   - `out/rows_15.csv` is 659 KB, so it needs no gzip. It matches this checkout's `.git/info/exclude` `*.csv`, so it
     must be added deliberately.
   - `tmp/joined_15.jsonl` (19.5 MB) is an intermediate and is not for commit.
   - `review/` holds this review's readers and outputs.
4. **The R30–R32 retirement** (check 1) belongs to levin-phase-floor's records, not to this prompt's.

## The report (note §3)

- **Verdict:** pass on checks 2–8. Check 1 holds for the agent, and its outside-write exception is the user's to rule
  on.
- **N / D / U counts, listed rows, by decade:**

  | Decade | A | H7 | H8 |
  |---|---|---|---|
  | 1e5* | 147 / 0 / 3 | 147 / 0 / 3 | 147 / 0 / 3 |
  | 1e6* | 105 / 0 / 9 | 105 / 0 / 9 | 105 / 0 / 9 |
  | 1e7* | 118 / 0 / 8 | 118 / 0 / 8 | 118 / 0 / 8 |
  | 1e8* | 140 / 0 / 11 | 140 / 0 / 11 | 140 / 0 / 11 |
  | 1e9* | 126 / 0 / 0 | 126 / 0 / 0 | 126 / 0 / 0 |
  | 1e10 | 20 / 83 / 0 | 65 / 38 / 0 | 65 / 38 / 0 |
  | 1e11 | 12 / 24 / 0 | 30 / 3 / 3 | 30 / 3 / 3 |
  | 1e12 | 9 / 9 / 0 | 17 / 0 / 1 | 17 / 0 / 1 |
  | **all, 824 rows** | **677 / 116 / 31** | **748 / 41 / 35** | **748 / 41 / 35** |

  Over the whole seam band, D is 172 at A and 42 at H7 and H8; the 42nd is 3-809, which is not listed.
- **The 96.9 row and the 20.5 row:**
  - **0-33627, the 96.9 row:** D at A (σ 4.22e-2, τ 3.22e-2); N at H7 (σ 3.15e-5).
  - **1-10932, the 20.5 row:** N at A (σ 6.40e-2, in the `*` decade 1e8, τ 9.59); N at H7 (σ 2.79e-5).
- **The D rows at H7:** 42 rows, re-derived independently with my reader (`review/orch_drows.py`, output
  `review/orch_drows.txt`). They are the same set as the agent's: its 41 listed rows plus 3-809, with nothing missing
  either way. Every one is D at A as well, and every one has the oracle unconverged at A. They are:
  - at $z = 1.1\times10^{10}$–$1.1\times10^{11}$, 39 in decade $10^{10}$ and 3 in $10^{11}$;
  - 41 of them with $k = r \in \{9.558\times10^7, 3\times10^8\}$ and $q \in \{10^5, 3.139\times10^5, 9.851\times10^5\}$;
  - the 42nd, 3-809, with $(k, q, r) = (10^5, 3\times10^8, 3\times10^8)$.
