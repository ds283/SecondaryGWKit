# Prompt 04 — certify, and compare the source integral

**Campaign:** [`README.md`](README.md) · **Board items:** **E5**, **E6** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-29, after 03 and D11 (`65af038cc`).
**Where it runs:** Part A on the Mac Studio, under the rehearsal lock: three builds, about 15 hours. Part B on the laptop, in a worktree, Ray-free.
**Changes production:** no. **Changes tests:** no.
**Commits:** one, of records, made on the laptop. The Mac Studio session commits nothing and writes only under `var/`.
**Closes:** `[00-the-g-rho-and-g-s-fits-disagree]` and `[03-the-knot-spacing-moves-ts-amplitude-above-1e7]`, if Part A certifies.
**Recommended model:** Sonnet for Part A, Opus for Part B and the record.

This campaign added a third cosmology and was meant to leave the other two alone. It was tested without Ray and without a store. `CLAUDE.md` rule 7 asks
for more: a build before and a build after, with every value bit-identical. This prompt makes that certificate for `LambdaCDM` and `QCD_Cosmology`, builds the first
`QCD_Consistent` store, and measures how far the source integral differs between the two QCD cosmologies.

**What the user decides from it:** whether the campaign closes, and whether `handover` 29a starts on `QCD_Consistent` (D5).

## 0. What writing this prompt found

1. **The *before* side exists and is intact.** `sound-speed-02-lcdm-after` and `sound-speed-02-qcd-after` were built at `cf34a7deb`. On 2026-12-29 their ten files on the Mac
   Studio, and the two readings made from them, had the SHA-256 recorded in [`KEPT_ON_MAC_STUDIO.txt`](../perturbation-sound-speed/certification/KEPT_ON_MAC_STUDIO.txt).
2. **Only this campaign changed production code since.** Three commits after `cf34a7deb` touch code, all this campaign's: `7c5bc232b`, `8c5abc80a` and `da59a7a78`. `main.py`, `RunDrivers/`,
   `tools/store_value_diff.py` and `requirements.txt` are unchanged.
3. **Without Ray the two trees already agree.** `perturbation-sound-speed`'s `predict_rehearsal.py dump`, run in both on the laptop, gives 86 arrays (grid, exit times, $T$, its hand-over and its Liouville–Green
   rows, on both cosmologies at the builds' own $k$). All 86 are bit-identical. $G$ and the source integral are not among them.
4. **No tree reads the other's stores,** because the new table is missing from the old ones. The readings compare all the same: on fixture stores written in each tree, `--compare` pairs every row
   the two share. It reports `QCD_Consistent_Cosmology` as a class in one reading only, and exits 1.
5. **The README's plan for the comparison does not work.** It was to compare the two QCD stores at the redshifts both hold. **They share one, $z = 250$.** Each grid is laid down from its own
   cosmology's highest redshift, so no other response redshift coincides.
6. **There is a better quantity, and it needs no common grid.** Late in time the source has died away, and `total`$/(1+z_{\rm response})$ is a free wave, $A\sin(k\tau + \varphi)$. A store then gives **one
   amplitude $A$ and one phase $\varphi$ for each $(k, q, r)$.** On `sound-speed-02-qcd-after`, `total` and `tau_Mpc` alone fit this to 7e-6 of $A$ or better in all nine modes, over the 12 rows with $z < 5000$.
   At a fixed $z$ the two cosmologies would differ mostly by $k\,\Delta\tau$, which says nothing about the source.
7. **The source integral can be solved directly, without Ray.** [`plan-checks/source_integral.py`](plan-checks/source_integral.py) solves $T_q$, $T_r$ and `total` as one set of equations, in 73 s for both cosmologies, starting $T$ and the
   integral at production's own grid nodes. It shares no quadrature, no phase and no hand-over with production. **Against the stored rows it agrees to 9.4e-5 or better up to $k(1+z)/H = 10$**, and beyond that to:
   - 6.2e-4 at worst for $k \le 2.449\times10^7$, up to $k(1+z)/H = 10^5$. The largest is a single row near $G$'s hand-over;
   - 4.9e-3 at $k = 3\times10^8$, where the rows state errors of that size themselves.

   Past $10^5$ its own phase drifts, by up to 5e-3 rad; $A$ does not feel that.
8. **Two effects on $A$ are not the equation of state's.**
   - On `QCD_Cosmology` $H$ steps by 2.0e-3 at 10 keV. That moves $A$ by up to 2.3e-3, by an amount that depends on the phase the wave has there. `QCD_Consistent` has no step.
   - Production starts $T$ 5 e-folds outside the horizon. Started at the top of the grid, $A$ is up to 2.2e-3 lower, on both cosmologies alike, and their ratio moves by at most 3.2e-4 (`direct FOLDER deep`). This is `handover`'s `[31-qcds-t-depends-on-where-it-starts]`, which is not touched here.
9. **$A$ is not quite constant at late times where $k = q = r$.** Between $z = 2\times10^4$ and 5000 it changes by +3.0e-4, −8.9e-5 and +2.7e-5 at the three $k$. The source is in resonance with $G$ where $(q + r)c_s = k$, so at $c_s^2 = 1/4$, which matter brings about
   at $z = 1.02\times10^4$ in the code's $c_s^2$. It is no fault of the integral, and it is why §2.4 reads $A$ below $z = 5000$.

### 0.1 The questions

The record opens with a direct answer to each, in this order.

| # | Question | Form of the answer | What answers it |
|---|---|---|---|
| **Q1** | Is `LambdaCDM` bit-identical? | Yes or no, the rows compared in each class, and every difference | §2.3, pair L |
| **Q2** | Is `QCD_Cosmology` bit-identical? | the same | §2.3, pair Q |
| **Q3** | Is the `QCD_Consistent` store right? | The largest difference of its `total` from the direct solution, in each range of $k(1+z)/H$, beside `QCD_Cosmology`'s | §2.4 |
| **Q4** | **How far does the source integral differ between the two QCD cosmologies?** | $\ln(A_{\rm Consistent}/A_{\rm Cosmology})$ and $\Delta\varphi$ for each of the nine $(k, q, r)$, from the stores | §2.4 |
| **Q5** | How much of Q4 is the construction of the fit, and how much each step of 03's chain? | The same two numbers for each step and for the neighbouring constructions, by mode | §3.1 |
| **Q6** | How does it go over the production range of $k$? | $\ln$ of the ratio of $A$ at the 50 production $k$, for $q = r = k$: median, largest, and where | §3.2 |
| **Q7** | What did it cost? | Wall and stage times of the three builds, beside the two earlier ones | §2.5 |

## 1. The predictions, fixed before any build

**P1. The two old cosmologies are bit-identical in every value.** The exceptions, on both pairs, are these and no others:
- the columns and keys the factories declare volatile;
- `reused` in `GkWKBIntegration`'s `metadata`, which says how Ray shared out the tasks (`[02-gkwkb-metadata-reused-is-not-declared-volatile]`; 24 and 36 rows last time, and the number is not predicted);
- one `QCD_Consistent_Cosmology` row, in the after reading only. Nothing in these stores refers to it.

**Every row pairs,** that one apart. The `QCD_Cosmology` row pairs too: `T_z_representation` is 7 on both sides, so no `--pair` is needed.

**P2. The shape of the `QCD_Consistent` store.** 1417 source redshifts, 119 response redshifts and 1062 source integrals, where `QCD_Cosmology` has 1468, 130 and 1161. No declared break point. `ep_junction_efolds` is 6
in every `TkWKBIntegration` and `GkWKBIntegration` row, and 5 on the other two cosmologies.

**P3. Its source integrals agree with the direct solution as `QCD_Cosmology`'s do** (§0 item 7): to 2e-4 up to $k(1+z)/H = 10$, and to 1e-3 from there to $10^5$ for $k \le 2.449\times10^7$. At $k = 3\times10^8$, to 1e-2.

**P4. The difference,** from the direct solution for `QCD_Consistent` and the kept store for `QCD_Cosmology`:

| $k$, $q$, $r$ [1/Mpc] | $A$ on `QCD_Consistent` [Mpc²] | $\ln$ of the ratio | $\Delta\varphi$ [rad] |
|---|---|---|---|
| 2e6, 2e6, 2e6 | 1.0444e-24 | −0.0007 | +0.0009 |
| 2e6, 2.449e7, 2.449e7 | 1.8616e-26 | **−0.0109** | −0.0060 |
| 2e6, 3e8, 3e8 | 2.5724e-28 | +0.0017 | +0.0032 |
| 2.449e7, 2e6, 2.449e7 | 2.4024e-28 | **+0.0200** | +0.0116 |
| 2.449e7, 2.449e7, 2.449e7 | 5.6825e-28 | **+0.0116** | −0.0371 |
| 2.449e7, 3e8, 3e8 | 9.6769e-30 | +0.0013 | −0.0035 |
| 3e8, 2e6, 3e8 | 1.1771e-31 | +0.0013 | +0.0101 |
| 3e8, 2.449e7, 3e8 | 1.1891e-31 | −0.0015 | −0.0147 |
| 3e8, 3e8, 3e8 | 2.4027e-31 | **−0.0321** | −0.0154 |

Good to 1e-3 for $k \le 2.449\times10^7$ and to 5e-3 at $3\times10^8$, where the stored rows are no better. So **the stores cannot show the first two differences at $3\times10^8$,** and the record must not read them as differences.

**A drop of 14 % is not expected,** though $T^2$ ends that much lower (03's step 5). That happens after 50 keV, when the source of every one of these modes has long died away.

## 2. Part A — the Mac Studio

### 2.1 Before anything

- **The user has said that the Mac Studio is free, and until when,** and that automatic macOS updates are off. The commit of this prompt is on `origin`, and the Mac Studio's checkout, which must be clean, has been fast-forwarded
  to a branch that holds it. **The checkout is not moved again until the lock is released.**
- `./venv/bin/python -m runregistrykit list`; report anything running or stale. Check for 5 GB of free disk space.
- **One detached worktree** beside the checkout, `../SecondaryGWKit-ce04`, at the commit of this prompt, with the checkout's `venv` symlinked in. `git status --short` must be empty, and
  `git diff --stat da59a7a78 HEAD -- . ':!prompts' ':!docs'` too: the code is the code the campaign landed.
- **The before side:** the SHA-256 of the ten files of the two kept stores, and of `L-a.jsonl.gz` and `Q-a.jsonl.gz` under `var/perturbation-sound-speed-02/readings/`, against `KEPT_ON_MAC_STUDIO.txt`. A mismatch is a stop.
- **The direct solution, on this machine:** `source_integral.py direct var/qcd-consistent-eos-04/direct`. It must reproduce [`source_integral.txt`](plan-checks/source_integral.txt) to four digits. Its 73 s come before the lock.
- `acquire` the lock as `CLAUDE.md` says, each lock command a shell command of its own. **Exit 3 is a stop.**

### 2.2 The builds, in this order

| Slug | Store, under the checkout's `var/datastores/` | `--models` | `--k-min` | `--k-max` | Expected |
|---|---|---|---|---|---|
| L | `consistent-eos-04-lcdm.sqlite` | `LambdaCDM` | `1e5` | `1e6` | 33 min |
| Q | `consistent-eos-04-qcd.sqlite` | `QCD_Cosmology` | `2e6` | `3e8` | 6 h 54 min |
| C | `consistent-eos-04-consistent.sqlite` | `QCD_Consistent` | `2e6` | `3e8` | about 7 h |

Each from the worktree, with the arguments of the *before* builds:

```
PYTHONPATH=. ./venv/bin/python RunDrivers/scoped_pipeline_run.py --k-min KMIN --k-max KMAX --k-count 3 --cpus 6 --models MODEL \
  --register SLUG --purpose "TEXT" --campaign qcd-consistent-eos --prompt 04 \
  -- --database CHECKOUT/var/datastores/STORE.sqlite --job-name consistent-eos-04-SLUG --shards 4 --zend 250 --source-samples-log10z 100
```

Copy [`launch_build.sh`](../perturbation-sound-speed/certification/scripts/launch_build.sh), which does this and detaches it, and change the paths and names. After each launch give the lock the driver's pid with `set-pid`, check **once** that the build
started, and end the turn. One background wait on the launched pid (`kill -0`) may wake the session; nothing else polls.

**Read and compare each of L and Q (§2.3) before the next build starts,** so that a failure is known at once. Do not launch a build whose expected end is after the user's window. L alone, or L and Q, is a complete
result; the rest is then a second dispatch.

### 2.3 Q1 and Q2: the certificate

All working output goes under `var/qcd-consistent-eos-04/` in the checkout.
1. The SHA-256 of every file of the new store.
2. `python -m tools.store_value_diff --read STORE --out READING.jsonl.gz`, in the worktree.
3. `--compare L-a.jsonl.gz L.jsonl.gz` and `--compare Q-a.jsonl.gz Q.jsonl.gz`, each once as text and once with `--json-summary`, **with no `--pair`**. The first of each is the kept reading.

**Exit 1 is expected from both,** because of P1's last two exceptions. Exit 2 is a stop. The certificate is P1 read class by class and value table by value table, not the exit code. For `GkWKBIntegration`, list the keys of
`metadata` that differ: `reused` alone.

### 2.4 Q3 and Q4: the source integral

1. Read store C as in §2.3, and check P2.
2. **Q3 and Q4 together:** `source_integral.py stores var/qcd-consistent-eos-04/direct QCD_Cosmology=Q.jsonl.gz QCD_Consistent=C.jsonl.gz`. It prints:
   - every row of each store against the direct solution, by $k(1+z)/H$;
   - $A$, $\varphi$ and the largest residual for each mode in three windows of $z_{\rm response}$;
   - Q4's table, from both stores, in the window $z < 5000$.
3. For each mode give, beside $\ln$ of the ratio, **what it can resolve:** the residuals of the two fits, and the largest `total_abserr` over $A$ in the window in each store. A difference below that is reported as not resolved.
4. The rows of store C that are not `total_converged`, not `total_within_request` or `total_phase_limited`, counted, beside Q's.

### 2.5 The stores can be used, and Q7

- `python -m runregistrykit store fingerprint` on each store, `problems: none`, equal to the digest its run recorded.
- The six `extract_*.py` readers ([`run_all_readers.sh`](../perturbation-sound-speed/certification/scripts/run_all_readers.sh)) on Q and C, with `QCD_Cosmology` and `QCD_Consistent` as `READERS_MODEL`. Each exits 0 and leaves every file of its store byte-identical.
- Q7's times, with `q5_cost.py` and `q5_row_times.py` of the earlier certification. **Q and Q-a are the same code for this cosmology,** so their times also say how far a build's time repeats, which bears on
  `[02-qcd-levin-integrals-take-longer-per-evaluation]`. Report it there; do not look for a cause.
- Record the SHA-256 of all five stores again. The three new ones must equal what they had at the end of their builds.

### 2.6 Release

When `ray-processes` lists nothing, `release` the lock, run `runregistrykit list` again, and remove the worktree. **Keep the five stores,** and list the new ones, with every file over 2 MB, by SHA-256 and size in `KEPT_ON_MAC_STUDIO.txt`.

## 3. Part B — the laptop, Ray-free

It needs nothing from Part A, so it may come first. One script, `measure_source.py`, which **imports** the plan check's solver, 03's variants (`plan-checks/chain.py`) and `measure_spacing.py`'s fits, and copies none of them. It needs the
paper's table, checked against AUDIT's SHA-256 and **not committed**. Run the parts one after the other.

1. **Q5.** $A$ and $\varphi$ at the nine modes, above 10 keV and in the lowest decade, for:
   - the seven variants of 03's chain, so that each step has its share, with the sum of the steps against Q4;
   - the spacing 0.14, and the fit smoothed over the table's step at 0.12 GeV. **These two say what the construction is worth in the source integral.** 03 found 0.6 % in $T$ for $k > 10^7$/Mpc, so about 1.2 % is the most to expect where both $q$ and $r$ are above that;
   - the published fits made consistent, in place of the table, as a measure of what the data is worth.

   State the last two separately, as D11 asks. **A difference in Q4 that is no larger than the construction's own is not a result about the physics,** and the record says so mode by mode.
2. **Q6.** $q = r = k$ at the 50 production $k$, on the two registered cosmologies. Compare the ratio of $A$ above 10 keV, so that `QCD_Cosmology`'s step does not enter. At the lowest $k$ the source may not have died away by 10 keV: give the residual of each fit, and leave out,
   by name, any $k$ whose residual exceeds the difference.

**Check the solver on what is not in the plan check:** twice the steps per radian, and half the spacing of its tables, on three modes. $A$ must not move by more than 1e-4.

## 4. The record

- **`CERTIFICATION.md`, new, beside this prompt:** Q1 to Q7 with their numbers first; then P1 to P4, each held or failed; then the tables; then what the certificate does not cover. That includes at least the
  production `zend` of 0.1, the 50-point $k$ grid in a store, and `OneLoopIntegral`, which no store holds.
- **`certification/`, new:** the scripts as they ran, the text and summary outputs, each naming its tree, store and reading, and each run's manifest, status and logs. Nothing over 2 MB. Add its scripts to `docs/UNFORMATTED_RECORDS.md` if `black` would change them.
- **`measure_source.py` and `measure_source.txt`,** and **AUDIT.md §12**, new: Q4 to Q6 in one page.
- **The log** `logs/04-certify-and-compare-the-source-integral.md`, in README §4's format, with every deviation classified, each launch's command line, pid and times, and each lock step and its exit code.

The laptop copies Part A's output back, checks it against the Mac Studio's SHA-256 list, repeats both comparisons from the readings over SSH, and reads P1 from that output itself. Then it makes the one commit, which also updates:
- the board: row 04, E5 and E6; `[03-the-knot-spacing-…]` to §4, with Q5's number;
- `perturbation-sound-speed`'s board: `[00-the-g-rho-and-g-s-fits-disagree]` to its §4, and a line on `[02-qcd-levin-integrals-…]` from Q7;
- `docs/OPEN_ISSUES.md`: both rows, the count and the date;
- README §3 and §7, and this campaign's row in [`prompts/INDEX.md`](../INDEX.md).

Subject: *"Certify the consistent cosmology and compare the source integral"*.

## 5. Stop and ask if

- the lock is held, or a build, a reading or a reader fails;
- **anything differs in Q1 or Q2 beyond P1's three exceptions,** or a row does not pair;
- the before side's SHA-256 do not match, or a store's files change after its build;
- a mode of store C departs from the direct solution by more than ten times P3's figure: then one of the two is wrong, and Q4 cannot be read.

A departure from P4 is **not** a stop, if P3 holds. Nor is any size of Q4, Q5 or Q6: report it, with where it is. **Do not name a cause that has not been shown.**

## 6. Acceptance

1. P1 holds on both pairs.
2. Q1 to Q7 are answered in the form asked, each traced to a line of an output that is committed. **A review of the record checks this, answer by answer.**
3. In Q4 both cosmologies are read by the same script, from stores built with the same arguments at the same commit.
4. Every reader exits 0, and every store is byte-identical from the end of its build to the end of the work.
5. The registry shows the three runs `done`, the lock is free, and the worktree is gone.
6. One records commit, with the boards and `docs/OPEN_ISSUES.md` in step. No production file, test or tool is changed, and the table is not committed.
