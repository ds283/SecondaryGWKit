# Prompt 02 — certify the switch with rehearsal pairs

**Campaign:** [`README.md`](README.md) · **Board item:** **S3** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-26, after prompt 01 landed as `cf34a7deb`.
**Where it runs:** on the Mac Studio, under the rehearsal lock: four builds, about 13 hours in all (§2.2).
**Changes production:** no. **Changes tests:** no.
**Commits:** one, of records, made on the laptop. The Mac Studio session commits nothing and writes only under `var/`.
**Closes, if it certifies:** `[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]`.
**Recommended model:** Sonnet.

Prompt 01 changed the $c_s^2$ that the transfer function reads on `QCD_Cosmology` from $p/\rho$ to $dp/d\rho$. It was tested without Ray and
without a store. `CLAUDE.md` rule 7 asks for more: a store built before the change and one built after, compared by physical identity, with every
value outside the change's reach bit-identical. This prompt builds that pair on LambdaCDM and on QCD. It also gives the first measurement of
how far the source integral moves.

## 0. What writing this prompt found

1. **The two trees are `b0baf4f24` (before) and `cf34a7deb` (after),** parent and child. `git diff --stat b0baf4f24 cf34a7deb -- tools RunDrivers
   ObjectFactories config requirements.txt` is empty, and `main.py` differs in one line, so both trees run the same driver and the same comparison tool.
   `handover` 24's stores cannot serve as the "before": production code changed between `3329c5da7` and `b0baf4f24`.
2. **Every store holds one row for each cosmology, whichever model it was built for.** The QCD row's identity includes `T_z_representation`, which goes
   from 6 to 7. So the LambdaCDM pair will show **one unpaired `QCD_Cosmology` row on each side**, and nothing in those stores refers to it.
3. **The `--pair` spec is for the QCD pair only.** On two LambdaCDM fixture stores it is refused (exit 2, "pairs no row"). On two QCD fixture stores it
   pairs every row but the `QCD_Cosmology` row itself, which stays unpaired one against one by design.
4. **One key outside the change's reach will still differ:** `reused`, in `GkWKBIntegration`'s `metadata`. It says whether the worker process already had
   that $k$'s phase in its cache, which depends on how Ray shared out the tasks. The factories do not declare it volatile, so the tool counts the row as
   different and exits 1 (seen on a fixture). `TkWKBIntegration` has the same key, but each $k$ has one $T$ task, so no difference is expected there.
5. **The scope avoids a moving grid node.** At $k = 3.6405\times10^6$/Mpc, `handover` 24's lowest QCD $k$, prompt 01 moves one node of the grid. At
   the three $k$ used here the grid is identical in both trees.
6. **Most of the late change in $T$'s amplitude has a known cause.** By $T = 10$ keV the amplitude is up by 22 %. The old closure held $c_s^2$ at its 2 MeV
   value; the new one follows $g_s$ through $e^\pm$ annihilation. That multiplies the amplitude by
   $(g_s(2\,{\rm MeV})/g_s(10\,{\rm keV}))^{1/6} = 1.181$, and the 3 % already present at 2 MeV makes 1.22.

Items 5 and 6, and the predictions of §1, come from [`predict_rehearsal.py`](predict_rehearsal.py). It calls the functions production's tasks call, at the
builds' own $k$ and `zend`, in each tree. Its row counts agree with `handover` 24's LambdaCDM store: 1,159 redshifts, 1,478 `TkNumericValue` and
2,447 `QuadSourceValue` rows.

### 0.1 The questions

The record opens with a direct numerical answer to each, in this order.

| # | Question | What answers it |
|---|---|---|
| **Q1** | Is everything outside the change's reach bit-identical? | Yes or no for each pair, with the number of rows compared in each class, and every difference outside listed |
| **Q2** | Does every row pair? | Per pair, the unpaired rows in each class, against §1's list |
| **Q3** | Did $T$ and what is built on it move as predicted? | §1's tables with the stores' numbers beside them |
| **Q4** | **How far does the source integral move on QCD?** | §2.5's tables of `total`, before against after |
| **Q5** | What did it cost? | Each build's wall time and stage times, before against after |

## 1. The predictions, fixed before any build

**P1. Outside the change's reach, nothing differs.** The only exceptions are the declared volatile columns, §0 item 2's row and §0 item 4's key.
- **LambdaCDM:** every class and every value table is outside.
- **QCD, outside:** `redshift`, `wavenumber`, `wavenumber_exit_time`, `tolerance`, `IntegrationSolver`, the policies, the tags, and every $G$ class:
  `GkNumericIntegration`, `GkWKBIntegration`, `GkSource`, `GkSourcePolicyData`, with their value and piece tables.
- **QCD, inside:** `BackgroundModel`, `TkNumericIntegration`, `TkWKBIntegration`, `QuadSource` and `QuadSourceIntegral`. **These columns of the inside
  classes must not move either:**
  - `BackgroundModelValue`: `Hubble_GeV`, `rho_GeV`, the `T_photon` columns, `wBackground`, `tau_Mpc`, `tau_lo_Mpc` and the three derivatives of $\ln H$;
  - `TkNumericValue` and `TkWKBValue`: `analytic_T_rad` and `analytic_Tprime_rad`;
  - `QuadSourceValue`: `analytic_source_rad`, `analytic_undiff_rad` and `analytic_diff_rad`;
  - `QuadSourceIntegral`: `analytic_rad`, `eta_response` and `eta_source_max`.

**P2. The unpaired rows are these and no others.**

| Pair | Class or table | Only before | Only after | Which |
|---|---|---|---|---|
| LambdaCDM | `QCD_Cosmology` | 1 | 1 | §0 item 2 |
| QCD | `QCD_Cosmology` | 1 | 1 | the row the spec replaces |
| QCD | `TkWKBValue` | 1 | 0 | $k = 2.449\times10^7$: the node between its two hand-overs |
| QCD | `QuadSourceValue` | 0 | 2 | one more node in each of $(q, r) = (2\times10^6, 2.449\times10^7)$ and $(2.449\times10^7, 2.449\times10^7)$ |

**P3. $T$ on QCD.** The grid has 1,468 nodes in both trees and $T$ has 10 pieces (3, 3 and 4). `TkNumericValue` has 1,565 rows in both; `TkWKBValue` goes from
2,903 to 2,902, and `QuadSourceValue` from 2,768 to 2,770.

| $k$ [1/Mpc] | hand-over $z$, before → after | `TkWKBValue` rows | largest change in numerical $T$ |
|---|---|---|---|
| $2\times10^6$ | 3.76345e10 → 3.74964e10 | 845 → 845 | 1.77e-2 at $z = 4.06\times10^{11}$ |
| $2.449\times10^7$ | 4.88265e11 → 4.78306e11 | 961 → 960 | 9.63e-3 at $z = 2.13\times10^{12}$ |
| $3\times10^8$ | 7.58119e12 → 7.5923e12 | 1097 → 1097 | 3.25e-3 at $z = 9.52\times10^{14}$ |

Amplitude (`M`), after/before − 1, and phase, after − before in rad, at the grid node nearest each temperature:

| $k$ | first shared node | 20 MeV | 2 MeV | 0.1 MeV | 10 keV | $z = 250$ |
|---|---|---|---|---|---|---|
| $2\times10^6$ | +3.22e-2, +0.0568 | above the hand-over | +3.40e-2, +0.0927 | +0.237, +85.0 | +0.221, +143 | +0.225, +1.51e5 |
| $2.449\times10^7$ | +1.70e-2, +0.307 | +3.05e-2, +0.631 | +3.08e-2, +1.42 | +0.233, +1042 | +0.220, +1756 | +0.224, +1.85e6 |
| $3\times10^8$ | −3.99e-3, −0.0208 | +3.51e-2, +14.0 | +3.54e-2, +17.4 | +0.239, +1.28e4 | +0.223, +2.15e4 | +0.227, +2.27e7 |

**The phase here is $-k\,$`cs_tau.delta(z_init, z)` + `theta_residual`,** each tree with its own `z_init` and its own `cs_tau` table. Do not
subtract the stored `theta_div_2pi` instead: it starts afresh on each piece, so its difference jumps by whole cycles at a declared point.

**P4. The source integral.** No size is predicted for `total`; nothing has measured it. As a rough guide, the integrand holds two factors of $T$, each up
by about 3 % in amplitude at 2 MeV and by about 22 % at 10 keV.

## 2. The work

### 2.1 Before anything

- **The user has said that the Mac Studio is free, and until when,** and automatic macOS updates are off. This prompt's commit and `cf34a7deb` are on
  `origin/handover-remedial`, and the Mac Studio's checkout, which must be clean, has been fast-forwarded to them. **The checkout is not moved again until the lock is released.**
- `./venv/bin/python -m runregistrykit list`; report anything running or stale. Check for 5 GB of free disk space.
- **Two detached worktrees** beside the checkout: `../SecondaryGWKit-ss02-before` at `b0baf4f24` and `../SecondaryGWKit-ss02-after` at `cf34a7deb`, each
  with the checkout's `venv` symlinked in. Check that `git status --short` is empty in each before a build is launched. Both are removed at the end.
- **Repeat the prediction on this machine:** copy `predict_rehearsal.py` to the same path in each worktree, run `dump` in each and then `compare`
  (under a minute in all), and remove the copies. The output must agree with §1 to the digits given there. If it does not, stop. Keep both dumps for §2.4.
- `acquire` the lock as `CLAUDE.md` says, each lock command a shell command of its own. **Exit 3 is a stop.**

### 2.2 The builds, in this order

| # | Store, under the checkout's `var/datastores/` | Worktree | `--models` | `--k-min` | `--k-max` | Expected |
|---|---|---|---|---|---|---|
| L-b | `sound-speed-02-lcdm-before.sqlite` | before | `LambdaCDM` | `1e5` | `1e6` | 35 min |
| L-a | `sound-speed-02-lcdm-after.sqlite` | after | `LambdaCDM` | `1e5` | `1e6` | 35 min |
| Q-b | `sound-speed-02-qcd-before.sqlite` | before | `QCD_Cosmology` | `2e6` | `3e8` | 5.5 h |
| Q-a | `sound-speed-02-qcd-after.sqlite` | after | `QCD_Cosmology` | `2e6` | `3e8` | 5.5 h |

The times are `handover` 24's "after" builds; its QCD $k$ range was slightly narrower. Each build is launched from its own worktree with

```
PYTHONPATH=. ./venv/bin/python RunDrivers/scoped_pipeline_run.py --k-min KMIN --k-max KMAX --k-count 3 --cpus 6 --models MODEL \
  --register SLUG --purpose "TEXT" --campaign perturbation-sound-speed --prompt 02 \
  -- --database CHECKOUT/var/datastores/STORE.sqlite --job-name sound-speed-02-SLUG --shards 4 --zend 250 --source-samples-log10z 100
```

with `SLUG` one of `L-b`, `L-a`, `Q-b`, `Q-a`. `handover` 24's [`launch_build.sh`](../../docs/handover/certification/scripts/launch_build.sh) does this and detaches it; copy it and change the
paths and names. After each launch give the lock the driver's pid with `set-pid`, check **once** that the build started, and end the turn. One background
wait on the launched pid (`kill -0`) may wake the session; nothing else polls.

**The window.** Do not launch a build whose expected end is after the window. The LambdaCDM pair comes first so that it stands alone if the window ends:
then read and compare it, release the lock and report. The QCD pair is a second dispatch.

### 2.3 The readings and comparisons

All working output goes under `var/perturbation-sound-speed-02/` in the checkout.
1. Record the SHA-256 of every file of the four stores.
2. **Read each store in the worktree that wrote it:** `python -m tools.store_value_diff --read STORE --out READING.jsonl.gz`.
3. **Compare in the after worktree,** once as text and once with `--json-summary`:
   - LambdaCDM: `--compare L-b.jsonl.gz L-a.jsonl.gz`, **with no `--pair`**;
   - QCD: `--compare Q-b.jsonl.gz Q-a.jsonl.gz --pair 'row:QCD_Cosmology:T_z_representation=6->T_z_representation=7'`.

   **Exit 1 is expected from both,** because of §0 items 2 and 4. Exit 2 is a stop. The certificate is P1 and P2 read class by class, not the exit code.
4. **LambdaCDM is in effect a pair of the same code,** which `handover` did not have when it declared the volatile columns. List every column or key that differs there and is
   not declared volatile. The expected list is `GkWKBIntegration.metadata.reused` alone.

### 2.4 Q3: $T$ against the prediction

1. **Each store against its own tree's dump** (§2.1), matching rows by $k$ and $z$: `z_init`, numerical `T`, `M`, `theta_residual` and `T_WKB`, in the dump `z_init`,
   `numeric T`, `WKB M`, `WKB phi` and `WKB T`. Give the largest difference in each. If they agree, §1's tables describe the stores.
2. **Fill in §1's P3 tables from the two QCD readings.** The phase's first term needs `cs_tau` at `z_init`, which is not a grid node, so take that term from the dumps (`WKB lead`).
3. Give the largest change in every other inside column of `BackgroundModelValue`, `TkNumericValue`, `TkWKBValue` and `QuadSourceValue`.

`handover` 24's [`rdlib.py`](../../docs/handover/certification/scripts/rdlib.py) loads a
reading, and its `q3_analysis.py` is the model for the tables.

### 2.5 Q4: the source integral

From the two QCD readings, matched by $(k, q, r, z_{\rm response})$. Let $\Delta$ be after less before in `total`. Give two measures of it:
- **relative:** $|\Delta|/|{\rm total}_{\rm before}|$;
- **against the peak:** $|\Delta|$ over the largest $|{\rm total}_{\rm before}|$ at any $z_{\rm response}$ for the same $(k, q, r)$. This one is not inflated where `total` passes through zero.

**Keep three groups apart** and give each one's row count: rows converged (`total_converged`) and not `total_phase_limited` in both stores; rows phase-limited in either; and the
rest. For the first group give:
- the median, 90th percentile and largest of both measures, over all rows and for each $(k, q, r)$;
- the same against $z_{\rm response}$, in decades;
- the ten rows with the largest move against the peak, with `total` and `total_abserr` from both stores;
- how many rows moved by more than the sum of the two stores' `total_abserr`.

For all rows, count the changes of `total_converged`, `total_within_request` and `total_phase_limited`, in each direction. **Do not name a cause for a move that has not been shown.**

### 2.6 The after stores can be used

- `python -m runregistrykit store fingerprint` on each store, in its own worktree. The two LambdaCDM fingerprints differ, because of §0 item 2's row.
- The six `extract_*.py` readers of `handover` 24 ([`run_all_readers.sh`](../../docs/handover/certification/scripts/run_all_readers.sh)) on L-a and Q-a, in the after worktree. Each
  exits 0 and leaves every file of the store byte-identical.
- Record the four stores' SHA-256 again; they must equal step 1's of §2.3.

### 2.7 Release

When `ray-processes` lists nothing, `release` the lock, run `runregistrykit list` again, and remove the two worktrees. **Keep the four stores** and list them, with every
file over 2 MB, by SHA-256 and size in `KEPT_ON_MAC_STUDIO.txt`.

## 3. The record

- **`CERTIFICATION.md`, new, beside this prompt:** Q1 to Q5 with their numbers first; then P1 to P4, each held or failed; then the tables; then what the certificate does
  not cover. That includes at least the production `zend` of 0.1, the 50-point $k$ grid, and the accuracy of the new values, which a comparison of two builds
  cannot show.
- **`certification/`, new, beside it:** the scripts as they ran, the text and summary outputs, each naming its tree, store and reading, and each run's manifest, status and logs. Nothing over 2 MB.
- **The log** `logs/02-certify-the-switch-with-rehearsal-pairs.md`, in README §4's format, with every deviation classified, each launch's command line, pid and times, and each lock step and its exit code.

The laptop copies these back, checks them against the Mac Studio's SHA-256 list, repeats one comparison from the readings over SSH, and makes the commit. The same commit updates:
- the board: row 02, item S3, and `[00-perturbation-sound-speed-…]` moved to §4 if P1 and P2 hold;
- `docs/OPEN_ISSUES.md`: that row, the count and the date;
- README §3 and §5, and this campaign's row in [`prompts/INDEX.md`](../INDEX.md);
- a new issue for `GkWKBIntegration.metadata.reused`, if §2.3 item 4 confirms it: the factories should declare the key volatile.

## 4. Stop and ask if

- the lock is held, or a build, a reading or a reader fails;
- the prediction repeated on the Mac Studio disagrees with §1;
- **anything P1 puts outside differs,** beyond its three named exceptions;
- a row is unpaired that P2 does not list, or one it lists is paired;
- a store's files change after its build.

A move of $T$ that departs from P3, or any size of move in Q4, is **not** a stop. Report it, with where it is.

## 5. Acceptance

1. P1 and P2 hold on both pairs.
2. Q1 to Q5 are answered from the stores, Q3 and Q4 with their tables.
3. Every reader exits 0, and all four stores are byte-identical from the end of their builds to the end of the work.
4. The registry shows the four runs `done`, the lock is free, and both worktrees are gone.
5. One records commit, with the board and `docs/OPEN_ISSUES.md` in step. No production file, test or tool is changed.
