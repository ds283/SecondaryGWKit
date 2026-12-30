# Log 04 — certify, and compare the source integral

**Prompt:** [`04-certify-and-compare-the-source-integral.md`](../04-certify-and-compare-the-source-integral.md)
**Commit:** *"Certify the consistent cosmology and compare the source integral"*
**Model:** Claude Sonnet (Part A, on the Mac Studio); Claude Opus 5.6 (Part B, the checks from the laptop and the record)
**Date:** 2026-12-29 and 2026-12-30
**Result:** complete. P1, P2 and P3 held; P4 missed in two phases, because the prediction's own steps were too long. **Both old cosmologies are bit-identical, and the `QCD_Consistent` store agrees with the direct solution.** One issue opened: the largest difference found, 13 % at $k = 10^5$/Mpc, has no store behind it.

## What shipped

- **[`CERTIFICATION.md`](../CERTIFICATION.md)** and **`certification/`**: Part A's scripts, outputs and run records, and the laptop's checks. 900 kB; no file over 500 kB.
- **[`measure_source.py`](../measure_source.py)** and [`measure_source.txt`](../measure_source.txt): Part B.
- **AUDIT §12.**
- No production code, no test, no tool. The table is not in the diff.

## Answers

[`CERTIFICATION.md`](../CERTIFICATION.md) opens with them. In short:

| # | Answer |
|---|---|
| Q1, Q2 | Yes and yes: 371,418 and 624,337 rows identical; `reused` in 24 and 34 rows and one new row each |
| Q3 | Yes: 9.4e-6 up to $k(1+z)/H = 10$, 2.6e-4 to $10^5$ |
| Q4 | $\ln A$ −3.2 %, +2.0 %, +1.2 %, −1.1 %; the other five at most 0.17 %. $\varphi$ at most 0.036 rad |
| Q5 | Construction at most 0.41 %, above the difference in two modes; steps 2 and 3 make the rest and largely cancel |
| Q6 | Above 10 keV, 26 $k$: median 0.64 %, largest −3.3 %. Read later, the lowest nine: median 3.0 %, up to +13 % |
| Q7 | 32 min 35 s, 6 h 54 min 9 s, 2 h 14 min 0 s |

## The launches and the lock

On `mps026298`, from the worktree `SecondaryGWKit-ce04` at `6fec29e73`. The full command lines are in `certification/runs/*.launch.txt`.

| Build | Run | Launched (UTC) | pid | Last heartbeat | State |
|---|---|---|---|---|---|
| L | `qcd-consistent-eos-04-L-20261229T212338` | 2026-12-29 21:23:37 | 55699 | 21:56:13 | `done`, exit 0 |
| Q | `qcd-consistent-eos-04-Q-20261229T215749` | 2026-12-29 21:57:49 | 59139 | 12-30 04:51:58 | `done`, exit 0 |
| C | `qcd-consistent-eos-04-C-20261230T045352` | 2026-12-30 04:53:52 | 91739 | 07:07:52 | `done`, exit 0 |

| Time (UTC) | Lock step ([`lock.log`](../certification/runs/lock.log)) | Result |
|---|---|---|
| 12-29 21:23:34 | `acquire` | exit 0 |
| 21:23:39, 21:57:51, 12-30 04:53:54 | `set-pid` 55699, 59139, 91739 | exit 0 each |
| 07:16:34 | `ray-processes` | none listed |
| 07:16:40 | `release` | released |
| 07:16:44 | `status` | free |

## Deviations from the prompt

**Part A**
- **UNINTENDED DRIFT — no `set-pid` for the readers.** While they ran the lock named C's finished driver. The earlier certification did the same.
- **UNINTENDED DRIFT — build L's start was looked at twice,** not once. The driver's log goes to the run directory, and the first look was elsewhere.
- **IMPLEMENTATION CHOICE — six scripts that the earlier certification did not have:** `p1_report.py`, `p2_check.py`, `q34_report.py`, `fingerprint_new.sh`, `q7_cost.py`, `make_lists.py`.
- **IMPLEMENTATION CHOICE — the two kept stores were not fingerprinted again.** No run at this tree records a digest for them. Their files were hashed again instead.
- **IMPLEMENTATION CHOICE — `q34_report.py` failed once while reading `stores.txt`** and was corrected and run again. The committed output is the corrected script's.

**Part B**
- **IMPLEMENTATION CHOICE — the 24 $k$ that Q6's rule leaves out are read as well, later,** at $z$ from 1e6 to 1e7, after `QCD_Cosmology`'s step at 10 keV. The answer as asked stands beside it. Without this the 13 % would not have been seen.
- **IMPLEMENTATION CHOICE — every step of the chain and every construction over the 50 $k$,** not the two registered cosmologies alone.
- **IMPLEMENTATION CHOICE — when the differences arise,** at the lowest and highest $k$, and where $c_s^2 = 1/4$.
- **IMPLEMENTATION CHOICE — P4's miss was followed up,** with the direct solution at two and four times its steps ([`step_size.py`](../certification/laptop_recheck/step_size.py)).

**The record**
- **IMPLEMENTATION CHOICE — `direct.so`, `direct.c` and `direct.pkl` are not committed.** The script writes the first two; the last is its result, and `direct.txt` holds what was used of it.

## Verification performed

- **From the laptop:** the 86 copied files match the Mac Studio's list; the three new stores and readings still have their recorded SHA-256; both comparisons repeated over SSH give the same JSON byte for byte; Q4, the row flags and Q7's sums recomputed from the stores' files by separate code.
- **The solver on what the plan check did not try:** twice the steps, $A$ to 3.7e-5 and $\varphi$ to 7.1e-4 rad; half the table spacing, 1.2e-7 and 7e-7. The limit was 1e-4 on $A$.
- **The chain ends where it should:** its 0 is `QCD_Cosmology` exactly, and its 5 is `QCD_Consistent` to 3.3e-9. The steps sum to the whole.
- **The table's SHA-256** is AUDIT's. It is in a scratch directory.
- **The record was read against the outputs, answer by answer,** by the session that wrote it, not by a separate reviewer.
- `black --check` is clean on the laptop's scripts. Two of Part A's, `p2_check.py` and `q7_cost.py`, are left as they ran (`docs/UNFORMATTED_RECORDS.md`).
- The diff touches only `prompts/` and `docs/`, so no test root was run.

## Observations not acted on

- **The production $k$ grid was chosen for a black-hole spike,** and its lower end is above the $k$ that enter during annihilation: `[04-the-production-k-grid-was-chosen-for-a-pbh-spike]`, opened on the user's word.
- **The plan check's direct solution has too few steps for $\varphi$ to 1e-3** in two modes. `plan-checks/source_integral.py` is a record and is left. A later use that needs the phase should take twice its `STEPS`.
- **`QCD_Consistent`'s source integrals cost a third of `QCD_Cosmology`'s.** Not explained.
- In (2.449e7, 2e6, 2.449e7) on `QCD_Cosmology` the store and the direct solution's last decade differ by 3.2e-3 in $\ln A$ at any number of steps, and on `QCD_Consistent` by 1.6e-5. The step in $H$ at 10 keV can do that (prompt §0 item 8); it was not separated here.
- `handover`'s README §3 and board still say that the user is to settle `[00-the-g-rho-and-g-s-fits-disagree]` before 29a. D5 settled it, and 04 closed it. That campaign's files are not edited here.

## State handed to the next prompt

- **`handover` 29a has the cosmology that D5 asks for,** built and certified at three $k$.
- **Three stores are kept on the Mac Studio,** with the two earlier ones: [`KEPT_ON_MAC_STUDIO.txt`](../certification/KEPT_ON_MAC_STUDIO.txt). The Mac Studio's checkout is on `consistent-eos-03` at `6fec29e73`; it was on `handover-remedial` before.
- **The low-$k$ pair of QCD builds** that the user asked for on 2026-12-29 is the next step. $k$ must reach below 1e5/Mpc: annihilation, 0.1 to 0.5 MeV, is $k$ from 1.0e3 to 5.8e3.
