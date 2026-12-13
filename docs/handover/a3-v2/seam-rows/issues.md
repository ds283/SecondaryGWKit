# handover prompt 15 — issues found and not acted on

Each item is stated with its measurement and its source under `var/handover-15/` (committed at
`docs/handover/a3-v2/seam-rows/`). This prompt fixes nothing. Opening, narrowing or assigning on the board is the
orchestrator's to do in the records commit.

## 1. `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]` narrows, and does not close (acceptance item 4)

- **At H7,** 42 seam-band rows are D and 35 listed rows are U, so the issue cannot close.
  - The 42 are 41 listed and `3-809`, which is outside the listing.
  - The D rows are 39 at $10^{10}$ and 3 at $10^{11}$. 41 of them have $k = r \in \{9.56\times10^7, 3\times10^8\}$ and
    $q \le 9.85\times10^5$.
  - The U rows are 31 in the oracle-limited decades $10^5$–$10^8$, and 4 at $10^{11}$–$10^{12}$ that were D at A.
- **Every one is reported with §3 item 5's records:** `out/seam_rows_15.txt` item 5 and `out/records_15.txt`.
- **What narrows.**
  - The 96.9 row (`0-33627`) and the 20.5 row (`1-10932`) are N at H7, with $\sigma_{H7} \sim 3\times10^{-5}$.
  - The tail is no longer "rows two orders out" against a converged oracle. Every D row at H7 has `analytic`'s
    `converged` False.
- **The narrowed form,** for the board: "42 seam-band rows at $1.1\times10^{10}$–$1.1\times10^{11}$ are D at today's
  code (08's census) and at A3 v2's. In every one the oracle reports itself unconverged. Their `total`s are converged
  and stable from `1e-7` to `1e-8`. In 40 of them $\delta$ is within the oracle's declared `abserr`; in `1-10806` and
  `1-10841` it is not (1.78× and 1.66×). Not settled without a reference that converges there. The 35 listed U rows
  likewise."

## 2. The oracle `analytic_rad` reports itself unconverged where the large disagreements are (proposed new issue)

- **The census's oracle is unconverged on 605 of 6080 seam-band rows at H7** (`out/checks_doc_15.txt`). The census's
  `analytic_06h.h.converged` is False on those rows. A3 v2's `metadata["analytic"]["converged"]` is False on 938.
- **Its declared `abserr` reaches 342 × `|analytic_rad|`.** Over the D rows it is $6.3\times10^{-2}$ to $3.4\times10^2$
  times `|analytic_rad|` (`out/seam_rows_15.txt` item 5a).
- **Of the 308 listed rows with $\rho > 0.1$ at H7, 307 have it unconverged.** So do all 217 with $\rho > 1$
  (`out/extra_counts_15.txt`).
- **It is not stable under the row's own tolerance.** The census's `analytic_rad` at `rtol = 1e-8` differs from A3 v2's
  (`1e-7`) by up to 0.68 relative, and by more than $10^{-6}$ on 977 rows (`out/join_15.txt`). This sits beside
  `[06-analytic-rad-is-computed-at-the-callers-tolerance]` (qsi-phase-groups) and
  `[09-abserr-does-not-bound-phase-spline-floor]` (levin-refactor). Whether it is either of them is not established
  here.
- **Impact.** The oracle cannot judge `total` on these rows, so prompt 15's classes cannot either. Every D row at H7
  is among them.
- **Next step, not taken:** score the 42 D rows and the 35 U rows against a reference that converges there.

## 3. In the oracle-limited decades the bound is not a bound on `total` (observation)

- **The bound.** At $10^5$–$10^9$ no decade has 20 rows without a Levin sub-interval. So $\tau$ is $10\times$ the p99 of
  $\sigma$ at A over the decade's own rows: 7.89–9.59 (`state/rules.md` §3.2).
- **What N means there.**
  - 229 listed rows there are N at H7 with $\sigma > 3.22\times10^{-2}$, up to $\sigma = 1.13$ (`out/extra_counts_15.txt`).
  - Their N is mostly decided by a sign change of `analytic_rad` within two response nodes. Over the listed rows that
    holds in 782 of 824 within the window, and in 630 with the adjacent nodes only (`out/seam_rows_15.txt` item 3).
- **Rows that persist at H7.** Rows with $\rho \approx 1.0$–$1.4$ persist from A to H7 at $k \ge 3\times10^7$ and
  $q \le 9.85\times10^5$, with the oracle unconverged (item 4).
- **What would judge them.** Nothing in this prompt judges these rows. A converged reference would; see item 2.

## 4. A3 v2's stored seam-band `total`s move beyond their declared errors at today's code (observation)

- **The moves.** 3165 of 6080 seam-band rows move from A to H7 by more than `total_abserr_A + total_abserr_H7`. The
  largest move is 27 % of the local envelope $E$, at $10^5$–$10^{10}$ (`out/a_vs_h7_15.txt`).
- **Rows that do not move.** Every row at $10^{13}$ and above is bit-identical.
- **The two named rows.**
  - The 96.9 row's stored `total` is off its H7 value by 4.2 % of $E$, against a stored `total_abserr` of
    $7.2\times10^{-24}$, which is $3.5\times10^{-6}\,E$.
  - The 20.5 row's is off by 6.4 % of $E$.
- **Why the moves are expected.** A3 v2 predates B1 and every `levin-phase-floor` change, so moves are expected.
  Recorded because A3 v2's seam-band `total_abserr` does not bound them.

## 5. The census's checkpoint holds no partition (observation)

- **What was found.** The partition at 08's code is only in the worker pickles' `result_full`, written with
  `ray.cloudpickle` (`state/census_scope.md`).
- **How it was read.** For 77 rows, with a restricted unpickler that admits only numpy's array globals
  (`out/pickle_globals_15.txt`). Each record's SHA-256 was checked first.
- **For a later census:** a reader that must not import the pipeline needs that care.

## 6. Nothing else

No defect in DatastoreKit, RayPoolKit or RunRegistryKit was met.
