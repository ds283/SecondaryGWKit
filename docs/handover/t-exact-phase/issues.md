# Prompt 22: findings not acted on

These are proposals only. The orchestrator writes the board's §3 and `docs/OPEN_ISSUES.md`.

Every number comes from an output under [`out/`](out/), or from the log's scratch checks where it says so. None of
these items blocks prompt 22's acceptance.

## 1. The amplitude M carries a cubic-spline error of order h^4 p^4/384

**What was measured** ([`out/m_spline_error.txt`](out/m_spline_error.txt)). `TkSourceFunctions` splines $M$ itself
in $u = \log(1+z)$, per piece (prompt §2.4, design §1.3, as `consumer_d` does). $M \sim e^{pu}$ with
$p = m(\nu + \tfrac12)$, so a cubic spline of it is wrong by $h^4p^4/384$ at mid-interval: the same class of error as
the $d\ln M/dz$ spline error that stopped Q5. At the log-midpoints of the stored samples, against the representation's
own $M$ there (the producer's formula, which reproduces every stored $M$ exactly). The stand-in rows are the
ones taken from the switch node:

| case | median | worst without each piece's end intervals | worst (an end interval) | a cubic spline of $\ln M$ instead, worst |
|---|---|---|---|---|
| $w = 1/3$ stand-in | $1.171\times10^{-8}$ (predicted $1.171\times10^{-8}$) | $4.83\times10^{-8}$ | $1.193\times10^{-7}$ | $2.34\times10^{-10}$ |
| $w = 2/9$ | $8.27\times10^{-9}$ (predicted $8.27\times10^{-9}$) | $3.41\times10^{-8}$ | $8.40\times10^{-8}$ | $1.51\times10^{-10}$ |
| $w = 1/5$ | $7.69\times10^{-9}$ (predicted $7.69\times10^{-9}$) | $3.17\times10^{-8}$ | $7.81\times10^{-8}$ | $1.37\times10^{-10}$ |
| $w = 1/9$ | $5.65\times10^{-9}$ (predicted $5.65\times10^{-9}$) | $2.34\times10^{-8}$ | $5.73\times10^{-8}$ | $9.29\times10^{-11}$ |
| LambdaCDM, $k = 2.1637\times10^8$ | $1.135\times10^{-8}$ | $4.82\times10^{-8}$ | $1.167\times10^{-7}$ | $2.15\times10^{-10}$ |
| QCD, $k = 2.1637\times10^8$ | $8.34\times10^{-9}$ | $3.383\times10^{-5}$ (the ripple) | $3.383\times10^{-5}$ | $3.370\times10^{-5}$ |

The error of $M$ is an error of $T$ per unit envelope. On QCD's ripple cells it is the accepted ripple
(`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`), which a spline of $\ln M$ aliases
equally. Elsewhere a spline of $\ln M$ is 300–500 times better.

**It is probably what Q2's tight-reference figure for LambdaCDM measures.** Production's worst $T$ error against the
tight reference on LambdaCDM is $1.169\times10^{-7}$ of the envelope (Part 4's $1.17\times10^{-7}$), at the top of
the WKB region, the same size as $M$'s end-interval error there. This was not established cell by cell.

**Why it was not acted on.** The user decided option (b) for $d\ln M/dz$ only (hand-over §4.2). Changing $M$'s spline
is the same kind of change and is the user's to decide.

## 2. Option (b) is worse than the earlier spline in the top end interval

Option (b) splines $(1+z)\,d\ln M/dz$ in $u$ and divides by $1+z$. Its interior error is far below the spline of
$d\ln M/dz$ itself (Q5: the consumer's largest relative error at $w = 1/5$ falls from $7.3\times10^{-10}$ to
$7.3\times10^{-12}$; [`out/q5_controls.txt`](out/q5_controls.txt)). At the top of the WKB region, in the spline's end
interval, it can be worse. Measured before `consumer_d` was changed to match (the log's scratch check,
`worst_point.py`), against the adapter's exact $d\ln M/dz$, per $\omega$:
- **QCD $k$ index 23, $z \approx 8.0\times10^{10}$ (top of the WKB region):** (b) $1.95\times10^{-9}$, the earlier
  spline $2.0\times10^{-10}$;
- **QCD $k$ index 49 (above the discontinuity, the ripple):** (b) $2.07\times10^{-4}$, the earlier spline
  $2.17\times10^{-4}$;
- **QCD $k$ index 37:** (b) $4.27\times10^{-6}$, the earlier spline $3.91\times10^{-6}$.

**Production against the tight reference, before and after (b)** (`q123_summary.txt`): $dT/dz$ worst per model
LambdaCDM $6.018\times10^{-8} \to 5.936\times10^{-8}$, QCD $2.403\times10^{-4} \to 2.394\times10^{-4}$; $T$
unchanged ($1.169\times10^{-7}$, $1.457\times10^{-4}$). Per cell, before `consumer_d` was changed, production's $dT$
error was no larger than the earlier spline's in 50 of 50 LambdaCDM cells and 35 of 50 QCD cells.

**Why it was not acted on.** The size is $10^{-9}$ of $\omega$, in one interval, and below every tight-reference
figure. The user's instruction was to report it, not to change the code.

## 3. The exact-phase cache is keyed by the model's store id

`cached_exact_phase` keys a model by its `store_id` when one is given (`exact_phase_cache_key`). Two different models
given the same id in one process share a solve. In production every model has its own id within a store, so this
cannot happen within one store. It did happen in this prompt's own script: `q123_reproduction.round_trip` gave both
models id 1, and on the first runs the QCD round trip at $k$ index 47 was served LambdaCDM's solve (one piece, not
four; both readings of the round trip were wrong the same way, so it reported 0 differences). The script now clears
the cache first, and the QCD round trip reads four pieces, 34,968 `float.hex` readings, 0 differ.

**Proposal.** None for production unless a worker can serve two stores in one process; the adapter is not this
prompt's to change. Recorded so that prompt 23's scripts do not repeat it.

## 4. The cost of the test suite's `QuadSourceIntegral` module

**What was reported.** The first agent's run of `test_quadsource_integral` took 1142 s (41 tests, OK;
`var/handover-22-scratch/p22/ct/test_quadsource_integral.log`). The hand-over compared that with 447 s at the dispatch
SHA, a factor of 2.6.

**What a like-for-like run finds: no slowdown in the module as a whole.** The module was run per test at the dispatch
tree and at the final tree, at the same time on the same machine, so both carried the same load
(`var/handover-22-scratch/p22b/qsi_{dispatch,now}.tsv`):
- **The totals:** the dispatch tree took 1272 s (41 tests), and the final tree 1170 s (42 tests). Both passed.
- **The 2.6 was load.** The 447 s and the 1142 s were runs under different load. Both are near the 1170–1272 s
  measured together, once load is allowed for.

**One test is five times slower:**
`TestHandOverSeam.test_g_production_seam_reproduces_the_representation_term_not_the_clamp` takes 37.8 s against 6.2 s.
It rebuilds `test_tk_source_functions.Fixture` at its own $x_{\rm max}$, rather than reading the shared cache. Since
this prompt that fixture computes and stores three more columns per sample: $M$, $d\ln M/dz$ and $\omega$, from
scipy's Bessel functions or `LG_amplitude`. `TkSourceFunctions` also splines three columns per piece where it splined
one. How the 31 s splits between the two was not measured; neither involves a solve.

**The rest:**
- Two tests read about 67 s faster at the final tree (453 s → 385 s and 457 s → 389 s). That is in line with the
  noise of two concurrent runs of tests this long.
- The new Q7 test takes under 1 ms.
- No other test moves by more than 0.4 s.

**Why it was not acted on.** The module as a whole is not slower, and the one slower test is a fixture cost. The extra Levin work above QCD's points
(`[19-levins-work-…]`) cannot show here: the test fixtures declare no point.

## 5. What prompt 23 inherits from this prompt's harness edit

`consumer_d` in `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py` now splines $(1+z)\,d\ln M/dz$ for $T$ (the
user's decision after the Q2 stop). Its $G$ consumer (`G_part`'s `consumer_d`) was not changed. Prompt 23 will meet the
same question for $G$'s $d\ln M/dz$. Prompt 19's committed Part 4 outputs name the earlier script (SHA-256
`defd6bef…`) and were measured with the earlier `consumer_d`.

## 6. `phase_residual_integrand` must outlive `phase_residual.py`

`main.py`'s `source_grid_spacing_profile` builds the source grid from `phase_residual_integrand`, for both sectors
(`main.py:785-940`). Prompt 23 retires `phase_residual.py`. The function must be kept or moved, bit for bit, or every
stored value changes. This prompt did not touch it.

## 7. A records-only keyword in production (removed in the orchestrator's review)

`Tk_WKB_payload(…, phase=None)` took an `ExactPhase` in place of the cached solve. Only Q10's sparse stop-set arm
passed it; production never did. The orchestrator's review removed it: `te_prod.tk_object` now patches
`cached_exact_phase` for that one call, and Q10 was re-run.
