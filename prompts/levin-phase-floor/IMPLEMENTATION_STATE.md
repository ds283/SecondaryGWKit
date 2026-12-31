# levin-phase-floor campaign — implementation state

**Last updated:** 2026-12-17 · **Status: CLOSED on 2026-12-12, on the user's word** (Decisions, **Campaign close**).
Every prompt on the plan has landed or was superseded: 01, 03–06, 06a–06m, 07, 07a–07d, 08, 08a–08c and 09 landed, and 02
stopped and was superseded by 03. Gates G1–G4 are answered (§2).
- **The depth-20 cost cliff that opened the campaign is gone.** At 08's code no call at `1e-7` reaches the depth cap,
  and one call of 144,741 at `1e-8` does, held by its own round-off floor (§2.4). The cap is a cost guard at 20.
- **What a row stores about its error and convergence is stated.** `total_converged` is documented (08a–08c). Since 09
  each row also stores `numeric_quad_converged` and `total_within_request`, with its bound `A_row` in its metadata
  (§2.5).
- **Its open issues were triaged once** ([`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)). Four
  closed (§4). The other 38 stay in §3 as the record, each with a line saying where it is assigned in
  `docs/OPEN_ISSUES.md`. The four issues assigned here from other boards were ruled on those boards (§3, at its end).

*The status as it stood on 2026-11-07, kept as written:* **LAYER 1(a) AND THE STORED PHASE LANDED FOR $G$ AND $T$ — 01, 03, 04, 05, 05a and 06
landed, 02 stopped and superseded; gate G1 answered 2026-10-26; G2 written up and answered in
part on 2026-10-27 (§2.3); 06a's depth census landed the same day (C1 and C2 hold), and G2 is
answered: layer 2 is not needed at this code. Next are 07 (the stationary-point guard,
`[06-levin-accepts-a-region-across-a-stationary-point]`, the generic Levin integrator only) and 08
(fact-finding for gate G3). 07's Part A stopped before its §2 on 2026-10-27; on the user's decision
of 2026-10-28, 06b (the round-off-limited exit checks its premise,
`[07-roundoff-exit-assumes-bisection-cannot-help]`) lands first, and 07 resumes on it. 06b's code (§1–§3) landed on the laptop on 2026-10-28; its rehearsals R15/R16 and its census ran on the Mac Studio the same day and landed: W0, W1 and W3 hold, W2 (honesty where it moved) and W4 (the cap) fail, and its header issue stays open until W2 is fixed. 07's §2 then stopped again, no rung of $\Phi_w$ passing its rule because each region is accepted against its own value while the total cancels; on the user's decision the same day, 06c (global error control in the Levin driver, `[07-per-region-acceptance-misses-a-cancelling-total]`) lands after 06b and before 07's §2.** 01 ran on the Mac Studio on 2026-10-25, in parallel with
`handover` 11. Its review stopped at check 9, a records defect, and was corrected on committing by
the user's decision. **H-cancel fails P1 and P2; H-anchor holds P1–P3** (§2.1). 01 opened two
issues (§3). 03 ran on the Mac Studio the same day, Ray-free, and its review passed 9/9. **M1, M2,
M4 and M5 hold; M3 fails on its slope clause, so the mechanism as written does not hold**, and G1
decides how that is read (§2.2). H-anchor holds in every scored group. 03 opened three issues (§3).
**02 stopped at step 3 and is superseded by 03** (user, 2026-10-25):
- its noise sweep was infeasible and is not run in any form;
- N1–N4 are not scored, and N4 moves to 04.

**04 landed** (2026-10-25, on the Mac Studio at the pre-B1 tree `98e68d3`). It stopped once at step 5,
on two gates whose round-off bounds were incomplete; the user amended them (prompt §8), and its review
passed. **With the floor removed the cap goes:** R1 holds on 7 of 7 rows, with the region count down
to 0.20–0.49 % of production's. **Taking $k\tau_R$ out of $G$'s phase alone does the same, region for
region** (A1 holds, and A matched X on every row). **N4 fails on 3 of 7 rows:** the stored
`total_abserr` understates the jitter's own effect by 1.16–1.94×. R2 holds, and Q5's number is at most
6.7e-6. 04 opened two issues and narrowed four here and on other boards (§3). **Gate G1 was answered
on 2026-10-26** (Decisions below): H-anchor; layer 1(a) here, after the fingerprint fix; the
producers' stored phase after it.

**05 landed** (2026-10-26): layer 1(a) is code `120fdfe`, with the comparison tool
`tools/store_value_diff.py`.
- **$G$'s remainder is now formed node by node,** against $2\pi$ itself. $T$ is unchanged.
- **R9 and R10** (Mac Studio) both give `1b332ffa…`, and every value table is identical. Only
  `QuadSourceIntegral`'s values move: 542 of 864 totals, by a median 8.7e-5 of their error.
- **On A3 v2's depth-20 rows still capped under B1's code,** the change removes the cap on all 11:
  644 s → 4.4 s, and L3 holds on all 11.
- **Scored as written,** L1, L1q and L3 fail, only on rows B1 had already uncapped and on R5's
  55-region chain. L2 holds.
- **Two stops,** both answered by the user. The prompt's §8 wording counted timings and labels as
  values. The reading of "depth-20 row" was settled as the capped-under-$p$ reading.
- **The user closed `[00-consumer-anchoring-floor]` for $G$** on that reading (`GkTk-remedial` §4).
- 05 opened three issues and narrowed four (§3). The finding that matters beyond the campaign:
  **B1 moves 36 of 39 stored A3 v2 totals beyond their stored error**.

**05a written** (2026-10-26), on the user's decision the same day (Decisions, **05a**): $T$'s
remainder gets the same two corrections as $G$'s, the node anchor and reduction against $2\pi$.
Writing it opened `[05-t-remainder-keeps-the-anchoring-floor]` (§3). A planning measurement on 05's
run, `measure/convergence_kinds.py`, finds why 9 of 05's 11 uncapped rows stay unconverged: no
group reaches the cap. Every unconverged group either cancels across its regions, or is one region
at depth 0 whose declared error is the driver's round-off bound. It narrows `handover`'s
`[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]`, for G2.

**05a landed** (2026-10-26): $T$'s remainder is node-anchored and reduced against $2\pi$, code
`1fc349c`.
- **R11 and R12** (Mac Studio) both give `1b332ffa…`, and every value table is identical. Only
  `QuadSourceIntegral` moves: 424 of 864 totals, by at most $8.8\times10^{-5}$ of their error. No
  depth, region count or convergence flag changes.
- **On 05's 39 rows:** T0, T1, T2 and T3 hold, and T4 fails on 05's two L3 rows, unchanged.
  - Under $t$, $T$'s jitter sampled in $z$ falls from 0.20–0.37 to at most $1.3\times10^{-5}\,\varepsilon|\theta_T|$.
  - $T$'s two errors moved a total by at most $4.7\times10^{-6}$ of its declared error, and
    changed no Levin call.
- **T1 was amended before the run** (prompt §9). After the run its step rule was read by the
  true step, both times by the user. Read literally it fails on 36 aliased windows.
- **The user closed** `[05-t-remainder-keeps-the-anchoring-floor]` and
  `[04-g-phase-is-reduced-against-the-double-two-pi]` (§4).
- **05a opened** `[05a-t-phase-abscissa-rounding-remains]`: the rounding of $z = {\rm expm1}(u)$
  is what production's $T$ phase still carries at $z \gg 1$ (§3).

**06 written** (2026-10-26), G1 Q3's prompt for the producers' stored phase (README §6.2 C8).
Each `GkWKBIntegration` and `TkWKBIntegration` value stores its residual
$r = \Delta\theta - \rho.\delta$ from its small terms, and its remainder is reduced exactly
against $2\pi$. The consumers build $\varphi$ from $r$. It closes
`[02-consumer-phi-below-the-storage-granularity]` (`phase-representation`) when its §5–§6 hold.
Part B runs from worktrees if `handover` A4 holds the Mac Studio's main checkout.

**06's code landed** (2026-10-26, §1–§4, on the laptop; not yet pushed). Every stored remainder is
within half an ulp of $2\pi$ of the exact one; the consumers' $\varphi$ is noise-free on the test
geometry, window RMS at most $1.8\times10^{-10}\,{\rm ulp}(\theta)$ against 0.37–3.9 for the
old construction. The first dispatch stopped before any code on the payload's key set; the user
ruled on that and eight findings (prompt §9 point 6). §5 and §6 are pending; the header's issue
moves only in 06's records commit.

**06 landed** (2026-10-27): the producers' stored phase, code `dc9d28c`.
- **R13 and R14** (Mac Studio, from worktrees) both give `1b332ffa…`. Outside the five classes 06
  changes, every value table is identical. Inside them no cycle count changes, and the remainder
  moves by a median 0.3 $\varepsilon|\theta|$. 554 of 864 totals move, by a median
  $2.8\times10^{-11}$ relative.
- **On 05's 39 rows,** with the producers re-run in-process: U0 holds. **S1 holds**: $\varphi_G$'s
  storage noise goes, from production's quantised value to at most $8.8\times10^{-14}F$ in 6,700 of
  6,700 pure-WKB windows. S3 holds. S2 fails as written, where its metric measures $\varphi_T$'s own
  shape (W4). S4 fails on 5 rows and S5 on 3, both findings about the declared error.
- **Three stops**, each answered by the user: route (B) for reading A3 v2 under the new code, S1's
  pure-WKB reading, and check 4's reading of 05's classifier (Decisions, **06**).
- **The user closed** `[02-consumer-phi-below-the-storage-granularity]` (`phase-representation` §4).
- **P1, the finding that matters beyond the prompt.** Two rehearsal totals moved by up to
  $1.8\times10^4$ times their declared error. Investigated from the laptop: R13's are right and
  R14's are wrong, because `AdaptiveLevin` accepts a region containing an interior stationary point,
  the Kohri–Terada resonance, with an error estimate about $10^4$ too small. R13's noisier phase
  forced the bisection that found it by luck. Opened as
  `[06-levin-accepts-a-region-across-a-stationary-point]`, assigned to G2 with layer 3 (§3).
- 06 opened three issues (§3).

**06a landed** (2026-10-27): the depth census, G2's L2 (b). Every one of A3 v2's 9,280 rows was
re-run in-process at the current code, at `1e-7` and `1e-8`, on the Mac Studio in 45 minutes,
Ray-free (§2.3.1).
- **C1 and C2 hold:** no row has a region at depth ≥ 18 at either tolerance. The deepest row is at
  12 and 13 respectively.
- **C3 fails:** 19 rows (`1e-7`) and 29 (`1e-8`) exceed 06's largest depth, 11. Every one holds an
  interior stationary point, and its deep regions sit at that point.
- **C4 holds:** 06's 70 units are reproduced bit for bit.
- **Beyond the prompt:** 720 calls store-wide accept a region across a stationary point, 623 of
  them as a single region. B1's movement of A3 v2's stored totals reaches 6,187 of 8,722 rows.
- **The review** stopped on check 9 alone, a superseded script's hash with no kept file. The user
  accepted the record as it stands.

The plan is [`README.md`](README.md), written on 2026-10-25 at `effba46`. Its audit is
[`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md) §2.

The campaign owns the depth-20 cost cliff of the `QuadSourceIntegral` Levin integration, and the
honesty of the error and convergence a row stores. It first runs findings §2.6's test, extended to
two named hypotheses, H-cancel and H-anchor (README §0.2). Then it lands the remedy layers G1
admits.

**Campaign:** [`README.md`](README.md) ·
**Code:** none in 01–04; layer 1(a) in 05 (`120fdfe`, $G$) and 05a (`1fc349c`, $T$); the producers' stored phase in 06 (`dc9d28c`); every later prompt's in §1's Commit column, the last 09's `5573c5e8` ·
**Verification:** `docs/levin-phase-floor/VERIFICATION.md` (created by 01), with each prompt's
records in `docs/levin-phase-floor/NN/` ·
**Index:** [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) §1.24

> **Maintenance rule.** Whenever an entry is added to, narrowed in, or closed out of §3 or §4
> below, [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) is updated **in the same commit**: the
> row is added, moved or deleted, and the count and date in its header are corrected. An issue held
> on another board is narrowed or closed **there**. See `CLAUDE.md`.

### Decisions

**Made by the user, 2026-10-25 (README §6.1):**

| Decision | Decided |
|---|---|
| **U1** | Open this campaign from findings §2: the §2.6 test first, then the remedy |
| **U2** | A3 v2 analysis runs on the Mac Studio; the laptop's Ray is left to ChamPBH and StochasticInstantons |

**Gate G1, answered by the user on 2026-10-26 (README §6.3):**

| | Answer |
|---|---|
| **Q1** | **H-anchor stands.** H-cancel is not excluded as a minor contribution, but re-anchoring $G$ alone removes the cliff (04's A1), so the remedy starts there |
| **Q2** | **Layer 1(a): $k\tau_R$ taken out of $G$'s phase.** It is not guaranteed for every future geometry, so the prompt that lands it re-measures a wider sample: low band and `Gqr`-dominated rows. The large constant is reduced against the true $2\pi$ in extended precision, not against `TWO_PI` (`[04-g-phase-is-reduced-against-the-double-two-pi]`) |
| **Q3** | **Here, and as early as possible**, before anything else is stored. Layer 1(a) is consumer-only and lands in this campaign, not as `handover`'s D2. The noise in the producers' stored phase samples is not removed by regenerating the store. It needs its own method, and this campaign takes it up for both `GkWKBIntegration` and `TkWKBIntegration` after layer 1, before the next production build (`[02-consumer-phi-below-the-storage-granularity]`, assigned here) |
| **M3** | **Its slope clause is badly posed** (`[03-m3-slope-clause-is-badly-posed-at-round-off]`). Its ratio clause and 04's R1 carry the comparison, so the mechanism is recorded as holding (§2.2). 03's verdict as written stays beside it |
| **Layer 2** | **Deferred to G2.** Whether the driver must be told its input's floor, and whether that must reach the Clenshaw–Curtis branch (`[03-depth20-regions-are-all-clenshaw-curtis]`), is decided after layer 1 and the wider re-measurement |
| **Order** | **05 now; no fingerprint change** (revised twice the same day). The fingerprint certifies identities, tags and value-row counts, never computed values, by design, so the issue was a misreading and is closed (`handover` board §4). A prompt that changes how values are computed certifies them directly, by a rehearsal pair compared by identity (`CLAUDE.md`, campaign conventions rule 7). 05 adds the tool, `tools/store_value_diff.py`. *(Withdrawn: first, the fingerprint before 05, on the orchestrator's mistaken premise that a value table would make it see values; then a DatastoreKit computed-values feature, judged out of proportion by the user.)* |

**Made by the user after 05, 2026-10-26:**

| | Decided |
|---|---|
| **05a** | **Rows 1 and 2 for $T$, "in exactly the same way" as 05 did them for $G$:** the node-anchored remainder and reduction against $2\pi$, in a prompt 05a before 06+. G1 Q2 had left $T$ unchanged, and 05's closing note recorded only that no sampled row needed it. $G$ and $T$ enter the integrand on an equal footing, and $T$ carries both known errors. The case is correctness, not cost: neither error has been seen to drive the bisection. Row 3, the producers' stored samples, stays G1 Q3's 06+ for both. *Orchestrator's note, writing 05a:* for $T$ the rounding of $z = {\rm expm1}(u)$ (04's I1) is the same size as the floor wherever $z \gg 1$, so row 1's gain in production is expected to be of order one there; 05a measures both (its §0.1) |
| **05a §9** | **T1 amended before §6 ran** (`2db3f9e`): the code's tests showed that a $10^{-6}$ window is not resolved at large $\lvert\theta_T\rvert$, and that between nodes the remainder keeps $\varepsilon k\lvert p_z\rvert$. Each window is narrowed until resolved; the bound under $t$ admits $\varepsilon(k\max\lvert p_z\rvert + 2\pi)$. The three stale comments the code's log named were corrected (`bd38e50`) |
| **05a T1** | **T1 is read by the true step**, $\lvert d\theta_T/dz\rvert(b-a)/64 < \pi/2$, not by `numpy.unwrap`'s folded step. The user chose it without having seen either reading's numbers, which already existed on the Mac Studio. The user then confirmed it once the timing had been corrected. T1 holds (70 of 70); the literal reading's 36 aliased failures stay beside it |
| **05a close** | **Both 05a issues closed** although T4 fails, since T4's failure is 05's L3 on the same rows and ratios, unchanged by $T$; X2 opened as an issue |

**Made by the user during and after 06, 2026-10-26 and 27:**

| | Decided |
|---|---|
| **06 §9** | **Six amendments to the prompt** (`59d4070`, `7b6c1cd`, `9f66622`): $\varphi_G$'s sign; R14 must give `1b332ffa…`; the cycle-change bound; S1 scored on pure-WKB windows only (a numerically seeded value's $\Delta\theta$ carries the numeric integration's own error); two source greps and the payload's key set named in §2; $\varphi_G$ and the agreement check in `_build_phase`, a disagreement warning rather than raising; closed-form fixtures forming the residual in double |
| **06 route (B)** | **$s$ reads a certified scratch copy of A3 v2** with the three nullable columns added, since no post-06 tree can open a pre-06 store: *"We have to be practical and pragmatic. The repo rules are there to prevent cheating, not to get in the way of honest work."* |
| **06 S1** | **Pure-WKB means `z_init == z_source`**, reading (I): *"Clearly (I)."* Ruled with no S1 number in existence. The prompt's "null" was the laptop's error |
| **06 check 4** | **Passes**: 05's classifier exempts `QuadSourceIntegral` alone, and its 185 `UNCLASSIFIED` all lie inside the five classes 06 changes, with 0 outside |
| **06 close** | **`[02-consumer-phi-below-the-storage-granularity]` closed** on S1 and S3, with S2's failure read as the metric's (W4). R13, R14 and the scratch copy of A3 v2 are kept |
| **06 P1** | **The stationary-point guard belongs here**, as a generic fix to the Levin integrator: *"We are supposed to deliver a function Levin integrator, and this is needed whether or not we plan to use the integrator as part of the 1-loop machinery. So we should fix this now, generically."* The stationary points are located in advance from the closed-form $\theta'$, and the driver refuses a region whose $\theta'$ changes sign or nearly vanishes. The time integrals must also run late enough to include the QCD crossover and $e^+e^-$ annihilation for the configurations that resonate during them, which the advance location makes possible |

**Made by the user at gate G2, 2026-10-27** (§2.3):

| | Decided |
|---|---|
| **G2 L2** | **A census first, then the decision:** *"L2 (b) first, then make a decision whether layer 2 is needed. As you say, it doesn't look to be required."* Prompt 06a re-runs A3 v2's rows at the current code for the depth distribution; the user decides layer 2 on it |
| **G2 Q4 (i)–(ii)** | **"Prompt 07 becomes the stationary point guard."** `[06-levin-accepts-a-region-across-a-stationary-point]`, fixed generically (Decisions, **06 P1**). The round-off-limited exit where the guard fires is part of it. Its open choices, (α)–(γ) in §2.3, are proposed in 07's prompt and settled when it is written |
| **G2 L2, decided** | **Layer 2 is not needed at this code; revisit after 07 or later.** On 06a's census no Levin call bisects to the cap: the deepest row is at 12 (`1e-7`) and 13 (`1e-8`), and what depth remains is at stationary points. *"What we need is layer 3 to fix the error estimates. When that happens we may find that some of these regions need to be bisected more aggressively, and then the layer 2 question becomes open again."* Layer 3 is 07 and what G3 decides on 08. `[04-x-at-1e-8-still-reaches-depth-20]`, `[03-depth20-regions-are-all-clenshaw-curtis]` and `[05-b1-uncaps-most-cheap-depth-20-rows]` are closed (§4) |
| **07 scope** | **07 is the generic Levin integrator only.** 06 P1's requirement that the time integrals run late enough to include the QCD crossover and $e^+e^-$ annihilation, for the configurations that resonate during them, is physics: *"Leave this out of 07 and we'll make that change in a separate prompt."* Opened as `[06-time-integrals-must-reach-late-resonances]` (§3) |
| **07 (α)–(γ), (ii)** | **Settled in writing 07** (prompt §0.2). **(α)** The location uses the closed-form phase rate, never physics, and lives in the integrator's generic code, `_adaptive_levin`: *"We want all callers to be protected"*; `adaptive_levin_sincos` *"is just a facade … the wrong place for the stationary phase check, which is generic and does not depend on the basis"*. The basis supplies its phases and rates through two new interface methods. **(β)** An explicit window of phase half-width $\Phi_w$ round each point, not a bisection cascade to $6\pi$, which *"may anyway be too wide or too narrow"*: at the window's edge $\theta'^2/|\theta''| = 2\Phi_w$ whatever $\theta''$ is, and the window spends no bisection depth. **(γ)** A minimum of $|\theta'|$ counts as a nearly coalescing pair when its Airy parameter is below $\Lambda_c$: *"I'd like to see how this works out numerically"*, so $\Phi_w$ and $\Lambda_c$ are measured by fixed rules at a planned stop. **(ii)** The round-off-limited exit is barred in window pieces and guarded regions |
| **A3 v2's scratch copy** | **Kept for now** (`var/levin-phase-floor-06/wider/state/a3v2_copy/` on the Mac Studio, 06's route (B)). It is how a tree after 06 reads A3 v2's rows, for 07's and 08's re-measurements. The user is to be reminded to retire it later; A3 v2 itself is likely to be rebuilt after 07, depending on `handover`. **Retired 2026-12-09**, after 08, on the user's word: *"Prompt 8 … has now landed. A3 v2's scratch copy … is therefore no longer needed. Please can we retire it?"* Its five files equal to `copy_files_certified.txt` by SHA-256, it was given a sidecar (`store create`), its fingerprint written (`0e32f24a…`, as 06 recorded), and a dry run matched it with no run or sidecar naming it; then `store retire` deleted the five files (408 MB). The sidecar stays beside them as the `retired` record (`docs/levin-phase-floor/08/a3v2_copy_retired/`). A3 v2 itself, in `var/datastores/`, is unchanged |
| **06a check 9** | **The record is accepted as it stands:** *"Yes, just accept as it stands."* `out/cmd/17` names the first, superseded `c0.py` (`b33229d8…`), whose text was not kept (deviation 15); C0's verdict rests on `out/cmd/18` |
| **07 §2 reference** | **Any acceptable method** (2026-10-28), after Part A found `mpmath.quad` as written gives no correct digit at $10^7$ rad: *"we can compute the integral by any acceptable method"*. Family (R) is computed both by the complex error function and by contour integration, which must agree: *"I would like to be sure we are getting this part of the integrator right. It is the science-critical step."* Family (C) by contour. **$\omega$:** *"some cases where `omega` is zero, and some where it is not … A few cases with `omega=1` seem sufficient"*. 07 §9 points 2–3 |
| **07 LG stop** | **Fix the round-off-limited exit first** (2026-10-28). A seeded `test_JJJ` draw missed its tolerance under 07's §1 because the exit accepted the Levin range beyond a window at depth 0, on a floor bisection would have cut by ~$10^4$. The user: *"Fix it now. A prompt that runs before 07's §2."* That is 06b; `[07-roundoff-exit-assumes-bisection-cannot-help]` (§3) |
| **07 §2 stop** | **Global error control in the Levin driver, before 07's §2** (2026-10-28). 07's §2 picked no rung of $\Phi_w$: every (R) case honest at every rung, but 1–3 per rung unconverged, all at $x_s = 0.7236$, $\omega = 0$, where $f_{\cos}(x_s) + f_{\sin}(x_s)$ nearly cancels and $|I|$ is 14–17× smaller; declared/requested 1.0–6.7 while the true error met the request in every case. Each window piece is accepted at `rtol` against its own value, so the summed allowance is `rtol`$\sum|v_i|$ against a request of `rtol`$|\sum v_i|$. The parent passes the same cases only narrowly (declared/requested 0.88, 0.30, 0.74). Λ_c came out at 4 on every rung, by the supplement. The user: *"The fully global scheme sounds like the right problem to solve, for the CC algorithm around the stationary point, and the Levin scheme in general … Otherwise we are just treating the symptoms rather than dealing with the actual cause."* and *"Yes, please go ahead with 06c. I realise all existing computed values will move under this change."* That is 06c; `[07-per-region-acceptance-misses-a-cancelling-total]` (§3). The same defect one level up, in `QuadSourceIntegral`'s per-call shares, is `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, for G3's Q4 (v). 06c overtakes Q4 (iv): the length share goes |
| **07 Part A lands** | **07's code lands as reviewed, and Part B's dispatch is written** (2026-11-07). The orchestrator's review of `ad732887` passed all eleven checks of its note §A.3: scope, the protected functions and constants by AST, the construction read, the seven roots (103, 781, 39, 156, 280, 127, 64, all OK), test 1's and 5's parent failures re-run in a scratch worktree and both references recomputed by an incomplete-gamma closed form, breakages (i) and (iii) re-applied, §2.2's 124 units re-run bit-identical on the committed module, z12 and w03 replayed, the earlier records against the tarball, and the records. On landing: *"Yes, please land it. Push. Then, write, commit, and push the dispatch addendum for Part B."* So `ad732887` was pushed and the note's §B.5 written; Part B starts on the user's word |
| **07 Part B stop 1** | **Part B held before the census; the zero-rate case fixed by Rule A, an amendment to 07** (2026-11-08). Part B began on the user's word (*"Please start Part B on the Mac Studio"*), at `74600350`, through a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf07-7460035`. R27 and R28 both give `1b332ffa…`; S0 holds (R27 equals R26 in all 143,831 `QuadSourceIntegral` fields and every other value table); outside `QuadSourceIntegral` R28 equals R27; 640 of 864 rows located nothing and are bit-identical. At planned stop 1 the agent asked how to get each located point's kind and $z$, which the store does not keep. The user: *"I approve the replay. Also, add a reference to check 2 or 3 of the `q-r` calls, to settle whether R28 is honest. Hold Part B before the census."* The replay reproduced all 470 calls that located a point; S1 and S2 hold. 26 `q-r` calls with $q = r$ located 4,097 points each, every scan sample of a rate identically zero (`[07-location-on-an-identically-zero-rate]`); on three referenced calls both stores are honest (R28 at 0.179, 0 and 0.069 of its error). Asked why a constant phase is integrated at all, and why the C2 gate does not catch it, the orchestrator traced it to location running before the gate; the user chose: *"Yes, rule A alone, please. Open a separate issue for the `6pi` gate. We'll deal with this afterwards, as you say. Record the resonance issues as belonging to the one-loop build and point at the planning document. Please make the fix as an amendment of 07."* So: prompt 07 §10 (Rule A), a second code commit on the laptop, then R29 in R28's place and the census at the amended code (the note's §B.6). Opened `[07-location-on-an-identically-zero-rate]`, `[07-location-cuts-a-flat-stretch-at-every-zero-sample]` and `[07-c2-gate-threshold-was-never-measured]`; opened and assigned to the one-loop build `[07-equal-momenta-difference-group-beats-at-zero-frequency]` and `[07-located-resonance-crossings-are-counted-not-stored]` |
| **07 amendment lands** | **Rule A lands as reviewed; Part B resumes with R29** (2026-11-08). The orchestrator's review of `adffa21b` (the note's §B.6) passed all five checks: scope, only the allowed paths, the stashes and `wip/` as hashed before dispatch; by AST against `ad732887` only the location, the guard's handling of a skipped phase and their threading change, `adaptive_levin_sincos` in its docstring only; §2.2's 124 units re-run on the committed module, bit-identical to run 2 (no call of §2 has a phase below $6\pi$); breakages (x) and (xi) re-applied, caught by test 13 (a) and (d), both passing unbroken; the seven roots 107, 781, 39, 156, 280, 127, 64, all OK; the records. On the user's word: *"Yes, please push both, then write and push §B.7, and send to the Mac Studio to be executed."* and, on the agent's O9, *"Yes, please add O9 to the 6pi gate issue."* So `2ddd3306` and `adffa21b` were pushed, O9 narrowed `[07-c2-gate-threshold-was-never-measured]`, and the note's §B.7 was written as Part B's resumed dispatch |
| **07 stop 1′** | **R29's four guarded blocks are findings; the census goes ahead** (2026-11-08). Part B resumed at `e182bc7a` (the note's §B.7) in a third worktree, `SecondaryGWKit-lpf07-e182bc7`. R29 (`levin-phase-floor-07-r29-guard-rule-a-20261108T123429`) gives `1b332ffa…`. Against R28, 90 Levin records changed, every one a call R28 located and Rule A skipped: 86 equal R27 bit for bit (the 26 `q-r` calls and 60 analytic `2pt5` J4/Y4 blocks), but in 4 analytic blocks the C2 gate's estimate on the root leaf (19.160, 20.196) exceeded `SIX_PI` while Rule A's $V$ (15.113, 15.896) did not, and the nodal guard caught the root (O9's case). The rehearsal agent stopped on §B.7's rule as written. The orchestrator's recommendation: go on, with the four reported as findings and referenced in each store; the rule was the orchestrator's error, to be corrected at the records commit. The user: *"Yes, please proceed as you recommend."* All three stores are honest on all four blocks (at most $6.2\times10^{-4}$ of abserr); S1 and S2 hold on R29; R29's regions are 114,460 (R27 114,826, R28 227,883). At planned stop 1′: *"Yes, please go ahead. There seems no reason not to. We may have to come back to the O9 issue but that is best done after the census anyway."* So the census agent was dispatched |
| **07 Part B stops 2–4** | **All eight $k$; the census; the references on a subset; the cross-check** (2026-11-08 to 2026-11-09). **Stop 2,** after Gate V0 (which holds): V4's stratification over "all six" $k$ that carry stationary points was the prompt's factual slip, since all eight carry them: *"Please keep all 8 `k` and launch the census"*. The census `levin-phase-floor-07-census-20261108T171137` ran 18,560 of 18,560 units in 22,708 s, none over budget (checkpoint `03dfe786…`). **Stop 3,** the census done and V1 re-scored by the orchestrator's own reader: *"Yes, please do that"* (step 7: scoring V1–V3 and V5, V4's captures and the projection). **Stop 4,** a §6 stop: four readings on all 24 of V4's calls projected at about 9 days (775,468 s; 1,163,202 s with the margin). *"Take your recommended option of FCC at both resolutions plus QAWO where it is projected to be 30 minutes or less. It costs only a few hours for an independent check of many calls. Calls without QAWO should be scored on whatever references we do have, either one or two FCC readings."* So 74 readings (FCC r1 and r2 on all 24, QAWO r1 and r2 on 13), run `levin-phase-floor-07-references-20261109T005328`, about 25.6 h. **The cross-check,** asked for at stop 4, beyond §6: *"Yes, please do the cross-check on `rtol`s and the list of calls where `06m` and `07` differ by more than the stated error. We can decide on a sample of references to sort of what these difference really show, later."* Its rule was fixed before any result (`census/state/xcheck_rule_20261109.md`): 2,484 pairs, $r_g \le 1$ in 2,482 and $r_{06m} \le 1$ in 2,432; 843 calls differ beyond $\max$(abserr): (a) settled for 07 31, (b) 0, (c) undecided 786 (396 rows), (d) 0, (e) 26 |
| **07 results** | **07's records land; the header issue closes; the early roundoff stop and O9 go to 07a** (2026-11-10). The Mac Studio orchestrator's §B.3 review passed all nine checks (`docs/levin-phase-floor/07/review.md`). S0–S2 and V0–V3 hold; V4 fails (5 of 24 at 2.21–3.16× $\text{abserr}_g$, each converged with its window stopped by §1.3's `iroff1` while leaves still fell; 06m 497–30,400× on the same calls) and V5 fails as written (Decisions, **G2 L2, reopened**). On the laptop S1, V4 (v00, v08, z12) and two rehearsal rows were re-checked exactly, every figure the same (`VERIFICATION.md` §7.7). The rulings: on the header issue, *"`[06-levin-accepts-a-region-across-a-stationary-point]`: I didn't address this, but yes, please close it"*, on V2 holding (no returned Levin leaf crosses a stationary point); on O9's census calls (28 guarded, and 154 unguarded with a skipped phase and a sign change), added to the $6\pi$ issue: *"I think so"*; on the 786 undecided calls, *"these are undecided because we don't have references for them? If so, then yes, we attribute them to 06m's errors for the time being, on this evidence."* (V4 referenced 12 of them; 06m fails all twelve by 356–$5.2\times10^5$×, 07 is honest on 7 and 2.2–3.2× out on 5). On what follows: *"I agree we fix the early roundoff stop and the O9 problem. These are issues where the problem and the fix are both clear."* So `[06-levin-accepts-a-region-across-a-stationary-point]` moves to §4; `[07-iroff1-window-stop-can-leave-a-call-dishonest]` is opened from the census agent's proposal and assigned to prompt **07a**, with `[07-c2-gate-threshold-was-never-measured]`'s O9 (one consistent estimate of a phase's variation for the gate and Rule A), 07a not yet written. Recorded in the log, not as issues: the 786 undecided calls, and the lone-`G` minima (236 calls per rtol, 6 or 19 minima, λ about $10^{-7}$–$10^{-6}$, all converged). **Housekeeping,** in its own commit: *"Yes, please go ahead with the cleanup as listed."* on the laptop 07's four stashes and `var/levin-phase-floor-07/wip/` dropped and the copy-back directories deleted; on the Mac Studio ten rehearsal stores (R13–R16, R23–R28) retired with their sidecars kept, the older census run directories trimmed, the working directories deleted and the three 07 worktrees removed (`docs/levin-phase-floor/housekeeping-2026-11-10/README.md`); R29's store, 07's census and references run directories, `var/levin-phase-floor-07/` and A3 v2's scratch copy stay |
| **G2 L2, reopened** | **V5 fails, but says nothing specific about stationary points; whether any call should reach the cap is 08's** (2026-11-10). V5 (07 §6): 23 `G+q+r` calls that locate their root hold 2–54 leaves at `depth_max`, 3 of them converged; no unit over budget. The prompt said a V5 failure reopens L2 (Decisions, **G2 L2, decided**). The user: *"I don't see what value `V5` has if there are other regions that go down to the depth cap."* The orchestrator agreed that V5's premise was stale, its own error: V5 was written on 2026-10-27 from 06a's census, where no Levin call outside the stationary points reached the cap, and 06g–06m's trust-test changes since then left calls at the cap outside the 720 (06m's census: 114 group calls unconverged there, 105 holding an untrusted leaf at `depth_max`), which it did not re-check at Part B's dispatch. Inside the 720, 62 of 07's 64 unconverged group calls carry the same signature (an untrusted leaf at the cap, the call's error within its request). V5 is scored fails as written. L2 is reopened as one question for 08: whether any call should reach the cap. *"Include the cap experiment in prompt 08. That sounds like a better place to put it. We can make 07's records commit and the housekeeping commit now. Then we will need a prompt of the early roundoff stop and O9."* The experiment: re-run the about 227 calls with a leaf at the cap (160 units, 1,352 s serial at cap 20) at caps 22, 24 and 28, about 40 min on six workers at worst |
| **07a** | **07a written: the stop's fix chosen after replays; O9 by location without an estimate and an exact variation** (2026-11-10). The orchestrator's fact-finding and a check of QUADPACK's `dqage` against netlib found 07's §1.3 departs from it four ways: no skip when a half's estimate is unresolved, counts on the declared $e'$ not raw estimates, a value tolerance of $10^{-5}$ whatever the request, and a stop that reports success where `dqage` sets `ier = 2`; where the five failures' excess error lies is not measured. The user: *"Yes, replay the calls on the Mac Studio and then stop so that we can assess what to do."* On O9 the user asked why the gate and Rule A disagree at all, and how a region sent to Clenshaw–Curtis can have a half sent to Levin; the orchestrator explained that both estimate $\int|\theta'|$ (the gate as the mean of $|\theta'|$ on 16 nodes times the width, biased 0.47–8.43× by shape and not monotone under bisection; Rule A by the trapezoid on the scan), that the gate re-decides on every region, and that routing (R1) and locating (R2) are separate requirements, which Rule A's shortcut had tied together. The user: *"These seem completely orthogonal to actually computing the right phase variation across the region."* Then: *"Yes, please write the O9 fix using the method you describe above: (B) for location, then route on |theta(b) - theta(a)| evaluated on regions where theta is monotone."* In writing it the orchestrator took (B) as skipping only a rate identically zero, not every phase without a sign change, which would drop 07's located minima; and gave a region whose nodes show a sign change the node-partition sum, a lower bound. On the census: *"If we need a full census for 07a, then we are going to be running it anyway. Is your question "can we re-use that as the 'before' for prompt 08"? If so, then I would think so, provided the code doesn't move significantly between."* So 07a's census is 08's "before" |
| **07a Part A** | **Part A's measurement: the window's stop is not the cause; (d) chosen defensively; H3 opened** (2026-11-12). Part A ran on the Mac Studio at `f93aafd0` (07's code), through a laptop orchestrator session, in the worktree `SecondaryGWKit-lpf07a-f93aafd`. At stop 1 the user ruled: *"run all the calls needed for the H3 attribution in full; no (b) or (g) on the 396 class-c captures; and fix the O9 issue as originally planned."* The user also added an O9 check on the H3 leaves (*"Yes, add it to the agent's work."*) and scored the pairs on $r_g$ (*"happy to follow your recommendation of using `r_g`"*). At §2.5: every replay at 07's code reproduces 07's census, 430 of 430. No variant moves V4's five failures (3.16, 2.21, 3.08, 2.38, 2.53); (b2) and (g2) never converge, at 764,283 regions against 2,386. The attribution, 24 calls, all closing: the whole excess of all five is in one Levin leaf beside the window, its true error 2.66–7.44× its $e'$, in three a seed region never bisected; the windows' parts are $10^{-9}$–$5\times10^{-7}$ of abserr. O9 moves none of them. The orchestrator's §A.3 review agreed on every check. The orchestrator first recommended no change. The user: *"isn't there a risk we stop too early, though? `dqage` made its choice of stop rule for a reason. Why should we not keep the `dqage` stop rule defensively, even though it barely makes any difference here?"* On the revised recommendation: *"Yes, write §1.2 on (d)"*: `dqage`'s skip and raw estimates, the value test at $\min(10^{-5}, {\rm rtol})$, `converged` unchanged (no `ier = 2`; 07a §9.3). On (d) the 396 move by at most $1.8\times10^{-7}$ of abserr, and no flag changes. *"H3 defect: yes, this is an issue to fix in a separate prompt"*: `[07a-levin-leaf-beside-a-window-understates-its-error]` opened. On 07 against 06m, V4's 12 class-(c) rows already favour 07 on every one (07 0.0005–3.16×, 06m 497–$5.2\times10^5$×) but were not drawn at random: *"option 3 sounds good for the H3 prompt"*, a random reference sample of about 30 of the 396 rows as that prompt's measurement. *"Yes to the §9.6 closing condition"*: `[07-iroff1-window-stop-can-leave-a-call-dishonest]` closes if W7 and §5 hold. §1.2, §1.3 and §9 written; Part A's records in `docs/levin-phase-floor/07a/measurement/` |
| **07a Part B stop** | **Part B's code agent stopped before its commit: $V$ needs the raw phase, which a LiouvilleGreen test forbids; the test narrowed to its purpose** (2026-11-12). Part B was dispatched at `a9f6abc3` on the user's word (*"Yes, dispatch Part B!"*), to a laptop subagent in the main checkout. Its code was otherwise complete: §1.2 equal to Part A's variant (d) bit for bit on eight window problems; every test of §3 and §9.4 passing and breakages (i)–(ix) caught; AdaptiveLevin 107 → 116, the other roots equal but LiouvilleGreen. There `test_the_raw_phase_is_never_evaluated` fails on both spans: §1.1 builds $V$ from `theta["theta"]`, which the test forbids Levin to evaluate when `theta_mod_2pi` and `theta_deriv` are supplied, because the raw phase is limited to $\epsilon\,\theta$. The orchestrator reproduced it, and offered two ways: keep §1.1 and narrow the test to its purpose (the raw phase only ever differenced for routing, about two ulps of $\theta$, never in a value), or build $V$ from $\theta'$ by Clenshaw–Curtis weights. The user: *"Option 1, and record the 6π finding on that issue"*. So 07a §10: the test rewritten as a constant-shift invariant, two LiouvilleGreen docstrings corrected, breakage (x) added. In the draws three calls inside passing tests lose convergence at rtol $10^{-10}$, each with one region of $V$ 18.73–18.83 sent to Clenshaw–Curtis where 07's estimate (18.89–19.07) sent it to Levin; recorded on `[07-c2-gate-threshold-was-never-measured]` |
| **07a Part B lands** | **Part B's code lands as reviewed; Part C's dispatch written** (2026-11-12). The orchestrator's §B.3 review of the code commit passed all eight checks: scope (only §B.2's paths and §10's three LiouvilleGreen files, nothing under `var/`); by AST against `dadd63a0` the floors, the trust yardstick, the nodal guard, the window constants, `SIX_PI`, the LU threshold, the depth limit and `adaptive_levin_sincos` unchanged, the two LiouvilleGreen modules in docstrings only; the construction read against §1.1 and §1.2 (the count, raw errors and resasc as Part A's variant (d)); the seven roots 116, 781, 39, 156, 280, 127, 64, all OK; test 2's, test 5's and 14 (d)'s problems re-run at the parent and the commit, each as its comment says; breakages (i), (ii), (iii), (ix) and (x) caught; z12 and v08 replayed at the commit, bit-identical to 07's census (0.718, and v08's 3.16 as §9.5 predicts); the records, where the log's copies of §5's and §6's predictions were found truncated (a line offset from §10's amendment) and re-copied by the agent in an amend before the push, giving `1ec734d7`. Deviations 19, accepted, including 17 (a matching clause in the rewritten test module's class docstring). On the user's word: *"Yes, please land it – then write, commit, and push the Part C addendum."* So `1ec734d7` was pushed and the orchestrator note's §C.5 written, with §C.0 re-checked read-only on the Mac Studio (R29's store, 07's census run directory and the scratch copy by SHA-256, 160 files OK; the lock free; nothing running). Left for the user: the agent's Observation 1, four comments made stale by §1.1 (`bessel_phase()`'s docstring, `three_bessel_integrals.py`'s `residual_log_deriv`, a `ComputeTargets` test comment). The user: *"Fix the stale comments now, then dispatch Part C"*. The orchestrator's sweep found three more passages making the same claim, that Levin never evaluates `theta` (`test_three_bessel.py`, two in `test_quadsource_integral.py`), and corrected all six in a docstring-only commit after `4bf50d34`: the AST of each of the four files without docstrings is unchanged. `QuadSourceIntegral.py`'s note that consumers take only sin and cos of `theta_mod_2pi` is still true and was left. Part C is dispatched at `4bf50d34`, as §C.5 says; the fix touches no code it runs |
| **07a Part C** | **07a's records land: W7 fails on 25 minima windows, the window-stop issue stays open, a new issue on auxiliary trust-check routes** (2026-11-13). Part C ran on the Mac Studio on 2026-11-12 at `4bf50d34`, through an orchestrator session there; its §C.2 review passed every check (`docs/levin-phase-floor/07a/review/review.md`). At stop 1, on the 49 R30 records whose abserr moved alone: *"Yes, resume the rehearsal agent with the replay"*; the replay put each on one auxiliary trust-check solve. At stop 2, on how W1 classes a call (Q1) and what "bit for bit" compares (Q2): *"Yes, A for Q1 and call's outputs for Q2; launch the census"*, so every solve counts as a region whose route or LU choice may differ, and the call's outputs are compared with the location record set aside. At stop 3: *"Yes, resume the census agent for scoring"*. At scoring W5 failed as worded, on node-partition sums in forced window solves, which route nothing: *"Yes, W5 gated only, and take references for both calls"*. So W5 is scored on gated solves, and references were taken for `1-34599` and `3-678` (an own-class call where 07 and 07a disagree beyond both errors, and an aux_only call whose declared error shrank 11×): 07 dishonest at 4.03× on `1-34599`, 07a honest on both. The results (`VERIFICATION.md` §7a): S0′–S4 and W0–W3 and W5 hold; W4 and W6 fail as predicted; **W7 fails, not predicted** (25 lone-`G` minima-window calls at `1e-8` move by 0.0066–0.145 of abserr, their windows no longer stopping under the value test at $\min(10^{-5},{\rm rtol})$; Part A's basis held no minima window). The laptop's copy was checked by SHA-256 and W4, S1 and two rehearsal rows re-checked exactly. The orchestrator proposed four issue changes; the user: *"Yes to 1–4; keep R29 for now; make the records commit."* (1) `[07-iroff1-window-stop-can-leave-a-call-dishonest]`'s closing condition (W7 and §5 hold) is not met: it stays open, narrowed to W7's 25 calls, with references for two or three of them as its next step, which may join the H3 prompt's random sample. (2) `[07-c2-gate-threshold-was-never-measured]` loses O9 (W3 and W5 hold) and gains the census's route changes and `1-34599`. (3) `[07a-trust-check-auxiliary-route-moves-the-declared-error]` is opened from the census agent's item 5 and the rehearsal agent's item 1. (4) `[07a-levin-leaf-beside-a-window-understates-its-error]` stands, with W4 and W6 reproduced. Recorded in the log, not as issues: the Mac Studio's retention (06g's census records gone, 06m's checkpoint trimmed, 07's worktrees removed), the readers' random subsamples, analytic blocks storing no value, and the forced solves' `phase_span`. Kept: R29 and R30, 07's and 07a's census run directories (07a's is 08's "before") and A3 v2's scratch copy (for 08) |
| **07b** | **07b written: the H3 leaf's mechanism measured before its fix, with references taken across the census** (2026-11-13). The orchestrator offered three next steps after 07a: the H3 prompt with an extended reference sample, 08 on 07a's census, or the $6\pi$ measurement alone. The user: *"I think A next"*. In writing it the orchestrator read 07a's Part A attribution and the trust check: in v08, v12 and v17 the carrying leaf is the depth-0 seed region from the window's edge, checked one level down and trusted, its declaration $\max({\rm residual},\delta_1)/(1-r)$; it can understate through an error common to every level (the module docstring records one near a stationary point), a pre-asymptotic $r$, or the inputs at the window's edge; and `[06b-moved-calls-declare-less-than-their-error]` is "an error common to a region and its halves", never diagnosed. On the questions put: whether the random sample also draws from the whole census, *"Q1 - also take some calls at random from the whole census, to give us a sense of what happens."*; the targeted calls for W7, auxiliary routes and own route changes, *"Q2 - yes, include these extras"*; testing 06b's under-declaration for the same mechanism, *"Q3 - yes, include this"*; the name, *"Q4 - 07b is fine"*. So 07b runs as 07a: Part A on the Mac Studio (§2) ends at a planned stop where the user chooses the fix; the references are taken once and score 07a's code now and 07b's in its census; 07b's census, not 07a's, becomes 08's "before", since the fix moves stationary-point values. Assigned to 07b: `[07a-levin-leaf-beside-a-window-understates-its-error]`, `[06b-moved-calls-declare-less-than-their-error]`, `[07-iroff1-window-stop-can-leave-a-call-dishonest]` (its references) and `[07a-trust-check-auxiliary-route-moves-the-declared-error]` (its references) |
| **07b Part A stop** | **Part A's stop: only (f) qualifies, by making calls unconverged; the user extends Part A, with an adaptive window** (2026-11-15). Part A ran on the Mac Studio from 2026-11-13, through the laptop orchestrator, in the worktree `SecondaryGWKit-lpf07b-436ed5d` at `436ed5d4` (07a's code), and stopped at §2.6 on 2026-11-14. Every replay at 07a's code reproduces its census, 187 of 187. **The mechanism:** a trusted Levin leaf carries an error common to itself, its halves and its quarters. Beside a window (v08, v12, v17) the depth-0 leaf's first spacing is 285–1010 $\ell$ at the edge, the error is in the eighth beside the window, and it falls about as $\Phi_w^{-3/2}$. Away from windows (v09, `1-34599` at 07's code, 06b's four) the ends are resolved and the error is still common. The inputs are excluded: $\theta'$ agrees with the phase to $4\times10^{-9}$. **Honesty at 07a's code:** V4 5 of 25; R1 9 of 30 class-(c) rows at both rtols (1.19–10.8), 07 nearer than 06m in 60 of 60; R2 none of 30 (largest 0.805); 06b's 24, 4 (17 at 06b's code); R3 none; each pair's `1e-7` member (1.18, 1.08). **The variants,** against (a)'s 32 converged and dishonest, 1 unconverged and 7,993 regions: (b4) and (b8) 24, and each makes previously honest calls dishonest; (c) 15; (d) 10 with 29 unconverged; (e) 11 (the no-window carriers and the pairs) with 1 unconverged at 1.31× the regions; (f) 0, qualifying, with 61 unconverged at 2.74× the regions, v08 among them at 0.0027 of its abserr. **Deviation 16:** the agent's projection of the references omitted the direct segments (9.92 h, about 307 h by 07a's model), and §8's 36-hour stop was not taken; Part A took about 31.5 h. The orchestrator's §A.3 re-checks agreed on every point: scope, three replays in hex, 06b's 24, v08's leaf, the draws from their seeds, all 74 references and 148 scores, §2.5 item 4 for all seven variants, and v08 under (e) and (f). Asked why a wider window is not the fix, the orchestrator answered from the (b) replays: the error falls only 2.6–2.8× per doubling, the leaf's declared error falls with it (v12's carrier 7.44, 6.30, 8.55 $e'$ at $2\pi$, $4\pi$, $8\pi$), and moving every edge breaks honest calls. The user: *"I am going to choose the extension"*, and *"Yes, include the adaptive window variant; write the extension"*. §2.7 written: (X1) (e)'s remainder leaf by leaf; (X2) what separates the no-window carriers, a solve at another order first; (X3) why (f)'s leaves chase to depth 20; (X4) unconverged calls within their abserr; variants (g1) and (g2), the window doubled from $2\pi$ while (e)'s edge test fails, to $8\pi$ (07's calibration's widest clean rung), (g2) then applying (e); (h) (e) with a no-window rule; (i) (f) without the chase. The same calls, references and code; no new call reference; a 12-hour stop. On deviation 16 and the dispatch, asked whether to accept the run despite the missed stop and to commit, push and send §2.7 to the Part A session: *"Yes to both; commit, push and dispatch the extension"*. The issue proposals in Part A's `issues.md` wait for the fix's choice |
| **07b extension stop** | **The extension's stop: the fix is variant (h); the chase is opened as an issue** (2026-11-16). The extension (§2.7) ran on the Mac Studio from 2026-11-15 in the same worktree and stopped on 2026-11-16. Three variants qualify against the tree's 32 converged-and-dishonest calls on the 187: (f) 0, with 61 unconverged (59 within abserr) at 2.74× the regions; **(h) 0, with 3 unconverged (1) at 1.89× the regions and 1.76× the wall**; (i2) 0, with 59 (57) at 2.68×. (h) is (e)'s edge rule (at a window edge, $|\theta'|$ at the edge node and its grid neighbour within 2×) with a range rule for a leaf touching no window ($|\theta'|$ ranging at most 10× over its nodes), run after the tree's trust test on a trusted Levin leaf. Its three unconverged calls are v04, unconverged at the tree too, and R2-28 at both rtols (one region at the tree; 296 regions at depth 20 under (h), at 1.107 of its abserr), the only call (h) makes less accurate. (g1) and (g2), the adaptive window, do not qualify: at $8\pi$ the edge still fails on 89 of the 98 calls with a window, and (g1) makes v07, v19 and R1-x317 dishonest. X2 found nothing in a leaf's own solves that separates the no-window carriers (18 candidates, best margin 0.76); every dishonest scored leaf spans a rate range of 49.4 or more. X3: under (f) the refused leaves are chased to depth 20 (4,374 leaves in 61 calls), the trust check running at the noise level below the window stop's reach; (i) and (i2) tried to stop it and failed. The orchestrator's §A.5 re-checks agreed with the agent: replays under the tree, (h) and (g2) (R2-22 under (h) equal to 07a's census; R2-03, v08 and v13 in hex), §2.5 item 4 re-scored for every variant, and family (R) under (a), (g1) and (g2). The orchestrator relayed (f), (h) and (i2) and recommended (h), with the chase as an issue for a later prompt. The user: *"Go with (h), and record the chase as an issue"*. Prompt §1, §3 and §9 written for (h): constants `_LEVIN_EDGE_RATE_RATIO_MAX = 2.0` and `_LEVIN_LEAF_RATE_RANGE_MAX = 10.0`, `converged` unchanged, two refusal counts, (h)'s module as the reference implementation (U8), the census projected before it runs with a 48-hour stop. On the orchestrator's own additions (the 48-hour stop, the stop if no synthetic call is dishonest at the parent, U8 with Part B's review replays, and the names): *"Yes to all four choices - they're fine; commit and push it"*. `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]` opened, not assigned; the agent's other issue proposals wait for 07b's records commit |
| **07b Part B stop** | **Part B's code agent stopped before its commit: a LiouvilleGreen test's premise no longer holds under the range rule; the assertion restated to its purpose** (2026-11-16). Part B was dispatched at `c768c4ad` on the user's word (*"Yes, dispatch Part B"*), to a laptop subagent in the main checkout, after the seven roots' baselines passed there. Its code was otherwise in place, uncommitted: §1.1–§1.5 (`_leaf_rate_rule`, the two constants and counts); `test_levin_rate_rules.py`, 13 tests passing, with (b) and (c) dishonest and converged at the parent (7.6× and 103× their abserr; (b) from a random scan of 600 quadratic-phase calls, family (R) giving none) and honest at the commit; three existing AdaptiveLevin tests changed where the rule acts, none converged → unconverged; 22 calls and the failing test's five rungs identical to (h) field by field. `test_three_bessel.py`'s `test_quadrature_refinement_is_not_a_certificate_of_phase_accuracy` asserts that the true error improves tenfold from rtol $10^{-8}$ to $10^{-14}$; under the range rule the $10^{-8}$ rung is already at the floor ($6.99\times10^{-15}$ against the parent's $1.42\times10^{-13}$; 154 regions against 58; 49 refusals), so it fails, while honesty, `phase_limited` and the floor hold. The orchestrator reproduced it. The orchestrator recommended restating the assertion as a stall across the rungs. The user: *"Yes, write the §10 amendment"*. So 07b §10: that one assertion replaced (the largest true error over the five rungs at most twice the smallest; 1.04 at the commit, 20.3 at the parent), the docstring recording why, breakage (ii) to fail it too |
| **07b Part B lands** | **Part B's code lands as reviewed; Part C's dispatch written** (2026-11-16). The orchestrator's review of the code commit `5e19c4b6` (07a's note §B.3, as 07b's §B adapts it) passed every check: scope (only §B's paths and §10's LiouvilleGreen test, nothing under `var/`); by AST with docstrings removed against `c768c4ad`, only `_adaptive_levin` changed and `_leaf_rate_rule` and the two constants added, with the floors, the trust yardstick and its ratio, the window counts and constants, the location, `SIX_PI`, the LU threshold, $\Lambda_c$, the depth limit and `adaptive_levin_sincos` unchanged; the construction read against (h)'s code, equal but for the explicit `None` case; the seven roots 129, 781, 39, 156, 280, 127, 64, all OK (a first ComputeTargets run ended after about seven minutes with no summary or traceback, cause not found; re-run alone, 781 OK); the parent's values quoted by tests (b)–(e2) reproduced in `float.hex` at `c768c4ad`; breakages (i), (ii), (iii) and (vi) caught; v08, v13, R2-03 and R2-22 replayed at the commit from copies of their captures, each equal to (h)'s replay record leaf by leaf (v08 at 0.0323 of its abserr, 3.16 at 07a's code; v13 at 0.00188; R2-22 also equal to 07a's census); the records. Not re-checked: (b)'s and (c)'s references and the LiouvilleGreen draws. On the user's word: *"Yes, push it and write the §C.5 addendum"*. So `5e19c4b6` was pushed and the orchestrator note's §C.5 written: S0′ holds by inspection (between `1ec734d7` and `7b82a0cd` only `CLAUDE.md` and `89c368f2`'s four files, each AST-equal without docstrings), and §C.0 was re-checked read-only on the Mac Studio (R30's store, 07a's census run directory and the scratch copy by SHA-256, 159 files OK; the lock free; nothing running). Part C waits on the user's word |
| **07b Part C** | **07b's records land: R31 and the census hold every rule, the H3 issue and three others close; the chase goes to a 07c, with a sharper Clenshaw–Curtis estimate as a candidate, and the $6\pi$ threshold to a 07d before 08** (2026-11-18). Part C was dispatched on the user's word (*"Yes, dispatch Part C"*), at `0a103b5a` (code `5e19c4b6`), through a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf07b-0a103b5`, with planned stops 1, 2 and 3. At stop 1 R31 had held S0′–S4, one record had gone unconverged and seven group records had moved past the sum of the two errors; the user: *"Yes, continue, and settle which store understates"*. References by `tools.filon_reference` settled it: R30 understates in all seven (2.91–59.3 of its abserr), R31 is honest in all seven (0.0014–0.298). At stop 2 (U0 holds, the predictions written at 21:03Z, the projection 10.4 h): *"Yes, launch the census"*. At stop 3 (the census done in 12.5 h, every untouched call equal to 07a's, U8 187 of 187): *"Yes, score U1–U7"*. U0–U8 all hold, U4, U6 and U7 as predicted; the Mac Studio review re-scored every figure; on the laptop the copy-back was checked by SHA-256 and U4 (v08, R2-03, R2-22, R2-28), U6 (two calls) and two rehearsal rows re-checked (`VERIFICATION.md` §7b). At §C.4 the orchestrator proposed issue changes; the user: *"Yes, those rulings stand. Leave item 5 unassigned for now."* So `[07a-levin-leaf-beside-a-window-understates-its-error]`, `[06b-moved-calls-declare-less-than-their-error]`, `[07-iroff1-window-stop-can-leave-a-call-dishonest]` and `[07a-trust-check-auxiliary-route-moves-the-declared-error]` close, and `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]` is narrowed with the census's 198 newly unconverged calls. Asked *"6 - do we not have references for these?"*, the orchestrator found 18 of the 324 calls converged under both codes and moved past both errors referenced, 07b honest on all (at most 0.054) and 07a not (1.37–10.8), so the proposed issue is not opened and the 306 others get a reference sample in the next census; asked about Observation 3, it found it is `[09-abserr-does-not-bound-phase-spline-floor]`'s (levin-refactor), attributed in 07a's log to the Bessel phase's fit error, not measured, which is narrowed with the draws' 434 results; asked whether production reaches Observation 2's phases, it found 07a's census at $4.1\times10^{12}$ and $8.9\times10^{12}$, so `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` is opened. The user: *"Yes, items 6–8 as revised; write a 07c first to cover item 5."* On the $6\pi$ gate, which the chase runs through (3,961 of (f)'s 4,374 depth-20 leaves are its Clenshaw–Curtis leaves, whose estimate is CC₁₆'s error), the orchestrator offered (a) a sharper Clenshaw–Curtis estimate measured in 07c beside the stop-based candidates and the threshold in a 07d before 08, (b) one prompt for all, or (c) 07c alone; the user: *"Go with (a); make the records commit, then write 07c"*. So the chase and `[06d-cc-nested-estimate-measures-the-coarse-rule]` are assigned to 07c and `[07-c2-gate-threshold-was-never-measured]`'s threshold to 07d. Kept: R29, R30 and R31; 07a's and 07b's census run directories (07b's is 08's "before"); A3 v2's scratch copy (for 08) |
| **07c** | **07c written: the chase measured at census scale, a stop and a sharper Clenshaw–Curtis estimate scored as candidates, and references for the chase and for item 6** (2026-11-18). On the user's word at 07b's records commit (*"Yes, items 6–8 as revised; write a 07c first to cover item 5."*, and on the $6\pi$ gate *"Go with (a); make the records commit, then write 07c"*). In writing it the orchestrator read the chase's path through the code: an untrusted leaf is refined whatever the budget says (`_push_candidate`), the noise clause needs $r < 1$ though at the noise level $r$ is random (0.3–8 under (f)), the round-off exit is considered only with the residual at or below the floor (4,009 of 4,558 bisections under (f) failed there) and then needs the halving test (548 failed), and `_add_leaf` reaches leaves made after a stop only for a window. So Part A measures, on the 198 calls' 103 integrands, R2-28 and R31's record: the census's descent analysis independently (the Mac Studio review did not re-check it); every bisection below a refused leaf by cause; CC₃₁'s true error on the chase's leaves and on a stratified sample of the census's Clenshaw–Curtis leaves (gate leaves by $V/6\pi$, chase leaves, window pieces), against $|{\rm CC}_{31} - {\rm CC}_{16}|$ and candidate estimates (at least the tail of CC₃₁'s coefficients and a third nested rule on $4N-3$ nodes). Variants: (S) a stop below a refused leaf for leaves at the noise level, reaching those made after it (07b's (i) stopped leaves not at the noise level and returned them dishonest; (i2) did not reach later leaves); (E) the sharper estimate on the gate's leaves or on every Clenshaw–Curtis leaf; (N) the noise clause without $r$, if the chase shows such leaves; and combinations. References: R4, about 30 chase integrands; R5, about 30 of the 306 unreferenced calls of the 324, scored at 07a's and 07b's code too. A variant qualifies if no referenced call becomes converged and dishonest and fewer chase calls stay unconverged. The census's predictions are Y0–Y8, Y8 the code-equals-variant check that served 07b as U8; "beyond both" counts the sum of the two abserrs. 07d, the $6\pi$ threshold, is added to §1 after 07c and before 08 |
| **07c Part A stop** | **Part A's stop: the fix is variant (S); R2-28 is opened as an issue of its own** (2026-11-19). Part A ran on the Mac Studio from 2026-11-18 in the worktree `SecondaryGWKit-lpf07c-2fd979f` at `2fd979fd` (code `5e19c4b6`), Ray-free, with no lock. Every replay at 07b's code reproduces its census record, 454 of 454. **D1:** 192 of the 198 newly unconverged calls end with every depth-20 leaf below a refused leaf, as 07b's census agent found; below refused leaves 24,109 bisections, 15,445 Levin and 8,664 Clenshaw–Curtis, the latter at the noise level ($\delta_1/\nu_B$ median 0.65–0.96) and untrusted mostly by the $r \ge 1$ clause. **D2:** the fallback's pair is CC₂₄/CC₄₇, and no candidate estimate bounds CC₄₇'s true error on every sampled leaf (minimum ratios: the pair 0.0199, the third nested rule 0.00408, the coefficient tails 0.199 and 0.118). Table 3 (299 scored; honest / dishonest / unconverged): tree 235/0/64; S and S2 292/4/3; N 285/0/14; Eg and Ea 228/0/71; SEg and SEa 287/4/8. Chase calls unconverged of 201: tree 201, S 5, S2 6, N 21, Eg and Ea 186, SEg and SEa 4. N, Eg and Ea qualify under §2.6; S, S2, SEg and SEa fail on R2-28 alone (1.12–1.14), off by the same −2.30×10⁻³⁷ under every 07b-lineage code. The user: *"Yes, investigate R2-28 first. The S family look to be close to the solution we need, and R2-28 doesn't appear to be their fault. So saying the don't qualify is a legalistic rather then useful reading of the evidence."* The extension found one depth-4 trusted Levin leaf carrying the whole error, 1.25 of its $e'$, the same leaf in hex under all eight codes: 07b's common-error mechanism ($r = 0.0048$, $q = 3.26$), not the stop, which does not touch it; 07a's code was honest because its single region's floor covered the error $1.8\times10^4$ times; of the 299 scored calls only R2-28 has every code above its abserr. The orchestrator's §A.3 re-checks, and its re-measure of the carrying leaf against its own Gauss–Legendre reference under the tree and S, agree with the agent. The user: *"I would choose S and open `R2-28` as an issue that is othogonal to the fix that S is providing, unless your evaluation is different. We can look at `R2-28` later; it's still a relatively small error in the big picture, and the fix is to find a way of surfacing the true error"*. So §1, §3 and §9 specify (S) ($C = 4$, limit 6; 0.745× the tree's regions and 0.726× its wall on Part A's 454 calls), with Y4 scored on every referenced call but R2-28, Y9 added (the chase ends), and `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` opened, not assigned; then, on *"Yes, commit and push it"*, Part A's records are committed with §9 |
| **07c Part B lands** | **Part B's code lands as reviewed; Part C's dispatch written** (2026-11-19). The orchestrator's review of the code commit `67b5af74` (07a's note §B.3, as 07c's §B adapts it) passed every check: scope (only §B's paths, nothing under `var/`); by AST with docstrings removed against `cff4237f`, only `_adaptive_levin` changed (its `_check_leaf`, and two nested helpers added) and `_chase_at_noise_level` and the two constants added, with the floors, `_levin_G0_G1`, the trust yardstick, `_leaf_rate_rule` and its constants, the window counts, `_floor_limit_stopped_window_leaf`, `_stop_window`, `_add_leaf`, `SIX_PI`, the LU threshold, the depth limit and `adaptive_levin_sincos` unchanged; the construction read line for line against (S)'s module; the seven roots 141, 781, 39, 156, 280, 127, 64, all OK; the parent's values quoted by tests (b), (c3), (e), (f1) and (f2) reproduced in `float.hex` at the parent's module `8956c7b6`; breakages (i), (ii), (iii) and (v) caught; R2-28, `c-1e-8-1-2113-1` and `c-1e-8-1-2229-4` replayed at the commit from copies of their captures, each equal to (S)'s replay record leaf by leaf (R2-28 converged at 1.1434 of its abserr, as §9.5 predicts; `c-1e-8-1-2229-4` untouched and also equal to 07b's census); the records. The LiouvilleGreen draws re-read: of the 26 calls converged → unconverged, three attributed leaf by leaf, each carried by one stopped Clenshaw–Curtis leaf declaring $\max(\text{residual}, \delta_1)/(1-r)$ with the residual $|{\rm CC}_{47}-{\rm CC}_{24}|$ and $r$ 0.81–0.97, where the parent refined the same interval into trusted leaves; overstatements, not errors, and not a §8 stop. On the user's word: *"Yes, push it and write the §C addendum"*. So `67b5af74` was pushed and the orchestrator note's §C.5 written: S0′ holds by inspection (between `5e19c4b6` and `cff4237f` only `CLAUDE.md`), the census is to report its newly unconverged calls with the stopped leaf carrying each, and §C.0 was re-checked read-only on the Mac Studio (R31's store, 07b's census run directory and the scratch copy by SHA-256, 160 files OK; the lock free; nothing running). Part C waits on the user's word |
| **07c Part C** | **07c's records land: R32 and the census hold every rule; the chase issue closes, the Clenshaw–Curtis estimate and the $6\pi$ gate are narrowed, three issues open** (2026-11-20). Part C was dispatched on the user's word (*"Yes, dispatch Part C"*), at `cc3368ce` (code `67b5af74`), through a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf07c-cc3368c`, with planned stops 1, 2 and 3: at stop 1 (R32 had held S0′–S4) *"Yes, continue the rehearsal agent"*; at stop 2 (Y0 held, projection 43,312 s) *"Yes, launch the census"*; at stop 3 (the census done in 43,080 s; Y1's untouched calls and Y8 checked) *"Yes, score Y1–Y9 and run the review"*. The review passed. **Y9's reading:** the census agent fixed in `predictions.md`, before the run, that a call with no depth-20 leaf does not have "every depth-20 leaf below a refused leaf"; read vacuously, Y9's first clause would fail on 11 budget misses with no depth-20 leaf, among them §9.5's five, which §9.5 itself predicts unconverged with Y9 holding. The user: *"Yes, accept the Y9 reading and start the copy-back"*. At §C.4 the orchestrator copied 688 records and 15 run files, each checked by SHA-256, keeping one of the census's four `runs_hashed_*.txt` listings (bodies equal) and leaving out its copy of the parent's module (git holds it), and re-checked Y4 on R2-28, R4 and R5, Y6 on two calls and two rehearsal rows from the copies, every figure equal to the agents'. On its proposals: *"Yes, those rulings stand; make the records commit"*. So: `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]` closes (Y9 and the honesty predictions hold, R2-28 being its own issue); `[06d-cc-nested-estimate-measures-the-coarse-rule]` is narrowed by D2 (no candidate estimate bounds CC₄₇'s true error; the fix includes none) and `[07-c2-gate-threshold-was-never-measured]` by D2's table by $V/6\pi$; `[07c-chase-stop-acts-on-unreferenced-analytic-calls]` (the census agent's item 1), `[07c-stopped-leaf-declaration-overstates]` (its item 2, Part B's Observation 5) and `[07c-integrand-noise-above-the-cc-floor]` (Part A's items 1 and 3, Part B's Observation 2) open, not assigned; the agents' other items are recorded in the log, not opened. R29, R30, R31 and R32 are kept, with 07a's, 07b's and 07c's census run directories (07c's is 07d's "before") and A3 v2's scratch copy |
| **Closures 2026-11-20** | **Three issues close and one narrows, on the user's word** (2026-11-20). After 07c's records commit the orchestrator listed four issues marked for the user's close, and the user: *"Yes, close the four issues."* On re-reading, one of the four holds more than its part marked for the user, so it narrows rather than closes. `[07-roundoff-exit-assumes-bisection-cannot-help]` closes: 06b's W2, which kept it open, closed with `[06b-moved-calls-declare-less-than-their-error]` by 07b. `[06e-trusted-leaf-returns-its-coarsest-value]` closes on 06g's V4. `[06e-node-errors-add-in-absolute-value]` closes on 06g's signed sum, the slow leaves left at its V6 having closed with 06m. `[06c-budget-can-stop-on-a-pre-asymptotic-residual]` narrows: its part assigned to 06g closes, and the near-singular `test_YJJ_log_singularity` class and the noise question stay open |
| **07d** | **07d written: the threshold chosen after the integrand's noise and the Clenshaw–Curtis estimate are measured; the analytic calls' references in its sample; the overstating stopped leaf to 08** (2026-11-21). After `handover`'s record of B2's $10^8$ cell (`74ebb54f`) the user asked what is on the critical path before 08. The orchestrator answered 07d, and proposed its scope: the estimate (`[06d-cc-nested-estimate-measures-the-coarse-rule]`, which 07c measured and did not fix) and the noise floor (`[07c-integrand-noise-above-the-cc-floor]`) in it, because the threshold is chosen against the estimate on both sides of it and 07c's D2 shows the estimate understating in every stratum; `[07c-chase-stop-acts-on-unreferenced-analytic-calls]`'s references in its sample; `[07c-stopped-leaf-declaration-overstates]` left to 08, since it costs accuracy claims and `converged`, not honesty. The user: *"Yes, write 07d on that scope"*. The prompt measures in that order (noise, estimate, threshold), fills each leaf stratum to 40 scored leaves so that a zero count of understatements bounds the rate at about 3/40, and asks why the pair understates before any candidate is scored. Dispatch waits for the user's word that the Mac Studio is free |
| **07d Part A stop** | **Part A's stop: no choice yet; a second measurement, Part A′, on the user's word** (2026-11-22). On the user's word that the Mac Studio was free (*"The Mac Studio is free now; dispatch 07d's Part A"*), Part A ran there on 2026-11-22 in the worktree `SecondaryGWKit-lpf07d-49ce964` at `49ce9642` (code `67b5af74`), Ray-free, with no lock, and stopped at §2.8 with 19 deviations (1, 4, 6, 11 and 19 unintended drift). Every replay reproduced 07c's census. **D-N:** the group integrands' scatter is `theta_mod_2pi`'s, node-independent ($\sigma/|g|$ median $2.75\times10^{-12}$; analytic $5.6\times10^{-15}$), and undeclared. **D-E:** the tree's pair understates on 114 of 928 scored leaves (68 knots, 46 noise, 32 of them window pieces); nest3N4, $|{\rm CC}_{93} - {\rm CC}_{47}| + 4 s_{\rm own}$ with $\sigma_{\rm own}$ from the leaf's own coefficient plateau, understates on none. **D-T:** the Levin route understated in every band, so no $T < 20\pi$ was bounded on both sides; only ET20 qualified, vacuously. The orchestrator's §A.3 checks agreed with every re-drawn selection, replay and score, and found three things: the v3 leaf reference understates its error on knotted leaves (its own composite Gauss–Legendre reference, 8 to 256 panels a piece, disagrees beyond $\epsilon_{\rm ref}$); D-T's Levin halves and quarters ran without the gate, as §2.4's wording said, though the tree sends them through it; and table 3's `levin_tc` leaves out the floor. Under those, the 14 trusted Levin understatements that survive re-referencing are accounted for: six analytic leaves bounded by their floor, three group leaves in a configuration the tree does not run. Asked to explain, then: *"if we are going to estimate the CC quadrature on the CC93 rule, we should check whether it is better to return that value rather than CC47"*, whether to bisect at the knots, and whether *"the 6pi gate is in fact somewhat too small"*. From Part A's leaf records the orchestrator found ${\rm CC}_{93}$ closer than ${\rm CC}_{47}$ on most leaves, nest3N4 bounding it loosely, and the knots deciding between the routes on group leaves ($V_P$ worse than ${\rm CC}_{93}$ on 332 of 335 with 5+ knots, better on 6 of 20 with none). It proposed five items: the threshold re-measured with the Levin route as the tree runs it, ${\rm CC}_{93}$ as the value with declarations of its own error, the routes by call kind and knots, the knots by type with a bisection at a knot, and the cost of each route. The user: *"I'd like all 5 in the amendment, unless there is a reason not to."* So prompt §9.1–§9.3 add **Part A′**, and the orchestrator note §A′; §2.4's Rule A sentence and §A.0's are corrected (Rule A reads no threshold since 07a). Part A's records are in `docs/levin-phase-floor/07d/measurement/` (8,072 files, each checked by SHA-256), with the orchestrator's checks in `orchestrator_check/`; the agent's 246 kept files and all seven variant-replay folders (29,459 files, 0.73 GB) stay on the Mac Studio, listed in `KEPT_ON_MAC_STUDIO.txt` and `KEPT_REPLAYS_ON_MAC_STUDIO/`. No issue moves until 07d's records commit. On the user's word (*"Yes, copy back, commit and push; the Mac Studio is free, so you are safe to dispatch"*) this is committed and Part A′ dispatched |
| **07d Part A′ stop** | **Part A′'s stop: the fix is V93T10, ${\rm CC}_{93}$ with a noise term and the gate at $10\pi$; the trust check's blind spot goes to 08; ten issues open** (2026-11-24). Part A′ ran on the Mac Studio on 2026-11-23 in the worktree `SecondaryGWKit-lpf07d-c2c57a3` at `c2c57a36` (code `67b5af74`), Ray-free, with no lock, and stopped at its planned stop with 18 deviations (8 unintended drift). Its reproduction of `_check_leaf` matched the tree on 488 of 488 leaves. **The references:** v4 understates its own error where $\hat\sigma$ is large, settling one doubling early; the four leaves that made table 4 fail at $4\pi$, $6\pi$, $16\pi$ and $20\pi$ are bounded or undecided on a 48-point Gauss–Legendre reference. **The estimate:** pair93, $\max(|{\rm CC}_{185}-{\rm CC}_{93}|, \text{floor}_{93}) + 4 s_{\rm own,93}$, understates on no settled leaf; the tree's ${\rm CC}_{47}$ declaration on 74 of 899. **Table 4 at $10\pi$:** no understating leaf on either side, for either call kind. **Table 7** (417 scored; honest / dishonest / unconverged): tree 410/4/3; V93T8 and V93T10 412/4/1 and qualify, the four dishonest being R2-28's; V93, V93tail and G fail (c) at $6\pi$; V93T12 makes `R:a:W2-0-12977-5` dishonest at 2.79; K and KT make three calls dishonest. The orchestrator's §A′.3 checks agreed with the agent. The user: *"I can't see a reason to believe that the `8pi`, `10pi` and `12pi` windows will be always safe, while `6pi`, `16pi` and `20pi` have understated errors. [...] my guess is that we have to accept a small number of understated errors [...] My guess is `V93T10` is everything is otherwise equal, since there seems some merit in sending slightly larger regions to CC. For now I'm happy to do a short run to settle the near-edge leaves."* The addendum ran on 2026-11-24 (6 deviations, 2 unintended drift). It found no understating near-edge leaf under the ${\rm CC}_{93}$ fallback at $6$–$12\pi$, and dissected the W2 call: a region whose $V_P$, halves and quarters share an error is trusted once one quarter goes to ${\rm CC}_{93}$. Asked whether $12\pi$ is then better than $10\pi$, the orchestrator answered no: raising the gate can remove the dissent that refuses such a region, which happened twice at $12\pi$ and never at $10\pi$. The user: *"Go with V93T10, and put the blind spot in 08"*. So §1, §3 and §9.4 specify V93T10: `CC_GATE_PHASE_VARIATION` $= 10\pi$, $\kappa = 4$, 0.907× the tree's regions and 2.32× its wall on 4,220 replayed calls, the census projected at about 28 h. Z1 counts a call untouched by `num_cc_solves`, R2-28 is predicted dishonest at 1.10, and Z8 checks the census against the replays. `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` is narrowed and assigned to 08. On the orchestrator's proposed rulings on Part A's, Part A′'s and the addendum's issues, the user: *"I am happy with your proposed rulings, so open them in this commit"*. So ten issues open, one of them assigned to 08 with the blind spot. Six other items are folded into existing issues as evidence: Part A's items 2–4 and Part A′'s item 4 into the Clenshaw–Curtis estimate and noise issues, which close or narrow at 07d's records commit, and Part A′'s item 5 and the addendum's item 3 into R2-28's. Three are dropped: Part A's items 8 (a method note) and 9 (corrected in §9.1), and Part A′'s item 8 (variants not chosen). Part A′'s and the addendum's records are in `docs/levin-phase-floor/07d/measurement-a2/`: 4,866 files, each checked by SHA-256, with the orchestrator's checks rebuilt into `orchestrator_check/` and re-run equal. The replays (38,088 files, 1.15 GB) stay on the Mac Studio, listed in `KEPT_REPLAYS_ON_MAC_STUDIO/`. This commit is Part B's dispatch SHA |
| **07d Part B lands** | **Part B's code lands as reviewed; Part C's dispatch written** (2026-11-25). The orchestrator's review of the code commit `2e6fee05` (the orchestrator note's §B) passed every check: scope (only §B's paths, nothing under `var/`, no file over 1 MB); by AST with docstrings removed against `ca1d8cfa`, only the gate, `_adaptive_levin_subregion_cc` and `_adaptive_levin`'s counts changed, `SIX_PI` removed and `CC_GATE_PHASE_VARIATION`, four constants and four helpers added, with `_roundoff_floor`, `_levin_G0_G1`, the trust yardstick, `_leaf_rate_rule` and its constants, the chase stop, the location, the windows, the LU threshold, $\Lambda_c$, the depth limit and `adaptive_levin_sincos` unchanged, and nothing under `ComputeTargets/` or `LiouvilleGreen/`; the construction read against §1 as amended; the seven roots 151, 781, 39, 156, 280, 127, 64, all OK; breakages (i), (ii), (iii) and (v) re-applied, failing 20, 12, 3 and 4 tests as the log records; §9.4.5's four calls replayed at the commit from hashed copies of their captures, each equal to V93T10's replay record in `float.hex`, counts included (R2-28 converged and dishonest at 1.100, as predicted; `R:a:W2-0-12977-5` honest at 0.0498; `d:h-1e-7-0-12851|a20` honest at 0.0726; `d:h-1e-7-0-12661|a11` untouched and equal to 07c's census); the records. Put to the user with the review: about thirty existing tests now certify their mechanisms on 07c's rule through `cc_rule_07c()`; the three-Bessel draws' converged-and-dishonest results rise from 422 to 533 with errors unchanged, under `[09-abserr-does-not-bound-phase-spline-floor]`; 73 draw calls converged → unconverged at rtol $10^{-10}$, all budget misses, and 35 the reverse. On the user's word: *"Yes, push it and write Part C's dispatch"*. So `2e6fee05` was pushed and the orchestrator note's §C.5 written: S0′ holds by inspection (between `67b5af74` and `ca1d8cfa` only `CLAUDE.md`); the census harness's copy reads `CC_GATE_PHASE_VARIATION` where 07c's read `SIX_PI` (the log's Observations 7) and records the four counts; §C.0 was re-checked read-only on the Mac Studio (R32's store, 07c's census run directory, the scratch copy and V93T10's replay records by SHA-256, 4,379 files OK; the lock free; nothing running). Part C waits on the user's word |
| **07d Part C** | **07d's records land: R33 and the census hold every rule; five unreferenced census calls are dishonest under 07d, diagnosed as the Levin trust check's blind spot, which is 08's; three issues close, one narrows, one opens** (2026-11-30). Part C was dispatched on the user's word (*"The Mac Studio is free; dispatch Part C"*), at `80804e75` (code `2e6fee05`), through a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf07d-80804e7`, with planned stops 1, 2 and 3; its review records went under `var/levin-phase-floor-07d/review/` (*"Yes, it can write its review records there"*). At stop 1 (R33 had held S0′ and the fingerprint; the dispatch had named the wrong launcher, and R33 ran with R32's command line) *"Yes, continue the rehearsal agent through S1–S4 and release"*. At stop 2 (Z0 held; projection 81,345 s): no unit with a Levin call is untouched in every call, so Z0 (3)'s quiet unit was read as the K0 unit with the most untouched calls, `h-1e-7-2-1634`, identical with the instrument on and off; the user: *"Yes, accept the Z0(3) reading and launch the census"*. At stop 3 (the census done in 79,457 s) *"Yes, go ahead with Z1 and Z8, then scoring"*. The review passed; Z1–Z8 hold. On the orchestrator's report and its question at §C.4, the user: *"Yes, go ahead with §C.4. The noise term was intended to model sources of error in the integrand that were not captured any other way?"* (it is: `theta_mod_2pi`'s undeclared scatter, read from the leaf's own coefficient plateau, which also reads structure or a truncation tail). The copy and the re-checks agreed with the agents; seven group calls had moved past the sum of the two codes' abserrs, unreferenced, the earlier censuses giving one value and 07d the other. The user: *"Yes, if it's short, take references for the seven calls now. Otherwise those issue rulings look good."* refs7 (17 min) decided all seven: 07d dishonest on five converged calls (1.68–4.18), 07c on two (3.79). Offered a diagnosis, a commit with the failure recorded, or a revert, the user: *"Yes, please diagnose the five calls before the records commit"*. diag5 found on each of the five one trusted coarse Levin leaf (79–137 knots, 2.6–15× its declaration) hiding an error its solve, halves and quarters share, every Levin sub-solve bit-identical at both codes; 07d changes which calls expose it (an earlier stop, or an accurate ${\rm CC}_{93}$ quarter at $9.20\pi$ and $9.95\pi$ letting the trust check pass); its Clenshaw–Curtis leaves and the assembly are cleared. On the orchestrator's proposals: *"Yes, those rulings can stand. Please proceed as you describe."* So: no revert, V93T10 unchanged; `[07-c2-gate-threshold-was-never-measured]`, `[06d-cc-nested-estimate-measures-the-coarse-rule]` and `[07c-chase-stop-acts-on-unreferenced-analytic-calls]` close; `[07c-integrand-noise-above-the-cc-floor]` narrows to the declared phase error; `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` (08's) gains diag5's cases, the $10\pi$ correction and the knot correlation, diag5's two proposed trust-check issues folded into it, and 08 counts the census calls with a trusted knot-dense Levin leaf; `[07c-stopped-leaf-declaration-overstates]` and `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]` gain the census's newly unconverged calls; `[07d-v4-cannot-reference-high-v-levin-leaves]` opens, not assigned; the agents' other items are recorded in the log, not opened. R29–R33 are kept, with 07a's, 07b's, 07c's and 07d's census run directories (07d's is 08's "before") and A3 v2's scratch copy |
| **08** | **08 written: the trust check's blind spot first, then the fact-finding for G3 on the census that fixes it** (2026-11-30). After 07d's records commit the user asked what is on the critical path to 08; nothing stood between 07d and 08. The orchestrator proposed taking the blind spot first, because 07d's census shows it at census scale (five converged calls dishonest under 07d's code, two under 07c's, each one trusted coarse Levin leaf over 79–178 table knots) and every one of 08's fact-finding questions reads declared errors it biases. The user: *"Please tidy up the old worktree and archive the Mac Studio-side sessions. Then please write 08. Make the blind spot the first part."* So 08 runs in four parts: Part A measures the blind spot on the Mac Studio (a census count of trusted Levin leaves by the knots they span; the shared error's mechanism on a leaf sample filled to 40 scored leaves a stratum, by order, knots, another method and the value returned; candidate signals; at most eight variants on every referenced call, with 30 new call references from calls holding a knot-dense trusted leaf) and stops for the user's choice; Part B is the code, kept generic (any knots arrive through an argument the caller supplies); Part C is R34 and 07d's census re-run; Part D is the fact-finding on that census (the cap experiment at 22, 24 and 28 with L2, the `local_atol` branch, the classes behind `total_converged`, and `rtol` against references), ending at G3. 07d's Mac Studio worktree was removed and its two Mac Studio sessions archived |
| **08 Part A stop** | **Part A's stop: the fix is VKDV; the under-filled strata recorded; `QuadSourceIntegral` supplies the knots** (2026-12-01). Dispatched on the user's word (*"Yes, please push, and then dispatch to the Mac Studio, which is free (or free enough)"*) at `b97e6198` (code `2e6fee05`), in the worktree `SecondaryGWKit-lpf08-b97e619`, after §A.1's checks (4,386 protected inputs OK). Part A ran 14.4 h in ten registered runs and stopped at §2.7 with no §8 condition: 86 of 1,414 scored trusted Levin leaves understate, concentrated over 60+ table knots; re-solving a leaf on its knot intervals removes the shared error; VKR, VKR5, VKD and VKDV make all 493 scored referenced calls honest or unconverged with no convergence change. The orchestrator's independent §A.3 check passed on all seven points and raised the refusal variants' threshold ($D$, not $e'$), the absent margin, five under-filled strata and two rule breaches (prompt §9.1). The user: *"OK, let's go for VKDV."*; on the strata, *"for now, just record these and move on"*; on the knots, *"yes, it should supply knots to the integrator"*. Recorded in prompt §9.1, before quota ran out on the orchestrating account; §1, §3, the copy-back and the amendment commit are for the next session |
| **08 Part A″** | **K's own error not added; knots on every analytic component; a hybrid scored before §1** (2026-12-01). A fresh laptop orchestrator took over from the handover (`orchestrator/handover-08-2026-12-01.md`); both registries were clear, and `bf5935aa` was pushed on the user's word. Asked whether VKDV's declaration should add $K$'s own error on its knot intervals, the user: *"measure K's error on the carriers first"*. On 1,918 re-solved leaves of 78 calls, $K$'s true error is at most 0.38 of $D + |K-Q|$ where a reference decides, while the intervals' summed own errors exceed the declaration on 380 leaves, by up to 875×, and would move no call past its request. The user: *"Agreed, keep VKDV as replayed"*. Part A's records were copied back (4,826 files by a list made on the Mac Studio, each re-hashed; the replay records kept there, listed) into `docs/levin-phase-floor/08/measurement/`. Read on the whole leaf sample, the declaration bounds $K$ on all 1,790 settled leaves, but $K$ is less accurate than $Q$ on few-knot leaves (2–4 knots: $Q$ closer 33 to 15; 60+: $K$ closer 205 to 0), and VKDV returns a value farther from the reference than VKD's on 100 of 341 decided referenced calls (closer on 239), up to 142×, honest throughout. Asked whether to score a hybrid returning $K$ only on knot-dense leaves, the user: *"yes, let's at least score the hybrid to see what it does"*. On the three-Bessel components Part A's reader could not read, offered (a) the measured knots only or (b) every component's, the user: *"I think we want (b)."* On the proposed issues: *"Issues: fine"*: one opened, `[08-blind-spot-unmeasured-where-leaf-references-reach-their-noise]` (Part A's items 3 and 4 with the under-filled strata); items 1 and 2 folded into `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`; the $D = 0$ leaves into `[07d-v4-cannot-reference-high-v-levin-leaves]`; items 5–8 dropped. So Part A″ (prompt §9.2.4, note §A″) scores VKDH5, VKDH20 and VKDH60 with VKD and VKDV on Part A's 4,294 calls with every analytic component's knots, and stops for the user's choice of $T$ |
| **08 Part A″ stop** | **The fix is VKDH5; one issue opened for Part C, one item folded into R2-28; a breach of Part A's records repaired** (2026-12-01). Part A″ ran on the Mac Studio on 2026-12-01, 11:32Z–13:40Z, in the worktree `SecondaryGWKit-lpf08-6afe63f` at `6afe63f6` (code `2e6fee05`), Ray-free, with no lock, and stopped at §9.2.4 item 5 with 13 deviations (3 unintended drift). The extended reader equals Part A's on all 2,534 calls Part A read and reads the other 1,760 analytic calls through the sine component's `f[1]`; VKD and VKDV reproduce Part A's records bit for bit. Every code is 492 honest / 0 dishonest / 1 unconverged of 493 scored, with no `converged` change. They differ in accuracy, measured as each code's distance from the reference: against VKD, VKDV is closer on 239 calls and farther on 106, VKDH5 on 247 and 90, VKDH20 on 227 and 101; more than 10× farther than the better of VKD and VKDV on 27 (VKDV), 13 (VKDH5) and 49 (VKDH20) calls. The orchestrator's checks agreed, and found that the agent had run Part A's `rec08.sh` with an empty command before its own snapshot, appending 54 bytes to Part A's `out/commands.log` and creating `out/cmd/.txt`, unreported. Asked whether VKDH20's caution was worth its calls farther from the reference, and how often each of VKDH5 and VKDH20 is closer, the orchestrator scored them head to head: VKDH5 closer on 162, VKDH20 on 99; more than 10× farther, VKDH20 on 36 and VKDH5 on 5. Asked whether the columns were scored against VKD and VKDV rather than the reference, the orchestrator showed the scripts: every comparison is of distances from the reference. The user: *"Go with VKDH5; restore Part A's `commands.log` and delete the stray `cmd/.txt` on the Mac Studio."* Done (the log is again `2cdfa7c2…`). On the sine-component leaves, where $K$ is unmeasured at leaf level, and on VKD's call values: *"Yes to both; open it for Part C and fold into R2-28"*. So prompt §1, §3, §8 and §9.3 specify VKDH5 (`_LEVIN_KNOT_MIN_KNOTS = 1`, `_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`, knots on every analytic component, `num_knot_values` added); `[08-addendum-k-unmeasured-on-sine-component-leaves]` opens, assigned to Part C; Part A″'s records (222 files, each checked by SHA-256; the replays and per-call knot records kept on the Mac Studio, listed) are in `docs/levin-phase-floor/08/measurement-add/`. This commit is Part B's dispatch SHA |
| **08 Part B lands** | **Part B's code lands as reviewed; K's negation on a reversed span kept; every census call's knot list checked; Part C's dispatch written** (2026-12-02). The code agent was dispatched on Opus at `d4056584` with a brief (`docs/levin-phase-floor/08/code/orchestrator_check/brief_part_b.md`) and the seven roots' baselines, and the six review calls' captures copied to the laptop by SHA-256; it stopped on a usage limit and was resumed on the user's word (*"Try again"*). It committed `51ed6f69`: VKDH5 in `AdaptiveLevin/levin_quadrature.py` and the knots supplied by `ComputeTargets/QuadSourceIntegral.py` from the objects it holds. The orchestrator's review (note §B) passed: every path inside the brief's list and nothing under `var/`; by AST only `_adaptive_levin` and `adaptive_levin_sincos` changed, with the two constants added; the two new test modules, 15 tests, OK; breakages (i), (ii), (iii), (vi) and (vii) at 6 and 1 re-applied and caught; the six review calls of §9.3.5 replayed at the commit equal to VKDH5's records with the readers' lists, R2-28 0.000132, `h-1e-8-0-33853` #4 0.00072 and `d:h-1e-7-2-1577|a18` 0.0036 of their abserrs; the seven roots 163, 784, 39, 156, 280, 127 and 64, all OK; the predictions copied word for word. Two findings were put to the user: the code negates $K$ on a reversed span, which VKDH5 did not and no knotted call has (the agent's deviation 2); and the knot route reads private attributes, so an object of another shape would give a short list silently (its observation 2), while only Part A″'s replayed calls check the lists. The user: *"Keep the negation, add the check, and push it"*. So `51ed6f69` is pushed; prompt §9.4 records the negation and adds X10, every census call's supplied list equal to the readers' by hex, a stop before anything else is scored; and note §C.5 is Part C's dispatch, with §C.0 re-checked read-only on the Mac Studio (4,458 inputs equal to their SHA-256). Part C waits on the user's word that the Mac Studio is free |
| **08 Part C** | **08's records land: R34 and the census hold every rule, X0–X10; 07d understated on all 55 calls the two censuses disagree on, and 08 is honest on all 55; K is the less accurate value on the Y calls' f[1] leaves at 5–19 knots; three issues close, four open, one narrows** (2026-12-08). Part C was dispatched on the user's word (*"The Mac Studio is available for Part C"*), at `2fe8c438` (code `51ed6f69`), through a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf08-2fe8c43`, with planned stops 1, 2 and 3 and its review records under `var/levin-phase-floor-08/review/`. Part A″'s worktree was removed on the user's word (*"Yes, please delete the old Part A'' worktree"*). Usage-limit breaks were resumed on *"Try again"*. At stop 1 (R34 held S0′ and the fingerprint, nothing moved outside `QuadSourceIntegral`): *"Yes, please continue"*. At stop 2 (X0 held; projection 132,046 s; no K0 unit with a Levin call untouched in every call, so the quiet unit read by calls, `h-1e-8-1-14543`): *"Yes, please accept these readings and launch the census"*. At stop 3 (the census done in 137,200 s): *"Yes, please go ahead with your proposed six steps"* (X10, X1, X8, then X2–X9, the review with references for the moved calls, the f[1] measurement). X0–X10 hold by the census agent and by an independent review reader. refs8 (3 h 11 m) decided all 55 moved calls: 07d understates on all 55, at 1.676–22.38; 08 is honest on all, at most 0.00293; 50 were 07d understatements not referenced before. On the f[1] measurement's method, the user: *"Yes, please send those answers, as you recommend. Fix the naming error at the records commit."* ("scored" as Part A read it; v4 and the 48-point rule split at the census's knots); `adaptive_levin_sincos` integrates $f_0\sin\theta + f_1\cos\theta$, so the "sine component" is the Y calls' `f[1]`, which multiplies $\cos\theta$: the issue identifiers kept, the prose corrected (prompt §9.5). It found the declaration bounding every decided leaf (207, at most 0.224), 12 leaves bounded only through `budget_err`'s terms beyond $D + |K-Q|$, and $K$ closer than $Q$ on 39 leaves to 55 at 5–19 knots, against Part A's 55 to 36 on group and J leaves. After the review, *"Yes, accept both and start the copy-back"* (the sine agent's deviations 10 and 11). The laptop's copy (1,764 files by SHA-256) and re-checks (X4 on R2-28 and an (Rb) call, X6 on two calls, two rehearsal rows) agreed with the agents. On the issue rulings, *"Yes, go ahead with the issue rulings as recommended"*: `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`, `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]` and `[08-addendum-k-unmeasured-on-sine-component-leaves]` close; `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]`, `[08-analytic-knot-redeclaration-leaves-abserr-unchanged]`, `[08-knot-redeclared-leaves-outside-x9]` and `[08-quadsource-knots-read-through-private-attributes]` open, none assigned; `[07d-knot-readers-miss-the-three-bessel-sine-component]` narrows; the seven newly unconverged calls go to Part D's §10.3, not opened. R29–R34, the census run directories of 07a–08 and A3 v2's scratch copy are kept for Part D |
| **08 Part D** | **The fact-finding for G3: the cap binds one call and depth does not help it; the `local_atol` branch is gone and `atol`'s share sets most rows' error; every unconverged call is over its request; 1e-7 is honest wherever referenced; G3 written up** (2026-12-08). On the user's word (*"Yes, archive the Part C session and dispatch Part D"*; *"Yes, push it and dispatch Part D"*), Part C's session was archived, its worktree removed, and Part D dispatched at `5034f45b` (note §D.4, which records another project's job on the Mac Studio at dispatch) as one measuring session. It made prompt §10's four measurements (five registered runs, 11.5 minutes of cap runs), every replay at cap 20 equal to the census, and stopped at §10.6's report with four proposed issues. The laptop orchestrator's §D.2 checks agreed on every figure; on the user's word (*"Yes, run the re-runs, then copy back and write G3"*) it re-ran the cap unit at caps 20 and 28 itself, writing only `var/levin-phase-floor-08/factfinding_orchestrator_check/`, all 23 calls equal to the census and to the agent's cap-28 run. The copy-back (204 files) was checked by SHA-256. The G3 write-up (§2.4) puts L2, Q4 (iii)–(v) and Q5 with Part D's evidence, options and the orchestrator's recommendation apart; Part D's proposed issues and the issues the prompt's header closes at G3 are ruled with the answers |
| **G3** | **Answered: L2 closed; the depth cap kept at 20 as a cost guard; the `local_atol` question closed and the row's absolute bound opened; `total_converged` documented now, a row-level definition after the `atol` question; `rtol = 1e-7` kept** (2026-12-08). On the G3 write-up (§2.4), the user: *"I accept yout recommendations for the G3 questions"*. So: **L2** closes, layer 2 not needed (one census call reaches the cap, held there by its round-off floor; `[08D-cap-call-is-floor-limited-past-the-cap]` folded in, not opened); **Q4 (iii)** `DEFAULT_LEVIN_MAX_DEPTH = 20` stays a cost guard, a returned untrusted or unchecked leaf at the cap leaving the call unconverged, its basis to be written into the constant's comment; **Q4 (iv)** the length-share `local_atol` branch is gone (since 06c) and the question closes, and `[08D-atol-share-is-formed-in-unscaled-units]` opens, to decide what absolute bound a row requests; **Q4 (v)** `total_converged` is documented as meaning that every Levin call met its own request, and a row-level definition waits on the `atol` question: `[08D-total-converged-does-not-speak-for-numeric-quad]` opens, `[06m-calls-flagged-unconverged-within-their-request]` closes (its class is empty at 08's code), `[07c-stopped-leaf-declaration-overstates]` narrows to its one census call and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` to its 400 / 264 cancelling rows; **Q5** `rtol = 1e-7` is kept for the Levin calls, and `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` opens, references for its 49 rows next. The constant's comment and `total_converged`'s documentation are code and docstring changes, for a short prompt of their own, not yet written. 08 is complete |
| **G4** | **Answered: the row's bound kept and stated; `total_converged` kept as F1, with `numeric_quad_converged` and `total_within_request` beside it; the cancelling rows reported; `numeric_quad`'s understatement recorded; Part C R35 only** (2026-12-10). On the G4 write-up (§2.5), after 09's Parts 0 and A, the user: *"Yes, I accept all those recommendations."* So: **Q-A (a)** no call's request changes, and the code and comments state the row bound $(1+z_{\rm response})\sum_i{\rm atol}_i$; **Q-B (c)** two stored columns, `numeric_quad_converged` (scipy's own report, kept with `full_output`) and `total_within_request` (`total_abserr` ≤ max(`rtol`·\|total\|, $A_{\rm row}$)), `total_converged` unchanged, the analytic flag's documentation corrected; **the cancelling rows (a)** reported by the row test, not re-requested; **Q-C (a)** `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` closes and `[09A-numeric-quad-declared-error-understates-at-the-seam]` opens, not assigned and off `handover`'s path; A-2 to A-6 not opened. `[08D-atol-share-is-formed-in-unscaled-units]`, `[08D-total-converged-does-not-speak-for-numeric-quad]` and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` close in Part C's records commit, once R35 certifies Part B. Written into prompt 09 §8 |
| **09 Part C** | **09's records land: R35 equals R34 but for the two new columns, each its definition; three issues close** (2026-12-12). On the user's word, The user: *"Yes, push it and dispatch Part C."* The Mac Studio was idle when the user asked (load 2.5, no job, the lock free). Part B's `5573c5e8` passed the orchestrator's review and was pushed. Part C was dispatched with prompt §8.5, which restates S0′ as an AST comparison (R34's tree and Part B's parent differ by 08a–08c's text only), excludes 08's volatile kinds from P3, and checks P4 against the stored `A_row`, which cannot be rebuilt from stored values. P1–P5 hold, and a laptop review with its own readers agreed on every figure. `[08D-atol-share-is-formed-in-unscaled-units]`, `[08D-total-converged-does-not-speak-for-numeric-quad]` and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` close, as ruled at G4 (prompt §8.4). Part C's three observations (an older store is read only from an older tree; R35's False share is not comparable with the census's; `rho_reuse` on 27 rows) open nothing |
| **Campaign close** | **The campaign closes; its open issues are triaged once** (2026-12-12). After 09 the orchestrator put one triage table of the board's 42 open §3 issues to the user ([`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)), with four decisions in it: `[05-b1-moves-stored-a3v2-totals-beyond-their-error]` closed as superseded (no physics is read from A3 v2); a dated correction note in `docs/handover/A3-V2-FINDINGS.md` §2.2 closing `[01-slow-group-leading-terms-do-not-cancel]`; `[06-time-integrals-must-reach-late-resonances]` to the one-loop build; and rulings on the four issues assigned here from other boards. The user: *"Yes, I accept the table and all four decisions"*. Four issues close (§4) and 38 stay in §3, each assigned; three close on `handover`'s board and one narrows on `levin-refactor`'s (§3, at its end). |
| **06b close** | **06b's records land; its header issue stays open** (2026-10-28). The Mac Studio review stopped on check 10 alone (the census log has no What shipped section, and its deviation 19, no over-budget pass, is unclassified): *"If the only issue is that the agent didn't say whether anything went over budget, then I don't care. Just accept it."* `[07-roundoff-exit-assumes-bisection-cannot-help]`: *"seems that we should keep it open until we've fixed W2 at least."* W2's failure is opened as `[06b-moved-calls-declare-less-than-their-error]`. W4's three depth-20 calls narrow `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`: *"If we already have this on the board, there's no need to duplicate."* Not opened: C3 (06a's stationary-point calls moving, *"07 will presumably validate with its reference values"*), C4 (the analytic blocks as where the exit fired, *"more a downstream consequence of another issue"*), N1 (the exit now dead on the rehearsal scope, *"not actually a problem"*) and N2 (the analytic blocks' flags not stored, *"not a problem unless we need them later"*). The analytic-block reading of W1 and W4 had been accepted before the launch: *"For 06b, that reading is reasonable."* |
| **06c stall rule** | **Three failed splits in a row, and an infinite parent never counts as failed** (2026-10-28), after 06c's Part A stopped before committing: two in a row at $\rho = \tfrac12$ stalled `test_levin_quadrature`'s SincIntegral at depth 2, unconverged and dishonest (true error $6.55\times10^{-6}$, declared $4.85\times10^{-6}$), and stalled the stationary-phase oracle, whose $x = 0.5$ is a node with an infinite floor. Of the measured forms the user chose (b): *"Can we try (b)"*; then, on (b2): *"Then it sounds that b2 would likely work effectively in prouction when the stationary phase point is cut out. Would you agree?"* and *"Yes, please do that"*: adopt (b2), add census prediction X6 (no call 06b reported converged has a stalled leaf), and allow 06b test 3's `num_phase_limited_regions == 0` to change. A tuned $\rho$ (0.75) was not taken. The margin is thin: three-in-a-row stalls SincIntegral at $\rho \le 0.30$. 06c §8 |
| **06c stall withdrawn** | **The stall rule leaves 06c; re-measure after 07** (2026-10-28). Part A stopped a second time: (b2) stalls on lines through a stationary point, where Levin leaves' error estimates rise under bisection until the fallback takes over (about depth 5–6), giving true errors $6.5\times10^3$–$9\times10^{11}$ × the request where the parent's were 0.02–315 ×, and one dishonest result ($c = 10^5$, $x_s = 0.382$: true $4.3\times10^{-3}$, declared $4.1\times10^{-3}$), reproduced by the orchestrator. The global budget without a stall rule reproduces the parent on the converged cases. The user: *"(A). Let's remeasure the stall question after 07"*. A residual flat in $h$, or a request that cannot be met, is chased to `depth_max`: a cost in work, not in honesty. 06c §8; `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]` |
| **06c trust check** | **A check one level down, folded into 06c before it is pushed** (2026-10-28). 06c's code commit `79ae8c7` passed its review, but the global budget was dishonest where the parent was honest: `test_converged_flag`'s Gaussian bump stops at $-8.56\times10^{-11}$ with `abserr` $8.22\times10^{-11}$, `converged` (parent $-3.4\times10^{-12}$, `abserr` $1.9\times10^{-11}$, honest), reproduced by the orchestrator; in the LiouvilleGreen draws, dishonest results flagged `converged` in `test_YJJ_log_singularity` rose from 44 to 221. A leaf's estimate taken before it is resolved can understate its error, and one budget lets a single such leaf carry it. The check: each leaf's convergence ratio $r = \Delta_2/\Delta_1$ from its grandchildren; its error widened to $\max(\epsilon_P, \Delta_1)/(1-r)$ (the geometric bound at the observed rate, not a tuned number); a leaf with $r \ge 1$ refined whatever the budget says. The user: *"Yes, please do that. We want the Part B census to be measuring the final scheme."* `79ae8c7` is kept as a patch and the branch reset to `cf7913b`; the agent rebuilds one commit. 06c §8, the third amendment |
| **06c noise level** | **The trust check gains a round-off noise level, before pushing** (2026-10-29). The third amendment's commit `c85f753` passed its review, but round-off read as non-convergence (a $2.1\times10^{-16}$ residual gave $r = 1.96$ and 1 → 1,279 leaves), and in `test_YJJ_log_singularity` 5 cases went honest → dishonest, all flagged `converged`, with dishonest-and-converged 44 → 228 (that test's dishonesty, up to $5.5\times10^5$×, is its known near-singular conditioning, dishonest under both codes; the parent did not flag it `converged`). The user: *"Let's try (b) first and see what it does to item 1."* A leaf whose two differences are both within $\nu = 8uM$ (the rounding of the seven values and the sums that form them) is noise-limited: trusted, not refined, declaring at least $\nu$. `c85f753` kept as a patch; the agent rebuilds one commit and tables item 1 under parent, `c85f753` and the new code. 06c §8, the fourth amendment |
| **06c noise withdrawn** | **06c ships with no noise rule** (2026-10-29). $\nu = 8uM$ fell $10^5$–$10^6$ short of 12f's residual, which is phase-argument rounding ($u|\theta|$ at $|\theta| \approx 10^6$); a phase-scaled $\nu = 8uAP$, measured in scratch, fixed 12f but overstated noise by $10^2$–$10^6$ and made five converged calls unconverged, and left item 1 at 225 dishonest-and-converged (parent 44, `c85f753` 228): that dishonesty is input conditioning, out of any noise rule's reach. The user: *"Yes, please go ahead with (ii)."* `c85f753`'s code is re-landed unchanged; noise costs work, not honesty; production callers supply `theta_mod_2pi`. 06c §8, the fifth amendment |
| **07 third stop** | **06d before 06c's Part B: a round-off floor derived for the Clenshaw–Curtis rule** (2026-10-29). 07's Part A, rebased onto 06c, could not run §2: its window leaves are never floor-limited, but carry the Levin solve's eq. (151) floor, whose $1/\min|\theta'|$ makes it **grow** as a leaf holding the stationary point shrinks ($6.6\times10^{-15}$ at depth 2, $2.2\times10^{-13}$ at depth 8), so 06c's budget is never met; and the depth-18 log divided by a zero `abserr`, raising on a §2 case and on seed 0's `test_JJJ`, reachable under 06c's loop (before 06c a zero-error region was never split). The fallback has carried eq. (151) since `levin-refactor` 04. The user: *"I assumed we had updated the error model, not just taken over the Levin model intact. As you say this needs fixing for every CC solve."* On the order: *"06d prompt before Part B"* and *"Yes, go with that ordering."* 06d lands on the laptop; 06c's Part B runs on 06c's and 06d's code together and measures both; 07 rebases onto 06d, its rule (ii) unchanged |
| **06d node rounding** | **A third term in $\phi_{\rm CC}$, and two tests restated** (2026-10-29). 06d's Part A stopped before committing: on test 2's reduced-phase cells, $\theta = cx$ on $[1, 1+10/c]$, the true error exceeded $\phi_{\rm CC}$ by 6.7 at $c = 10^3$ up to $3.4\times10^9$ at $10^{12}$ (eq. (151) short by the same amounts). The cause is the rounding of the nodes, $|\delta x_k| \sim u|x_k|$, committing $\sum_k w_k g'(x_k)\delta x_k$ with $g' \sim \theta' f$: reproduced to every digit in `mpmath` at the float against the exact nodes. 06d §0.2 had omitted the abscissae. And the three-Bessel "refinement stops improving" test passed under 06c only because the inflated floor froze the value; 06b's test 3 no longer triggers its exit. The user: *"I agree with all three"*: a node term $\sum_k|w_k|\delta_k\sum_i(|\theta'||f_{ik}| + |f'_{ik}|)$, derived; the three-Bessel test restated as an honest stall above the requested tolerance; 06b's test 3 moved onto a problem where $\phi_{\rm CC}$ binds (06d §5) |
| **06d lands** | **06d lands with the near-singular cases on the board** (2026-10-29). 06d's code (`3d70db9`) passed review; its draws found 203 near-singular `test_YJJ_log_singularity` cases, all $(Y_0, J_0, J_0)$ at $\epsilon \le 10^{-4}$, honest-unconverged under 06c and converged-dishonest under 06d (228 → 431 of 800; median 260×, worst $8.1\times10^5$), their true errors unchanged: 06c's eq. (151) floor had covered them by accident. The user: *"I would like to land 06d here. The `test_YJJ_log_singularity` cases need looking at, but I am not clear whether this is a failure mode we expect to encounter in production. For now, I think we have done a very good job on the 06 prompt and the output is in much better shape than it was before."* and *"Please push 06d and make the residue commit, then we can (again) let 07 have a go."* The cases are recorded on `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`; 07's Part A resumes on 06d's code; 06c's Part B is still to run |
| **07 fourth stop** | **06e before 07: exact end nodes, and a node term that measures the displacement; QUADPACK's rule to 07** (2026-10-30). 07's Part A, rebased onto 06d, stopped a fourth time: §2 cannot complete, its window leaves (never floor-limited, 07 §0.2 (ii)) chased to depth 20 on a flat error, and outside the windows Levin leaves with a residual flat in $h$; seed 0's LiouvilleGreen call 15 does not finish. A leaf study of the stuck cases (`docs/levin-phase-floor/06e/investigations/07-leaves/`) found the common cause in the rounding of $x$: `chebyshev_matrices`' end nodes miss $a$ or $b$ by an ulp on about a third of spans, so leaves do not tile and the step-(4) residual carries an offset $|f|\,{\rm ulp}(x)$ the floor does not model; and 06d's node term is a worst case 20–1000× above the node error it bounds. A check of 06c's production depth-20 calls (`docs/levin-phase-floor/06c/depth20-tiling/`) found the same offset on 28 of 30 sampled calls; pinning the end nodes alone takes them from depth 20 to 1–7 (29 of 30), regions 10,181 → 274, converged 1 → 29; honesty after pinning shown on one call. Y1's 12 worst rows (06c §4) are a stationary point of `G+q+r` at $z \approx 10211$, 07's P1 class. The user: *"My first impression is that we probably want to land all of your 1, 2, and 3"*, then *"No, let's just do a single prompt"*, and on the QUADPACK rule, whose only cases after pinning are 07's window leaves, *"Let's go for (b)"*: prompt 06e pins the end nodes and tightens the node term, with rehearsals R19/R20 and a census against 06c's; QUADPACK's rule becomes 07's answer for window leaves (07 §9 point 8), and 07's rehearsals become R21/R22. On Y1: *"We expect those to clear up on their own once the stationary phase points are handled correctly – right?"*: yes; 07's §6 scores Y1's 12 references |
| **06c Part B lands** | **06c's records land, and the header issues of 06c and 06d close** (2026-10-30). Part B ran on 06c's and 06d's code together; Y1, X1, X2, X4 and X5 failed, so under the note's rule the four issues closed only on the user's word. None of the failures is any of them: Y1's 12 worst rows are a stationary point (`[06-levin-accepts-a-region-across-a-stationary-point]`, 07), and its other 18 rows and X4 are 06b's under-declaration (`[06b-moved-calls-declare-less-than-their-error]`); X1 is a 7-leaf answer the trust check passed (`[06c-budget-can-stop-on-a-pre-asymptotic-residual]`); X2 and X5 are the end-node offset (`[06c-chebyshev-end-nodes-miss-the-span]`, 06e). The user: *"If there's a real, substantive reason to keep them open, I don't mind. If this is just an argument about words, I don't care."* Closed: `[07-per-region-acceptance-misses-a-cancelling-total]`, `[06b-resolved-region-keeps-a-floor-bisection-would-cut]`, `[07-cc-solves-use-the-levin-roundoff-floor]` and `[07-depth18-diagnostic-divides-by-zero]`. Census C1 and C3 narrow two open issues; C5 opens `[06c-census-budget-is-not-enforced-inside-a-levin-call]` |
| **06e lands** | **06e's code lands, after one stop on an existing assertion** (2026-10-30). Part A stopped before committing under 06e §7: 06b's fallback-branch test 3 (b) (`test_levin_roundoff_exit`, put there by 06d §5 point 3) asserted that the premise check at least halves the declared error, which no longer holds: 06e's node term is nearly additive under bisection, so on 72 problems of that family the check halves the declared error on 12 under 06d and on none under 06e (best ratio 0.92). The user: *"Looks like (a) to me. The halving assertion looks to me like it was just made up, so no reason to worry about it."* (b) was restated as 06d restated (a): bit-identity across the bypass, honesty kept, the halving assertion withdrawn. The code (`f4d8e17`) passed the orchestrator's nine checks; the user: *"Yes, please land it"*. In the draws, 7 near-singular `test_YJJ_log_singularity` cases that were dishonest and unconverged under 06d are flagged converged under 06e (431 → 438 of 560), their true errors unchanged and no case honest → dishonest; recorded on `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`. Part B (R19, R20, the census) runs on the Mac Studio on the user's word; 07 resumes after it |
| **06e Part B lands** | **06e's records land, and its two header issues close** (2026-10-31). Part B ran on the Mac Studio on 2026-10-30 and 2026-10-31; the review passed. Z0, Z1 and Z4 hold; the census is ×0.71 and ×0.52 the unit wall of 06c's, and calls outside the stationary-point rows at depth 20 fall 84 → 0 and 133 → 1. **Z2 and Z5 fail** on that one call (`g-1e-8-0-33995` call 5): its floor is 06e's node term summed in absolute value over 8,600 leaves, flat under splitting (`[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`, and opened `[06e-node-errors-add-in-absolute-value]`). **Z3 fails** on sample 3, 1.245× under 06e and 1.197× under 06c's code, a slowly converging leaf (`[06c-budget-can-stop-on-a-pre-asymptotic-residual]`). The user: *"OK. Close both header issues. We need to open a new issue for D4."* On D3 (ratios 0.998–0.9995 on three referenced calls) the user asked for the hypothesis to be checked first; the orchestrator's leaf breakdown confirmed that a trusted leaf returns its own coarse value while its quarters sum is 650–2,200× closer, and the user: *"we need to chase the D3 problem also."* Closed: `[06c-chebyshev-end-nodes-miss-the-span]` and `[06d-cc-node-term-is-pessimistic]`. Opened: `[06e-trusted-leaf-returns-its-coarsest-value]`, `[06e-cc-declared-phase-term-is-a-crude-proxy]` and `[06e-node-errors-add-in-absolute-value]`. R19 and R20 retired by the user; the census run directory kept for 07, whose "before" it is |
| **06e follow-ups** | **D3 before 07, Z3 with it, and Z2 and D4 measured first** (2026-10-31). On the open issues 06e's Part B left: *"D3: before 07"*; *"Z3: OK, fold into D3's prompt. Hold this while we do the Z2 and D4 measurement."*; *"Z2: OK, measure it."*; *"D4: OK, measure it."*; *"I prefer a separate measurement prompt. Can we do Z2 and D4 together?"* So **06f** measures how the Clenshaw–Curtis node term and declared-phase term add up across a call's leaves (`[06e-node-errors-add-in-absolute-value]`, `[06e-cc-declared-phase-term-is-a-crude-proxy]`), on the Mac Studio, no code; **06g** fixes the trust check's value (`[06e-trusted-leaf-returns-its-coarsest-value]`) and its slowly converging leaves (Z3's sample 3, `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`), written after 06f's results, and takes R21/R22; **07** resumes after 06g, its rehearsals renumbered again. Resuming 07 and retiring A3 v2's scratch copy wait (the user: *"aren't actionable yet"*) |
| **06f results** | **Both floor-term remedies before 07, placement open** (2026-10-31), on 06f's results. On the signed node-error combination (`[06e-node-errors-add-in-absolute-value]`): *"it sounds like we want this before 07, so 06g seems reasonable but I don't have a strong view about exactly where this should land."* On `theta_abserr`'s missing product rounding (`[06f-theta-abserr-omits-the-product-rounding]`): *"We should fix before 07 (I assume) but it doesn't matter where that happens."* The declared-phase term's tightness (`[06e-cc-declared-phase-term-is-a-crude-proxy]`) was not ruled on. On the Mac Studio: *"Are they needed? If not, they can be removed."* 06f's worktree and its 90 kept files (capture pickles, Z2's leaf tables), all reproducible, were removed; its run directory is kept as the registry's record. Then, on the orchestrator's proposal that `theta_abserr` be fixed in a prompt of its own before 06g's census, and that 06g's node-error change carry $|\sum E|$ as a running signed sum, keep $|E_i|$ in the floor-limited test, stop a call held above its request by $|\sum E|$ alone, and measure the correction by $-\sum E$ without shipping it: *"Yes, I agree with 06h first and the design in point 2."* So **06h** (`[06f-theta-abserr-omits-the-product-rounding]`) lands first, with R21/R22 and a census; **06g** follows with R23/R24, its census against 06h's; **07** resumes after, its rehearsals R25/R26. The declared-phase term's tightness gets no prompt for now |
| **06h deviation 10** | **The declaration is tested on the phase it declares** (2026-10-31). 06h's agent left the two product-floor test bounds as written, since they measure the raw single-double `theta`, which still rounds $K\hat x$; tightened, they would pass only by a coincidence of sizes. On how to weigh it: *"I really don't like these narrow legalistic readings of what prompts 'allow'. We are trying to produce a code that does the right thing for the right reason. ... If the prompt doesn't allow the right answer, the prompt is wrong."* On the orchestrator's recommendation (keep the raw-`theta` check with its product term, assert `theta_mod_2pi` ≤ `theta_abserr` at every point, replace the bounded-angle test's generic new ≤ old by a declared bound, correct the comments): *"That recommendation sounds OK. Let's do that."* Done in `ac1c6f4`. Then: *"Yes, land 06h and dispatch to the Mac Studio"* |
| **Z3 references** | **A Filon reference for Z3's calls, as a measurement** (2026-11-01). The user asked whether there were better tools than 06e's Gauss–Legendre references, which took about 19 h for 13 calls and could not settle 7 of them, and whether phases made linear could use a Filon-type method. The orchestrator proposed one: Route A for the analytic blocks, in $\eta$, where $\theta = K\eta + C + R(\eta)$ is linear with a smooth remainder; Route B for the cosmological groups, with the phase itself as the variable; validated first where Gauss–Legendre resolved, then used where it did not, and the references kept for 06g's census. The user: *"Yes, I think that would be a very good check."* So **06i**, on the laptop, before 06g's Part B |
| **06i rulings** | **R0's integrand rule was badly posed; sample 8 accepted; the 17 unreferenced samples go to 06g** (2026-11-01). 06i stopped at R0: its integrand comparison was against the census tree's own declaration, which 06h found incomplete, and the cosmological groups declare none. On the orchestrator's view that the prompt's rule was at fault and that the smooth phase is the only well-defined Route B target, and its two additions (each Route B call's jitter contribution reported; the all-order-½ samples checked against a closed form in Ci and Si): *"Yes, (A), and your two additions"*. On sample 8's implementation disagreement (3.5×10⁻²⁵, 1.3×10⁻⁸ of the minimum abserr, the closed form between the two): *"I accept sample 8."* On prompt §4: *"I think we should leave the 17 Z3 samples that could not be computed for 06g"* |
| **06h Part B lands** | **06h's records land, and its header issue closes** (2026-11-01). Part B ran on the Mac Studio on 2026-11-01; the review passed all ten checks. Gate H, H1 (worst 0.4933 of the declaration on 21,177 points; the parent 376.5×), H2 (worst 0.268 on 27 leaves; the parent 41.6×) and H3 hold. H0 and H3 hold trivially on `total`, which 06h cannot reach, and on the analytic oracle, the reading that bears on the change (prompt §8, amendment 1). **H4 fails** on one call of $2\times129{,}621$, `g-1e-8-3-1072` #13: the declared term raised the root's floor, 06b's premise then held, and the call stopped unconverged at depth 0, where under 06e it split once and converged. On the orchestrator's recommendations: H4 counts as failing and narrows `[07-roundoff-exit-assumes-bisection-cannot-help]`, *"OK"*; close `[06f-theta-abserr-omits-the-product-rounding]`, *"OK"*; the doubled count of declared-dominated Clenshaw–Curtis calls, *"Yes, narrow `[06e-cc-declared-phase-term-is-a-crude-proxy]`"*; no issue for the readers starting Ray under the lock or the `BrokenPipeError`, *"OK"*. On the Mac Studio: *"I'll retire R21 and R22 to keep things clean."* R21 and R22 were retired the same day, and the phase measurement's 80 capture pickles removed on the user's word (*"Yes, after the commit"*). The census run directory stays in full as 06g's "before" |
| **06g scope** | **06g takes the Filon tool, a widened sample and H4's premise test** (2026-11-01). After 06i, on what to do with the references: *"I'd like to widen the sample, and fold item 3 into 06g. If we're sure Filon is a better choice for the exact Bessel integrals, rather than Levin, then I'd like to use it there also. That presumably requires a separate prompt."* So 06g adds `tools/filon_reference.py` with tests, and §5 references Z3's 17 unreferenced calls and a seeded random sample of 60 calls; Filon against Levin on production's analytic Bessel blocks is a separate measurement prompt, after 06g. After 06h's Part B, on the orchestrator's proposal that the round-off exit's premise exclude the declared endpoint term and not fire where the split could meet the budget: *"Fold the test into 06g."* The user also: *"Don't dispatch anything until I say"* |
| **06g Part A lands** | **06g's code lands as built; Part B runs as written** (2026-11-01). The orchestrator's review of `3ae6f3a` passed ten checks (note §A.5). On deviation 1, the budget clause held when the call already meets its request, since as written it bisects every untrusted leaf, noise included, towards `depth_max`: *"Deviation 1: accept"*. On deviation 6, test 7's first case on $\theta = 10^4e^x$ over [0, 2] with a falling `theta_abserr`, since on 06b's span no declared term of 15–30 % makes the parent fire: *"Deviation 6: accept"*. On `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`: *"run Part B as written and see what happens"*, so V8 measures it on the census and §0.2 (c) is not changed first. On the Mac Studio: *"Please remove the two previous worktrees that are now not needed. Then we can dispatch Part B."* 06h's worktrees `SecondaryGWKit-lpf06h-2c325f5` and `-c1ec3b2` were removed, both clean |
| **06g Part B** | **Part B scored for the record past the V8 stop; the references' tool fixed twice; z12 and V1's 12 left to 07** (2026-11-01 to 2026-11-03; `docs/levin-phase-floor/06g/review/rulings_log.md`, orchestrator note §B.3–§B.6). On referencing V1's 12 calls: *"Happy to have the Filon references added – that sounds like a good idea."* At the §5 stop on V8: *"(b) with the V8 sample, please"*, scoring the rest and referencing 12 lost calls. On the slow leaves: *"Yes, please do that"* (a breakdown). At the references' cost gate: *"Quibbling over ~8 hours of compute that only has to be run once strikes me as a false economy"*; a 30-minute runtime *"means that we should stop and check, not guillotine it"*; every reference scored, most weight on two implementations (*"We are iteratively improving on our algorithm, and we don't know what to expect."*). On part 2's backstop: *"Leave the backstop alone"*, then a rerun batch, *"Happy with this"*. On the stationary point inside a Route B segment: *"I agree with your implementation (1) and (2)"* (`ff3e8394`); FCC beside it *"worth fixing"* and re-read *"because we don't trust them"* (`b5626ecb`), run on the laptop (*"Can you run the FCC batch here, leaving Stage 3 still running on the Mac Studio?"*). Scoring after stage 2: *"we can use the result to inform our view on whether we should let Stage 3 run to completion"*. On z12 and V1's 12, stationary-point calls where Levin's declared error is not claimed valid: *"What needs to be true is that z12 works after 07. What we see to have found here is the limit of how far we can go before we land the stationary phase surgery."* Then: *"Copy back the records to the laptop and commit those that belong in the repo"*, and delete the stray `.pyc` files. Not yet ruled: whether 06g's header issues close, the measurement proposed under `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`, and rerunning three stopped QAWO readings (r47 r2, r53 r2, r26 r1; no verdict depends on them) |
| **06j** | **A measurement of the slow leaves and of V2's rows, written, not dispatched** (2026-11-03). On the results of 06g's Part B: *"the conclusion seems to be that V1 succeeds but we think that could be accidental; 07 should decide that"*. On V2: *"V2 - OK, I agree with the plant to compute these with QAWO and FCC and check which (if any) agrees. We need the measurement prompt 06j, but don't dispatch it – this one is getting long, and I will do that in another session."* On the slow leaves: *"So yes, we want to the measurement for the `r \approx 1/2` leaves."* On the three stopped QAWO readings and more references for r24, r26, r47 and r53: *"I don't see a good rationale to continue"*; they are not rerun. So **06j**, on the Mac Studio, no code: Part S places the slow leaves against the integrand's seams and tests them for a jump and for noise; Part W references V2's `G+r` calls and 12 more, and scores both codes. A remedy (06k) is for the user after its results; 07 resumes after that |
| **06j results** | **06j's records land; the V2 issue closes; the slow leaves are rounding, not seams** (2026-11-03). The Mac Studio review passed checks 1–6 and stopped on check 7 alone, three record findings that change no number: *"(a)-(c) are fine and just need to be recorded, but then we can move on."* They are the log's deviations 21–23. On the issues the agent proposed: J1 (narrow the slow-leaves issue with Part S's cause) *"fine"*; J3 (a note, not an issue, on a $\sim10^{-12}$ rad `theta_mod_2pi` step at s07's table node) *"fine"*. On J2 the user asked whether the V2 issue should stay open as a hook for a fix; the orchestrator's answer was that nothing is left to fix, since 06g's code is the honest one and 06h's mechanism is 06c's issue, already fixed by rule (b). The user: *"J2: close"*. On housekeeping: *"Please remove the worktree on the Mac Studio. If we don't need the pickles they can also be cleaned up."* The worktree `SecondaryGWKit-lpf06j-dfa19d9` and the 138 pickles were removed (`06j/KEPT_ON_MAC_STUDIO.md`). Whether a remedy prompt (06k) is written for the slow leaves is for the user |
| **06k** | **Three routes for the slow leaves, measured at leaf level and on the whole census** (2026-11-04). After 06j, on the orchestrator's reading of 06j's tables that the slow leaves cost time and the `converged` flag but not accuracy (their declarations are $5\times10^{-10}$–$1.7\times10^{-3}$ of their call's abserr), and its three candidate routes: (1) the noise clause's yardstick widened to the three solves' floors; (2) $\Delta_1$, $\Delta_2$ formed from node-corrected values; (3) an untrusted leaf whose declaration is negligible against the call's request left unrefined: *"I don't see any reason not to make all three measurements."* On a sample-level measurement (tier 1) against a census run per route (tier 2): *"Let's do Tier 2 for all three routes, and see where that gets us."* So **06k**, on the Mac Studio, no change to the tree: each route a scratch variant of the Levin module; Part L at leaf level, with the LiouvilleGreen draws; three census runs scored against 06g's census and the existing references. A remedy is for the user after its results; 07 resumes after that |
| **06k results** | **06k's records land; no route passes as a candidate remedy** (2026-11-04 to 2026-11-05). At planned stop 1 the orchestrator asked two questions. Q1, whether route 2 should also be measured as the prompt's §0.2 reads literally (every checked leaf decided and declared on the corrected values, so that trust at $r < 1/4$ can be withdrawn): *"Q1: I don't actually see why the literal reading cannot hold. It just says every leaf is decided and declared on the corrected numbers. That seems perfectly reasonable."* and, once told that the literal reading withdraws trust from 326 leaves at leaf level, 265 of them at $r < 1/4$, *"OK, so this isn't really a contradiction, it's just that the note said that trust would be preserved if the leaf had `r < 1/4`, and it might not be. We had better run that fourth census."* Q2, whether route 3 should also rank an untrusted leaf at `depth_max`: *"Q2: stick with what has been built."* So four censuses ran, route 2 both ways. At the §7 stop "a reference cannot be matched to its call" (V1's 12 references are calls of 06g's rehearsal store R24, not of A3 v2's census, and the prompt's listing of them was the orchestrator's error), on the orchestrator's recommendation to drop them from H1 and score H1 on the 124 matched references: *"(a) as recommended, please"* (log deviation 24). The Mac Studio review passed all seven checks. Its two record observations (S1's "rows" are census units; four tables without a header of their own) are the log's deviations 29 and 30. The two issues the agent proposed, on route 2's and route 3's declarations, describe variants not in the tree; the orchestrator records them under the slow-leaves issue as constraints on a remedy rather than as issues of their own. Which route, if any, becomes code is for the user |
| **06l** | **Route B, the trust yardstick with the halves' node errors signed, measured before any remedy is coded** (2026-11-05). On 06k's results: *"Remedy: looks like modified route 1 that doesn't carry the CC floors into the parent test. If the C2 issue is just `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]` then it does not seem fair to hold this against route 1. So as far as I can see, this modified route 1 does the intended job."* On housekeeping: *"Clean up the Mac Studio: worktrees yes"*, route 1's census kept for comparison and the rest of 06k's large files removed. Before drafting the remedy, the orchestrator broke route 1's census firings down by the parent's kind. Of its 104,662 trust firings at $\Delta_1/\phi_P \ge 5.8$, 48,131 are on Levin parents, which the modification removes, and 56,531 on Clenshaw–Curtis parents, which it keeps. On the 30 slow leaves route 1 trusts at $\Delta_1/\phi_P \ge 5.8$, the halves' node errors are 200 to $1.6\times10^6$ times the parent's but nearly equal and opposite ($|E_L + E_R| \le 3.7\,\%$ of $|E_L| + |E_R|$). So $\nu_1$ passes them on a term that is not in $\Delta_1$. Offered A (route 1 with the modification, as ruled) or B (the Clenshaw–Curtis halves' node errors combined signed, $\nu_B = \phi_P + \phi^{-}_L + \phi^{-}_R + |E_L + E_R|$, with the modification), and B measured first or coded directly: *"OK, measure B first."* So **06l**, on the Mac Studio, no change to the tree: B as a scratch variant, Part L, and one census scored against 06g's and route 1's. K1 is scored on Levin parents only, and C2 counts only losses not to the node-limited stop, per the ruling above. The remedy prompt becomes 06m, for the user after 06l's results; 07 resumes after that |
| **06l results** | **06l's records land; route B holds every safety rule and fails only L2, a prediction that was wrong as written** (2026-11-05). On the user's word *"Yes, please push and dispatch"*, the laptop pushed `af4c4dc1` and started a Mac Studio orchestrator session in the worktree `SecondaryGWKit-lpf06l-af4c4dc`. The first run failed on its own capture check (one harness-script hash not on its allowed list; every capture equal to 06g's census), and the check, slicing and probes were re-run (log deviation 11); the orchestrator found no §7 stop. Both planned stops were checked and passed; the agent asked no question. At planned stop 1, L2 was found to fail (63 of 75): on the 12 leaves left, $E_P$ and $E_L + E_R$ have opposite signs and $\Delta_1$ exceeds the node-error difference by 0.2–0.6 %, so prompt §0.2's guarantee holds to first order only. On the laptop, the orchestrator found that 06k's committed table already had route 1 trusting the same 63, which Gate L3 makes an upper bound for B: no yardstick at most $\nu_1$ could pass L2, and the prediction was the orchestrator's error. It is scored as written. The Mac Studio review passed all seven checks; its record observation (twelve harness outputs without a header of their own) is the log's deviation 22. The agent proposed a narrowing and no issue. Which route 06m implements (B, B with a margin for the node term's remainder, A, or none) is for the user |
| **06m** | **Route B goes into the driver, as 06l measured it** (2026-11-05 to 2026-11-06). On 06l's results: *"I think B as measured is the right choice, as far as I can see."* Asked what the remaining unconverged flags cost in the one-loop evaluation, the orchestrator measured route B's census before its extract was deleted. Outside the 720, 114 group calls in 84 of 18,560 units stay unconverged. 104 of them report an `abserr` within their request; the other 10 are `node_limited`, at most 1.05× over. Their share of their row's `total_abserr` is at most 4.7 %. They are flagged by an untrusted leaf, not by their error. `OneLoopIntegral` is a stub and reads no flag yet. Then: *"Good. Please draft 06m"*. So **06m**: the noise clause's yardstick $\nu_B$ in `_check_leaf`, in 06l's arithmetic and order. It is certified by bit identity with 06l's variant in its tests, and with route B's census on A3 v2 (Gates M0 and M), so that 06l's verdicts are the code's. Rehearsals R25 and R26 run under the lock, with R25 compared to 06g's R24. The census replaces 06g's as 07's "before", and 07's rehearsals become R27 and R28. The flagged calls are proposed as a narrower issue at 06m's records commit, or folded into 08's question of what `total_converged` means, on the user's word |
| **06m Part A lands** | **06m's code lands as built; two observations opened as issues; Part B dispatched** (2026-11-06). The orchestrator's review of `48cf87c0` passed nine checks (note §A.5). These included test 2 re-made on cells of its own, with firings on both parent kinds and bit-identical to the variant; the LiouvilleGreen draws re-run, equal to the variant on all 4,320 calls; and breakages (i)–(iii) re-applied and caught. On landing and the agent's observations: *"Yes, please proceed: push. Then write, commit, and push the Part B dispatch addendum. We should record obs 1 and obs 3 as open issues. Obs 3 and obs 6 can be fixed in a simple follow-up commit. Obs 1 can be kept open for a while and we will see whether it is reproduced."* So `48cf87c0` was pushed, and `[06m-levin-floor-misses-node-rounding-far-from-the-origin]` and `[06m-leaf-values-test-restates-06g-trust-rule]` were opened (§3). A follow-up commit fixes the second, and adds 06m's `calibration/scripts/` to `CLAUDE.md`'s list of record scripts exempt from `black`; 06g's was already there. Part B's dispatch addendum is the note's §B.1, and Part B is dispatched from its commit |
| **06m results** | **06m's records land; the slow-leaves issue closes; the flagged calls go to 08** (2026-11-06). Part B ran on the Mac Studio through an orchestrator session there, on the user's word (*"Please go ahead with Part B on the Mac Studio"*). R1, Gate M0 and Gate M hold, each re-scored by the Mac Studio orchestrator's own readers: R25 equals R24 in every value; R26 equals R25 outside `QuadSourceIntegral` and converges 48 more rows, losing none; the census at the code equals route B's on all 18,560 units and 289,482 calls, so 06l's verdicts are the code's. Outside the 720, 114 group calls in 84 units stay unconverged (06g 1,632 in 946); 104 are within their request, each with an untrusted leaf at `depth_max`, and 10 are `node_limited`, at most 1.048× over. Asked whether to close the header issue and whether to open the narrower one: *"`[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` - yes close this"*; *"`[06m-calls-flagged-unconverged-within-their-request]` - yes open, this; I lost track of where we planned to look at the question of whether leaves should be marked unconverged when their error is smaller than the requested tolerance, but if that is prompt 08, we can look at it there."* It is 08's: its charter already holds what `total_converged` means (§1, G2's Q4). So the header issue moves to §4, and `[06m-calls-flagged-unconverged-within-their-request]` is opened in §3 and assigned to 08 |
| **07 rewritten** | **07 is rewritten for the driver after 06m, and dispatched afresh** (2026-11-07). With 06m landed, every prompt the user put before 07 has landed: 06b, 06c, 06d, 06e, 06h, 06g and 06m. The user: *"As far as I can see, there is now no reason why we should not make another attempt at the long-delayed prompt 07. Would you agree? Does its prompt now need updating?"* The orchestrator agreed, and found the text out of date: its §9 stops at 06e; the loop it was written for (a region list, the per-region `resolved` test, `_local_atol`) has gone; and since the set-aside work's base the driver had gained about 1,150 lines and lost about 200 (06e, 06g, 06m). It recommended a consolidated rewrite, and §1 built afresh with the set-aside work as a reference. The user: *"Please draft a rewritten 07 and orchestration note"*. So the rewritten 07 keeps the charter and every ruling: (α)–(γ), (ii), §2's references and $\omega$, and QUADPACK's rule for window leaves as 07's, now written only if §2 shows window leaves still chased to `depth_max`. It restates them on today's loop: window pieces are forced Clenshaw–Curtis leaves in the one budget, never floor-limited, and a guarded leaf is never returned as a Levin leaf. It adds: z12 and V1's twelve replayed at §2 from 06g's captures and scored against 06g's references; the LiouvilleGreen draws by 06m's harness; R27/R28, with S0 (R27 against 06m's R26), S1 (V1's twelve) and S2 (P1's rows, referenced afresh); 06m's census as the "before", with V1–V5 against it; and V4 on z00, z12, Z3's seven analytic calls in the 720 and 24 new references by `tools/filon_reference.py` |
| **07 §2 stop** | **07's §2 stop: rtol $10^{-9}$ for §2.2, QUADPACK's `iroff1` per window as §1.3, new keys admitted, and one re-run of §2 on the code with §1.3** (2026-11-07). At the stop no rung of $\Phi_w$ qualified at rtol $10^{-10}$: its one failing (R) case is honest at every rung but ends `node_limited`, on a floor the orchestrator traced to the Clenshaw–Curtis midpoint shift (`[07-cc-interior-nodes-shift-with-a-rounded-midpoint]`, opened on the user's word: *"Either way, record this as an open issue."*). z00 and z12 do not finish at any rung, their window leaves untrusted at the integrand's noise and refined whatever the budget says. The user: *"For `Phi_w`: At the moment it's looking like we should re-run §2.2 with `rtol = 1e-9` and proceed for there. If that fails, then relax to `rtol = 1e-8`, but hopefully `1e-9` works across the board."*; on §1.3, *"did we not plan to implement the QUADPACK-style `iroff1` counter for this issue? … Is that really a problem?"*; on `test_levin_trust_yardstick`'s key-set assertion, *"It's absurd not to allow new keys that were added specifically because they were needed."*; on the amendments and the order, *"All looks good. Option 1, please."* So 07's §9 points 1–4: §1.3 is built, §2 re-run once on that code at $10^{-9}$ (or $10^{-8}$), and the agent goes on to §3 if both rules find a rung and all 14 real calls are honest |
| **G2 Q4 (iii)–(v), Q5** | **Fact-finding after 07:** *"After that we have the next fact-finding exercise to answer Q4(iii)-(v) and Q5."* Prompt 08 measures them with 07's guard in place, and the user answers them at a new gate, G3 |

The orchestrator's choices of method, C1–C6, are in README §6.2. The open questions for the user,
Q1–Q4, are in README §6.3.

---

## 1. Prompts

| # | Prompt | Covers | Where | Model | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|---|---|
| 01 | [The phase-group census of A3 v2](01-phase-group-census.md) | cost, regions and declared error per group; P1–P3; findings §2.5 on the store; the candidates for 03 | Mac Studio, read-only, no Ray | Opus | ✍️ 2026-10-25 | ✅ 2026-10-25 on the Mac Studio, reviewed there; checks 1–8 pass, check 9 (records) failed and was corrected on committing, by the user's decision; shares and $S$ re-checked from the laptop | records in the bookkeeping commit | [log](logs/01-phase-group-census.md) |
| 02 | [Phase-noise injection](02-phase-noise-injection.md) | findings §2.6 item 2 on A2's fixtures, three arms; N1–N4 | laptop, offline, no Ray | Opus | ✍️ 2026-10-25 | ⛔ stopped at step 3, superseded by 03 (user, 2026-10-25). Step 2's bit-identity at δ = 0 held on all eight cases; the δ = 1e-4 check never ran; the probe `levin-phase-floor-02-noise-probe-20261025T183809` was stopped by SIGTERM, `killed` at 16/19, after its first noised cell ran ~69 min unfinished; the sweep was never launched; N1–N4 not scored (N1, N3 answered by 03; N4 to 04; N2 dropped) | `87813ed` | [log](logs/02-phase-noise-injection.md) |
| 03 | [Instrument seven depth-20 rows](03-instrument-depth-20-rows.md) | findings §2.6 item 1 on seven of 01's candidates: depth per group by branch; the jitter in the composed phase; the discrepancy along a region's ancestry, real and with the jitter removed; what the driver can see; how far `G+r` cancels. M0 (bit-identity) gates M1–M5 | Mac Studio; Ray-free if a stand-in read-only pool works, else under the lock | Opus | ✍️ 2026-10-25 | ✅ 2026-10-25 on the Mac Studio, run `levin-phase-floor-03-instrument-20261025T194950`; route (a), Ray-free; M0 bit-identical 7/7; store unchanged, `0e32f24a…`; reviewed there, 9/9 pass, three readings confirmed by the user on 2026-10-25 (`elapsed` not gated, M5 inapplicable on R7, the pid in `status.json`); R1 re-checked from the laptop: stored and re-run agree in `float.hex` on `total` (`-0x1.631c5efe83a46p-78`), `total_abserr` (`0x1.2f222e3d4dd6dp-95`), `WKB_Levin` and `numeric_quad` (`0x0.0p+0`), `total_converged` 0 / False | `d5f5a2b` (records) | [log](logs/03-instrument-depth-20-rows.md) |
| 04 | [Remove the floor from seven rows](04-remove-the-floor.md) | findings §2.6 item 3 in a harness, on 03's seven rows. Arm **A**: $k\tau_R$ out of $G$'s phase (layer 1(a)). Arm **X**: every factor's remainder reduced exactly, the limit of any phase layer and N4's reference. Layer 1(b) is not an arm (README §6.2 C7). Gates E1, E2, M0; scored R1 (the cap goes under X), A1 (layer 1(a) is enough where $G$'s anchor is the floor), N4, R2 with Q5's number | Mac Studio, Ray-free, **at the pre-B1 tree `98e68d3`** in a worktree: `handover` B1's strict coverage check refuses A3 v2's `QuadSource` rows, so an A3 v2 re-run at `HEAD` raises (`[12-realistic-large-x-reads-the-retired-clamp-records]`) | Opus | ✍️ 2026-10-25; §8 added on the resume (`d170e6d`) | ✅ 2026-10-25 on the Mac Studio, run `levin-phase-floor-04-remove-20261025T231110`, 28/28 units, none over budget; route (a), Ray-free; M0 bit-identical 7/7; store unchanged, `0e32f24a…`. The first dispatch stopped at step 5 (E1 (c), E2 failed by round-off, 4e-16–6.5e-14 rad); the user amended those two gates only. The resume's review passed. R1 re-checked from the laptop: stored and P agree in `float.hex` on `total` and `total_abserr` | records in the bookkeeping commit | [log](logs/04-remove-the-floor.md) |
| 05 | [Layer 1(a): take $k\tau_R$ out of $G$'s phase](05-reanchor-g-phase.md) | $G$'s remainder formed node by node: an exact remainder per table node, against $2\pi$, in extended precision and memoised, plus a small variable part. $T$, `raw_theta`, `theta_deriv`, the producers and every schema unchanged. Tests (exactness against $2\pi$, no jitter, nothing else moves), with four breakages. Adds `tools/store_value_diff.py`, which compares two stores' values by physical identity (`CLAUDE.md` rule 7), with its tests. Rehearsals R9 (parent) and R10, compared with it. A wider re-measurement on A3 v2 (up to 24 depth-20 rows by class and band, 03's seven and 8 controls), with `QuadSource` recomputed in-process; gate L0; scored L1, L1q, L2, L3 | code on the laptop; R9, R10 and the re-measurement on the Mac Studio | Opus | ✍️ 2026-10-26 | ✅ 2026-10-26. **Code** (§1–§4) on the laptop: reviewed there (nine checks, all pass) and pushed; ComputeTargets 742 → 754, tools 49 → 55. **§5** on the Mac Studio: R9 `levin-phase-floor-05-r9-parent-20261026T014729` (worktree at `e648951`) and R10 `levin-phase-floor-05-r10-reanchor-20261026T015120` (`53084dc`), both `done`, `1b332ffa…`; every value table identical; QSI 542/864 totals moved, median 8.7e-5 of the error, one row 28×; readers exit 0; lock released. Stopped at §8 on timings, labels, `parents_digest` and work counters; the user ruled the prompt wrongly worded. **§6**: run `levin-phase-floor-05-wider-20261026T020005`, 109/109, none over budget; L0 holds; L1 fails (9/24), L1q fails (1/7), L2 holds (8/8), L3 fails (29/31), as written, all failures on rows B1 had already uncapped or R5; on the 11 rows capped under $p$ the cap goes on all, L3 holds on all. Mac Studio review: stop on check 10 (two unclassified deviations), classified on committing by the user's agreement; checks 1–9 pass. Laptop re-checks: the 28× row, and `QuadSource` at $p$ on `low-G-r-2`. R9's and R10's stores were retired after the records commit, on the user's word (sidecars kept; `05/rehearsal/out/retire_r{9,10}.txt`), and the worktree was removed | `120fdfe` (code); records in the records commit | [log](logs/05-reanchor-g-phase.md) |
| 05a | [Layer 1(a) for $T$](05a-reanchor-t-phase.md) | $T$'s remainder node-anchored and reduced against $2\pi$, by `PrimitivePhase`'s existing `exact_remainder`, which `TkSourceFunctions` now turns on (a keyword, default on; closed-form test fixtures turn it off). $T$'s anchor `z_init` is off the grid, so the anchor's end partial is non-zero in production for the first time. Tests with four breakages; 05's T-unchanged test replaced. R11 and R12 compared with `tools/store_value_diff.py`. 05's 39 rows re-run, $c$ against $t$, with a probe of $T$'s jitter at each sub-interval's low-$z$ end; gate T0; scored T1–T4 | code on the laptop; R11, R12 and the re-measurement on the Mac Studio | Opus | ✍️ 2026-10-26 | ✅ 2026-10-26. **Code** (§1–§4) on the laptop: `TkSourceFunctions(..., exact_remainder=True)`; 9 closed-form fixture sites pass `False`; `test_t_phase_reanchor` (10 methods) and 4(b) in place of 05's T-unchanged test; the four breakages caught; ComputeTargets 754 → 764, the other six roots equal; reviewed there (nine checks, all pass; breakage (iv) re-applied by the orchestrator) and pushed. Three stale comments corrected (`bd38e50`); **T1 amended before §6** (prompt §9, `2db3f9e`). **§5** on the Mac Studio: R11 `levin-phase-floor-05a-r11-parent-20261026T122041` (worktree at `c4eaefd`) and R12 `levin-phase-floor-05a-r12-reanchor-t-20261026T122434` (`149c393`), both `done`, `1b332ffa…`; every value table identical, only the four volatile kinds outside QSI; QSI 424/864 totals moved, at most 2.9e-11 relative and 8.8e-5 of the error, no depth, region or flag changed; readers exit 0; lock released. **§6**: run `levin-phase-floor-05a-wider-20261026T123047`, 109/109, none over budget; T0 holds (all 39 $c$ units equal 05's bit for bit); T1 holds by the true step (70/70), the reading of record by the user's decision, and fails read literally (36/70, all aliased); T2 holds (largest depth 11); T3 holds (largest 4.7e-6 of the error); T4 fails (29/31, 05's two L3 rows, same ratios). Mac Studio review: all ten checks pass. Laptop re-checks: the QSI row of largest change, and a $c$ unit against 05's. R11's and R12's stores were retired after the records commit, on the user's word (sidecars kept; `05a/rehearsal/out/retire_r1{1,2}.txt`), and the worktree was removed | `1fc349c` (code); `bd38e50` (comments); `2db3f9e` (T1 amended); records in the records commit | [log](logs/05a-reanchor-t-phase.md) |
| 06 | [The producers' stored phase](06-producers-store-the-residual.md) | `GkWKBIntegration` and `TkWKBIntegration`'s stored phase, by its own method (G1 Q3; README §6.2 C8): each value stores its residual $r = \Delta\theta - \rho.\delta$ from its small terms (a new `theta_residual` column, on `GkSource`'s values too); the stored remainder is reduced exactly against $2\pi$; `_build_phase` and `TkSourceFunctions` build $\varphi$ from $r$, $G$'s with its $2\pi$ wraps unwrapped and checked against the rectifier. Tests with five breakages. R13 and R14 compared with `tools/store_value_diff.py`. 05's 39 rows re-run with the producers re-run in-process; gate U0; scored S1–S5, with 04's $\varphi$ metric on R1–R7 | code on the laptop; R13, R14 and the re-measurement on the Mac Studio, from worktrees | Opus | ✍️ 2026-10-26; amended before dispatch (§9 points 1–5) and after Part A's first stop (§9 point 6, `9f66622`) | ✅ 2026-10-27. **Code** (§1–§4) on the laptop: the producers form each sample's phase exactly and reduce it against $2\pi$; `theta_residual` stored on `GkWKBValue`, `TkWKBValue` and `GkSourceValue`; $\varphi_T = r$, $\varphi_G = r + k\tau.\delta(z_s, z_{\rm init})$ unwrapped in `_build_phase` and checked against the rectifier; ComputeTargets 764 → 777, tools 55 → 58; reviewed there (nine checks, breakages (ii) and (iii) re-applied) after a first dispatch that stopped on the payload's key set. **§5** on the Mac Studio, from worktrees: R13 `levin-phase-floor-06-r13-parent-20261026T215550` (`9f66622`) and R14 `levin-phase-floor-06-r14-residual-20261026T215945` (`f5cee4c`), both `done`, `1b332ffa…`; every value table outside the five classes identical; no cycle count changed; no disagreement warning; readers exit 0; lock released. **§6**: run `levin-phase-floor-06-wider-20261026T223634`, 109/109, none over budget, $s$ on a certified scratch copy of A3 v2 (route B); U0 holds; S1 holds (6,700/6,700, $\le 8.8\times10^{-14}F$), S3 holds, S2 fails (2,115/12,862, the metric's floor), S4 fails (34/39), S5 fails (28/31). Mac Studio review: ten checks, check 4 on the user's ruling. Laptop re-checks: one `GkWKBValue` row, and `mid-G-1` against 05a. **P1** investigated from the laptop: an `AdaptiveLevin` defect at stationary points, R13 right and R14 wrong. The user closed the header issue | `dc9d28c` (code); `59d4070`, `7b6c1cd`, `9f66622` (prompt §9); records in the records commit | [log](logs/06-producers-store-the-residual.md) |
| 06a | [The depth census at the current code](06a-depth-census.md) | G2's L2 (b): all 9,280 A3 v2 rows re-run in-process at `HEAD` (code `f5cee4c`'s), Ray-free, on 06's certified scratch copy, at `1e-7` and `1e-8`, for the distribution of Levin depth, so that the user can decide whether layer 2 is needed. Each producer re-run once per $k$, not per row; gate C0 (06's units reproduced bit for bit); scored C1–C4; descriptive, a stationary-point scan for 07 | Mac Studio, in a worktree, no lock | Opus | ✍️ 2026-10-27 | ✅ 2026-10-27 on the Mac Studio, run `levin-phase-floor-06a-census-20261027T023143`, 18,560/18,560 units in 45.5 min, none over budget or in error; worktree at `e05c34f`. C0 holds; **C1 holds** (0 of 9,280 at depth ≥ 18 at `1e-7`, deepest 12), **C2 holds** (0 at `1e-8`, deepest 13), **C3 fails** (19 and 29 rows above 11, all stationary-point rows), **C4 holds** (70/70). A3 v2 and its copy unchanged, `0e32f24a…`. Mac Studio review: nine checks pass, check 9 (a superseded `c0.py`'s hash, file not kept) accepted as it stands by the user. Laptop re-checks: two more of 05's rows against 06, and one census line against its checkpoint | records in the records commit | [log](logs/06a-depth-census.md) |
| 06b | [The round-off-limited exit checks its premise](06b-roundoff-exit-premise.md) | `[07-roundoff-exit-assumes-bisection-cannot-help]`: `_adaptive_levin` accepts a region as round-off-limited only if bisection would not lower its eq. (151) floor by half ($\rho = \tfrac12$: the halves' floors, already computed on the Levin branch and computed on demand on the fallback branch, against the parent's). Strictly stronger than today's test, so a call with no phase-limited region is bit-identical. Tests with three breakages and 20 seeded LiouvilleGreen draws; R15/R16; 06a's census re-run, scored W1–W4, which becomes 07's "before" | code on the laptop; R15, R16 and the census on the Mac Studio | Opus | ✍️ 2026-10-28, on the user's decision the same day, before 07's §2 | ✅ 2026-10-28, W2 and W4 failing. **Code** (§1–§3) landed on the laptop 2026-10-28 (`4ddc3c2`, reviewed and pushed): `_LEVIN_ROUNDOFF_EXIT_MIN_FLOOR_RATIO = 0.5` and `_roundoff_exit_premise_holds`; the Levin branch checks the premise from `dataL`/`dataR`, the fallback branch solves its halves only where the exit would fire and carries them forward if it bisects; a test-only bypass keyword on `_adaptive_levin`. `test_levin_roundoff_exit` (6 methods): test 1's parent accepts $\theta = 100e^x$ on $[0, 20]$ at depth 0 through the exit, relative error $7.5\times10^{-7}$ against `rtol` $10^{-7}$, and the new code converges at $1.7\times10^{-9}$; tests 2–4 hold, test 4 bit-identical on all 25 driven problems; the three breakages caught by tests 1, 2 and 3. 20 seeded LiouvilleGreen draws: no test moves; 1,026 of 4,320 calls phase-limited at the parent, 133 after; every other call bit-identical; **one call reaches depth 20** (seed 15, `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`). AdaptiveLevin 32 → 38, the other six roots equal. Opened two issues (§3). **§4 and §5 on the Mac Studio, 2026-10-28, from worktrees** (`da5c24d`, `92bc62f`): R15 `levin-phase-floor-06b-r15-parent-20261028T135349` and R16 `levin-phase-floor-06b-r16-premise-20261028T135745`, both `done`, `1b332ffa…`; all 7 value tables outside `QuadSourceIntegral` identical; 782 of 864 rows with no phase-limited flag in R15 bit-identical, the 82 others tabulated (`total` moved on 26, by at most 0.36 of R15's `total_abserr`); readers exit 0; lock released. Census `levin-phase-floor-06b-census-20261028T161212`, 18,560/18,560 in 51 min, none over budget: **W0, W1 and W3 hold; W2 fails** (17 of 24 moved calls outside their declared error, median 1.79×, max 19.7×; closer to the reference than 06a's), **W4 fails** (three analytic-block calls at `1e-8` reach depth 20). Mac Studio review: checks 1–9 pass, check 10 (the census log's form) accepted as it stands by the user. Laptop re-checks: one moved R15/R16 row and one census unit against 06a. The header issue stays open on the user's word; W2 opened `[06b-moved-calls-declare-less-than-their-error]` | `4ddc3c2` (code); `92bc62f` (Part B dispatch); records in the records commit | [log](logs/06b-roundoff-exit-premise.md) |
| 06c | [Global error control in the Levin driver](06c-global-error-control.md) | `[07-per-region-acceptance-misses-a-cancelling-total]`, found by 07's §2: `_adaptive_levin` keeps every leaf of its partition and stops when $\sum e_i \le \max(\texttt{atol}, \texttt{rtol}|\sum v_i|)$, bisecting the refinable leaf with the largest error (QUADPACK's QAG), instead of accepting each region against its own value; a leaf is not refinable at `depth_max`, when floor-limited under 06b's premise, a stall rule for splits that do not help was added before dispatch, amended after Part A's first stop and **withdrawn** after its second (its §8: it misfires where the error estimate is not yet trustworthy, before resolution and on Levin leaves across a stationary point); the question is re-measured after 07; `_local_atol` removed. Also `[06b-resolved-region-keeps-a-floor-bisection-would-cut]`. Each leaf's estimate is checked one level down (its convergence ratio from its grandchildren widens its error, and a leaf not converging is refined), added before the code was pushed (its §8). Every computed value moves (the user, 2026-10-28). Tests with four breakages and 20 seeded LiouvilleGreen draws; R17/R18 with Y1; 06b's census re-run, scored X1–X5, which becomes 07's "before" | code on the laptop; R17, R18 and the census on the Mac Studio | Opus | ✍️ 2026-10-28, on the user's decision the same day, after 06b and before 07's §2 | ✅ 2026-10-30, Y1, X1, X2, X4 and X5 failing, its header issues closed on the user's word. **Code** (§1–§3) landed on the laptop 2026-10-29 (`ad9a5f4`, reviewed and pushed): `c85f753`'s code re-landed unchanged on `fef401c`, after a noise level for the trust check was tried and withdrawn (the fourth and fifth amendments: $8uM$ could not reach 12f's residual, the third stop; a phase-scaled $8uAP$, measured as a scratch variant, overstated the noise and unconverged five calls). `c85f753` was `79ae8c7` (reviewed, never pushed) with the trust check one level down added (§8, the third amendment), after two stops on the stall rule (withdrawn, `cf7913b`). `_adaptive_levin` keeps every leaf on a heap (untrusted first, then by error), with exact running sums confirmed on the returned ascending-$x$ sums; a leaf is not refinable at `depth_max` or when floor-limited; when the budget passes, every unchecked leaf is checked against its grandchildren ($r = \Delta_2/\Delta_1$): trusted leaves declare $\max(\epsilon_P,\Delta_1)/(1-r)$, untrusted ones are refined first, and one left at the cap declares $\max(\epsilon_P,\Delta_1+\Delta_2)$ and the call is unconverged; one new key, `num_untrusted_regions`. `test_levin_global_budget` (15 methods): the parent misses on tests 1–3 and the new code converges, honest; 12a (the Gaussian bump `79ae8c7` declared 4 % short) honest by $1.8\times10^{-4}$; 12c (the stationary-point line (b2) broke) converged and honest; 12d flags an untrusted root at the cap where the parent was dishonest; 12e: none of the 25 driven problems honest at the parent and dishonest under 06c. Breakages (i)–(iv) caught by tests 1, 4, 3 and 12a. Four existing assertions changed, all of §2 test 9's kinds. 20 seeded LiouvilleGreen draws: every test passes under both; converged calls 1,207 → 3,254 of 4,320 (5 True → False, 4 of them for untrusted leaves at the cap); **230 calls reach depth 20** (1 at the parent); solves ×45; at the integral level **5 near-singular `test_YJJ_log_singularity` cases honest at the parent are dishonest under 06c, all flagged converged** (29 the other way). Seven roots re-taken on this commit: AdaptiveLevin 38 → 53, the other six equal, all OK. Tests, breakages and draws carry over from `c85f753`, whose code this is. Item 1's near-singular cases are recorded as input conditioning. Opened and narrowed `[06c-budget-can-stop-on-a-pre-asymptotic-residual]` (§3). **§4 (R17, R18) and §5 (the census) pending** on the Mac Studio **Part B on the Mac Studio, 2026-10-29,** with 06d's code (`e5764a6`): R17 `levin-phase-floor-06c-r17-parent-20261029T123720` (at `fef401c`) and R18 `levin-phase-floor-06c-r18-global-20261029T124058`, both `1b332ffa…`; outside `QuadSourceIntegral` 360,462 rows bit-identical; inside, `total_converged` 516 → 863. **Y1 fails** on 30 of 838 rows: 12 equilateral rows at a stationary point of `G+q+r` (07's), the other 18 06b's under-declaration (orchestrator's references, `06c/y1-references/`). Census `levin-phase-floor-06c-census-20261029T130214`, 18,560/18,560 `done` in 2 h 30 min: **X0 and X3 hold; X1 fails** (1 of 23 at 1.375×, a 7-leaf answer the trust check passed), **X2 fails** (53 and 127 of 20,425 and 22,442 budget misses unconverged, mostly at depth 20), **X4 fails** (263 and 302 rows; on the four referenced, 06b's error was the understated one), **X5 fails** (109 and 153 moved calls at depth 20). The depth-20 calls were then traced to the Chebyshev end nodes (`06c/depth20-tiling/`; Decisions, **07 fourth stop**). Mac Studio review passed; the four header issues of 06c and 06d closed on the user's word (Decisions, **06c Part B lands**) | `ad9a5f4` (code); records in the records commit | [log](logs/06c-global-error-control.md) |
| 06d | [A round-off floor for the Clenshaw–Curtis rule](06d-cc-roundoff-floor.md) | `[07-cc-solves-use-the-levin-roundoff-floor]` and `[07-depth18-diagnostic-divides-by-zero]`, found by 07's third stop: every Clenshaw–Curtis solve's floor derived from what the rule computes, $(n+4)u\sum_k|w_k|\sum_i|f_{ik}b_{ik}| + u\sum_k|w_k||a_k|\sum_i|f_{ik}|$, with no $1/\theta'$, in place of the Levin solve's eq. (151); and a guard in the depth-18 log. Tests with three breakages and 20 seeded LiouvilleGreen draws. No Part B of its own: 06c's Part B runs after it and measures both | laptop | Opus | ✍️ 2026-10-29, on the user's decisions the same day, before 06c's Part B; amended the same day (its §5): a node-rounding term, the three-Bessel test restated, 06b's test 3 kept under test | ⏸ Part A stopped before committing on 2026-10-29: $\phi_{\rm CC}$ missed the rounding of the nodes (Decisions, **06d node rounding**); resumed on the amendment. ✅ **Code** (§1–§3) committed on the laptop 2026-10-29: $\phi_{\rm CC}$ with three terms (sum, argument, and the node term with $\delta = 5u(\max(|a|,|b|)+h)$, $\max|\theta'|$ and per-node $f'$), no $1/\theta'$; the depth-18 guard. `test_levin_cc_floor` (7 methods): test 2 bounds all 20 cells, raw and reduced (true/$\phi$ ≤ 0.066; eq. (151) short in 11, by up to $7.6\times10^9$); test 4's oracle 96,941 leaves → 76, converged, honest; test 6: 21 driven problems bit-identical, 5 with fallback leaves honest. Breakages (i)–(iv) caught by tests 1, 2 (raw), 5 and 2 (reduced). §5's two test changes made (06b's test 3 onto a node-floor problem; the three-Bessel test restated). 20 seeded LiouvilleGreen draws: all pass under both; converged 3,254 → 3,810 (none True → False); depth-20 calls 230 → 101; **203 near-singular `test_YJJ_log_singularity` cases go from honest-unconverged to converged-dishonest** (converged-dishonest 228 → 431 of 800), their true errors unchanged: 06c's inflated floor had covered them (log, Observations 1). AdaptiveLevin 53 → 60, the other six roots equal. **Reviewed and pushed** 2026-10-29: the orchestrator re-ran tests 1, 2 (the reduced cells with and without the node term) and 4 at the parent and the commit, re-applied breakage (i) (caught by tests 1, 2 and 3), re-ran the seven roots (all OK) and the 20 draws in a throwaway worktree (160 units identical), test 4 bit-identical in two fresh processes. **Landed by the user** (Decisions, **06d lands**), the near-singular cases recorded on `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`. 06c's Part B, which measures 06c and 06d together, ran on 2026-10-29, and its header issues closed in 06c's records commit (Decisions, **06c Part B lands**) | `3d70db9` (code) | [log](logs/06d-cc-roundoff-floor.md) |
| 06e | [Exact end nodes, and a node term that measures the displacement](06e-exact-end-nodes.md) | `[06c-chebyshev-end-nodes-miss-the-span]` and `[06d-cc-node-term-is-pessimistic]`, found by 07's fourth stop and the depth-20 check: `chebyshev_matrices` sets x[0] := b and x[−1] := a exactly, so leaves tile; 06d's node term replaced by the signed first-order error of the exact per-node displacements $\Delta_k$ with per-node $\theta'$, plus bounded remainders, still a bound. Every computed value moves at round-off; R19/R20; 06c's census re-run, scored Z1–Z5, which becomes 07's "before" | code on the laptop; R19, R20 and the census on the Mac Studio | Opus | ✍️ 2026-10-30, on the user's decisions the same day (Decisions, **07 fourth stop**) | ✅ 2026-10-31, Z2, Z3 and Z5 failing, its header issues closed on the user's word. **Code** (§1–§3) committed on the laptop 2026-10-30 at dispatch `50277f3` (06d's code): `chebyshev_matrices` sets x[0] := b and x[−1] := a (both halves of every bisection share one float midpoint, confirmed on every path); $\phi_{\rm node} = |E| + R_g + R_2 + R_c$ from the signed displacements $\Delta_k$ (error-free transformations, base nodes in double-double) with $\theta'$ at each fine node ($\eta_\theta = 2^{-10}$ for a supplied $\theta'$, measured worst 0.997 u; $\eta_\theta = \eta_f = 1$ otherwise); `_CC_NODE_ROUNDING_COUNT` and `_cc_node_error_bound` removed. `test_levin_end_nodes` (8 methods): the parent misses its end nodes on 2,046 of 4,000 spans and fails to tile on 1,841 of 3,500 bisections; test 3's offset chase (parent depth 16, Levin residual flat at ~1e-14 over a floor falling to 2.5e-20) converges at depth 0; test 4: $\phi_{\rm node}$ bounds all 122 cells (true/$\phi$ ≤ 0.997), **P1 holds** (median 06d/$\phi$ 848 on 90 window cells); oracle and 25 driven problems honest under both. Breakages (i)–(iii) caught by tests 1–3, 4 and 4. 20 seeded LiouvilleGreen draws: all pass under both; converged 3,810 → 3,830 (none True → False); **depth-20 calls 101 → 0**; no case honest → dishonest. Three existing assertions changed: two of allowed kinds (`mode_filter` region count; which rule), and 06b's fallback-branch test 3 (b) restated as bit-identity across the bypass with its halving assertion withdrawn, after **one stop**, on the user's ruling (*"Looks like (a) to me. The halving assertion looks to me like it was just made up, so no reason to worry about it."*). AdaptiveLevin 60 → 68, the other six roots equal. **Reviewed and pushed** 2026-10-30 (`f4d8e17`): the orchestrator re-ran tests 1, 3 and 4 at the parent and the commit (its own 4,000 spans: the parent misses on 2,029, the commit on none; test 3 depth 16 → 0; two window cells in `mpmath` at 50 digits, true/$\phi_{\rm node}$ 0.249 and 0.976, 06d/$\phi_{\rm node}$ 2,308 and 432), re-applied breakages (i) (caught by tests 1, 2 and 3) and (ii) (test 4, all 122 cells), re-ran the seven roots (all OK) and the 20 draws in a throwaway worktree (160 units, 8,640 calls identical, timings aside), test 3 bit-identical in two fresh processes. **Landed by the user** (Decisions, **06e lands**); the draws' 7 near-singular cases newly flagged converged are recorded on `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`. **Part B on the Mac Studio, 2026-10-30 and 2026-10-31,** at `50277f3` (R19) and `6d81fad` (R20, the census): R19 `levin-phase-floor-06e-r19-parent-20261030T074440` and R20 `levin-phase-floor-06e-r20-endnodes-20261030T075034`, both `1b332ffa…`; outside `QuadSourceIntegral` identical; **Z1 holds** (864 rows, largest 0.0031 of the summed error). Census `levin-phase-floor-06e-census-20261030T081318`, 18,560/18,560 `done` in 1 h 47 min (06c: 2 h 30 min), unit wall ×0.711 and ×0.515: **Z0 and Z4 hold; Z2 and Z5 fail** on one call at `1e-8`, its floor 06e's node term summed over 8,600 leaves; **Z3 fails** on sample 3 of six counted (1.245×; 06c's code 1.197×). Calls at depth 20 outside the 720 rows 84 → 0 and 133 → 1. The orchestrator traced D3's near-1 ratios to the trust check returning a leaf's coarsest value (`06e/investigations/d3-leaf-values/`). Mac Studio review passed; the header issues closed on the user's word (Decisions, **06e Part B lands**) | `f4d8e17` (code); records in the records commit | [log](logs/06e-exact-end-nodes.md) |
| 06f | [How two Clenshaw–Curtis floor terms add up across a call's leaves](06f-cc-floor-terms-across-leaves.md) | `[06e-node-errors-add-in-absolute-value]` and `[06e-cc-declared-phase-term-is-a-crude-proxy]`, from 06e's census (Z2, D4): each is a per-leaf absolute value summed over the call's leaves, though the error it stands for is one signed quantity. M1: the node errors summed in absolute value against their signed sum, on Z2's call and 20 node-dominated calls; M2: the declared term against the measured phase error and the call's first-order response to a phase error of the declared size, on 20 declared-dominated calls; F0–F6 | Mac Studio, reads A3 v2's scratch copy, no Ray, no code | Opus | ✍️ 2026-10-31, on the user's decisions the same day (Decisions, **06e follow-ups**) | ✅ 2026-10-31, a measurement, F1–F3 holding and F4–F6 failing; closes nothing, narrows both header issues and opens one. Dispatched from `f4770d1` to a Mac Studio orchestrator session, worktree `SecondaryGWKit-lpf06f-f4770d1` (code `f4d8e17`'s); registered run `levin-phase-floor-06f-measure-20261031T204803`, 44/44 units, Ray-free, no lock, the scratch copy and 06e's checkpoint unchanged by SHA-256. **F0 holds** on all 41 sampled calls with no replacement. **M1, the node errors:** on Z2's call (8,600 Clenshaw–Curtis leaves) $\sum|E|/|\sum E| = 54$ and the signed-combination error is 0.26 of the request on its returned partition (**F1, F2 hold**); over the 11 sampled calls with $N_{\rm CC} \ge 100$ the median ratio is 20.8 (**F3 holds**); sibling pairs recover only 15 %, and the signs run ($z = -25$). **M2, the declared phase term:** **F4 fails**, 49 of 1,177 nodes above `theta_abserr`, up to 148×, on the tail Levin leaves of two calls, explained by the rounding of $K\eta$, which `theta_abserr` does not declare; **F5 fails**, $D/\max_s|\delta I|$ median 6.0, which is cancellation within a leaf (proxy 1.05×, combination 1.0×); **F6 fails**, median 1.0, 18 of 20 calls having one or two leaves. Across 06e's census the declared term reaches no call's request. **The Mac Studio review passed** all six checks (Z2's call re-run, M1 re-scored, δθ and δI recomputed by other methods). The laptop re-scored F2–F6 from the tables and checked Z2's $\sum|E|$ against the census checkpoint, bit for bit | records in the records commit | [log](logs/06f-cc-floor-terms-across-leaves.md) |
| 06g | [The trusted leaf's value, the node errors signed, and the round-off exit's premise](06g-leaf-values-and-node-sum.md) | `[06e-trusted-leaf-returns-its-coarsest-value]` and Z3's sample 3 (`[06c-budget-can-stop-on-a-pre-asymptotic-residual]`): the finest value computed returned with a declared error that covers it; slowly converging leaves not trusted on extrapolation. `[06e-node-errors-add-in-absolute-value]`: $|\sum E|$ over the call's leaves as a running signed sum, $|E_i|$ kept in the floor-limited test, a call-level stop where $|\sum E|$ alone holds a call above its request, correction by $-\sum E$ measured only (Decisions, **06f results**). `[07-roundoff-exit-assumes-bisection-cannot-help]`'s H4 case: the premise's halving test without the declared endpoint term, and no exit where the split could meet the budget (Decisions, **06g scope**). `tools/filon_reference.py`, from 06i. R23/R24; a census re-run against 06h's as 07's "before", with Filon references for Z3's 30 calls and 60 random calls | laptop; Mac Studio for its rehearsals, census and references | Opus | ✍️ 2026-11-01, on the user's decisions (Decisions, **06e follow-ups**, **06f results**, **06i rulings**, **06h Part B lands**, **06g scope**) | ✅ 2026-11-03, Part B complete: Gate V, V3 (as written), V4 and V7 hold; V1, V2, V5, V6 and V8 fail; the header issues narrowed, their closing for the user. **Code** (§1–§3) `3ae6f3a`, dispatched at `4f4f9ed` (06e's driver), reviewed by the orchestrator (ten checks) and pushed; §4 (R23/R24) and §5 (census, references) dispatched to the Mac Studio (Decisions, **06g Part A lands**). (a) a trusted leaf returns $Q$, its declared error unchanged, the value sum exact; (b) trusted iff $r < 1/4$, or $r < 1$ with $\Delta_1 \le \phi_P$; (c) $e'_i$ with $|E_i|$ out of the floor, $|\sum E|$ as a running exact sum, a `node_limited` stop, four result keys; (d) the halving test on the floors less the declared term, and a budget clause, **held when the call meets its request already (deviation 1, accepted by the user: as written it chases untrusted noise leaves, 48 leaves to depth 11 on one cell)**. `tools/filon_reference.py` (06i's routes and implementations; R0 reproduced, worst 0.072 of the tolerance). Tests 1–8 (`test_levin_leaf_values`, `test_levin_node_sum`, `test_levin_roundoff_exit` +3, `tools/tests/test_filon_reference`); breakages (i)–(v) caught. Test 1: true error at most the parent's on seven cells (bump 691×, a fallback cell 1,051×); a noise-level cell recorded where it rises by 1 ulp. 20 LiouvilleGreen draws: all pass under both; of 4,320 Levin calls 2 lose convergence, both (b) on a non-noise leaf, none node-limited, none at depth 20; 6 near-singular cases honest → dishonest, 10 the other way. Two existing assertions changed (counts (b) moves: `test_levin_cc_floor` test 6's fallback set, `test_levin_global_budget` 12b's floor-limited count 0 → 1). AdaptiveLevin 68 → 82, tools 58 → 63, the other five roots equal. Opened `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`. The header issues move only in the records commit. **§4 and §5 on the Mac Studio, 2026-11-01 to 2026-11-03, from worktrees** (`4f4f9ed`, `1c5336e`): R23 and R24 both `1b332ffa…`; **V1 fails** on 12 rows (worst 13,101.5), each in sub-interval 1's `G+q+r` call, a stationary-point call; referenced, R24 is within its error on all 12 (at most 0.942) and R23 is $4.5\times10^3$–$6.0\times10^5$× out. **Gate V holds.** Census `levin-phase-floor-06g-census-20261101T114315`, 18,560/18,560 in 5 h 40 min (06h 2 h 33 min): **V2 fails** (5 rows, worst 2.164, the `G+r` call), **V5 fails** (966 and 996 calls at `depth_max`), **V6 fails** (Z2's call `node_limited` at depth 20), **V7 holds**, **V8 fails** (801 and 830 calls lose convergence, all but 3 to (b)'s slow leaves at $r \approx 1/2$; the note's §5 stop, scored on by the user's ruling). References (QAWO and FCC, two resolutions; tool fixed twice, `ff3e8394`, `b5626ecb`): **V3 holds as written** (66 of 90, no violation) and fails on z12 alone under the broader readings (a stationary-point row, converged at 1,681× its error); **V4 holds** (at most 0.00121); sample 3 now 0.037 (06h 1.241); V8's 12 sampled lost calls within their error on 11. Mac Studio review: ten checks pass. Opened `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` and `[06g-g-plus-r-rows-move-past-both-errors]`; narrowed six. Rulings: Decisions, **06g Part B** | `3ae6f3a`; the tool fixes `ff3e8394`, `b5626ecb`; records in the records commit | [log](logs/06g-leaf-values-and-node-sum.md) |
| 06h | [The Bessel group phase's rounding](06h-group-phase-rounding.md) | `[06f-theta-abserr-omits-the-product-rounding]`, from 06f's F4: the rounding of $\hat K\hat x$ and of $K$ removed by carrying them exactly in `sin_cos`'s small angle; the rounding of the abscissa ${\rm fl}(e^u)$ and the group's own evaluation declared in `theta_abserr`. R21/R22; 06e's census re-run and 06f's M2 phase measurement repeated at the code commit, scored H0–H4; the census becomes 06g's "before" | code on the laptop; R21, R22, the census and the phase measurement on the Mac Studio | Opus | ✍️ 2026-10-31, on the user's decisions after 06f (Decisions, **06f results**) | ✅ 2026-11-01, H4 failing on one call; closes its header issue. **Code** (§1–§3) `7172a8f` and `ac1c6f4`, dispatched 2026-10-31 at `2c325f5` (06e's code), reviewed by the orchestrator (nine checks) and pushed: `sin_cos`'s small angle carries $p_{\rm lo} = \hat K\hat x - {\rm fl}(\hat K\hat x)$ (TwoProduct: `math.fma` on scalars, Dekker on arrays, bit-identical) and $K_{\rm lo}\hat x$ (`K_lo` by fsum); `theta_abserr` = constituents + $\varepsilon_{\exp}[(|\hat K|+|K_{\rm lo}|)\hat x + 2\sum|r'_i|]$ + $\phi_{\rm eval}$ ($\gamma_5$ small sum, $u|C_{\rm red}|$, $2u|K_{\rm lo}|\hat x$, $2u\sum|r'_i|$, angle addition $12u$, atan2 $8u$), its sums left to right (Python's `sum()` compensates scalars only). **$\varepsilon_{\exp} = 2.23\times10^{-16}$, measured** ($2\times$ the worst $1.1146\times10^{-16}$ on $2\times10^6$ seeded points; scalar and array paths bit-identical); sin/cos measured faithful, not correctly rounded (0.85 ulp). `test_group_phase_rounding` (8 tests, ten cells incl. 06f's two calls, reproduced bit for bit): 06h's worst error at most 0.499 of its declaration on every cell, the parent's up to $4.4\times10^{10}$× (06f #19: 277× at the exact $e^u$). Breakages (i)–(iii) caught by tests 1, 3 and 6. 20 seeded LiouvilleGreen draws: all pass under both; no Levin call's convergence changed (3,830 converged under both), none at depth 20; one near-singular case honest → dishonest, three the other way. One existing assertion changed (the definition test); the two product-floor bounds left as written in `7172a8f` (they measure the raw `theta`, deviation 10); then, on the user's ruling (*"That recommendation sounds OK. Let's do that."*), a follow-up commit keeps them as checks on the raw single-double phase and adds `theta_mod_2pi` ≤ `theta_abserr` at every point (06h worst 0.4113 and 0.4135 on the generic cases, parent $2.41\times10^9$ and $2.58\times10^6$), and replaces the bounded-angle test's generic new ≤ old by a declared (sin, cos) bound (06h 0.3147, parent $1.45\times10^9$). LiouvilleGreen 148 → 156 (+8, the new module), the other six roots equal. Opened `[06h-platform-sin-cos-are-not-correctly-rounded]` and `[06h-builtin-sum-is-compensated-on-scalars]`. **§4 and §5 on the Mac Studio, 2026-11-01, from worktrees** (`2c325f5`, `c1ec3b2`): R21 `levin-phase-floor-06h-r21-parent-20261101T001852` and R22 `levin-phase-floor-06h-r22-groupphase-20261101T002423`, both `done`, `1b332ffa…`; the seven value tables outside `QuadSourceIntegral` identical; `total` bit-identical in all 864 rows, 06h reaching only the analytic oracle; **H0 holds**, on `total` and on the oracle (worst $2.5\times10^{-5}$); readers exit 0; lock released. $\varepsilon_{\exp}$ on the Mac Studio equal to the laptop's. Census `levin-phase-floor-06h-census-20261101T005037`, 18,560/18,560: **Gate H holds; H3 holds** on `total` and on the oracle; **H4 fails** on `g-1e-8-3-1072` #13, the declared term tripping 06b's premise at the root (`[07-roundoff-exit-assumes-bisection-cannot-help]`); unit wall ×0.97–0.98, analytic-block regions ×0.87–0.88. Phase measurement `levin-phase-floor-06h-phase-20261101T033514` on 06f's 20 calls at the exact $e^u$: **H1 holds** (21,177 points, worst 0.4933; the parent 561 violations, worst 376.5), **H2 holds** (27 leaves, worst 0.268; the parent 41.6). Mac Studio review: ten checks pass. Rulings: Decisions, **06h Part B lands** | `7172a8f`, `ac1c6f4`; records in the records commit | [log](logs/06h-group-phase-rounding.md) |
| 06i | [Filon references for Z3's calls](06i-filon-references.md) | 06e's Z3, whose Gauss–Legendre references dropped 7 of 13 calls on their own scatter: Filon-type references (QAWO, and Filon–Clenshaw–Curtis in `mpmath`), Route A for the analytic blocks in $\eta$ with $\omega = K$ exact, Route B for the cosmological groups in the phase itself; R0 the method check, R1 Filon reproduces Gauss–Legendre where it resolved, R2 Filon resolves the dropped samples, R3 Z3 re-scored, R4 cost; the references kept for 06g's census | laptop, no Ray, no store, no code; inputs copied from the Mac Studio | Opus | ✍️ 2026-11-01, on the user's word (Decisions, **Z3 references**) | ✅ 2026-11-01, a measurement on the laptop; closes nothing, narrows `[05a-t-phase-abscissa-rounding-remains]`. One Opus agent from `d7cb6d3`; Z3's 13 inputs copied from the Mac Studio, the integrand loaded at `6d81fad`. 52 readings, 13 samples × QAWO and an `mpmath` Filon–Clenshaw–Curtis rule × 2 resolutions, none over 4 min (Gauss–Legendre: 40 s to 4 h per resolution). **R0** fails as written, the integrand cell badly posed (Decisions, **06i rulings**): closed forms met by both implementations, worst 0.087 of tolerance. **R1 holds** on both routes (Route A: 8, 9; Route B: 2, 3, 14, 15). **R2 holds**: all 7 samples Gauss–Legendre dropped now count. **R3 fails on sample 3 alone**, 1.241 (06c 1.193), Levin's own error, the jitter under $10^{-4}$ of the excess; samples 1, 13 and 25, which Gauss–Legendre put near 10×, are honest at 0.33, 0.084 and 0.029. **R4 holds**. Five all-order-½ calls match a closed form in Ci to within each reading's own scatter. Samples 2/14, 8, 9, 10, 23 and 27 sit at 0.976–0.99998 under 06e: 06g's prediction. The orchestrator's review passed: R0 re-checked against its own antiderivative, sample 8's closed form re-derived from the captured inputs, determinism, R1–R4 re-scored | records in the records commit | [log](logs/06i-filon-references.md) |
| 06j | [Where 06g's slow leaves come from, and which code is right on V2's rows](06j-slow-leaves-and-v2-rows.md) | `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` (Part S): the slow leaves at $r \approx 1/2$ placed against the integrand's representation seams, followed below depth 20, perturbed at rounding level and split at the seam, to tell a jump from noise. `[06g-g-plus-r-rows-move-past-both-errors]` (Part W): V2's `G+r` calls and 12 more of the call-level set referenced by QAWO and FCC, each code scored against them | Mac Studio, reads A3 v2's scratch copy and 06g's census, no Ray, no code | Opus | ✍️ 2026-11-03, on the user's decisions (Decisions, **06j**); dispatched in another session on the user's word | ✅ 2026-11-03 on the Mac Studio, from the worktree `SecondaryGWKit-lpf06j-dfa19d9` at `dfa19d98` (code 06g's, tool `b5626ecb`'s), Ray-free, no lock, no store; run 1 `levin-phase-floor-06j-run1-20261103T091504` (76/76, 11 min) and readings `levin-phase-floor-06j-readings-20261103T093537` (68/68, 2 h 38 min, none stopped). **J0 holds** with no replacement (46 captures and replays bit for bit; the tool's re-read bit-identical; determinism). **S1–S4 fail:** 1 of 142 sampled slow leaves holds a seam (null 0.12 %), and $\Delta_1$ is below 10× the rounding scatter on all 142 (median ratio 0.039). The slow leaves are rounding (N), not seams (J): on 75, $\Delta_1 = |E_P - (E_L + E_R)|$ to 0.6 %, which the noise clause compares with $\phi_P$ alone; on 67, the integrand's input sensitivity at the nodes. **W1–W4 hold:** on all 22 W calls the four readings agree; 06g is within its error (worst 0.071) and 06h outside (2.4–20.3), each 06h error carried by one leaf it trusted at $0.26 \le r \le 0.67$, $\Delta_1/\phi_P$ 5.8–$1.2\times10^7$, that rule (b) refines. Mac Studio review: checks 1–6 pass, check 7 stopped on three record findings, accepted by the user (deviations 21–23). Closed `[06g-g-plus-r-rows-move-past-both-errors]`; narrowed `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]` and `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`. Rulings: Decisions, **06j results** | records in the records commit | [log](logs/06j-slow-leaves-and-v2-rows.md) |
| 06k | [Three ways to stop refining the slow leaves](06k-slow-leaf-trust-routes.md) | `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`: three remedies, each a scratch variant of `_adaptive_levin` loaded in place of the tree's module. Route 1: the noise clause compares $\Delta_1$ with $\phi_P + \phi_L + \phi_R$. Route 2: $\Delta_1$, $\Delta_2$, $r$ from values corrected by $-E$. Route 3: untrusted leaves whose declarations sum to at most $10^{-3}$ of the request are left. Gate K0 (an identity variant bit-identical to 06g's census; each route identical where it never fires); Part L on 06j's 142 slow leaves and 06h's 17 carrying leaves, with the LiouvilleGreen draws; a census run per route against 06g's census and the existing references; scored L1, L2, C1, C2, H1, S1, K1 | Mac Studio, reads A3 v2's scratch copy and 06g's census, no Ray, no change to the tree | Opus | ✍️ 2026-11-04, on the user's decisions (Decisions, **06k**); dispatched on the user's word | ✅ 2026-11-05 on the Mac Studio, from the worktree `SecondaryGWKit-lpf06k-8937060` at `89370609` (code 06g's), Ray-free, no lock, no store; runs `levin-phase-floor-06k-k0partL-20261104T091640`, `-lgdraws-20261104T095904`, `-route2lit-20261104T101930`, and four censuses, each 18,560/18,560: route 1 (16,758 s), route 2 (13,621 s), route 2 literal (13,968 s, added on the user's ruling at planned stop 1) and route 3 (7,626 s), against 06g's 20,361 s. **Gate K0 holds** (the identity variant and the tree bit for bit on 100 units; each route equal wherever it never fires). **No route passes as a candidate remedy.** Route 1 ($\nu_1 = \phi_P + \phi_L + \phi_R$): L1, L2, C1, H1 and S1 hold; C2 fails (7 calls `node_limited` at `1e-8`) and K1 fails (its yardstick passes leaves up to $\Delta_1/\phi_P = 1.1\times10^4$); unit wall 0.78. Route 2 and route 2 literal ($-E$-corrected values): L1, C1 and H1 hold; L2 (40.1 %), C2 (5; 53), S1 (10 calls in 5 rows, worst 1.323) and K1 fail; 0.60 and 0.62. Route 3 ($D \le 10^{-3}$ of the request left): L2 and C1 hold; L1 (c01), C2 (1), H1 (c01 3.935, r56 1.492) and S1 (46 calls in 22 rows, worst 1.645) fail; 0.30. V1's 12 references unscored on the user's ruling (they are R24 calls, the prompt's error). Mac Studio review: all seven checks pass; two record observations are deviations 29 and 30. Narrowed `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`; opened none. Rulings: Decisions, **06k results** | records in the records commit | [log](logs/06k-slow-leaf-trust-routes.md) |
| 06l | [The trust yardstick with the halves' node errors signed](06l-signed-trust-yardstick.md) | `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`: route B, a scratch variant of `_adaptive_levin` loaded in place of the tree's module. The noise clause compares $\Delta_1$ with $\nu_B = \phi_P + \sum_{\rm Levin\ halves}\phi_h + \sum_{\rm CC\ halves}\phi^{-}_h + |\sum_{\rm CC\ halves} E_h|$, a Clenshaw–Curtis half contributing nothing to a Levin parent's test. Gate K0 on 06k's 100 units; Part L on 06j's 142 slow leaves, 06h's 17 carrying leaves and 06g's trusted leaves, with Gate L3 (B's trust inside route 1's) and the LiouvilleGreen draws; one census against 06g's census, route 1's census and the 124 matched references; scored L1, L2, C1, C2, H1, S1, K1 | Mac Studio, reads A3 v2's scratch copy, 06g's census and route 1's, no Ray, no change to the tree | Opus | ✍️ 2026-11-05, on the user's decisions (Decisions, **06l**); dispatched on the user's word | ✅ 2026-11-05 on the Mac Studio, from the worktree `SecondaryGWKit-lpf06l-af4c4dc` at `af4c4dc1` (code 06g's), Ray-free, no lock, no store; runs `levin-phase-floor-06l-k0partL-20261105T091942` (`failed`: its capture check refused 46 equal captures on one harness hash, log deviation 11), `-partL-20261105T095407` (48/48) and the census `-census-routeB-20261105T100126` (18,560/18,560, 18,340 s against 06g's 20,361 s and route 1's 16,758 s). **Gates K0 and L3 hold** (the identity variant bit for bit on 100 units, B equal wherever it never fires; $\nu_B \le \nu_1$ and B's trust inside route 1's on all 2,046 leaves). **B does not pass as a candidate remedy, on L2 alone:** L1, C1 (93.5 %, 93.1 %), C2 (4, all `node_limited`), H1 (worst v03 1.182), S1 (0) and K1 (Levin-parent firings at most $\Delta_1/\phi_P = 2.85$) hold; L2 fails, 63 of 75, the same 63 route 1 trusts, so the prediction was wrong as written (the orchestrator's error). Against route 1: 72/76 calls at `depth_max` (route 1 14/16), regions 0.84 of 06g's (0.78); route 1 converges 91 calls B does not, of which A keeps at most 77. Mac Studio review: all seven checks pass; one record observation is deviation 22. Narrowed `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`; opened none. Rulings: Decisions, **06l results** | records in the records commit | [log](logs/06l-signed-trust-yardstick.md) |
| 06m | [The signed trust yardstick in the driver](06m-signed-yardstick-in-the-driver.md) | `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`: route B in `_check_leaf`, the noise clause comparing $\Delta_1$ with $\nu_B$ from a new pure function `_trust_noise_yardstick`, in 06l's arithmetic and order; nothing else changes. Tests against 06l's committed variant bit for bit, the yardstick's four cases, three leaf cases and the LiouvilleGreen draws; R25 (parent) and R26 (code) with R1 and R25 against R24; 06l's census re-run at the code, Gates M0 (K0's 100 units) and M (all 18,560) bit-identical to route B's census; the flag's cost tabulated | Part A on the laptop; Part B on the Mac Studio, rehearsals under the lock, the census Ray-free on A3 v2's scratch copy | Opus | ✍️ 2026-11-06, on the user's decisions (Decisions, **06m**) | ✅ 2026-11-06. **Code** (§1–§3) `48cf87c0`, dispatched at `5ff8a5e`, reviewed by the orchestrator (nine checks) and pushed (Decisions, **06m Part A lands**). **Part B** on the Mac Studio the same day, from the worktrees `SecondaryGWKit-lpf06m-5ff8a5e` (R25) and `SecondaryGWKit-lpf06m-38f6a82` (`38f6a828`, the note's §B.1: R26, K0, the census), through an orchestrator session there with three planned stops: R25 `levin-phase-floor-06m-r25-parent-20261106T092420` and R26 `-r26-signedyardstick-20261106T093937`, both `1b332ffa…`; **R25 equals R24 in every value**; outside `QuadSourceIntegral` R26 equals R25; inside it 48 rows converge that did not (797 → 845), none is lost, rows at depth 20 fall 76 → 23 and regions 134,011 → 114,826. **R1 holds** (0 of 864 on `total`, largest 4.93e-6; 0 on the oracle, 6.68e-8). **Gate M0 holds** (`-k0-20261106T101118`, 100 of 100 units, 2,110 calls). **Gate M holds**: the census `-census-20261106T102153` (checkpoint `ea5bc3ab…`, 18,465 s) equals route B's on all 18,560 units and 289,482 calls, so 06l's verdicts are the code's (L1, C1, C2, H1, S1, K1 hold; L2 fails as scored); it replaces 06g's census as 07's "before". Flag cost outside the 720: 114 unconverged group calls in 84 units (06g 1,632 in 946), 104 within their request, 10 `node_limited` at most 1.048× over, largest share 4.73 %. Group-call regions 0.838 of 06g's. Each gate re-scored by the Mac Studio orchestrator's own readers; on the laptop R1 and the flag table re-scored exactly from the copied records. Deviations: 8 (rehearsal) and 15 (census), all classified and accepted. Closed `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`; opened `[06m-calls-flagged-unconverged-within-their-request]`, assigned to 08 (Decisions, **06m results**). Part A in detail: `_trust_noise_yardstick` (pure, module level) returns $\nu_B$ in 06l's arithmetic and order; `_check_leaf` trusts iff $r < 1/4$, or $r < 1$ and $\Delta_1 \le \nu_B$; nothing else in the driver changes (comments on the trust test brought up to date, two beyond §1's three, deviation 1). **The commit is 06l's variant bit for bit**: test 2 on nine cells (every result key but `elapsed`, every returned region's fields; the variant fires 43 times on Clenshaw–Curtis parents and 3 on Levin parents, on two constructed noise-level families, `noisy` and `far`, no stand-in), and the 20 LiouvilleGreen draws in three modes, all 4,320 Levin calls and 80 units equal to the variant (122 calls fire, as in 06l), no convergence or honesty change against the parent, none at `depth_max`. Tests 1–5 (`test_levin_trust_yardstick`, 9 tests): the yardstick's cases bit for bit with an order-sensitive case; a leaf trusted on cancelling node errors ($|E_L + E_R|/(|E_L| + |E_R|) = 0.060$, untrusted and refined at the parent); a Levin parent's Clenshaw–Curtis halves kept out ($\nu_B = \phi_P$ where $\nu_1$ would trust); a Levin-over-Levin leaf at $\Delta_1/\nu_B = 1.43\times10^3$ untrusted under both. Breakages (i)–(v) caught (under (v) test 2 still passes, recorded). No existing assertion changed; AdaptiveLevin 82 → 91, the other six roots equal. The agent opened no issue; on the user's word the orchestrator opened its observations 1 and 3 as `[06m-levin-floor-misses-node-rounding-far-from-the-origin]` and `[06m-leaf-values-test-restates-06g-trust-rule]`, the second fixed in a follow-up commit. Deviation 9: `git stash list` run once, read-only | code `48cf87c0`; records in the records commit | [log](logs/06m-signed-yardstick-in-the-driver.md) |
| 07 | [The stationary-point guard](07-stationary-point-guard.md) | G2's Q4 (i) and (ii): `[06-levin-accepts-a-region-across-a-stationary-point]`, fixed generically in the Levin integrator's generic code (`_adaptive_levin`), with the basis supplying its phases and their closed-form rates through two new interface methods; `adaptive_levin_sincos` stays a facade. Stationary points and nearly coalescing minima (Airy parameter $\lambda < \Lambda_c$) located in advance; a window of phase half-width $\Phi_w$ round each, integrated in nested Clenshaw–Curtis pieces of at most $2\pi$; the rest to Levin as now; a nodal sign-change guard as the safety net; the round-off-limited exit barred there. $\Phi_w$ and $\Lambda_c$ measured by fixed rules at a planned stop (§2), shown to the user before the tests. R15/R16; 06a's census re-run, scored V1–V5 | code on the laptop; R27, R28, R29, the census and V4's references on the Mac Studio | Opus | ✍️ 2026-10-27, (α)–(γ) and (ii) settled by the user in writing it; amended 2026-10-28 (its §9): 06b first, §2's reference and $\omega$ settled, §6 against 06b's census; then (§9 point 6) 06c first, rehearsals R19/R20, §6 against 06c's census; **rewritten 2026-11-07** for the driver after 06m, with its orchestrator note (Decisions, **07 rewritten**); the first text, with its §9, is `50277f3e`'s | ✅ 2026-11-10. **Part B** on the Mac Studio, 2026-11-08 to 2026-11-10, through an orchestrator session there, from the worktrees `SecondaryGWKit-lpf07-91472db` (R27, and V0's K0 run at the parent), `-7460035` (R28) and `-e182bc7` (`e182bc7a`, the note's §B.7: R29, the census and V4's references), with planned stops 1, 1′, 2, 3 and 4: R27 `levin-phase-floor-07-r27-parent-20261108T000634`, R28 `-r28-guard-20261108T001916` and R29 `-r29-guard-rule-a-20261108T123429`, all `1b332ffa…`. **S0 holds** (R27 equals R26 in every value); **S1 holds** (12 of 12 honest, worst 0.218) and **S2 holds** (0.020 and 0.263; R27 $5.6\times10^5$ and $4.1\times10^4$), on R28 and on R29. R29 against R27: 692 untouched rows bit-identical, 172 tabulated, 17 rows gain convergence and none loses; summed regions 114,460 (R27 114,826, R28 227,883). R29 against R28: 86 of the 90 changed records equal R27's; 4 analytic `2pt5` J4/Y4 blocks are guarded instead (O9's case), all three stores honest on them (at most $6.2\times10^{-4}$), ruled findings (Decisions, **07 stop 1′**). **V0–V3 hold:** the census `-census-20261108T171137` (checkpoint `03dfe786…`, 18,560 of 18,560, 22,708 s against 06m's 18,465 s, none over budget) equals 06m's on all 284,514 calls that locate and guard nothing and on the 16,104 units made only of them; no returned Levin leaf holds a sign change (182,066 calls scanned); the location agrees with the scan (0 violations of 170,582). **V4 fails:** 28 of 33 honest (z00 and z12 0.718, Z3's seven at most 0.0021, 19 of the 24); v08, v09, v12, v17 and v22 at 2.21–3.16× $\text{abserr}_g$, each converged with its window stopped by `iroff1` while leaves still fell (06m 497–30,400× on them; 06m honest on 17 of the 33). References `-references-20261109T005328`, 74 readings in about 25.6 h, on the user's subset (Decisions, **07 Part B stops 2–4**). **V5 fails as written:** 23 `G+q+r` calls hold 2–54 leaves at depth 20; its premise was stale, the orchestrator's error (Decisions, **G2 L2, reopened**). Rows at depth 20: 77 and 83 against 06m's 192 and 213. The cross-check (the user's request): $r_g \le 1$ in 2,482 of 2,484 pairs; 843 calls disagree with 06m beyond $\max$(abserr), (a) 31, (c) undecided 786, (e) 26. The Mac Studio review passed all nine checks; on the laptop S1, V4 (v00, v08, z12) and two rehearsal rows were re-checked exactly. Deviations: 15 and 9 (rehearsal) and 40 (census), all classified and accepted. Closed `[06-levin-accepts-a-region-across-a-stationary-point]`; opened `[07-iroff1-window-stop-can-leave-a-call-dishonest]` and narrowed `[07-c2-gate-threshold-was-never-measured]`, both assigned to 07a (Decisions, **07 results**). Before Part B: **Code** (§1–§4, Part A) committed on the laptop 2026-11-07, dispatched at `bd21bf23`, resumed at `91472dbe` after the §2 stop (Decisions, **07 §2 stop**); reviewed in eleven checks by the orchestrator and pushed on the user's word (Decisions, **07 Part A lands**), Part B's dispatch addendum the note's §B.5. **Part B started 2026-11-08** at `74600350` on the Mac Studio: R27 and R28 both `1b332ffa…`, S0, S1 and S2 hold; **held before the census** at stop 1 on the zero-rate case (`[07-location-on-an-identically-zero-rate]`), and **amended** (prompt §10, Rule A; Decisions, **07 Part B stop 1**): a second code commit on the laptop, then R29 and the census (the note's §B.6). **Amendment §10's code committed 2026-11-08 on the laptop as `adffa21b`, reviewed by the orchestrator in five checks and pushed on the user's word (Decisions, **07 amendment lands**); Part B resumed from the note's §B.7:** Rule A (a phase whose total variation on the scan is below `SIX_PI` is not located; new result key `location_skipped_phases`; for a multi-phase basis the guard tests a skipped phase for a sign change); test 13 (a)–(d), breakages (x) and (xi) caught; §2 re-run on the amended code, no call skipping a phase and every call bit-identical to run 2, the rungs unmoved; AdaptiveLevin 103 → 107, the other six roots equal; `[07-location-on-an-identically-zero-rate]` closed. The location (4,097-point scan, roots and Airy minima), windows of phase half-width $\Phi_w$ cut into Clenshaw–Curtis pieces of at most $2\pi$, the nodal guard and the barred floor-limited exit, and §1.3: QUADPACK's `iroff1` counted per window, a window stopped at six counted bisections, its leaves floor-limited. §2 re-run in full at rtol $10^{-9}$: **$\Phi_w = 2\pi$, $\Lambda_c = 4$**; all 14 real calls honest and converged, z12 at 0.718 of its error (parent 1,681); no LiouvilleGreen draw fails, 3,897 of 3,897 calls that locate nothing bit-identical to the parent. Finding, not a stop: eight of the 14 calls have a window stopped while leaves were still falling, all honest. Tests: `test_levin_stationary` (12) and test 11 (`test_quadsource_levin_guard_counts`); one assertion changed, the yardstick test's key set (no number changed); breakages (i)–(ix) caught. AdaptiveLevin 91 → 103, ComputeTargets 780 → 781, the other five roots equal. Opened `[07-cc-fallback-ignores-a-reversed-span]` and `[07-cc-node-term-takes-one-phase-per-node]`. Before: ⏸ Part A stopped before §2 on 2026-10-27; §1 set aside until 06b landed, rebased onto it, and §2 run on 2026-10-28: it stopped again, no rung of $\Phi_w$ qualifying (Decisions, **07 §2 stop**); rebased onto 06c on 2026-10-29 and stopped a third time before §2 could run: window leaves, never floor-limited, carry the Levin floor that grows at the stationary point, and the depth-18 log divided by zero (Decisions, **07 third stop**); paused until 06d landed (`3d70db9`, 2026-10-29), then resumed on 06d's code to re-run §2 (§9 point 7); stopped a fourth time on 2026-10-29: §2 cannot complete, window leaves and flat-residual Levin leaves chased to depth 20, and a LiouvilleGreen call that does not finish (Decisions, **07 fourth stop**); set aside a fourth time on 2026-10-30 (`stash@{0}`, `var/levin-phase-floor-07/wip/`) until 06e lands, then rebased onto it with QUADPACK's rule for window leaves (§9 point 8); **to be dispatched afresh on the rewritten text** (2026-11-07): §1 rebuilt on the current driver, the four stashes and `var/levin-phase-floor-07/wip/` kept as read-only references, their records copied into `docs/levin-phase-floor/07/earlier-attempts/` | code `ad732887`, amendment `adffa21b`; records in the records commit | [log](logs/07-stationary-point-guard.md) |
| 07a | [The window's early stop and the phase variation](07a-window-stop-and-phase-variation.md) | `[07-iroff1-window-stop-can-leave-a-call-dishonest]`: a window stopped by §1.3's `iroff1` while its leaves still fall, the fix chosen at a planned stop after replays of V4's 25 captures, the cross-check's two pairs and the 396 class-(c) captures at variants of the stop; and O9 of `[07-c2-gate-threshold-was-never-measured]`: a phase located unless its rate is identically zero, the C2 gate and the LU choice on $|\theta(b) - \theta(a)|$ where $\theta$ is monotone, the node-partition sum where not (Decisions, **07 results**, **07a**). R30 against R29; 07's census re-run, scored W0–W6, which becomes 08's "before" | measurement on the Mac Studio; code on the laptop; R30 and the census on the Mac Studio | Opus | ✍️ 2026-11-10, with its orchestrator note; §9 amended 2026-11-12 at Part A's stop; §10 amended 2026-11-12 at Part B's stop | ✅ 2026-11-13. **Part C** on the Mac Studio, 2026-11-12, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07a-4bf50d3` at `4bf50d34` (code `1ec734d7`), with planned stops 1, 2 and 3 and a fourth at scoring on W5's wording (Decisions, **07a Part C**). **R30** `levin-phase-floor-07a-r30-07a-20261112T113806`, `1b332ffa…`: S0′, S1 (12 of 12, worst 0.218), S2 (0.020, 0.263), S3 (0 violations) and S4 (R29's four guarded blocks each locate and guard nothing, honest at 4.4e-5 to 6.2e-4) hold; outside `QuadSourceIntegral` 360,462 rows identical; 380 of 864 QSI rows moved, the largest 0.047 of R29's abserr, no `total_converged` change; 49 records moved in abserr alone, each through one auxiliary trust-check solve's route or LU change. **The census** `levin-phase-floor-07a-census-20261112T132744` (checkpoint `461df2ec…`, 18,560 of 18,560, 23,284 s against 07's 22,708 s, none over budget), the "before" of 08: **W0–W3 hold**; W1 on the user's readings (258,824 untouched calls equal 07's in their outputs); **W5 holds** on gated solves (18,236 forced solves take the node-partition sum, descriptive); **W4 and W6 fail as predicted** (v08 3.16, v09 2.21, v12 3.08, v17 2.38, v22 2.53; `3-14501` 1.385, `3-35006` 1.084); **W7 fails, not predicted**: 25 lone-`G` minima-window calls at `1e-8`, whose window stopped at 07 and no longer stops, move by 0.0066–0.145 of abserr, `converged` unchanged. No `converged` flag changes anywhere; 10,014 C2 decisions change, all to Clenshaw–Curtis, and 14,545 LU decisions, all to least squares. References on the user's word: `1-34599`, dishonest at 07 (4.03×), honest at 07a (0.020, 0.015) after an own route change; `3-678` honest at 0.491 of an abserr 11× smaller. The Mac Studio review passed every §C.2 check; on the laptop the copy (781 + 15 files) was checked by SHA-256 and W4, S1 and two rehearsal rows re-checked exactly. Deviations 21 (rehearsal) and 29 (census), all classified and accepted. Narrowed `[07-iroff1-window-stop-can-leave-a-call-dishonest]` (to W7's 25) and `[07-c2-gate-threshold-was-never-measured]` (O9 removed); opened `[07a-trust-check-auxiliary-route-moves-the-declared-error]`. Before: Part A done 2026-11-12 (Decisions, **07a Part A**). **Part B, the code, committed 2026-11-12 on the laptop as `1ec734d7`, reviewed by the orchestrator in §B.3's eight checks and pushed on the user's word (Decisions, **07a Part B lands**): dispatched at `a9f6abc3` (07's code), stopped before its commit on LiouvilleGreen's `test_the_raw_phase_is_never_evaluated` and resumed on §10 at `dadd63a0` (Decisions, **07a Part B stop**). §1.1: a phase located unless its rate is zero at every finite scan sample (`location_skipped_phases` entry `{"phase", "reason": "zero_rate"}`); $V$ from the raw phase ($|\theta(b)-\theta(a)|$ where $\theta'$ has no strict sign change on the nodes, the node-partition sum where it has) for the gate, the LU choice and `phase_span`. §1.2: Part A's variant (d), `dqage`'s count (the skip on dqk21's resasc, raw estimates, the value test at $\min(10^{-5},{\rm rtol})$), bit-identical to Part A's reference on eight window problems. §10: the LiouvilleGreen test rewritten as `test_the_raw_phase_enters_no_value_or_error` ($\theta + C$, $C = 10^6 + 0.5$: value, abserr and every region's route and LU choice unchanged), two LiouvilleGreen docstrings corrected (AST unchanged). Tests: `test_levin_phase_variation.py` (tests 1–4, 7, 8), test 13 rewritten (test 5 its (b)), test 14 (a), (b), (d) and 14 (c) in 10 (b); three existing assertions changed (13 (a), (b), (d)); breakages (i)–(x) caught. AdaptiveLevin 107 → 116, the other six roots equal (LiouvilleGreen 156, one test renamed). LiouvilleGreen draws: no new failure; 2,973 of 2,973 calls with no window and no changed region bit-identical; 434 regions change route, all to Clenshaw–Curtis, 771 their LU choice; 3 calls converged → unconverged at $6\pi$ (on `[07-c2-gate-threshold-was-never-measured]`). Part C was dispatched from the orchestrator note's §C.5 | code `1ec734d7`; records in the records commit | [log](logs/07a-window-stop-and-phase-variation.md) |
| 07b | [The Levin leaf beside a window, and how honest the census is](07b-levin-leaf-beside-a-window.md) | `[07a-levin-leaf-beside-a-window-understates-its-error]`: why a trusted Levin leaf touching a window understates (a common error, a pre-asymptotic ratio, or the inputs), measured on V4's five and controls with references on each leaf, its halves and quarters; candidate fixes scored as variants; the fix chosen at a planned stop. With it, `[06b-moved-calls-declare-less-than-their-error]` re-scored and tested for the same mechanism, and references taken once (R1: 30 class-(c) rows; R2: 30 calls at random from the whole census; R3: targeted calls for W7, auxiliary routes, own route changes and the two pairs). R31 against R30; 07a's census re-run, scored U0–U7, which becomes 08's "before" (Decisions, **07b**) | measurement on the Mac Studio; code on the laptop; R31 and the census on the Mac Studio | Opus | ✍️ 2026-11-13, with its orchestrator note; §2.7 (the extension of Part A) 2026-11-15; §1, §3 and §9 (the fix, variant (h)) 2026-11-16; §10 2026-11-16 at Part B's stop | ✅ 2026-11-18. **Part C** on the Mac Studio, 2026-11-16 to 2026-11-18, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07b-0a103b5` at `0a103b5a` (code `5e19c4b6`), with planned stops 1, 2 and 3 (Decisions, **07b Part C**). **R31** `levin-phase-floor-07b-r31-07b-20261116T191849`, `1b332ffa…`: S0′, S1 (12 of 12, worst 0.067), S2 (0.0202, 0.111), S3 (0 violations, largest 0.128) and S4 hold; outside `QuadSourceIntegral` 360,462 rows identical; 569 of 864 QSI rows moved, the largest 0.278 of R30's abserr; one record unconverged (2 → 143 regions); the seven group records past both errors referenced, R30 understating in all seven (2.91–59.3), R31 honest (0.0014–0.298). **The census** `levin-phase-floor-07b-census-20261117T010200` (checkpoint `396784bc…`, 18,560 of 18,560, 45,016 s against 07a's 23,284 s, none over budget), 08's "before": **U0–U8 hold**; U1 on 60,160 untouched calls (20.8 %); U4 on 190 referenced calls, none converged and dishonest (V4's five at 0.0011–0.044; R2-28 unconverged at 1.107, as predicted); U6 24 of 24 honest; U7 $r_g \le 1$ on all 2,484 pairs; U8 187 of 187. The rules act in 229,322 calls (range 782,001 refusals, edge 868 in 674 `G+q+r` calls); 198 group calls newly unconverged and 5 newly converged; regions 2.08×. The Mac Studio review passed every §C.2 check; on the laptop the copy (763 + 20 files) was checked by SHA-256 and U4, U6 and two rehearsal rows re-checked. Deviations 26 (rehearsal) and 23 (census), all classified and accepted. Closed `[07a-levin-leaf-beside-a-window-understates-its-error]`, `[06b-moved-calls-declare-less-than-their-error]`, `[07-iroff1-window-stop-can-leave-a-call-dishonest]` and `[07a-trust-check-auxiliary-route-moves-the-declared-error]`; narrowed the chase and assigned it to 07c; opened `[07b-large-raw-phase-calls-can-be-marginally-dishonest]`. Before: ⏸ **Part A** stopped at §2.6 on 2026-11-14 on the Mac Studio, in `SecondaryGWKit-lpf07b-436ed5d` at `436ed5d4`; only (f) qualifies; the extension §2.7 chosen (Decisions, **07b Part A stop**). **The extension** stopped on 2026-11-16; the fix is variant (h), §1, §3 and §9 written, Part A's records in `docs/levin-phase-floor/07b/measurement/` (Decisions, **07b extension stop**). **Part B** dispatched at `c768c4ad`, stopped before its commit on a LiouvilleGreen test's premise; §10 written (Decisions, **07b Part B stop**). **Part B, the code, committed 2026-11-16 on the laptop as `5e19c4b6`, reviewed by the orchestrator and pushed on the user's word (Decisions, **07b Part B lands**)**, resumed on §10 at `7b82a0cd`: §1.1–§1.5 in `AdaptiveLevin/levin_quadrature.py` (`_leaf_rate_rule`, `_LEVIN_EDGE_RATE_RATIO_MAX = 2.0`, `_LEVIN_LEAF_RATE_RANGE_MAX = 10.0`, `converged` unchanged, `num_edge_rule_refusals` and `num_range_rule_refusals`), equal to (h) bit for bit on 22 test calls and 4,320 LiouvilleGreen draw calls. Tests: `test_levin_rate_rules.py`, 13 ((a) eight; (b) the edge mechanism and (c) the range mechanism, converged and dishonest at the parent at 7.62 and 102.8 times their abserr, honest and converged at the commit; (d); (e) two); breakages (i)–(vi) caught, (ii) also by the LiouvilleGreen test. Existing assertions changed where the range rule acts: `test_levin_trust_yardstick` test 2 and `test_levin_leaf_values` test 1 (si_1000_exp, 6 refusals), `test_levin_roundoff_exit` test 1 (9 refusals, 9 floor-limited leaves); under §10, `test_three_bessel`'s tenfold improvement restated as a stall (spread 1.04); none converged → unconverged. AdaptiveLevin 116 → 129, the other six roots equal to their baselines. LiouvilleGreen draws: no new failure; 509 of 509 untouched calls bit-identical; the range rule acts in 3,811 calls (no edge refusal), no `converged` change, regions 1.92×. Part C was dispatched from the orchestrator note's §C.5 | code `5e19c4b6`; records in the records commit | [log](logs/07b-levin-leaf-beside-a-window.md) |
| 07c | [The chase below a refused leaf, and the Clenshaw–Curtis estimate](07c-chase-below-a-refused-leaf.md) | `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`: below a leaf 07b's rate rules refuse, noise-level trust checks bisect to the depth cap (198 census calls newly unconverged, 103 integrands); the chase measured at census scale and a stop that reaches the leaves made after it scored as variants; with it `[06d-cc-nested-estimate-measures-the-coarse-rule]`, a sharper Clenshaw–Curtis estimate measured on a stratified sample of the census's leaves and scored as a candidate fix; references for about 30 chase integrands (R4) and about 30 of the 306 unreferenced calls past both errors (R5, item 6); the fix chosen at a planned stop. R32 against R31; 07b's census re-run, which becomes 07d's "before" (Decisions, **07b Part C**, **07c**) | measurement on the Mac Studio; code on the laptop; R32 and the census on the Mac Studio | Opus | ✍️ 2026-11-18, with its orchestrator note; §1, §3 and §9 (the fix, variant (S)) 2026-11-19 | ✅ 2026-11-20. **Part C** on the Mac Studio, 2026-11-19 to 2026-11-20, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07c-cc3368c` at `cc3368ce` (code `67b5af74`), with planned stops 1, 2 and 3 (Decisions, **07c Part C**). **R32** `levin-phase-floor-07c-r32-07c-20261119T140417`, `1b332ffa…`: S0′, S1 (12 of 12, worst 0.067), S2 (0.0202, 0.111), S3 (0 violations, largest 5.25e-6) and S4 hold; outside `QuadSourceIntegral` 360,462 rows identical; 305 of 864 QSI rows moved, the largest 1.05e-5 of R31's abserr; `total_converged` 1 up, 0 down; R31's unconverged record converged at 86 regions, honest at 0.053. **The census** `levin-phase-floor-07c-census-20261119T201419` (checkpoint `33d94ce2…`, 18,560 of 18,560, 43,080 s, 0.957 of 07b's, none over budget), 07d's "before": **Y0–Y9 hold** (Y9 on the user's reading of a call with no depth-20 leaf); Y1 on 207,310 untouched calls; Y4 on 312 scorings, converged and dishonest only R2-28 at 1.1434, as predicted, R4 58 of 60 converged (07b 2), R5 60 of 60 honest; Y6 24 of 24 honest; Y7 $r_g \le 1$ on all 2,484 pairs; Y8 453 of 453; Y9 none of 178 unconverged calls with a depth-20 leaf below a refused leaf, of 07b's 198 only §9.5's five unconverged. The stop acts in 82,172 calls (57,659 analytic), 977,289 stopped leaves; 193 group calls newly converged, none newly unconverged; regions 0.917×. The Mac Studio review passed every §C.2 check; on the laptop the copy (688 + 15 files) was checked by SHA-256 and Y4, Y6 and two rehearsal rows re-checked. Deviations 28 (rehearsal) and 23 (census), all classified and accepted. Closed `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`; narrowed `[06d-cc-nested-estimate-measures-the-coarse-rule]` and `[07-c2-gate-threshold-was-never-measured]`; opened `[07c-chase-stop-acts-on-unreferenced-analytic-calls]`, `[07c-stopped-leaf-declaration-overstates]` and `[07c-integrand-noise-above-the-cc-floor]`. Before: ⏸ **Part A** ran on the Mac Studio from 2026-11-18 in `SecondaryGWKit-lpf07c-2fd979f` at `2fd979fd` and stopped at §2.7 on 2026-11-19; extended on R2-28; the fix is variant (S), §1, §3 and §9 written, Part A's records in `docs/levin-phase-floor/07c/measurement/` (Decisions, **07c Part A stop**). **Part B, the code, committed 2026-11-19 on the laptop on `cff4237f` as `67b5af74`, reviewed by the orchestrator and pushed on the user's word (Decisions, **07c Part B lands**):** §1.1–§1.5 in `AdaptiveLevin/levin_quadrature.py` (the stop below a refused leaf: `_chase_at_noise_level`, `_LEVIN_CHASE_NOISE_FACTOR = 4.0`, `_LEVIN_CHASE_STOP_LIMIT = 6`, `converged` unchanged, `num_chase_stops`, `num_chase_stopped_leaves` and `num_chase_noise_bisections`), equal to (S) bit for bit, counts included, on 29 test calls and 4,320 LiouvilleGreen draw calls. Tests: `test_levin_chase_stop.py`, 12 ((a) four; (b) a chase on a noisy synthetic integrand, unconverged at the parent with its 6 depth-20 leaves below the refused leaf, converged and honest at the commit (2.3e-5 of its abserr); (c) three; (d); (e); (f) two); breakages (i)–(vii) each caught by the test §3 names. Existing assertions changed where the stop acts: `test_levin_trust_yardstick` test 2 (the three counts admitted; si_1000_exp one stop) and `test_levin_roundoff_exit` test 1 (phase-limited leaves 9 → 11). AdaptiveLevin 129 → 141, the other six roots equal to their baselines. LiouvilleGreen draws: no new failure; 1,269 of 1,269 untouched calls bit-identical; the stop acts in 3,051 calls; **26 calls converged → unconverged** (on their budget, no leaf untrusted; the log's Observations 5). Part C was dispatched from the orchestrator note's §C.5 | code `67b5af74`; records in the records commit | [log](logs/07c-chase-below-a-refused-leaf.md) |
| 07d | [The $6\pi$ gate, the Clenshaw–Curtis estimate and the integrand's noise](07d-six-pi-gate-and-cc-estimate.md) | `[07-c2-gate-threshold-was-never-measured]`, with `[06d-cc-nested-estimate-measures-the-coarse-rule]` and `[07c-integrand-noise-above-the-cc-floor]` (the threshold is chosen against the estimate on both sides of it), and `[07c-chase-stop-acts-on-unreferenced-analytic-calls]`'s references. Part A measures the integrand's noise, the Clenshaw–Curtis estimate against the true error on leaves filled to 40 scored a stratum, and both routes on leaves in bands of $V$ to $20\pi$, solved both ways; scores estimates and thresholds as variants; references (Rt) and (Ra); a planned stop where the user chooses. R33 against R32; 07c's census re-run, which becomes 08's "before". After 07c, before 08 (Decisions, **07b Part C**, **07d**) | Mac Studio (measurement), laptop (code), Mac Studio (R33, census) | Opus | ✍️ 2026-11-21, with [its orchestrator note](orchestrator/prompt-07d.md); §9.1–§9.3, Part A′, 2026-11-22; §9.4 with §1 and §3, V93T10, 2026-11-24 | ✅ 2026-11-30. **Part A** ran on the Mac Studio on 2026-11-22 at `49ce9642` (code `67b5af74`) and stopped at §2.8; its records are in `docs/levin-phase-floor/07d/measurement/` (Decisions, **07d Part A stop**). **Part A′** ran there on 2026-11-23 at `c2c57a36`, with an addendum on 2026-11-24; its records are in `docs/levin-phase-floor/07d/measurement-a2/`. The fix is variant V93T10 (Decisions, **07d Part A′ stop**). **Part B, the code, is `2e6fee05`, committed 2026-11-24 on the laptop on `ca1d8cfa`, reviewed and pushed 2026-11-25 (Decisions, **07d Part B lands**):** §1.1–§1.5 in `AdaptiveLevin/levin_quadrature.py` (the Clenshaw–Curtis rule returns ${\rm CC}_{4N-3}$ and declares $|{\rm CC}_{8N-7} - {\rm CC}_{4N-3}|$ plus $4 s_{\rm own}$ on its estimate and both floors; `CC_GATE_PHASE_VARIATION = 10π`; `num_cc_solves`, `num_cc_gate_route_changes`, `num_cc_noise_set` and `num_cc_resampled`), equal to V93T10 bit for bit, counts included, on 35 driver calls, 14 single solves and 4,320 LiouvilleGreen draw calls. Tests: `test_levin_cc_estimate.py`, 10; breakages (i)–(vi) each caught; 30 existing tests in 11 modules changed, most run on 07c's code path (`cc_rule_07c()`), one call converged → unconverged (honest). AdaptiveLevin 141 → 151, the other six roots equal to their baselines. LiouvilleGreen draws: no new failure; 42 of 42 untouched calls bit-identical; 73 calls converged → unconverged and 35 the reverse (07c's 26 among them); three-Bessel results honest 654 → 547, their errors unchanged (the log's Observations 2). Part C's dispatch is [the orchestrator note](orchestrator/prompt-07d.md)'s §C.5. **Part C** on the Mac Studio, 2026-11-25 to 2026-11-30, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf07d-80804e7` at `80804e75` (code `2e6fee05`), with planned stops 1, 2 and 3 (Decisions, **07d Part C**). **R33** `levin-phase-floor-07d-r33-07d-20261125T024452`, `1b332ffa…`: S0′, S1 (12 of 12, worst 0.0586), S2 (0.0186, 0.167), S3 (0 violations, largest 0.0369) and S4 hold; outside `QuadSourceIntegral` 360,462 rows identical; 659 of 864 QSI rows moved, every row with a Levin call; `total_converged` 862 → 864; the stage 2.27× R32's. **The census** `levin-phase-floor-07d-census-20261125T131837` (checkpoint `529ed915…`, 18,560 of 18,560, 79,457 s, 1.84× 07c's, none over budget), 08's "before": **Z0–Z8 hold** (Z0 (3) on the user's reading of the quiet unit); Z1 on 67,497 untouched calls; Z4 on 432 scorings, converged and dishonest only R2-28 at 1.1001, as predicted, (Rt)/(Ra) 120 of 120 honest; Z5 at $10\pi$; Z6 24 of 24 honest; Z7 all 2,484 pairs; Z8 4,204 calls. The change acts in 76.7 % of calls; 172 group calls newly converged and 10 newly unconverged (178 → 16); the noise term sets 84.8 % of Clenshaw–Curtis declarations and overstates up to 57,180×. **§9.4.5's expectation that calls not replayed rest on Part A′ fails:** references (refs7) on the seven calls that moved past the sum of the two codes' abserrs find 07d dishonest on five converged calls (1.68–4.18) and 07c on two (3.79); the diagnosis (diag5) finds on each a trusted coarse Levin leaf over 79–137 table knots hiding an error shared by its solve, halves and quarters, every Levin sub-solve bit-identical at both codes, the Clenshaw–Curtis leaves and the assembly cleared: `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`, 08's. The Mac Studio review passed every §C.2 check; on the laptop the copy (2,163 records, 34 run files) was checked by SHA-256 and Z4, Z6 and two rehearsal rows re-checked from the copies, every figure equal to the agents'. No revert; V93T10 stands | code `2e6fee05`; records in the records commit | [log](logs/07d-six-pi-gate-and-cc-estimate.md) |
| 08 | [The trust check's blind spot, then fact-finding for layer 3 and `rtol`](08-trust-blind-spot-and-g3-fact-finding.md) | **First, the blind spot:** `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]` with `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]` (Decisions, **07d Part A′ stop**, **07d Part C**): trusted Levin leaves counted over 07d's census by the table knots they span; the shared error's mechanism on a leaf sample (order, knots, another method, the value returned); candidate trust tests and declarations scored and run as variants on every referenced call, chosen at a planned stop; R34 against R33 and 07d's census re-run. **Then fact-finding on that census:** G2's Q4 (iii)–(v) and Q5, measured with 07's guard in place: the depth cap, with the depth-cap experiment and G2's L2 reopened (whether any call should reach the cap; Decisions, **G2 L2, reopened**), the dead `local_atol` branch, what `total_converged` means (with `[06m-calls-flagged-unconverged-within-their-request]`, `[07c-stopped-leaf-declaration-overstates]` and `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`), and `rtol`; ending at G3 | Mac Studio (measurement), laptop (code), Mac Studio (R34, census, fact-finding) | Opus | ✍️ 2026-11-30, with [its orchestrator note](orchestrator/prompt-08.md) | ✅ 2026-12-08. **Part A** ran on the Mac Studio 2026-11-30 to 2026-12-01 at `b97e6198` and stopped at §2.7; its records are in `docs/levin-phase-floor/08/measurement/`. The user chose VKDV (Decisions, **08 Part A stop**; prompt §9.1), then, on its value on few-knot leaves, a hybrid scored first: **Part A″** (prompt §9.2.4; Decisions, **08 Part A″**) ran there on 2026-12-01 at `6afe63f6`; its records are in `docs/levin-phase-floor/08/measurement-add/`. **The fix is VKDH5** (Decisions, **08 Part A″ stop**; prompt §1, §3 and §9.3). **Part B, the code, is `51ed6f69`, committed on the laptop on `d4056584`, reviewed and pushed 2026-12-02 (Decisions, **08 Part B lands**):** VKDH5 in `AdaptiveLevin/levin_quadrature.py` (`knots=` on `adaptive_levin_sincos` and the driver; on a trusted Levin leaf over $m \ge$ `_LEVIN_KNOT_MIN_KNOTS = 1` knots, $K$ on the knot intervals, $D + |K-Q|$ declared, $K$ returned if $m \ge$ `_LEVIN_KNOT_VALUE_MIN_KNOTS = 5`, value kind `"knots"`; `num_knot_checks`, `num_knot_values`, `num_knot_solves`, `knots_supplied`), equal to VKDH5 bit for bit on 15 driver calls and the six review calls of §9.3.5 (every leaf), but for $K$'s sign on a reversed span, which no knotted call has (its log's deviation 2); `ComputeTargets/QuadSourceIntegral.py` supplies every call's knots from the objects it builds the integrand from, equal to `production_edges`' and Part A″'s extended reader's lists. New tests `test_levin_knots.py` (12; (a) reproduces the blind spot at 5.92× a trusted leaf's declaration) and `test_quadsource_knots.py` (3); breakages (i)–(viii) caught; one existing assertion changed (the yardstick test's key set); AdaptiveLevin 151 → 163, ComputeTargets 781 → 784, the other five equal; the LiouvilleGreen draws bit-identical on 4,320 of 4,320 calls. No issue moved. Part C's dispatch is [the orchestrator note](orchestrator/prompt-08.md)'s §C.5, with X10 added (prompt §9.4). **Part C** on the Mac Studio, 2026-12-02 to 2026-12-07, through an orchestrator session there, from the worktree `SecondaryGWKit-lpf08-2fe8c43` at `2fe8c438` (code `51ed6f69`), with planned stops 1, 2 and 3 (Decisions, **08 Part C**). **R34** `levin-phase-floor-08-r34-08-20261202T103054`, `1b332ffa…`: S0′, S1 (12 of 12, worst 0.0477), S2 ($5.7\times10^{-5}$, $1.6\times10^{-4}$), S3 (0 violations, largest 0.0447) and S4 hold; outside `QuadSourceIntegral` 360,462 rows identical; 536 of 864 QSI rows moved, each with a knot check, none without; `total_converged` 864 → 864; the stage 2.07× R33's. **The census** `levin-phase-floor-08-census-20261202T184219` (checkpoint `8817b441…`, 18,560 of 18,560, 137,200 s, 1.73× 07d's, none over budget), Part D's "before": **X0–X10 hold** (X0 (3) on the user's reading of the quiet unit); X10 on all 289,482 calls; X1 on 194,859 untouched calls; X4 on 930 scorings, none converged and dishonest, R2-28 0.000132 (07d 1.10); X8 4,293 records; X9 1,520,517 re-declared leaves. 7 group calls at `1e-8` newly unconverged at 1.00003–1.0047 of their request, 3 newly converged. **refs8:** of the 55 calls moved past the sum of the two codes' abserrs, 07d understates on all 55 (1.676–22.38), 08 is honest on all 55 (at most 0.00293). **The f[1] leaves** (the Y calls): honest against their declaration on all 207 scored leaves (at most 0.224); at 5–19 knots $K$ closer on 39, $Q$ on 55. The Mac Studio review passed every §C.2 check; on the laptop the copy (1,749 records, 15 run files) was checked by SHA-256 and X4, X6 and two rehearsal rows re-checked from the copies, every figure equal to the agents'. Three issues close, four open, one narrows. **Part D** on the Mac Studio, 2026-12-08, at `5034f45b` (Decisions, **08 Part D**): every replay at cap 20 equal to the census; one call with a leaf at the cap, floor-limited past it; the length-share `local_atol` branch gone, `atol` deciding convergence on 13,180 / 25,952 group calls; 20 unconverged calls, all over their request; 1e-7 honest wherever referenced. **G3 answered 2026-12-08** (Decisions, **G3**; §2.4). ✅ 08 is complete. A3 v2's scratch copy was retired after it, on 2026-12-09, on the user's word (Decisions, **A3 v2's scratch copy**) | code `51ed6f69` | [log](logs/08-trust-blind-spot-and-g3-fact-finding.md) |
| 08a | [The depth cap's basis, and what `total_converged` means](08a-cap-basis-and-total-converged.md) | G3's answers Q4 (iii) (a) and Q4 (v) (a) (Decisions, **G3**), as code text only: `DEFAULT_LEVIN_MAX_DEPTH`'s comment states that it is a cost guard, the rule at the cap and its basis on 08's census and Part D's D-cap; `QuadSourceIntegral.total_converged`'s docstring states that it is the AND of the Levin calls' own `converged` flags, each against its own share of `atol`, and that it speaks neither for `numeric_quad` nor for the row's total against `rtol`, naming the three open issues. Certified by an AST comparison with docstrings removed; no computed value changes; opens and closes no issue | laptop, no Ray | Opus | ✍️ 2026-12-09, on the user's answers to G3; amended twice the same day, after its first two dispatches stopped under §4 with nothing written (§6, §6a) | ✅ 2026-12-09, on the laptop at `c1e45039`, text only. `DEFAULT_LEVIN_MAX_DEPTH`'s comment: a cost guard; the rule at the cap as the code has it (`_refinable`, step 1's stop, the `converged` expression); its basis on 08's census and D-cap (one call at the cap, `1e-8`, unconverged at 2.5723 at caps 22–28). `QuadSourceIntegral.total_converged`'s docstring: the AND of the phase-group Levin calls' flags (the analytic calls' not in it), each against its own `atol` share formed before the $1+z$ scaling, the row bound $\sum_i\max((1+z)\,{\rm atol}_i, {\rm rtol}|V_i|)$; silent on `numeric_quad` and on the row's total (6,183 / 7,704 rows over `rtol`·\|total\|); the three open issues named. `total_abserr` gains one sentence, `phase_group_Levin_integral`'s `:return:` one clause, the persisted-columns comment its `total_converged` line. AST check with docstrings removed: both files EQUAL, the breakage (`= 21`) caught (`docs/levin-phase-floor/08a/`). Seven roots equal (ComputeTargets' wall-clock flake once before, passing alone). Five deviations (one structural, four implementation choices under §6a point 7 and §1); no issue moved | `6cd4257f`; reviewed and pushed 2026-12-09 (orchestrator note §A.7) | [log](logs/08a-cap-basis-and-total-converged.md) |
| 08b | [Stale text about convergence and `atol`, left by 08a](08b-stale-convergence-text.md) | 08a's log, observations 1–3 and 5–7, as code text only: `adaptive_levin_sincos`'s `"converged"` entry and `_adaptive_levin`'s comment on the key list every way the flag is False (budget misses, and the untrusted and guard terms that need not hold the stop open); the two not-converged warnings stop claiming that the error exceeds the request, that no leaf could be refined, or that a larger `depth_max` helps, and the depth-cap warning that the budget was unmet; the `atol_sub` comment and `phase_group_Levin_integral`'s `atol` paragraph say what the shares sum to, in unscaled units; one test docstring's stale reference is replaced. Certified by an AST comparison with docstrings removed and the warnings' strings masked, with two breakages; no computed value changes; opens and closes no issue | laptop, no Ray | Opus | ✍️ 2026-12-09, on the user's word after 08a's review | ✅ 2026-12-09, on the laptop at `dac8ac47`, text only. `adaptive_levin_sincos`'s `"converged"` entry and `_adaptive_levin`'s comment on the key give the expression's three terms; the budget is missed only by a step-3 stop (no leaf refinable) or the node-limited stop, and an untrusted or re-solved guarded leaf at `depth_max` is a term of its own that does not hold the stop open. The not-converged warning states the call's figures without claiming the error exceeds the request; its branch that is not node-limited reports its counts, drops "a larger `depth_max`" and keeps its other advice only where the budget is unmet; the depth-cap warning no longer says the budget was unmet, and the health-check comment gains a sentence saying why. The `atol_sub` comment and `phase_group_Levin_integral`'s `atol` paragraph: shares summing to `atol`, unscaled, the $1+z$ scaling after the calls, each group's request $\max(\text{share}, \text{rtol}\,|V|)$, pointing to `total_converged`. The test docstring names `phase_group_Levin_integral`. AST check with docstrings removed and the warnings' strings masked: all three files EQUAL, three log strings changed, all in `_adaptive_levin`; both breakages (`= 21`, the key `"converged_"`) and a third (a warning outside `_adaptive_levin`) caught (`docs/levin-phase-floor/08b/`). Seven roots equal. Four deviations, all implementation choices; six observations, no issue moved | `619c6820`; reviewed and pushed 2026-12-09 (orchestrator note §A.5) | [log](logs/08b-stale-convergence-text.md) |
| 08c | [The remaining stale text found by 08b](08c-remaining-stale-text.md) | 08b's log, observations 1, 2, 4, 5 and 6, as code text only: `total_converged`'s docstring stops implying a budget miss ("did not converge"); `_adaptive_levin`'s step 1 stops saying a call stopping there is converged; the depth-cap warning's second line makes its advice conditional; `phase_groups.py`'s docstrings name what does each job at `HEAD`, without line numbers; "np.-inf" becomes "-np.inf" in seven warnings and seven `ValueError` messages. The rounding edge's texts are left. Certified by an AST comparison with docstrings removed and those strings masked, with three breakages; no computed value changes; opens and closes no issue | laptop, no Ray | Opus | ✍️ 2026-12-09, on the user's word after 08b's review | ✅ 2026-12-09, on the laptop at `2768cf14`, text only. `total_converged`'s docstring: False means some Levin call did not converge, the window stop named beside the chase stop. `_adaptive_levin`'s step 1: a call stopping there is converged unless it returns an untrusted leaf, or a guarded leaf re-solved, at `depth_max`; step 4 and the comment above `budget_met` left. The depth-cap warning's second line advises only if `abserr_total` exceeds `requested`. `phase_groups.py`: the prefactor sites, the G-only integrand and the `theta_deriv` choice named (`phase_group_Levin_integral`, `numeric_quad_integral`, `LEVIN_USE_THETA_DERIV`), no line numbers; the `_three_bessel_Levin` parity claim, false at `HEAD` (it uses `BesselPhaseGroup`), replaced by what the module does. "np.-inf" → "-np.inf" in 14 strings. AST check with docstrings removed and the warnings' and raised `ValueError`s' strings masked: all three files EQUAL, 15 strings changed (14 by the typo rule, 1 depth-cap); the three breakages caught (`docs/levin-phase-floor/08c/`). Seven roots equal. Two deviations, both implementation choices (one: two tests assert "amplitude" in a §1.5 message, unchanged by the edit, not taken as §2's stop); five observations, no issue moved | `659558a6`; reviewed and pushed 2026-12-09 (orchestrator note §A.5) | [log](logs/08c-remaining-stale-text.md) |
| 09 | [What a row requests, and what a row's `total_converged` says](09-row-bound-and-row-converged.md) | G3's deferred answers: Q-A, the absolute bound a row requests and in which units (`[08D-atol-share-is-formed-in-unscaled-units]`); Q-B, a row-level `total_converged` (`[08D-total-converged-does-not-speak-for-numeric-quad]`, `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`); Q-C, references for `numeric_quad`'s 49 seam rows (`[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`). Part 0 rebuilds A3 v2's scratch copy (on the user's word), certified against its recorded SHA-256; Part A, Ray-free, mostly from 08's census records, with sampled replays and `numeric_quad` references, ends at **G4**; Part B the code; Part C R35 against R34, and a census only if a call's request changes. On `handover`'s path: it fixes what the next build requests and what its flag means | Mac Studio (0, A, C), laptop (B) | Opus | ✍️ 2026-12-09, on the user's word after 08c | Parts 0 and A landed 2026-12-10, every replay equal to 08's census, the review agreeing. **G4 answered 2026-12-10** (Decisions, **G4**; §2.5): no request changes; two new columns; Part C R35 only (prompt §8). **Part B is `5573c5e8`**, on `0f4f04df`, reviewed (orchestrator note, G4 addendum) and pushed 2026-12-12: `numeric_quad`'s `quad` called with `full_output` and its message kept (and still warned); the stored columns `numeric_quad_converged` and `total_within_request` (`total_abserr` ≤ max(`rtol`·\|total\|, $A_{\rm row}$)), with `metadata["A_row"]`, written and read by the factory; `DEFAULT_QUADRATURE_ATOL`'s comment, `TOLERANCE-PROVENANCE.md` (dated) and `total_converged`'s docstring state the row bound, the analytic flag's paragraph corrected. No value moves: 99 stand-ins equal by `float.hex` on 30,716 paths, the AST comparison naming only items 1–2's nodes; six breakages caught and reverted; ComputeTargets 784 → 795, ObjectFactories 280 → 285, the rest unchanged (`docs/levin-phase-floor/09/code/`). **Part C** on the Mac Studio, 2026-12-12, from the worktree `SecondaryGWKit-lpf09-9ac989a` at `9ac989ae` (prompt §8.5; Decisions, **09 Part C**): **R35** `levin-phase-floor-09-r35-09-20261212T204046`, `1b332ffa…`, 53.4 min. S0′ holds in §8.5's AST form; outside `QuadSourceIntegral` 360,462 value-table rows identical; in it every column and metadata leaf of R34 bit-identical on 864 of 864 rows (timing and labels apart), `total_converged` True on 864 in both; the only differences are the two new columns, `A_row` (864 rows, at most 1.60 ulps from $(1+z)\,{\rm atol}$) and `quad_message` (396). Each column equals its definition on 864 of 864; `total_within_request` False on 310, `numeric_quad_converged` on 0. A laptop review with its own readers agreed on every figure; the copy (74 records, 5 run files) checked by SHA-256 (`docs/levin-phase-floor/09/rehearsal/`, `rehearsal_review/`). Three issues close. ✅ 09 is complete | code `5573c5e8` | [log](logs/09-row-bound-and-row-converged.md) |

**Legend.** ✍️ written · ⏸ held, with what it waits on · ⬜ not yet · 🟡 partly landed, with what is pending · ✅ landed · ⛔ stopped and superseded.

**This is a staged campaign, not a half-planned one.** README §2 fixes the charter of every held
prompt. Only its method waits on the measurement before it (README §6.2 C6).

**Orchestrator notes** are written just before dispatch, under `orchestrator/`. The planning
commit is `6af798f`. [`orchestrator/prompt-01.md`](orchestrator/prompt-01.md) (2026-10-25) dispatches 01
on the Mac Studio, orchestrated there, in parallel with `handover` 11 in the same checkout. It ran
the same day; its records are `docs/levin-phase-floor/01/` and VERIFICATION §1.
[`orchestrator/prompt-03.md`](orchestrator/prompt-03.md) (2026-10-25) dispatches 03 on the Mac
Studio, orchestrated there, alone in its checkout. It ran the same day; its records are
`docs/levin-phase-floor/03/` and VERIFICATION §3. **For 04:** a harness on a real store needs 03's
`docs/levin-phase-floor/03/scripts/harness.py`, with its cloudpickle stand-ins
(`[03-storefixtures-standin-pickle-and-exit-rows]`) and its `PhaseGroup` reducer (03's I4, a harness
note, not opened as an issue). 04 takes 03's scripts and runs their code from a worktree at
`98e68d3`. The laptop makes the worktree on the Mac Studio before dispatch; the records stay in the
main checkout's `var/`. [`orchestrator/prompt-04.md`](orchestrator/prompt-04.md) (2026-10-25)
dispatches 04 on the Mac Studio, orchestrated there, with the code in the worktree
`SecondaryGWKit-lpf04-98e68d3`; `handover` A3 may share the main checkout, read-only. It ran the same
day, in parallel with `handover` A3; its §6 is the resume. Its records are `docs/levin-phase-floor/04/` and
VERIFICATION §4. The worktree is kept until the user agrees to remove it.

## 2. The gates

| Gate | Holds when | After | State |
|---|---|---|---|
| **G1** | the user has read 01–04 and answered README §6.3 Q1–Q3: which hypothesis stands, which layer 1, and where it lands | 04 | ✅ **answered 2026-10-26** (Decisions above): H-anchor; layer 1(a) here; the producers after it |
| **G2** | the user has answered L2, Q4 and Q5 (§2.3): whether layer 2 is needed; layer 3, the acceptance test with the stationary-point guard, the depth cap and `total_converged`; and `rtol` | 06 | ✅ **answered 2026-10-27** (Decisions, **G2**): L2, after 06a's census, not needed at this code, to be revisited after 07 or later; Q4 (i)–(ii) is 07; Q4 (iii)–(v) and Q5 move to G3, after 08. **L2 reopened 2026-11-10** at 07's V5, as one question for 08 (Decisions, **G2 L2, reopened**) |
| **G3** | the user has answered Q4 (iii)–(v) and Q5 on 08's measurements, with 07's guard in place, and L2 as reopened at 07 (whether any call should reach the cap) | 08 |✅ **answered 2026-12-08** (Decisions, **G3**): the orchestrator's recommendation, as given (§2.4): L2 closed; the cap a cost guard at 20; the `local_atol` question closed and the row's absolute bound opened; `total_converged` documented now, a row-level definition after the `atol` question; `rtol = 1e-7` kept |
| **G4** | the user has chosen the row's absolute bound and what a row-level flag tests, on 09's Part A (§2.5) | 09 Part A | ✅ **answered 2026-12-10** (Decisions, **G4**): the orchestrator's recommendation, as given: the bound kept and stated; two new columns beside `total_converged`; the cancelling rows reported; `numeric_quad`'s understatement recorded as an issue; Part C R35 only |

### 2.1 The hypotheses

| | Statement | Scored by | State |
|---|---|---|---|
| **H-cancel** | findings §2.2 as written: the floor matters where a group's large $\tau_s$ terms should cancel and do not (`G+r` on `r == k`) | 01 P1–P2; 03 (04 does not re-score it: its §5) | **fails P1** ($S$ = 0.4385 ≥ 0.25) **and P2** (the non-cancelling class tracks $F$ too) **as the whole account** (01, 2026-10-25). Its premise is weaker than stated too: `G+r` on `r == k` is ~3.7× slower than `G-r`, not stationary (`[01-slow-group-leading-terms-do-not-cancel]`), confirmed by 03's M5. **03 (2026-10-25): its M1 condition is met** in all 18 cancelling groups, **but equally** in all 11 non-cancelling groups (median σ_θ/F 0.270 against 0.262), **so it does not single them out** |
| **H-anchor** | $G$'s remainder, reduced against $z_{\rm response}$, carries $\varepsilon k\eta_R$ into every group containing $G$ | 01 P2–P3; 03 (02 N3 not run: superseded); 04 A1; 05 L1 | **holds P1–P3** (01, 2026-10-25). P2: both classes have slope 0.97 / 0.82 and median $e_g/F$ 2.12 / 1.49, a ratio of 1.42. P3 discriminates weakly, because $F$ is per row (01's I5). **03 (2026-10-25): M1 and M2 hold in every scored group** (29 of 29), `G−r` (R4, R5: σ_θ/F 0.256, 0.225) and the lone `G` (R6: 0.337) included. The mechanism it names is §2.2. **04 (2026-10-25): A1 holds.** Taking $k\tau_R$ out of $G$'s phase, with $T$'s remainders left as production forms them, leaves no region at depth 18 or more in any of the 14 covered groups (every scored lone `G` and `G±r`). On all seven rows A matched X, the exact limit, region for region, `Gqr` groups included. So $G$'s anchor is the floor on these rows. **05 (2026-10-26), in production code:** on all 11 sampled depth-20 rows still capped under B1's code (5 low-band, 6 of 03's), the node-anchored $G$ remainder leaves no region at depth 18 or more, and regions fall to 0.16–4.7 % (34.5 % on R5's 55-region cap). L1 as written fails, only on rows B1 had already uncapped (VERIFICATION §5.2) |

They are not exclusive.

### 2.2 The mechanism

Prompt 03 §3: "a non-smooth phase floor, invisible to the driver, drives the bisection to the cap"
**holds** if M1, M2, M3 and M4 hold. Scored by 03, 2026-10-25, on seven depth-20 rows of A3 v2
(VERIFICATION §3.3):
- **M1 holds**: σ_θ/F 0.224–0.342 over 29 of 29 scored groups;
- **M2 holds**: on 7 of 7 rows; slopes 0.027–0.089; D/σ_θ 0.078–0.113;
- **M3 fails on its slope clause**: the control slope is −0.020 to 0.148, below 2 on 7 of 7 rows,
  while the ratio clause, 3.1e6–2.4e8, holds on 7 of 7;
- **M4 holds**: 1611 / 189,196 = 0.0085; the Clenshaw–Curtis share at depth 20 is 1.000;
- **M5 holds** on R1–R5 (worst +0.34 %); R7 has no `Gr` sub-interval, so it is inapplicable there.

**So "the mechanism holds" does not hold as written**, and the clause "M2 holds and M3 fails ⇒
refuted" fires by its letter. *(G1, 2026-10-26: the user ruled M3's slope clause badly posed. The
mechanism is recorded as **holding**, on M1, M2, M4, M3's ratio clause and 04's R1.)*

**I1's argument, the agent's** (03's `issues.md` I1 and log note (a)): with the jitter removed, D
is at round-off, about 1e-16 to 1e-13, from depth 10 onward, so no slope can be measured; the ratio
clause carries the comparison the prompt intends, and it points toward the jitter. The orchestrator
recorded this beside the score and did not adjudicate it. **G1 decides** how the verdict is read
(`[03-m3-slope-clause-is-badly-posed-at-round-off]`).

**04 (2026-10-25) made the full re-run that M3's control stood in for** (VERIFICATION §4.2–4.3).
Every factor's remainder was reduced exactly (arm X), and nothing else changed.
- **R1 holds on 7 of 7 rows.** No scored group keeps 10 regions at depth 18 or more, and the region
  count falls to 0.20–0.49 % of production's (66–167 against 22,147–52,909). Findings §2.6's
  refutation clause, *"item 3 leaves the depth at 20"*, does not fire.
- **What it settles.** The jitter is what sent these rows to the cap, by removal and not by
  inference.
- **What G1 still decides.** How M3's verdict is recorded; the re-run is the evidence for that
  ruling.

### 2.3 Gate G2: the questions, and the evidence after 06

*Written up 2026-10-27 by the laptop orchestrator, at the user's request, after 06 landed. The
questions are the user's to answer. The orchestrator's recommendation is at the end, apart from
the evidence.*

05, 05a and 06 landed layer 1 for $G$ and $T$ and the producers' stored phase. G1 deferred layer
2 to this gate, "decided after layer 1 and the wider re-measurement" (Decisions, **Layer 2**). That
re-measurement is 06's §6, on 05's 39 rows of A3 v2. They are 31 stored at depth 20, of which 11
were still capped under B1's code, and 8 controls.

**The evidence.**

| tree, `rtol` | rows | largest depth | rows with a region at depth ≥ 18 | regions | unconverged |
|---|---|---|---|---|---|
| $t_5$ (05a's code), `1e-7` | 39 | 11 | 0 | 901 | 21 |
| $s$ (06's code), `1e-7` | 39 | 11 | 0 | 742 | 20 |
| $s$ (06's code), `1e-8` | 31 | 11 | 0 | 1,053 | 19 |

- **Before layer 1** these rows included 11 at the cap under B1's code. 03's seven reached
  22,147–52,909 regions each. The cap is now reached by no row at either tolerance, and
  `[04-x-at-1e-8-still-reaches-depth-20]` is not seen at the current code (§3).
- **The kinds of non-convergence** (`convergence_kinds.py`, under $s$):

  | `rtol` | resolution | bound only | phase-limited |
  |---|---|---|---|
  | `1e-7` | 14 | 32 | 23 |
  | `1e-8` | 20 | 25 | 32 |

  These are against 05a's $t$: 18, 32, 17 and 21, 24, 27. Removing the stored noise moved
  non-convergence toward the round-off-limited exit.
- **S5.** $|{\rm total}_s(10^{-7}) - {\rm total}_s(10^{-8})| \le$ `total_abserr`$_s(10^{-7})$
  holds on 28 of 31 rows. The ratio's median is $1.4\times10^{-3}$, its 90th percentile 0.82, and
  its largest 1.57 (`mid-G-3`).
- **S4.** On 5 of 39 rows the stored noise moved the total beyond its declared error, by up to 10.8×
  (`low-G-3`). The median relative change is $1.3\times10^{-6}$.
- **P1** (`[06-levin-accepts-a-region-across-a-stationary-point]`). A region containing an interior
  stationary point is accepted with an error estimate about $10^4$ too small. At tighter `rtol` it
  is accepted through the round-off-limited exit instead, because the eq. (151) floor with a small
  but finite $G_0 = \min|\theta'|$ exceeds the residual. Whether P1 causes any of S4's or S5's
  failures is not separated.
- **Infinite declared errors.** 26 of R13's and R14's 864 rows store `total_abserr` = $+\infty$
  (`[04-roundoff-floor-can-be-infinite]`, `levin-refactor`).
- **The caveat.** The 39 rows were drawn by A3 v2's stored depth, which describes the code before
  B1 (`[05-b1-uncaps-most-cheap-depth-20-rows]`). No census of depth has been taken at the current
  code.

**L2: is layer 2 needed?** Layer 2 tells the driver its input's round-off floor, so that it stops
bisecting there. To act where the cap was reached it must also reach the Clenshaw–Curtis branch
(`[03-depth20-regions-are-all-clenshaw-curtis]`).
- (a) **Not needed.** No row reaches depth 18 at `1e-7` or `1e-8` under 06's code. Close
  `[04-x-at-1e-8-still-reaches-depth-20]` as not reproduced, and close or narrow
  `[03-depth20-regions-are-all-clenshaw-curtis]` with it.
- (b) **A census at the current code first.** Re-run A3 v2's rows in-process, Ray-free, as 05, 05a
  and 06 did, for the distribution of depth, then decide.
- (c) **Layer 2 anyway,** as a safety net for inputs this sample does not cover.

**Q4: layer 3, the acceptance test.**
- **(i) The stationary-point guard.** Decided in principle (Decisions, **06 P1**): a generic fix,
  the points located in advance from the closed-form $\theta'$, and a guard in the driver. Open
  within it:
  - (α) where the location lives: in `adaptive_levin_sincos`, from the `theta_deriv` it is handed,
    so that the integrator is correct for any caller; in `QuadSourceIntegral`'s partition, which
    knows the physics; or both;
  - (β) the rule for the window around each point: which resolved rule, and how wide, by phase
    span;
  - (γ) the threshold below which a near-zero minimum of $|\theta'|$ counts as a coalescing pair,
    the QCD and $e^+e^-$ caustics.
- **(ii) The round-off-limited exit.** P1 shows it accepting a region at any `rtol` where
  $|\theta'|$ is small. Should it be barred wherever the guard of (i) fires?
- **(iii) `DEFAULT_LEVIN_MAX_DEPTH`**, 20, never chosen. No sampled row now reaches it. Is it a cost
  guard only, and should reaching it mark the row unconverged?
- **(iv) The per-region acceptance test's dead length-share `local_atol` branch.**
- **(v) What `total_converged` means,** and whether a consumer gate reads
  `total_abserr/|total|` (findings §2.5). It bears on the 20 rows unconverged under $s$ at `1e-7`,
  on the 23 phase-limited non-convergences `convergence_kinds.py` counts there, and on infinite
  declared errors.

**Q5: is `rtol = 1e-7` right for accuracy?** (README §6.3.)
- Under 06's code, going from `1e-7` to `1e-8` adds 42 % to the regions on these rows. Neither
  tolerance reaches the cap.
- The accuracy given up at `1e-7` is S5's: a median of $1.4\times10^{-3}$ of the declared error, at
  most 1.57×.
- Cost is not an argument either way (README §5 rule 4).
- Options: keep `1e-7`; move to `1e-8`; or decide after the guard, since the guard changes the
  declared errors S5 compares against.

**The user's answer, 2026-10-27** (Decisions, **G2**): the recommendation below, as given. L2 (b)
first, with the decision on layer 2 after the census; 07 is the stationary-point guard; then a
fact-finding prompt for Q4 (iii)–(v) and Q5.

**The orchestrator's recommendation** (not a decision):
1. **L2:** (b), then (a). On present evidence layer 2 is not needed; a census at the current code
   would show it beyond 05's sample.
2. **07: the stationary-point guard, Q4 (i) with (ii).** It is the one known correctness defect, it
   has a known remedy and regression cases (06's P1 rows and reference), and it changes the declared
   error of every resonant row.
3. **Then Q4 (iii)–(v) and Q5, in one prompt, measured with the guard in place,** on 05's 39 rows,
   or on the census if L2 (b) is taken. Each of those questions turns on declared errors the guard
   changes.
4. **Close `[04-x-at-1e-8-still-reaches-depth-20]` at G2.**

#### 2.3.1 The census at the current code (06a, 2026-10-27)

*Added after 06a landed. The evidence above, on 05's 39 rows, stands as it was. This is G2's L2 (b),
over the whole store.* `VERIFICATION.md` §6a.

| `rtol` | rows | rows with a region at depth ≥ 18 | largest row depth | rows deeper than 11 | regions |
|---|---|---|---|---|---|
| `1e-7` | 9,280 | 0 | 12 | 19 | 108,879 |
| `1e-8` | 9,280 | 0 | 13 | 29 | 157,229 |

A3 v2 stored 145,313,734 regions. 2,489 rows have no Levin call.
- **The 2,265 rows stored at depth 20** fall to depths 1–12 at `1e-7`, 1,248 of them to depth 7.
- **Every row deeper than 11 is a stationary-point row.** Each holds an interior stationary point
  of θ′ in its `G+q+r` call, and its regions at depth ≥ 11 lie within 1–3.5 grid spacings of the
  point. They are mostly equilateral ($q = r = k$) at $k = 10^5$ and $3.14\times10^5$/Mpc, mid band.
- **Depth ≥ 12 by branch** (Levin / Clenshaw–Curtis): 13 / 25 at `1e-7`; 17 / 42, plus 0 / 2 at
  depth 13, at `1e-8`.
- **Convergence, the "before" for 08:**
  - `total_converged` is False on 2,578 rows at `1e-7` and 2,638 at `1e-8` (2,262 stored).
  - The unconverged calls at `1e-7` / `1e-8` are, by kind: bound only 4,014 / 3,745, resolution
    1,737 / 2,182, phase-limited 1,213 / 1,720, capped 0 / 0.
  - 634 rows have an infinite `total_abserr`.
- **`1e-7` against `1e-8`:** the change exceeds `total_abserr`(`1e-7`) on 341 of 8,646 rows. The
  median ratio is 0, the 90th percentile 0.34, and the largest $3.9\times10^4$.

**For L2:** C1 and C2 hold, so no row of A3 v2 needs layer 2 at either tolerance at this code. What
depth remains is at stationary points, which are 07's.

**The user's decision on L2, 2026-10-27** (Decisions, **G2 L2, decided**): not needed at this
code; revisit after 07 or later, once layer 3 has fixed the error estimates and may bisect some
regions harder.

### 2.4 Gate G3: the questions, and the evidence after 08

*Written up 2026-12-08 by the laptop orchestrator, after 08's Part D (prompt 08 §10;
`docs/levin-phase-floor/08/factfinding/`, `VERIFICATION.md` §8.8). The questions are the user's to answer. The
orchestrator's recommendation is at the end, apart from the evidence.*

08's code is VKDH5 (`51ed6f69`), with 07's stationary-point guard and every fix since in place. Part D measured on 08's
census (`levin-phase-floor-08-census-20261202T184219`, 289,482 calls over 18,560 units: 144,741 in 9,280 rows at each
of `1e-7` and `1e-8`, 107,416 analytic and 37,325 group) and re-ran what it needed in the census's own harness, every
replay at cap 20 equal to the census.

*Corrected 2026-12-09, at 08a's first dispatch, which stopped on it: this paragraph and recommendation 1 first gave
289,482 calls "at each" rtol and "per rtol". 289,482 is the census's total over both
(`docs/levin-phase-floor/08/factfinding/out/cmd/02_index.out`: "units 18560; calls 289482"; `out/tables/D-atol.md`).
No answer to G3 depends on it: the cap binds one call of 144,741 at `1e-8` and none at `1e-7`.*

**The evidence.**
- **The depth cap (D-cap).** One census call has a leaf at `depth_max`: `h-1e-8-0-12783` group #4, with 14 unchecked
  leaves at depth 20. When L2 was reopened at 07 (Decisions, **G2 L2, reopened**) about 227 calls did. Re-run at caps 22,
  24 and 28 it stays unconverged at 2.5723 of its request; from cap 24 it stops at depth 22 with no leaf at the cap,
  every one of its 1,153 leaves floor-limited, its value moving by $1.7\times10^{-7}$ of the summed abserrs. In this
  census **no call is held from its request by the cap alone.** No call at `1e-7` reaches the cap.
- **The length-share `local_atol` (D-atol).** The per-region test against a length share of `atol` (prompts 05 to 06c)
  **is gone** (the module's docstring records its removal at 06c). `atol` now enters only as the larger term of each
  call's request, `max(atol, rtol·|V|)`, at four sites in the driver. Each call's `atol` is a share of the row's,
  formed by log-length and by group in `QuadSourceIntegral` (lines 821 and 1057) **before** the value and abserr are
  scaled by $1 + z_{\rm response}$, so a row's effective absolute bound is $(1+z)\sum_i {\rm atol}_i$.
  - Analytic calls: `atol` is never the larger term.
  - Group calls: it is on 28,430 of 37,325 at `1e-7` and 31,551 at `1e-8`, and **decides convergence**
    (`rtol·|v| < abserr ≤ atol`) on 13,180 and 25,952. In a 100-unit instrumented replay it turns a comparison on 128 of
    289 group calls (`1e-7`) and 217 of 279 (`1e-8`), always before the end of the call.
  - The 210 referenced calls where `atol` decides are all honest (at most 0.116).
- **What `total_converged` means (D-conv).**
  - **20 unconverged calls** (`1e-7`: 1; `1e-8`: 19), every one over its request; **none within it** (06m's class, 114
    calls at 06m's code, is empty now) and **none with an infinite declared error**. At `1e-8`: 8 node-limited at
    1.00003–1.0139 of their request (each with its $e'$ sum below the request, held above it by the node term alone,
    `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`); 1 at the cap (above); 1 with a stopped leaf
    carrying 0.897 of its error, which would meet its request without the stopped leaves' declarations
    (`[07c-stopped-leaf-declaration-overstates]`); 9 floor-limited, as is the one at `1e-7`.
  - **Rows:** `total_converged` is false on 1 row at `1e-7` and 17 at `1e-8`. But **`total_abserr > rtol·|total|` on
    6,183 rows at `1e-7` and 7,704 at `1e-8`**, almost all of them converged. Decomposed (Part D's rows classes):
    - 2,489 rows per rtol have no group call: `total` is `numeric_quad` alone and `total_converged` holds by default
      (`total_converged` is the AND over the Levin calls; `numeric_quad` is not in it); 711 and 1,278 of them exceed
      `rtol·|total|`;
    - 4,308 and 5,193 rows exceed `rtol·|total|` (median 265× and 1,190×) but are within the scaled `atol` bound
      $(1+z)\sum_i {\rm atol}_i$: their declared error is set by `atol`, not by `rtol`;
    - 400 and 264 rows exceed both with every call within its request and the parts cancelling ($\sum|{\rm part}_i|/|T|
      \ge 2$; `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`);
    - 763 and 955 exceed both without cancelling, `numeric_quad` carrying most of `total_abserr` on most of them.
  - Every referenced call in a class is honest: 332 and 311 converged ones (at most 0.888), and the one referenced
    unconverged call (`h-1e-8-3-13490` #2, 0.0035).
- **`rtol` (D-rtol).** Over 9,280 rows, $|T(10^{-7}) - T(10^{-8})|$ over `total_abserr`$(10^{-7})$ has median 0, 99th
  percentile 0.278 and maximum 26.3. **The 49 rows that move by more than 1e-7's declared error are all seam rows with
  no Levin class**: 26 have no group call (the move is `numeric_quad`'s, scipy's `quad`), and no reference says which
  rtol's value is nearer. On every Levin-dominated band and class the largest move is 0.023 of the declared error. The
  312 referenced calls at both rtols are honest at both (largest 0.888 and 0.887). `1e-7` takes 2.3 % fewer regions and
  0.8 % less census wall time than `1e-8`.

**L2 (reopened at 07): should any call reach the cap?**
- (a) **Close L2: layer 2 not needed.** At 08's code one call reaches the cap, and it is held by its round-off floor,
  not by the cap; depth beyond 20 changes nothing.
- (b) **Keep L2 open** until a census at another configuration (another store, `rtol`, or a later code change) is taken.

**Q4 (iii): `DEFAULT_LEVIN_MAX_DEPTH = 20`.**
- (a) **A cost guard only, kept at 20,** with the present rule unchanged: a returned leaf at the cap that is untrusted
  or unchecked leaves the call unconverged. Its comment states the basis: 08's census and Part D.
- (b) **Raise it** (22 is the deepest the one capped call goes). No measured call gains.
- (c) **Make reaching it a stop of its own,** flagged apart from the budget. No measured call would change class.

**Q4 (iv): the length-share `local_atol` branch.**
- (a) **Answered: it is gone** (since 06c). Close the question.
- (b) **And a new question about `atol` itself:** each call's `atol` is a share of the row's formed before the
  $1+z$ scaling, and it, not `rtol`, sets the declared error of about half the rows. Whether the row's absolute bound is
  meant to be $(1+z)\sum_i {\rm atol}_i$ is not stated anywhere Part D read (proposed
  `[08D-atol-share-is-formed-in-unscaled-units]`).

**Q4 (v): what `total_converged` means.** At 08's code it means *every Levin call met its own request*, and it says
nothing about `numeric_quad`, `atol`'s share of the bound, or cancellation.
- (a) **Keep it, and document that meaning**; a consumer reads `total_abserr/|total|` (and its own `atol`) for what the
  row met. The rows above stay converged.
- (b) **Redefine it at the row:** true iff `total_abserr ≤ max(rtol·|total|, A)` for a stated row bound $A$, with
  `numeric_quad`'s error and convergence inside it. Thousands of rows would turn unconverged unless $A$ is the scaled
  `atol` bound; a code change to `QuadSourceIntegral`, then a census.
- (c) **(b) with the requests changed:** pass each call a share of `rtol·|total|` where the row cancels, so the row meets
  `rtol`. The cost of re-requesting is not measured.
- The node-limited, stopped-leaf and floor-limited classes are what keeps the 20 calls unconverged; whether any of them
  should count as converged is part of this choice (06m's within-request class is empty).

**Q5: is `rtol = 1e-7` right for accuracy?**
- At 08's code `1e-7` gives up, on Levin-dominated rows, at most 0.023 of its declared error against `1e-8`, and no
  referenced call is dishonest at either. The rows that move beyond 1e-7's error are `numeric_quad`'s, unreferenced
  (proposed `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]`).
- Options: keep `1e-7`; move to `1e-8`; or keep `1e-7` for the Levin calls and measure `numeric_quad` first.
- Cost is not an argument either way (README §5 rule 4).

**Part D's proposed issues** (`docs/levin-phase-floor/08/factfinding/issues.md`), to be ruled with the answers:
`[08D-atol-share-is-formed-in-unscaled-units]` (Q4 (iv) (b)); `[08D-total-converged-does-not-speak-for-numeric-quad]`
(Q4 (v)); `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` (Q5); `[08D-cap-call-is-floor-limited-past-the-cap]`
(L2, Q4 (iii)). **The issues that close or narrow on the answers** (the prompt's header):
`[06m-calls-flagged-unconverged-within-their-request]`, `[07c-stopped-leaf-declaration-overstates]` and
`[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`, with G2's L2 as reopened.

**The user's answer, 2026-12-08** (Decisions, **G3**): the recommendation below, as given. The user: *"I accept yout recommendations for the G3 questions"*.

**The orchestrator's recommendation** (not a decision):
1. **L2: (a), close it.** The cap binds one call of 144,741 at `1e-8` and none at `1e-7`, and depth does not help it.
2. **Q4 (iii): (a),** 20 as a cost guard with the present rule, its basis written into the constant's comment (a
   small code change). Fold `[08D-cap-call-is-floor-limited-past-the-cap]` into the closing of L2, not opened.
3. **Q4 (iv): (a) and (b).** Close the `local_atol` question; open `[08D-atol-share-is-formed-in-unscaled-units]` and
   decide what absolute bound a row requests before Q4 (v) is settled, because it sets the declared error of most rows.
4. **Q4 (v): (a) now, (b) after Q4 (iv)'s `atol` question.** Document what `total_converged` means today; open
   `[08D-total-converged-does-not-speak-for-numeric-quad]`. **Close `[06m-calls-flagged-unconverged-within-their-request]`**
   (its class is empty at 08's code). **Narrow** `[07c-stopped-leaf-declaration-overstates]` to its one census call and
   `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]` to its 400 / 264 rows, both for the row-level
   prompt that (b) would be.
5. **Q5: keep `1e-7`** for the Levin calls; open `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` with
   references for its 49 rows as the next step.

### 2.5 Gate G4: the row's bound and its flag, and the evidence after 09's Part A

*Written up 2026-12-10 by the laptop orchestrator, after 09's Part 0 and Part A (prompt 09 §1–§2;
`docs/levin-phase-floor/09/`). The questions are the user's to answer. The orchestrator's recommendation is at the end,
apart from the evidence.*

**What ran.** Part 0 rebuilt A3 v2's scratch copy at `var/levin-phase-floor-09/a3v2_copy/` on the Mac Studio. Its four
shards differ from the retired copy's SHA-256 only in SQLite's version number at header offset 96 (3054001 against
3053004), and setting those bytes back reproduces every retired hash. `certify_copy.py` passed (3,411,578 rows) and the
fingerprint is `0e32f24a…`. The copy is registered and not retired. Part A worked from 08's census index for every row,
replayed a stratified sample of 858 units under each candidate, replayed `numeric_quad` with scipy's `full_output` on
all 6,960 units that have it, took references for 98 seam rows, and re-ran the 664 cancelling rows at `rtol`/$C_{\rm sum}$
(the user's choice of divisor). Every replay at 08's settings equals the census. The orchestrator's review re-counted
every table from the index, re-drew every sample, and re-ran units at 08's settings and under each candidate, all equal
(`docs/levin-phase-floor/09/orchestrator_check/`).

**The evidence.**
- **Q-A, the row's absolute bound** (tables 1 and 2). Today each call's `atol` is a share of `1e-32`, formed before the
  $1+z$ scaling, so a row's stored bound is $A_{\rm row} = (1+z)\sum_i {\rm atol}_i$: `1e-32` on the unscaled integral,
  which is the scale `DEFAULT_QUADRATURE_ATOL` was chosen on.
  - **(a) As now.** `total_abserr ≤ rtol·|total|` on 3,097 rows at `1e-7` and 1,576 at `1e-8`; between that and
    $A_{\rm row}$ on 5,245 and 6,753; above both on 938 and 951 (the cancelling rows and those `numeric_quad` sets).
  - **(b) Shares in stored units** (each share ÷ $1+z$). It changes the request of a call in 8,084 and 8,521 rows. On the
    sample the rows mostly still miss the new bound (60 R2 rows: 34 and 35 still miss it). Cost 0.76–0.96× in the lower
    four bands, up to 1.33× at the top.
  - **(c) `rtol` alone on group calls** (`atol` a float-min guard). It changes 5,674 and 6,083 rows. On the sample's R2
    rows it does what it asks: 50 of 60 and 48 of 59 now meet the row test. Cost 1.01–1.44× at `1e-7`, up to 2.14× at
    `1e-8` in the top band.
  - Under (b) or (c), **9 sample group calls that converged no longer converge** (8 under both), and none go the other
    way. **Every referenced call stays honest under every candidate**, as the 210 `atol`-decided referenced calls were at
    08 (G3).
- **Q-B, a row-level flag** (table 3; rows marked false at `1e-7` / `1e-8`, of 9,280):

  | flag | what it tests | false |
  |---|---|---|
  | F1, today | every group Levin call met its request | 1 / 17 |
  | F2 | F1, and `numeric_quad`'s `quad` returned no message | 1 / 23 |
  | F3 (a) | `total_abserr ≤ max(rtol·|total|, A_row)` with today's bound | 938 / 951 |
  | F3 (b), F3 (c) | the same with the bound of (b) or (c), on today's values | 5,423 / 6,831; 5,049 / 5,972 |
  | F4 | F1 ∧ F2 ∧ F3 | as F3, +3 at `1e-8` |
  | F5 | F1 and the analytic route's flag | differs from F1 on 1,205 / 1,212 |

  - `quad` returned a message on six `numeric_quad` sub-intervals, all at `1e-8` (one subdivision limit, five
    round-off). Production calls it without `full_output`, so no row records it.
  - **F5's difference is not the analytic route's Levin calls,** which converged on every one of those rows. It is
    `_three_bessel_quad`'s test, which feeds `metadata["analytic"]["converged"]`. The analytic route is not in `total`.
  - **On the 49 fully referenced rows** (all seam rows with no group call), 21 at `1e-7` and 15 at `1e-8` are not honest,
    and every flag marks them true (F3 (b) catches two at `1e-8`). Their error is `numeric_quad`'s (Q-C), which no flag
    sees.
- **The cancelling rows' remedy** (`rtol`/$C_{\rm sum}$, tables 3.4–3.5). None of the 664 met `rtol·|total|` before.
  - Afterwards 263 of 400 meet at `1e-7` and 157 of 264 at `1e-8`, for 1.15× and 1.24× their wall time.
  - **"$C_{\rm sum}$ bounds the factor needed" (prompt §2.3) is false on 26 and 38 rows**, where `atol` decides most of
    the error. Tightening `rtol` leaves it unchanged, and 0 and 1 of them meet.
  - **Where $C_{\rm sum}$ does bound it, 111 and 70 rows still fail**, because the calls' declared errors fall by less than
    their requests.
  - **20 totals that converged no longer do** (2 and 18); 18 of them meet `rtol·|total|` anyway.
- **Q-C, `numeric_quad`'s 49 rows** (table 4; three rows' references unusable at `1e-8`):
  - **the `1e-8` value is nearer the reference** on 43 of 46 usable rows;
  - **`1e-7`'s declared error does not cover its error** on 16 of 23 movers with no group call and on all 23 with one,
    up to 17.9×; at `1e-8` up to 58.6× (`3-983`);
  - **the control rows, which do not move between rtols, are dishonest too:** 14 of 49 at both rtols (up to 14.4×), so
    the understatement is not confined to the movers;
  - **in size the error is small:** where the declared error understates, the real error is at most about $10^{-6}$ of
    `numeric_quad`'s own value (9.6e-7 at `1-10791`, 8.4e-7 at `2-33322`). That is the size of the seam band's worst
    deviation in the tolerance sweep D1 accepted (8.26e-7). `quad` reported no message on any of them;
  - **the verdicts are fragile near the threshold.** A third reference rule in the review flips one control (`3-186`,
    0.991 → 1.067), within the reference's own error, and 22 scored values lie within their reference's error of the
    threshold.

**Q-A: what absolute bound does a row request?**
- (a) **Keep it, and state it:** `atol` bounds the unscaled integral, so a row's stored bound is $(1+z)\sum_i{\rm atol}_i$.
  Correct `DEFAULT_QUADRATURE_ATOL`'s comment, which says `rtol` binds. No value moves.
- (b) **Shares in stored units.** Most rows still miss their new bound, and some calls become unconverged; a census
  follows.
- (c) **`rtol` alone on group calls.** Rows that `atol` sets now meet `rtol` on their Levin part; some calls become
  unconverged; a census follows.

**Q-B: what does `total_converged` test?**
- (a) **F1, today's meaning,** documented (08a–08c did this).
- (b) **F4 with the chosen bound:** every group call met its request, `numeric_quad`'s `quad` reported no message, and
  `total_abserr ≤ max(rtol·|total|, A_row)`. This needs `numeric_quad`'s flag stored, a new column. Under Q-A (a) it marks
  938 and 954 rows false: the cancelling rows and those `numeric_quad` sets.
- (c) **(b), as separate columns** (`numeric_quad_converged`, `total_within_request`), with `total_converged` left as F1.
- **F5 belongs in none of them:** the analytic route is not in `total`. Its flag's docstring should name
  `_three_bessel_quad`, not "the analytic calls".

**The cancelling rows: re-request or report?**
- (a) **Report:** the row test of Q-B (b) or (c) marks them.
- (b) **Re-request at `rtol`/$C_{\rm sum}$:** this reaches about two thirds of them, never the rows where `atol` decides,
  and it unconverges 20 totals.

**Q-C: `numeric_quad`'s declared error at the seam.**
- (a) **Record it:** `numeric_quad`'s declared error understates its error at the seam, by up to about 18× at `1e-7`. The
  real error is about $10^{-6}$ of its value or less, and `quad` reports nothing. Close
  `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` on the references, and open the understatement as
  its own issue for a later campaign.
- (b) **Fix it in 09:** a better error estimate or a different rule for `numeric_quad`, measured first. This is new work
  that 09 does not have.

**Part A's proposed issues** (`docs/levin-phase-floor/09/measurement/issues.md`):
- A-1, `numeric_quad`'s error not bounded at the seam (Q-C);
- A-2, $C_{\rm sum}$ does not bound the factor needed;
- A-3, three unusable references;
- A-4, `quad`'s messages are not recorded (Q-B);
- A-5, tighter requests unconverge calls (Q-A (b), (c));
- A-6, the remedy falls short where $C_{\rm sum}$ bounds the factor.

**The user's answer, 2026-12-10** (Decisions, **G4**): the recommendation below, as given. The user: *"Yes, I accept all those recommendations."* It is written into prompt 09 §8.

**The orchestrator's recommendation** (not a decision):
1. **Q-A: (a).** `1e-32` was chosen on the unscaled integral, and every referenced call is honest under it. Neither (b)
   nor (c) makes any referenced call more honest: (b) does not reach its own bound, and (c) buys `rtol` on the Levin part
   at the price of unconverged calls. What is wrong today is that the bound is stated nowhere and its comment says the
   opposite. **Close `[08D-atol-share-is-formed-in-unscaled-units]`** when the code and comments state it.
2. **Q-B: (c).** Store `numeric_quad`'s flag and a row test against the stated bound as two columns of their own, and keep
   `total_converged` as F1, whose meaning 08a–08c documented. A consumer then reads three plain facts rather than one
   overloaded flag, and nothing that reads `total_converged` today changes meaning. Correct F5's docstring. **Close
   `[08D-total-converged-does-not-speak-for-numeric-quad]`** when it lands. The schema change is free.
3. **The cancelling rows: (a), report.** The row test marks them. **Close
   `[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]`** with it, because the row then says what it met.
   Don't open A-2 or A-6 as issues: they record why the remedy is not taken.
4. **Q-C: (a).** Close `[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]` and open A-1 as
   `[09A-numeric-quad-declared-error-understates-at-the-seam]`, not assigned and not on `handover`'s path: the error it
   hides is within what D1 accepted. Fold A-4 into Q-B's new column, and A-3 and A-5 into this write-up.
5. **Part C** is then R35 against R34 only. The new columns move no value, so no census is needed.

## 3. Active and unresolved issues

**At the campaign's close (2026-12-12)** every entry left in this section is assigned, and a line headed
**Assigned (2026-12-12)** in each says where: three to `handover`, three to error-bound completeness, five to
the Clenshaw–Curtis fallback campaign, nineteen to a Levin-accuracy campaign not yet planned, three to the one-loop
build (two of them since 2026-11-08) and five as inert. The section stays as their record; the index
(`docs/OPEN_ISSUES.md`) says where each one lives. Four closed at the close and are in §4.

- **[03-storefixtures-standin-pickle-and-exit-rows]** *(opened 2026-10-25 by prompt 03, its I3)* —
  `StoreFixtures` cannot carry A3 v2's objects as they stand.
  - `standin_pool`'s `StandinRef` and `_copy` serialise with standard `pickle`, which cannot carry
    a `GkSource`'s `NumericData`, a namedtuple bound as `_NumericData`
    (`ComputeTargets/GkSource.py:22`). So a stand-in pool on a real store fails at its first
    `GkSource` lookup. Ray uses `ray.cloudpickle`, which can.
  - `real_store_fixtures`' default `wavenumber_exit_time` rows carry `z_exit` only, and
    `TkNumericIntegration`'s constructor reads `z_exit_suph_e3`
    (`ComputeTargets/TkNumericIntegration.py:152`).

  **Impact:** none on 03, which worked round both inside its own harness
  (`docs/levin-phase-floor/03/scripts/harness.py`, and `build_real_store(replicated=…)`). The next
  harness on a real store (04) needs the same two workarounds.

  **Next step:** 04 reuses 03's harness. A change to `StoreFixtures/`, which is test-support code,
  is outside 01–04's remit.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): recorded as inert (index §3): test support; a trap only for the next stand-in pool on a real store, which no planned prompt builds. The user: *"Yes, I accept the table and all four decisions"*
- **[01-depth20-floor-eta-is-wrong-above-1e12]** *(opened 2026-10-25 by prompt 01, its I4)* —
  `docs/handover/a3-v2/findings/depth20_floor.py`'s $\eta(z)$ integrates from $z$ to $10^{15}$.
  - So it departs from the stored `eta_response` from $z \approx 1.2\times10^{13}$, and is
    negative above $10^{15}$.
  - **Impact:** none on findings §2.1 or on 01, which have no records there. It would give a wrong
    $F$ to anyone reusing it on seam rows.
  - **Next step:** a docstring note, or read the row's `eta_response` instead. It is a findings
    script, not this campaign's code.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): recorded as inert (index §3): a dated findings script, kept as written; a trap only if reused at seam rows. The user: *"Yes, I accept the table and all four decisions"*

- **[05a-t-phase-abscissa-rounding-remains]** *(opened 2026-10-26 by prompt 05a, its §6 agent's
  X2)* — $T$'s phase is evaluated at $z = {\rm expm1}(u)$ rounded to a double, which puts about
  $\varepsilon\tfrac{z}{1+z}|d\theta_T/du|$ of jitter into it. For $T$ that is the size of the floor
  05a removed wherever $z \gg 1$ (prompt 05a §0.1), and 05a's node-anchored remainder does not
  touch it.
  - **Measured** on 05's 39 rows, sampled in $u$ as `T_WKB` and the phase groups call it: under
    05a, σ_θ is 0.14–0.29 of the abscissa term in all 70 windows. In 14 windows at $z \gtrsim 10^2$
    it exceeds $0.1\,\varepsilon|\theta_T|$, at 0.10–0.22. Under the parent it is
    0.21–0.40 $\varepsilon|\theta_T|$. At $z < 1$, under 05a, it falls to 0.0025–0.0096.
  - **The node-anchored remainder's own residual** is smaller than this everywhere for $T$.
    Between table nodes it keeps $\varepsilon k|p_z|$, measured at up to
    $7.5\times10^{-3}\,\varepsilon|\theta_T|$ midway (05a's code log, observation 2). §6's
    windows sit at table nodes, so there it never binds (X5).

  **Impact:** an accuracy floor in $T$ of about $0.1$–$0.2\,\varepsilon|\theta_T|$ at $z \gg 1$.
  It has not been seen to drive the bisection: on 05's rows no Levin call moved under 05a. **Next
  step:** whether a phase evaluated in $u$ without an `expm1` round trip is wanted. That means a
  leading term in $u$, a producer-side change, so it falls to G1 Q3's 06+. `docs/levin-phase-floor/05a/wider/issues.md`
  X2; [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5a.2.

  **Narrowed 2026-11-01 by 06i** (`docs/levin-phase-floor/06i/issues.md`, `out/r0_jitter.txt`):
  - **In G's phase too, not only $T$'s.** On Z3's six cosmological-group calls at 06e's census tree,
    `theta_mod_2pi` carries white jitter about a least-squares smooth phase of
    σ ≈ $4.6\times10^{-17}|d\theta/du|$ (medians 4.58–4.73, range 3.2–6.5, $\times10^{-17}$),
    uncorrelated down to 16-ulp spacing in $u$. On sample 2, a G−q+r group with $q = r$, the two
    $T$ phases cancel bit for bit, and the jitter that remains is $G$'s.
  - **It floors any reference that samples the captured integrand.** At 06e's Gauss–Legendre node
    density its floor is 12× and 161× Z3's counting threshold on samples 1 and 13. Gauss–Legendre
    dropped both, at 96× and 1,760×. 06i's Filon references integrate the smooth phase instead,
    and on those two calls the census is honest (0.33 and 0.084).
  - **Impact, narrowed:** an undeclared, node-dependent term in every cosmological-group Levin
    call's integrand. Not seen to drive a Z3 violation: on sample 3 its contribution is below
    $10^{-4}$ of the excess. **Next step** unchanged, with one option added: a declaration of the
    term for cosmological groups, as 06h declares the abscissa term for the Bessel groups.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: the `expm1` abscissa, producer side. The user: *"Yes, I accept the table and all four decisions"*

- **[06c-budget-can-stop-on-a-pre-asymptotic-residual]** *(opened 2026-10-28 by prompt 06c,
  §1–§3, from its first code commit `79ae8c7`, never pushed)* — under one budget for the call,
  `_adaptive_levin` stops as soon as the summed error estimates meet the request, so one unresolved
  leaf can carry nearly the whole budget on a step-(4) residual that understates its error.
  - **Where seen.** `test_levin_quadrature.test_converged_flag`'s Gaussian bump,
    $e^{-400(x-1.1)^2}\sin(3\times10^4x)$ on $[0, 3]$, `atol` $10^{-10}$ (integral
    $2.1\times10^{-215}$): `79ae8c7` stops on 3 leaves, value $-8.563\times10^{-11}$, abserr
    $8.219\times10^{-11}$, `converged` — **dishonest by 4 %**. The leaf $[0.75, 1.5]$ at depth 2
    carries a residual of $8.2\times10^{-11}$; its halves' own error, $3.4\times10^{-12}$ and of the
    same sign, is not in it. The parent (`3f2a36d`), holding each region to a length share of
    `atol`, was honest ($-3.4\times10^{-12}$, abserr $1.9\times10^{-11}$). In `79ae8c7`'s
    LiouvilleGreen draws the dishonest `test_YJJ_log_singularity` cases flagged `converged` rose
    from 44 to 221.
  - **The mechanism.** The residual $|V_P - (V_L + V_R)|$ is $V_P$'s error only if $V_L + V_R$ is
    much better than $V_P$; before a leaf is resolved it is not. The same pre-asymptotic behaviour
    defeated the stall rule (06c §8).

  **Impact:** a declared error, and `converged`, that understate the true error, where the budget
  is met on a leaf still pre-asymptotic.

  **Narrowed 2026-10-28** by 06c's trust check one level down (its §8, the third amendment), in
  06c's code commit: each leaf's estimate is widened by its observed convergence ratio
  ($\max(\epsilon_P, \Delta_1)/(1-r)$), and a leaf with $r \ge 1$ is refined whatever the budget.
  The bump is now honest (abserr $8.5641\times10^{-11}$ against a true $8.5626\times10^{-11}$, a
  margin of $1.8\times10^{-4}$), and none of the 25 problems `test_levin_quadrature.py` drives is
  honest at the parent and dishonest under 06c. Not closed: the widening is a geometric
  extrapolation, not a bound; at the cap a spike's leaf found untrusted still declares
  $\Delta_1 + \Delta_2$ below its error (1.7× on two placements, 06c's log); a call whose budget is
  never met returns its capped leaves unchecked; and an error common to a leaf and its descendants
  is out of its reach (`[06b-moved-calls-declare-less-than-their-error]`). In 06c's 20
  LiouvilleGreen draws, 5 near-singular `test_YJJ_log_singularity` cases are honest at the parent and
  dishonest under 06c (true/reported 1.06–2.2, flagged converged), against 29 the other way; the
  test's own comments put that band's error in near-singular conditioning.

  **Narrowed again 2026-10-29** (06c's fourth and fifth amendments). Two readings of the remaining
  dishonesty were tested before the code was pushed:
  - **Round-off.** A noise level for the check, $\nu = 8uM$, cannot see the round-off that matters:
    on $e^{-x}\sin(10^6x)$ the leaves' differences are rounding of the phase *argument*
    ($u|\theta||V| \approx 5\times10^{-17}$), $10^5$–$10^6$ above $\nu$. A phase-scaled level,
    $\nu = 8u\,A\,P$ (b′), measured as a scratch variant, removes that cost (1,279 leaves → 1) but
    overstates the noise by $10^2$–$10^6$, and its declared $\nu$ made five converged calls
    unconverged (SinIntegral, the lstsq and direct-solve paths, 06c's tests 2 and 3). Round-off read
    as non-convergence costs work, not honesty.
  - **Item 1.** In the draws' `test_YJJ_log_singularity`, dishonest-and-converged cases are 44 at
    the parent, 228 under 06c and 225 under (b′); worst true/declared $8.1\times10^5$,
    $5.5\times10^5$, $2.6\times10^5$, all $(Y_0, J_2, J_2)$ at $\epsilon = 10^{-10}$. This dishonesty is
    **input conditioning**: the test's near-singular configurations, whose integral and reference
    lose conditioning, an error shared by a region and its pieces that no estimate inside the
    quadrature reaches. 06c reports it `converged` because the quadrature meets its own budget.

  06c ships with **no noise rule** (the user, 2026-10-29: *"Yes, please go ahead with (ii)"*).

  **Next step:** score 06c §5's X1 on A3 v2. The noise question, and whether `converged` should
  reflect input conditioning, wait for after 07.

  **Widened 2026-10-29** by 06d (`3d70db9`), which gave the Clenshaw–Curtis fallback its own
  round-off floor in place of eq. (151). In 06d's 20 draws, 203 `test_YJJ_log_singularity` cases,
  all $(Y_0, J_0, J_0)$ at $\epsilon \le 10^{-4}$, go from honest and unconverged under 06c to
  converged and dishonest under 06d: dishonest-and-converged 228 → 431 of 800, true/declared
  median 260, worst $8.1\times10^5$ (06d's log, Observations 1). Their true errors do not move
  (e.g. $1.283\times10^{-8}$ → $1.301\times10^{-8}$): under 06c the inflated eq. (151) floor,
  $10^{-5}$–$10^{-4}$, covered them by accident, not by an estimate of their error. The user
  landed 06d (Decisions, **06d lands**): *"The `test_YJJ_log_singularity` cases need looking at,
  but I am not clear whether this is a failure mode we expect to encounter in production."*
  **Next step, added:** establish whether production reaches this regime (A3 v2's
  configurations against these near-singular triangles) before deciding a remedy.

  **Narrowed 2026-10-30** by 06c's census, X1 (its C1, reworded by the Mac Studio review):
  `g-1e-7-0-14127` call 3 (`G−q+r`, low) returns 7 leaves, all trusted or floor-limited, and is
  1.375× its declared error; the leaf $[14.72, 28.12]$ at depth 1 ($r = 0.079$) declares
  $1.74\times10^{-37}$ against a true $2.39\times10^{-37}$. The error is reachable by refinement:
  with the request actually tightened (atol $10^{-42}$, rtol $10^{-9}$) the driver reaches the
  reference to $2.9\times10^{-4}$ of its error. So the trust check passed a leaf whose declared
  error was short, at $1.3\times10^{-4}$ of the call's request. 1 of 23 sampled calls
  (`docs/levin-phase-floor/06c/review.md`, finding 1; `06c/census/issues.md` C1).

  **Widened 2026-10-30** by 06e (`f4d8e17`). In 06e's 20 draws, 7 of the near-singular
  `test_YJJ_log_singularity` cases ($\epsilon \le 10^{-4}$) that were dishonest and unconverged under 06d
  are flagged converged under 06e: dishonest-and-converged 431 → 438 of the 560 near-singular cases,
  worst true/declared $8.1\times10^5$ under both, true errors unchanged; no case moves from honest to
  dishonest (06e's log, Verification, test 7; Decisions, **06e lands**). The next step is unchanged.

  **Narrowed 2026-10-31** by 06e's census, Z3 (its D2): sample 3, `g-1e-7-3-34370` call 4 (`G−q−r`,
  converged at depth 2 on 4 leaves), is 1.245× its declared error against a reference whose
  resolutions agree to 0.0083 of it; 06c's census code was 1.197×. The orchestrator's leaf breakdown
  (`docs/levin-phase-floor/06e/investigations/d3-leaf-values/s03.txt`): the leaf $[21.78, 25.84]$
  with $r = 0.507$ carries the error; $V_P - Q = 2.56\times10^{-34}$ of a true
  $4.30\times10^{-34}$, so the quarters sum is itself $1.7\times10^{-34}$ off and the error falls
  more slowly than $\Delta_1/(1-r)$ extrapolates. A pre-asymptotic leaf the trust check passed, as
  X1's; not the common error of `[06b-moved-calls-declare-less-than-their-error]` the census agent
  proposed. Returning the quarters sum would halve its error
  (`[06e-trusted-leaf-returns-its-coarsest-value]`).

  **Assigned in part (2026-10-31):** the trust check passing a slowly converging leaf on its
  extrapolation (06e's Z3 sample 3, $r = 0.507$; 06c's X1, $r = 0.079$) goes to prompt 06g with
  `[06e-trusted-leaf-returns-its-coarsest-value]` (Decisions, **06e follow-ups**). The near-singular
  `test_YJJ_log_singularity` class and the noise question stay here.

  **Narrowed 2026-11-03** by 06g's Part B. Z3's sample 3, the slow leaf at $r = 0.507$, is now
  0.037 of its abserr from the reference (06h: 1.241). V8's 12 sampled lost calls are within their
  abserr under $g$ on 11 of 12 (v03 1.20), while 06h is within on 9, reported converged. The cost of
  not trusting slow leaves is its own issue,
  `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`. **For the user:**
  whether the part assigned to 06g closes.

  **Narrowed 2026-11-03** by 06j's Part W, which closed
  `[06g-g-plus-r-rows-move-past-both-errors]` on this mechanism. On 22 referenced calls 06h
  reported converged and was 2.4–20.3× its declared error. Each time the error was carried by one
  leaf that 06h's trust test ($r < 1$) passed, at $0.258 \le r \le 0.671$ with
  $\Delta_1/\phi_P$ from 5.8 to $1.2\times10^7$. 06g's rule (b) refines every one of them, and 06g
  is within its error on all 22 (worst 0.071). That is more evidence that the part assigned to 06g
  is done; closing it is still for the user.

  **Narrowed 2026-11-20 by the user** (Decisions, **Closures 2026-11-20**): the part assigned to
  prompt 06g on 2026-10-31, the trust check passing a slowly converging leaf on its extrapolation,
  closes, on 06g's Part B and 06j's Part W above. What stayed here at that assignment stays open:
  the near-singular `test_YJJ_log_singularity` class (dishonest and converged on 438 of 560
  near-singular cases at 06e, worst true/declared $8.1\times10^5$, read as input conditioning),
  whose next step is still to establish whether production reaches those triangles; and the noise
  question recorded on 2026-10-29. 06m's noise clause has entered the trust check since; whether it
  answers that question is not re-scored here. The user: *"Yes, close the four issues."*

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to error-bound completeness (index §2): what remains is the near-singular `test_YJJ_log_singularity` class, input conditioning that no estimate inside the quadrature reaches, and the noise question. The user: *"Yes, I accept the table and all four decisions"*

- **[06e-cc-declared-phase-term-is-a-crude-proxy]** *(opened 2026-10-31 by the orchestrator, from
  06e's census, its D4, on the user's word)* — on the Clenshaw–Curtis fallback the
  declared-`theta_abserr` endpoint term (`_declared_endpoint_phase_err`) multiplies the caller's
  $\theta$ error by a proxy for $|p|$ at each endpoint taken from the integrand's scale, since the
  rule has no Levin antiderivative.
  - **Where seen.** 06e's census (`docs/levin-phase-floor/06e/census/out/cmd/55_report.txt`): over
    the floor-attributed Clenshaw–Curtis leaves (5,628 calls at `1e-7`, 7,326 at `1e-8`) it is
    99.4 % of the summed floor, against 0.46 % for $(n+4)uS$ and 0.06 % for the node term. The sum
    is weighted to the largest calls: per call it is the largest floor term on 2,493 and 2,785
    calls, against 2,644 and 3,216 for $(n+4)uS$ and 491 and 1,323 for the node term.
  - **Not measured:** how far above the true endpoint-phase error the proxy sits.

  **Impact:** where it dominates, a leaf is floor-limited at the proxy, so the call declares an
  error that size and may not reach a request its true error meets.

  **Next step:** measure the proxy against the true endpoint-phase error on a sample of the
  calls where it is the largest term, before any remedy.

  **Assigned (2026-10-31): measured by prompt 06f** (M2), with the node term, before 06g and 07
  (Decisions, **06e follow-ups**). 06f also measures whether adding the per-leaf terms in absolute
  value, not the proxy alone, is where the excess lies.

  **Narrowed 2026-10-31** by 06f's M2, on 20 declared-dominated analytic-block calls
  (`docs/levin-phase-floor/06f/out/results.md`, `m2_calls.csv`):
  - **The excess is about 6×, and it lies within a leaf.** The term $D$ is a median 6.0× (range
    1.07–21.2) the call's first-order response $|\delta I|$ to a phase error of the declared size
    (F5 fails, its rule asking for 10×).
    - The proxy itself is nearly honest: over $\tfrac12\sum_k|w_k||f_k|$ it is a median 1.05×.
    - Combining across leaves adds nothing: $\sum_\ell|\delta I_\ell|/|\delta I|$ has median 1.0
      (F6 fails). 18 of the 20 calls have one or two leaves.
    - So the factor is $\int|f|$ against $|\int f\,b'(\theta)|$ over a leaf.
  - **The declaration itself is the large factor.** The response to the *measured* phase error is
    a median $4.8\times10^{-4}$ of the response to the declared one, except where the declaration
    is too small (`[06f-theta-abserr-omits-the-product-rounding]`).
  - **The term never binds.** Over 06e's whole census, the declared term over floor-attributed
    Clenshaw–Curtis leaves reaches the request on 0 of 11,279 calls with a non-zero term, and 0.1
    of it on one (`06f/out/cmd/45_declared_vs_request.txt`). The impact line above was not observed:
    where the term dominates the floor, the floor is far below the request. Levin leaves' declared
    terms are not in the checkpoint's sums.
  - **What a remedy would have to do.** Per leaf, the signed first-order response
    $\sum_k w_k\,g'_k\,\texttt{theta\_abserr}_k$ gains the median 6×, from data the solve already
    holds. On 06e's census it would change no call's convergence.

  **Narrowed 2026-11-01** by 06h's census (its D3; Decisions, **06h Part B lands**): 06h's
  `theta_abserr` declares the abscissa's rounding and the group's evaluation, so the proxy now
  multiplies a larger declaration. On the analytic calls' floor-attributed Clenshaw–Curtis leaves,
  the calls whose largest floor term is the declared one rise 2,493 → 5,137 at `1e-7` and
  2,785 → 5,939 at `1e-8` (`docs/levin-phase-floor/06h/census/out/cmd/46`). It still binds nowhere:
  the declared term is at most 0.034 and 0.341 of a call's request, at least 0.1 on 0 and 2 calls.
  It reached a call's convergence once, through the round-off exit's premise
  (`[07-roundoff-exit-assumes-bisection-cannot-help]`), on a Levin root, not on this branch.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the `AdaptiveLevin` Clenshaw–Curtis fallback campaign (index §1.3). The user: *"Yes, I accept the table and all four decisions"*

- **[06h-platform-sin-cos-are-not-correctly-rounded]** *(opened 2026-10-31 by prompt 06h's code
  agent, its Observation 2)* — `LiouvilleGreen/bessel_phase.py` says, in `MAX_SUPPORTED_X`'s comment
  and `BesselPhaseFunction.sin_cos_theta`'s docstring, that the platform's `sin` and `cos` "were
  verified correctly rounded to 1e16" (`RECONCILIATION.md` §1). On the laptop (macOS, numpy 2.2.4)
  they are faithful, not correctly rounded.
  - **Where seen.** `docs/levin-phase-floor/06h/calibration/out/exp_relerr.txt`: on $10^5$ seeded
    arguments each, against mpmath at 30 digits, sin worst 0.840 ulp (arguments $10^{-2}$ to
    $10^{13}$) and 0.836 ulp ($|a|\le20$), cos 0.847 and 0.830, atan2 0.722; `math` and `numpy`
    bit-identical. About 4 % of points are above half an ulp.
  - **Not measured:** whether `EVALUATION_FLOOR` ($8u$, a measured floor) still covers a
    constituent's angle addition and its `c_nu_reduced` rounding at 0.85 ulp; the Mac Studio's libm.

  **Impact:** a docstring's stated basis is wrong. 06h's group declaration takes the library at two
  ulps and does not rest on it; the constituents' `EVALUATION_FLOOR` may.

  **Next step:** re-derive or re-measure `EVALUATION_FLOOR` against a faithful (not correctly
  rounded) library, and correct the three docstrings, when `bessel_phase.py` is next opened.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: a wrong docstring basis, and `EVALUATION_FLOOR` re-derived when `bessel_phase.py` is next opened. The user: *"Yes, I accept the table and all four decisions"*

- **[06h-builtin-sum-is-compensated-on-scalars]** *(opened 2026-10-31 by prompt 06h's code agent,
  its Observation 3)* — since Python 3.12 the builtin `sum()` adds a sequence of exact Python floats
  with Neumaier compensation, but not arrays or `np.float64`. A phase callable that sums with `sum()`
  can therefore return a scalar result and an array result that differ in the last bit, which
  `AdaptiveLevin.levin_quadrature._detect_vectorized()` forbids and its two-point probe cannot rule
  out.
  - **Where seen.** At 06h's parent, `BesselPhaseGroup.theta_abserr`'s scalar and array results
    differed at 2–18 of about 50 points on each of ten cells (06h's test 6 prints it); 06h replaced
    its sums. `BesselPhaseGroup.residual` and `theta_deriv`, which 06h's §0.3 leaves unchanged, still
    use `sum()`; on 2,000 points of each of the ten cells their results did not differ.
    `_coefficient_sum`'s docstring reasons as if the per-point sums were plain.
  - **Not measured:** other phase callables in the repository that sum with `sum()`.
  - **2026-12-30, `phase-arrays` prompt 01:** the source integral's phase groups
    (`ComputeTargets/phase_groups.py`) also summed with `sum()`, in `theta`, `theta_mod_2pi` and
    `theta_deriv`. They took no arrays until then, so nothing was wrong. Made to take them with
    `sum()` left in, they moved the last bits of two stored rows, in 9 and 8 columns. The compensated
    sum is now written out for arrays (`_signed_sum`), and a test compares the bits.
    `_sample_vectorized`'s docstring states the rule. What remains here is `BesselPhaseGroup.residual`
    and `theta_deriv`.

  **Impact:** at most a last-bit difference between the array and scalar samplings of $\theta'$ in
  a call the probe passed; not observed.

  **Next step:** replace `sum()` by a left-to-right sum in `residual` and `theta_deriv` when this
  module is next opened, with a bit-identity test on a three-residual cell; grep the other callables.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: a last-bit scalar/array difference, not observed. The user: *"Yes, I accept the table and all four decisions"*

- **[06g-node-limited-stop-can-end-a-call-refinement-would-converge]** *(opened 2026-11-01 by
  prompt 06g's code agent, its Observation 1)* — 06g carries the fallback leaves' node errors as
  $|\sum E|$, each leaf entering with $e'_i = \max(\text{res}, \phi_i - |E_i|)$ + truncation, and
  stops a call node-limited when $\sum e'_i$ meets its request and $\sum e'_i + |\sum E|$ does not
  (prompt 06g §0.2 (c)). On fallback cells far from the origin this loses a convergence the parent
  had.
  - **Where seen.** `docs/levin-phase-floor/06g/calibration/out/cells.txt`, its last section: four
    synthetic cells, $f = 1$ and a linear phase on $[x_0, x_0 + L]$ with $x_0 = 10^6$–$10^8$. The
    parent converges on all four; under 06g each stops node-limited and unconverged. For example,
    $\sin(x - 10^8)$ on $[10^8, 10^8 + 2]$ at rtol 1e-9: the parent ends at depth 0 with abserr
    1.32e-9 against a request of 1.42e-9; 06g ends at depth 0 with 2.15e-9.
  - **The mechanisms.**
    - *The combination.* $\max(\text{res}, \phi_i - |E_i|) + |E_i|$ exceeds $\max(\text{res},
      \phi_i)$ when the residual lies between $\phi_i - |E_i|$ and $\phi_i$. Where the $E_i$ do not
      cancel the call's error rises. On 06g's test 6 it goes from 1.18e-9 to 1.97e-9, against a true
      error of 1.17e-9.
    - *The stop.* It assumes bisection does not lower $|\sum E|$ (06f, on Z2's call). On these
      cells it does: the same call at rtol 3e-10 refines to depth 2, and $|\sum E|$ falls tenfold.
  - **How far.** None of the 4,320 Levin calls of 06g's LiouvilleGreen draws is node-limited.
    Production is not measured; 06g §5's V8 counts it on the census. Every result is honest.

  **Impact:** `converged` False on calls that refinement would converge, at a cost in accuracy the
  stop avoids paying.

  **Next step:** score 06g §5's V8 on the census, with each lost call's cause. Then, for the user:
  whether the node-limited stop needs a premise of its own, as the round-off exit has (stop only
  where the halves' $E$ would not lower $|\sum E|$), and whether the leaf's combination should
  stay a sum.

  **Ruled (2026-11-01):** 06g's Part B runs with §0.2 (c) as written, and V8 measures this on
  the census (*"run Part B as written and see what happens"*; Decisions, **06g Part A lands**).

  **Narrowed 2026-11-03** by 06g's census (C6): on A3 v2 the stop loses three calls at `1e-8`
  (`0-12783` #4, `0-33997` #4, `2-34662` #2), each just above its request, and none at `1e-7`.
  Every other convergence V8 loses is rule (b)'s
  (`[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`).

  **Evidence added (2026-11-30), from 07d's census** (`docs/levin-phase-floor/07d/review/final/newly_unconverged.md`):
  three group calls converged at 07c end node-limited at 07d at 1.0002–1.0006 of the request, the signed
  node-error term tipping them over: `h-1e-8-0-12720` #4, `h-1e-8-1-10926` #6 and `h-1e-8-3-38017` #4,
  on trees the $10\pi$ gate reshaped
  (28–72 route changes a call). None is referenced.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the `AdaptiveLevin` Clenshaw–Curtis fallback campaign (index §1.3). The user: *"Yes, I accept the table and all four decisions"*

- **[06m-levin-floor-misses-node-rounding-far-from-the-origin]** *(opened 2026-11-06 by the
  orchestrator on the user's word, from prompt 06m's code agent, its Observation 1)* — the Levin
  branch's round-off floor, eq. (151) plus the declared endpoint term, has no term for the rounding
  of the nodes themselves. The Clenshaw–Curtis floor has had one since 06d/06e. Where $|x|\,\theta'$
  is large, a node's rounding moves the phase by about $\theta'\,{\rm ulp}(x)$, and Levin leaves
  then carry $\Delta_1$ far above their floor.
  - **Where seen.** 06m's constructed cell `far(3e5)`: $\int_{x_0}^{x_0+4}[10^3\cos(0.7(x-x_0))
    \sin\theta + e^{-(x-x_0)}\cos\theta]\,dx$, $x_0 = 3\times10^5$, $\theta = 200(x-x_0) +
    3(x-x_0)^2$, rtol $10^{-6}$ (`AdaptiveLevin/tests/test_levin_trust_yardstick.py`, `far_cell`).
    - The Levin leaf [300002.0, 300002.5] at depth 3 has $\Delta_1 = 1.159\times10^{-10}$ against
      $\phi_P = 3.05\times10^{-14}$ ($3.8\times10^3$×) at $r = 0.633$
      (`docs/levin-phase-floor/06m/calibration/out/cells.txt`, test 5).
    - The agent reports a Levin leaf [300001.875, 300002.0] at depth 5 at $1.3\times10^5$× and
      $r = 0.49$, from a scratch run not kept.
    - $\theta'\,{\rm ulp}(3\times10^5) \approx 1.2\times10^{-8}$ rad.
  - **How far.** The trust check refuses these leaves: $\Delta_1$ is far above $\nu_B$ and $r$ is
    not below 1/4. They are refined into fallback leaves, whose floor carries the node term, and the
    call converges honestly under both 06g's code and 06m's. So the floor understates on a leaf
    that is then not trusted. Whether A3 v2 has Levin leaves at $|x|\,\theta'$ this large is not
    measured. 06l's census did not find it: its Levin-parent firings reach $\Delta_1/\phi_P = 2.85$
    at most, but that counts only firings, not refused leaves.
  - **Not measured:** whether a Levin leaf that is never checked (a depth-0 call, or a leaf the
    budget accepts on its residual) can return such a floor as its declared error.

  **Impact:** none seen; every affected leaf is refused and refined, so no declared error is
  known to understate. A Levin leaf at large $|x|\,\theta'$ whose residual meets its share of the
  budget without being checked could declare too small an error.

  **Next step:** kept open to see whether it is reproduced (the user, 2026-11-06). 07's and 08's
  censuses can count Levin leaves with $\Delta_1/\phi_P > 10$, and returned Levin leaves at
  $|x|\,\theta'\,\varepsilon$ above their floor. If production reaches it, a node term for the Levin
  branch beside 06e's.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: the Levin solve's error model. The user: *"Yes, I accept the table and all four decisions"*

- **[07-cc-interior-nodes-shift-with-a-rounded-midpoint]** *(opened 2026-11-07 by the orchestrator
  on the user's word, from 07's §2 stop)* — `chebyshev_matrices` maps the nodes as
  ${\rm fl}((a+b)/2) + {\rm fl}((b-a)/2\cdot x_{\rm base})$ and, since 06e, pins the two end nodes.
  Where ${\rm fl}(a+b)$ rounds, every interior node moves by the same
  $\delta = {\rm fl}((a+b)/2) - (a+b)/2$, up to half an ulp of $x$, and a Clenshaw–Curtis leaf
  integrates a shifted copy of itself: an error of about $\delta\,(g(b) - g(a))$, $g$ the integrand,
  up to about $|g|\,{\rm ulp}(x)$ per leaf whatever $\theta'$ is. Splitting does not lower it.
  - **Its relation to 06e.** `[06c-chebyshev-end-nodes-miss-the-span]` is the same rounding seen at
    the two ends. A Levin leaf's value depends only on its end nodes, so pinning them removed it
    there. A Clenshaw–Curtis leaf samples every node, and its interior nodes still carry the shift.
    06e's signed node term $E$ measures it, from each node's actual displacement, so the floor
    accounts for it; nothing removes it.
  - **Where seen.** 07's §2.2 case (R) $c = 10^8$, $x_s = 0.7236\ldots$, $\omega = 0$, on $[0, 1]$
    (`docs/levin-phase-floor/07/investigations/cc-midpoint-shift/`, at §1's uncommitted module
    `13294b2a…`, saved there as a patch on `bd21bf23`). Every leaf's exact integral by the erf
    closed form at 60 digits; the leaves' errors sum to the call's.
    - The parent's leaves come from halving $[0, 1]$, so their ends are dyadic, ${\rm fl}(a+b)$ is
      exact and $\delta = 0$: true error $2$–$3\times10^{-17}$ at every rtol from $10^{-7}$ to
      $10^{-10}$.
    - 07's window edges $x_s \pm \sqrt{2\Phi_w/c}$ are arbitrary floats, and so is every leaf
      descended from them: true error $2$–$4\times10^{-16}$ at $2\pi$ and $32\pi$ at every rtol.
      The prediction $\delta\,(g(b)-g(a))$, summed over the Clenshaw–Curtis leaves, gives
      $+3.50\times10^{-16}$ against a true $+3.17\times10^{-16}$ ($2\pi$, $10^{-7}$),
      $-2.00\times10^{-16}$ against $-2.01\times10^{-16}$ ($32\pi$, $10^{-7}$) and
      $+3.11\times10^{-16}$ against $+3.61\times10^{-16}$ ($2\pi$, $10^{-10}$). Leaves with dyadic
      midpoints carry almost none.
    - At rtol $10^{-10}$ (request $1.4\times10^{-15}$, about $6\varepsilon$ of the integrand's
      scale) $\sum E = 3.49\times10^{-16}$ against a true $3.61\times10^{-16}$ at $2\pi$; it is what
      ends $2\pi$ and $8\pi$ `node_limited`, the case's failure at §2. At $10^{-9}$ and looser
      every rung converges, honest.
  - **Not established:** the rest of err − prediction (about a tenth of $\sum|{\rm err}|$ at
    $2\pi$, $10^{-10}$), presumably each node's own rounding; and how much of production's
    $\sum E$ is this shift. Production spans have arbitrary float ends, so the parent's leaves
    there already carry it.

  **Impact:** a floor of order $|g|\,{\rm ulp}(x)$ per Clenshaw–Curtis leaf, which $E$ accounts
  for, so declared errors stay honest (all 16 calls measured); a request near $\varepsilon|x||g|$
  cannot be met. It sets 07's §2.2 failure at $10^{-10}$, and on the dyadic $[0, 1]$ makes the parent
  look about ten times better than the window. At production's $10^{-7}$–$10^{-8}$ it is far below a
  request unless a total cancels by about $10^8$.

  **Next step:** a remedy for the user, after 07. A node map with no common shift, each node from its
  nearer end ($a + h(1 + x_{\rm base})$, $b - h(1 - x_{\rm base})$, $h = (b-a)/2$), leaves each node
  one independent rounding; it moves every Levin and fallback value, so it is a prompt with its own
  rehearsal pair. Or a leaf returns its value less $E$, not only bounded by it. Related:
  `[06e-node-errors-add-in-absolute-value]`.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the `AdaptiveLevin` Clenshaw–Curtis fallback campaign (index §1.3). The user: *"Yes, I accept the table and all four decisions"*

- **[07-cc-fallback-ignores-a-reversed-span]** *(opened 2026-11-07 by 07's Part A, its
  observation O1; first seen by the set-aside work)* — `_adaptive_levin_subregion_cc()` weights its
  Clenshaw–Curtis sum by $|b - a|$, so on a reversed `x_span = (b, a)` a fallback region returns the
  value of $(a, b)$, not its negative; a Levin region keeps the sign.
  - **Measured** at the parent (`bd21bf23`), $f = (e^{-x}, \cos 3x)$, $\theta = 2x$:
    `x_span = (1.0, 0.0)` and `(0.0, 1.0)` both give 0.7191774453594725.
  - 07's forced window path does not reach it: its `_oriented_cc()` keeps a reversed span's sign
    (07's log, deviation 4); on (R) at $8\pi$ the reversed span gives the negated value to
    $2\times10^{-19}$.

  **Impact:** none known. No production `x_span` is reversed; a caller that reversed one would get
  a wrong sign on every region the C2 gate sends to the fallback.

  **Next step:** sign the weight by the span's orientation, or refuse a reversed span at the
  facade; a small prompt, with a test on a reversed span through both branches.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the `AdaptiveLevin` Clenshaw–Curtis fallback campaign (index §1.3). The user: *"Yes, I accept the table and all four decisions"*

- **[07-cc-node-term-takes-one-phase-per-node]** *(opened 2026-11-07 by 07's Part A, its
  observation O7)* — the fallback's node term (`_cc_node_term_parts()`, 06e) takes one $\theta'$ per
  fine node, through the basis's `theta_prime_on_fine_grid()`. 07's generic interface lets a basis
  report several phases (`independent_phases()`, `independent_phase_rates()`), but a basis of more
  than one phase cannot hand the node term its own derivative per phase.
  - 07's test 9 (two phases) passes the larger $|\theta_i'|$ per node, an approximation
    (07's log, deviation 35); the test is honest with it.

  **Impact:** none in production: `_Basis_SinCos`, the only basis, has one phase. A multi-phase
  basis's fallback floor would be approximate in its node term.

  **Next step:** when a multi-phase basis is added, a node term summed over phases, each with its
  own $\theta_i'$ and amplitude.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): recorded as inert (index §3): a trap only if a basis of more than one phase is added; `_Basis_SinCos` has one. The user: *"Yes, I accept the table and all four decisions"*

- **[07-location-cuts-a-flat-stretch-at-every-zero-sample]** *(opened 2026-11-08 by the
  orchestrator on the user's word, from 07's Part B stop 1)* — a phase that varies, then is
  constant over an interval, then varies again, is not covered by Rule A (its variation over the
  span exceeds `SIX_PI`). Each exact-zero sample in the flat stretch is a root and a cut, so the
  stretch is integrated as one piece per scan spacing. The windows themselves are defined in phase,
  so the stretch already falls inside one window; only the bookkeeping of zeros is at fault.
  - The likelier form is not exact zeros: a rate that cancels to rounding gives samples of either
    sign, so spurious sign changes and brentq roots, which a rule on exact-zero runs would not see.
  - A rule treating a run of exact-zero samples as one flat stretch (its ends located, nothing cut
    inside) was put to the user and dropped: *"Yes, rule A alone, please."*

  **Impact:** none known. Within one Levin call the representation is fixed (QSI partitions the
  $z'$ range by regime), and no production phase is known to be flat over part of a span; were one,
  the cost would be the zero-rate case's, not its honesty.

  **Next step:** act if a caller produces one: a test with a partly flat phase, exact and noisy,
  then a rule for both.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): recorded as inert (index §3): no production phase is flat over part of a span, and the user dropped the rule at 07. The user: *"Yes, I accept the table and all four decisions"*

- **[07-equal-momenta-difference-group-beats-at-zero-frequency]** *(opened 2026-11-08 by the
  orchestrator on the user's word, from 07's Part B stop 1)* — where $G$ is smooth and $T_q$, $T_r$
  oscillate, the source splits into groups with phases $\theta_q \pm \theta_r$. On $q = r$ the
  difference group's phase is identically zero: the source's zero-frequency beat against the
  slowly varying Green's function, a case of the Kohri–Terada resonance (the user). It ends where
  $G$ becomes oscillatory, a boundary of QSI's partition. For $q \approx r$ its rate is about
  $c_s|q - r|$, so the group's value varies quickly across the diagonal, over a width set by the
  phase accumulated during $G$'s smooth stretch.
  - **Where seen.** R28's 26 `q-r` calls with $q = r$ (`[07-location-on-an-identically-zero-rate]`);
    each is smooth and integrated honestly by both R27 and R28.
  - The one-loop planning document
    ([`docs/one-loop-planning/resonance-scaffolding-v2/sigw-resonance-scaffolding.md`](../../docs/one-loop-planning/resonance-scaffolding-v2/sigw-resonance-scaffolding.md))
    treats the band $k = c_s(q + r)$; a search finds no treatment of this diagonal feature. The current design,
    [`ONE-LOOP-DESIGN.md`](../../docs/one-loop-planning/ONE-LOOP-DESIGN.md) §5, lists it as open (2026-12-31).

  **Impact:** none on the per-point integrals, which converge honestly. For the one-loop integral
  over $(q, r)$: a ridge along $q = r$, while $G$ is smooth, that the outer sampling has to resolve.

  **Next step:** the one-loop build's sampling design (the planning document's §2.4 and §5) to
  account for it.

  **Assigned (2026-11-08):** the one-loop build, which does not yet exist as a campaign, on the
  user's word: *"Record the resonance issues as belonging to the one-loop build and point at the
  planning document."*

- **[07-located-resonance-crossings-are-counted-not-stored]** *(opened 2026-11-08 by the
  orchestrator on the user's word, from 07's Part B stop 1)* — 07's location finds each crossing of
  the resonance in a Levin call and integrates its window directly, the inner integrator's guard
  that the planning document's §5.5 requires. `QuadSourceIntegral` stores only the count per call
  (§1.6), not where each point lies.
  - **Where seen.** R28's replay (all 470 calls that located a point, each bit for bit against
    R28): the 44 `G+q+r` calls locate one root each, 42 at $z \approx 10211.3179$ and 2 at
    $z \approx 275.0086$. These are the resonance $k = c_s(z)(q + r)$, with $c_s^2$ the model's
    `wPerturbations`: on `LambdaCDM(Planck2018)`, `wPerturbations` at those $z$ is
    $0.2500000000521$ and $0.02500000069861$, against $(k/(q+r))^2 = 0.25$ for $k = q = r$ and
    $0.025$ for $(10^5, 10^{5.5}, 10^{5.5})$. The model's $z_{\rm eq}$ is $3403.106$; both points give
    the same.

  **Impact:** none on the per-point integrals. The planning document's §5.1 locates the
  resonance by sweeping $z$; 07's located points are an independent check on that map, available
  per call only by replay.

  **Next step:** when the one-loop build's resonance scan exists, cross-check it against 07's
  located points, or store their $z$ if the scan needs them.

  **Assigned (2026-11-08):** the one-loop build, on the user's word, as the issue above.

- **[07b-large-raw-phase-calls-can-be-marginally-dishonest]** *(opened 2026-11-18 by the
  orchestrator on the user's word, from 07b's Part B log, Observations not acted on 2)* — on
  synthetic calls whose raw phase is large, converged calls can lie 1.0–3.0 times their declared
  error with no leaf the rate rules refuse.
  - **Where seen.** Part B's scans of $\theta = Ae^{\kappa x}$ with an atol (07b's log): at the
    parent, converged calls at 1.0–3.0× their abserr with $\theta$ up to $10^{11}$. Most had no leaf
    of node range above 10, so 07b's rules left them as they were (some moved, 1.09 → 2.04). With
    $\theta \le 3\times10^3$ none appeared; with $\theta \le 10^6$ some at 1.0–1.5 remained.
  - **Production reaches the range.** 07a's census records raw phases up to $4.1\times10^{12}$
    (group) and $8.9\times10^{12}$ (analytic) at a gated region's end, at $k = 3\times10^8$/Mpc
    with $z$ down to 0.1. No referenced production call shows it: U4's 190 at 07b, with $k$ up to
    $3\times10^8$, peak at 0.805 among converged calls, but none was chosen to look for it.
  - **The likely cause**, not measured: the undeclared rounding of a large raw phase in the endpoint
    terms, `[00-consumer-anchoring-floor]`'s kind (closed for $G_k$), not the leaf mechanism.

  **Impact:** possibly a marginal understatement, up to about 3×, on the largest-phase calls; not
  seen in production.

  **Next step:** reproduce on one synthetic call and attribute the excess (endpoint terms against
  leaves), then reference production calls at the largest raw phases. Not assigned. The user: *"Yes,
  items 6–8 as revised"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to error-bound completeness (index §2): a possible understatement of up to 3× at large raw phases, not seen on any referenced production call. The user: *"Yes, I accept the table and all four decisions"*

  **Note (2026-12-18), from `handover` prompt 26** (its `issues.md` I2; the user opened it as a note):
  production has now been seen doing what this issue expected. On QCD (prompt 24's Q-a store), 5
  referenced group calls lie 1.4–7.9× beyond their declared error, 3 of them failing and 2
  converged, at largest raw phases of $8.1\times10^9$ to $1.3\times10^{11}$ rad, all in the
  sub-interval below QCD's `T_LO` point ($z = 4.25\times10^7$). That is beyond this entry's "about
  3×". Each is at most 0.025 of its request and 0.0023 of its row's request. **Measured against
  FCC-only references** (`tools/filon_reference.py` route B at resolutions 1 and 2), whose scatter is
  0.30–2.93× the declared error on those 5; 3 of the 5 count. The cause is not attributed; at
  $10^{11}$ rad a double's spacing is $1.5\times10^{-5}$ rad. Records:
  [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md) Q2 and Q8 (e),
  [`qcd-levin/issues.md`](../../docs/handover/qcd-levin/issues.md) I2. Still with error-bound
  completeness.

- **[07c-stopped-leaf-declaration-overstates]** *(opened 2026-11-20 by the orchestrator on the user's
  word, from 07c's census agent's `issues.md` item 2, the Mac Studio review's observation 2 and 07c's
  Part B log, Observations 5)* — a leaf 07c's stop returns untrusted declares
  $\max(\text{residual}, \delta_1)/(1-r)$, which with $r$ near 1 can exceed its error by orders of
  magnitude.
  - **Where seen.** In 07c's census, `h-1e-7-1-14470` analytic #7 (J1, converged under both codes): a
    depth-3 untrusted stopped Levin leaf with $r = 0.99986$ declares $2.46\times10^{-20}$ from
    $\delta_1 = 3.5\times10^{-24}$, 0.998 of the call's abserr, 242× 07b's; the call is honest. 24
    acted analytic calls at `1e-7` have abserr above 2× 07b's.
  - **In the LiouvilleGreen draws** (07c's Part B): 26 calls converged at the parent are unconverged
    at the commit, each on its budget with no depth-20 leaf, abserr 2.1–162× the parent's; three
    attributed leaf by leaf to one stopped Clenshaw–Curtis leaf each, declaring
    $\max(\text{residual}, \delta_1)/(1-r)$ with $r$ 0.81–0.97 where the parent refined the interval
    into trusted leaves. None has a counterpart in the census.

  **Impact:** costs accuracy claims and, on the draws, `converged`; not honesty.

  **Next step:** a declaration for a stopped untrusted leaf measured against references, leaf by
  leaf. Not assigned. The user: *"Yes, those rulings stand"*.

  **Assigned (2026-11-21): prompt 08** (Decisions, **07d**), with what `total_converged` means: it
  costs accuracy claims and `converged`, not honesty, so it does not come before 08's measurements.
  07d reports what its estimate does to stopped Clenshaw–Curtis leaves (its §2.7 table 5) and does not
  fix it. The user: *"Yes, write 07d on that scope"*.

  **Evidence added (2026-11-30), from 07d's census** (`docs/levin-phase-floor/07d/review/final/newly_unconverged.md`):
  `h-1e-8-1-11248` #4 (G+q−r) is converged at 07c and unconverged at 07d at 5.46× its request, its abserr
  carried 0.899 by one chase-stopped trusted Clenshaw–Curtis leaf at depth 9 declaring
  $\max(\text{residual}, \delta_1)/(1-r)$ with $r = 0.99974$, 4.9× the request on its own.
  **Narrowed 2026-12-08 at G3** (Decisions, **G3**; §2.4; `docs/levin-phase-floor/08/factfinding/out/tables/D-conv.md`). At
  08's code one census call is held over its request by a stopped leaf: `h-1e-8-1-11248` #4 at 5.47× its request, 16
  stopped leaves, one carrying 0.897 of its declared error; without the stopped leaves' declarations it would meet its
  request. Three node-limited calls hold stopped leaves too, carrying at most 0.1 % of their error. No reference. Left
  for the row-level prompt that Q4 (v) (b) would be. The user: *"I accept yout recommendations for the G3 questions"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: declarations: tightness. The user: *"Yes, I accept the table and all four decisions"*

- **[07c-integrand-noise-above-the-cc-floor]** *(opened 2026-11-20 by the orchestrator on the user's
  word, from 07c's Part A `issues.md` items 1 and 3 and its Part B log, Observations 2)* — the
  integrand as evaluated carries a per-sample scatter that `_cc_roundoff_floor`, which models only the
  rounding of the sum, does not see.
  - **Where seen** (07c's Part A, `docs/levin-phase-floor/07c/measurement/out/d2/`). On the chase's
    Clenshaw–Curtis leaves the scatter is about $3$–$6\times10^{-12}$ of $|g|$; no `theta_abserr` is
    declared for these integrands. D2 classes 22,700 of 22,876 measured chase leaves
    noise-dominated. On R31's record every interpolatory rule disagreed with every other above the
    leaf's floor. Window pieces sit far above their floor: $s_{\rm CC}/\text{floor}$ median 484,
    against 0.36–1.5 on gate and chase leaves.
  - **It can escape both exits.** On 07c's synthetic test (b) at noise $2\times10^{-12}$ the commit
    stays unconverged with untrusted leaves at the cap whose differences exceed $4\nu_B$: above
    their floor, so the round-off exit is not considered, and not at the noise level, so the stop
    does not take them. At $10^{-12}$ the stop ends the chase.

  **Impact:** in the census, none seen: no unconverged call has its depth-20 leaves below a refused
  leaf. Elsewhere, a call can be chased to the cap on noise its floors do not declare.

  **Next step:** measure the integrand's sample noise in production and carry it into the
  Clenshaw–Curtis floor. Not assigned. The user: *"Yes, those rulings stand"*.

  **Assigned (2026-11-21): prompt 07d** (Decisions, **07d**; [`07d-six-pi-gate-and-cc-estimate.md`](07d-six-pi-gate-and-cc-estimate.md) §2.2): its size, source
  and structure (independent or not, and against the tables' knots), and a noise term in the
  Clenshaw–Curtis declaration, estimated from the leaf's samples or declared by the caller, chosen at
  07d's stop. The user: *"Yes, write 07d on that scope"*.

  **Evidence added (2026-11-24), from 07d's Part A** (`issues.md` items 3 and 4;
  `docs/levin-phase-floor/07d/measurement/out/tables/d_n.md`; the user: *"I am happy with your
  proposed rulings, so open them in this commit"*):
  - **The source.** On group leaves the scatter is `theta_mod_2pi`'s: the phase-predicted scatter is
    1.42 ≈ √2 of the measured, and the amplitude-predicted about $10^{-3}$ of it. The raw phase's own
    rounding is not the source.
  - **Its structure.** It is node-independent, with lag-1 autocorrelation −0.016.
  - **Its size.** $\sigma/|g|$ has median $2.75\times10^{-12}$ on group leaves and $5.6\times10^{-15}$ on
    analytic ones. Window pieces carry the most, at median $3.3\times10^{-10}$ (p90 $6\times10^{-8}$).
  - **What is declared.** Group calls declare no phase error. The analytic blocks' `theta_abserr`
    overpredicts their scatter by a median 4.1×.

  07d's fix adds a noise term, $4 s_{\rm own}$, read from the leaf's own Chebyshev coefficients. A
  declared phase error for group calls, from the composition that forms `theta_mod_2pi`, is not in it.
  This issue closes or narrows in 07d's records commit.

  **Narrowed 2026-11-30 by prompt 07d** (Decisions, **07d Part C**; `VERIFICATION.md` §7d). V93T10, code
  `2e6fee05`, adds $4 s_{\rm own}$ to the Clenshaw–Curtis estimate and to both floors, $s_{\rm own}$ read
  from the leaf's own Chebyshev coefficients (`standardChop`'s plateau, or the last 8 where it finds none).
  In 07d's census (`levin-phase-floor-07d-census-20261125T131837`) the declarations are honest where
  referenced (Z4 432 scorings, converged and dishonest only R2-28, which is not this issue's; Z6 24 of 24;
  diag5: 160 of 163 Clenshaw–Curtis leaves bounded on six calls, the 80 route-changed ones all), and the
  noise term sets the declaration on 84.8 % of 13,698,101 Clenshaw–Curtis solves. **What remains:**
  - **the sampled term overstates:** acted group calls' abserr is median 1.02× 07c's, p99 41×, maximum
    57,180× (`h-1e-7-2-33388` #0); 38 calls above 1,000×. It reads whatever stops the coefficients
    decaying, structure across table knots or a truncation tail where there is no plateau, as well as
    noise (Part A's item 5; Part B's log, Observations 6);
  - **it costs convergence:** six group calls newly unconverged in the census have every leaf
    floor-limited under it (`0-14051` #6 at both rtols; at `1e-8`, `0-14312` #5, `0-12660` #0,
    `0-12858` #0 and `0-33925` #0; declarations on
    unchanged Clenshaw–Curtis intervals up 3.5–8.5×; `docs/levin-phase-floor/07d/review/final/newly_unconverged.md`);
  - **the declared phase error** for group calls, from the composition that forms `theta_mod_2pi`, which
    the sampled term stands in for, is not written.

  **Next step:** a declared phase error for group calls, measured against the scatter (Part A's
  `d_n.md`), to replace or bound the sampled term; then the overstatement and the six calls re-scored.
  Not assigned. The user: *"Yes, those rulings can stand"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: a declared phase error for group calls. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-levin-own-declaration-understates-below-20pi]** *(opened 2026-11-24 by the orchestrator on
  the user's word, from 07d's Part A `issues.md` item 1)* — the Levin route's own declaration, before
  its trust check, understates on about a fifth of the band leaves in every band up to $20\pi$, all of
  them group leaves.
  - **Where seen** (Part A's table 3, `docs/levin-phase-floor/07d/measurement/out/tables/d_t.md`). 408
    band leaves understate, 348 of them with knots inside the leaf. The true error over the declaration
    has median 1.22, p90 72 and p99 326. After the trust check, 5 to 40 leaves a band still
    understate. Analytic band leaves understate on neither.
  - **Since.** Part A's v3 reference understates its own error on knotted leaves. On Part A′'s v4 and
    48-point references, under the trust check as the tree runs it with the ${\rm CC}_{93}$ fallback,
    no returned band leaf understates at $8$–$12\pi$ (07d §9.4.2). On v4 the declaration before the
    check is re-measured only on the visited band
    (`[07d-levin-declaration-at-making-understates-on-knotted-leaves]`).

  **Impact:** none seen on a returned leaf at $10\pi$ once the check acts. The declaration a Levin
  leaf carries into its check is not a bound.

  **Next step:** whichever campaign takes the Levin solve's error model. Not assigned. The user: *"I am
  happy with your proposed rulings, so open them in this commit"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: the Levin solve's error model. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-cc-fallback-does-not-split-at-table-knots]** *(opened 2026-11-24 by the orchestrator on the
  user's word, from 07d's Part A `issues.md` item 5)* — on heavily knotted group leaves the integrand
  has structure at the tables' knots. The Clenshaw–Curtis fallback samples across the knots and does
  not split at them.
  - **Where seen** (Part A). At the finest sampling, leaves labelled `G` (59) and group leaves with 5+
    knots (162) show structure, not noise: plateau185/LS is $6.2\times10^5$ and $8.6\times10^4$, and
    the shift test's spread is $2.1\times10^5$ and $1.1\times10^4$ times $s_{\rm CC}$. No coefficient
    plateau is found at 47 nodes, and the pieces between knots are each smooth. The candidates nest3N4
    and pairDecl bound them. The five other candidates understate on 5–7 leaves, all with 59–82 knots.
  - **Part A′** (tables 4b and 5, `docs/levin-phase-floor/07d/measurement-a2/out/tables/`). Splitting
    at the knots lowers ${\rm CC}_{47}$'s true error on about 76% of group leaves. ${\rm CC}_{93}$ is
    closer than $V_P$ on 515 of 516 group leaves with 5+ knots.

  **Impact:** accuracy and cost, not honesty. V93T10's estimate bounds these leaves as measured (07d
  §9.4.3).

  **Next step:** measure a fallback that splits at the known knots (the production edges) before it
  estimates, against V93T10, once `[07d-knot-readers-miss-the-three-bessel-sine-component]` is fixed.
  Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the `AdaptiveLevin` Clenshaw–Curtis fallback campaign (index §1.3). The user: *"Yes, I accept the table and all four decisions"*

- **[07d-analytic-phase-steps-at-its-2pi-wraps]** *(opened 2026-11-24 by the orchestrator on the user's
  word, from 07d's Part A `issues.md` item 6)* — on analytic leaves `theta_mod_2pi` shows step
  structure at its $2\pi$ wraps.
  - **Where seen** (Part A's table 1, `docs/levin-phase-floor/07d/measurement/out/tables/d_n.md`).
    Plateau47/LS is 1.7 and plateau185/LS 3.5, where white noise gives 1. The lag-1 autocorrelation of
    $\theta$ is 0.18. On analytic leaves with 1–4 knots the phase-predicted scatter exceeds
    $\sigma_g$ (1.9 and 1.3).
  - **Not measured:** the step's size against an analytic call's abserr.

  **Impact:** not measured. Analytic leaves understate under no estimate in Part A or Part A′.

  **Next step:** check `BesselPhaseGroup`'s reduction at the wrap, and measure the step against an
  analytic call's abserr. Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: `BesselPhaseGroup`'s reduction. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-route-a-qawo-cost-scales-with-k-and-span]** *(opened 2026-11-24 by the orchestrator on the
  user's word, from 07d's Part A `issues.md` item 7)* — Route A's QAWO cannot read analytic blocks at
  large $|K|$.
  - **Where seen** (Part A, `docs/levin-phase-floor/07d/measurement/out/refs/refs_projection_07d.json`).
    At $|K| \sim 10^7$ to $3\times10^8$, QAWO's panels of phase span at most $2^{12}$ rad (r1) and
    $2^9$ rad (r2), so they number $10^5$ to $8\times10^9$ per integrand. QAWO was dropped on 43 of the
    46 (Ra) and (Rt) Route A integrands' readings, and their references rest on FCC r1 and r2 alone.

  **Impact:** those references have one independent rule fewer. None was found wrong.

  **Next step:** for `tools/filon_reference.py`'s owner, a Route A rule whose cost does not scale with
  $|K|$ times the span. Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: reference tools, `tools/filon_reference.py`. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-f0-steps-where-the-nearest-table-node-switches]** *(opened 2026-11-24 by the orchestrator on
  the user's word, from 07d's Part A′ `issues.md` item 1)* — $f_0$ steps in value at each midpoint
  between table nodes, where the nearest node changes. This is a defect of the integrand, apart from
  the quadrature.
  - **Where seen** (Part A′, `docs/levin-phase-floor/07d/measurement-a2/out/repro/midjump_a2.json`;
    16 group leaves, 82 midpoints).
    - **The step.** $|f_0(x+u) - f_0(x-u)|$ has median $2.9\times10^{-15}$ of $|f_0|$ and max
      $1.6\times10^{-14}$, about 13 ulps at the median.
    - **A step, not a slope.** It is the same at 1, 4 and 64 ulps.
    - **Controls.** At knot-free points on the same leaves it is $9.5\times10^{-16}$ and
      $6.3\times10^{-16}$.
    - **Agreement.** A fit-based jump agrees: median $1.9\times10^{-15}$, max $5.2\times10^{-15}$.
    - **$f_1$:** no step is resolved.
  - **Effect** (table 5). The step is above 10× the control at 26–33% of the midpoints. Splitting at
    the knots, midpoints among them, lowers ${\rm CC}_{47}$'s true error on about 76% of group leaves.

  **Impact:** part of the knot structure the fallback sees. V93T10's estimate bounds it as measured.

  **Next step:** whichever campaign owns the tables' interpolation (the nearest-node evaluation). Not
  assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: phase precision: the tables' nearest-node evaluation. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-knot-readers-miss-the-three-bessel-sine-component]** *(opened 2026-11-24 by the orchestrator
  on the user's word, from 07d's Part A′ `issues.md` item 2)* — the knot readers do not see knots in
  the sine component of a three-Bessel J call.
  - **Where.** `tools/filon_reference.production_edges` and Part A's analytic reader walk `f[0]`'s
    closure. On the sine component, `f = [lambda x: 0.0, lambda x: -Levin_f(x)]`
    (`ComputeTargets/QuadSourceIntegral.py`, `_three_bessel_Levin`), `f[0]` has no closure. Both
    readers raise `TypeError`, and the knots in `f[1]` are never read.
  - **Size.** 706 of 1,464 analytic leaves, in every analytic stratum, on calls Y1–Y4
    (`docs/levin-phase-floor/07d/measurement-a2/out/repro/unknown_knots_a2.json`).
  - **Effect here.** v4 takes these leaves whole: 12 are unsettled (1.7%, against 0.6% for the others),
    and no verdict changes. V93T10 reads no knots.

  **Impact:** any tool that splits at knots inherits the gap.

  **Next step:** for `tools/filon_reference.py`'s owner. Not assigned.

  **On the name.** `adaptive_levin_sincos` integrates $f_0 \sin\theta + f_1 \cos\theta$. The calls with
  `f = [lambda x: 0.0, lambda x: -Levin_f(x)]` are the three-Bessel **Y** calls, and their component multiplies
  $\cos\theta$; "sine component" and "J call" above are misnomers. The identifier is kept.

  **Narrowed 2026-12-08 by prompt 08** (Decisions, **08 Part C**). Part A″'s extended reader
  (`docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py`) reads every component, `f[1]` included, and
  `ComputeTargets/QuadSourceIntegral.py` (code `51ed6f69`) supplies every three-Bessel call's knots from the objects it
  holds; X10 shows them equal on all 289,482 census calls. `tools/filon_reference.production_edges` and Part A's reader
  are unchanged, so a tool that walks `f[0]` alone still misses them. The user: *"Yes, go ahead with the issue rulings as
  recommended"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: reference tools, `tools/filon_reference.py` (production fixed at 08). The user: *"Yes, I accept the table and all four decisions"*

- **[07d-leaf-reference-understates-its-own-error]** *(opened 2026-11-24 by the orchestrator on the
  user's word, from 07d's Part A′ `issues.md` item 3, the addendum's `issues_add.md` item 5 and the
  orchestrator's check of v4)* — the leaf references 07d measured against can understate their own
  error.
  - **v4** (Part A′, `docs/levin-phase-floor/07d/measurement-a2/out/repro/second_ref_a2.json`). Of 84
    leaves where a declaration understates, 7 disagree with a 48-point Gauss–Legendre reference at 256
    and 512 panels a piece. They disagree by 1.11–2.29 $\epsilon_{\rm v4}$, so $\epsilon_{\rm v4}$ is
    0.44–0.90 of v4's own error there. Each has a large $\epsilon_{\rm v4}$ relative to the error it
    judges, or 68+ knots.
    - **Four of them are all of table 4's returned-leaf Levin understatements.** Every value agrees
      with the 48-point reference far better than with v4 (`out/tables/understate_ref2.md`).
    - **The cause.** The orchestrator's own 32-point reference (`orchestrator_check/myv4.out`) finds v4
      settling one doubling early where $\hat\sigma$ is large.
    - **Verdicts it decides.** It decides verdicts on (c) at $6\pi$, among them V93's, V93tail's and
      G's.
  - **The smooth-phase reference** (the addendum, `addendum/out/tables_add_supp.md`). On some
    band_20_32 group leaves at $6\pi$ its scatter exceeds the true error. For example,
    `band_20_32|group|1e-7#94` has scatter $3.3\times10^{-47}$, with $\epsilon_s$ $1.3\times10^{-46}$
    against a true error of $7.8\times10^{-47}$. Neither reference decides those leaves.
  - **Part A's v3** understated on knotted leaves (Decisions, **07d Part A stop**).

  **Impact:** a verdict on one reference can be a reference failure. 07d's choice of V93T10 rests on
  both references (07d §9.4.3).

  **Next step:** this campaign, for the reference rule any re-run uses: settle on a stricter rule where
  $\hat\sigma$ is large, and cross-check with a second rule. Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: reference tools. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-v4-cannot-reference-high-v-levin-leaves]** *(opened 2026-11-30 by the orchestrator on the
  user's word, from 07d's diag5 `log.md`, proposed issue 3)* — Part A′'s leaf reference v4, and its
  48-point Gauss–Legendre rule, cannot reference a Levin leaf whose phase variation is large: their
  stated error exceeds the call's error.
  - **Where seen** (`docs/levin-phase-floor/07d/diag5/`). On `h-1e-8-3-37337` #1, `h-1e-7-0-12977` #3
    and `h-1e-8-3-13905` #2, leaves of $V/\pi$ $10^3$ to $1.6\times10^8$, identical at 07c and 07d,
    carry stated reference errors up to $4\times10^{-23}$, far above the calls' errors. So the sum of
    leaf errors cannot be checked against the call's there; only the leaves that differ between the
    codes can.

  **Impact:** no verdict is wrong; a leaf-level account of a call with high-$V$ leaves is incomplete.

  **Next step:** a per-leaf reference by `tools.filon_reference` (Route A or B, as Part A′'s
  addendum's A.3 used per call), whose cost does not grow with $V$ as panel rules do; with
  `[07d-route-a-qawo-cost-scales-with-k-and-span]` for Route A. Not assigned. The user: *"Yes, those
  rulings can stand"*.

  **Evidence added (2026-12-01), from the orchestrator's check at 08's Part A stop**
  (`docs/levin-phase-floor/08/measurement/orchestrator_check/README.md`). Three trusted Levin leaves of two carrier
  calls (`h-*-1-14044` #1, `h-*-1-2167` #2; $V/\pi$ $5\times10^{10}$–$3\times10^{11}$, 249–375 knots) have
  $\delta_1 = 0$, so the trust declaration $D$ is 0; VKDV declares only $|K - Q|$ there, and the knot intervals' own
  errors sum to 50–70× that. No reference reaches them. Folded in on the user's word (*"Issues: fine"*).

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: reference tools. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-levin-declaration-at-making-understates-on-knotted-leaves]** *(opened 2026-11-24 by the
  orchestrator on the user's word, from 07d's Part A′ `issues.md` item 6)* — on the visited band, the
  tree's own Levin declaration at making understates widely on knotted group leaves.
  - **Where seen** (Part A′'s table 4, the "Levin own decl" column, `band_20_32v` rows). On group
    leaves with 5+ knots, 36–44 of about 100 understate at each $T$. These regions were untrusted and
    bisected, so nothing returned carries the declaration.
  - **Related:** `[07d-levin-own-declaration-understates-below-20pi]`, Part A's measurement on v3
    across the bands.

  **Impact:** none on a returned value. It bears on any change that would return a region without its
  check.

  **Next step:** with the Levin solve's error model. Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: the Levin solve's error model. The user: *"Yes, I accept the table and all four decisions"*

- **[07d-high-v-levin-leaves-understate-far-below-budget]** *(opened 2026-11-24 by the orchestrator on
  the user's word, from 07d's Part A′ addendum `issues_add.md` item 4 and the orchestrator's
  observation)* — Levin leaves at very large phase variation understate on their own, far below the
  call's budget.
  - **Where seen** (the addendum,
    `docs/levin-phase-floor/07d/measurement-a2/addendum/out/dissect_b.md`). On `R:a:W2-0-12977-5`,
    three regions with $V = 662\pi$–$1{,}530\pi$ have declaration over true error 0.0096–0.51 under
    the tree and every variant. Their errors are about $10^5$ below the call's budget.
  - **One call measured.** The frequency elsewhere is not measured.

  **Impact:** none on that call's honesty. The Levin route's declaration at large $V$ is not a bound.

  **Next step:** measure the class across the census's high-$V$ leaves, with the Levin solve's error
  model. Not assigned.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: the Levin solve's error model. The user: *"Yes, I accept the table and all four decisions"*

- **[08-blind-spot-unmeasured-where-leaf-references-reach-their-noise]** *(opened 2026-12-01 by the orchestrator
  on the user's word, from 08's Part A `issues.md` items 3 and 4, with the strata the user ruled on at Part A's
  stop)* — where the leaf references reach their own noise, the trust check's blind spot is not measured.
  - **Where** (`docs/levin-phase-floor/08/measurement/out/tables/t2b_accounting.md`; the log's deviation 12).
    Seven strata of 08's leaf sample end below the prompt's 40 scored leaves: `0|g|20-60` and `0|g|60-1e3`
    exhausted with none scored; `0|a|60-1e3` 6, `1-4|a|60-1e3` 5, `1-4|g|60-1e3` 14, `5-19|a|60-1e3` 11 and
    `unread|a|60-1e3` 7 of up to 144 drawn. In each, nearly every unscored leaf is undecided because v4's and the
    48-point rule's stated errors exceed $e'$ by 10 to $10^{13}$. The batch-3 rule (scored share at least 10 %)
    drew no third batch; the nearest was 9.7 %.
  - **Two leaves unreferenced:** v4's $\hat\sigma$ (Part A's v3 `chebfit`) raises an SVD failure on one-piece
    leaves at $V/\pi$ 654 and 953 (`0|g|60-1e3#133`, `unread|a|60-1e3#113`).

  **Impact:** the fix chosen at 08's stop rests on no measurement in these strata: analytic leaves at $V/\pi$
  60–$10^3$, and group leaves with 0–4 knots there.

  **Next step:** a leaf reference that settles below $e'$ at $V/\pi$ 60–$10^3$ (with
  `[07d-leaf-reference-understates-its-own-error]` and `[07d-v4-cannot-reference-high-v-levin-leaves]`), then
  the strata filled. Not assigned. The user: *"for now, just record these and move on"*; *"Issues: fine"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: reference tools. The user: *"Yes, I accept the table and all four decisions"*

- **[08-k-loses-to-q-on-three-bessel-cos-component-leaves]** *(opened 2026-12-08 by the orchestrator on the user's
  word, from 08's Part C f[1] measurement)* — on the trusted Levin leaves of the three-Bessel Y calls (amplitudes on
  `f[1]`, which multiplies $\cos\theta$; the prompt's "sine component") at 5–19 knots, the knot re-solve $K$ is less
  accurate than $Q$ more often than not, and VKDH5 returns $K$ there.
  - **Measured** (`docs/levin-phase-floor/08/review/sine/out/tables/tables_sine.md`, T1; 480 settled leaves): at 5–9
    knots $K$ closer on 37 and $Q$ on 47; at 10–19, 2 and 8; at 1–4, where $Q$ is returned, 25 and 46. On Part A's group
    and f[0] (J-call) leaves at 5–19 knots $K$ was closer more often (55 to 36 pooled; 11 to 4 on the J calls), which is
    the evidence $T = 5$ rests on.
  - **Honest throughout:** the value returned is bounded by the leaf's declaration on all 207 decided leaves (at most
    0.224). But on 12 leaves (3–6 knots) $D + |K-Q|$ alone understates, 1.11–9.16, and the declaration holds only through
    `budget_err`'s other terms (5.7–129 times $D + |K-Q|$). Not attributed.

  **Impact:** on the Y calls, VKDH5 gives up accuracy on leaves of 5–19 knots, within the declared error.

  **Next step:** a later prompt measures and chooses the value threshold by call kind (or component), with the 12
  leaves' declaration attributed. Not assigned. The user: *"Yes, go ahead with the issue rulings as recommended"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: declarations: the knot re-solve's threshold by call kind. The user: *"Yes, I accept the table and all four decisions"*

- **[08-analytic-knot-redeclaration-leaves-abserr-unchanged]** *(opened 2026-12-08 by the orchestrator on the user's
  word, from 08's rehearsal agent's `issues.md` item 1 and its census agent's item 3)* — most analytic calls whose leaves
  are re-solved on their knots keep a stored abserr bit-identical to 07d's.
  - **Measured:** in the census, 35,801 of 38,464 acted analytic calls keep their abserr bit-identical, though their
    49,179 re-solved leaves each add $|K-Q|$ to their declaration (per call, the largest $|K-Q|/D$: median 1.14, p90 39).
    In R34, 1,466 of 1,713 acted analytic calls keep their block record; 25 rows did not move although a call in each
    had a check (`docs/levin-phase-floor/08/rehearsal/out/knot_counts.txt`).
  - **Expected otherwise:** §1.1 re-declares every re-solved leaf, so a call's abserr should move unless $|K-Q|$ falls
    below the resolution of the call's sum, or unless the abserr is not the leaf declarations' sum. The re-solved leaves
    declare a median 0.005 of an analytic call's abserr.

  **Impact:** none on honesty seen (X4 holds); what the analytic call's abserr is made of is not shown.

  **Next step:** from the census records, $|K-Q|$ against the call's abserr and its other terms on the analytic leaves
  with a knot check. Not assigned. The user: *"Yes, go ahead with the issue rulings as recommended"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: declarations: unexplained, honesty not affected. The user: *"Yes, I accept the table and all four decisions"*

- **[08-knot-redeclared-leaves-outside-x9]** *(opened 2026-12-08 by the orchestrator on the user's word, from 08's
  census agent's `issues.md` item 4 and the Mac Studio review's observation 4)* — re-solved leaves returned
  floor-limited are outside X9's population.
  - **Measured:** 76,867 re-solved leaves are returned floor-limited (`trusted` None, value kind "own"; group 70,472, J
    3,126, Y 3,269). On K0 their declaration was checked to include $|K-Q|$. Nine of them record no declared resolution
    (NaN), in calls unconverged under both codes (`h-1e-*-0-14051` #6, `h-1e-8-0-14312` #5).

  **Impact:** X9's statement covers trusted leaves only; these are counted, not scored.

  **Next step:** X9's check extended to floor-limited re-solved leaves, and the nine NaN records explained. Not
  assigned. The user: *"Yes, go ahead with the issue rulings as recommended"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to Levin accuracy after `levin-phase-floor` (index §1.26), a campaign not yet planned; its group there: declarations: a check not extended, and nine NaN records. The user: *"Yes, I accept the table and all four decisions"*

- **[08-quadsource-knots-read-through-private-attributes]** *(opened 2026-12-08 by the orchestrator on the user's word,
  from 08 Part B's log, observation 2)* — `QuadSourceIntegral` reads the integrand's knots through attributes the objects
  keep private.
  - **Where:** `_phase_group_knots` and `_three_bessel_knots` read `PrimitivePhase._spline` and `._leading`,
    `TkSourceFunctions._friction_F`, `ZSplineWrapper._spline` and the Bessel objects' `_corrections`, as 08's readers
    do. An object without the representation contributes no knots, without an error (Part B's deviation 4).
  - **Checked so far:** X10, every census call's list equal to the readers' (289,482 calls).

  **Impact:** a production object of another shape would give a short knot list silently, and the fix would not act
  where it should.

  **Next step:** a public knot accessor on each class (beside `z_samples`), and `QuadSourceIntegral` reading it. Not
  assigned. The user: *"Yes, go ahead with the issue rulings as recommended"*.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to `handover` (index §1.1), on its path: D1 and D2 change `PrimitivePhase`, `TkSourceFunctions` and the $G_k$ spline; if a private attribute's shape changes, the knot list shortens silently and 08's knot fix stops acting. A public knot accessor belongs with D2, or D2 checks X10 again. The user: *"Yes, I accept the table and all four decisions"*

- **[09A-numeric-quad-declared-error-understates-at-the-seam]** *(opened 2026-12-10 by the orchestrator on the user's word at G4, from 09's Part A `issues.md` A-1)* — at seam rows `numeric_quad`'s declared error, scipy `quad`'s estimate with `limit=100`, does not bound its error against a reference, and `quad` reports nothing.
  - **Measured** (`docs/levin-phase-floor/09/measurement/out/tables_09.md` table 4; references `quad` at `epsrel` 1e-13 with `limit` 10000, and composite Gauss–Legendre). Honest means $|V - s\sum{\rm ref}| \le E$, with $E$ the row's scaled `numeric_quad` abserr:
    - movers with no group call: 7 of 23 honest at `1e-7`, 13 at `1e-8`;
    - movers with one: 0 of 23 at `1e-7`, 22 at `1e-8`;
    - controls, which do not move: 35 of 49 at both rtols;
    - largest err/E 17.9 at `1e-7` (`2-33322`), 58.6 at `1e-8` (`3-983`), 14.4 on a control (`3-195`).
  - **Size:** where it understates, the real error is at most about $10^{-6}$ of `numeric_quad`'s own value (9.6e-7 at `1-10791`). That is the seam band's worst deviation in the tolerance sweep D1 accepted (8.26e-7).
  - **Not seen by any flag:** no C-ref sub-interval reached `quad`'s limit, and one reported round-off and is honest. So `numeric_quad_converged` (09 Part B) cannot catch it.
  - **Fragile at the threshold:** a third reference rule flips one control (`3-186`, 0.991 → 1.067) within the reference's own error, and 22 scored values lie within their reference's error of the threshold.

  **Impact:** a seam row's `total_abserr` can understate its quadrature error by up to about 18× at `1e-7`, though the error is within what D1 accepted for that band.

  **Next step:** a better error estimate or rule for `numeric_quad` at the seam, measured first. Not assigned; not on `handover`'s path. The user: *"Yes, I accept all those recommendations."*

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to error-bound completeness (index §2): `numeric_quad`'s declared error at seam rows does not bound its error; ruled off `handover`'s path at G4. The user: *"Yes, I accept the table and all four decisions"*

- **[06-time-integrals-must-reach-late-resonances]** *(opened 2026-10-27 by the orchestrator,
  from the user's decision on 06's P1, Decisions **06 P1** and **07 scope**)* — the time integrals
  must run late enough to include the QCD crossover and $e^+e^-$ annihilation, for the
  configurations that resonate during them.
  - **Why it matters.** A triangle resonates where $c_s(z_*) = 1/\Sigma$. During the QCD crossover
    and $e^+e^-$ annihilation $c_s$ dips below $1/\sqrt3$, so some configurations resonate then,
    and the stationary points can coalesce in caustics there.
  - **Why not in 07.** It changes the physics range of the integral, not how the integrator
    handles it. 07's advance location of the stationary points makes it possible to see which
    configurations need it.

  **Impact:** an integral that stops before its configuration's resonance omits the term the
  signal is expected to come from. Not measured.

  **Next step:** a separate physics prompt, after 07 (the user, 2026-10-27). Its scope is set
  when it is written: which integrals, in which model, and how late is late enough.

  **Narrowed 2026-12-31:** the impact and "how late" are measured
  ([`SOURCE-LATENESS.md`](../../docs/one-loop-planning/SOURCE-LATENESS.md)). The need depends on the narrowest
  feature in the primordial spectrum: $k/(aH) \approx 10^3$ gives 1 % in $P_h$ for a smooth one, and a bump of
  width 0.01 or less needs one to three decades more. A rule is proposed in
  [`ONE-LOOP-DESIGN.md`](../../docs/one-loop-planning/ONE-LOOP-DESIGN.md) §3. **Still open:** the user's word on the
  rule, and building it, in the one-loop campaign.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to the one-loop build (index §1.25), which is not yet a campaign: which configurations need the QCD crossover and $e^+e^-$ annihilation in range is the one-loop sampling's scope. The user: *"Yes, I accept the table and all four decisions"*

- **[06-s2-window-metric-floors-on-phi-t-structure]** *(opened 2026-10-27 by prompt 06, its §6
  agent's W4)* — 04's φ metric, the RMS residual of a degree-4 fit over 9 consecutive samples,
  measures $\varphi$'s own shape wherever that exceeds the storage noise. So a rule bounding the
  new $\sigma$ by $10^{-3}\sigma_{t_5}$, which presumes $\sigma_{t_5}$ is noise, fails there.
  - S2 failed in 2,115 of 12,862 $T$ windows, all at $z \ge 1.75\times10^7$, where $|\theta_T|$ is
    0.05–1,500 rad. There $\sigma_s/\sigma_{t_5}$ = 0.952–1.04, identical in both trees, and
    $\sigma$ is 1.7e-12–1.7e-10 rad, 5 to $1.5\times10^7$ times $\varepsilon|\theta|$.
  - In the other 10,747 windows $\sigma_s/\sigma_{t_5}$ has median $3.8\times10^{-5}$.

  **Impact:** none on 06's code: the user closed `[02-consumer-phi-below-the-storage-granularity]`
  on S1 and S3 with S2 read this way. A later prompt that scores $\varphi$'s noise by this metric
  meets the same floor.

  **Next step:** a later noise metric differences against a reference $\varphi$, or bounds by the fit
  residual of an exact $\varphi$ on the same samples, rather than by $\sigma_{t_5}$.
  `docs/levin-phase-floor/06/wider/issues.md` W4.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): recorded as inert (index §3): a floor on what a metric may assert. The user: *"Yes, I accept the table and all four decisions"*

- **[06-ray-task-output-does-not-reach-the-launch-log]** *(opened 2026-10-27 by prompt 06, its
  rehearsal agent's P2)* — `_build_phase`'s disagreement warning and `_check_phase_sign` run inside
  Ray tasks, and in both rehearsal builds the launch log and `stdout.log` hold only the `Datastore`
  actor's output. No task printed anything in either build, so whether a task's `print` would have
  reached the launch log was not tested. The rehearsal agent searched Ray's worker logs under
  `/tmp/ray-sgk/session_*/logs/` instead (every count 0), which are not durable records.

  **Impact:** a check that greps a build's log for a warning, as 06's §8 stop did, may pass because
  the warning never reaches the log. The stationary-point fix above, and any production build that
  relies on a warning, meet this.

  **Next step:** show once, on a rehearsal build, whether a task's `print` reaches the driver's
  log; if not, record warnings in a durable place (a stored metadata field or a run-directory
  file). `docs/levin-phase-floor/06/rehearsal/issues.md` P2.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to `handover` (index §1.1), on its path: its next production build meets it: a check that greps the build's log for a task's warning may pass because the warning never arrives. One rehearsal shows it either way. The user: *"Yes, I accept the table and all four decisions"*

**04's other findings, not opened as issues** (`docs/levin-phase-floor/04/issues.md`):
- **I1**, the incomplete gate bounds, was resolved by prompt §8 on the user's decision.
- **I4**: `runregistrykit.begin` takes `git_head` from the script's directory. That is the package's
  documented behaviour, and the user chose the provenance it gives.
- **I5**, a `black` cache written outside the allowed area, is recorded as drift.
- **I7**, arm A matching X region for region, is recorded in §2.1.
- **I8** narrows `handover`'s `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]`.
- **I9**: mpmath's `from_float` swallows exceptions. That is a third-party behaviour, recorded in the
  log for the next harness that times out by signal.

**05's other findings, not opened as issues** (`docs/levin-phase-floor/05/{rehearsal,wider}/issues.md`):
- **W3 and W4,** that L1's tenfold clause presumes a row capped under $p$ and that R5's cap is a
  55-region chain, are about the rule. They are recorded with the verdicts (the log, and §2.1 H-anchor).
- **W5** narrows `handover`'s `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]`.
- **W6 and W7, and the one R9/R10 row that moved by 28× its error,** narrow `handover`'s
  `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]`. W7's cause was measured on
  2026-10-26, writing 05a: [`measure/convergence_kinds.py`](measure/convergence_kinds.py), output
  [`measure/out/convergence_kinds.txt`](measure/out/convergence_kinds.txt), recorded in that entry.
- **W8,** $c$'s regions on R1–R7 against 04's arm A, is descriptive. The trees differ in three
  ways that it does not separate.
- **W9:** 15 scipy `IntegrationWarning`s from production's numeric quadrature, 5 under $p$ and 10
  under $c$. No unit failed. Recorded in the log.

**06's other findings, not opened as issues** (`docs/levin-phase-floor/06/{rehearsal,wider}/issues.md`):
- **W1:** no tree after `dc9d28c` can open a store written before it, since the factories declare
  `theta_residual`. That is the standing rule (an old store is read at the SHA that wrote it); 06's
  §6 met it and the user chose route (B).
- **W2:** A3 v2's diagnostic `analytic_G_w`, `analytic_Gprime_w` and some `analytic_G_rad` values
  predate `1c19998`. No consumer reads them.
- **W3:** the prompt's "`z_init` null" premise was the laptop's error; the user ruled reading (I).
  Its open point is settled: `CumulativeTable.delta(z, z)` is exactly 0.0, so a pure-WKB value's
  second term in `_phi_samples` is exactly zero.
- **W5 and W6:** S4 fails on 5 of 39 rows (up to 10.8× `total_abserr`$_{t_5}$, `low-G-3`; `ctrl-low-1`
  moves by 2.5 % of its total) and S5 on 3 of 31 (`mid-G-3`, `mid-G-r-3` as in 05a's T4, and
  `mid-G-1`). Findings about the declared error, for G2's Q4 and Q5; whether
  `[06-levin-accepts-a-region-across-a-stationary-point]` causes any of them is not separated.
- **W7:** more phase-limited non-convergence under $s$ (`convergence_kinds.py`: at 1e-7 resolution
  14, bound only 32, phase-limited 23, against 05a's 18, 32, 17). For G2's Q4.
- **W8:** numerically seeded $G$ windows keep $\sigma_s$ of $2.1\times10^{-4}F$ at the median, about
  8× the window RMS of $\Delta\theta$ alone, against $0.27F$ before. Descriptive; S1 does not score
  them (prompt §9 point 4).
- **W9, W10, W11:** the re-run values against A3 v2 (17 single-cycle changes, all within
  $4\varepsilon|\theta|$ of a boundary), `Levin_z` moving on one row, and 15 scipy
  `IntegrationWarning`s. Recorded in the log.
- **W12:** `python -m runregistrykit store fingerprint` takes its fingerprinter from the main
  checkout's `runregistrykit.toml`, so it cannot fingerprint a store of a later schema from a
  worktree. Possibly RunRegistryKit's intended behaviour; recorded for its maintainers, not worked
  round.
- **The rehearsal agent's recurrences** of `[05-store-value-diff-compares-volatile-columns]`, of
  05's memo-counter swaps (25 rows), of `[04-roundoff-floor-can-be-infinite]` (26 rows with an
  infinite `total_abserr` in both stores) and of the readers' unseeded work lists, as in 05a.

**07's Part B findings, not opened as issues** (`docs/levin-phase-floor/07/{rehearsal,rehearsal/r29,census}/issues.md`):
- **The cross-check's 786 undecided calls** (class (c), 396 rows), where 07 and 06m each agree with
  themselves across rtols and disagree with each other beyond both errors. They are undecided for
  want of references. On V4's evidence the user attributes them to 06m's errors for the time being
  (*"these are undecided because we don't have references for them? If so, then yes, we attribute
  them to 06m's errors for the time being, on this evidence."*): V4 referenced 12 of them, and 06m
  fails all twelve by 356–$5.2\times10^5$×, while 07 is honest on 7 and 2.2–3.2× out on 5. A sample
  of references is for later (Decisions, **07 Part B stops 2–4**). Recorded in 07's log.
- **Lone-`G` minima:** 236 group calls per rtol locate 6 or 19 minima of $|\theta'|$ each, with λ
  about $10^{-7}$–$10^{-6}$; all converged, nothing measured wrong. Recorded in 07's log.
- **Rule A skips 64 analytic blocks R28 located,** not only the 26 `q-r` calls §B.7 expected, and
  §B.7's "equals R27" rule was wrong for the 4 that the guard catches (the note's §B.8).
- **The rehearsal agent's** `[07-location-on-an-identically-zero-rate]` (closed by Rule A), and
  recurrences of 05's classifier on job names and of the registry recording the launcher's
  repository; QAGS 4.9× its own estimate from the Gauss–Legendre sequence on the worst `q-r` call.

**Assigned here on 2026-10-25, held on their own boards** (README §1, §6.2 C5):
- `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]` — `handover` board §3;
- `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]` — `handover` board §3;
- `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]` — `handover` board §3;
- `[00-consumer-anchoring-floor]` — `GkTk-remedial` board; **closed there for $G$ on
  2026-10-26** by 05, on the user's ruling (its §4);
- `[02-consumer-phi-below-the-storage-granularity]` — `phase-representation` board, assigned
  2026-10-26 at G1 (Q3); **closed there on 2026-10-27** by 06, on the user's word (its §4).

**Measured here, not assigned:** `[04-roundoff-floor-can-be-infinite]` (`levin-refactor` board).
01 confirms whether it reaches A3 v2, and narrows it there.

**Ruled 2026-12-12, at the campaign's close** (Decisions, **Campaign close**;
[`orchestrator/closing-triage.md`](orchestrator/closing-triage.md) §8). The user: *"Yes, I accept the table and all four
decisions"*.
- The three on `handover`'s board **close there** (its §4):
  `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]`, the cliff gone at 08's code (§2.4, D-cap and
  D-atol); `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]`, the flag documented at 08a–08c and two row
  columns added at 09 (§2.5); and `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`, its question answered (the
  growth is not the fixture's).
- `[04-roundoff-floor-can-be-infinite]` **narrows** on `levin-refactor`'s board: at 08's code no row and no call stores an
  infinite error at either `rtol` (08's Part D, `D-conv.md`). It stays in index §1.3.

## 4. Resolved issues

Closed 2026-12-17 by a `handover` follow-up commit, on the user's word:

- **[05-store-value-diff-compares-volatile-columns]** *(opened 2026-10-26 by prompt 05, its §5
  rehearsal agent's P1 and P2)* — `tools/store_value_diff.py` compares every row column except a
  row's serial, its timestamp and the columns that name another row. So two builds of the **same**
  code cannot be reported value-identical, and prompt 05 §5.4 and §8 were worded as if they could.
  On R9 against R10, eight classes outside `QuadSourceIntegral` were reported not identical, while
  every value table of every class was bit-identical. Every differing column falls into one of four
  kinds:
  - wall-clock timings (`*compute_time`, `*RHS_time`);
  - `label`, which is the job name plus `datetime.now()`;
  - `GkSource.parents_digest`, a SHA-256 of the parents' **serials**
    (`ObjectFactories/GkSource.py`, `GkSource_parents_digest`);
  - the GkWKB residual-memo counters `rho_evals`, `rho_reused` and `stage_1_RHS_evaluations`, in 25
    of 3477 rows. The swaps go both ways within each $k$, which fits a per-worker memo.

  **Impact:**
  - the tool's exit code cannot certify `CLAUDE.md` rule 7's "every value outside the classes the
    change is meant to touch must be bit-identical". 05 needed a classifier script and the user's
    ruling (*"an incorrectly-worded prompt"*);
  - no same-code pair exists to show that the memo counters are scheduling noise and not the
    change. That is inferred from the pattern of swaps (P2).

  **Next step:** decide whether the tool reports such columns apart from computed values (named in
  `config/` or by the factories, keeping the infrastructure generic), or each use classifies its
  differences as 05's `classify_non_qsi.py` did. Then correct rule 7's wording if needed.
  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.1;
  `docs/levin-phase-floor/05/rehearsal/issues.md`.

  **Assigned (2026-12-12), at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md)): to `handover` (index §1.1), on its path: every value-changing `handover` prompt needs a `CLAUDE.md` rule 7 pair, and the tool's exit code cannot certify one; each pair since 05 has classified the four volatile kinds by hand (09's P3 did). Either a small tooling prompt names them in `config/`, or each pair keeps classifying. The user: *"Yes, I accept the table and all four decisions"*
  **Closed 2026-12-17** (`handover`, follow-up commits after prompt 24): the factories declare their volatile columns (`VOLATILE_COLUMNS`) and JSON keys (`VOLATILE_JSON_KEYS`), and `tools/store_value_diff.py` reports differences there apart (`volatile`, `volatile_only`), without making a row differ or the exit status 1; `--no-volatile` compares them as values. Declared: the wall-clock timings of ten classes, the datetime-stamped `label` of the seven classes `main.py` labels with `datetime.now()`, `GkSource.parents_digest`, and `QuadSourceIntegral`'s metadata keys `compute_time` and `elapsed`. These are the kinds prompt 24's `classify_diff.py` set apart. The fourth kind, the GkWKB ρ-memo counters, went with the ρ path in `handover` prompt 23. Rule 7's wording needs no change, since these are not computed values. **Not yet measured:** whether the list is complete. No same-code pair has been built; the first one will test it. Tests (t6) in `tools/tests/test_store_value_diff.py`.

- **[01-slow-group-leading-terms-do-not-cancel]** *(opened 2026-10-25 by prompt 01, its I1)* —
  $G$'s and $T$'s leading phases do not run at the same rate.
  - $G$'s leading phase runs on conformal time `tau`, at rate $1/H$
    (`GkSourcePolicyData.py:142`, `primitive_phase.py:291-310`).
  - $T$'s runs on the sound horizon `cs_tau`, at rate $c_s/H$ (`TkSourceFunctions.py:184`,
    `:205-236`).
  - So on `r == k` the "slow" group `G+r` has leading $d\Psi/dz = -k(1-c_s)/H$, not zero, and
    `G-r` has $-k(1+c_s)/H$. In radiation that is about $0.42$ against $1.58\,k/H$: slower by about
    3.7, not stationary. The exactly cancelling geometry would be $r = k/c_s$.

  **Impact:**
  - findings §2.2's *"cancel identically"* and README §0.2's *"cancel"* overstate this;
  - H-cancel's mechanism becomes a partial cancellation;
  - §2.7 layer 1(b), composing $(s_Gk + s_rr)\tau_s$, cannot give a zero coefficient while the
    factors use different primitives. That bears on G1 Q2.

  **Next step:** check `theta_deriv` of `G+r` and `G-r` numerically on one candidate row in 03.
  Then a correction note on the findings document, which is left as written.

  **Narrowed (2026-10-25, prompt 03, M5):** the numerical check is done, and the issue stands as
  written. At five abscissae of the `Gr` sub-interval on R1–R5, $|\theta'_{G+r}|/|\theta'_{G-r}|$
  is 0.26795–0.26885, against $(1-c_s)/(1+c_s) = 0.267949$ at $c_s^2 = 0.333333$: worst deviation
  +0.34 %. So `G+r` oscillates at about 0.27 of `G-r`'s rate, and the cancellation is not exact. R6
  and R7 (`q == r == k`) have no `Gr` sub-interval. What remains is the correction note on the
  findings document. VERIFICATION §3.2.

  **Closed 2026-12-12 at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md) §1). The correction it asked for is made: [`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md) §2.2 carries a dated correction note giving 03's measured rate ratio, 0.26795–0.26885 against $(1-c_s)/(1+c_s) = 0.267949$. Nothing else rests on the overstatement: G1 took H-anchor, and 05–06 removed the floor by re-anchoring, not by cancellation. The user: *"Yes, I accept the table and all four decisions"*

- **[05-b1-moves-stored-a3v2-totals-beyond-their-error]** *(opened 2026-10-26 by prompt 05, its §6
  agent's W1)* — `handover` B1's code ($p$: B1, without 05's change) moves A3 v2's stored
  `QuadSourceIntegral` totals well beyond their stored `total_abserr`. Under $p$ the row's
  `QuadSource` is recomputed in-process, and is bit-identical to the stored row at every stored node
  plus B1's 3 (L0, in all 109 units).
  - **36 of the 39 sampled rows** lie outside the stored error, by 5.2× (`ctrl-mid-2`) to 1.5e5×
    (`mid-G-r-3`).
  - **The relative change** runs from 5.7e-6 to 0.75 (R4). On `low-G-r-2` the total **changes
    sign**: stored −3.05e-24, $p$ +3.73e-23.
  - **03's rows** move by 84× (R6) to 1.21e4× (R1) their stored error.
  - **The three rows within error** are `low-Gqr-3`, whose stored error is infinite, and the two
    `NULL` controls, which are bit-identical.

  **Impact:** A3 v2's stored totals are pre-B1 values, and no row with a Levin sub-interval agrees
  with this tree within its declared error. It extends R8's change of up to 0.80 relative on one
  triple (`docs/handover/b1/r8/`) to A3 v2. It bears on `handover`, which owns A3 v2: whether A3
  v2 is rebuilt at B1 or later before any physics is read from it.

  **Next step:** that decision, for the user. The census-based findings (01, `A3-V2-FINDINGS.md`)
  read cost, not values, and are affected through the next issue instead.
  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.2;
  `docs/levin-phase-floor/05/wider/issues.md` W1.

  **Widened to the whole store (2026-10-27, prompt 06a's census, issues X3).** At the current code
  and `1e-7`, the total moves beyond the stored `total_abserr` on 6,187 of the 8,722 rows with a
  finite, non-zero stored error. It moves beyond 10× on 5,677 rows and beyond 100× on 4,818. The
  median is 286× and the largest $8.6\times10^5$× (`2-1524`). The relative change has median
  $1.2\times10^{-3}$ and maximum 42.6. 2,377 rows are bit-identical, mostly rows with no Levin call.
  05's $p$ units give the same size on their 38 rows, so the effect is B1's, not the census's. The
  next step is unchanged. `VERIFICATION.md` §6a;
  `docs/levin-phase-floor/06a/issues.md` X3.

  **Closed 2026-12-12 at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md) §1). The decision it waited on is taken: **superseded, and no physics is read from A3 v2.** Its stored totals predate B1 and every change of this campaign; the current tree cannot open it (its schema changed at 06 and at 09); and `handover`'s next production build replaces it. The user: *"Yes, I accept the table and all four decisions"*

- **[06b-premise-check-can-chase-a-flat-residual-to-depth-max]** *(opened 2026-10-28 by prompt
  06b, its §2 test 5)* — under 06b one LiouvilleGreen call of the 1,026 that moved runs to
  `depth_max`, chasing a step-(4) residual that does not fall with $h$.
  - **Where seen.** `test_3bessel_analytic.py`'s `test_JJJ` at seed 15, its second draw (J110,
    $(k, q, s) = (0.8743, 4.9331, 0.1827)$), phase group 3, `rtol` $10^{-10}$, order 12
    (`docs/levin-phase-floor/06b/calibration/out/lg_seed15_trail.txt`). The parent accepts
    $\log x \in [8.44, 14.84]$ at depth 2 through the exit (residual $3.5\times10^{-15}$, floor
    $2.2\times10^{-13}$) against its premise (halves/own 0.042). Under 06b the call goes from 6
    regions, depth 5 and 23 solves to 602 regions, depth 20 and 2,295 solves, with 56
    Clenshaw–Curtis regions at depth 20 in $[10.6797, 10.6904]$. `abserr` moves
    $2.636\times10^{-10} \to 2.634\times10^{-10}$, the value by $5\times10^{-11}$ relative,
    `converged` False under both; the test passes under both.
  - **The mechanism, as far as measured.** Along the ancestry of $\log x = 10.6797$ the residual
    stays at $1.2$–$2.2\times10^{-15}$ from depth 2 to 17 while the eq. (151) floor falls from
    $2.2\times10^{-13}$ to $7.8\times10^{-20}$. The premise passes $\tfrac12$ only at depth 4,
    where the floor is already below the residual, so the exit cannot fire again. Elsewhere the
    same flat residual collapses to $\sim10^{-21}$ once a region stops containing some point
    (depth 13 and 16 on two other ancestries). So something localised, which eq. (151) does not
    model, sets the residual. What it is is not diagnosed. The parent's exit had been accepting
    that real floor because eq. (151) at depth 2 happened to exceed it.

  **Impact:** cost (×100 solves on that call) and the cap, with no change to the value or the
  declared error. It bears on 06b §5's W4 and G2's L2. One call in 4,320 on the laptop's draws;
  A3 v2's rate is §5's to measure.

  **Next step:** score W4 in 06b §5. If calls reach the cap there, diagnose what sets the flat
  residual on one of them before any remedy.

  **Narrowed 2026-10-28** by 06b's census (W4 fails): on A3 v2, three analytic-block calls at
  `1e-8` failed the premise on 4–7 regions and then bisected to depth 20: `2-1704` Y1 (1,136
  regions, 640 at depth 20), `2-13964` J1 (31,885 regions, 21,840 at depth 20, 127,539 solves, 159 s)
  and `3-34987` J2 (14,293 regions, 6,960 at depth 20). None at `1e-7` (deepest 18); no unit over
  budget. **All three calls end `converged`**, their summed error 0.03, 0.53 and 0.28 of the request
  $\max(\texttt{atol}, \texttt{rtol}|v|)$: the depth was spent meeting per-region tests, each region
  at `rtol` against its own value, not the call's. Whether the residual is flat in $h$ on these
  calls has not been measured. Prompt 06c's single budget for the call bears on it directly
  (`[07-per-region-acceptance-misses-a-cancelling-total]`).

  **Assigned (2026-10-28): re-measured after 07.** 06c tried a rule that stops refining a leaf once
  splitting stops halving its error, and withdrew it after two stops: it misfires where the
  estimate is not yet trustworthy (before resolution; Levin leaves across a stationary point).
  The user: *"(A). Let's remeasure the stall question after 07"* (Decisions, **06c stall
  withdrawn**). 06c's census records each flat-residual call's ratio sequence for that
  re-measurement.

  **Narrowed 2026-10-30:** the flat residual is, on the evidence, mostly the end-node offset
  `[06c-chebyshev-end-nodes-miss-the-span]`: on 06c's census, 1,179 of the 1,222 deep Levin levels
  with residual above 10× floor do not tile, and pinning the end nodes stops the chase on 29 of
  30 sampled depth-20 calls; the one left holds a stationary point. Fixed at its source by 06e.
  **Assigned (2026-10-30): what remains goes to 07.** After 06e the cases left are 07's window
  leaves, whose error is flat (06d's node term, or a caller's `theta_abserr`, LiouvilleGreen seed
  0 call 15: 4.55e-12 against a request of 2.59e-12) and which 07 §0.2 (ii) keeps from being
  floor-limited. QUADPACK's rule, round-off detected when bisection leaves the error flat a set
  number of times, is 07's answer for them, measured on its stuck cases (07 §9 point 8; Decisions,
  **07 fourth stop**: *"Let's go for (b)"*).

  **Narrowed 2026-10-31** by 06e's census (Z2 and Z5 fail, its D1): outside the 720 rows one call
  reaches depth 20, `g-1e-8-0-33995` call 5 (`G−q+r`, $k = r = 3.14\times10^5$, $q = 10^5$),
  unconverged with 8,706 regions (8,600 Clenshaw–Curtis, 3,064 at depth 20), 105 s against 06c's
  9.2 s. Its floor, $1.333\times10^{-33}$ against atol $6.69\times10^{-34}$, is 06e's node term
  ($1.318\times10^{-33}$, of it $|E|$ $1.312\times10^{-33}$), with no declared-phase term. The
  node displacement $\Delta_k$ is set by the spacing of doubles at $x \approx 20$, not the leaf's
  width, so the floor summed over leaves stays where it is under splitting and the loop chases it.
  06c's code stopped this call at depth 13 on a floor of $4.99\times10^{-32}$. At `1e-7` it
  converges at depth 11. How the leaves' node terms combine is
  `[06e-node-errors-add-in-absolute-value]`
  (`docs/levin-phase-floor/06e/census/out/cmd/58_z2_call_detail.txt`).

  **Closed 2026-12-12 at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md) §1). Answered by G3's evidence (§2.4, D-cap): at 08's code no call at `1e-7` reaches depth 20, and one call of 144,741 at `1e-8` does (`h-1e-8-0-12783` #4), held by its round-off floor; re-run at caps 22–28 its value moves by $1.7\times10^{-7}$ of its summed abserrs. L2 closed at G3 on this evidence. The user: *"Yes, I accept the table and all four decisions"*

- **[06c-census-budget-is-not-enforced-inside-a-levin-call]** *(opened 2026-10-30 from 06c's
  census, its C5)* — the census harness's per-unit budget (300 s) is checked only at the next
  `PrimitivePhase.theta_mod_2pi` entry past the deadline (04's I9), which a long Levin call never
  makes until it finishes.
  - **Where seen.** 06c's census: nine units ran 314–1,185 s and finished `done`, none marked over
    budget (census log, deviation 22). No verdict depended on it.

  **Impact:** a unit can overrun its budget about 4× unmarked, so an over-budget count understates;
  06e's and 07's censuses inherit the harness.

  **Next step:** record it against the harness in 06e's census; a deadline check inside the Levin
  loop, if wanted, is harness work, not the integrator's.

  **Not met 2026-10-31** by 06e's census: no unit's `wall_s` exceeds 300 s (the largest 105 s), so
  the harness's gap did not bite (`docs/levin-phase-floor/06e/census/log.md`). Still open for 07's
  census, which inherits the harness.

  **Closed 2026-12-12 at the campaign's close** (Decisions, **Campaign close**; [`orchestrator/closing-triage.md`](orchestrator/closing-triage.md) §1). The harness is this campaign's and retires with it. No census verdict depended on the gap (06e's largest unit ran 105 s). A later harness that enforces a budget at `theta_mod_2pi` entry would need a check inside the Levin loop. The user: *"Yes, I accept the table and all four decisions"*

- **[08D-atol-share-is-formed-in-unscaled-units]** *(opened 2026-12-08 by the orchestrator on the user's word at G3,
  from 08's Part D `issues.md`)* — each Levin call's `atol` is a share of the row's, formed before the value and abserr
  are scaled by $1 + z_{\rm response}$, so a row's effective absolute bound is $(1+z)\sum_i {\rm atol}_i$, and that
  bound, not `rtol`, sets the declared error of about half the rows.
  - **Measured** (`docs/levin-phase-floor/08/factfinding/out/tables/D-atol.md`, `D-conv.md`): the shares are formed in
    `ComputeTargets/QuadSourceIntegral.py` by log-length (line 821) and by group (line 1057); $1+z$ runs from about 1 to
    about $4\times10^{12}$ over the census. `atol` decides convergence on 13,180 group calls at `1e-7` and 25,952 at
    `1e-8`; on 4,308 and 5,193 rows `total_abserr` exceeds `rtol·|total|` (median 265× and 1,190×) but is within the
    scaled bound. The 210 referenced calls where `atol` decides are honest.

  **Impact:** what absolute accuracy a row requests is not stated anywhere; it sets most rows' declared error.

  **Next step:** decide what absolute bound a row requests (and in which units), before a row-level `total_converged`
  (Q4 (v)). Not assigned. The user: *"I accept yout recommendations for the G3 questions"*.
  **Ruled 2026-12-10 at G4** (Decisions, **G4**; §2.5; prompt 09 §8): the bound stays, and is stated. No call's request changes. 09's Part B states it in `DEFAULT_QUADRATURE_ATOL`'s comment and in `total_converged`'s docstring, and the issue closes in Part C's records commit once R35 certifies that no value moved. The user: *"Yes, I accept all those recommendations."*

  **Closed 2026-12-12 by 09's Part C** (Decisions, **09 Part C**; prompt 09 §8). The bound is kept and stated: `DEFAULT_QUADRATURE_ATOL`'s comment, `docs/TOLERANCE-PROVENANCE.md` and `total_converged`'s docstring say that `1e-32` bounds the unscaled integral and that a row's stored bound is $A_{\rm row} = (1+z_{\rm response})\sum_i{\rm atol}_i$, recorded in `metadata["A_row"]` (`5573c5e8`). R35 against R34 certifies that no value moved; `A_row` lies within 1.60 ulps of $(1+z)\,{\rm atol}$ on all 864 rows. The user: *"Yes, push it and dispatch Part C."*

- **[08D-total-converged-does-not-speak-for-numeric-quad]** *(opened 2026-12-08 by the orchestrator on the user's word at
  G3, from 08's Part D `issues.md`)* — `total = numeric_quad + WKB_Levin` and `total_abserr` is their sum, but
  `total_converged` is the AND over the Levin calls only.
  - **Measured** (`D-conv.md`): 2,489 rows per rtol have no group call, so `total` is `numeric_quad` alone and
    `total_converged` holds by default; 711 of them exceed `rtol·|total|` at `1e-7` and 1,278 at `1e-8`. On 763 and 955
    rows that exceed both `rtol·|total|` and the scaled `atol` bound without cancelling, `numeric_quad` carries most of
    `total_abserr` (its share's 90th percentile 0.999 and 0.998).

  **Impact:** `total_converged` says nothing about the `numeric_quad` part of a row.

  **Next step:** with Q4 (v)'s row-level definition, after `[08D-atol-share-is-formed-in-unscaled-units]`. Not assigned.
  The user: *"I accept yout recommendations for the G3 questions"*.
  **Ruled 2026-12-10 at G4** (Decisions, **G4**; §2.5; prompt 09 §8): `total_converged` stays as it is, and a stored column `numeric_quad_converged` carries scipy's own report beside it, with `total_within_request` testing the row's total. It closes in Part C's records commit once R35 certifies Part B. The user: *"Yes, I accept all those recommendations."*

  **Closed 2026-12-12 by 09's Part C** (Decisions, **09 Part C**; prompt 09 §8). `total_converged` is unchanged, and the stored column `numeric_quad_converged` now carries scipy `quad`'s own report for the `numeric_quad` sub-intervals, with each message in the row's metadata (`5573c5e8`). On R35 it equals its definition on 864 of 864 rows, False on none. What `quad` does not report is `[09A-numeric-quad-declared-error-understates-at-the-seam]`. The user: *"Yes, push it and dispatch Part C."*

- **[07-quadsource-applies-rtol-per-call-against-a-cancelling-total]** *(opened 2026-10-28 by the
  orchestrator, writing 06c)* — `QuadSourceIntegral` splits one integral into sub-intervals and
  phase groups and makes one Levin call per group, each with a length share of `atol` and the full
  `rtol`, and sums them (`compute_QuadSource_integral`, `phase_group_Levin_integral`).
  `total_converged` is the AND of the calls' own flags. Each call meets `rtol` against its own
  value, so where the groups or sub-intervals cancel, the row's total does not meet `rtol`
  against itself. The code's own comment records `numeric_quad` and `WKB_Levin` cancelling by up
  to 5×.
  - **Why it is separate from 06c.** 06c makes one Levin call meet its request against its own
    total. The share across calls is the caller's, and the same defect one level up.

  **Impact:** a row's `total_converged` and `total_abserr/|total|` do not say what the row met. It
  is G3's Q4 (v), what `total_converged` means.

  **Next step:** for the user, at G3 (Q4 (v)), on 08's measurements.
  **Narrowed 2026-12-08 at G3** (Decisions, **G3**; §2.4; `docs/levin-phase-floor/08/factfinding/out/tables/D-conv.md`). On
  08's census `total_abserr > rtol·|total|` on 6,183 rows at `1e-7` and 7,704 at `1e-8`, but cancellation with every
  call within its request ($\sum|{\rm part}_i|/|T| \ge 2$) accounts for 400 and 264 of them; the rest are set by
  the scaled `atol` shares (`[08D-atol-share-is-formed-in-unscaled-units]`) or by `numeric_quad`
  (`[08D-total-converged-does-not-speak-for-numeric-quad]`). The user answered Q4 (v): document what `total_converged`
  means now (every Levin call met its own request), and decide a row-level definition after the `atol` question. This
  issue is the cancelling rows' part of that, for that later prompt. The user: *"I accept yout recommendations for the G3 questions"*.
  **Ruled 2026-12-10 at G4** (Decisions, **G4**; §2.5; prompt 09 §8): the cancelling rows are reported, not re-requested. Re-requesting at `rtol`/$C_{\rm sum}$ brings 263 of 400 and 157 of 264 within `rtol`·\|total\|, never those where `atol` decides, and unconverges 20 totals. The stored column `total_within_request` marks them. It closes in Part C's records commit once R35 certifies Part B. The user: *"Yes, I accept all those recommendations."*

  **Closed 2026-12-12 by 09's Part C** (Decisions, **09 Part C**; prompt 09 §8). The stored column `total_within_request` tests each row's total against $\max({\rm rtol}\,|{\rm total}|, A_{\rm row})$, so a cancelling row says what it met (`5573c5e8`). On R35 it equals its definition in exact arithmetic on 864 of 864 rows, False on 310. The user: *"Yes, push it and dispatch Part C."*

- **[08D-numeric-quad-moves-beyond-its-declared-error-between-rtols]** *(opened 2026-12-08 by the orchestrator on the
  user's word at G3, from 08's Part D `issues.md`)* — 49 rows move between `1e-7` and `1e-8` by more than 1e-7's
  declared error, up to 26.3×, and the move is `numeric_quad`'s.
  - **Measured** (`docs/levin-phase-floor/08/factfinding/out/tables/D-rtol.md`): all 49 are seam rows with no Levin class;
    26 have no group call; on 36 the move also exceeds `1e-7·|total(1e-8)|`. No Levin call is dishonest at either rtol
    (312 referenced pairs, at most 0.888). No reference has been taken for `numeric_quad`.

  **Impact:** at these rows `numeric_quad`'s declared error at `1e-7` understates the difference between rtols; which
  value is nearer the truth is not known.

  **Next step:** references for the 49 rows. Not assigned. The user: *"I accept yout recommendations for the G3 questions"*.

  **Closed 2026-12-10 at G4** (Decisions, **G4**; §2.5; `docs/levin-phase-floor/09/measurement/out/tables_09.md` table 4). 09's Part A took references for the 49 rows and 49 controls that do not move. Of 46 usable movers, the `1e-8` value is nearer the reference on 43. `1e-7`'s declared error does not cover its error on 16 of 23 movers with no group call and on all 23 with one, up to 17.9×. 14 of 49 controls are not honest either, so the understatement is not confined to the rows that move. That understatement is now `[09A-numeric-quad-declared-error-understates-at-the-seam]`. The user: *"Yes, I accept all those recommendations."*

- **[06m-calls-flagged-unconverged-within-their-request]** *(opened 2026-11-06 by the orchestrator
  on the user's word, from prompt 06m's census, as its header proposed)* — after route B, some
  group calls are still reported unconverged although their declared error is within their
  request. They are flagged by an untrusted leaf at `depth_max`, not by their error.
  - **Where seen.** 06m's census on A3 v2 (`docs/levin-phase-floor/06m/census/out/descriptive/`,
    `VERIFICATION.md` §6m.3), outside the 720 stationary-point rows:
    - 114 unconverged group calls in 84 of 18,560 units (46 rows); no analytic call;
    - 104 report an `abserr` within $\max(\texttt{atol}, \texttt{rtol}\,|v|)$, each holding an
      untrusted leaf at `depth_max`, none `node_limited`;
    - 10 are `node_limited`, at most 1.048× over their request;
    - their share of their row's `total_abserr` is at most 4.73 %.

    In the 720 there are 311, 309 of them within their request (largest share 53.0 %); those rows
    are 07's. In R26, 20 of 3,105 WKB Levin calls are unconverged, in 19 rows.
  - **What the flag means.** A call is converged only if its error meets the request and no leaf
    it returns is untrusted. On these 104 calls the error meets the request and the flag is false
    because a leaf refined to the cap was never trusted. `OneLoopIntegral` does not read
    `total_converged` yet, so what the flag should mean to it is open.

  **Impact:** a `total_converged` false on rows whose declared error meets the request. Nothing
  reads the flag today; a consumer that gates on it would discard these rows.

  **Next step:** decide whether a call whose error meets its request but which returns an
  untrusted leaf should be reported converged, and what `total_converged` should mean to the
  one-loop stage.

  **Assigned (2026-11-06): prompt 08** (Decisions, **06m results**), whose charter already holds
  what `total_converged` means (G2's Q4). The user: *"if that is prompt 08, we can look at it
  there."*

  **Narrowed 2026-11-10** by 07's census (`VERIFICATION.md` §7.4): outside the 720 it is unchanged,
  114 calls identical to 06m's (V1). In the 720, 64 group calls are unconverged at 07 against 311 at
  06m: 62 within their request, each with an untrusted leaf at `depth_max`, and 2 `node_limited` at
  most 1.0038× over; the largest share of a row's `total_abserr` is 18.7 % (06m 53.0 %).

  **08 holds the depth-cap experiment** (2026-11-10, on the user's word: *"Include the cap
  experiment in prompt 08. That sounds like a better place to put it."*; Decisions, **G2 L2,
  reopened**): the about 227 calls with a leaf at the cap (160 units, 1,352 s serial at cap 20)
  re-run at caps 22, 24 and 28, about 40 min on six workers at worst. Whether any call should reach
  the cap is G2's L2, reopened as one question for 08.

  **Closed 2026-12-08 at G3** (Decisions, **G3**; §2.4; `VERIFICATION.md` §8.8). At 08's code the class is empty: of
  the 20 unconverged census calls none is within its request (Part D's D-conv, every one over: 8 node-limited, 1 at the
  cap, 1 with a stopped leaf, 10 floor-limited), and one call holds a leaf at the cap, held there by its round-off floor
  at caps 22–28 (D-cap). The prompt's header closed it on the user's answer to Q4 (v). The user: *"I accept yout recommendations for the G3 questions"*.

- **[07c-r2-28-trusted-levin-leaf-hides-a-common-error]** *(opened 2026-11-19 by the orchestrator on
  the user's word, from 07c's Part A `issues.md` items 7, 11 and 12)* — a trusted Levin leaf whose
  phase rates range by less than the range rule's 10 can carry an error common to its halves and
  quarters, which its trust check cannot see.
  - **Where seen.** R2-28 (census call `c-*-0-13757-5`, both rtols). One depth-4 trusted Levin leaf
    on [22.3567, 23.5393] carries −2.338×10⁻³⁷ against an $e'$ of 1.874×10⁻³⁷ (1.25), and the call's
    error, −2.30×10⁻³⁷, is 1.10–1.14 of its abserr under every 07b-lineage code (07b's tree and all
    seven of 07c's variants make this leaf, equal in hex). Its halves and quarters agree ($r =
    0.0048$, partly by cancellation), so $e' \approx \delta_1$, the difference of two same-signed
    errors, is below the error; $q = 3.26$. Levin solves at $N \pm 8$ on its pieces scatter at about
    $10^{-37}$, $10^3$–$10^4$ times their floor. Re-measured by the orchestrator against its own
    Gauss–Legendre reference.
  - **Why 07a's code was honest:** its single region declared the root's floor, $8.68\times10^{-34}$,
    $1.8\times10^4$ times its error.
  - **One call so far.** Of 07c Part A's 299 scored calls, only R2-28 has every code above its abserr;
    four others share an error across all eight codes at 0.54–0.83 of it. At leaf level only R2-28's
    leaves have references. 07b's Part A recorded carriers of the same kind at 1.17–2.66 of $e'$.
  - **Not the chase's stop:** 07c's (S) does not stop this leaf ($\delta_1/\nu_B = 2.7\times10^4$); it
    converges the call onto the leaf's error, at 1.143, where 07b's code is unconverged at 1.107. 07c's
    Y4 reports R2-28 against this issue (07c §9.5).

  **Impact:** a declared error short by about 14% on R2-28; the error is $1.6\times10^{-4}$ of the
  call's request.

  **Next step:** find a way to surface such a leaf's true error. The user: *"We can look at `R2-28`
  later; it's still a relatively small error in the big picture, and the fix is to find a way of
  surfacing the true error"*. Not assigned.

  **Narrowed (2026-11-24), from 07d's Part A′ and its addendum** (Part A′ `issues.md` item 5, the
  addendum's `issues_add.md` items 1–3; `docs/levin-phase-floor/07d/measurement-a2/`; prompt 07d
  §9.4.2–§9.4.3). The mechanism is the trust check's blind spot: when $V_P$, the halves and the
  quarters share an error, the check passes and the leaf declares about $\delta_1$, below its error.
  - **A second call.** On `R:a:W2-0-12977-5` a region with $V = 59.4\pi$ at depth 4 has $V_P$, its
    halves and three Levin quarters sharing an error of $-3.6$ to $-4.0\times10^{-31}$. At $6$–$10\pi$
    the fourth quarter's own Levin error, $+2.13\times10^{-31}$, makes the check refuse the region. At
    $12\pi$ that quarter goes to ${\rm CC}_{93}$, the check trusts the region with $D$ 0.12 of its true
    error, and the call is converged and dishonest at 2.79
    (`addendum/out/dissect_b.md`). `band_20_32v|group|1e-7#43` ($V = 21.7\pi$) is refused at
    $6$–$10\pi$ ($r = 3.83$) and trusted at $12\pi$ ($r = 0.135$), at 0.76 of its true error.
  - **Near the edge.** On 49 trusted checks with $D/\text{true}$ in $[0.95, 1.05]$, the returned $Q$
    carries the halves' error, $D \approx \delta_1$ follows it by construction, and $V_P$ is about 35×
    more accurate than $Q$ (`addendum/out/edge_vp_add.json`).
  - **Under the ${\rm CC}_{47}$ fallback** two trusted checks understate:
    `band_20_32v|group|1e-7#79` at $8\pi$ (0.91, on both references; visited, not returned) and
    `band_8_10|group|1e-8#23` at $6\pi$ and $8\pi$ (0.51, on the smooth-phase reference). Under the
    ${\rm CC}_{93}$ fallback both checks are untrusted.
  - **Under V93T10,** R2-28 is predicted converged and dishonest at 1.10 (07d §9.4.5). The fix does
    not change the Levin route's declarations, and the gate at $10\pi$ does not reproduce the two
    $12\pi$ cases above.

  **Assigned (2026-11-24): prompt 08** (Decisions, **07d Part A′ stop**): the trust check's blind spot,
  a check that passes when $V_P$, the halves and the quarters share an error and returns $Q$ where
  $V_P$ is the better value, with `[07d-trusted-q-beats-cc93-on-knotted-group-leaves]`. The user: *"Go
  with V93T10, and put the blind spot in 08"*.

  **Evidence added (2026-11-30), from 07d's Part C** (Decisions, **07d Part C**; `VERIFICATION.md` §7d.5;
  `docs/levin-phase-floor/07d/refs7/` and `diag5/`). **The blind spot at census scale.** Seven census
  calls moved past the sum of 07c's and 07d's abserrs; references (refs7) decide all seven. 07d
  understates on five, each converged at both codes and honest at 07c: `h-1e-8-0-33853` #4 (4.18),
  `h-1e-8-3-37337` #1 (2.99), `h-1e-8-0-12591` #5 (2.87), `h-1e-7-0-12977` #3 (2.35) and
  `h-1e-8-0-33699` #4 (1.68). 07c understates on `h-1e-8-3-13905` #2 and #3 (3.79), where 07d is honest.
  diag5 replayed the six at both codes and referenced all 841 returned leaves:
  - **On each, one trusted coarse Levin leaf carries the call's error:** depth 1–4, $V/\pi$ 58–344, 79–137
    amplitude-table knots inside, $r$ 0.03–0.20, true error 2.6–15× its $D$, a share 0.967–1.004. Its
    solve, halves and quarters carry errors of one size and mostly one sign, so $\delta_1$ and $\delta_2$
    are 10–15× smaller than the shared error. Every Levin sub-solve involved is bit-identical at the two
    codes; 07c's tree covers the same span with 5–22 leaves at depths 3–10. The control is the mirror
    image: 07c's leaf over 178 knots, 9.9×.
  - **The code changes which calls expose it,** not the leaf. On 33853, 12591 and 33699 07d's other
    leaves meet the request before the leaf is bisected. On 37337 and 12977 the leaf's last quarter
    ($V = 9.20\pi$, $9.95\pi$) now goes to ${\rm CC}_{93}$, which is accurate, and the check trusts the
    leaf that 07c's inaccurate Levin quarter made it refuse. Part A′'s addendum saw this at $12\pi$, and
    07d §9.4.5 said $10\pi$ did not reproduce it; the census shows it does.
  - **The knots, a correlation:** all 7 Levin leaves that understate on these calls, across both codes,
    hold 60 or more knots; none of 249 with fewer than 20 does. No solve split at the knots was run.
  - **Not closed:** the full per-leaf sum on 37337, 12977 and the control, whose leaves of $V/\pi$
    $10^3$–$1.6\times10^8$ v4 cannot reference (`[07d-v4-cannot-reference-high-v-levin-leaves]`).

  diag5's proposed `[07d-levin-trust-blind-to-shared-error]` and `[07d-cc-quarter-flips-levin-trust]` are
  this issue and are folded into it. **For 08,** besides the fix: count the census calls (07d's census,
  08's "before") that carry a trusted Levin leaf over a knot-dense span, from the census records, and score
  any fix on these six calls and R2-28. 07d's code is not reverted: the same change corrects the control
  and 172 unconverged calls. The user: *"Yes, those rulings can stand"*.

  **Narrowed (2026-12-01), by 08's Part A** (prompt 08 §9.1–§9.2; `docs/levin-phase-floor/08/measurement/`,
  its `issues.md` items 1 and 2 folded in on the user's word). **The mechanism is the amplitude tables' knots.**
  - **The count:** 2,021,782 trusted Levin leaves in 211,579 calls of 07d's census; group leaves over 60+ knots
    69,829 / 71,632 and over 20–59 knots 136,960 / 131,055 (`1e-7` / `1e-8`); in 1,428 / 1,298 calls the 60+-knot
    leaves declare 0.9 or more of the call's abserr. 272,609 leaves are on analytic calls whose knots were not read.
  - **On 1,414 scored sample leaves, 86 understate,** 50 of the 97 scored in group 60+ knots at $V/\pi$ 60–$10^3$.
    On all 86 $V_P$, the halves and $Q$ share a sign (shared part a median 1.6 $\delta_1$). Order barely helps ($2N$
    leaves 0.19 of the error); the split at the knot nearest the midpoint (07d's (K)) leaves 1.00; **the leaf
    re-solved on its knot intervals leaves $8.3\times10^{-5}$.**
  - **No signal catches all 86.** The best, $|K-Q| > D$ with $K$ the knot re-solve, catches 84 with 11 false
    refusals against $e'$ (54 against $D$); its misses are an analytic leaf with no knots on an unsettled reference,
    and a leaf at 1.011 with ratio 0.978; its smallest detection margin is 1.0045.
  - **Variants:** VKR, VKR5, VKD and VKDV make all 493 scored referenced calls honest or unconverged (07d's code: 12
    dishonest), with no `converged` change on 4,294 calls; group wall 2.21–2.50× on the replayed set.
  - **The value returned** (the orchestrator, §9.2.3): $K$ is closer to the reference than $Q$ on knot-dense
    leaves (60+ knots: 205 to 0) and often farther on few-knot ones (2–4 knots: 15 to 33); on 341 scored referenced
    calls VKDV is closer than VKD on 239 and farther on 100, by up to 142×, honest throughout. The declaration
    $D + |K - Q|$ bounds $K$ on every one of 1,790 settled leaves (worst 0.950).

  The user chose VKDV (*"OK, let's go for VKDV"*), kept its declaration without $K$'s own error (*"Agreed, keep
  VKDV as replayed"*), and on the value finding asked for a hybrid to be scored first (*"yes, let's at least score
  the hybrid to see what it does"*): prompt 08 §9.2.4, Part A″.

  **Narrowed (2026-12-01), by 08's Part A″** (prompt 08 §9.3; `docs/levin-phase-floor/08/measurement-add/`, its
  `issues.md` item 2 folded in on the user's word). **The fix is VKDH5:** every trusted Levin leaf spanning a knot
  declares $D + |K-Q|$, and returns $K$ only if it spans five or more knots.
  - **Honesty:** VKD, VKDV, VKDH5, VKDH20 and VKDH60 each make 492 of 493 scored referenced calls honest and 1
    unconverged, and the 82 referenced analytic calls whose knots are on the three-Bessel sine component honest, with
    no `converged` change on 4,294 calls. R2-28 under VKDH5 is at 0.000132 of its abserr.
  - **Accuracy** (each code's distance from the reference compared with another's, decided beyond twice the
    reference's spread): VKDH5 is closer than VKD on 247 calls and farther on 90, closer than VKDV on 148 and farther
    on 109, closer than VKDH20 on 162 and farther on 99; more than 10× farther than the better of VKD and VKDV on 13
    calls (VKD 153, VKDV 27, VKDH20 49). Its returned value against $e' + |K-Q|$ is bounded on every settled leaf
    (worst 0.743).
  - **VKD's value is not 07d's call by call** (Part A″'s item 2): although every leaf returns $Q$, the wider
    declarations move where the driver refines, and VKD's call value differs from 07d's on 33 of 4,294 calls (of
    the 21 scored, closer on 19, farther on 1 by a factor of 1.000, undecided on 1). Under VKDH5, 88 of the 440
    touched calls whose leaves all return $Q$ differ from 07d's at call level. Part C's X1 counts these as touched.

  The user: *"Go with VKDH5"*; *"Yes to both; open it for Part C and fold into R2-28"*. Closes or narrows at 08's
  records commit, as the prompt's header says.

  **Closed 2026-12-08 by prompt 08** (Decisions, **08 Part C**; `VERIFICATION.md` §8). The prompt's header set three
  conditions, and all hold. **Every carrier is honest:** R2-28 at 0.000132 and 0.000133 of its abserr (1.10 under every
  code since 07b), `R:a:W2-0-12977-5` at 0.00033 and 0.00215, refs7's seven at both rtols at $9.9\times10^{-7}$–0.00072,
  and (Rb)'s `h-1e-*-2-21710` #3 at $6.4\times10^{-5}$. **§6's predictions hold:** X0–X10 by the census agent and by the
  Mac Studio orchestrator's independent reader; X4 has no converged and dishonest call in 930 scorings. **The kind of
  leaf that carries the error is re-declared:** X9, every one of 1,520,517 returned trusted Levin leaves over a knot is
  re-solved as $K$ on its knot intervals and declares $D + |K-Q|$ (code `51ed6f69`, variant VKDH5). **The closing
  evidence,** refs8: of the 55 census calls whose values moved past the sum of the two codes' abserrs, 07d's census
  understates on all 55 (1.676–22.38) and 08's is honest on all 55 (at most 0.00293); 50 of them were 07d
  understatements not referenced before. What it leaves is opened apart: the f[1] leaves where $K$ is the less accurate
  value (`[08-k-loses-to-q-on-three-bessel-cos-component-leaves]`), the analytic calls whose stored abserr does not move
  (`[08-analytic-knot-redeclaration-leaves-abserr-unchanged]`), and the re-solved leaves outside X9's population
  (`[08-knot-redeclared-leaves-outside-x9]`). The user: *"Yes, go ahead with the issue rulings as recommended"*.

- **[07d-trusted-q-beats-cc93-on-knotted-group-leaves]** *(opened 2026-11-24 by the orchestrator on
  the user's word, from 07d's Part A′ `issues.md` item 7)* — on knotted group leaves a trusted Levin
  $Q$ is usually more accurate than ${\rm CC}_{93}$, which is more accurate than $V_P$.
  - **Where seen** (Part A′'s table 4b,
    `docs/levin-phase-floor/07d/measurement-a2/out/tables/t4b_routes_by_kind_knots.md`). On group
    leaves with 5+ knots, ${\rm CC}_{93}$ is closer than $V_P$ on 515 of 516. $Q$ is closer than
    ${\rm CC}_{93}$ on 310, against 37.
  - **Under V93T10,** regions below $10\pi$ that the tree solved by Levin, with a trusted $Q$, return
    ${\rm CC}_{93}$. pair93 bounds its error, so this is accuracy, not honesty.
  - **With the blind spot.** Where $V_P$, the halves and the quarters share an error, $Q$ carries the
    halves' error and $V_P$ is the better value
    (`[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`).

  **Impact:** on knotted group leaves between $6\pi$ and $10\pi$, a returned value less accurate than a
  trusted $Q$ could be, within its declaration.

  **Next step:** which value a region returns, with the trust check's blind spot.

  **Assigned (2026-11-24): prompt 08** (Decisions, **07d Part A′ stop**), with
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`. The user: *"I am happy with your proposed
  rulings, so open them in this commit"*.

  **Closed 2026-12-08 by prompt 08** (Decisions, **08 Part C**; `VERIFICATION.md` §8). The prompt's header closes it if
  the value a region returns is chosen on §2.4's measurement, whether or not it changes. It was: Part A measured which of
  $V_P$, $Q$ and ${\rm CC}_{93}$ is closest by knot band (§2.3 item 5) and the knot re-solve $K$, and Part A″ scored the
  hybrids; the user chose VKDH5, which returns $K$ on a trusted Levin leaf over five or more knots and $Q$ otherwise. The
  route below $10\pi$ is unchanged. The user: *"Yes, go ahead with the issue rulings as recommended"*.

- **[08-addendum-k-unmeasured-on-sine-component-leaves]** *(opened 2026-12-01 by the orchestrator on the
  user's word, from 08's Part A″ `issues.md` item 1)* — on the three-Bessel calls whose knots are on the sine
  component, the knot re-solve $K$ is not measured against $Q$ at leaf level, and VKDH5 returns it there.
  - **Why unmeasured.** Part A's leaf sample read its knots with Part A's reader, which reads only `f[0]`; on these
    calls `f[0]` is `lambda x: 0.0` and the amplitudes are `f[1]`'s. So its 238 sampled leaves on these calls carry
    no $K$ (`docs/levin-phase-floor/08/measurement-add/out/tables/a2_leaves.md`). Part A″'s extended reader reads
    them: of the 1,760 such calls replayed, 972 have no knot inside the span, 160 have 1–4 and 628 have 5–19.
  - **Where VKDH5 acts on them:** 90 leaves return $K$ (5–19 knots) of the 4,294 replays. At call level the 82
    referenced ones are honest under every code; VKDH5 is farther from the reference than 07d's code on two,
    `d:h-1e-*-2-1577|a18` (0.0023 → 0.0036 and 0.0010 → 0.0023 of the abserr), and equals it on four of the six
    where VKDV moves (the log's observation 2).

  **Impact:** the leaf-level case for returning $K$ at five or more knots covers the group calls and the cosine
  component only. On the sine component it rests on call-level references.

  **Next step:** Part A's B-M measurement ($K$ and $Q$ against v4, or the 48-point rule) on a stratified sample of
  these calls' trusted Levin leaves, with the knots the census supplied. **Assigned (2026-12-01):** to 08's Part C,
  beside the census (prompt 08 §9.3.6; orchestrator note §C.1), because the census is the first run of the code on
  every such call. The user: *"Yes to both; open it for Part C and fold into R2-28"*.

  **On the name.** `adaptive_levin_sincos` integrates $f_0 \sin\theta + f_1 \cos\theta$. The "sine component" of this
  identifier is the Y calls' `f[1]` (with `f[0]` the constant 0), which multiplies $\cos\theta$. The identifier is
  kept; the text says f[1].

  **Closed 2026-12-08 by prompt 08's Part C** (Decisions, **08 Part C**; `VERIFICATION.md` §8.5;
  `docs/levin-phase-floor/08/review/sine/`). Measured: 480 trusted Levin leaves of the census's Y calls, drawn with a
  seed written first, all settled, 207 scored (settled and decided against the leaf's declaration, on the user's word).
  Against 08's declaration 207 bounded, 0 understate, the largest 0.224. $K$ against $Q$: at 5–19 knots, where VKDH5
  returns $K$, $K$ closer on 39 and $Q$ on 55; at 1–4 knots 25 and 46. That finding is opened as
  `[08-k-loses-to-q-on-three-bessel-cos-component-leaves]`. The user: *"Yes, go ahead with the issue rulings as
  recommended"*.

- **[07-c2-gate-threshold-was-never-measured]** *(opened 2026-11-08 by the orchestrator on the
  user's word, from 07's Part B stop 1)* — the C2 gate sends a region whose phase span is below
  `SIX_PI` to the Clenshaw–Curtis pair, and the Levin solve takes the rest. $6\pi$ predates the
  campaigns (the original code sent such a region to `scipy.quad`); the user: *"This was never
  measured; I just made it up by guessing a value that wouldn't be "too" oscillatory that CC doesn't
  handle it, but also wouldn't require refinement down to a single 2pi phase change. In reality I
  expect CC can handle more than 3 oscillation cycles."*
  - **What is known.** The 2026-09 audit (`docs/adaptive-levin-audit-2026-09.md` §2.2, at the order
    then in use) measured the fine rule accurate to $3\times10^{-14}$ at $6\pi$ and $3\times10^{-9}$
    at $10\pi$, and said the threshold "could also be raised". At order 16 CC₃₁'s true error at
    $6\pi$ is $5.4\times10^{-17}$ against an estimate $|{\rm CC}_{31} - {\rm CC}_{16}|$ of
    $2.7\times10^{-6}$ (`[06d-cc-nested-estimate-measures-the-coarse-rule]`). So above the gate it is
    the estimate, not the rule, that forces refinement.
  - **Below the gate** the Levin solve is badly conditioned on weakly oscillatory regions, and its
    eq. (151) floor grows as $1/G_0$; lowering the threshold is not free either.
  - Related: `[03-fallback-cost-on-difference-groups]` (levin-refactor) names raising `SIX_PI` as
    the lever on the gate's cost.
  - **Narrowed 2026-11-08** (07 §10's code `adffa21b`, its log's O9; added on the user's word:
    *"Yes, please add O9 to the 6pi gate issue."*): **the gate's span estimate is not the phase's
    total variation.** The gate takes $\overline{|\theta'|}$ on a region's 16 Chebyshev nodes times
    its width. The nodes crowd towards the ends, so where $|\theta'|$ is largest at the ends the
    estimate runs high. On test 13 (b), $\theta = 35(x - x_0)^2$ on $[0, 1]$, the root leaf reads
    23.69 against a true $V = 18.475$ (0.98 of $6\pi$). So a phase that Rule A leaves unlocated,
    being below $6\pi$ by the scan's estimate, can still reach the Levin solve. There the nodal
    guard caught its root, as §10 intends; it would miss a pair of sign changes between two
    adjacent nodes of such a region. No production phase is known to fall in that band. A
    measurement of the gate should take its estimate with it: what it reads against the true
    variation, and whether the gate should use the scan's estimate where location has one.

  **Impact:** cost, as far as is known: the Clenshaw–Curtis estimate is conservative and the Levin
  side carries its floor, so neither side is known to be dishonest. Rule A (07 §10) is tied to the
  constant by name, so it follows any change.

  **Next step:** after 07, on the user's word (*"We'll deal with this afterwards"*): measure, on
  production calls, CC₃₁'s true error and its estimate against phase span, and the Levin solve's
  error and floor against it, with a sharper Clenshaw–Curtis estimate as one option; then choose
  the threshold.

  **Narrowed 2026-11-10** (07's Part B; added on the user's word, *"I think so"*): **O9 occurs in
  production.**
  - **R29** (`docs/levin-phase-floor/07/rehearsal/r29/`): 4 analytic `2pt5` J4 and Y4 blocks, at
    $(3.162\times10^5)^3$, $z = 1.329\times10^9$, and $(10^6)^3$, $z = 4.018\times10^9$. Rule A skips
    the phase ($V$ = 15.113 and 15.896), while the gate's estimate on the root leaf reads 19.160 and
    20.196, so the root leaf goes to the Levin solve and the nodal guard catches its root. All three
    stores are honest on all four against references with stated errors at least 1,990× below every
    abserr (at most $6.2\times10^{-4}$ of abserr); R29's J4 declarations are 19× and 11× R27's.
  - **07's census** (`docs/levin-phase-floor/07/census/`, `VERIFICATION.md` §7.4): 28 guarded
    analytic calls, J4 and Y4 in 7 rows at both rtols, $V$ 15.60–18.58; each guard caught one leaf,
    which was bisected, and all 28 converged. A further 154 analytic calls at `1e-7` have a skipped
    phase and a scan sign change that the gate routed to Clenshaw–Curtis, unguarded.

  **Assigned (2026-11-10): prompt 07a**, for O9 (Decisions, **07 results**): one consistent estimate
  of a phase's variation for the gate and Rule A. The user: *"I agree we fix the early roundoff stop
  and the O9 problem. These are issues where the problem and the fix are both clear."* Whether $6\pi$
  itself is right stays in this issue, for 07a's writing to settle or pass on.

  **Evidence added 2026-11-12** (07a's Part B, the LiouvilleGreen draws under O9's $V$; on the
  user's word, *"Option 1, and record the 6π finding on that issue"*): **once the gate reads the
  true variation, $6\pi$ looks high for Clenshaw–Curtis at tight tolerances.** Three calls inside
  passing tests go from converged to unconverged at rtol $10^{-10}$, with no window. In each, one
  region whose $V$ is just below $6\pi$ goes to Clenshaw–Curtis, where 07's estimate sent it to the
  Levin solve, and Clenshaw–Curtis's floor sums above the request:
  - seed 3 `test_YJJ` call 4, region [1.76079, 2.16501]: $V$ 18.832, estimate 18.914; regions
    11 → 42; abserr $5.38\times10^{-13}$ → $1.39\times10^{-12}$;
  - seed 8 `test_JJJ` call 4, [1.0055, 1.83755]: $V$ 18.725, estimate 19.065; 17 → 45;
    $2.41\times10^{-12}$ → $4.64\times10^{-12}$;
  - seed 17 `test_JJJ` call 11, [2.75185, 3.14675]: $V$ 18.816, estimate 18.892; 9 → 27;
    $1.04\times10^{-12}$ → $5.67\times10^{-12}$.

  Each value moves by at most $8.1\times10^{-3}$ of the parent's abserr; nothing is dishonest. Records:
  `docs/levin-phase-floor/07a/code/out/lg_draws_changes.txt` (07a §10.4). 07a's census lists every
  such call in production (its §6, descriptive).

  **Narrowed (2026-11-13) by 07a's Part C** (on the user's word: *"Yes to 1–4; keep R29 for now;
  make the records commit."*). **O9 is fixed and leaves this issue:** with $V$ from the raw phase,
  W3 (every phase with something to locate is located) and W5 (no Clenshaw–Curtis region with a
  half sent to Levin, no gated solve taking the node-partition sum, no guarded region) hold over
  the whole census, and R29's four guarded blocks locate and guard nothing in R30 (S4). What stays
  is whether $6\pi$ is right. The census's evidence (`docs/levin-phase-floor/07a/census/`,
  `VERIFICATION.md` §7a):
  - **Every changed gate decision went to Clenshaw–Curtis:** 10,014 solves, 07's estimate over $V$
    1.00001–2.29; and every changed LU decision to least squares, 14,545 solves. No call lost
    convergence for it: §10.4's list is empty, and no `converged` flag changed anywhere. The
    smallest unchanged-route margin to $6\pi$ is $4.8\times10^{-8}$ rad (a trust-check quarter of
    `*-1-14543`), to $20\pi$ $3.0\times10^{-4}$.
  - **`1-34599`** (`G+q-r` and `G-q+r`, both rtols): at 07, a converged call with no window was
    4.03× its declared error from the reference. Its Levin solve on a region with $V$ just under
    $6\pi$, which 07's estimate sent to Levin, goes to Clenshaw–Curtis at 07a (regions 6 → 16 and
    17), and 07a is honest at 0.020 and 0.015 (references by 07's V4 method, the readings' spread
    at most $1.3\times10^{-6}$ of the abserr; `census/out/refs/report.md`). So **a Levin solve just
    below $6\pi$ was dishonest**, and regions just above $6\pi$ still go to Levin.
  - **How many own-class calls are like it is not measured:** 5,314 own-class calls moved, with no
    reference beyond `1-34599`.

  **Next step**, revised: the measurement above, now on the true variation, includes the Levin
  solve's honesty just above $6\pi$, and references for a sample of own-class calls whose route
  changed.

  **Evidence added 2026-11-18** (07b; Decisions, **07b Part C**).
  - Part A's references for three own-class calls whose route changed at 07a (`1-35188` g0,
    `2-21454` a3, `3-1011` a18; R3-own, both rtols) are honest at 07a and at 07b, at most 0.033 of
    abserr. `1-34599` is honest at 07b (0.019 at `1e-7`, 0.014 at `1e-8`).
  - **The gate meets the chase.** Of (f)'s 4,374 depth-20 leaves, 3,961 are the gate's
    Clenshaw–Curtis leaves; in 4,009 of their bisections the leaf's estimate sat above its floor, so
    the round-off exit was not considered (07b's Part A, X3). That estimate is CC₁₆'s error
    (`[06d-cc-nested-estimate-measures-the-coarse-rule]`).
  - Both pressures on $6\pi$ run through that estimate: above the gate it forces refinement where
    CC₃₁ is accurate, and just below it at tight tolerances Clenshaw–Curtis's summed floor exceeds
    the request (07a's three draw calls).

  **Assigned (2026-11-18)**, on the user's option (a) (Decisions, **07b Part C**): a sharper
  Clenshaw–Curtis estimate to prompt **07c**, as a candidate fix for
  `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`; the threshold itself to a
  prompt **07d**, after 07c and before 08: Clenshaw–Curtis's true error and estimate, and the Levin
  solve's error and honesty, against the true phase variation on production calls, with references
  for a sample of own-class calls whose route changed. The user: *"Go with (a); make the records
  commit, then write 07c"*.

  **Narrowed 2026-11-20 by prompt 07c** (Decisions, **07c Part C**; Part A's D2,
  `docs/levin-phase-floor/07c/measurement/out/d2/d2_table.md`): the fallback's declaration against
  CC₄₇'s true error, by the gate leaf's $V/6\pi$ (group leaves, quarters below 1/4, 1/4–1/2, 1/2–3/4
  and 3/4–1; 11, 16, 15 and 14 of 25 resolved). The pair's ratio to the true error has median 0.72,
  0.65, 0.60 and 3.17, and is below 1 on 8, 12, 11 and 5 leaves; the true error exceeds the
  declaration on 3, 11, 7 and 5 of 25. So the overstatement that was this issue's reason to raise the
  threshold shows only in the top quarter, and below it the pair understates as often as not. The
  threshold stays 07d's.

  **07d written (2026-11-21)** (Decisions, **07d**; [`07d-six-pi-gate-and-cc-estimate.md`](07d-six-pi-gate-and-cc-estimate.md)): the threshold is chosen in §2.4
  after the noise (§2.2) and the estimate (§2.3) are measured, each route scored on leaves in bands of
  $V$ from below $6\pi$ to $20\pi$, solved both ways. The user: *"Yes, write 07d on that scope"*.

  **Closed 2026-11-30 by prompt 07d** (Decisions, **07d Part C**; `VERIFICATION.md` §7d). The threshold
  was measured (Part A's D-T; Part A′'s table 4 at $6$–$12\pi$, no understating leaf at $10\pi$ on either
  side for either call kind) and chosen: `CC_GATE_PHASE_VARIATION` $= 10\pi$, code `2e6fee05`. In 07d's
  census Z5 holds at $10\pi$ (no gated solve with a Levin half, no unforced partition, no guarded region),
  2,343,980 regions in 194,400 calls change route Levin → Clenshaw–Curtis, and the 80 route-changed
  Clenshaw–Curtis leaves of diag5's six calls are all bounded. The gate's one adverse effect seen, an
  accurate ${\rm CC}_{93}$ quarter letting the Levin trust check pass a leaf that hides a shared error, is
  `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`'s. The user: *"Yes, those rulings can stand"*.

- **[06d-cc-nested-estimate-measures-the-coarse-rule]** *(opened 2026-10-30 by the orchestrator,
  from 07's leaf study)* — `_adaptive_levin_subregion_cc` returns CC₃₁'s value with
  $|{\rm CC}_{31} - {\rm CC}_{16}|$ as its estimate, which is CC₁₆'s error.
  - **Where seen.** At a $6\pi$ phase span CC₁₆'s error is $2.7\times10^{-6}$ against CC₃₁'s
    $5.4\times10^{-17}$; at $3\pi$, $1.4\times10^{-10}$ against $3.4\times10^{-17}$. On 07's stuck
    cases, leaves just under the gate declare $10^{-11}$–$10^{-10}$ against true errors near
    $10^{-16}$ (`docs/levin-phase-floor/06e/investigations/07-leaves/out/tables.md`, the decomposition tables).

  **Impact:** honest, and refined further than needed; reached mostly by leaves chased under the
  $6\pi$ gate by the end-node offset, so 06e should make it rare. Not measured after 06e.

  **Next step:** measure how often it binds after 06e and 07, before any remedy.

  **Assigned (2026-11-18): prompt 07c** (Decisions, **07b Part C**), as a candidate fix for
  `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`: most of that chase's depth-20
  leaves are Clenshaw–Curtis leaves whose estimate sat above their floor (07b's Part A, X3). The
  threshold it bears on is `[07-c2-gate-threshold-was-never-measured]`'s, assigned to 07d. The
  user: *"Go with (a)"*.

  **Narrowed 2026-11-20 by prompt 07c** (Decisions, **07c Part C**; `VERIFICATION.md` §7c; Part A's D2,
  `docs/levin-phase-floor/07c/measurement/out/d2/d2_table.md`). The fix chosen, (S), includes no
  sharper estimate, so the issue stays open with D2's measurement.
  - **The pair is now CC₂₄/CC₄₇** at the order in use; the fallback declares
    $\max(|{\rm CC}_{47} - {\rm CC}_{24}|, \text{floor})$.
  - **It can understate, not only overstate.** On a stratified sample of the census's leaves (25 a
    group stratum), the true error exceeds that declaration on 3–18 of 25: the gate's quarters by
    $V/6\pi$ 3, 11, 7 and 5, the chase 5, window pieces 18.
  - **No candidate bounds CC₄₇'s true error on every leaf:** minimum ratios to the true error the
    pair 0.0199, a third nested rule 0.00408, the coefficient tails 0.199 (sum of four) and 0.118
    (largest of four, doubled). On the 176 truncation-dominated chase leaves every candidate
    understates (the pair's median 0.23).
  - **And it still overstates near $6\pi$:** on 07c's test (b) two stopped Clenshaw–Curtis leaves
    declare $2.1\times10^{-10}$ and $2.6\times10^{-10}$, their CC₂₄ error, against a call's true error
    of $1.4\times10^{-14}$ (07c's Part B log, Observations 4).
  - 06d's quoted $2.7\times10^{-6}$ against $5.4\times10^{-17}$ at $6\pi$ names no case in the records
    (Part A's `issues.md` item 5); its own table reproduces.

  **Next step:** an estimate that bounds CC₄₇'s error, with the noise in the integrand's samples
  (`[07c-integrand-noise-above-the-cc-floor]`) taken into account. Not assigned.

  **Assigned (2026-11-21): prompt 07d** (Decisions, **07d**; [`07d-six-pi-gate-and-cc-estimate.md`](07d-six-pi-gate-and-cc-estimate.md) §2.3), with the
  threshold it bears on and the noise term. The threshold is chosen against this estimate on both sides
  of it, so the estimate is fixed first. The user: *"Yes, write 07d on that scope"*.

  **Evidence added (2026-11-24), from 07d's Part A and Part A′** (Part A `issues.md` item 2, Part A′
  `issues.md` item 4; the user: *"I am happy with your proposed rulings, so open them in this
  commit"*). The tree's declaration $\max(|{\rm CC}_{47}-{\rm CC}_{24}|, \text{floor})$ understates,
  all on group leaves:
  - on Part A's v3 reference, on 114 of 928 scored leaves: 68 by table knots and 46 by noise, 32 of
    those window pieces (`docs/levin-phase-floor/07d/measurement/out/tables/d_e.md`);
  - on Part A′'s v4, on 74 of 899: 55 by knots and 19 by an error common to ${\rm CC}_{24}$ and
    ${\rm CC}_{47}$, every one still understating on the 48-point reference
    (`docs/levin-phase-floor/07d/measurement-a2/out/tables/t2_de_v4.md`).

  07d's fix, V93T10, replaces the declaration with pair93 on ${\rm CC}_{93}$. This issue closes or
  narrows in 07d's records commit, as 07d's header says.

  **Closed 2026-11-30 by prompt 07d** (Decisions, **07d Part C**; `VERIFICATION.md` §7d). The fallback
  now returns ${\rm CC}_{93}$ and declares $\max(|{\rm CC}_{185}-{\rm CC}_{93}|, \text{floor}_{93}) +
  4 s_{\rm own}$ (V93T10, code `2e6fee05`), an estimate of the returned rule against a finer one. Part
  A′'s pair93 understated on no settled leaf. In 07d's census Z4 holds on 432 scorings (converged and
  dishonest only R2-28, a Levin leaf's) and Z6 on 24 of 24; diag5 found 160 of 163 Clenshaw–Curtis
  leaves bounded on its six calls, the worst route-changed one at 0.62. The overstatement the noise term
  brings is `[07c-integrand-noise-above-the-cc-floor]`'s. The user: *"Yes, those rulings can stand"*.

- **[07c-chase-stop-acts-on-unreferenced-analytic-calls]** *(opened 2026-11-20 by the orchestrator on
  the user's word, from 07c's census agent's `issues.md` item 1 and the Mac Studio review's observation
  1)* — 07c's chase stop acts mostly on analytic calls and on Levin leaves, beyond the basis its
  constants were chosen on, where almost nothing is referenced.
  - **Where seen** (07c's census, `docs/levin-phase-floor/07c/census/out/scores/summary.json`). The stop
    acts in 82,172 of 289,482 calls, 57,659 of them analytic (429,832 stopped Levin leaves in them).
    Of the 977,289 stopped leaves, 630,595 are Levin leaves, mostly at depths 3–4, 413,499 of those
    untrusted.
  - **The basis did not reach it.** 07c §9.3 chose $C = 4$ and the limit 6 on D1's group-call chase,
    where a Levin leaf was rarely at the noise level (2,460 of 15,445) and the analytic calls had no
    chase in the sample.
  - **What is known:** no analytic call is unconverged, and every referenced analytic call is honest;
    but those are only 07b's R2 (21 analytic) and R3's.

  **Impact:** unknown; a stopped leaf declares as the tree would at `depth_max`, and that declaration
  is scored on analytic calls only through a few dozen references.

  **Next step:** a reference sample of analytic calls the stop acts in, stratified by the carrying
  stopped leaf's route, trust and share of the call's abserr. Not assigned. The user: *"Yes, those
  rulings stand"*.

  **Assigned (2026-11-21): prompt 07d** (Decisions, **07d**; [`07d-six-pi-gate-and-cc-estimate.md`](07d-six-pi-gate-and-cc-estimate.md) §2.6, (Ra)): about 30
  analytic calls the stop acts in, stratified as above, scored at 07c's code and under every variant.
  Many stopped leaves are Clenshaw–Curtis leaves, whose declaration is 07d's estimate. The user:
  *"Yes, write 07d on that scope"*.

  **Closed 2026-11-30 by prompt 07d** (Decisions, **07d Part C**; `VERIFICATION.md` §7d), on its
  condition in 07d's header: every referenced (Ra) analytic call the stop acts in is honest or
  unconverged at 07c's code (Part A's table, 60 of 60 honest, largest 0.423) and in 07d's census (Z4 (c),
  60 of 60 honest; with (Rt) 120 of 120, largest 0.888). 43 of the 46 (Ra) and (Rt) Route A readings rest
  on FCC alone (`[07d-route-a-qawo-cost-scales-with-k-and-span]`). The user: *"Yes, those rulings can
  stand"*.

- **[07-roundoff-exit-assumes-bisection-cannot-help]** *(opened 2026-10-28 by the orchestrator,
  from 07's Part A stop 2)* — `_adaptive_levin` accepts a region as round-off-limited
  (`phase_limited`) when its eq. (151) floor is finite and above tolerance and the residual is down
  at it, on the premise that *"bisecting cannot help -- the children inherit essentially the same
  round-off floor"*. Nothing checks the premise, and it fails wherever $G_1/G_0 =
  \max|\theta'|/\min|\theta'|$ is large.
  - **Where seen.** 07's Part A, `test_3bessel_analytic.py`'s `test_JJJ` at seed 10 of 20, $(k, q,
    s) = (3.302, 0.885, 2.651)$, under 07's uncommitted §1. With a root windowed off, the Levin
    range $\log x \in [6.08, 27.63]$ has $|\theta'|$ from 102 to $\sim10^{11}$ ($G_1/G_0 \approx
    10^9$). It is accepted at depth 0 on a floor of $9\times10^{-7}$, with residual
    $6.6\times10^{-8}$; the call is honest but misses the test's $10^{-7}$ relative (2.6e-7).
    The parent bisected only because the root, in the same region, made the floor infinite.
  - **The mechanism.** The $G_1/G_0$ term comes from fitting one region over many decades of
    frequency. Halving the region cuts the ratio roughly to its square root, so the halves' floors
    are far below the parent's. The step-(4) residual has already computed both halves, each with
    its own `"phase_err"`, and the test reads only the parent's.
  - **How far.** In 06a's census, 1,213 of 37,325 Levin calls are phase-limited at `1e-7` (585
    rows), 1,720 at `1e-8` (745 rows); how many against the premise is not known. Every
    three-Bessel call is exposed, its $\theta' \approx Kx$ growing exponentially in $\log x$.

  **Impact:**
  - A phase-limited row's stored value may be looser than its tolerance, though its declared error
    covers it. Where the floor is declared as the error, the error is inflated too.
  - It confounds 07's §2: the Levin range beyond a window passes or fails as the edge value of
    $|\theta'|$ moves the floor across the tolerance, so $\Phi_w$ would be measured partly on this
    defect.
  - Not 07's (ii), which bars the exit in window pieces and guarded regions only.

  **Next step:** prompt 06b, before 07's §2 (the user, 2026-10-28; Decisions, **07 LG stop**): the
  exit checks its premise, firing only if the halves' floors sum to at least half the parent's, on
  both branches; R15/R16 and 06a's census re-run.

  **Narrowed 2026-10-28** by 06b, landed: the exit now checks its premise (`4ddc3c2`). §4 holds,
  and in §5 W0, W1 and W3 hold: no region on A3 v2's census is accepted against the premise, and
  nothing else moved. **W2 fails:** where the check now bisects, the declared error understates
  the true error on 17 of 24 sampled calls (`[06b-moved-calls-declare-less-than-their-error]`).
  **Kept open** on the user's word (Decisions, **06b close**): *"seems that we should keep it open
  until we've fixed W2 at least."*

  **Narrowed 2026-11-01** by 06h's census (H4 fails, its D1; Decisions, **06h Part B lands**): the
  premise test compares the halves' floors with the parent's, not with what the call needs, so a
  part of the floor that bisection cannot lower can make it hold where bisection would converge.
  - **Where seen.** `g-1e-8-3-1072` call 13, analytic J1, group (+,+,+), $k = 10^5$,
    $q = r = 3\times10^8$ (`docs/levin-phase-floor/06h/census/out/cmd/46`–`48`). Under 06e the
    premise failed at the root, which split once; both halves converged as Levin leaves, floors
    $4.5\times10^{-27}$ each, abserr $7.16\times10^{-27}$ against a request of
    $1.63\times10^{-26}$. Under 06h the root's floor is the eq. (151) floor $1.94\times10^{-26}$
    plus 06h's declared phase term $4.14\times10^{-27}$, almost all the abscissa's rounding. The
    premise held, the exit accepted the root at depth 0, and the call ended unconverged at
    $2.36\times10^{-26}$.
  - **The mechanism.** The declared term is an integral of the phase's error over the region, so
    the halves' declared terms sum to about the parent's: it does not fall under bisection. Added
    to both sides, it pushed the halves' sum past half the parent's. The halves' summed floor,
    about $1.3\times10^{-26}$ on 06e's halves plus 06h's term, was still below the request. The
    halves' floors under 06h were not recorded; this rests on the premise counters.
  - **How far.** One call of $2\times129{,}621$ analytic-block calls scored; none at `1e-7`. The
    row's `total` is unaffected.
  - The same shape as `[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`'s Z2 call and
    `[06e-node-errors-add-in-absolute-value]`: a floor term that splitting does not lower, there
    chased to depth 20, here stopping a split that would have helped.

  **Assigned in part (2026-11-01): H4's mechanism to prompt 06g** (Decisions, **06g scope**; the
  user: *"Fold the test into 06g."*). The premise's halving test leaves out the declared endpoint
  term on both sides, and the exit does not fire where replacing the leaf by its halves' floors
  could meet the call's request. The issue stays open until W2 is fixed.

  **Narrowed 2026-11-03** by 06g's census: **V7 holds.** H4's call, `g-1e-8-3-1072` #13, converges
  at depth 1 (abserr $1.544\times10^{-26}$ against $1.629\times10^{-26}$). Exit firings rose from
  90,509 to 402,760 at `1e-7`, under (b)'s refinement. What remains is 06b's W2. **For the user:**
  whether the part assigned to 06g closes.

  **Closed 2026-11-20 by the user** (Decisions, **Closures 2026-11-20**). What kept it open after
  06g's V7 was 06b's W2, `[06b-moved-calls-declare-less-than-their-error]`, which prompt 07b closed
  on 2026-11-18: in 07b's census all 24 of W2's calls are converged and honest against $S_{10}$, and
  in 07c's (Y6) they still are. The user: *"Yes, close the four issues."*

- **[06e-trusted-leaf-returns-its-coarsest-value]** *(opened 2026-10-31 by the orchestrator, from
  06e's census, its D3, on the user's word)* — 06c's trust check computes a leaf's halves and
  quarters and declares $\max(\epsilon_P, \Delta_1)/(1-r)$, but the leaf returns its own value
  $V_P$, the coarsest of the three (`_check_leaf`: "Its value is unchanged"). Where the leaf has
  converged, $V_P$'s true error is about $\Delta_1$, so the declared error equals the true error to
  within $r$, and a value $\Delta_1$ better has already been computed and is discarded.
  - **Where seen.** Z3 on 06e's census: $|v - {\rm ref}|/{\rm abserr}$ is 0.998477, 0.999518 and
    0.997859 on samples 2 (and 14, the same call), 8 and 9, under 06c's code and 06e's. On each
    the orchestrator's breakdown finds one trusted leaf with $r \le 0.0014$ carrying the call's
    error; with each trusted leaf's value replaced by its quarters sum the ratios fall to 0.0012,
    0.00046 and 0.0015 (`docs/levin-phase-floor/06e/investigations/d3-leaf-values/`). On sample 3,
    which converges slowly ($r = 0.507$), 1.245 → 0.50. The depth-20 check's one honest pinned call
    was also at 0.998 (`VERIFICATION.md` §6c.4).
  - **Not a remedy yet.** Returning $Q$ calls for an error that belongs to $Q$: $\Delta_2\,r/(1-r)$
    leans harder on the geometric extrapolation, which sample 3 shows can fail; keeping the present
    declared error with $Q$'s value is the conservative choice. The quarters are also kept as the
    leaf's grandchildren for a later bisection.

  **Impact:** honest on the calls referenced but with no margin, so a small second error tips them
  over (sample 3); and stored values up to $10^3$× less accurate than the work done allows.

  **Next step:** for the user: a prompt that returns the finest computed value with a declared
  error that covers it, measured on the Z3 samples, ordered against 07.

  **Assigned (2026-10-31): prompt 06g, before 07** (Decisions, **06e follow-ups**; the user: *"D3:
  before 07"*), with Z3's slowly converging leaf from
  `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`. Written after 06f's results.

  **Narrowed 2026-11-03** by 06g's Part B: **V4 holds.** On Z3's samples 2, 8, 9 and 14, $g$'s
  value is 0.00121, $2.1\times10^{-7}$, $1.44\times10^{-4}$ and 0.00121 of its abserr from the
  reference (06h: 0.976–0.9998). **For the user:** whether this closes.

  **Closed 2026-11-20 by the user** (Decisions, **Closures 2026-11-20**), on 06g's V4 above: a
  trusted leaf returns its quarters sum, and Z3's samples 2, 8, 9 and 14 lie at most 0.00121 of
  their abserr from the reference. The user: *"Yes, close the four issues."*

- **[06e-node-errors-add-in-absolute-value]** *(opened 2026-10-31 by the orchestrator, from 06e's
  census, Z2 and its D1)* — each Clenshaw–Curtis leaf's floor carries $|E|$, its node term's signed
  first-order error in absolute value, and the call's floor is the sum over leaves. $E$'s sign
  varies from leaf to leaf, so the call's real node error is probably well below the sum; and since
  $\Delta_k$ is set by ${\rm ulp}(x)$, not by the leaf's width, the sum does not fall when a leaf is
  split.
  - **Where seen.** Z2's one call, `g-1e-8-0-33995` call 5: the floor $1.333\times10^{-33}$ is
    $1.318\times10^{-33}$ node term over 8,600 leaves, against atol $6.69\times10^{-34}$; the call
    is unconverged at depth 20 (`[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`).
  - **Not measured:** the signed sum of $E$ over that call's leaves, against the sum of $|E|$.

  **Impact:** a call whose integrand cancels heavily (here the value is $2.7\times10^{-26}$, its
  floor $5\times10^{-8}$ of it) can be held above its request by the node term's combination,
  and refined to the cap.

  **Next step:** measure the signed sum on Z2's call before any remedy; with 07's flat-floor
  detection (QUADPACK's rule) it decides whether the chase stops honestly.

  **Assigned (2026-10-31): measured by prompt 06f** (M1), with the declared term, before 06g and 07
  (Decisions, **06e follow-ups**).

  **Narrowed 2026-10-31** by 06f's M1 (`docs/levin-phase-floor/06f/out/results.md`,
  `m1_calls.csv`, `m1_z2_by_depth.csv`, `m1_z2_subtrees.csv`):
  - **The node errors cancel.** On Z2's call, $\sum|E| = 1.312\times10^{-33}$ against
    $|\sum E| = 2.43\times10^{-35}$, a ratio of 54 (F1 holds).
    - Over the 11 sampled node-dominated calls with $N_{\rm CC}\ge100$, the ratio runs from 7.2 to
      80 with median 20.8 (F3 holds; 19.2 counting the one call drawn at both rtols once).
  - **Z2's call would meet its request** on its returned partition: with $\sum|E|$ replaced by
    $|\sum E|$, its error is $1.76\times10^{-34}$, 0.26 of the request $6.69\times10^{-34}$ (F2
    holds). The driver was not re-run under that combination.
  - **The cancellation is not local.** Combining within sibling pairs recovers only 15 %.
  - **The signs come in runs** ($z = -25$). So a $\sqrt N$ model is not evidence of a bound,
    although $|\sum E|$ is 0.60 of $\sqrt N\,{\rm rms}(E)$.
  - **Splitting does not lower $\sum|E|$ systematically.** Most of it sits on leaves at depths
    10–16.
  - **On every other sampled call** the signed combination moves the declared error by under 1 %.
    Z2's is the only sampled call whose convergence it decides.
  - **What a remedy would have to do.** Carry each leaf's $E$ signed into the call's total, across
    the whole call, keeping $R_g$, $R_2$ and $R_c$ as absolute bounds. The leaf-level
    floor-limited test would need a consistent counterpart, which is a design question.

  **Assigned (2026-10-31): prompt 06g, before 07** (Decisions, **06f results**; the user: *"06g
  seems reasonable but I don't have a strong view about exactly where this should land"*, then
  *"Yes, I agree with 06h first and the design in point 2."*). 06g changes the same loop's trust
  check. Its design: $|\sum E|$ as a running signed sum over the call's leaves; $|E_i|$ kept in
  the floor-limited test; a call-level stop where $|\sum E|$ alone holds a call above its
  request; correction by $-\sum E$ measured, not shipped.

  **Narrowed 2026-11-03** by 06g's census V6, which fails: Z2's call, `g-1e-8-0-33995` #5, now ends
  `node_limited`, with abserr $7.16\times10^{-34}$ against a request of $6.69\times10^{-34}$
  ($\sum E = -5.71\times10^{-35}$, $\sum|E| = 6.51\times10^{-34}$), in 963 regions against 06h's
  8,706. But it ends at depth 20, with 15 untrusted slow leaves at the cap, rule (b)'s refinement
  reaching the cap before the stop could. The signed sum does what it was for; what remains is
  (b)'s. **For the user:** whether this closes.

  **Closed 2026-11-20 by the user** (Decisions, **Closures 2026-11-20**). 06g's running signed sum
  does what it was for (V6 above: Z2's call ends `node_limited`, in 963 regions against 06h's
  8,706). What remained at V6, rule (b)'s untrusted slow leaves at the cap, was
  `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`, which prompt 06m closed on
  2026-11-06. The user: *"Yes, close the four issues."*

- **[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]** *(opened 2026-11-16 by the
  orchestrator on the user's word, from 07b's Part A extension: the agent's `issues.md` item 11)* —
  below a Levin leaf that a rate rule refuses, the halves' trust check runs at the noise level, the
  round-off exit is not reached, and 07a's window stop counts none of the leaves, so the call is
  bisected to the depth cap and returned unconverged.
  - **Where seen** (`docs/levin-phase-floor/07b/measurement/out/ext/x3/`, and the variants' scores in
    `out/ext/tables/scores_ext.md`).
    - **Under (f)** (every leaf touching a window refused): 4,374 leaves at depth 20 in 61 calls, 3,961
      of them the Clenshaw–Curtis fallback and 411 Levin, none a window piece.
    - **Under (h)** (the fix chosen): R2-28 at both rtols, honest at the tree in one region (5.55e-05
      of its abserr), ends at 296 regions at depth 20 and 1.107 of its abserr, unconverged. It is the
      only call (h) makes less accurate on the 187.
  - **What was tried.** (i) and (i2) stop the chase with a count like the window's; (i) returned
    leaves dishonest, and (i2)'s stop does not reach leaves made after it.

  **Impact:** cost, and calls returned unconverged that the tree returned converged and honest. Under
  (h) on the referenced calls, one call (R2-28); 07b's census measures how many over the whole census
  (§9.5's descriptive additions).

  **Next step:** a stop that follows the leaves made after it, as `_add_leaf` does for a stopped
  window, measured on (f)'s 61 calls and on R2-28, with the census's newly unconverged calls from 07b.
  Not assigned. The user: *"Go with (h), and record the chase as an issue"*.

  **Narrowed 2026-11-18 by 07b's Part C** (Decisions, **07b Part C**; `VERIFICATION.md` §7b): **the
  chase at census scale** (`docs/levin-phase-floor/07b/census/out/scores/summary.json`,
  `newly_unconverged`).
  - 198 group calls converged at 07a are unconverged at 07b: 97 at `1e-7` (95 range rule, 2 edge
    rule) and 101 at `1e-8` (99 and 2). 5 at `1e-8` become converged; no analytic call changes.
  - In 192 of the 198, every depth-20 leaf (668 leaves) is a Clenshaw–Curtis leaf below a leaf the
    rate rules refused (the census agent's count; not re-checked by the Mac Studio orchestrator).
    Six reach no depth 20 and miss their budget (abserr 1.001–1.33× 07a's).
  - Rows losing `total_converged`: 139 (68 at `1e-7`, 71 at `1e-8`); gaining it: 4. Rows at depth
    20: 77 and 83 at 07a, 182 and 185 at 07b.
  - In R31 one record: `G+q+r` at $(10^5, 10^6, 10^6)$, $z = 144627.7$, 2 → 143 regions to depth
    20 with 4 range refusals, unconverged, $|\Delta v|$ 0.62 of R30's abserr.

  **Assigned (2026-11-18): prompt 07c**, not yet written (Decisions, **07b Part C**): a stop for the
  chase, with a sharper Clenshaw–Curtis estimate (`[06d-cc-nested-estimate-measures-the-coarse-rule]`)
  measured beside the stop-based candidates, since 3,961 of (f)'s 4,374 depth-20 leaves are the C2
  gate's fallback leaves. It runs before 08, whose depth-cap question this chase would otherwise
  fill. The user: *"Yes, items 6–8 as revised; write a 07c first to cover item 5."* and *"Go with
  (a); make the records commit, then write 07c"*.

  **Closed 2026-11-20 by prompt 07c** (Decisions, **07c Part C**; `VERIFICATION.md` §7c). The fix is
  variant (S), code `67b5af74`: below a leaf a rate rule refused, a leaf whose trust check runs at the
  noise level ($\delta_1 \le 4\nu_B$, `_LEVIN_CHASE_NOISE_FACTOR`) is counted, and after six such
  checks (`_LEVIN_CHASE_STOP_LIMIT`) the leaves below are returned as at `depth_max`, with the counts
  `num_chase_stops`, `num_chase_stopped_leaves` and `num_chase_noise_bisections`. In 07c's census
  (`levin-phase-floor-07c-census-20261119T201419`, scored by the census agent and re-scored by the Mac
  Studio orchestrator):
  - Y9: no call is unconverged with every depth-20 leaf below a refused leaf. 178 calls are
    unconverged, all group (82 at `1e-7`, 96 at `1e-8`, as at 07a); 167 have depth-20 leaves, none
    below a refused leaf, and 11 have none (read as not chases, on the user's word);
  - of 07b's 198 newly unconverged calls, 193 converge; §9.5's five stay unconverged, untouched,
    missing their budget with no depth-20 leaf; no call is newly unconverged against 07b, and 136
    rows gain `total_converged`;
  - honesty: Y4 on 312 scorings, converged and dishonest only R2-28 (1.1434, as predicted,
    `[07c-r2-28-trusted-levin-leaf-hides-a-common-error]`'s); Y6 24 of 24; Y7 $r_g \le 1$ on all 2,484
    pairs;
  - in R32 the R31 record (`G+q+r` at $(10^5, 10^6, 10^6)$, $z = 144627.7$) converges at 86 regions,
    honest at 0.053; regions in the census 0.917× 07b's.

  The stop reaches far beyond the chase it was measured on, and its declarations can overstate:
  `[07c-chase-stop-acts-on-unreferenced-analytic-calls]` and `[07c-stopped-leaf-declaration-overstates]`.
  The user: *"Yes, those rulings stand; make the records commit"*.

- **[07a-levin-leaf-beside-a-window-understates-its-error]** *(opened 2026-11-12 by the
  orchestrator on the user's word, from 07a's Part A, its `issues.md` item 1)* — a Levin leaf
  outside a stationary-point window, next to it, can declare an error 2.7–7.4× smaller than it
  carries, and its call then reports converged outside its declared error.
  - **Where seen.** V4's five failures (the issue above), attributed leaf by leaf against Filon
    references (`tools.filon_reference` Route B; 07a's Part A, `out/attr/attr_tables_final.md` and
    `out/stop_2_report.md`). In each, the whole excess is in the Levin leaves outside the window
    (H3), and almost all of it (share 0.999–1.008) in one leaf at the window's upper edge:

    | call | $\lvert v - {\rm ref}\rvert/\text{abserr}$ | the leaf | depth | its true error / its $e'$ |
    |---|---|---|---|---|
    | v08 | 3.16 | [9.23151, 28.1227] | 0 | 3.63 |
    | v09 | 2.21 | [12.8372, 24.6909] | 1 | 2.66 |
    | v12 | 3.08 | [9.23164, 26.9711] | 0 | 7.44 |
    | v17 | 2.38 | [9.23164, 26.9711] | 0 | 2.94 |
    | v22 | 2.53 | [9.23186, 9.75095] | 5 | 4.67 |

    In v08, v12 and v17 it is the seed region from the window's edge to the end of the span, solved
    once and never bisected. The windows' own leaves (H1, H2) are 1e-9 to 5e-7 of abserr. Every
    attributed call closes against its reference to at most 3.3e-3 of the tolerance (24 calls,
    checked independently by the orchestrator).
  - **What it is not.** Not the window's early stop: none of 07a's seven stop variants changes any
    of the five, and with no stop at all the values are unchanged after ~320× the regions. Not O9:
    on the H3 leaves carrying the excess, their parents and siblings (120 regions), no route changes
    under the true phase variation (0.47–1.06× 07's estimate on the main leaves, all far above
    $20\pi$, so the LU route either way), and $\theta'$ changes strict sign on none.
  - **How far.** Not measured beyond V4. Of the cross-check's 396 class-(c) rows, 12 are in V4: on
    them 07 is 0.0005–3.16× its error from the reference and 06m 497–$5.2\times10^5$×, so 07 is
    nearer on every one, and 5 of the 12 are these failures. Whether the two pairs with $r_g > 1$
    (`3-14501`, `3-35006`) are this issue is not measured.

  **Impact:** a converged stationary-point call can lie outside its declared error by up to ~3×
  on the calls referenced, with the excess in a leaf no window rule touches. Why the leaf's
  declaration passed (its residual, $\Delta_1$, trust state) is not yet measured.

  **Next step:** a prompt of its own. The user: *"H3 defect: yes, this is an issue to fix in a
  separate prompt."* Measure why the leaf's $e'$ understates on the five, fix it, and re-score V4
  and the two pairs. Its measurement includes **a random reference sample of the 396 class-(c)
  rows**: about 30 rows, stratified by band and $k$, each read with FCC r1 and r2 under 07's V4
  rule. It decides on a proper draw whether 07 or 06m is right where they disagree, and scores 07's
  own honesty at its stated error. That is this issue's "how far", and the fix's "before". The
  user: *"option 3 sounds good for the H3 prompt"*. Cost from the cross-check's model: a mean of
  about 11,300 CPU-s a row, so about 16 h at six workers, with a heavy tail to cap or stratify.

  **Assigned (2026-11-13): prompt 07b** (Decisions, **07b**), which measures the leaf's mechanism,
  chooses its fix at a planned stop, and takes the class-(c) reference sample with a random draw from
  the whole census. The user: *"I think A next"*.

  **Evidence added 2026-11-13** (07a's Part C, on the user's word: *"Yes to 1–4; keep R29 for now;
  make the records commit."*): **07a's census reproduces the issue unchanged.** V4's five are
  bit-identical to 07's at 07a's code (3.16, 2.21, 3.08, 2.38, 2.53; W4), and the two pairs are at
  $r_g$ 1.385 and 1.084, both members converged (W6), each as 07a §9.5 predicted. Neither the
  window's new count nor O9 reaches the leaf. 07a's census (`levin-phase-floor-07a-census-20261112T132744`)
  is the "before" for the fix.

  **Closed 2026-11-18 by prompt 07b** (Decisions, **07b Part C**; `VERIFICATION.md` §7b). The fix is
  variant (h), code `5e19c4b6`: a trusted Levin leaf that is not solved directly is refused at a
  window edge where $|\theta'|$ at the edge node and its grid neighbour differ by more than 2×
  (the edge rule), and, touching no window, where $|\theta'|$ ranges more than 10× over its nodes
  (the range rule). In 07b's census (`levin-phase-floor-07b-census-20261117T010200`, scored by the
  census agent and re-scored by the Mac Studio orchestrator):
  - V4's 33 are honest; the five failures are at 0.032 (v08), 0.0011 (v09), 0.044 (v12), 0.0042
    (v17) and 0.0015 (v22), against 2.21–3.16 at 07a;
  - U4: of 190 referenced calls none is converged and dishonest; R1's 60 class-(c) calls, 18 of
    them converged and dishonest at 07a, are all honest (largest 0.256);
  - the two pairs are at $r_g$ 0.00046 (`3-14501`) and 0.00057 (`3-35006`);
  - in R31 the seven group records R30 understated by 2.91–59.3 of its abserr are honest at
    0.0014–0.298 (references by `tools.filon_reference`, settled on the user's word at Part C's
    stop 1, *"Yes, continue, and settle which store understates"*).

  Where the rules refuse, the call can be bisected to the depth cap and returned unconverged:
  `[07b-rate-range-rule-chases-noise-leaves-beyond-the-window-stop]`. The user: *"Yes, those rulings stand."*

- **[06b-moved-calls-declare-less-than-their-error]** *(opened 2026-10-28 by prompt 06b's census,
  its C1, on the user's word)* — where 06b's premise check now bisects a region the old exit
  accepted, the call's declared error understates its true error.
  - **Where seen.** 06b §5's W2 (`docs/levin-phase-floor/06b/census/out/cmd/35`, `37`–`39`): of 24
    moved group calls at `1e-7` with no sign change of $\theta'$, 17 have $|{\rm value}_b -
    S_{10}| > $ `abserr`$_b$, median ratio 1.79, maximum 19.7 (`b-1e-7-3-34455` call 1, `G+q+r`,
    mid band, $k = 10^5$). The reference converges ($|S_9 - S_{10}| \le 0.0066$ `abserr`$_b$ on
    all 24; $S_{11}$ agrees to 0.002 on three; the driver at `rtol` $10^{-11}$ agrees on one).
  - **The values improved; the declared error fell further.** Against each call's own request,
    $b$ misses on 4 of 24 (at most 3.42×) and 06a on 23 of 24. $b$'s `abserr` is 1/10 to
    1/16,500 of 06a's. 06a's covered its true error on 23 of 24, through the over-wide floor that
    06b removed. So the calls now report `converged` while 4 of 24 sampled are outside tolerance.
  - **The mechanism, as far as measured.** On two calls (#21, #4) the driver at `rtol` $10^{-11}$
    returns $b$'s value exactly, with the same 4 and 2 regions, each resolved: residuals
    $3\times10^{-39}$–$1.2\times10^{-34}$ and floors $7\times10^{-39}$–$1.6\times10^{-34}$, against
    errors of $4.4\times10^{-33}$ and $9.5\times10^{-34}$. The error is common to a region and its
    halves, so the step-(4) residual cannot see it, and eq. (151) does not bound it. What it is
    has not been diagnosed.

  **Impact:** stored values and declared errors that are dishonest by up to ~20× on calls the
  premise check bisects, flagged `converged`. It keeps
  `[07-roundoff-exit-assumes-bisection-cannot-help]` open (Decisions, **06b close**). Prompt 06c's
  single budget uses the same per-region error estimates, so it inherits this: a budget met on
  estimates that miss a common error is not met.

  **Next step:** for the user: diagnose what the common error is on one of the 17 calls, before
  any remedy, and decide its order relative to 06c.

  **Assigned (2026-11-13): prompt 07b** (Decisions, **07b**): the 24 calls re-scored at 07a's code
  against their references, and any still dishonest put through 07b's mechanism checks beside H3's
  five, to test whether it is the same mechanism. The user: *"Q3 - yes, include this"*.

  **Narrowed 2026-10-30** by 06c's Part B. X4 fails on 263 and 302 rows of 8,092; on the four
  worst rows' most-violating calls, referenced, 06b's error is 116–445× its declared error and
  06c's 0.11–0.61× (`06c/census/issues.md` C3). Y1's 18 rows outside the stationary point show
  the same at rehearsal scale: R18 within its error (0.006–0.37), R17 (06b's code) not
  (1.5–68×) (`06c/y1-references/`). 06c's code no longer shows the pattern on the calls
  checked; X1's one failure is `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`'s.

  **Closed 2026-11-18 by prompt 07b** (Decisions, **07b Part C**; `VERIFICATION.md` §7b). Re-scored at
  07a's code in 07b's Part A, 20 of the 24 were honest. The four that were not (`0-12977` #5 at 2.20,
  `1-2174` #2 1.36, `2-14345` #3 6.01, `2-34473` #3 1.39) include Part A's carriers of the common error
  of a trusted Levin leaf away from a window (its `issues.md` item 1). In 07b's census (U6) **all 24
  are honest** against $S_{10}$ by 06b's rule, all converged, at $1.8\times10^{-5}$–0.83; the four
  at 0.049, 0.0013, 0.83 and 0.00014. The user: *"Yes, those rulings stand."*

- **[07-iroff1-window-stop-can-leave-a-call-dishonest]** *(opened 2026-11-10 by the orchestrator
  on the user's word, from 07's census, its `issues.md` item 1)* — 07's §1.3 stops a window's
  refinement when QUADPACK's `iroff1` count reaches 6, and returns its leaves floor-limited. Where
  some of the window's leaves are still falling when it stops, the call can report converged with a
  value outside its declared error.
  - **Where seen.** V4 (07's census on A3 v2, `docs/levin-phase-floor/07/census/out/v4/report.md`,
    `VERIFICATION.md` §7.4): 5 of the 24 new stationary-point group calls are not honest, against
    readings that agree to 0.004 of the tolerance or better:

    | call | unit | $\lvert v_g - {\rm ref}\rvert/\text{abserr}_g$ | 06m |
    |---|---|---|---|
    | v08 | `g-1e-7-1-38834` | 3.16 | $3.0\times10^4$ |
    | v09 | `g-1e-8-3-34962` | 2.21 | 639 |
    | v12 | `g-1e-8-0-14299` | 3.08 | $9.1\times10^3$ |
    | v17 | `g-1e-7-0-1772` | 2.38 | 497 |
    | v22 | `g-1e-8-3-14096` | 2.53 | $1.67\times10^4$ |

    Each is a converged `G+q+r` call that locates one root, with no leaf at `depth_max` and a
    maximum depth of 6–14. Its one window was stopped by `iroff1` at 6 while 4–13 of its leaves were
    still falling; the window's `max_depth_at_stop` was 5–6. Each is class (c) of the cross-check.
  - **How far.** Over the census, 1,157 of 2,470 windows stop at `1e-7` and 1,195 at `1e-8`; 1,153
    and 1,192 of them with a leaf still falling (`leaves_falling_at_stop` 0–29), in calls nearly all
    converged (1,146 and 1,183). §2.3 saw the same on 8 of its 14 calls, all honest (the agent's O8,
    the note's §B.5). The cross-check's only pairs with $r_g > 1$, `3-14501` (1.39) and `3-35006`
    (1.08), both converged `G+q+r` calls at $k = 10^5$, are candidates for the same cause; not
    measured.
  - **Against 06m:** at 06m's code the same five calls are 497–30,400× their abserr from the
    reference, so 07 is far nearer; but its declared error still understates.

  **Impact:** a converged stationary-point call can lie outside its declared error, by up to about
  3× on the calls referenced. How many of the census's 1,153 and 1,192 windows stopped with a leaf
  falling leave their call dishonest is not measured.

  **Next step:** a window stopped by `iroff1` should not stop while its leaves are still falling, or
  should declare what they would still lose; then re-score V4's five and the two cross-check pairs.

  **Assigned (2026-11-10): prompt 07a** (Decisions, **07 results**), not yet written, with
  `[07-c2-gate-threshold-was-never-measured]`'s O9. The user: *"I agree we fix the early roundoff
  stop and the O9 problem. These are issues where the problem and the fix are both clear."*

  **Narrowed (2026-11-12) by 07a's Part A.** The premise is refuted.
  - None of the seven stop variants moves any of the five. With no stop, they stay unconverged at
    about 320× the regions, with values unchanged.
  - The excess lies outside every window, in one Levin leaf beside it:
    `[07a-levin-leaf-beside-a-window-understates-its-error]`, opened the same day.
  - The stop is still made `dqage`'s count with a value test of $\min(10^{-5}, {\rm rtol})$,
    defensively, on the user's word (Decisions, **07a Part A**; 07a §1.2, §9).
  - **The closing condition is amended** (07a §9.6). It closes in 07a's records commit if §6's W7
    (the stop's change is small) and §5 hold. The five calls and the two pairs are carried by the
    issue below. The user: *"Yes to the §9.6 closing condition"*.

  **Narrowed (2026-11-13) by 07a's Part C; the closing condition is not met.** §5 holds; **W7
  fails** (`docs/levin-phase-floor/07a/census/out/scores/w7_detail.json`, `VERIFICATION.md` §7a).
  Of 4,774 calls with a window at both codes and no route, LU or location change, those at `1e-7`
  move by at most $1.8\times10^{-7}$ of 07's abserr, but **25 at `1e-8` move by 0.0066–0.145**:
  - every one a lone-`G` group call (group index 0) with minima windows, 19 with 19 minima at
    $k = 10^5$ and 6 with 6 minima at $k = 3.14\times10^5$;
  - at 07 one window in each stopped at `iroff1` 6; at 07a none stops (`iroff1` 4–5), because the
    value test is now at $\min(10^{-5}, {\rm rtol}) = 10^{-8}$;
  - their abserr and `converged` are unchanged, and their regions change by 0 or 1.

  Part A's 430 calls, the basis of W7's threshold, were all `G+q+r` and held no minima window. No
  reference was taken for the 25, so **which code is nearer is not known**; the two differ by less
  than either's declared error. The user: *"Yes to 1–4; keep R29 for now; make the records
  commit."*

  **Next step:** references for two or three of the 25, the largest movers first (the six-minimum
  calls at $k = 3.14\times10^5$: `h-1e-8-0-33950` 0.145, `h-1e-8-0-2006` 0.137), by 07's V4 method; they may join the random reference sample of
  `[07a-levin-leaf-beside-a-window-understates-its-error]`'s prompt. It closes if 07a is honest
  on them. 07a's assignment ends with its records commit; the issue is not yet assigned.

  **Assigned (2026-11-13): prompt 07b** (Decisions, **07b**), for its references: three of the 25,
  read in 07b's Part A and scored at 07a's and 07's code. The user: *"Q2 - yes, include these extras"*.

  **Closed 2026-11-18 by prompt 07b** (Decisions, **07b Part C**; `VERIFICATION.md` §7b). Part A
  read references for three of W7's 25 (`0-2006`, `0-33950` and `3-13615`, group call 0 at `1e-8`,
  with the other rtol's call on each integrand). All six are honest at 07a's code and at 07b's, at
  most 0.026 of abserr (07b's census, U4's R3-W7). Where referenced, both codes are honest, and the
  25 move by less than either declared error. The user: *"Yes, those rulings stand."*

- **[07a-trust-check-auxiliary-route-moves-the-declared-error]** *(opened 2026-11-13 by the
  orchestrator on the user's word, from 07a's Part C: the census agent's `issues.md` item 5 and the
  rehearsal agent's item 1)* — a call's declared error can move by a large factor when one of the
  trust check's auxiliary solves (a quarter, or a comparison half used as `data_L`/`data_R`)
  changes its C2 route or LU choice, while every returned region's own solve is unchanged. The
  trust test's ratio and its trusted value then change, and with them which regions are accepted.
  A routing decision near a threshold on a solve whose value is never returned thus sets how much
  error the call declares.
  - **Where seen.**
    - **R30 against R29** (`docs/levin-phase-floor/07a/rehearsal/out/trust_reading.txt`): 49 group
      records moved in abserr alone, by −19 % to +180 %, value, regions and location unchanged. The
      replay puts each on exactly one auxiliary solve: quarter route 19, quarter LU 22, comparison
      half LU 7, comparison half route 1. That R29's matching solve differed only in that decision
      is inferred from the recomputed estimate; R29's tree no longer exists.
    - **07a's census** (`docs/levin-phase-floor/07a/census/out/scores/summary.json`, `aux_only`,
      and `moves_beyond.json`): of the 15,847 calls whose only route or LU changes are auxiliary,
      the declared error moves 0.09–5.1× (the middle 80 % within $3.3\times10^{-5}$ of 1); **47
      shrank by more than 2×** and 70 grew by more than 2×. At `3-678` (`G+q-r` and `G-q+r`, both
      rtols) it shrank to 0.090 of 07's, the call going from 12 regions to 1, while the value moved
      by 2.0× the new abserr. Four calls moved by more than 07's abserr (1.08 and 1.09) and within
      07a's, which grew 1.8–1.9×: `3-843`'s analytic J2 at both rtols (one region, a comparison
      half's route changed) and `3-13508`'s `G+q-r` and `G-q+r` at `1e-7` (117 regions → 18).
  - **What is known.** `3-678` is referenced (07's V4 method, `census/out/refs/report.md`): 07a is
    honest at 0.491 of its abserr, 07 at 0.135 of its own. The other 46, and the four that moved
    beyond 07's abserr, are unreferenced. No `converged` flag changed in the census.

  **Impact:** not known to be dishonest. A declaration that jumps 11× on a near-threshold routing of
  an auxiliary solve is fragile: on a call less benign than `3-678` the shrunken declaration could
  understate.

  **Next step:** references for a sample of the 47, the largest shrinkages first, and for `3-843`
  and `3-13508`, by 07's V4 method. If any is dishonest, the trust check should not let an
  auxiliary solve's route set the declaration, for example by solving its auxiliaries on the route
  of the region they test. Not assigned.

  **Assigned (2026-11-13): prompt 07b** (Decisions, **07b**), for its references: `3-843`'s J2 and
  `3-13508`'s `G+q-r` at `1e-7`, and the four of the 47 whose abserr shrank most, read in 07b's
  Part A and scored at 07a's and 07's code. The user: *"Q2 - yes, include these extras"*.

  **Closed 2026-11-18 by prompt 07b** (Decisions, **07b Part C**; `VERIFICATION.md` §7b). Part A's
  references (R3-aux, both rtols), scored in 07b's census: `3-13508`'s `G+q-r` #2 is dishonest at
  07's code (1.04) and honest at 07a's (0.020) and 07b's (0.052); `3-39138` #2 and #3 are at 0.064
  (07a) and 0.014 (07b); `3-843`'s J2 at 0.556 under both; `2-21486`'s a9 at 0.016; `0-33666`'s a13
  is not scored (its readings disagree by more than min(abserr)/100) and is honest at 0.030 either
  way. `3-678` (07a's reference) is at 0.491 at 07a and 0.00023 at 07b. No shrunken declaration was
  found dishonest; the route sensitivity remains a property of the trust check, not known to
  understate. The user: *"Yes, those rulings stand."*

- **[06-levin-accepts-a-region-across-a-stationary-point]** *(opened 2026-10-27 by prompt 06, its
  rehearsal agent's P1, investigated from the laptop)* — `adaptive_levin_sincos` accepts a Levin
  region that contains an interior stationary point of its phase, with an error estimate far too
  small.
  - **Where seen.** Two R14 rows at $z_{\rm response} = 250$, $(k,q,r) = (3.162\times10^5)^3$ and
    $(10^5, 3.162\times10^5, 3.162\times10^5)$. Group G+q+r on $z \in [250, 5.42\times10^9]$ is
    stationary at $z_* = 10211.3$ ($c_s = 1/2$) and $z_* = 275.0$ ($2qc_s = k$). Each is accepted
    as one region of 3 evaluations. The totals are wrong by $1.28\times10^4$ and 555 times their
    declared error, the group by $6.8\times10^{-3}$ and $1.2\times10^{-3}$.
  - **The mechanism.** The region's estimate, and those of its two halves, all lack the
    stationary-phase term, so the step-(4) residual is about $10^5$ smaller than the true error. The
    miss equals the leading stationary-phase term to $10^{-5}$. The relative test can also be passed
    through another part of the region. At rtol $10^{-9}$ and $10^{-11}$ the eq. (151) floor, with a
    small but finite $G_0 = \min|\theta'|$, accepts the region as round-off-limited instead.
  - **Why R13 was right.** Its noisier phase lifted the root's residual over rtol, by factors 2.05
    and 1.008, through the unrelated high-$z$ half, and bisection then found the point. 06's
    integrand is the more accurate of the two; it removed the noise that had rescued these rows.
  - **Not closed by C2.** The C2 total-variation gate diverts only regions whose phase varies by less
    than $6\pi$ (`levin_quadrature.py`, `_adaptive_levin_subregion_impl`). Its regression case puts
    the stationary point at $x = 1/2$, the first bisection point. The one-loop reconciliation's
    "already closed" (`docs/one-loop-planning/resonance-scaffolding-v1/sigw-resonance-reconciliation.md`
    §1.5, §3.1) is wrong, and carries a dated correction note. The QCD review's Levin benchmark
    (§5.2) is in exact radiation, where no isolated stationary point exists.

  **Impact:**
  - **Structural, not an edge case.** The stationary point is the Kohri–Terada resonance, where the
    signal is expected to come from, and nearly every triangle with $\Sigma = (q+r)/k > \sqrt3$
    has one wherever $c_s(z_*) = 1/\Sigma$. A stored `total_abserr` on such a group is not
    trustworthy, in stores built at either tree, A3 v2 included.
  - 06 makes the failure likelier, by removing the noise that sometimes forced the bisection.
  - Any error budget built from the stored errors, the one-loop integral's included, waits on the
    fix.
  - It may bear on 06's S4 and S5 failures; not separated.

  **Next step:** prompt 07, a generic fix to the integrator, in this campaign, before the next
  production build (the user, 2026-10-27; Decisions, **06 P1** and **G2 Q4 (i)–(ii)**).
  - **Locate the stationary points before integrating,** from each group's closed-form $\theta'$:
    the sign changes, and the near-zero minima where two points are about to coalesce (the QCD and
    $e^+e^-$ caustics). Split the range there, and give a small window around each to a rule that
    resolves the phase directly.
  - **Guard the driver,** as a safety net: no Levin acceptance, and no round-off-limited exit, for a
    region whose $\theta'$ changes sign or nearly vanishes on its nodes.
  - *(Moved out of 07 on 2026-10-27, by the user: how late the time integral must run, for the
    configurations that resonate during the QCD crossover and $e^+e^-$ annihilation, is physics,
    and is `[06-time-integrals-must-reach-late-resonances]`.)*
  - **Regression cases:** the two R14 rows with 06's reference, and a synthetic case with the
    stationary point off any bisection point.
  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §6.3;
  [`docs/levin-phase-floor/06/p1/report.md`](../../docs/levin-phase-floor/06/p1/report.md).

  **Measured across A3 v2 (2026-10-27, prompt 06a's scan, issues X1–X2).** At the current code and
  `1e-7`, θ′ was sampled on 4,097 points per Levin call.
  - **Where:** 720 of 37,325 calls hold an interior sign change, in 720 of the 9,280 rows, all in
    group `G+q+r`. 412 are in the low band, 308 in mid and none in seam.
  - **What is accepted across them:** in every one a region is accepted across the point. 623 of
    those regions are at depth 0, the whole call accepted as one region, P1's pattern. 677 are
    Levin regions and 238 are phase-limited.
  - **Depth:** every A3 v2 row deeper than 11 is one of these rows, with its deep regions at the
    point.
  - **The limit:** two points closer together than the grid spacing (median $2.5\times10^{-3}$ in
    $\log(1+z')$) are not seen.
  - **For 07:** `docs/levin-phase-floor/06a/out/scan_listed_regions.csv` lists every such region.
    The next step is unchanged.

  **Narrowed 2026-10-30** (06c's Part B and the orchestrator's references,
  `docs/levin-phase-floor/06c/y1-references/`): 06c §4's Y1 fails on 30 of 838 rows. The 12 worst,
  all equilateral, hold this point in `G+q+r` at $z \approx 10211$, where $c_s = 1/2$, so every
  equilateral row has it whatever $k$. On each row one code leaves the point inside a coarse
  region and reports converged while wrong by $4.5\times10^3$–$1.6\times10^6$ × its declared
  error: 06c's (R18) on 10 rows, 06b's (R17) on 2. Against the references R17 is within on 6,
  R18 on 2, neither on 4. On the other 18 rows R18 is within its error (0.006–0.37) and R17 is not
  (1.5–68×): 06c fixed those. The depth-20 check found one more of the class, `*-1-2174` call 1,
  with a zero of $\theta'$ at $z \approx 279.5$, the only sampled call that pinning the end nodes
  leaves at depth 20. **For 07:** the 12 rows' references are scored in 07's §6 (07 §9 point 8).

  **Narrowed 2026-10-31** by 06e's census, its D5: at `1e-8`, `g-1e-8-1-2174` call 1, the
  depth-20 check's stationary-point call, converges at depth 7 with 18 regions on depth20-tiling's
  pinned value, $1.678\times10^3$× its declared error from 06c's census value; at `1e-7` it stays at
  depth 20, unconverged, near 06c's value. Probably converged and dishonest; no reference
  (`docs/levin-phase-floor/06e/census/issues.md` D5). **For 07:** a row of this class reported
  converged at one rtol.

  **Narrowed 2026-11-03** by 06g's Part B (`docs/levin-phase-floor/06g/`), against references
  whose four readings agree (two implementations, two resolutions; the tool fixed for a stationary
  point inside a segment, §4 `[06g-filon-route-b-inverts-through-a-stationary-point]`).
  - **06e's D5 is confirmed.** `g-1e-8-1-2174` call 1 (z12) is reported converged at depth 18 under
    06g, and is $1{,}681$× its declared error from the reference (06h: $1{,}678$×). At `1e-7` (z00,
    the same integrand by bytes and at 65 points) it is unconverged at depth 20, 0.018 from it.
  - **Twelve rehearsal rows** of 06g's V1 ($k = q = r$, sub-interval 1's `G+q+r` call) each hold a
    stationary point. 06h's code is $4.5\times10^3$–$6.0\times10^5$× its error from the reference on
    all 12; 06g is within its error on all 12, at most 0.942.

  Levin's declared error is not claimed valid at a stationary point. The user, 2026-11-03: *"What
  needs to be true is that z12 works after 07."* **For 07:** z12 and V1's 12 calls, with their
  references and captures (06g's `references/`), are its test cases.

  **Closed 2026-11-10 by prompt 07, on the user's word** (Decisions, **07 results**;
  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §7). The user: *"I didn't
  address this, but yes, please close it"*. The basis is V2: on 07's census at the code `adffa21b`,
  no returned Levin leaf holds a sign change of $\theta'$, in 182,066 calls scanned (every group call
  at both rtols, every analytic call at `1e-7`), against 677 such regions at 06a's code at `1e-7`
  alone. Every stationary point the scan finds is located (V3, 0 violations in 170,582 calls), and
  its window is integrated directly by Clenshaw–Curtis.
  - **The test cases.** z12 is honest at 0.718 of its error (06m 1,681×), z00 at 0.718; V1's twelve
    are honest on R28 and R29, worst 0.218 (06h $4.5\times10^3$–$6\times10^5$×); P1's two R14 rows
    at 0.020 and 0.263 (R27, the parent, $5.6\times10^5$ and $4.1\times10^4$).
  - **The rest of the 720.** Calls that locate nothing equal 06m's bit for bit (V1). Rows at depth 20
    fall from 192 to 77 at `1e-7` and from 213 to 83 at `1e-8`; in the 720, from 139 to 24 and from
    157 to 27. Unconverged group calls in the 720 fall from 311 to 64.

  **What stays open elsewhere.** V4's five calls not honest (2.21–3.16× their error, each converged
  with a window stopped while its leaves still fell) are
  `[07-iroff1-window-stop-can-leave-a-call-dishonest]`, assigned to 07a; a phase Rule A skips that
  still reaches the Levin solve (O9) is `[07-c2-gate-threshold-was-never-measured]`, also 07a's;
  V5's leaves at the cap are G2's L2, reopened for 08 (Decisions, **G2 L2, reopened**); the 786
  calls where 07 and 06m disagree undecided are recorded in 07's log; the late resonances are
  `[06-time-integrals-must-reach-late-resonances]`.

- **[07-location-on-an-identically-zero-rate]** *(opened 2026-11-08 by the orchestrator on the
  user's word, from 07's Part B stop 1; proposed by the rehearsal agent)* — 07's location
  (`_locate_stationary_points`, §1.1 step 2) takes each exact-zero sample of a phase rate as a root.
  When the rate is identically zero every one of the 4,097 samples is a root; with $\theta$
  constant each window is the whole span, the windows merge, and the one window is cut at every root.
  - **Where seen.** R28 (`levin-phase-floor-07-r28-guard-20261108T001916`, at `74600350`): 26
    `q-r` group calls in rows with $q = r$, from the regime with $G$ smooth and $T_q$, $T_r$
    oscillatory (`ComputeTargets/phase_groups.py`, phases $\theta_q \pm \theta_r$). On the worst,
    $(10^5, 10^6, 10^6)$ at $z = 6.985\times10^9$, $\theta$ and $\theta'$ are exactly 0.0 at every
    scan sample. Each call took 4,102–5,505 forced Clenshaw–Curtis pieces and about 110 s, against
    1–68 regions at R27; the store's summed regions went from 114,826 to 227,883. All 26 are
    `phase_limited` in R28.
  - **Honest.** Three calls referenced on the Mac Studio by composite 20-point Gauss–Legendre on
    $2^m$ panels, $m = 6$–14, with QAGS as a second rule: R28 at 0.179, 0 and 0.069 of its declared
    error, R27 at 0.0021, 0.0014 and 0.0006 of its own, which is $10^4$–$10^6$ times larger. On the
    worst call the reference's stated error ($4.6\times10^{-36}$, set by QAGS) exceeds R28's
    declared $7.9\times10^{-37}$; the Gauss–Legendre values agree to $5.9\times10^{-39}$ from
    $m = 8$, and R28's honesty there rests on that agreement.
  - **Why the C2 gate did not catch it.** The gate (`_adaptive_levin_subregion_impl`,
    `phase_span < SIX_PI`) would send the span to Clenshaw–Curtis, its phase span being 0; location
    runs first and does not consult the phase's variation.

  **Impact:** cost, not honesty: about 110 s per such call against a census budget of 300 s per
  unit, and a V3 failure for a known reason (4,097 roots where the scan of sign changes finds none).
  A3 v2 holds rows with $q = r$; how many such calls it has is not measured.

  **Next step:** prompt 07 §10, Rule A: a phase whose total variation on the scan is below
  `SIX_PI` is not located. A second code commit for 07, then R29 (the note's §B.6). On the user's
  word: *"Please make the fix as an amendment of 07."*

  **Closed 2026-11-08 by prompt 07's amendment §10 (Rule A), its second code commit on the laptop,
  committed and not pushed, review pending** (Decisions, **07 Part B stop 1**): in
  `_locate_stationary_points` each phase's total variation $V_i = \int|\theta_i'|\,dx$ is estimated
  by the trapezoidal rule on the 4,097 scan samples, and a phase with $V_i <$ `SIX_PI` is not
  located, reported under the new result key `location_skipped_phases` (index and $V_i$); for a
  basis of several phases the nodal guard tests such a phase for a sign change. Measured:
  - **The zero-rate case** (test 13 (a), `_Basis_SinCos` with $\theta \equiv 0$, $f = (e^{-x}, \cos 3x)$
    on $[0, 1]$): nothing located, the phase reported skipped with $V = 0$, one region, bit-identical
    to the call with the location bypassed, honest (0.0056 of its abserr). With Rule A off
    (breakage (x)) the same call locates 4,097 points and makes 4,102 window pieces, as R28 did.
  - **§2 re-run on the amended code** (`docs/levin-phase-floor/07/calibration/rule-a/out/`,
    `compare_run2.txt`): 148 §2.2 units, 105 §2.3 units and 8,640 LiouvilleGreen calls (4,320 under each
    code): no call skips a phase, and every one is bit-identical to run 2; the rungs do not move ($\Phi_w = 2\pi$, $\Lambda_c = 4$).
  - Test 13 (a)–(d) in `test_levin_stationary.py`; breakages (x) and (xi) caught.
  R29, at the amended code, takes R28's place in Part B (the note's §B.6).

- **[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]** *(opened 2026-11-03 by
  the orchestrator, from 06g's census C1, C2, C4 and C5)* — Outside the 720 stationary-point rows,
  06g's rule (b) refines slow leaves ($1/4 \le r < 1$, $\Delta_1 > \phi_P$) to `depth_max` and
  returns them untrusted. Calls that meet their request on abserr therefore report unconverged.
  - **Where seen.** 06g's census on A3 v2 (`docs/levin-phase-floor/06g/census/`):
    - V8: 801 calls in 470 rows at `1e-7`, and 827 in 474 at `1e-8`, lose convergence, every one a
      `G±q±r` group call. They meet their request at a median 0.035 of it.
    - V5: 966 and 996 group calls reach `depth_max`, against 0 and 1 under 06h.
    - V6: Z2's call ends `node_limited` only at depth 20.
    - Cost: the census took 5 h 40 min against 2 h 33 min; unit wall rose ×3.43 and ×2.96, and
      group-call regions ×4.95 and ×3.81.
  - **The slow leaves.** 4,342 at `1e-7`, all at depth 20.
    - $r$ clusters at 1/2: 1,763 within 0.01.
    - $\Delta_1/\phi_P$ has median 2.27.
    - $r$ settles only in the ancestor chains' last levels.
    - They sit at a median of 2 points per call, none at its ends, with the same distribution in
      every group.

    A ratio fixed at 1/2 is what a finite jump in the integrand inside a leaf gives: the error then
    halves exactly with each halving.
  - **The values are honest.** On 12 sampled lost calls, referenced, $g$ is within its abserr on
    11 (v03 1.20). 06h, reported converged, is within on 9.

  **Impact:** a `converged` flag that is false on calls whose answers are right, and a census 2–5×
  dearer, which would also confound 07's comparison against this census.

  **Next step (proposed, not ruled):** a measurement with no code change. It would place the slow
  leaves' clusters against the integrand's representation seams (the phase splines' knots, the
  tables' nodes, switch midpoints and breaks: `tools/filon_reference.production_edges`). Then a
  prompt: either the seams are passed to Levin as breakpoints, or a leaf whose $r$ is stable along
  its chain is trusted on extrapolation.

  **Assigned (2026-11-03): measured by prompt 06j, its Part S** (Decisions, **06j**). A remedy, if any, is for the user after 06j's results.

  **Narrowed 2026-11-03** by 06j's Part S (`docs/levin-phase-floor/06j/out/results.md`,
  `partS_leaves.csv`, `partS_nodes.json`; 24 lost calls, 142 slow leaves; S1–S4 fail). The slow
  leaves are **rounding that scales with the leaf's width, not a non-smooth point**:
  - **Not seams.** 141 of 142 hold no representation seam, at a median of 206 widths from the
    nearest; the calls' trusted deep leaves hold one at the chance rate (1.7 % against 1.6 %). The
    one that does, s07, shows no jump in the integrand, and splitting it there restores no trust.
  - **Noise.** A few-ulp move of the nodes, or of the integrand's inputs at them, changes $V_P$ by
    0.34–795× $\Delta_1$. Below depth 20, $r$ wanders around ½ on every branch (p10–p90 0.16–1.5),
    not only on one holding a feature.
  - **75 leaves, $\Delta_1/\phi_P < 2$** (median 1.49): $\Delta_1 = |E_P - (E_L + E_R)|$ to 0.6 %,
    the difference of three solves' signed node errors (06e's node term), each proportional to its
    width, which fixes $r$ at ½. Correcting each solve by $-E$ removes 99.8 % of $\Delta_1$. Rule
    (b)'s noise clause compares $\Delta_1$ with $\phi_P$, which declares only $|E_P|$.
  - **67 leaves, $\Delta_1/\phi_P \ge 2$** (up to 25): the node errors explain about half of
    $\Delta_1$; the rest is inside the integrand's input sensitivity at the nodes.
  - **A note, not an issue** (06j's J3, the user: *"fine"*): at s07's seam, a table node of `tau`,
    `cs_tau` and `friction_F` coinciding with spline knots, `theta_mod_2pi` steps by 5e-13 to
    1.1e-12 rad, a step that does not shrink with the stencil; below the stencil's noise, not
    investigated.

  **What a remedy would have to do.** Give the trust test a noise level that covers every solve
  $\Delta_1$ and $\Delta_2$ are differences of (at least $|E_P| + |E_L| + |E_R|$, the quarters' for
  $\Delta_2$, and the nodes' evaluation jitter for the second population), or form them from values
  corrected by $-E$. Passing seams to Levin as breakpoints would not address these leaves. **It
  must keep refining leaves like the ones 06h trusted wrongly on V2's rows** (06j's Part W):
  $\Delta_1/\phi_P$ 5.8 to $1.2\times10^7$ at $0.26 \le r \le 0.67$. The two kinds meet on the
  $\Delta_1/\phi_P$ axis only at the low end (c07's 5.8), and overlap fully in $r$.

  **Next step:** for the user, whether a remedy prompt (06k) is written, and what it does.

  **Narrowed 2026-11-04** by the orchestrator, reading 06j's replays of its 24 lost calls (after 06j;
  Decisions, **06k**): **the impact is cost and the flag, not accuracy.** Each slow leaf's value is
  $10^3$–$10^7$ × its call's abserr (the calls cancel heavily), but its $\Delta_1$ is about
  $10^{-12}$ of its value. The sampled slow leaves' declarations sum to $5\times10^{-10}$–$1.7\times10^{-3}$
  of the call's abserr (median about $4\times10^{-8}$). So the value at the cap is not biased by
  them by any amount that matters, and their part of the error bar is an overestimate on the first
  population. On the second it may be an underestimate, by an amount the tables do not bound;
  that sensitivity to the inputs is shared by every leaf. Stopping earlier on a rule that stops only
  noise leaves would change both by the same negligible order. A rule on $r$ alone would not: it
  would re-admit 06h's kind of leaf.

  **Assigned (2026-11-04): measured by prompt 06k** (Decisions, **06k**): three routes, each at
  leaf level and on a census run of its own. A remedy, if any, is for the user after 06k's
  results.

  **Narrowed 2026-11-05** by 06k (`docs/levin-phase-floor/06k/out/results.md`; `VERIFICATION.md`
  §6k), four scratch variants of `_adaptive_levin`, each with a census of its own on A3 v2. **No
  route passes as a candidate remedy** (L1, C2, H1 and S1 must hold, and K1 for routes 1 and 2):
  - **Every route brings convergence back and costs less.** Of V8's lost calls outside the 720,
    98.6–100 % converge (C1); unit wall falls to 0.78 (route 1), 0.60 (route 2), 0.62 (route 2
    literal) and 0.30 (route 3) of 06g's (06h 0.32). Calls at `depth_max` outside the 720 fall from
    966 and 996 to 14 and 16 (route 1), 2 and 2, 42 and 43, and 0 and 0.
  - **Every route loses a few calls 06g converges** (C2): 7, 5, 53 and 1 outside the 720. Under
    routes 1, 2 and 3 all are `node_limited` at `1e-8`, where $\sum e'$ meets the request and
    $|\sum E|$ holds the call above it (`[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`'s
    mechanism; route 1's 7 have abserr 1.00–1.08× 06g's). Route 2 literal's other 51 end on an
    untrusted leaf at `depth_max`.
  - **Route 1** ($\Delta_1$ against $\nu_1 = \phi_P + \phi_L + \phi_R$) fails only C2 and K1. It
    trusts none of 06h's carrying leaves (L1), reaches 80.3 % of 06j's slow leaves (L2), moves no
    value past both errors (S1, 0 calls), and leaves no reference worse (H1; worst v03 1.185, 06g
    1.203). Its yardstick is not a noise level: where a Levin parent's halves are Clenshaw–Curtis
    solves, $\phi_L + \phi_R$ can be hundreds of times $\phi_P$, and 89,171 of its 229,338 trust
    firings sit at $\Delta_1/\phi_P \ge 5.8$ (up to $1.1\times10^4$).
  - **Route 2** ($\Delta$s and $r$ from values corrected by $-E$, as built where rule (b) finds a
    leaf untrusted, and literally on every checked leaf) reaches only 40.1 % of the slow leaves.
    **A constraint on any remedy built this way:** a leaf trusted on $r_c$ returns $Q$ uncorrected
    while its declaration, built on $\Delta_{1c}$, leaves out the node error by which $Q$ differs from
    $V_P$. S1 finds 10 calls in 5 rows moving past both errors, worst 1.323; eight are single-region
    analytic J1, Y1 and J2 calls. The literal reading also withdraws trust 30,158 times in the
    census, many at $r < 1/4$.
  - **Route 3** (untrusted leaves whose declarations sum to at most $10^{-3}$ of the request left
    unrefined) recovers the most at the least cost, but **its premise fails**: a leaf left at
    $D \le \eta$ times the request can be off by more than the call's whole error, $D$ understating
    it by $10^3$ or more. S1 finds 46 calls in 22 rows, worst 1.645, each carried by one depth-0 or
    depth-1 leaf; H1 misses c01 (3.935) and r56 (1.492); z00, in the 720, goes from 0.018 to 1,681×.
    It leaves 06h's c01 leaf, whose request is set by atol (L1).
  - **K1's measure is the lesson common to routes 1 and 2:** neither yardstick separates the slow
    leaves from leaves far above noise, though only route 1 stays honest on every measure.

  **Next step:** for the user. Whether a remedy prompt implements route 1, a modified route (for
  instance route 1 with a yardstick that does not carry the halves' Clenshaw–Curtis floors into a
  Levin parent's test), or none, leaving the cost and the flag to 07's comparison. 07 resumes
  after that.

  **Narrowed 2026-11-05** by the orchestrator, from route 1's census checkpoint and 06k's leaf table
  (Decisions, **06l**). The user's modification of route 1 (a Clenshaw–Curtis half's floor not
  carried into a Levin parent's test) removes only part of K1's failure:
  - Of route 1's 104,662 trust firings at $\Delta_1/\phi_P \ge 5.8$, 48,131 are on Levin parents,
    where $(\phi_L + \phi_R)/\phi_P$ has median 140. The modification removes these.
  - 56,531 are on Clenshaw–Curtis parents (up to 862), which it keeps.
  - **On the 30 slow leaves route 1 trusts at $\Delta_1/\phi_P \ge 5.8$** (all Clenshaw–Curtis over
    Clenshaw–Curtis, like all 142 sampled), each half's $|E|$ is 200 to $1.6\times10^6$ times
    $|E_P|$, but $|E_L + E_R|$ is at most 3.7 % of $|E_L| + |E_R|$. The halves' node errors cancel
    in $V_L + V_R$, so $\nu_1$ passes these leaves, with $\Delta_1/\nu_1 \le 0.037$, on a term that is
    not in $\Delta_1$. They are mostly 06j's second population ($\Delta_1$ 0.8–500× the node-error
    difference). So route 1's trust there is not bounded by any floor, though its census was honest.
  - **A signed yardstick** (route B) combines the Clenshaw–Curtis halves' node errors as 06g's call
    sum does: $\nu_B = \phi_P + \phi^{-}_L + \phi^{-}_R + |E_L + E_R|$. It bounds the first
    population's $\Delta_1 = |E_P - (E_L + E_R)|$ by the triangle inequality. Estimated from 06k's
    table, it trusts 85 of the 142 sampled slow leaves (route 1 114), 7 of them at
    $\Delta_1/\phi_P \ge 5.8$, and none of 06h's carrying leaves.

  **Assigned (2026-11-05): B measured by prompt 06l** (Decisions, **06l**), with one census beside
  route 1's. The remedy prompt, 06m, implements B or A on the user's decision after 06l's results.

  **Narrowed 2026-11-05** by 06l (`docs/levin-phase-floor/06l/out/results.md`; `VERIFICATION.md`
  §6l), route B as a scratch variant with a census of its own on A3 v2:
  - **B holds every safety rule.** It trusts none of 06h's carrying leaves (L1), loses only 4 calls
    06g converges, all `node_limited` (C2), leaves no reference worse (H1; worst v03 1.182), moves no
    value past both errors (S1), and fires on Levin parents only up to $\Delta_1/\phi_P = 2.85$ (K1;
    route 1 $1.1\times10^4$).
  - **It recovers less than route 1.** Of V8's lost calls outside the 720, 93.5 % and 93.1 %
    converge (route 1 98.9 % and 98.6 %). 72 and 76 calls stay at `depth_max` (14 and 16). Its
    group-call regions are 0.84 of 06g's (0.78). Route 1 converges 91 calls B does not, each held
    under B by Clenshaw–Curtis leaves at depth 20 that route 1 never made, most with $r \ge 1$.
  - **It fails L2, on a prediction that was wrong as written.** B trusts 63 of the 75
    first-population slow leaves, the same 63 route 1 trusts, which Gate L3 makes an upper bound.
    On the 12 others, $E_P$ and $E_L + E_R$ have opposite signs, the triangle inequality is tight,
    and $\Delta_1$ exceeds the node-error difference by 0.2–0.6 %. **A constraint on any remedy
    built on $\nu_B$:** to reach these leaves it needs a margin for the node term's remainder, which
    is not measured.
  - **A, inferred from route 1's census:** of route 1's 91 extra calls, 14 rest only on Levin parents
    with a Clenshaw–Curtis half, which A removes, so A recovers at most 77 of them. On a
    Clenshaw–Curtis parent A keeps route 1's trust, which no floor bounds (§0.1 of prompt 06l).
  - On Clenshaw–Curtis parents B fires 64,869 times at $\Delta_1/\phi_P \ge 5.8$ (up to 862). On
    those parents $\phi_P$ understates the rounding in $\Delta_1$, and $\Delta_1$ is within
    $|E_P| + |E_L + E_R|$ on 69 % of B's firings, within 1 % of it on 92 %.

  **Next step:** for the user. Whether 06m implements B, B with a margin, A, or none. 07 resumes
  after that.

  **Assigned (2026-11-06): route B implemented by prompt 06m** (Decisions, **06m**), on the user's
  choice of B as measured. It is certified by bit identity with 06l's census, so 06l's verdicts are
  the code's. It closes on the user's word in 06m's records commit. The calls B leaves flagged
  unconverged are proposed then as a narrower issue, or folded into 08.

  **Closed 2026-11-06 by prompt 06m, on the user's word** (Decisions, **06m results**;
  `VERIFICATION.md` §6m). Route B is in the driver (`48cf87c0`), and its census on A3 v2 equals
  route B's on all 18,560 units and 289,482 calls (Gate M), so 06l's verdicts are the code's:
  - **Recovery.** Outside the 720, unconverged group calls fall from 06g's 1,632 in 946 units to
    114 in 84; 93.5 % and 93.1 % of V8's lost calls converge (C1). Calls at `depth_max` outside the
    720 fall from 966 and 996 to 72 and 76.
  - **Safety.** B trusts none of 06h's carrying leaves (L1), loses only 4 calls 06g converges, all
    `node_limited` (C2), leaves no reference worse (H1), moves no call past both errors (S1), and
    fires on Levin parents only up to $\Delta_1/\phi_P = 2.85$ (K1). L2 fails as scored, on a
    prediction that was wrong as written (§6l.4).
  - **Cost.** Group-call regions 0.838 of 06g's; the census 18,465 s against 20,361 s.
  - **The rehearsals.** R26 converges 48 more `QuadSourceIntegral` rows than R25 and loses none;
    rows at depth 20 fall from 76 to 23. R1 holds (0 of 864, on `total` and on the oracle).

  **What stays open elsewhere.** The 114 calls still flagged are
  `[06m-calls-flagged-unconverged-within-their-request]` (§3), assigned to 08. The 12
  first-population leaves B misses by at most 0.41 %, for want of a margin with a stated basis, are
  recorded in 06m's §0.4 and not opened. The `node_limited` losses are
  `[06g-node-limited-stop-can-end-a-call-refinement-would-converge]`'s, and the 720
  stationary-point rows are 07's.

- **[06m-leaf-values-test-restates-06g-trust-rule]** *(opened 2026-11-06 by the orchestrator on
  the user's word, from prompt 06m's code agent, its Observation 3)* — 06g's
  `AdaptiveLevin/tests/test_levin_leaf_values.py` keeps its own `trust_test()`, which restates 06g's
  noise clause, $\Delta_1 \le \phi_P$. `TestSlowLeaves.test_slow_leaf_untrusted_and_refined` asserts
  every checked leaf's trust equal to it. Under 06m the driver compares $\Delta_1$ with $\nu_B$, so
  the test passes only because route B never fires on its cell.

  **Impact:** none on any result; the test would fail on a cell where B fires, and its docstrings
  describe the rule before 06m.

  **Next step:** restate `trust_test()` with $\nu_B$ from the halves' own solves, in a follow-up
  commit after 06m's code (the user, 2026-11-06).

  **Closed 2026-11-06 by the orchestrator's follow-up commit, on the user's word** (Decisions,
  **06m Part A lands**). `trust_test()` now takes the cell's `f`, `theta` and `kwargs`. It solves
  the leaf's halves afresh at its break point, as the driver solves them, and compares $\Delta_1$
  with `_trust_noise_yardstick()`'s $\nu_B$. The test and the module docstring name the rule since
  06m. Test 3's cell passes as before. On three cells where B fires (`far(3e5)`, `noisy(512)` and
  `noisy(128)` from `test_levin_trust_yardstick`), the restated test agrees with the driver on every
  checked leaf: 203, 126 and 10 leaves. 06g's restatement disagrees on 40, 5 and 1, which are B's
  firings.

- **[06g-g-plus-r-rows-move-past-both-errors]** *(opened 2026-11-03 by the orchestrator, from 06g's
  census C3)* — V2 fails. Outside the stationary-point rows, 5 rows at each rtol move on `total`
  by more than the sum of the two codes' errors, worst 2.164 (`0-12959`).
  - In each row the move is in the `G+r` call (index 1): $7.1$–$7.2\times10^{-33}$ against abserrs
    of 3–$7\times10^{-34}$. Under 06h that call has 2 leaves; under 06g it has 12–16.
  - At call level, 62 calls in 59 rows (`1e-7`) and 80 in 75 rows (`1e-8`) move beyond both errors,
    all group calls, all on a different partition.
  - The oracle holds (worst 0.499).

  **Impact:** at least one of the two codes is dishonest on each such call. Which one is not
  measured; no reference was made.

  **Next step (proposed):** reference the 5 rows' `G+r` calls with `tools/filon_reference.py`,
  with the measurement of the slow-leaves issue above.

  **Assigned (2026-11-03): measured by prompt 06j, its Part W** (Decisions, **06j**). A remedy, if any, is for the user after 06j's results.

  **Closed 2026-11-03 by prompt 06j's Part W, on the user's word** (Decisions, **06j results**; W1–W4 hold,
  `docs/levin-phase-floor/06j/out/results.md`, `w_calls.csv`). **The parent is the code in
  error.**
  - **The references.** The five rows' `G+r` calls at both rtols and 12 more of the call-level set
    were referenced by QAWO and FCC at two resolutions. The four readings agree on all 22 calls,
    every one Route B and all monotone.
  - **06g is honest** on all 22: within its error, worst 0.071.
  - **06h is not:** outside its error on all 22, by 2.4–20.3×, reported converged.
  - **Where 06h's error sits.** On every call, one 06h leaf carries 97.6–100 % of the move (c06
    116.7 %). On the `G+r` calls it is the depth-1 leaf $[23.539, 25.255]$, carrying
    $7.04$–$7.21\times10^{-33}$. 06h trusted it at $r$ 0.27–0.67 with
    $\Delta_1/\phi_P \sim 10^7$, and 06g's 11–13 trusted leaves inside it sum to the reference.
  - **The mechanism** is `[06c-budget-can-stop-on-a-pre-asymptotic-residual]`'s under 06h's
    $r < 1$ test, already corrected by 06g's rule (b). No remedy is needed on 06g's side. The
    constraint this sets on any change to the trust test is recorded under
    `[06g-slow-leaves-at-half-cost-convergence-outside-stationary-points]`.

- **[06g-filon-route-b-inverts-through-a-stationary-point]** *(opened and closed 2026-11-02 by the
  orchestrator, from 06g Part B's references)* — `tools/filon_reference.py`'s Route B solved for
  $x(t)$ on every segment. On a segment holding a stationary point of the phase, the map is
  two-valued. The tool detected such a segment (`monotone` False, `tmap.all_monotone` False) and its
  docstring said the reference "must not be used", but nothing enforced that, and every reading went
  through the inversion.
  - **Where seen:**
    - Part B's references part 2: nine QAWO readings ended in a `ZeroDivisionError` at the Newton
      step `fval / dpy`.
    - Reproduced on z00 at r1: the segment at $x \in [5.6355, 5.6470]$ has $dp/dy$ running from
      $-1{,}422$ to $+12{,}192$, and Newton ran onto the turning point.
    - Across all 205 Route B readings, exactly one segment is non-monotone in each of 14 samples:
      all of V1's 12 (w00–w11), and z00 and z12. These are `G+q+r` calls. The FCC readings went
      through the same inversion without failing, and are unsound: z00's two old FCC readings differ
      by $3.7\times10^{-7}$ relatively.
  - **Fixed** in the commit that records this:
    - A non-monotone segment is integrated directly in its variable $y$ against the same smooth
      phase: by Gauss–Legendre in `mpmath` in the FCC readings, and by QUADPACK's QAG in double in
      the QAWO readings.
    - Both inversions refuse such a segment, and refuse $dp/dy = 0$, with a `ValueError`.
    - Readings report `direct_segments`. QAWO readings also record QUADPACK's flag messages by
      kind (`ier_messages`).
  - **Verified:**
    - A Fresnel closed form with the stationary point inside one of twelve segments: the direct
      integration alone is within $2\times10^{-16}$ relatively, and every reading within
      $2.3\times10^{-13}$ (`tools/tests/test_filon_reference.py`, test 6).
    - Readings on monotone calls are bit-identical to the tool at `1c5336e`: the Route B and Ci
      stand-ins at all four settings, and the real capture r55 at FCC r1 and r2 and QAWO r1.
    - z00 on the laptop, all four readings (wall 160, 735, 309 and 1,023 s at six workers):
      - FCC r2, QAWO r1 and QAWO r2 agree to within $4\times10^{-13}$ relatively;
      - FCC r1 is $8.1\times10^{-10}$ out;
      - the old readings were $1.9\times10^{-4}$ out;
      - $g$'s value at rtol 1e-7 (z00) is 0.018 of its declared error from the new reference;
      - at 1e-8 (z12, the same integrand) $g$'s value is $1.9\times10^{-4}$ out, 1,680× its
        declared error, and sits with the old unsound readings.
  - **Observation:** FCC at resolution 1 is $2.3\times10^{-13}$ out on the Fresnel case. The error
    comes from the monotone segments beside the stationary point, where $1/p'$ is nearly singular in
    $t$; resolution 2 is within $2\times10^{-16}$. The readings' scatter shows it.
  - **Extended (2026-11-02, on the user's word), after the stage-2 scores.** On V1's 12, FCC
    stood $10^{-9}$ to $8\times10^{-6}$ from QAWO at resolution 2, and up to $7\times10^{-4}$ at
    resolution 1, while QAWO r1 and r2 agreed to about $10^{-14}$. A per-segment scan of w07 put
    the whole error in the segment beside the stationary one:
    - that segment's $\max|p'|/\min|p'|$ is 24.9, and it was 0.1 and $1.8\times10^{-3}$ out at
      resolutions 1 and 2;
    - the segments at ratio 2.07 and 1.93, one further along on each side, were within
      $5\times10^{-15}$.

    So FCC readings now integrate directly any monotone segment whose ratio exceeds 2
    (`ROUTE_B_FCC_DIRECT_SLOPE_RATIO`). QAWO's adaptive rule resolves such a segment, and keeps its
    $t$-panels.
    - **Which samples it touches.** Over every Route B capture of 06g's references, the 41 monotone
      samples' segments are at most 1.08 ($\theta'$ at 161 points), so none of them is touched. The
      14 stationary-point samples each have one segment above 4: 24.9 on w00–w11, and 10.6 on z00
      and z12.
    - **What it gives.**
      - On w07 and w06, FCC now agrees with QAWO r2 to within $1.8\times10^{-14}$ (r1) and
        $4\times10^{-16}$ (r2).
      - On the Fresnel case, every reading is within $3.5\times10^{-16}$, and test 6 holds them to
        $10^{-14}$.
      - Readings on monotone calls stay bit-identical.

- **[06f-theta-abserr-omits-the-product-rounding]** *(opened 2026-10-31 by the orchestrator, from
  06f's F4)* — `BesselPhaseGroup.theta_abserr` is the sum of its constituents' declared phase
  errors. It does not declare the rounding of the product $K\eta$ in `BesselPhaseGroup.sin_cos`,
  which the class docstring names as a genuine limit ("eps |K| x product floor"). Where
  $\varepsilon|K|\eta$ exceeds the constituents' tail declarations, of order $3\times10^{-15}$,
  the phase's real error exceeds `theta_abserr`.
  - **Where seen.** 06f's M2 item 1 (`docs/levin-phase-floor/06f/out/m2_calls.csv`,
    `out/cmd/44_f4_attribution.txt`): 49 of 1,177 sampled nodes on 2 of 20 calls.
    - `g-1e-7-0-12689` #19 (J4) has 45 such nodes, up to 148×: $\delta\theta = -3.94\times10^{-13}$
      against `theta_abserr` $2.66\times10^{-15}$ at $K\eta = -6.85\times10^3$.
    - `g-1e-7-3-1054` #20 (Y4) has 4, up to 1.83×.
    - All 49 are in the tail on Levin leaves, 4 of them at leaf endpoints, where the rule evaluates
      θ. The rounding of $K\eta$ explains each to within 0.27 `theta_abserr`, and $K$ is exact on
      both calls.
    - A dense seeded sample finds 473 of 20,000 points above the declaration, up to 166×.
    - The Mac Studio review recomputed the worst node in `mpmath` by another formula, and found the
      violations remain with the exact $e^u$ in place of `np.exp(u)` (246×, 17.9×, 29.2× at the
      three worst nodes).
  - **It reaches a value.** On `g-1e-7-0-12689` #19's third Levin leaf, the response to the
    measured phase error is $1.7\times10^{-25}$, against that leaf's declared term of
    $1.9\times10^{-26}$. The call's total declared term, $2.1\times10^{-20}$, set by its
    Clenshaw–Curtis leaf, covers it.

  **Impact:** a leaf's declared error can understate the phase's real error wherever
  $\varepsilon|K|\eta$ is above the constituents' tail declarations. Here the call's total covered
  it; that was not measured beyond these 20 calls.

  **Next step:** remove the product's rounding where it can be removed, declare what cannot,
  and re-measure on 06f's calls.

  **Assigned (2026-10-31): prompt 06h, before 06g and 07** (Decisions, **06f results**; the user:
  *"We should fix before 07 (I assume) but it doesn't matter where that happens."*, then *"Yes, I
  agree with 06h first"*). The product's and $K$'s roundings are removed at the source, carried
  exactly in the small angle; the abscissa ${\rm fl}(e^u)$, whose rounding the review's
  Observation 1 showed is of the same size, and the group's own evaluation are declared.

  **Closed 2026-11-01 by prompt 06h, on the user's word** (Decisions, **06h Part B lands**): the
  product's and $K$'s roundings are carried exactly in `sin_cos`'s small angle, and the abscissa's
  rounding and the group's evaluation are declared in `theta_abserr` (`7172a8f`, `ac1c6f4`). Its
  condition held: §2's tests, and on 06f's 20 calls, re-measured at the exact $e^u$, H1 (21,177
  points, worst 0.4933 of the declaration; the parent 376.5×) and H2 (27 leaves, the response worst
  0.268 of the declared term; the parent 41.6×). H4 fails on one call through the round-off exit's
  premise, recorded on `[07-roundoff-exit-assumes-bisection-cannot-help]`.

- **[06c-chebyshev-end-nodes-miss-the-span]** *(opened 2026-10-30 by the orchestrator, from 07's
  fourth stop and the depth-20 check)* — `chebyshev_matrices` forms
  $x = (a+b)/2 + (b-a)/2\cdot x_{\rm base}$, whose end nodes miss $a$ or $b$ by an ulp on 1,249 of
  4,000 random spans, against its docstring.
  - **The mechanism.** A Levin leaf integrates a shifted interval, an error
    $g(b)\,\delta b - g(a)\,\delta a \approx |f|\,{\rm ulp}(x)$. The step-(4) residual sees it
    wherever a parent's ends and its halves' fail to tile; eq. (151) (about $10^{-19}$ there) does
    not. So the leaf is never floor-limited and its flat residual is chased to `depth_max`. Where
    the ends tile, the offset hides, and floor-limited leaves declare up to $10^3\times$ less than
    their true error, at $10^{-17}$.
  - **Where seen.** 07's stuck cases (`docs/levin-phase-floor/06e/investigations/07-leaves/out/tables.md`): 301 of 302
    flat-residual leaves at $c = 10^6$, 50 to 35,000 radians from the stationary point.
    Production (`docs/levin-phase-floor/06c/depth20-tiling/results.md`): 06c's census has 262 calls
    at depth 20; over their last five levels 1,179 of 1,222 Levin levels with residual above 10×
    floor do not tile, all 17 below it tile. On 30 sampled calls, pinning the end nodes brings 127
    of 138 flagged levels within 10× of the floor; max depth 20 → 1–7 on 29, regions 10,181 → 274,
    converged 1 → 29, wall 91.6 s → 3.5 s. Values move by under 5% of the declared error on 29.
  - **Not established:** honesty after pinning, which shrinks the declared error 10–$4\times10^4$×.
    One reference converged (sample 9: 0.991 before, 0.998 after); sample 1 is consistent;
    sample 25's references scatter at 65× the pinned error.

  **Impact:** most of production's depth-20 cost and its unconverged depth-20 calls; leaves that
  under-declare where the offset hides; 07's flat Levin leaves.

  **Next step:** prompt 06e (Decisions, **07 fourth stop**).

  **Closed 2026-10-31 by prompt 06e, on the user's word** (Decisions, **06e Part B lands**):
  `chebyshev_matrices` sets x[0] := b and x[−1] := a (`f4d8e17`); on 4,000 spans the parent
  misses on 2,029 and the code on none. On 06c's census re-run the calls at depth 20 outside the
  stationary-point rows fall 84 → 0 at `1e-7` and 133 → 1 at `1e-8`; the one left is a node-term
  floor above its request (`[06b-premise-check-can-chase-a-flat-residual-to-depth-max]`). Honesty
  after pinning: on six counted references five are within their error, at 0.78–0.9995; the sixth is
  a slowly converging leaf (`[06c-budget-can-stop-on-a-pre-asymptotic-residual]`), and the near-1
  ratios are `[06e-trusted-leaf-returns-its-coarsest-value]`. `VERIFICATION.md` §6e.

- **[06d-cc-node-term-is-pessimistic]** *(opened 2026-10-30 by the orchestrator, from the floor
  breakdown and 07's leaf study)* — 06d's node term
  $\sum_k |w_k|\,\delta\,\sum_i(\max|\theta'|\,|f_{ik}| + |f'_{ik}|)$ is a worst case: one
  $\delta = 5u(\max(|a|,|b|)+h)$ for every node where the measured displacement is at most about
  $0.5\,{\rm ulp}(x)$; the region's largest $|\theta'|$ at every node; absolute values where the
  signs are effectively random.
  - **Where seen.** On 07's Clenshaw–Curtis leaves it exceeds the true node error 20–1000×
    (`docs/levin-phase-floor/06e/investigations/07-leaves/out/tables.md`); in 06d's floor breakdown it is 98.8–99.7% of
    the declared error (`docs/levin-phase-floor/06e/investigations/floor-breakdown/tables.md`). It is flat under
    splitting.

  **Impact:** honest, but a leaf it dominates is floor-limited far above its true error, and calls
  near a stationary point declare errors that much too large: 07's windows cannot meet requests
  their true error meets.

  **Next step:** prompt 06e.

  **Closed 2026-10-31 by prompt 06e, on the user's word** (Decisions, **06e Part B lands**): the
  term is the signed first-order error of the exact per-node displacements, with $\theta'$ at each
  node, plus bounded remainders (`f4d8e17`). On test 4's window cells 06d's term over the new one
  has median 848, and on two cells recomputed in `mpmath` the true node error is 0.249 and 0.976 of
  it. On 06c's census re-run it is 0.06 % of the summed Clenshaw–Curtis floor
  (`docs/levin-phase-floor/06e/census/issues.md` D4). Where it does dominate, on Z2's one call, it
  is added in absolute value over 8,600 leaves: `[06e-node-errors-add-in-absolute-value]`.
  `VERIFICATION.md` §6e.

- **[07-per-region-acceptance-misses-a-cancelling-total]** *(opened 2026-10-28 by the orchestrator,
  from 07's §2 stop)* — `_adaptive_levin` accepts each region against its own value (`relerr <
  rtol`, or `abserr` below its length share of `atol`) and compares the summed error with
  `max(atol, rtol |value|)` only afterwards, to report `converged`. When the regions' values cancel,
  $\sum|v_i| \gg |\sum v_i|$, the summed allowance `rtol`$\sum|v_i|$ exceeds the request
  `rtol`$|\sum v_i|$.
  - **Where seen.** 07's §2 (rtol $10^{-10}$, 07's uncommitted §1 rebased on 06b): family (R) at
    $x_s = 0.7236$, $\omega = 0$, where the stationary-phase term $\propto f_{\cos}(x_s) +
    f_{\sin}(x_s) = -0.566 + 0.485$ nearly cancels and $|I|$ is 14–17× smaller than at
    $x_s = 0.382$. 1–3 cases per rung of $\Phi_w$ unconverged, declared/requested 1.0–6.7, every
    case honest and its true error within the request (at $c = 10^4$, $\Phi_w = 2\pi$:
    $1.4\times10^{-14}$ against $1.16\times10^{-13}$). The window's $2\pi$ pieces do not cancel
    individually: over a finite piece $\int\cos\theta$ and $\int\sin\theta$ are different Fresnel
    increments.
  - **The parent too.** At 06b's code the same cases converge only narrowly: declared/requested
    0.88, 0.30, 0.74 at $x_s = 0.7236$ against 0.27, 0.02, 0.05 at $x_s = 0.382$ ($c = 10^4, 10^6,
    10^8$). A measurement made writing 05a found 18 of 67 unconverged production Levin calls at
    `1e-7` failing on resolution because their regions cancel (`handover`'s
    `[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]`).
  - **The mechanism, structurally.** Besides physical cancellation, Levin regions telescope: each
    value is a difference of boundary terms, adjacent regions share an endpoint with opposite signs,
    and $n$ regions sum to about their outer ends while $\sum|v_i|$ grows like $n$.

  **Impact:** `converged` False on results that met their request, and, in principle, `converged`
  True on results that did not. It blocks 07's §2, whose rule cannot pick a rung.

  **Next step:** prompt 06c, after 06b and before 07's §2 (the user, 2026-10-28; Decisions, **07 §2
  stop**): one budget for the call, the refinable leaf with the largest error bisected until
  $\sum e_i \le \max(\texttt{atol}, \texttt{rtol}|\sum v_i|)$.

  **Closed 2026-10-30 by prompt 06c, on the user's word** (Decisions, **06c Part B lands**): the
  call is judged against one budget, $\sum e_i \le \max(\texttt{atol}, \texttt{rtol}|\sum v_i|)$.
  06c's census: of 06b's budget misses outside the stationary-point rows, 20,372 of 20,425 at
  `1e-7` and 22,315 of 22,442 at `1e-8` converge (X2). The 53 and 127 that do not are chased to
  depth 20 by the end-node offset (`[06c-chebyshev-end-nodes-miss-the-span]`) or end
  floor-limited, not judged region by region. `VERIFICATION.md` §6c;
  `prompts/levin-phase-floor/logs/06c-global-error-control.md`.

- **[06b-resolved-region-keeps-a-floor-bisection-would-cut]** *(opened 2026-10-28 by prompt
  06b, its observation 1)* — 06b checks the premise only on the round-off-limited exit. A region
  accepted as **resolved** still carries its eq. (151) floor into `abserr` (`total_err` is
  `max(abserr, phase_err)`), even where $G_1/G_0$ puts that floor orders of magnitude above its
  halves'.
  - **Where seen.** $\theta = 1000e^x$ on $[0, 20]$, $f = (1, 0)$, `rtol` $10^{-7}$: accepted
    resolved at depth 0 (relerr $3.7\times10^{-8}$), declared `abserr` $9.7\times10^{-7}$ (the
    floor) against a true error of $2.1\times10^{-11}$, `converged` False, under the parent and
    06b alike. In 06b's seed-15 LiouvilleGreen call (below), $\log x \in [14.84, 27.63]$ is accepted
    at depth 1 by `atol` (residual $3.8\times10^{-15}$, relerr $2.4\times10^{-7}$) and its floor,
    $2.63\times10^{-10}$, is the whole call's `abserr`.
  - **The mechanism.** The same as `[07-roundoff-exit-assumes-bisection-cannot-help]`'s: the
    $G_1/G_0$ term of a region fitted over many decades of $\theta'$. Resolution there does not
    need bisection, so the inflated floor is kept.

  **Impact:** an honest but loose declared error, and `converged` False on a result that met its
  tolerance. In production both are stored (`total_abserr`, `total_converged`). How often is not
  measured; §5's census does not separate it.

  **Next step:** for the user. 06b keeps `resolved` unchanged (its §0.3). A remedy would apply the
  same premise to a resolved region whose floor exceeds its tolerance share, or attribute the
  floor differently.

  **Assigned (2026-10-28):** prompt 06c, global error control (Decisions, **07 §2 stop**). Under
  one budget for the call, a resolved leaf whose floor dominates the sum is the leaf chosen, and
  06b's premise fails where its halves cut the floor, so it is bisected. 06c's §2 test 3 is this
  entry's case; it closes when 06c's §4 and §5 hold.

  **Closed 2026-10-30 by prompt 06c, on the user's word** (Decisions, **06c Part B lands**): there
  is no resolved branch. Under one budget a leaf whose floor dominates the sum is the leaf chosen,
  and is bisected wherever 06b's premise fails; 06c's §2 test 3 ($\theta = 1000e^x$ on $[0, 20]$)
  converges, honest, where the parent declared $9.7\times10^{-7}$ against a true
  $2.1\times10^{-11}$. Part B shows no case of the pattern. `VERIFICATION.md` §6c.

- **[07-cc-solves-use-the-levin-roundoff-floor]** *(opened 2026-10-29 by the orchestrator, from
  07's third stop)* — `_adaptive_levin_subregion_cc` forms its round-off floor from eq. (151), the
  Levin collocation solve's conditioning bound, with its $1/\min|\theta'|$. A Clenshaw–Curtis
  solve is a weighted sum of samples and solves no such system.
  - **Where seen.** 07's §2 on 06c's code: the window leaf holding $x_s$ ($c = 10^6$, $x_s =
    0.7236$) has floor $6.6\times10^{-15}$ at depth 2 and $2.2\times10^{-13}$ at depth 8, its
    nested-pair estimate at round-off, so the budget is never met
    (`docs/levin-phase-floor/07/calibration/out/stop3_diagnose.json`, in 07's saved work). At
    06c's code alone the stationary-phase oracle's leaves at $x = 0.5$ carry an infinite floor
    and the call refines to 96,941 leaves.
  - **Since when.** `levin-refactor` 04 replaced the fallback's own estimate with "the same model
    as the Levin branch".

  **Impact:** fallback leaves near a stationary point declare a floor that is an artefact and
  grows under refinement; under 06c's budget, unbounded refinement; for 07's windows, no stopping
  point.

  **Next step:** prompt 06d, before 06c's Part B (Decisions, **07 third stop**).

  **Closed 2026-10-30 by prompt 06d, on the user's word** (Decisions, **06c Part B lands**): the
  fallback's floor $\phi_{\rm CC}$ is derived from the rule, with no $1/\theta'$ (`3d70db9`); the
  stationary-phase oracle goes from 96,941 leaves to 76, converged and honest. 06c's Part B ran on
  06d's code with no non-finite declared error (X3). The node term's pessimism is a separate issue,
  `[06d-cc-node-term-is-pessimistic]`, prompt 06e's. `VERIFICATION.md` §6c.

- **[07-depth18-diagnostic-divides-by-zero]** *(opened 2026-10-29 by the orchestrator, from 07's
  third stop)* — the depth-18 history log in `_adaptive_levin` computes
  `abs_improvement = prev_abs / this_abs` (and the relative one) over a leaf's ancestry. An
  ancestor's `abserr` can be exactly 0. Before 06c such a region was accepted and never split, so
  the line was unreachable; under 06c's loop a zero-residual leaf can be split (the trust check, a
  dominating floor), and 07's rebased tree raised `ZeroDivisionError` on a §2 case and on seed 0's
  `test_JJJ`, which passes under 06c.

  **Impact:** a call reaching depth 18 can raise from logging code; 06c's census could stop on it.

  **Next step:** prompt 06d's guard, before 06c's Part B.

  **Closed 2026-10-30 by prompt 06d's guard, on the user's word** (Decisions, **06c Part B
  lands**): the log forms an improvement only where its denominator is non-zero and finite (06d §2
  test 5), and 06c's census ran all 18,560 units on 06d's code with none in error.

- **[04-x-at-1e-8-still-reaches-depth-20]** *(opened 2026-10-25 by prompt 04, its I6)* — with every
  remainder exact, arm X at `rtol = 1e-8` still sends one short chain of regions to
  `DEFAULT_LEVIN_MAX_DEPTH`.
  - It does so on R1 and R4–R7, always with exactly 2 regions at depth 20 and 4 at depth 18 or more
    in each affected group: up to five groups, and 4–10 depth-20 regions, per row.
  - At `1e-7` no group reaches depth 20.
  - The pattern is a bisection to the cap at a single point. The candidates are a kink in the
    integrand (a clamp edge, at this pre-B1 tree, or a sub-interval boundary) or the remaining
    abscissa-rounding jitter, at about $\varepsilon|d\theta/du|$. **Not investigated.**

  **Impact:** it costs nothing measurable here (1–3 s a row), and R2 holds with every ratio at most
  0.47. It bears on G2's Q4 (the depth cap) and on layer 2. **Next step:** locate the point on one
  row before layer 2 is written. Measurement: `issues.md` I6; [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §4.

  **Narrowed (2026-10-26, prompt 05 §6): not seen at the current code.**
  - **The measurement.** With B1's code and 05's change ($c$) at `1e-8`, the maximum depth is 2–11
    on every one of the 31 sampled depth-20 rows of A3 v2. On R1 and R4–R7 it is 9, 9, 5, 8 and 9,
    so no chain reaches the cap.
  - **The candidate.** This fits the pre-B1 clamp edge, which B1 removed. It is not separated from
    05's own change, since $p$ was not run at `1e-8`.
  - **What it means.** It is likely closable on a re-check at `HEAD`. It bears on G2's Q4.

  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.2;
  `docs/levin-phase-floor/05/wider/out/wider_05.txt`.

  **Narrowed again (2026-10-27, prompt 06 §6): not seen at `HEAD`.** With 06's code ($s$) at `1e-8`,
  on the same 31 rows, the largest depth is 11, and no row has a region at depth 18 or more. So the
  re-check at the current code that the last narrowing asked for is made, by a tree that contains
  both B1 and 05. **Next step:** close it with the user's decision on layer 2, after 06a's census
  (G2, §2.3).
  `docs/levin-phase-floor/06/wider/state/analysis.json`.

  **Closed 2026-10-27 at G2, on the user's layer-2 decision, by prompt 06a's census:** not
  reproduced. On all 9,280 rows of A3 v2 at the current code, no row has a region at depth 18 or
  more at `1e-8`; the deepest is 13, at a stationary point. `VERIFICATION.md` §6a;
  `prompts/levin-phase-floor/logs/06a-depth-census.md`.

- **[03-depth20-regions-are-all-clenshaw-curtis]** *(opened 2026-10-25 by prompt 03, its I2)* —
  every depth-20 region on the seven rows is a Clenshaw–Curtis fallback region.
  - 189,196 of 189,196 in the 29 scored groups; no group, scored or not, has a Levin region at
    depth 20.
  - So the bisection to `DEFAULT_LEVIN_MAX_DEPTH` is entirely in `_adaptive_levin`'s `is_direct`
    branch (`levin_quadrature.py:1975-2064`). There `abserr` is the nested-pair estimate, at
    D/σ_θ ≈ 0.1, and `phase_err` (eq. 151) reaches it in 0.85 % of the regions (M4).

  **Impact:**
  - findings §2.7 layer 2 must act on the Clenshaw–Curtis branch's acceptance test; acting on the
    Levin branch alone would not reach these regions;
  - that branch is the subject of `[10-levin-wholesale-cc-fallback]` (`source-remediation`;
    OPEN_ISSUES §1.3), which README §0.1 puts out of scope;
  - 01's "most" depth-20 regions in the expensive groups being `simple_regions` is, on these rows,
    all of them.

  **Next step:** a scope question for G1.

  **Narrowed (2026-10-25, prompt 04):** with the floor removed (arm X or arm A), no group of the
  seven rows reaches depth 20 at `rtol = 1e-7`. So the Clenshaw–Curtis regions at the cap there
  were the floor's. Layer 2's scope question stands for what is left:
  - at `1e-8` a single short chain per group still reaches the cap
    (`[04-x-at-1e-8-still-reaches-depth-20]`);
  - A3 v2's other depth-20 rows are unmeasured.

  **G1 (2026-10-26): deferred to G2** by the user. Layer 1 lands first, then a wider re-measurement,
  and G2 decides whether layer 2 is needed and whether it must reach this branch.

  **Closed 2026-10-27 at G2, on the user's layer-2 decision, by prompt 06a's census:** no region of
  A3 v2 reaches depth 20 at the current code, at `1e-7` or `1e-8`. At depth ≥ 12 the split is 13
  Levin / 25 Clenshaw–Curtis at `1e-7` and 17 / 44 at `1e-8`, all at stationary points. The scope
  question, whether layer 2 must reach the Clenshaw–Curtis branch, reopens only if layer 2 does,
  after 07 or later. `VERIFICATION.md` §6a.

- **[05-b1-uncaps-most-cheap-depth-20-rows]** *(opened 2026-10-26 by prompt 05, its §6 agent's
  W2)* — under B1's code, 20 of the 31 sampled stored depth-20 rows no longer reach the cap.
  - **Which rows:** all 12 drawn mid-band rows, all 6 drawn `Gqr` rows, four low-band rows and 03's
    R2.
  - **How far they fall:** to maximum depth 2–10 and 9–72 regions, against 39–29,782 stored. R2
    falls from 29,782 regions to 15.
  - **What stays capped:** 11 rows, 5 in the low band and 6 of 03's seven.
  - **The likely mechanism,** not investigated, is the pre-B1 clamp at the hand-over: a kink in
    the integrand, which 04's I6 named as a candidate for a short chain to the cap.

  **Impact:** A3 v2's stored `WKB_Levin_max_depth`, and 01's census built from it, describe the
  pre-B1 code. A sample drawn from them by stored depth is mostly not capped at `HEAD`. That is why
  05's L1, L1q and L3 fail as written. It also changes which rows layer 2 and G2's Q4 (the depth
  cap) are about.

  **Next step:** any later census or sample is taken at the current code, not read from A3 v2's
  stored depth. G2 reads 05's capped-under-$p$ table, not the stored one.
  [`VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.2;
  `docs/levin-phase-floor/05/wider/issues.md` W2.

  **Closed 2026-10-27 at G2, on the user's layer-2 decision:** its next step, a census at the
  current code, is prompt 06a's. All 2,265 rows stored at depth 20 fall to depths 1–12 at `1e-7`,
  1,248 of them to depth 7, and no row of the store reaches depth 18 at either tolerance. Any later
  sample is to be drawn from 06a's census (`docs/levin-phase-floor/06a/out/census_rows.csv.gz`),
  not from A3 v2's stored depth. `VERIFICATION.md` §6a.

- **[04-g-phase-is-reduced-against-the-double-two-pi]** *(opened 2026-10-25 by prompt 04, its I3)* —
  `PrimitivePhase.theta_mod_2pi` reduces with `WKB_mod_2pi`, an exact `fmod` against the double
  `TWO_PI`, and the phase groups take `sin`/`cos` of the remainder.
  `LiouvilleGreen/range_reduce_mod_2pi.py`'s docstring warns against exactly this. The remainder is
  that of $\theta + n\delta$, with $\delta = 2\pi - \texttt{TWO\_PI} \approx 2.45\times10^{-16}$: a smooth
  phase error of about $0.176\,\varepsilon|\theta|$.
  - On 03's rows it is **0.175 F for $G$ on every row** (2.96e-7 rad on R1, up to 1.61e-5 on R3), and
    1.9e-4 to 0.051 F for $T$.
  - Production, A and X all carry it. 04 kept it deliberately, so that P − X isolates the jitter
    (README §6.2 C7).

  **Impact:** an accuracy floor at about a fifth of $F$, smooth and so invisible to the cost. A
  layer 1 that only reduces "exactly" against `TWO_PI` keeps it. **Next step:** at G1, whether a
  layer 1 reduces against $2\pi$ itself (in extended precision for a constant such as $c_G$), not
  against `TWO_PI`. Measurement: `docs/levin-phase-floor/04/issues.md` I3; [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §4.

  **Narrowed (2026-10-26, prompt 05): done for $G$; $T$ remains.**
  - **$G$'s remainder** is now reduced against $2\pi$ itself (`120fdfe`). Its per-node constant
    is reduced at 256 bits. The small variable part is reduced with `WKB_mod_2pi`; its modulus error
    of $0.18\,\varepsilon|v|$ is negligible.
  - **The test.** 05's test 2 holds the remainder to $4\varepsilon(k|p_z|+2\pi)$ of the exact
    remainder against $2\pi$. Its breakage (i), which reduces against `TWO_PI`, fails it by
    1.6e-4 rad at $k = 3\times10^8$.
  - **$T$'s remainders** still reduce against `TWO_PI`, by G1 Q2: 1.9e-4 to 0.051 $F$ on 04's rows.

  `prompts/levin-phase-floor/logs/05-reanchor-g-phase.md`.

  **Assigned (2026-10-26):** $T$'s half to prompt 05a, on the user's decision (Decisions, **05a**).
  It closes when 05a's §5 and §6 hold.

  **Closed 2026-10-26 by prompt 05a, on the user's word:** $T$'s remainder is now reduced
  against $2\pi$ too (`1fc349c`). Its test 2 holds it to 0.19–0.29 of
  $4\varepsilon(k|p_z|+2\pi)$ of the exact remainder at $k$ up to $3\times10^8$, `z_init` on and off
  a node. R11 against R12 moves 424 of 864 totals by at most $8.8\times10^{-5}$ of their error;
  05's 39 rows move by at most $4.7\times10^{-6}$ (T3). `prompts/levin-phase-floor/logs/05a-reanchor-t-phase.md`;
  `docs/levin-phase-floor/VERIFICATION.md` §5a.

- **[05-t-remainder-keeps-the-anchoring-floor]** *(opened 2026-10-26 by the orchestrator, writing
  05a, from 05's closing note on `[00-consumer-anchoring-floor]`)* — $T$'s remainder is still formed
  by reducing one double of size $k\tau_s(z)$, against its global anchor `z_init`.
  - **The error.** Every remainder carries rounding of about $\varepsilon k\tau_s(z)$, which is not
    smooth in $z$. It is small at early source times and largest at late ones.
  - **What is known of its size.** With $G$ already clean, 04's I7 put the predicted floor,
    $\varepsilon\sum|\theta_T|$ at the late end of the `Gqr` sub-intervals, at 1.1–1.3 $F$, from
    the two $T$ factors. No $\sigma_\theta$ of $T$ has been measured there.
  - **What has not been seen.** It has not been seen to drive the bisection: 04's arm A, which left
    $T$ as production forms it, matched the exact limit, and 05 removed the cap on all 11 capped
    rows without $T$.
  - **Why it was lost.** `[00-consumer-anchoring-floor]` (`GkTk-remedial`) was closed for $G$ by
    05, and $T$ was recorded only in its closing note. So nothing in the index carried it.

  **Impact:** an accuracy error in a factor on the same footing as $G$; its size in totals is
  unmeasured. **Next step:** prompt 05a, which measures it in place (T1) and in totals (T3).
  **Assigned (2026-10-26):** to 05a, on the user's decision (Decisions, **05a**).

  **Closed 2026-10-26 by prompt 05a, on the user's word:** $T$'s remainder is formed node by
  node (`1fc349c`), and its anchor's non-zero end partial is tested (breakage (iv)).
  - **Measured in place** (T1, by the true step, the reading of record): σ_θ sampled in $z$ is
    0.20–0.37 $\varepsilon|\theta_T|$ under the parent and at most $1.3\times10^{-5}$ under
    05a, in all 70 probe windows on 05's 39 rows.
  - **In totals** (T3): at most $4.7\times10^{-6}$ of the declared error. No Levin call's
    regions, depth or flag changed, so on these rows $T$'s floor was never what the integrator
    saw.
  - **T4 fails**, on 05's two L3 rows, unchanged by $T$. The user closed the issue regardless.
  - **What production's $T$ phase still carries,** sampled in $u$, is the abscissa's rounding:
    `[05a-t-phase-abscissa-rounding-remains]` (§3).

- **[03-m3-slope-clause-is-badly-posed-at-round-off]** *(opened 2026-10-25 by prompt 03, its I1)* —
  prompt 03's M3 slope clause cannot be met by the jitter-free control.
  - With `theta_mod_2pi` replaced on the depth-10 span by a degree-12 fit, and nothing else
    changed, the median D is about 2e-16 to 1e-13 at **every** depth from 10 to 20: the round-off
    of the 24/47-point nested Clenshaw–Curtis pair. The real phase gives 4e-8 to 5e-6.
  - So the control's slope over depths 12–20 is −0.020 to 0.148 per row, below 2 on 7 of 7, while
    the depth-20 ratio real/control is 3.1e6–2.4e8, at least 100 on 7 of 7.

  **Impact:**
  - as written, M3 fails, the mechanism verdict is not met, and "M2 holds and M3 fails ⇒ refuted"
    fires by its letter (§2.2);
  - the agent argues that the clause assumes algebraic convergence above a floor, which a
    discrepancy already at round-off at depth 10 cannot show, and that the measurement points the
    other way. Per README §5 rule 3 it is recorded as badly posed, not re-posed.

  **Next step:** the user decides at G1 how the verdict is read. Not adjudicated here.

  **Narrowed (2026-10-25, prompt 04, R1):** the full re-run that M3's control stood in for has now
  been made. With every remainder reduced exactly and nothing else changed, the cap goes on 7 of 7
  rows, and the region count falls to 0.20–0.49 % of production's. So the re-run shows what I1
  argued the ratio clause meant. What stays open is the record: how G1 reads M3's verdict.

  **Closed 2026-10-26 at gate G1, by the user's ruling:** the slope clause is badly posed, and the
  mechanism is recorded as holding on M1, M2, M4, M3's ratio clause and 04's R1 (§2.2). 03's verdict
  as written stays on record beside the ruling.
