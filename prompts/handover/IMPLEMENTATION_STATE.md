# Hand-over campaign — implementation state

**Last updated:** 2027-01-02 (prompt 29a recorded with the user's decision, README §7 **D10**: $T$ at $N = 1.5$ on all three cosmologies; five `[29a-…]` issues opened, one closed, one narrowed) · Previously 2027-01-01 (`[15-analytic-rad-…]` says where the value now is, by `constant-w-integral` prompt 02; prompt 29a written; no issue opened, closed or moved) · Previously 2026-12-31 (31b is not to be written: the user leaves `QCD_Cosmology`'s ripples as they are, README §3; one issue Inert, one re-assigned to 29a, none opened or closed) · Previously 2026-12-24 (re-planned with the user, README §3: the sound speed before 30; 29a and 31b added; 30 split into 30a and 30b; one issue narrowed, eleven assigned or re-assigned, none opened or closed) · Previously 2026-12-24 (prompt 29 recorded with the user's decisions, README §7 **D11** and **D7**: $G$ hands over at $N = 0$ on both models, deeper numerical values stored and not read, `GkSourcePolicyData` to go, and a row $G$ cannot represent stops the run; four `[29-…]` issues opened, five narrowed) · Previously 2026-12-24 (prompt 31, where $T$ starts, added to the plan with the user; B4's becomes 31a; `[31-qcds-t-depends-on-where-it-starts]` opened, and `[00-tk-superhorizon-ic-series]` assigned to 31 on its own board) · Previously 2026-12-22 (prompt 29 written; no issue moves) · Previously 2026-12-22 (prompt 28a recorded with the user's decision, README §7 **D10**: $T$ hands over at $N = 1.5$ on both models, provisionally, and each cosmology is to declare its depth; seven `[28a-…]` issues opened; `[05-…]`, `[06-…]` and two `[28-…]` issues narrowed) · Previously 2026-12-20 (prompt 28a moved to the Mac Studio by the user; no issue moves) · Previously 2026-12-20 (re-planned with the user: prompt 28a added and written, 29 re-scoped to 28a's method for $G$, 30 one remedy for both; no issue moves) · Previously 2026-12-20 (prompt 28 landed as `e6fc7b1f3`; no issue moves) · Previously 2026-12-20 (prompt 28 recorded with the user's decision, README §7 **D9**: option (d) now, the hand-over's place to be optimised later for $T$ and $G$; six `[28-…]` issues opened, two of them on the user's word; `[05-…]` and `[06-…]` narrowed and assigned to prompt 30 on `source-remediation`'s board; `[17-kc-…]` Inert) · Previously 2026-12-18 (prompt 34 planned by the user: `[28-the-wkb-rows-keep-the-two-stage-phase-builds-fields]` opened and assigned to it) · Previously 2026-12-18 (prompt 28 written; no issue moves) · Previously 2026-12-18 (prompt 27 Part B, C2: `[03-gksource-policy-accepts-…]` and `[03-quadsource-policy-vocabulary-differs]` closed, three `[27-…]` issues opened) · Previously 2026-12-18 (prompt 25 landed: `[13-the-tlg-term-…]` closed, `[25-the-g-term-…]` opened) · **Status: STARTED — 6 of 10 groupings landed (00, A1, A2, A3, B1, B2), and prompt 05,
which is outside them.** Prompt
00 landed the reconnaissance as
[`docs/handover/DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md); **prompt
01 (A1) has landed the general-$b$ oracle** as `ComputeTargets/tests/domenech.py` with
`ComputeTargets/tests/test_domenech_oracle.py`; **prompt 02 (A2) has landed the realistic-flavour
large-$x$ harness** as [`docs/handover/realistic_large_x.py`](../../docs/handover/realistic_large_x.py)
with [`REALISTIC-LARGE-X.md`](../../docs/handover/REALISTIC-LARGE-X.md), and **has separated the
clamp term from the representation term** — the measurement
`[12-handover-clamp-error-in-production]` records as impossible. A3 is written and not run; B1, B2,
B3, B4, C1, C2, D1, D2, E1 and E2 are groupings only. **Seven** issues are open in §3 — four from
prompts 01 and 02, and **three opened 2026-09-23 by the A3 baseline run**, which was stopped by the
user after a read of its cost showed the shipped quadrature tolerance pair unreachable on
production's squeezed triples. An eighth, **opened 2026-10-16 by a measurement of a hard-killed run
ahead of A3 v2**, a `runregistrykit` defect drafted for RunRegistryKit, was closed on 2026-10-19 by
`rrk-v020-adoption` prompt 03 and is in §4; one is closed in §4 on another board. **Prompt 05 (2026-10-16)** is not seam work: it closed
`[00-main-and-the-readers-default-to-ray-address-auto]`, which the user assigned here on
2026-10-12 and the `runregistry-extraction` board holds, so a second issue is recorded in §4 as
closed on another board. **One more is assigned here (2026-10-19)** and held on another board:
`[03-a-sigkilled-drivers-gcs-server-deadlocks-in-shutdown]`, on `rrk-v020-adoption`'s (§3 below
points at it). **Prompts 06 and 07 were written 2026-10-22** (not seam work): the A3 v2 host, the
Mac Studio, made ready and rehearsed there (R4), then the launch; 08, after the build, is held. Their
planning opened one issue, `[a3-v2-origin-main-moved-to-python-3.13-without-this-branch]`. **06 landed
2026-10-22: R4 reproduced `39809dca…` on the Mac Studio**, and opened `[06-nothing-tracked-ignores-venv]`,
so §3 holds **nine**. **07 launched A3 v2 on 2026-10-22 at 21:11:54**
(`handover-07-a3-v2-20261022T211155`, estimated 39–44 h). **It ended `done` on 2026-10-24 at
21:56 (about 48 h 45 m), fingerprint `0e32f24a…`. 08 landed 2026-10-25: the store is kept and
verified on the Mac Studio, the lock released, and its depth census shows the depth-20 cliff survives
at `rtol = 1e-7`.** 08 opened `[08-the-gkwkb-reader-fails-plotting-a-full-range-green-function-on-the-a3-v2-store]`,
so §3 held **ten**; the review closed
`[a3-baseline-quadsource-integrals-are-1680-short]` and narrowed the other two `a3-baseline` issues
(2026-10-25), so it held **nine**; `[06-nothing-tracked-ignores-venv]` closed the same day with a
`.gitignore` line, so it holds **eight**. **09 and 10 were written 2026-10-25** for the GkWKB
failure, on the user's decision to fix both the column and the readers; their planning opened
`[08-extract-gk-data-writes-the-radiation-form-into-its-w-columns]`, so §3 holds **nine**.
**An analysis of A3 v2 (2026-10-25, not a prompt)** is
[`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md). It proposes a
phase-precision floor as the cause of the depth-20 cliff, says what A3 v2 makes measurable at the
seam, recommends README §7 D1 (b), and sets out a workplan. It narrowed three §3 entries; the
count is unchanged. **09 landed 2026-10-25 on the laptop:** `compute_analytic_G`/`Gprime` return
`None` outside $1+3w>0$ and on overflow, the four readers plot `analytic_G_w` only through
`extract_common.sensible_log_points`, and a rehearsal at its tree fingerprinted `39809dca…`. It
closed `[08-extract-gk-data-writes-the-radiation-form-into-its-w-columns]`, narrowed the GkWKB
issue to prompt 10's re-read, and opened
`[09-two-readers-plot-the-radiation-form-under-the-w-label]` and
`[09-extract-gk-data-writes-redshift-objects-into-its-z-response-column]`, so §3 holds **ten**.
**10 ran 2026-10-25 on the Mac Studio, orchestrated there for the first time:** at 09's tree every
reader exits 0 on A3 v2, the GkWKB read-back is complete (1392 pairs, the one 08 died on among
them), and the store is byte-identical, fingerprint `0e32f24a…`. It closed
`[08-the-gkwkb-reader-fails-plotting-a-full-range-green-function-on-the-a3-v2-store]`, and its review opened
`[10-the-readers-draw-their-work-lists-unseeded]` and
`[10-extract-gkwkb-data-never-closes-its-theta-figure]`, so §3 holds **eleven**. The second was
closed the same day by a direct commit, on the user's decision, so §3 holds **ten**. **`py313-venv` 01
(2026-10-25)** moved this branch to Python 3.13.16 with `ray` 2.59.0 and closed
`[a3-v2-origin-main-moved-to-python-3.13-without-this-branch]` (§4), so §3 holds **nine**.
**On 2026-10-25 the user opened [`prompts/levin-phase-floor`](../levin-phase-floor/README.md)**
from the findings' §2. Three §3 entries were assigned to it the same day, and stay here: the two
`a3-baseline` entries on the quadrature tolerance and the unconverged rows, and
`[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`. **11 was written the same day**: A3 v2's
seam record, read-only on the Mac Studio. The count is unchanged at **nine**. **README §7 D1 was
decided the same day: (b), overlap by construction, with the initialisation kept at the extremum;
B1 is written as prompt 12.** **11 ran the same
day on the Mac Studio, in parallel with `levin-phase-floor` 01, and passed review.** It narrowed
`[12-handover-clamp-error-in-production]` on the `source-remediation` board, and answered README
§2 (p)'s question for the shipping grid: no `fail` and no `incomplete`. It opened
`[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`, so §3 holds **ten**.
**12's code (B1, Part A) landed the same day on branch `handover-12-b1`, cut at `98e68d3`, in a
worktree on the laptop; rehearsal R8 is to come on the Mac Studio.** The consumers now switch at the
first grid node below $z_{\rm init}$ with two numeric overlap nodes, and the clamp is gone. It opened
`[12-realistic-large-x-reads-the-retired-clamp-records]`, so §3 holds **eleven**. The issues
B1 closes move only after R8.
**12's rehearsal R8 ran the same day on the Mac Studio, and B1's records commit lands it.** R8 ended
`done`, fingerprint `1b332ffa…`, which differs from R3's in `QuadSource` only. Every
`QuadSourceIntegral` row carries `partition.handover` and none a clamp. The review passed 7 of 7,
check 3 on the user's ruling: `QuadSourceIntegral`'s fingerprint cannot see its values, so a
`QuadSource`-only difference is what B1 should show. The ruling opened
`[12-the-fingerprint-cannot-see-a-quadsourceintegral-change]`, so §3 holds **twelve**. On the
`source-remediation` board B1 closed `[08-handover-clamp-error]` and
`[12-handover-clamp-error-in-production]`, and narrowed `[05-numeric-region-is-now-the-accuracy-floor]`
and `[06-source-spline-residual-vs-handover]`. R8's fingerprint is the rehearsal reference from here
on; its store was retired on 2026-10-25 at 21:33 GMT with `store retire`, after `store create` gave it a sidecar and `store fingerprint --write` recorded `1b332ffa…`; the dry run matched that fingerprint and found only R8's own run naming the store. Its five files went, and its sidecar stays as the `retired` record ([`b1/r8/out/retire_r8.txt`](../../docs/handover/b1/r8/out/retire_r8.txt)).
**A3 and A4 were refreshed the same day** (prompts 03 and 04, written in September and never run),
on the user's order of 2026-10-25: A3 on the Mac Studio, read-only on A3 v2 at `HEAD`; A4 on the
laptop, in a worktree at `98e68d3`; both in parallel with `levin-phase-floor` 04. A3 now has an
orchestrator note, and A4 a row on this board for the first time. The refresh records on
`[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]` that A4 is its only planned answer; no
issue is opened or closed, and §3 still holds **twelve**.
**A3 landed the same day** ([`POLICY-GEOMETRY.md`](../../docs/handover/POLICY-GEOMETRY.md)): on
A3 v2's 72 `mixed` rows, `crossover_z` has 6–664 grid intervals of numeric clearance and 1–82 of
WKB clearance, and only the one `minimal` row has fewer than two on a side. It answers README §7
**D5**. The review passed 7 of 7, check 5 on the user's ruling: the §5.5 shape difference is the old
run's response range (`z_end = 10^7`, 66 response redshifts), which is recorded and which the
prompt's §2.2 omitted. A3 opened the three README §2 (o)/(p) issues and two of its own, so §3 holds
**seventeen**.
**A4 landed 2026-10-26** ([`GK-PHASE-COST-GROWTH.md`](../../docs/handover/GK-PHASE-COST-GROWTH.md)),
rewritten the same day to run at `HEAD` on the Mac Studio in four arms of $G$'s phase. Run 2 ended
`done`, 60 of 60 cells, and its review passed 9 / 9. Run 1 failed on a test fixture's degenerate table
and is kept as a record; the agent stopped three times, each answered by the user.
- **Neither reading cleanly.** Production's arm P grows 6.26 / 3.29 / 2.16× across the ladder,
  against the exact arm's 1.29 / 1.86 / 0.94 and A2's `phase_spline` arm's 6.8 / 46.9 / 40.2.
- **The anchoring floor dominates.** Without `levin-phase-floor` 05's node anchor, arm P₀ grows
  619–8,935×, and P is 287–1,427× below it. P never reaches depth 20; S and P₀ do on every shape.
- **The user narrowed** `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`. A4 narrowed two
  more and opened two fixture-defect issues, so §3 holds **nineteen**.

**B2 was written 2026-10-27 as prompt 13**, to run on the laptop in a worktree, Ray-free, while `levin-phase-floor` 06a holds the Mac Studio. Part A makes the realistic flavour production's in $G$, $T$ and the seam; Part B attributes the residue B1 unmasked to five terms. No issue moves; §3 still holds **nineteen**.

**B2 Part A landed 2026-10-27** (prompt 13 §1), on branch `handover-13-b2` in its laptop worktree: `Case(exact=False)` is now production's construction — $G$'s phase by `_build_phase` (`BesselPhaseGk`, its $\tau$ table's node at $z_{\rm resp}$ snapped exactly), each $T$ by `TkSourceFunctions` with no keyword on `_TableCsTauFixture`'s union table (covering $z_{\rm init}$, off a node), production's seam — and the four stale clamp comments are corrected. Three tests added; two existing tests were amended on the user's ruling at the agent's one stop. Part B, the measurement, has not started. No issue moves until the records commit; §3 still holds **nineteen**.

**B2 landed 2026-10-27** (prompt 13 Part B; run `handover-13-residue-20261027T110832`, `done`, 208/208 cells `ok`, on the laptop, Ray-free): [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md). **The residue B1 unmasked is additive at all 16 rungs and is carried by the source spline and the transfer function's numeric and Liouville–Green terms.** `together`'s $+3.623\times10^{-3}$ at 980 is 93% the source spline ($A_f = +3.375\times10^{-3}$), 3.8% `Tnum` and 3.1% `TLG`. `T-first` is dominated by the same `f` term, offset by the $T$ terms. On `q-smooth`, `f` is absent and `Tnum` and `TLG` largely cancel. `Trep` and `G` (the stored phases, now production's) are $\le1.4\times10^{-8}$ everywhere. B2 closed three issues (§4), narrowed `[04-production-phase-gk-tau-table-has-a-zero-width-bottom-interval]` and four on other boards, and opened `[13-the-tlg-term-depends-on-the-levin-subdivision]`, so §3 holds **seventeen**.

**B2a was written 2026-10-29 as prompt 14**, ahead of E1, from the narrowing of `[13-the-tlg-term-depends-on-the-levin-subdivision]`: B2's realistic $T$ paired the exact Bessel phase and amplitude with Liouville–Green `omega` and `dlnM_dz`. Prompt 14 gives that $T$ production's construction and re-takes B2's attribution on it. No issue moves.

**`levin-phase-floor` closed 2026-12-12**, on the user's word. The three entries assigned to it on 2026-10-25 close here
(§4): `[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]`,
`[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]` and
`[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`, so §3 holds **fourteen**. Three of that campaign's issues are
assigned to this one, as on its path, and stay on its board: `[08-quadsource-knots-read-through-private-attributes]`
(D1 and D2), `[06-ray-task-output-does-not-reach-the-launch-log]` (the next production build) and
`[05-store-value-diff-compares-volatile-columns]` (every `CLAUDE.md` rule 7 pair). The index lists them in §1.1.

**On 2026-12-13 `handover` resumed**, on the user's word. **B2a (prompt 14) was refreshed** for
dispatch at 09's code: [`B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md) added to its reasons,
two controls against B2-AT-HEAD's cells, the run's length re-estimated (about 1–1.5 h, not 10
minutes), and Filon references for the new `R`'s `G±q±r` calls at `together` 980 and $10^8$ (its
§0.2). **Prompt 15 was written**, to run on the Mac Studio beside it: it lists and classifies the
seam-band rows of `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`, as A3 v2
stored them and as `levin-phase-floor` 08's census re-evaluated them at today's computation. Its
answer is the evidence for the user's decision whether `handover`'s next production build goes in
before E1. No issue moves; §3 still holds **fourteen**.

**Prompt 15 landed the same day**, read-only on the Mac Studio, reviewed 8/8 with one scope note
the user accepted (three `levin-phase-floor` stores retired in the window, by that campaign's
close, recorded in `03ff009e`). At today's code the 96.9 and 20.5 rows agree with the oracle, and
rows judged a deviation fall from 172 to 42; every one of the 42 is a row where `analytic_rad`
reports itself unconverged. `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]` is
**narrowed** to those rows and 35 unresolved ones, and
`[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]` is **opened**, so §3 holds
**fifteen**. Record: [`SEAM-BAND-ROWS.md`](../../docs/handover/SEAM-BAND-ROWS.md). Whether the
next production build goes in before E1 is the user's decision.

**On 2026-12-14 prompt 14 (B2a) stopped at Part A**, uncommitted, on a finding: production's
Liouville–Green frequency for $T_k$ is off by $(1-m^2)/(8m^2x^2)$, $m = (1+3w)/2$, wherever
$w \ne 1/3$, because first-order Liouville–Green is taken in $z$ rather than in $x = k\tau_s$
(`[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, opened; §3 holds **sixteen**). The user
paused B2a until the repair lands and asked first for a measurement of the two repairs:
Liouville–Green in the right variable, or the exact non-oscillatory phase. **Prompt 16 was
written** to take it.

**Prompt 16 landed the same day**, on the laptop in a worktree of its own, Ray-free, with its §6
amendment (a fourth arm, $K_c$). Its review passed seven of eight checks. Check 6 failed on one
table: §3's $K_c$ cost table in the document held a copy of $K$'s rows. On the user's ruling the
orchestrator replaced it with the script's own output (`out/s06_tables.md`) on committing (log
deviation 13); no number changed. Against `mpmath` Bessel-modulus references at four constant $w$,
the control reproduces `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`'s
coefficient to $3\times10^{-6}$ relative, in $T$ and in $G$. $L_x$ removes it
($|c_2| \le 1.1\times10^{-7}$). $K$, started where its start error is below tolerance, and $K_c$
are within tolerance in the hand-over window; $K$ keeps any start error as a $2\theta$ admixture,
and $K_c$ fails on $T$ below $x = 9.415$. On production's LambdaCDM the $x^{-2}$ term is second
order in the window and acts near $x_{\rm prod}$. `[14-…]` is **narrowed** and
`[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` is **opened**, so §3 holds
**seventeen**. Record: [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md).
The choice between $L_x$, $K$ and $K_c$, and what follows for prompt 14 and E1, is the user's; 16
recommends nothing.

**The user chose $K_c$ the same day**, with three conditions:
- the collocation machinery shared with `AdaptiveLevin` becomes a package in this repository that
  stays extractable, with no coupling to the rest of the code;
- the phase keeps its form, $\theta = -[k\,\tau_s.\text{delta} + R.\text{delta}]$, so that no large
  term is integrated;
- the $T$ measurement comes first, and whether the hand-over window moves is decided from it.

**Prompt 17 was written** to take that measurement. It finds where the collocation solve can start:
production's $T$ hand-over is at $x_T \approx 11.6$–18, near prompt 16's floor. It also checks
whether the phase holds to $z = 0.1$ at production's $k$, on LambdaCDM and QCD, and how far $R$ and
$M$ move from today's. The count is unchanged.

**Prompt 17 landed the same day**, on the laptop in a worktree of its own, Ray-free; its review
passed eight of eight. On the constant-$w$ stand-ins the solve can start at $x = 2$ once the top
interval spans $2\omega L \ge 30$, and is at rounding at production's $T$ and $G$ hand-over. On
production's LambdaCDM it solves every cell and holds to $10^{-15}$ rad at $z = 0.1$; there $T$'s
repair is `[00-tk-lg-truncation-floor]`'s $1.34\times10^{-4}$ rad. On QCD it fails on some
segments at 260 of 800 solves, self-converges only to $\sim2\times10^{-5}$ rad where it does solve,
and $\alpha$ jumps at two of the three break points with $H$; the repair there is up to
$3\times10^{-3}$ rad ($T$) and $1.35\times10^{-3}$ ($G$). `[14-…]` and `[16-…]` are **narrowed**,
and `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]` is
**opened**, so §3 holds **eighteen**. Record:
[`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md). Whether the hand-over window
moves, and the production solver's domain rule, acceptance test and break-point treatment, are the
user's; 17 recommends nothing.

**Addendum 1 to 17 (the same day, on the user's request)** recorded how much a deeper start helps on QCD,
from $e^3$ to $e^7$ ([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md) §10). It narrows
`[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`; the count is unchanged.

**Prompt 18 was written the same day**, on the user's decision to measure a hybrid before choosing
whether to move the hand-over. Moving it deeper would extend the numerical region, whose
source-grid splines are already the largest residue term (item D1,
`[06-source-spline-residual-vs-handover]`). 18 solves $K_c$ from a deep junction instead, and
carries $\alpha$ up past the hand-over by Kummer's equation as an initial-value problem, so the
hand-over stays. The count is unchanged.

**Prompt 18 landed the same day**, on the laptop in a worktree of its own, Ray-free; its review
passed eight of eight. The hybrid solves every $k$ on both backgrounds at junctions $e^4$–$e^6$,
and is within tolerance at production's hand-over on the stand-ins, where $K$ carries no more
than its own tolerance. It reproduces production's numerical $T$ and $G$ between the stop and
$z_{e6}$ to within their own error on LambdaCDM, where production's present representation errs
by up to $1.41\times10^{-4}$ ($T$). On QCD it does so except where the break point at
$8.64\times10^{11}$ lies in that window (13 $k$ for $T$, 14 for $G$). There the prompt's
"same state" restart is not the continued solution, and $H$'s own jump leaves a
$6.9\times10^{-5}$ floor on any representation in production's form. Production's present
representation errs by up to $4.96\times10^{-3}$ ($T$) and $1.69\times10^{-3}$ ($G$) on QCD.
$K$'s step count did not explode. `[14-…]`, `[16-…]` and `[17-kc-…]` are **narrowed**, and three
issues are **opened**, so §3 holds **twenty-one**. Record:
[`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md). Between the hybrid, a deeper hand-over
and neither, the choice is the user's; 18 recommends nothing.

**Prompt 19 was written the same day**, on the user's request, after 18's result was set against
option (d)'s brief. (d) and the hand-over at $e^5$ with (b)+(c) are the same below $e^5$; they
differ in what covers $e^3$–$e^5$, so the open question is what $K$ does at a break point in that
band. 19 measures three treatments there against the numerical $T$ and $G$: carry $\alpha$
continuously and re-match the amplitude (R1), re-select the non-oscillatory $\alpha$ above the
point by $K_c$ and re-match (R2), and hand over below the point for that $k$ (R3). It also measures
what R1's $2\theta$ ripple does to Levin, option (d) whole on both backgrounds with re-matching at
every declared point, and, for the comparison, the off-node error the consumer splines would hand
on with the hand-over at $e^5$. Its document opens with direct answers to eight stated questions. Break points come only from the cosmology's declaration, passed to the
solvers as a list, never as literals: the user's standing requirement. The count is unchanged.

**Prompt 19 landed on 2026-12-15**, on the laptop in a worktree of its own, Ray-free; its review
passed nine of nine. At a declared QCD break point in $K$'s band, carrying $\alpha$ continuously and
re-matching the representation there by production's own formula (R1) reproduces the numerical
$T$ and $G$ in all 163 affected cells, at worst 1.3 times their own error. Handing over below the
point (R3) does so in the 160 cells where it is defined. Re-selecting the non-oscillatory phase
above the point (R2) is available in 12, because $K_c$ cannot solve the segment above it. The
re-match removes $\tfrac12\Delta H/H$ exactly. R1's $2\theta$ ripple costs Levin no accuracy, and up
to 79 times its work. Option (d), with R1 and a re-match at every declared point, reproduces the
numerical solution at 50 of 50 $k$ on both backgrounds; its phase still differs across junction
depths, by $2.16\times10^{-4}$ rad ($T$), at the $k$ whose break point changes side. In the band
from $z_{e5}$ to today's stop, (d) hands production's consumer splines at most
$2.4\times10^{-4}$ of the envelope (QCD, R1's ripple above the discontinuity; $1.2\times10^{-7}$ on
LambdaCDM). A hand-over at $e^5$ with (b)+(c) hands them up to 0.17 ($T$) and 1.83 ($G$), because
the numerical solution is then splined at up to 2.1 and 3.5 rad per interval.
`[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]` is
**closed**. `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`,
`[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]`, `[17-kc-…]`, `[14-…]` and
`[16-…]` are **narrowed**; the finding that $K_c$ cannot solve the segment above a break point goes
into `[17-kc-…]`. Four issues are **opened**, so §3 holds **twenty-four**. Record:
[`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md). Between option (d) and the hand-over at $e^5$,
and the break-point treatment, the choice is the user's; 19 recommends nothing. During the review
the orchestrator overwrote `out/c00_controls.txt` by running prompt 18's copy of its control
script, and restored it from the run's JSON and console output, which agree line for line (log,
"Orchestrator review").

**The user chose option (d) with R1 on 2026-12-15** (README §7 **D8**), and accepted R1's
ripple above QCD's discontinuity. The reasons are to be recorded as comments in the repair's code.
`[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]` is **closed**, because it describes
a design not taken, so §3 holds **twenty-three**. The production repair's design is
[`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md). The user took
its four decisions the same day: the package is `Collocation/`; the solve runs in the WKB task through a
per-worker cache, a stored stage left for later; a solve that does not pass fails the object loudly; and
the measured reference setting, at $n = 5$ and $\Lambda_j = 150$. **Prompt 20, the `Collocation` package, is
written** (2026-12-15). Prompts 21–24 are written one at a time, each after the one before it lands.

**Prompt 20 landed on 2026-12-15**, on the laptop in a worktree of its own, Ray-free; its review
passed nine of nine. `Collocation/` is an in-repository package that imports only the standard
library, `numpy` and `scipy`, enforced by an `ast` test. `AdaptiveLevin`'s four Chebyshev functions
moved into it, and `AdaptiveLevin` binds its old names to them and no longer imports `utilities`.
Levin is bit-identical: 23 of 23 calls, through every path, in every `float.hex`. The package's
$K_c$ reproduces prompt 19's harness bit for bit in 32 of 32 runs once the harness's matrix and nodes
are substituted, and differs by at most $1.9\times10^{-15}$ in $y$ with its own. Its $K$
reproduces `run_K` with the continuous restart bit for bit, in 1,328 of 1,328 states. A failed solve
raises `KummerSolveError`, by name, for each of the three reasons the tests reach. D8's comments at
$K_c$'s segment solver and $K$'s restart are written. Nothing in production calls the package yet.
Four issues are **opened** from its `issues.md`, so §3 holds **twenty-seven**. Record:
[`COLLOCATION-PACKAGE.md`](../../docs/handover/COLLOCATION-PACKAGE.md). Prompt 21, the adapter, is
written after the user has seen the result. Whether `AdaptiveLevin`'s lazy `mpmath`, `seaborn` and
`matplotlib` imports stay is still the user's question (design §2, P1).

**A follow-up commit to prompt 20 (2026-12-15)** closed
`[20-adaptivelevins-tests-still-import-utilities]`: no `AdaptiveLevin` test imports `utilities` now,
and the boundary test checks the tests too. It opened
`[20-adaptivelevins-parent-comparison-tests-need-this-repositorys-history]`. A second closed
`[20-ks-radau-failure-refusal-has-no-test]` with a test on a problem whose solution blows up, so §3
holds **twenty-six**. **The user answered the open question the same day:** `AdaptiveLevin`'s lazy
`mpmath`, `seaborn` and `matplotlib` imports stay (design §2, P1).

**Prompt 21, the exact-phase adapter, is written** (2026-12-15), after the user saw prompt 20's result.

**Prompt 21 landed on 2026-12-15**, on the laptop in a worktree of its own, Ray-free; its review
passed nine of nine. `ComputeTargets/exact_phase.py` turns production's model into `Collocation`'s
problem, operation for operation as prompt 19's harness, with break points only from the
declaration and the standoff only from `BREAK_POINT_STANDOFF`. Driven as the harness drove it, it
reproduces prompt 19's Part 3 bit for bit: 10 of 10 sampled cells, 768 of 768 reading fields, four
of them moved junctions, whose zero-length first segment the adapter crosses itself with
`Collocation` unchanged. As production will call it, all 200 cells at $n = 5$ choose prompt 19's
junctions, segments and partitions, all solve with every interval accepted and the stricter test
holding, and every reading is within its $10^{-9}$ bar (worst $p$, $1.25\times10^{-10}$, 8×
below). Values depend only on the fixed stop set, never on order or the cache, and every refusal
reaches the caller with a note and nothing cached. A solve costs 4.1× today's residual table over
the 200 cells, about twice design §2 P2's estimate, because of the stop set. D8's three comments
in the adapter are written, so `[17-kc-…]` is **narrowed** to the top-segment question. One issue
is **opened**, so §3 holds **twenty-seven**. Record: [`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md). Nothing in production calls
the adapter yet; prompt 22, $T$ end to end, is written after the user has seen the result.

**Prompt 22, the transfer function on the exact phase, is written** (2026-12-15), after the user saw
prompt 21's result.

**Prompt 22 landed on 2026-12-15**, on the laptop in a worktree of its own, Ray-free; its review
passed nine of nine. Production's $T$ is on the exact phase end to end: `TkWKBIntegration` calls
`cached_exact_phase`, matches at $z_{\rm init}$ with the exact $\omega$ and re-matches at every
declared point below it, with $\varphi$ formed exactly from small terms; a `TkWKBPiece` child table
and the adapter's settings in the key (`FINGERPRINT_FORMAT` 7); `TkSourceFunctions` on a segmented
`PrimitivePhase`; declared points as partition edges for $T$. It reproduces prompt 19's Part 4 on all
100 cells, stored rows within $7.6\times10^{-13}$ of the envelope and the consumer within
$9.2\times10^{-13}$, against bars of $10^{-9}$; $G$ is bit-identical. It stopped twice, and the user
decided both: Q5's control failed at $w = 1/5$ and $1/9$ on the consumer's $h^4/384$ spline error in
$d\ln M/dz$, so the consumer splines $(1+z)\,d\ln M/dz$; Q2 then failed against prompt 19's
`consumer_d`, which was changed to match. `[14-the-lg-frequency-…]` is **closed** (§4);
`[19-the-ripple-…]` is inert; `[16-…]`, `[18-the-representations-…]`, `[19-levins-work-…]` and
`[21-the-fixed-stop-set-…]` are **narrowed**; four issues are **opened**, so §3 holds **thirty**.
A $T$ object costs about twice today's; the sparse stop set would cost 7–10× more again. No rehearsal
pair: design §4 gives it to prompt 24. Record: [`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md). Prompt 23,
$G$ end to end, is written after the user has seen the result.

**On 2026-12-16 the user closed `[21-the-fixed-stop-set-…]`** on prompt 22's Q10: production keeps
the fixed stop set (§4). §3 holds **twenty-nine**.

**Prompt 23, the Green's function on the exact phase, is written** (2026-12-16), after the user saw
prompt 22's result. Writing it found that Part 4's $G$ sources were all pure-WKB where production seeds
the upper part of the band, that a side sample in $z_s$ is an object at a source that cannot be a
`redshift` row (so Q4's verdict comes first, and "side" is a stop), and that $T$ has recorded the $\rho$
table's solver label since prompt 22.

**Prompt 23 landed on 2026-12-16**, on the laptop in a worktree of its own, Ray-free; its review
passed nine of nine. Production's $G$ is on the exact phase end to end: `GkWKBIntegration` calls
`cached_exact_phase`, matches at its anchor (the numerical stop, or $z_s$ for a pure-WKB object) and
re-matches at every declared point below it, with $\varphi$ formed exactly; a `GkWKBPiece` child
table and the adapter's settings in the key (`FINGERPRINT_FORMAT` 8); `GkSourcePolicyData` with one
spline of $\ln A$ and one phase in $\log(1+z_s)$ across every point (Q4's verdict, unsplit); $G$'s
declared points as partition edges. The $\rho$ path is gone, `phase_residual_integrand` moved bit for
bit, and both sectors record one solver label, `exact-phase-stepping0`. Both amplitudes are splined as
their logarithms (the user's decision): LambdaCDM's $T$ falls from $1.169\times10^{-7}$ to
$1.45\times10^{-9}$ against the tight reference and $G$ from $1.12\times10^{-7}$ to
$7.19\times10^{-10}$, the representation's own error; QCD's worsts are the ripple above its
discontinuity. It reproduces prompt 19's Part 3 and Part 4 for $G$ within $3.3\times10^{-13}$ of the
envelope against bars of $10^{-9}$, and $T$'s stored values and the source grids are unmoved. No stop.
`[16-…]`, `[18-the-representations-…]`, `[18-the-exact-phase-…]`, `[22-phase-residual-integrand-…]`
and `[22-the-consumers-cubic-spline-…]` are **closed** (§4); `[19-the-ripple-…]` and
`[19-levins-work-…]` are **narrowed**; four issues are **opened**, so §3 holds **twenty-eight**. No
rehearsal pair: design §4 gives it to prompt 24, which is written after the user has seen the result.
Record: [`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md).

**Follow-ups to prompt 23, 2026-12-16:** the `wavenumber` format defect in both WKB objects' re-entry
refusal is fixed (its `issues.md` item 4), and on the user's word the exact phase's key helpers are
shared by both factories, closing `[23-gs-factory-…]`; $G$'s store round trip moved to
`ComputeTargets/tests` beside $T$'s, closing `[23-an-objectfactories-test-…]`. Unsplit is kept on the
user's decision, with the reasoning at the code (`[23-q4s-rule-…]` inert), and `GkSource`'s rectifier is
removed, closing `[23-gksources-rectifier-…]`. §3 holds **twenty-five**.

**Prompt 24 landed on 2026-12-17, and with it the phase repair is complete** (README §7 **D8**; design §4).
Part A, on the laptop, taught `tools/store_value_diff.py` to read one store at its own tree and to compare two
readings under declared pairings across the replaced key columns and solver row; reviewed six of six. Part B, on the
Mac Studio under one hold of the lock, built LambdaCDM and QCD rehearsal pairs at `261f53eb0` and at Part A's
commit, and a rebuild of R35 (its store was retired on 2026-12-13); reviewed seven of seven. **Both pairs
certify:** every class outside the WKB classes and their descendants is bit-identical but for timing and labels;
the only unpaired rows are the two solver rows and the new piece tables; QCD's objects have $1 + n$ pieces, and its
`QuadSourceIntegral` partitions gained 1,822 edges at the declared points. The moves inside are within prediction or
explained: LambdaCDM's $T$ phase $1.40\times10^{-4}$ and $G$ $1.0\times10^{-8}$; QCD's $T$ $1.5\times10^{-3}$, and
$G$'s $2.3\times10^{-3}$ an amplitude move below a point, which was the before tree's error. B-R35 shows that
prompts 20–21 moved no stored value. LambdaCDM's `QuadSourceIntegral` does half the Levin work it did. Three issues
are **opened**, so §3 holds **twenty-eight**. Record: [`CERTIFICATION.md`](../../docs/handover/CERTIFICATION.md).
What was left of the campaign was re-planned with the user the next day (below).

**Follow-up commits after prompt 24 (2026-12-17), on the user's word**, while the rest of the campaign is re-planned:
- the two `[01-recon-…]` issues are **closed** by an additive §12 in `DOMENECH-KERNEL-RECON.md`, so §3 holds **twenty-six**;
- the three reader issues `[09-two-readers-…]`, `[09-extract-gk-data-…]` and `[10-the-readers-draw-…]` are **closed** (readers take `--seed`), so §3 holds **twenty-three**;
- `[24-store-value-diffs-json-report-…]` is **closed** (`--json-summary`), so §3 holds **twenty-two**, and levin-phase-floor's `[05-store-value-diff-compares-volatile-columns]`, assigned here, is closed on its own board (volatile columns reported apart).
- `[22-the-exact-phase-cache-shares-a-solve-…]` is **closed** (the cache key carries a model signature), so §3 holds **twenty-one**;
- `[20-the-collocation-tests-cannot-see-…]` is **closed** (an `mpmath` reference), so §3 holds **twenty**;
- `[04-production-phase-gk-tau-table-…]` is **closed** (`CumulativeTable` refuses nodes that are one in $\log(1+z)$), so §3 holds **nineteen**;
- `[24-the-registry-reads-100-percent-…]` is **narrowed**: the driver's stage says "remaining to queue" and carries the in-flight counts. The heartbeat's cadence stays open.
- After the re-plan, `[24-the-registry-reads-100-percent-…]` is **closed**: a timer beat every 300 s in the registered drivers, on the user's decision (§4).
- **Prompts 25, 26 and 27 are written** (2026-12-17), with orchestrator notes. The user agreed that they may run at the same time, each under its own orchestrator: 25 and 27 on the laptop in worktrees of their own, 26 on the Mac Studio.

**Prompt 25 landed on 2026-12-18**, on the laptop in its worktree, Ray-free, on branch
`handover-25-residue` from `fa91dc6a8`. Part A gave the realistic fixture production's repaired
producers. Part B re-took B2's 208-cell attribution on it, with Filon references at `together` 980
and $10^8$. **The Liouville–Green term is gone from $N$:** `Tphase` and `Tamp` are below the level
fixed in advance in all 64 verdicts, at most $2.9\times10^{-10}$ of the scale. What is left at the
seam is the source spline `f` and the numeric $T$ `Tnum`, which is what prompt 28 trades against
depth. Every term is additive with $A_i = B_i$ at every rung, and all eight referenced `G±q±r`
calls are honest (at most 0.101 of their declared errors). `[13-the-tlg-term-depends-on-the-levin-subdivision]`
is **closed** (§4), and on their own boards `[00-tk-lg-truncation-floor]` and
`[07-lg-derivative-truncation-at-handover]` are **closed**. `[05-…]` and `[06-…]` are narrowed and
left to prompt 28. `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]` is **opened**, so §3
still holds **nineteen**, counted at this commit. Record: [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8.

**Re-planned 2026-12-17 with the user.** The plan is README §3, "Re-planned 2026-12-17": prompts
25–33, numbers provisional, each written after the ones it depends on land. Ordering is README
§4.2. The finding behind it is that the phase repair removed the Liouville–Green side of E's trade,
so the depth reopens in the shallower direction (README §7 **D8**, note of this date). The user's
decisions:
- **Prompt 14 is superseded by 25.** Its stopped log, its measurement and the worktree's
  uncommitted Part A diff are committed as records (`logs/14-…`, `docs/handover/b2a/`). The
  worktree and branch `handover-14-b2a` were removed the same day, on the user's word.
- **The depth is reopened shallower:** prompt 28 for $T$, 29 for $G$.
- **D2 is decided:** scored at large response $x$, the fixtures regression only.
- **C2 is decided:** delete `maximize-numeric`. Prompt 27 first asks whether `GkSourcePolicy`, or any
  $T$ equivalent, still decides anything after the repair.
- **`[00-tk-lg-truncation-floor]` and `[07-lg-derivative-…]` close after 25** confirms in $N$, not
  now.
- **Acceptance gains a QCD component** (README §6 item 8), its numerical cost to be watched.
- **D6, `[03-a-sigkilled-…]` and `[20-adaptivelevins-parent-…]` leave the campaign.** D6 goes to the
  radiation oracle campaign, `[03-a-sigkilled-…]` returns to its own board's list (index §1.22) to
  be reported upstream, and `[20-adaptivelevins-parent-…]` goes to the `AdaptiveLevin` campaign
  (index §1.3).
- **D7 waits for 29.**

**Where each open issue goes:**

| Prompt | Issues (index §1.1) |
|---|---|
| 25 | closes `[13-the-tlg-term-…]`; confirms in $N$, then closes, `[00-tk-lg-truncation-floor]` and `[07-lg-derivative-truncation-at-handover]`; narrows `[05-numeric-region-…]` and `[06-source-spline-…]` |
| 26 | `[24-qcds-re-match-edges-…]`, `[19-levins-work-on-a-window-…]`, `[08-quadsource-knots-read-through-private-attributes]` |
| 27 | closed `[03-gksource-policy-accepts-…]` and `[03-quadsource-policy-vocabulary-differs]` (C2, Part B, 2026-12-18); `[03-gk-classification-…]` to 30 |
| 28 | done 2026-12-20: `[05-numeric-region-…]` and `[06-source-spline-…]` narrowed and assigned to 30; `[17-kc-with-no-boundary-condition-…]` Inert |
| 28a | done 2026-12-22: `[05-…]` and `[06-…]` narrowed again (30 keeps the remedy); `[28-a-declared-point-in-the-first-interval-below-a-stop-…]` (I1) and `[28-q-smooths-f-term-…]` (I3) narrowed; seven `[28a-…]` issues opened |
| 29 | done 2026-12-24: four `[29-…]` issues opened; `[03-the-g-crossover-is-one-…]`, `[03-numeric-g-consumer-spline-…]`, `[27-the-default-lambdacdm-grid-stores-…]`, `[28a-t-and-g-share-one-top-efolds]` and `[28a-g-seed-comment-…]` narrowed; the remedies are 30's |
| the sound-speed campaign | `[00-perturbation-sound-speed-…]` (index §1.16), before everything below. Then the user settles `[00-the-g-rho-and-g-s-fits-disagree]`, before 29a |
| 29a | `[29-shallower-hand-overs-…]`; re-reads `[28a-the-numerical-side-has-a-floor-…]` and D10 on QCD |
| 30a | `[11-stop-point-root-tolerance]`, `[28a-the-stop-search-jumps-…]`, `[28a-t-and-g-share-one-top-efolds]`, `[28a-the-consumers-omega-…]`, and $T$'s part of `[05-…]` and `[06-…]` |
| 30b | `[03-gk-classification-is-diagnosed-and-ignored]`, `[03-the-g-crossover-is-one-…]`, `[03-numeric-g-consumer-spline-…]`, `[03-gksource-wkb-holes-…]`, `[27-the-default-lambdacdm-grid-stores-…]`, `[27-classify-levin-builds-…]`, `[29-a-source-node-…]`, `[28a-g-seed-comment-…]` |
| 31 | `[31-qcds-t-depends-on-where-it-starts]`, and `[00-tk-superhorizon-ic-series]` on `GkTk-remedial`'s board (added 2026-12-24) |
| 31a | expected to fall away; `[03-gksource-wkb-holes-…]` goes to 30b (2026-12-24) |
| 31b | **not to be written** (2026-12-30, the user): `[29-the-ripple-of-qcds-lower-step-…]` Inert, as `[19-the-ripple-above-…]` already was; `[28a-the-numerical-side-has-a-floor-…]` to 29a |
| 32 | `[06-ray-task-output-does-not-reach-the-launch-log]` |
| 33 | `[11-seam-band-rows-deviate-…]`, `[15-analytic-rad-is-unconverged-…]` |
| 34 | `[28-the-wkb-rows-keep-the-two-stage-…]` (added 2026-12-18 by the user) |
| the user's | `[19-the-phase-differs-across-junction-depths-…]` (Inert, or a small look) |

**Moved in this commit:** `[20-a-null-point-…]` and `[22-the-scaled-dlnm-dz-…]` go **Inert**, and
`[20-adaptivelevins-parent-…]` and `[03-a-sigkilled-…]` leave §1.1 as above. §3 then held
**nineteen**, two of them Inert; the index's §1.1, twenty-one rows; the total stayed 141.
`[24-the-registry-reads-100-percent-…]` closed the same day by a follow-up commit (a timer beat,
the user's decision), leaving eighteen, twenty and 140.

**Prompt 26 landed on 2026-12-18** (records only; no production change). On the Mac Studio, read-only and Ray-free, it located `[24-qcds-re-match-edges-…]`'s failing groups: all 76 are in the sub-interval just below QCD's `T_LO` point, phase-limited and stopped at the depth cap of 20 with an untrusted leaf, their budget met. The 12 that were referenced are within their row's request, and every scored row is within its request; the reference run stopped at §7's scatter condition, which the user ruled a limit of the reference tool. On the user's decisions (Q8 (a) and (b)): `total_converged` False on these rows is stated to mean the depth cap, not a wrong value, and consumers read `total_within_request`; `[24-qcds-…]` is **closed**. Q7 measured `[19-levins-work-…]`'s cost in a real `QuadSourceIntegral` (median ratio 0.594, maximum 107 at $K$); the user accepted it, so it is **closed**. `[26-depth-cap-…]`, `[26-route-b-…]` (assigned to the reference-tools group of index §1.26) and `[26-tksourcesegment-…]` are **opened**, and `levin-phase-floor`'s `[07b-large-raw-phase-…]` gets a note. So §3 holds **nineteen**. Record: [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md).

**Prompt 27 Part A landed 2026-12-18 (`5301e4a05`), and the user re-scoped Part B the same day.** The reading
([`READING.md`](../../docs/handover/g-policy/READING.md)) found that the $G$ policy layer decides nothing: a rule
with no policy argument reproduces `crossover_z` bit for bit on 18,191 of 18,191 realistic `GkSource`s. The user
framed what remains as two questions about how each row is *built*: how deep the numeric $G$ runs to seed the
Liouville–Green representation, and where that representation takes over for the integral. Neither is a
post-integration policy step. So the layer's removal, and its replacement, are designed in **prompt 30**, once
**29** has measured the geometry. **Part B is C2 alone** (prompt 27 §8): one legal `numeric_policy`, the dead
branches gone, warnings that name the rejected value, a factory that stores what it accepted, and no stored value
moved. **B3** and `[03-gk-classification-is-diagnosed-and-ignored]` are **assigned to 30**. Part A's findings are
inputs to **29**: Q2's rule, the top-of-grid `fail` rows that $(N-1) \bmod 12$ sets, and the state of the dump. §3
still holds **nineteen**; the index's count is unchanged.

**Prompt 27 Part B (C2) was done on 2026-12-18**, on the laptop, Ray-free, with no rehearsal pair: no function that
computes a value changed beyond deleting branches no production value reaches
([`state/predictions.md`](../../docs/handover/g-policy/state/predictions.md)). `GkSourcePolicy` and
`QuadSourcePolicy` accept `"maximize-WKB"` alone, and each warning names the value it rejected. `_classify_crossover`
keeps only its `"maximize-WKB"` rule. Both factories store the value the object holds. The fixture's two rows that
held the removed value hold `"maximize-WKB"`, told apart from their partners by `Levin_threshold`. `crossover_z` is
pinned bit for bit on six hand-built `GkSource`s (`ComputeTargets/tests/test_gk_crossover_pinned.py`). The fixture
store's golden fingerprint moved in the four classes keyed on the policies, and is a new golden file. **Closed:**
`[03-gksource-policy-accepts-a-value-that-raises]` and `[03-quadsource-policy-vocabulary-differs]` (§4). **Opened:**
`[27-wkb-reference-production-z-init-lambdacdm-is-stale]`,
`[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]` (assigned to 29 and 30) and
`[27-classify-levin-builds-the-wkb-phase-twice]` (assigned to 30). Part A's observations 1 and 2 are a note on
`[03-gk-classification-is-diagnosed-and-ignored]`. §3 holds **twenty**; the index, **140**.

**Prompt 28 was written on 2026-12-18**, with its orchestrator note, after 25 landed: the $T$ hand-over depth after the repair (E1, and E2's measurement). Part A reads the stop on production's LambdaCDM and QCD at the 50 $k$, and Part B takes $D$ against depth on 25's fixture at $b = 0$ and $0.2$. It ends in the user's decision on the stop window. No issue moves; §3 still holds **twenty**.

**Prompt 34 was planned on 2026-12-18 by the user**, while prompt 28's first agent was at its §0.1
stop. The user saw that `TkWKBIntegration` and `GkWKBIntegration` still record a stage 1 and a
stage 2, the two stages of a phase solve superseded two rebuilds ago, and asked that it, and any
other unused infrastructure from the old phase build, be cleaned up in a prompt of its own.
**Opened and assigned to 34:** `[28-the-wkb-rows-keep-the-two-stage-phase-builds-fields]`. §3 holds **twenty-one**; the index, **141**.

**Prompt 28 landed on 2026-12-20** as `e6fc7b1f3`, records only, after the user's decision (README §7 **D9**): option (d) now, and a later prompt optimises where the hand-over happens, for $T$ and $G$ alike. It opened six `[28-…]` issues, two of them on the user's word; `[05-…]` and `[06-…]` were narrowed and assigned to prompt 30 on `source-remediation`'s board; `[17-kc-…]` went Inert. The rebase onto prompt 34's plan merged both sides of the board and the index. §3 holds **twenty-seven**; the index, **147**.

**Re-planned 2026-12-20, with the user** (README §3, "Re-planned 2026-12-20"; §7 D9, its sequence). Prompt **28a** is added and written ([`28a-where-the-t-hand-over-belongs.md`](28a-where-the-t-hand-over-belongs.md), with [`orchestrator/prompt-28a.md`](orchestrator/prompt-28a.md)): it completes $T$'s measurement with the exact phase's domain top raised, and writes the method that **29**, re-scoped, applies to $G$. **30** fixes one remedy for both. (d) is not implemented first. The same day the user moved 28a's runs to the Mac Studio: they take most of a day, and the laptop placement of 13, 14, 25 and 28 was a habit from prompt 13, whose cells cost seconds. The user declined an issue for features narrower than the collocation solver's node spacing: declaring them is the cosmology's responsibility. No issue moves; §3 holds **twenty-seven**; the index, **147**.

**Prompt 28a was recorded on 2026-12-22**, records only, with the user's decision (README §7 **D10**). $T$ hands over at $N = 1.5$ e-folds inside the horizon on LambdaCDM and QCD, provisionally until 30. No single criterion places it: the place is the best compromise among them all. Each cosmology is to declare its depth, stored with its other numbers, which is a requirement on 30. $G$'s place is open, and 29 measures it with $T$ held at $N = 1.5$. It opened seven `[28a-…]` issues, and narrowed `[05-…]` and `[06-…]` on `source-remediation`'s board and two `[28-…]` issues here. §3 holds **thirty-four**; the index, **154**.

**Prompt 31 was planned on 2026-12-24, with the user** (README §3): where $T$ starts. It is not written; it comes after 30, and its QCD half after the sound-speed campaign. **Opened and assigned to 31:** `[31-qcds-t-depends-on-where-it-starts]`. **Assigned to 31:** `[00-tk-superhorizon-ic-series]`, on `GkTk-remedial`'s board. B4's conditional prompt becomes **31a**. §3 holds **thirty-five**; the index, **155**.

**Prompt 29 was recorded on 2026-12-24**, records only, with the user's decisions (README §7 **D11** and **D7**). $G$ hands over at $N = 0$ on both models, with every setting joined there. The deeper numerical values are still stored and the source integral does not read them, so `GkSourcePolicyData` goes. A row $G$ cannot represent stops the run. It opened four `[29-…]` issues and narrowed five. §3 holds **thirty-nine**; the index, **159**.

**Re-planned 2026-12-24, with the user** (README §3, "Re-planned 2026-12-24, with the user, after prompt 29"). The sound-speed campaign now comes before 30. **29a** is added after it, to re-take $T$'s depth on QCD and count the stationary points; **30** is split into **30a** ($T$, the declared depths, what the sectors share) and **30b** ($G$, and the policy layer's removal); **31b** is added for QCD's ripples; **31a** is expected to fall away. None is written. No issue is opened or closed; §3 holds **thirty-nine**; the index, **159**.

**31b was withdrawn on 2026-12-30 by the user**, recorded 2026-12-31 (README §3). `QCD_Consistent` is the target and has no step in $H$, so `QCD_Cosmology`'s ripples stay. `[29-the-ripple-of-qcds-lower-step-…]` goes **Inert**; `[28a-the-numerical-side-has-a-floor-…]` goes to 29a. No issue is opened or closed; §3 still holds **thirty-nine**.

**Prompt 29a was written on 2027-01-01**, not run: [`29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md`](29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md), with its orchestrator note. It follows `qcd-consistent-eos` D5: $T$'s depth is chosen on `QCD_Consistent` and checked on `QCD_Cosmology`. The checks made in writing it are in [`plan-checks-2027-01-01/`](../../docs/handover/plan-checks-2027-01-01/): 28a's LambdaCDM cell at $k = 10^5$ is unchanged in all 40,962 values, 28a's scripts run on `QCD_Consistent`, and moving $T$ to 1.5 takes the triangles with an early `G+q+r` point from 0 to 95 on LambdaCDM, 266 to 363 on `QCD_Cosmology` and 156 to 333 on `QCD_Consistent`, of 5,133. No issue is opened or closed; §3 still holds **thirty-nine**.

**Prompt 29a was recorded on 2027-01-02**, records only, with the user's decision (README §7 **D10**): $T$ hands over at $N = 1.5$ on all three cosmologies. It opened five `[29a-…]` issues, closed `[29-shallower-hand-overs-…]` and narrowed `[28a-the-numerical-side-has-a-floor-…]`. §3 holds **forty-three**; the index, **170**. 30a can be written.

**Campaign:** [`README.md`](README.md) ·
**Background:** [`docs/handover/HANDOVER-MECHANISM.md`](../../docs/handover/HANDOVER-MECHANISM.md) ·
[`docs/lg-phase-and-handover-followup-2026-09.md`](../../docs/lg-phase-and-handover-followup-2026-09.md) ·
**Index:** [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) §1.1

> **Maintenance rule.** Whenever an entry is added to, narrowed in, or closed out of §3 or §4
> below, [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) is updated **in the same commit** —
> the row added, moved or deleted, and the count and date in its header corrected. An issue owned
> by another board is moved to **that** board's §4 and its row deleted from the index. The index is
> an index: one line per issue, pointing here. Where the two disagree, this board is right.
> See `CLAUDE.md`.

---

## 1. Prompts

| # | Prompt | Covers | Model | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|---|
| 00 | [Domènech reconnaissance](00-domenech-reconnaissance.md) | input to **A1** | Fable 5.1 | ✍️ yes | ✅ 2026-09-19 | *"Read the Domenech papers and write down what the kernel says"* (SHA not embedded, per the convention `prompts/background-solver-robustness` uses) | **none, by its own §8** — it lands no code, and its whole output is [`docs/handover/DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md), which is the record. §11 of that document is a later addendum by Claude Opus 5. |
| A1 | [The Domènech general-$b$ oracle](01-domenech-general-b-oracle.md) | **A1** | Opus 5 | ✍️ yes | ✅ 2026-09-20 | *"Land the Domenech general-b oracle with its tests"* | [`logs/01-…`](logs/01-domenech-general-b-oracle.md) |
| A2 | [The realistic-flavour large-$x$ harness](02-realistic-flavour-large-x-harness.md) | **A2** | Opus 5 | ✍️ yes | ✅ 2026-09-20 | *"Separate the hand-over clamp from the representation floor"* | [`logs/02-…`](logs/02-realistic-flavour-large-x-harness.md) |
| A3 | [The policy-geometry census](03-policy-geometry-census.md) | **A3** — refreshed 2026-10-25: on A3 v2 on the Mac Studio, read-only and Ray-free, at `HEAD`, orchestrated there as 10 and 11 ([`orchestrator/prompt-03.md`](orchestrator/prompt-03.md)); reconciled with 11's policy count | Sonnet, on the Mac Studio | ✍️ 2026-09-19; refreshed 2026-10-25 | ✅ 2026-10-25 on the Mac Studio at `c8ca155`, in parallel with `levin-phase-floor` 04; reviewed there, 7 / 7, check 5 on the user's ruling; three rows recounted from the laptop | records in the bookkeeping commit | [`logs/03-…`](logs/03-policy-geometry-census.md) |
| A4 | [Does A2's Levin cost growth survive production's phases?](04-gk-phase-decision-test.md) | **A4** — rewritten 2026-10-26 on the user's decision: on the Mac Studio, Ray-free, at `HEAD`; four arms (E exact; S A2's `phase_spline` $G$; P₀ a `PrimitivePhase` $G$ without 05's node anchor; P production's $G$ since 05), $T$ production's (05a) in every realistic arm; two readings fixed before the run, no threshold; the only planned answer to `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]` | Opus | ✍️ 2026-09-21; refreshed 2026-10-25; rewritten 2026-10-26 | ✅ 2026-10-26 on the Mac Studio, reviewed there 9 / 9 (run 2, `handover-04-cost-growth-20261026T173720`, 60/60 `ok`); run 1 failed on a fixture's zero-width table and is a record; three stops, each answered by the user; growth re-derived from the checkpoint by the laptop | records in A4's records commit | [log](logs/04-gk-phase-decision-test.md) |
| B1 | [Remove the $T_k$ gap, by overlap](12-remove-the-tk-gap.md) (prompt 12) | **B1** — README §7 D1 (b), decided 2026-10-25; the code on the laptop, rehearsal R8 on the Mac Studio | Opus 5.5 | ✍️ 2026-10-25 | ✅ 2026-10-25: code reviewed 8/8 in its worktree; R8 on the Mac Studio reviewed 7/7, check 3 on the user's ruling | `049c7c8` (code, rebased from `73f4c4d`); records: `ad23a29` | [`logs/12-…`](logs/12-remove-the-tk-gap.md) |
| B2 | [Score the residue the gap was masking](13-score-the-unmasked-residue.md) (prompt 13) | **B2** — Part A makes the realistic flavour production's (G by `_build_phase`, T on a table `cs_tau`, production's seam) and fixes the two A4 fixture defects; Part B splits the post-B1 residue into five terms (`f`, `Tnum`, `Trep`, `TLG`, `G`) by add-one and remove-one substitution over A2's ladder; all on the laptop, in a worktree, Ray-free ([`orchestrator/prompt-13.md`](orchestrator/prompt-13.md)) | Opus 5.5 | ✍️ 2026-10-27 | ✅ 2026-10-27, on `handover-13-b2` in its laptop worktree: Part A (fixtures and comments) reviewed 7/7; Part B's run `done`, 208/208 | Part A `d88faec` (rebased from `28ade78`, the tree every checkpoint record names; tree-identical to it in every file the run imports); records `fd11b82` (rebased from `54facd2`); the user's ruling on deviation 8, `c9d9185`; the index count after the rebase, `0572abe` | [`logs/13-…`](logs/13-score-the-unmasked-residue.md) |
| B2a | [Give the realistic $T$ production's Liouville–Green construction](14-self-consistent-realistic-t.md) (prompt 14) | **B2a** — **SUPERSEDED 2026-12-17 by prompt 25**; its stopped log, measurement and uncommitted diff are committed as records. added 2026-10-29 ahead of E1, from `[13-the-tlg-term-depends-on-the-levin-subdivision]`'s narrowing: Part A builds the realistic $T$'s WKB samples by production's construction (preferably production's own producer, offline), so its phase, amplitude, `omega` and `dlnM_dz` are consistent; Part B re-takes B2's attribution with $T$'s terms re-cut as `Tphase` {phase, omega} and `Tamp` {M, dlnM_dz}; laptop, worktree, Ray-free ([`orchestrator/prompt-14.md`](orchestrator/prompt-14.md)) | Opus | ✍️ 2026-10-29; refreshed 2026-12-13 | ⏸ paused 2026-12-14 at its Part A stop, uncommitted, until the repair of `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` lands (prompt 16 first) | — | — |
| 15 | [The seam-band rows the oracle disagrees with](15-seam-band-rows-at-current-code.md) | **15** — not a workstream item; `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`'s rows at A3 v2's code (as stored) and at today's (`levin-phase-floor` 08's census, both `rtol`s), classified against bounds fixed before the listing; on the Mac Studio, read-only, Ray-free, beside 14 ([`orchestrator/prompt-15.md`](orchestrator/prompt-15.md)) | Opus, on the Mac Studio | ✍️ 2026-12-13 | ✅ 2026-12-13: reviewed 8/8 on the Mac Studio (check 1's scope note accepted by the user); four rows re-read on the laptop | *"Record handover prompt 15, the seam-band rows at today's code"* | [`logs/15-…`](logs/15-seam-band-rows-at-current-code.md) |
| 16 | [A prototype of the exact non-oscillatory phase](16-exact-phase-prototype.md) | **16** — not a workstream item; measures the two repairs of `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, Liouville–Green in $x$ and the exact phase of Kummer's equation, against `mpmath` Bessel references at four constant $w$, for $T$ and $G$; laptop, worktree, Ray-free, no production change ([`orchestrator/prompt-16.md`](orchestrator/prompt-16.md)) | Opus | ✍️ 2026-12-14; amended the same day (§6, $K_c$) | ✅ 2026-12-14: reviewed on the laptop, 7/8; check 6 failed on §3's $K_c$ cost table (a copy of $K$'s rows), replaced from `out/s06_tables.md` on committing by the user's ruling | *"Record handover prompt 16, the exact-phase prototype"* | [`logs/16-…`](logs/16-exact-phase-prototype.md) |
| 17 | [The collocation phase's domain](17-collocation-domain-and-handover-margin.md) | **17** — not a workstream item; on the user's choice of $K_c$ for `[14-…]` and `[16-…]`: where the collocation solve can start (domain top against top-interval $2\omega L$, on the constant-$w$ stand-ins against `mpmath`), and on production's LambdaCDM and QCD at production's $k$, its self-convergence in phase to $z = 0.1$, its break-point jumps, the repair's size against today's $\rho$ and $M$, and its cost; laptop, worktree, Ray-free, no production change ([`orchestrator/prompt-17.md`](orchestrator/prompt-17.md)) | Opus | ✍️ 2026-12-14 | ✅ 2026-12-14: reviewed on the laptop, 8/8; the control, the hand-over points, one Part 1 and one Part 2 cell and the repair's size at $k = 10^5$ recomputed by the orchestrator | *"Record handover prompt 17, the collocation phase's domain"* | [`logs/17-…`](logs/17-collocation-domain-and-handover-margin.md) |
| 18 | [The hybrid phase from a deep start](18-hybrid-phase-from-a-deep-start.md) | **18** — not a workstream item; option (d) after 17's addendum: $K_c$ from a junction deep inside the horizon (nominally $e^5$, moved below a nearby break point by a per-$k$ rule), carried up past the hand-over to $z_{e2}$ by Kummer's equation as an initial-value problem (16's arm $K$), so the hand-over need not move; on the stand-ins against `mpmath`, and on production's LambdaCDM and QCD at production's $k$, with production's numerical $T$ as an independent check; laptop, worktree, Ray-free, no production change ([`orchestrator/prompt-18.md`](orchestrator/prompt-18.md)) | Opus | ✍️ 2026-12-14 | ✅ 2026-12-14: reviewed on the laptop, 8/8; both controls, the moved and an unmoved junction, one Part 1 and one Part 2 cell, and one sample of the numerical-$T$ check (production's match formula) recomputed by the orchestrator | *"Record handover prompt 18, the hybrid phase from a deep start"* | [`logs/18-…`](logs/18-hybrid-phase-from-a-deep-start.md) |
| 19 | [The hybrid at the break points](19-the-hybrid-at-the-break-points.md) | **19** — not a workstream item; after 18, on the user's request: at a declared QCD break point in $K$'s band, three treatments against production's numerical $T$ and $G$ — carry $\alpha$ continuously and re-match (R1), re-select by $K_c$ and re-match (R2), hand over below it (R3) — R1's ripple as Levin sees it, and option (d) whole on both backgrounds with re-matching at every declared point; break points from the cosmology's declaration only, never literals; laptop, worktree, Ray-free, no production change ([`orchestrator/prompt-19.md`](orchestrator/prompt-19.md)) | Opus | ✍️ 2026-12-14 | ✅ 2026-12-15: reviewed on the laptop, 9/9; C1, C2 and C3, one re-match by hand (production's formula), the Part 1 cell and two Part 3 cells re-run, and one Part 4 off-node error at two $k$ recomputed by the orchestrator | *"Record handover prompt 19, the hybrid at the break points"* | [`logs/19-…`](logs/19-the-hybrid-at-the-break-points.md) |
| 20 | [The `Collocation` package](20-the-collocation-package.md) | **20** — the first of the phase repair's prompts (README §7 **D8**; [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4): a new in-repository package importing only the standard library, `numpy` and `scipy`; `AdaptiveLevin`'s Chebyshev primitives moved into it, Levin bit-identical; `format_time` removed from `AdaptiveLevin`; $K_c$ and $K$ against a generic problem interface, with the refusal (`KummerSolveError`), the continuous restart and two of D8's comments; `ast` import-boundary tests; unit tests on the constant-$w$ stand-in's exact solution; nothing in production calls it yet; laptop, worktree, Ray-free ([`orchestrator/prompt-20.md`](orchestrator/prompt-20.md)) | Opus | ✍️ 2026-12-15 | ✅ 2026-12-15: reviewed on the laptop, 9/9; Levin's identity re-taken at the dispatch SHA and after, the moved bodies diffed, both boundary tests and all three refusal tests seen to fail on a scratch mutation, the harness equivalence re-run, $\max\lvert\Delta D\rvert$ recomputed, and D8's two comments checked figure by figure | *"Land handover prompt 20, the Collocation package"* | [`logs/20-…`](logs/20-the-collocation-package.md) |
| 21 | [The exact-phase adapter](21-the-exact-phase-adapter.md) | **21** — the second of the phase repair's prompts (README §7 **D8**; [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4): `ComputeTargets/exact_phase.py`, production's model as `Collocation`'s problem (from `WKB_Tk`/`WKB_Gk`), the junction rule, break points from the declaration, a fixed stop set for $K$ and the evaluation API, the per-worker cache (P2) and the refusal (P3), with three of D8's comments; reproduces prompt 19's Part 3 bit for bit on a sample when driven as the harness drove it, and within $10^{-9}$ on all 200 cells at $n = 5$ as production will call it; a moved junction's zero-length first segment crossed in the adapter; nothing in production calls it yet; laptop, worktree, Ray-free ([`orchestrator/prompt-21.md`](orchestrator/prompt-21.md)) | Opus | ✍️ 2026-12-15 | ✅ 2026-12-15: reviewed on the laptop, 9/9; the decomposition re-run against prompt 19's own `run_cell` on a moved junction and C2 (88 of 88 fields each, bit for bit), shard 0 of the production comparison reproduced and one cell's worst differences recomputed by hand, a moved and an unmoved junction computed by hand, `SectorProblem` read beside the harness, the stop-set, cache-key and failed-solve mutations seen to fail their tests, and D8's three comments checked figure by figure | *"Land handover prompt 21, the exact-phase adapter"* | [`logs/21-…`](logs/21-the-exact-phase-adapter.md) |
| 22 | [The transfer function on the exact phase](22-the-transfer-function-on-the-exact-phase.md) | **22** — the third of the phase repair's prompts (README §7 **D8**; [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4): $T$ end to end on the exact phase, in one commit: `TkWKBIntegration` from `cached_exact_phase`, matched at its anchor with the exact $\omega$ and re-matched at every declared point below it; $\varphi$ formed exactly from small terms; a `TkWKBPiece` child table, new value columns, the adapter's settings in the key in place of `rho_gauss_order`, `FINGERPRINT_FORMAT` 7; `TkSourceFunctions` on a segmented `PrimitivePhase`; declared points as partition edges for $T$; the $T$ half of the $\rho$ path retired, $G$ bit-identical; three of D8's comments; acceptance by reproducing prompt 19's Part 4 for $T$ on all 100 cells within $10^{-9}$ of the envelope, and prompt 16's constant-$w$ control with no $c_2$; laptop, worktree, Ray-free ([`orchestrator/prompt-22.md`](orchestrator/prompt-22.md)) | Opus | ✍️ 2026-12-15 | ✅ 2026-12-15: reviewed on the laptop, 9/9, after two stops the user decided (option (b) for $d\ln M/dz$, `consumer_d` changed to match); the reproduction re-run on C2 and a LambdaCDM cell with the orchestrator's own comparison, six re-matches by hand bit for bit, $\Theta$ rebuilt from $\varphi$ exactly, $G$ identical on one cell from a dispatch-SHA checkout, the ten mutations seen to fail, all eight roots, and every record re-run at the final tree after the records-only `phase=` keyword was removed | *"Land handover prompt 22, the transfer function on the exact phase"* | [`logs/22-…`](logs/22-the-transfer-function-on-the-exact-phase.md) |
| 23 | [The Green's function on the exact phase](23-the-greens-function-on-the-exact-phase.md) | **23** — the fourth of the phase repair's prompts (README §7 **D8**; [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4): $G$ end to end on the exact phase, in one commit: `GkWKBIntegration` from `cached_exact_phase`, matched at its anchor (the numerical stop, or $z_s$ for pure WKB) and re-matched at every declared point below it; $\varphi$ formed exactly; a `GkWKBPiece` child table, new value columns on `GkWKBValue` and `GkSource`, the adapter's settings in the key, `FINGERPRINT_FORMAT` 8; `GkSourcePolicyData` on a segmented phase in $z_s$, with the end arrangement measured first (Q4; "side" is a stop); $G$'s declared points as partition edges; the $\rho$ path retired whole, `phase_residual_integrand` kept bit for bit, one solver label for both sectors; both $G$'s amplitude and $T$'s $M$ splined as their logarithms (the user, 2026-12-16; revised before dispatch); three of D8's comments and one on the logarithm's spline; acceptance by reproducing prompt 19's Part 3 (seeded, 100 cells) and Part 4 (pure-WKB and the consumer, 12 cells) within $10^{-9}$ of the envelope, prompt 16's control for $G$, and $T$ and the source grid unmoved; laptop, worktree, Ray-free ([`orchestrator/prompt-23.md`](orchestrator/prompt-23.md)) | Opus | ✍️ 2026-12-16 | ✅ 2026-12-16: reviewed on the laptop, 9/9; the reproduction re-run with the orchestrator's own code and consumer on four cells (pure-WKB QCD $k$ index 40 and LambdaCDM 22, seeded LambdaCDM 30 and C2), Q4's verdict recomputed from the shards and eleven cells re-run, three re-matches computed at 50 digits, $T$, its stored values and QCD's source grid identical from a dispatch-SHA checkout, seven mutations seen to fail, all eight roots, every output's provenance, and D8's comments figure by figure; the review found that `GkSource`'s rectifier rewrites re-matched cycle counts (inert) | *"Land handover prompt 23, the Green's function on the exact phase"* | [`logs/23-…`](logs/23-the-greens-function-on-the-exact-phase.md) |
| 24 | [Certify the phase repair](24-certify-the-phase-repair.md) | **24** — the last of the phase repair's prompts (README §7 **D8**; [`PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md) §4): the store-level certificate of prompts 22 and 23 (CLAUDE.md rule 7). Part A, on the laptop: `tools/store_value_diff.py` learns to read a store at its own tree and to compare two readings under declared, exact pairings across the replaced identity leaves (`rho_gauss_order` → `ep_*`, the $\rho$ solver row → `exact-phase-stepping0`), with digests recomputed so the pairing reaches descendants; the dependency table and the predictions fixed before any build. Part B, on the Mac Studio under the lock: two rehearsal pairs, before at `261f53eb0` and after at Part A's commit — LambdaCDM at the rehearsal scope, and QCD at three $k$ over $3.6\times10^6$–$3\times10^8$ because LambdaCDM declares no point — plus R35 against the LambdaCDM before, which certifies prompts 20–21; readers on the after stores ([`orchestrator/prompt-24.md`](orchestrator/prompt-24.md)) | Opus (A), Sonnet (B) | ✍️ 2026-12-16 | ✅ 2026-12-17: Part A reviewed on the laptop, 6/6 (the tool read again at `261f53eb0`, an independent two-tree pairing, two mutations seen to fail); Part B on the Mac Studio, five builds under one hold of the lock (R35 retired, so B-R35 is against its rebuild, on the user's word), reviewed 7/7: one comparison re-run byte-identical, every headline maximum reproduced from the readings, Q4 recounted from the shards, the store hashes against `KEPT`; the review explained every P3 exceedance and found QCD's `total_converged` flips | *"Teach store_value_diff to read one store and pair two readings"* (Part A); *"Record the phase repair's store-level certificate"* (Part B) | [`logs/24-…`](logs/24-certify-the-phase-repair.md) |
| 25 | [The seam's residue at the repaired code](25-the-seam-residue-at-the-repaired-code.md) | **25** — B2a rewritten (README §3, re-planned 2026-12-17); laptop, worktree, Ray-free | Opus 5.5 | ✍️ 2026-12-17 | ✅ 2026-12-18: on `handover-25-residue` in its laptop worktree (from `fa91dc6a8`). Part A reviewed 6/6. Part B: the residue run `handover-25-residue-20261218T094448` (208/208 `ok`) and the references run `handover-25-refs-20261218T102718` (32/32), both registered and `done`; two checks stood on the user's rulings of 2026-12-18 (log deviations 13 and 14) | Part A: `466d56816` *"Give the realistic fixture production's WKB producers"*; Part B: `c53204b67` *"Record the seam's residue at the repaired code"*. Landed 2026-12-18 on `handover-remedial` by fast-forward, after a rebase onto prompt 26's and 27 Part A's records (orchestrator review 9/9) | [`logs/25-…`](logs/25-the-seam-residue-at-the-repaired-code.md) |
| 26 | [Levin at QCD's declared points](26-levin-at-qcds-declared-points.md) | **26** — `[24-qcds-…]`, `[19-levins-work-…]`; Mac Studio, read-only on prompt 24's QCD pairs, Ray-free | Opus | ✍️ 2026-12-17 | ✅ 2026-12-18 on the Mac Studio at `fa91dc6a8`, one session executing and then reviewing (a self-review, 8/8); stopped at §7's scatter condition (FCC-only references do not settle the declared error in 18 of 32 calls), ruled by the user a limit of the reference tool, no QAWO for the 18; on the laptop the copy (371 files) was checked by SHA-256 and review check 4's three rows re-checked over ssh with a reader of its own: the seed draws the same rows, and a re-run of the three from a copy of the scripts equals the store bit for bit in every total, flag and group value and abserr ([`qcd-levin/laptop_recheck/`](../../docs/handover/qcd-levin/laptop_recheck/README.md)) | *"Record handover prompt 26, Levin at QCD's declared points"* | [`logs/26-…`](logs/26-levin-at-qcds-declared-points.md) |
| 27 | [The $G$ policy's contract and vocabulary](27-the-g-policys-contract-and-vocabulary.md) | **27** — C2 (delete `maximize-numeric`); B3 re-scoped to 30 on 2026-12-18 (§8 of the prompt); laptop, worktree; Part A a reading | Opus | ✍️ 2026-12-17; re-scoped 2026-12-18 | ✅ **Part A landed 2026-12-18** (`5301e4a05`); **re-scoped the same day by the user: Part B is C2 alone**. **Part B reviewed on the laptop 2026-12-18, 7/7** (the orchestrator compared `crossover_z` by `float.hex` on 103 `GkSource`s at the dispatch SHA and the final tree, re-ran two mutations and all eight roots): one legal `numeric_policy` in both classes, the warnings name the rejected value, the factories store the accepted one, `crossover_z` pinned, no pair. Record: [`READING.md`](../../docs/handover/g-policy/READING.md) | *"Record handover prompt 27 Part A, the G policy reading"* (Part A); *"Re-scope handover prompt 27's Part B to C2 alone"*; *"Allow one numeric_policy value in both policy classes"* (Part B) | [log](logs/27-the-g-policys-contract-and-vocabulary.md) (Parts A and B) |
| 28 | [The $T$ hand-over depth after the repair](28-the-t-hand-over-depth-after-the-repair.md) | **28** — E1 + E2's measurement; after 25. Part A: the stop on production's LambdaCDM and QCD at the 50 $k$ ($f$, $T_{\rm num}$, the exact representation, at each maximum between $z_{e2}$ and $z_{e4}$); Part B: $D$ and its five terms on 25's fixture with $T$'s depth scanned over eight depths, $b = 0$ and $0.2$, A2's ladder; ends in the user's decision on the stop window (D9); laptop, worktree, Ray-free ([`orchestrator/prompt-28.md`](orchestrator/prompt-28.md)) | Opus 5.5 | ✍️ 2026-12-18 | ✅ **Measured 2026-12-20; decided 2026-12-20 by the user, README §7 D9: option (d), the minimum #1, now, and a later prompt optimises where the hand-over happens, for $T$ and $G$ alike.** On `handover-28-depth` in its laptop worktree (from `f88fc000d`). Part A `handover-28-depth-prod-20261219T000813` (100/100 `ok`, `done`); Part B `handover-28-depth-fixture-20261219T083139` **`failed`** (ten cells over budget while the laptop slept, 09:57:43–16:42:38 on 2026-12-19), its ten supplied by `handover-28-depth-fixture-topup-20261220T075320` (`done`, on the user's word); references `handover-28-refs-20261220T081846` (64/64, `done`). §0.1's exit-time object with $\max(z_{e3}, z_{\rm init})$ (the user's ruling of 2026-12-18) and Part B's in-process `Exit` swap (approved) are the only stand-ins. Record: [`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md). | `e6fc7b1f3` *"Record handover prompt 28, the T hand-over depth"*. Landed 2026-12-20 on `handover-remedial` by fast-forward, after a rebase onto prompt 34's plan (orchestrator review 9/9) | [`logs/28-…`](logs/28-the-t-hand-over-depth-after-the-repair.md) |
| 28a | [Where the $T$ hand-over belongs](28a-where-the-t-hand-over-belongs.md) | **28a** — D9's optimisation for $T$, added 2026-12-20 by the user's sequence; after 28. Part A: production's LambdaCDM and QCD at the 50 $k$ with the exact phase's top raised to $z_{e1}$ and $z_{e0}$ (in-process), each side's consumer error at every extremum and every fixed depth, position against density; Part B: $D$ on 25's fixture from $N = 0.5$ to 2.25; writes the method for 29; ends in D10; **Mac Studio**, Ray-free, no lock, records committed on the laptop (moved there 2026-12-20 by the user) | Opus 5.5, and Opus 5.6 from the references on | ✍️ 2026-12-20 | ✅ **Measured and decided 2026-12-22, README §7 D10: $T$ at $N = 1.5$ on both models, provisionally until 30; each cosmology is to declare its depth.** On the Mac Studio at `28a39abce`: Part A `handover-28a-place-prod-20261220T234518` (100/100), Part B `handover-28a-place-fixture-20261221T113157` (2472/2472), references `handover-28a-refs-20261221T230621` (64/64), all `done`. Two stand-ins beyond §0.2's four, both approved by the user on 2026-12-21: $G$'s exit object answers depth 0, and the bypass that lets the exact case be built above the fixture's turning point. Review: 8 of 9 checks; the ninth found errors of wording in the record, corrected on the laptop before the commit. Record: [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md). | *"Record handover prompt 28a, where the T hand-over belongs"* | [`logs/28a-…`](logs/28a-where-the-t-hand-over-belongs.md) |
| 29 | [Where the $G$ hand-over belongs](29-where-the-g-hand-over-belongs.md) | **29** — D1 + B4's measurement; D7; $G$'s hand-over placed by 28a's method (D9, D10); after 28a. Part A: the row geometry today and with every setting joined at one depth; Part B: both sides' consumer errors against depth on LambdaCDM and QCD at the 50 $k$; Part C: $G$'s term of $D$ on 25's fixture with $T$ at $N = 1.5$, and whether the sectors' errors are independent; ends in **D11** and D7; **Mac Studio**, Ray-free, no store, no lock | Opus | ✍️ 2026-12-22 | ✅ **Measured 2026-12-23; decided 2026-12-24 by the user, README §7 D11 and D7: $G$ at $N = 0$ on both models, every setting joined there; the deeper numerical values are stored and not read; a row $G$ cannot represent stops the run.** On the Mac Studio at `9329bfa54`, 13 registered runs: Part B over 50 $k$ on both models, Part C `handover-29-g-fixture-20261223T052227` (3,306/3,306), references `handover-29-g-refs-20261223T052336` (128/128; 32 of 32 honest). Review: PASS. The laptop checked 238 of 238 files and re-ran one Part B cell bit for bit. Record: [`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md). | *"Record handover prompt 29, where the G hand-over belongs"* | [`logs/29-…`](logs/29-where-the-g-hand-over-belongs.md) |
| 29a | [$T$'s depth on `QCD_Consistent`, and the stationary points](29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md) | **29a** — added 2026-12-24; after `qcd-consistent-eos`, before 30a. Part A: $T$'s depth; Part B: the count; Part C: declared errors against references. Mac Studio, Ray-free | Opus 5.6 | ✍️ 2027-01-01 | ✅ **Measured, and decided 2027-01-02 by the user, README §7 D10: $T$ at $N = 1.5$ on all three cosmologies.** On the Mac Studio at `d008e9732`, seven registered runs: Part A `handover-29a-t-depth-20270101T141547` (105/105), Part B `handover-29a-stationary-count-20270101T124720` (150/150), Part C 120 calls over `handover-29a-stationary-refs-20270101T191149` and `…-20270102T002006` (114 confirmed, 5 undecided, 1 missed). Review: its checks pass, and it stopped because stand-ins outside §0.4 were used without asking; **the user accepted the results**. The laptop checked 1,466 of 1,466 files and re-ran one Part A cell, identical. Record: [`T-DEPTH-AND-STATIONARY-POINTS.md`](../../docs/handover/T-DEPTH-AND-STATIONARY-POINTS.md). | *"Record handover prompt 29a, T's depth on three cosmologies"* | [`logs/29a-…`](logs/29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md) |
| 30a | The declared hand-over, and $T$ on it | **30a** — 30's first half (split 2026-12-24): declared and stored depths, $T$ at $N = 1.5$, per-sector tops, the phase rate, C1 | — | ⬜ no | ⬜ | — | — |
| 30b | $G$ at one depth, and the policy layer's removal | **30b** — 30's second half: $G$ at $N = 0$ (D11), D7's check, B3, B4, `GkSourcePolicyData` gone | — | ⬜ no | ⬜ | — | — |
| 31 | Where $T$ starts | **31** — `[00-tk-superhorizon-ic-series]`, `[31-qcds-…]`; added 2026-12-24 by the user; after 30, and its QCD half after the sound-speed campaign | — | ⬜ no | ⬜ | — | — |
| 31a | B4's invariant | **31a** — expected to fall away; only if 30b does not take it | — | ⬜ no | ⬜ | — | — |
| 31b | QCD's ripples | **31b** — added 2026-12-24; **not to be written**: the user leaves the ripples as they are, 2026-12-30 | — | ⬜ no | ⬜ | — | — |
| 32 | The acceptance build | **32** — with a QCD component | — | ⬜ no | ⬜ | — | — |
| 33 | Acceptance scoring | **33** — README §6 items 1–8 | — | ⬜ no | ⬜ | — | — |
| 34 | The old phase build's leftovers | **34** — `[28-the-wkb-rows-keep-the-two-stage-…]`; added 2026-12-18 by the user; laptop, worktree | — | ⬜ no | ⬜ | — | — |
| B3 | Give the seam a contract | **B3** → prompt 30 (from 27, re-scoped 2026-12-18) | — | ⬜ no | ⬜ | — | — |
| B4 | Make `incomplete` unreachable | **B4** → prompt 29 (measurement), 30 or 31a | — | ⬜ no | ⬜ | — | — |
| C1 | The stop point as an identity | **C1** → prompt 30 | — | ⬜ no | ⬜ | — | — |
| C2 | The policy vocabulary | **C2** → prompt 27 | — | ✍️ in 27 | ✅ done in 27 Part B, 2026-12-18, reviewed 7/7 | — | [log](logs/27-the-g-policys-contract-and-vocabulary.md) |
| D1 | The $G_k$ consumer spline | **D1** → prompt 29 (measurement), 30 | — | ⬜ no | ⬜ | — | — |
| D2 | The phase as carried producer→consumer | **D2** → prompt 25 (README §7 D4 moot) | — | ⬜ no | ⬜ | — | — |
| E1 | Re-take the trade-off on the current grid | **E1** → prompt 28 | Opus 5.5 | ✍️ in 28 | ✅ measured 2026-12-20 ([`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md)) | — | [`logs/28-…`](logs/28-the-t-hand-over-depth-after-the-repair.md) |
| E2 | Choose the depth | **E2** → prompt 28 (measurement), 30 | Opus 5.5 | ✍️ in 28 (measurement) | ✅ measured and decided 2026-12-20 (D9), and again 2026-12-22 by prompt 28a (**D10**: $T$ at $N = 1.5$, provisionally); the remedy is prompt 30's | — | [`logs/28-…`](logs/28-the-t-hand-over-depth-after-the-repair.md) |
| 05 | [The Ray address default](05-ray-address-defaults-to-local.md) | **05** — not seam work; closes `[00-main-and-the-readers-default-to-ray-address-auto]` | Opus 5.5 | ✍️ yes | ✅ 2026-10-16 | *"Start a fresh Ray instance by default in main.py and the readers"* | [`logs/05-…`](logs/05-ray-address-defaults-to-local.md) |
| 06 | [The A3 v2 host and R4](06-a3-v2-host-and-rehearsal.md) | **06** — not seam work; the Mac Studio's checkout and venv, and rehearsal R4 there | Opus 5.5, on the Mac Studio | ✍️ 2026-10-22 | ✅ 2026-10-22, reviewed | `319b14f` | [`logs/06-…`](logs/06-a3-v2-host-and-rehearsal.md) |
| 07 | [Launch A3 v2](07-launch-a3-v2.md) | **07** — not seam work; the A3 v2 launch on the Mac Studio | Opus 5.5, on the Mac Studio | ✍️ 2026-10-22 | ✅ 2026-10-22, launched and reviewed; the build runs | `a6902b1` | [`logs/07-…`](logs/07-launch-a3-v2.md) |
| 08 | [After the A3 v2 build](08-after-the-a3-v2-build.md) | **08** — the store's sidecar and fingerprint, the after-build checks, the readers, the depth census against the A3 baseline, the lock's release | Opus 5.5, on the Mac Studio | ✍️ 2026-10-25 | ✅ 2026-10-25, reviewed; closed on a §8 stop by the user's ruling | `9ef8a19` | [`logs/08-…`](logs/08-after-the-a3-v2-build.md) |
| 09 | [`analytic_G_w` outside its domain](09-analytic-g-w-outside-its-domain.md) | **09** — `NULL` outside $1+3w>0$ and on overflow; readers plot only sensible points; the `extract_Gk_data` CSV columns | Opus 5.5 | ✍️ 2026-10-25 | ✅ 2026-10-25, reviewed (orchestrator's baselines at `4a3e848` and re-run at `1c19998` equal the agent's; fingerprint `39809dca…` recomputed) | `1c19998` | [`logs/09-…`](logs/09-analytic-g-w-outside-its-domain.md) |
| 10 | [Re-read A3 v2](10-reread-a3-v2.md) | **10** — the fixed readers on A3 v2, on the Mac Studio | Opus 5.5, on the Mac Studio | ✍️ 2026-10-25 | ✅ 2026-10-25, reviewed on the Mac Studio by a remote orchestrator; check 9 (link form) failed and was corrected on committing, by the user's decision | `423aefd` | [`logs/10-…`](logs/10-reread-a3-v2.md) |
| 11 | [A3 v2's seam record](11-a3-v2-seam-record.md) | **11** — the policy summary block against the table; the clamp-gap census on all 9280 rows; the gap's effect against `analytic_rad` in the seam band | Sonnet, on the Mac Studio | ✍️ 2026-10-25 | ✅ 2026-10-25, reviewed on the Mac Studio by a remote orchestrator (7 / 7 checks), in parallel with `levin-phase-floor` 01; the table count re-checked from the laptop | records in the bookkeeping commit (it commits nothing on the Mac Studio) | [`logs/11-…`](logs/11-a3-v2-seam-record.md) |

`README.md` §3 groups B into four (B1, B2, B3, B4) where the orchestration prompt's §8 listed
three; §4 item 5 of that README is the argument for splitting the contract (B3) from the invariant
(B4), and both rows are carried here.

**This table is the status, not `README.md` §3.** That README's §3 rows and its "Status" blockquote
carry the annotations they were written with — A1 is still described there as *"written 2026-09-19,
not run"* — and they are the record of what was **asked**. They are not maintained per prompt; this
board is (campaign README §5 rule 4). Where the two disagree, this one is right.

---

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| 00 | **INPUT** | Read both Domènech papers from the committed LaTeX and say what the general-$b$ kernel is, which convention every symbol is in, where the branch cuts are, what the two papers disagree about, and what a correct implementation must reproduce. Lands no code. | 00 | ✅ **Done, 2026-09-19.** [`DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md). Found **two sign errors in the published review** — (4.10) `eq:Isimple` prints $\big(J_{b+1/2}\mathcal I_Y - Y_{b+1/2}\mathcal I_J\big)$ where its own (4.7) and (4.9) give the opposite order, and (4.12) `eq:Isimple2`'s $\cos$ term is signed against its own $\sin$ terms — resolved both of README §2 (i2)'s apparent inter-paper discrepancies ($I_{2020} = 2c^2I_{\rm rev}$; the asymmetric factor of 2 is $\Gamma[3]$ and is correct), confirmed §2 (i3)'s resonance structure, and **derived** $N(b) = -\frac{(3+2b)^2}{2(2+b)^2}$ rather than leaving it predicted. §11 was added afterwards from the arXiv version history: the review's (4.7) was corrected between v1 and v2 and **the correction was not propagated** to (4.10) or (4.12). Two defects in the document itself are open in §3 below, both found by A1. |
| A1 | **FACILITY** | The general-$b$ oracle in the tree beside `kohri_terada.py`: the **corrected** (4.10) with the $x\to\infty$ coefficients (3.3)/(3.4) substituted and the outer Bessels kept exact; the doubly asymptotic (4.12) with its $\cos$ sign flipped; a quadrature of the finite-$x$ (4.11); $A$, $B$, $C$ separately callable; and a head helper. Tied to the nine $b = 0.2$ fixture cases and bridged to Kohri & Terada at $b = 0$. | 01 | ✅ **Done, 2026-09-20.** `ComputeTargets/tests/domenech.py` (782 lines) with **22 test methods** in `test_domenech_oracle.py`, covering prompt §3's eight groups plus two acceptance tests. **$N(b)$ is now measured:** $-1.194214876033$ on all nine $b = 0.2$ cases, spread **5.285e-13** (4.4e-13 relative), worst deviation from the derived $-\frac{(3+2b)^2}{2(2+b)^2}$ **4.130e-13**, each inside a per-case bound built from the quadrature's declared error (1.7e-14 to 6.9e-12) and the pipeline's own (1.0e-12 to 1.1e-11); against $I_{\rm rev}$, $\lvert N+1\rvert \le$ **3.461e-13**. The $b = 0$ tie to `kohri_terada` holds at **$\le4.0\times10^{-15}$ except at $u = 0.01$, where eq. (22)'s own rounding floors it at 3.9e-10**. Recon §2.4's, §4.1's and §4.2's tables are reproduced to the digit. **The $y>1$ region is refused, not continued** (recon §6.2's rule is inferred, not read — recon §10 item 2); `I_quadrature` is defined there and ties to $\tfrac98$ eq. (22) at 2.18e-15 on `T-first`. All four of prompt §3's deliberate breakages were applied and caught by named tests (log, "The deliberate-breakage record"); breakage 4 exposed a missing anchor in the two Wronskian tests, which was added. `ComputeTargets` 530 → **552** (+22, exactly the methods added), `CosmologyModels` **39**, `LiouvilleGreen` **148** (skipped=1); no existing file in the diff. |
| A2 | **FACILITY** | Extend `docs/radiation-oracle/large_x.py` from the exact flavour to the realistic one, with and without `drop_first_WKB_sample`, at $x_{\rm resp}$ to $10^7$–$10^8$. The single measurement that separates the clamp term from the phase re-spline term. | 02 | ✅ **Done, 2026-09-20.** `docs/handover/realistic_large_x.py` (908 lines) and [`REALISTIC-LARGE-X.md`](../../docs/handover/REALISTIC-LARGE-X.md); **60 cells in 10,772 s**, no Ray, no datastore, checkpointed per cell. **The control reproduces KT §8 Table 8.1 on all sixteen rows and ten columns, digit for digit**, independently re-checked against a separately-taken `large_x.py` run. **The two terms are separated and the $2\times2$ is additive:** clamp term **3.91e-03 – 9.12e-01**, representation term **4.08e-05 – 2.68e-03**, ratio **11.6 – 1034**, interaction $\le$ **2.82e-05** of the clamp term and $\le$ **1.03e-02** of the representation term; every term exceeds its own error bar by $\ge$ **3.5e+03**. **Both of the prompt's $x$-scaling guesses are refuted by measurement:** the clamp term is $x$-independent (slopes −0.07/+0.03/+0.03) because the fixture pins the hand-over at $x_T = 19.1$, giving the campaign README's 0.44 rad held phase at every rung; and the representation term is *also* flat (−0.06/−0.15/−0.12) rather than growing like $h^4x/384$, which over-predicts by $10^5$ in trend — `TkSourceFunctions` no longer re-splines the growing phase, so `GkTk-remedial` prompt 10's fix is confirmed end-to-end in `total`. `drop_first_WKB_sample` proved **inert in the exact flavour** (bit-identical totals, Table 6), so the exact half uses a matched `WKB_region` truncation; the two clamp terms then agree to five significant figures. Gap opened: **1.00 fixture grid step = 1.00 source-grid step = 1.92× production's median, 1.05× its maximum**. Set-up cost is **flat** (0.02–0.10 s, ratio 1.1–2.0), refuting prompt §3 item 1; the **integral** is the binding cost (33–3239×), growing 1.7×/3.6×/**8.6×** per decade by shape, so `q-smooth` realistic stops at $x_{\rm resp} = 10^5$ — prompt §7's second stop condition met by measurement. Suites unchanged. Two issues opened in §3. **Note added 2026-09-22 by `prompts/run-registry` prompt 02: `realistic_large_x.py` predates the run registry by design and is deliberately not adopted into it.** It gates checkpoint reuse on a SHA-256 of its own source, so **editing it by one character discards all sixty cells** in `var/runs/realistic_large_x_cells.jsonl` and costs a three-hour recomputation; that hash is what proved, in four seconds, that the committed script produced the published numbers. Its value as a fixed artefact exceeds its value as a registry client. Anyone proposing to touch it should read `prompts/run-registry/IMPLEMENTATION_STATE.md` `[02-realistic-large-x-is-outside-the-registry]` first. |
| A3 | **MEASUREMENT** | Read-only census over stored `GkSourcePolicyData` rows: how many **source-grid intervals** `crossover_z` has on each side, against the stored `quality` band, plus the type/quality census and the `fail` rows. Needs a datastore. Answers README §7 **D5**. | 03 | ✅ **Done, 2026-10-25**, at `c8ca155` on the Mac Studio, read-only and Ray-free; the store byte-identical, fingerprint `0e32f24a…`. **D5's answer:** on the 72 `mixed` rows, `crossover_z` has 6 / 308 / 481 / 664 / 664 numeric and 1 / 82 / 82 / 82 / 82 WKB intervals (min / 5th / median / 95th / max), by node index. Only the `minimal` row (shard 2, serial 460) has fewer than two on a side (6 and 1). **On all 71 `mixed`/`complete` rows `crossover_z` is one node, $3.121867\times10^{15}$, super-horizon at every $k$**, and `primary_WKB_largest_z` is the grid top, so the overlap is 8.8–17.0 e-folds wide: the 82 is `CLEARANCE_GOOD` = 0.05 measured in intervals at the top of this grid (`[03-the-g-crossover-is-one-super-horizon-node-on-every-complete-row]`). The half-e-fold band of README §2 (q) carries both representations on all 72 rows, so the lever map is not falsified. 11's policy count is reproduced in every cell. **The §5.5 shape:** restricted to $10^5$–$10^7$/Mpc, `mixed` is 6.34 % against 13.42 %, the same per $k$ (9.2 against 8.86) over 145 response redshifts per $k$ against 66. The review stopped at check 5 because that is not one of §2.2's three differences. **The user ruled (2026-10-25)** that it is a fourth known one, recorded at `docs/source-remediation-verification.md:224-238` (`--zend 1e7`, 66 response redshifts), which §2.2 omitted. §5.5's 7 `fail` rows and their absence here are unexplained. Record: [`POLICY-GEOMETRY.md`](../../docs/handover/POLICY-GEOMETRY.md), [`docs/handover/a3-v2/policy-geometry/`](../../docs/handover/a3-v2/policy-geometry/). ⬜ *Before it ran:* **Written, not run; refreshed 2026-10-25.** Re-pointed from the A3 baseline store to A3 v2 (`0e32f24a…`) on the Mac Studio, read-only and Ray-free (`sqlite3` and `json` only, in the pattern of 11's `seam_census.py`), at `HEAD`: B1 changed no `GkSourcePolicyData` or `GkSource` file (`git diff 98e68d3 HEAD --stat`). Reconciled with 11, which already counted the policy table (363 / 71 + 1 / 725, no `fail`, no `incomplete`): A3 does not re-take that count but checks it, compares its shape with verification §5.5 (now restricted to $10^5$–$10^7$/Mpc as well, since the full-store shape has shifted), tabulates the one `minimal` row, and answers README §2 (q)'s $z_{\rm response}$-versus-$k$ question by a stated proxy, because there is no `incomplete` row to cluster. Opens all three README §2 (o)/(p) issues. Records under `var/handover-03/`, committed on the laptop. |
| A4 | **MEASUREMENT** | Whether the realistic flavour's growth of Levin cost in $x$ survives production's phases. A2's ladder (15 rungs over three shapes, `q-smooth` to $10^6$) at `HEAD` in four arms that differ in $G$'s phase alone: E (exact), S (`phase_spline`), P₀ (`PrimitivePhase`, keyword off), P (`PrimitivePhase` as production builds it since `levin-phase-floor` 05). S against P₀ isolates the `phase_spline` floor, P₀ against P the anchoring floor. Two readings fixed before the run; no threshold. | 04 | ✅ **Done, 2026-10-26**, on the Mac Studio at `28ebaf0`. Run 2 `done`, 60/60 cells. **Growth across the ladder** (top rung over 980), `together` / `T-first` / `q-smooth`: E 1.29 / 1.86 / 0.94; S 6.8 / 46.9 / 40.2; P₀ 8,935 / 2,356 / 619; **P 6.26 / 3.29 / 2.16** (regions 46→288, 34→112, 686→1,480). **Level at 980** over E: S 49–179×, P₀ and P 4.9–40×. P never reaches depth 20; S and P₀ do on every shape. **Neither reading cleanly**: P lies between E and S on every shape, close to S on `together`. The anchoring floor (P₀ against P, 287–1,427×) dominates what the `phase_spline` floor adds (S against P₀). The realistic $T$ was built on the fixture's numeric and WKB nodes without the one at $z_{\rm init}$ (off a node, as in production), and P's and P₀'s $\tau$ table on the `Case`'s $G$ grid ending exactly at $z_{\rm resp}$: the user's three answers. Records: [`GK-PHASE-COST-GROWTH.md`](../../docs/handover/GK-PHASE-COST-GROWTH.md), [`docs/handover/a4/`](../../docs/handover/a4/). *Before it ran:* **Rewritten 2026-10-26, not run**, on the user's decision: at `HEAD` every arm runs on one tree, so B1's seam change cannot enter the comparison; A2's recorded cells are context only; the fixture's $G$ is to be made production's in any case (B2), so no "material" threshold is needed. *Until then:* **Written 2026-09-21, not run; refreshed 2026-10-25.** Runs on the laptop in a worktree at `98e68d3`: `realistic_large_x.py` raises at `HEAD` since B1 (`[12-realistic-large-x-reads-the-retired-clamp-records]`), and A4 judges A2's pre-B1 numbers. It is now the only planned answer to `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`, since `levin-phase-floor` 02 was superseded and its N2 not tested. Every cell records `max_depth`, regions per group and phase-limited regions, as that issue's narrowings ask, beside the verdict and not in it; two reproduction cells measure the venv's drift since A2. The threshold for "material" is unchanged. |
| B1 | **REMEDY** | Remove the $T_k$ seam gap by one of README §7 **D1**'s three recorded constructions. Not a tuning decision: holding a phase constant across up to 0.44 rad is wrong under any objective. | 12 | ✅ **Done, 2026-10-25: the code `049c7c8`, R8 in B1's records commit.** **R8** (`handover-12-r8-reference-20261025T210551`, on the Mac Studio at `8a02f0c`) ended `done`, exit 0, in about 3.5 min. Its fingerprint **`1b332ffa…`** differs from R3's `39809dca…` in `QuadSource` only: each of its six rows gained 3 nodes (371, 371, 371, 428, 428, 478 against R4's 368, 368, 368, 425, 425, 475), with the values at R3's nodes bit-identical. All 864 `QuadSourceIntegral` rows carry `partition.handover`, and none a clamp key. The continuity residuals, recorded and not judged: at the switch node $|\Delta T_{\rm rel}|$ 1.7e-7–3.2e-7 and $|\Delta T'_{\rm rel}|$ 4.2e-6–5.7e-6, growing to 1.5e-5–1.6e-5 and 3.0e-5–3.1e-5 at the second overlap node. The six readers exit 0 on a byte-identical store; the lock was taken and released. **Check 3, on the user's ruling:** a `QuadSource`-only difference meets prompt §6.4 and §7.3, because `QuadSourceIntegral`'s `inventory_spec` records identity and tags only. The prompt and the orchestrator note expected both classes to differ, which was their misreading. The ruling opened `[12-the-fingerprint-cannot-see-a-quadsourceintegral-change]` (§3). **R8's fingerprint is the rehearsal reference from here on**, kept by its run directory on the Mac Studio; its store was retired on 2026-10-25 after the records commit (`docs/handover/b1/r8/out/retire_r8.txt`). On the `source-remediation` board B1 closed `[08-handover-clamp-error]` and `[12-handover-clamp-error-in-production]`, and narrowed `[05-numeric-region-is-now-the-accuracy-floor]` (its $T_k$ hand-over part) and `[06-source-spline-residual-vs-handover]`. Record: [`HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md) §5, [`docs/handover/b1/r8/`](../../docs/handover/b1/r8/). **The code** landed 2026-10-25 as `049c7c8`, rebased onto `handover-remedial` from `handover-12-b1` once `levin-phase-floor` 02 was superseded; its review passed all eight checks of `orchestrator/prompt-12.md` §A.3. `ComputeTargets/handover.py` holds `HANDOVER_OVERLAP_NODES = 2` and `handover_switch_node`; `TkSourceFunctions.crossover_z` is the switch node, `z_init` is new, `handover_continuity` records both representations at the switch and overlap nodes; `QuadSource` stores the overlap; `QuadSourceIntegral` has no clamp and checks every representation strictly, and its `partition` metadata carries `handover` instead of the clamp gaps. Tests (a)–(g) pass and both breakages are caught; `ComputeTargets` 737 → 742. On the exact fixture the continuity residuals are 3e-14 in $T$ and the LG truncation (≤ 6.5e-5) in $T'$; end to end, T-first at $x_{\rm resp} = 980$ is 6.0e-05 from the reference, against A2's 3.4e-04 closed and 3.6e-03 clamped ([`HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md)). ⬜ **Written 2026-10-25 as prompt 12**, on the user's decision **D1 = (b), the Liouville–Green initialisation kept at the extremum**. Writing it found that every A3 v2 `TkNumericIntegration` row already stores 118–126 numeric samples below $z_{\rm init}$; the gap is made by `TkSourceFunctions` and `QuadSource` discarding them (README §2 (a), corrected). So B1 changes consumers only: switch at the first node below $z_{\rm init}$, keep two numeric overlap nodes, remove the clamp, record continuity at the shared nodes. No producer, no schema. Rehearsal R8 must differ from R3 in `QuadSource` and `QuadSourceIntegral` only. |
| B2 | **MEASUREMENT** | Re-run A2 at the same configurations with the gap gone and attribute what is left, by term. | 13 | ✅ **Done, 2026-10-27**, on the laptop at `28ade78`, run `handover-13-residue-20261027T110832` (208/208 `ok`, 10 min). **Additive at all 16 rungs** by the rule fixed in `terms.md` before the run. **`together` 980's $+3.623\times10^{-3}$ is 93% the source spline** ($A_f = B_f = +3.375\times10^{-3}$), 3.8% `Tnum`, 3.1% `TLG`. `f` dominates `together` (0.88–1.02 of $D$) and `T-first` (1.22–1.26, offset by the $T$ terms); on `q-smooth` it is absent and `Tnum` and `TLG` largely cancel. `Trep` $\le9.2\times10^{-11}$, `G` $\le1.4\times10^{-8}$. No term is monotone in $x_{\rm resp}$. The `TLG` term interacts with `G` and with `Tnum` through the Levin subdivision (`[13-the-tlg-term-depends-on-the-levin-subdivision]`). Controls: E reproduces A2's exact column at every rung; $N_{E'}-N_E\le2.7\times10^{-10}$; no stationary point. Record: [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md), [`docs/handover/b2/`](../../docs/handover/b2/). *Part A:* 🟡 **Part A landed 2026-10-27; Part B not started.** Part A (prompt 13 §1): `Case(exact=False)` is production's construction in $G$ (`_build_phase`), $T$ (no keyword, table `cs_tau` covering $z_{\rm init}$ off a node) and the seam; the two A4 fixture defects are fixed in the fixtures; the four clamp comments are corrected; tests (a)–(c) added and their breakages caught; two existing tests amended on the user's ruling (the realistic oracle's exact comparator now shares the realistic partition; the skipped-switch-node test drops one sample, not five). No issue moves until the records commit ([log](logs/13-score-the-unmasked-residue.md)). *Before that:* ✍️ **Written 2026-10-27, not run.** B1 and A2 have landed, so README §4 item 2's block is lifted. Two parts, two commits, on the laptop in a worktree: Part A, the fixtures; Part B, a registered run of 208 cells (16 rungs × E, E′, R and five add-one and five remove-one hybrids) and `docs/handover/SEAM-RESIDUE.md`. *Until then:* **Grouping only.** Blocked on B1 and A2 by README §4 item 2's masking argument. |
| B2a | **INSTRUMENT + MEASUREMENT** | Make the realistic fixture's $T$ self-consistent, as production's is, and re-take B2's attribution on it, so that the Liouville–Green truncation E1 and E2 trade against the source spline is production's, not the fixture's mismatch. | 14 | ⛔ **Superseded 2026-12-17 by prompt 25**, on the user's word; its records are committed. *Before that:* ⏸ **Paused 2026-12-14 at its Part A stop**, uncommitted in `../SecondaryGWKit-handover-14` (branch `handover-14-b2a`). Part A built the realistic $T$ with production's `TkWKBIntegration`; its three new tests passed and its three breakages were caught, but `test_realistic_fixtures` failed at `b=0.2 q-smooth x_resp=100` (Levin part 9.0e-4 against 5e-4). The cause, measured: `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`. The user's ruling: no test is treated differently; production's phase is repaired first, and Part A resumes on top of the repair unchanged. ✍️ **Refreshed 2026-12-13.** For dispatch at 09's code: B2-AT-HEAD's findings in its §0 (at 07c's driver the mismatch moves $N$ by $4.5\times10^{-8}$, but the `G±q±r` declared errors are $10^3$ too small); controls against B2-AT-HEAD's cells and B2's `R` re-run at 980 and $10^8$; the run re-estimated at about 1–1.5 h; Filon references for the new `R` at 980 and $10^8$, expected honest (its §2.6). *As first written:* **Written 2026-10-29, not run.** Added after B2, not in the original plan. |
| 15 | **MEASUREMENT** | `[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]`'s rows: list the seam-band rows far from `analytic_rad` at A3 v2's code and at today's (08's census, which re-evaluated all 9280 rows at both `rtol`s), and classify each as near a zero of the oracle (N), a deviation beyond the seam's and the oracle's known errors (D), or unresolved (U), against bounds fixed before the listing. Read-only, Ray-free, on the Mac Studio. Its answer is the evidence for whether the next production build goes in before E1. | 15 | ✅ **Done, 2026-12-13**, at `c9a59b06` on the Mac Studio, read-only and Ray-free; A3 v2, its sidecar, the census's run directory and Part D's index byte-identical before and after (160 files). The join holds on all 9280 rows at both `rtol`s, every stored `total` in the census's checkpoint bit-equal to A3 v2's. Bounds fixed in `rules.md` before any listing: $\tau = 10\max(\tau_{\rm seam}, \tau_{\rm oracle})$, $\tau_{\rm seam} = 3.22\times10^{-3}$; below $10^{10}$ no decade has 20 rows without a Levin sub-interval, so $\tau$ there is 7.9–9.6, read off the rows it judges, and an N says little. **824 rows listed**; N/D/U at A **677/116/31**, at H7 **748/41/35**, H8 as H7; over the whole seam band D is **172 at A, 42 at H7**. **The 96.9 row** (`0-33627`) is D at A and N at H7 ($\rho$ 0.072, $\sigma$ 3.2e-5); **the 20.5 row** (`1-10932`) is N at both ($\rho_{H7}$ 8.9e-3). Seam-band median $\rho$ 5.3e-4 → **1.0e-5**. **The 42 D rows at H7** lie at $z$ 1.1e10–1.1e11, 41 with $k = r \in \{9.56\times10^7, 3\times10^8\}$ and small $q$; their `total`s are converged and unmoved from `1e-7` to `1e-8`, and on every one the oracle reports itself unconverged, its `abserr` 0.06–342× $|{\tt analytic\_rad}|$, covering $\delta$ on 40. 3165 of 6080 seam-band rows move from A to H7 beyond their declared errors (A3 v2 predates B1). Records: [`SEAM-BAND-ROWS.md`](../../docs/handover/SEAM-BAND-ROWS.md), [`docs/handover/a3-v2/seam-rows/`](../../docs/handover/a3-v2/seam-rows/). |
| 16 | **MEASUREMENT** | Measure the two repairs of `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` before one is chosen: $L_x$, first-order Liouville–Green in $x$ written in $z$ ($\omega_z^2 = Q_z - \tfrac12\{x, z\}$), and $K$, the exact non-oscillatory phase of Kummer's equation, started deep and integrated back through the hand-over window. Against `mpmath` Bessel-modulus references at $w = 1/3, 2/9, 1/5, 1/9$, for $T$ and $G$, with production's $L_z$ as the control. Readings: error against $x$ down to $x = 1$, $K$'s admixture, floor and steps per cycle, cost against the present quadrature, and what each repair needs from the real backgrounds. Readings fixed in `terms.md` before any $K$ run. | 16 | ✅ **Done, 2026-12-14**, on the laptop at `fdf0cb70` with its §6 from `812c9695`; Ray-free, no store, no production change. **The control** reproduces `[14-…]`'s $c_2$ to $3\times10^{-6}$ relative at $w$ = 2/9, 1/5, 1/9, in $T$ and in $G$. **$L_x$** removes it: $|c_2| \le 1.1\times10^{-7}$, slope −4.00; at $x = 19$ its $T$ phase error from $10^3$ is $-7.3\times10^{-5}$ to $-1.4\times10^{-4}$ rad, against $L_z$'s $+2.7$ to $+7.9\times10^{-3}$. **$K$** from $x_{\rm prod}$, $10^6$ or $L_x$'s data at $10^3$: $|e_\omega| \le 1.8\times10^{-12}$ and $|E| \le 8.9\times10^{-13}$ rad in the window. It keeps a start error as a $2\theta$ admixture (equal to $\delta_s$ to $2\times10^{-4}$), and its step count explodes in some cells (0.52–1.66 M steps at 1e-11; mechanism not established). **$K_c$** is at rounding in the window; it fails on $T$ below $x = 9.415$, where its condition number reaches $10^{13}$–$10^{16}$, and solves $G$ to $x = 1$. **Cost** against the residual table: $L_x$ 1.06–2.0×; $K$ from $x_{\rm prod}$ 3.4–11.7×; $K_c$ 0.08–0.19× ($G$) and 7.3–13.2× ($T$). $L_x$'s `dlnM_dz` needs $w'''$, which no model supplies. **On LambdaCDM** the $x^{-2}$ term is second order in the window ($\{1/s, s\} = 0$) and acts near $x_{\rm prod}$ ($\le 8.7\times10^{-8}$ rad); QCD not run. **`terms.md`**, as the readings came out: 1 holds in 52/80 cells, 2 in 7/32 families, 3 only literally (14 cells), 4 everywhere (not written blind), 5 in 8/8, 6 in 16/16. Review 7/8: check 6 failed on §3's $K_c$ cost table, a copy of $K$'s rows, replaced from `out/s06_tables.md` on committing by the user's ruling. Records: [`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md), [`docs/handover/exact-phase/`](../../docs/handover/exact-phase/). *Before it ran:* ✍️ **Written 2026-12-14, not run. Amended the same day, after dispatch** (its §6): a fourth arm, $K_c$, the exact phase by Chebyshev collocation on adaptive intervals with no boundary condition, as a Levin solve selects its smooth solution, with its conditioning floor measured. |
| 17 | **MEASUREMENT** | Before the production repair by $K_c$, and before any decision on the hand-over window, measure the collocation phase's domain. **Part 1**, on prompt 16's constant-$w$ stand-ins against `mpmath`: the error at the domain top as the top falls from 25 to 2 and the top interval's $2\omega L$ runs from 10 to 1000, for $T$ and $G$; whether prompt 16's $T$ floor at 9.415 belongs to its domain (an interval to $x = 1$, through $T$'s turning point) or to the method; the error at production's hand-over, $x_T \approx 11.6$–18. **Part 2**, on production's LambdaCDM and QCD backgrounds built Ray-free, at production's $k$, from $z = 0.1$ to $z_{e3}$ and $z_{e2}$, split at the cosmology's break points. It reads the hand-over facts, the self-convergence of $\alpha$, `dlnM_dz` and $R$ in radians, an independent $L_x$ check on LambdaCDM, the repair's size against today's $\rho$ and $M$, $\alpha$'s jumps at break points, an a-priori phase budget, and the cost. Readings are fixed in `terms.md` before any run. | 17 | ✅ **Done, 2026-12-14**, on the laptop at `33ec748a`, Ray-free, no store, no production change. **The control** reproduces prompt 16's $K_c$ cell (146/146 lines). **Part 1** (2240 cells): at degree 24 the floor is $x_{\rm top} = 2$, the bottom of the list, in both sectors at every $w$ once the top interval's $2\omega L \ge 30$ (4 for $T$ at 1e-11 at five ($w$, $2\omega L$) pairs with $2\omega L \ge 300$); at $2\omega L = 10$ the top interval is accepted in 1 of 224 cells. No top interval holds a turning point. At production's $T$ and $G$ hand-over, $2\omega L \ge 30$: $e_\alpha \le 1.4\times10^{-13}$, `dlnM_dz` $\le 2.3\times10^{-12}$, phase at $x_{\rm prod}$ $\le 7\times10^{-14}$ rad. Degree 32 is worse conditioned and needs $2\omega L \ge 100$. **Part 2** (production's 50 $k$; LambdaCDM on 1778 nodes, QCD on `main.py`'s 2034; $T$'s stop from `numeric_with_phase_cut` run offline, at $x_T \approx 15.5$–15.7): **LambdaCDM** solves all 800 cells, self-converged to $10^{-15}$ rad at $z = 0.1$, $\alpha$ within $1.5\times10^{-12}$ of $L_x$; its $T$ repair is $+1.34\times10^{-4}$ rad at every $k$, `[00-tk-lg-truncation-floor]`'s $0.5/x_T^3$, and $G$'s $\le 1.3\times10^{-8}$. **QCD**: 260 of 800 solves have intervals not accepted (the stop's interval at 7–10 of 50 $k$ in $T$); where solved, $T$'s repair is $3\times10^{-6}$–$3\times10^{-3}$ rad and $G$'s $2\times10^{-6}$–$1.35\times10^{-3}$; self-convergence reaches $1.9\times10^{-5}$ rad, also in cells with no failed interval, and the a-priori phase budget does not bound it. $\alpha$ jumps by $-1.97\times10^{-3}$ at $z = 4.25\times10^7$, where $H$ itself jumps by 0.197%; 535 of 880 jumps exceed the band. **Cost** 0.04–0.09× the residual table. **`terms.md`**, as the readings came out: 1 holds at $2\omega L \ge 30$ (degree 24); 2 holds, $\Lambda^* = 30$; 3 holds on LambdaCDM, not on QCD (26–40 of 50 $k$); 4 does not hold; 5: material on LambdaCDM $T$ and on QCD in both sectors, negligible on LambdaCDM $G$. Records: [`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md), [`docs/handover/collocation-domain/`](../../docs/handover/collocation-domain/). **Addendum 1 (2026-12-14, after the review, on the user's request):** the solve started at $e^3$–$e^7$ ([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md) §10). QCD failures fall from 18 ($T$) and 10 ($G$) of 50 $k$ at $e^3$ to 2 and 1 at $e^5$ and 1 and 1 at $e^7$, and never vanish; accepted solves disagree by up to $3.5\times10^{-4}$ rad where the condition number reaches $10^8$–$10^{10}$. With a 100-rad top-segment threshold at $e^5$, 5 ($T$) and 4 ($G$) $k$ are set aside and the rest solve at every setting to $1.7\times10^{-11}$ rad. Not fixed in advance. *Before it ran:* ✍️ **Written 2026-12-14.** |
| 18 | **MEASUREMENT** | Before choosing between moving the hand-over and keeping it, measure a hybrid that keeps it: $K_c$ from a junction $z_j$ (nominally $z_{e5}$; a 150-rad per-$k$ rule moves it below a break point that falls close below) down to $z = 0.1$, and above $z_j$ prompt 16's $K$ integrated upward from $K_c$'s $(y, p)$ to $z_{e2}$, crossing break points with $\alpha$ and $\alpha'$ continuous. **Part 1**, on the constant-$w$ stand-ins: the error at production's $T$ and $G$ hand-over against junction depth, the admixture against the junction error, and $K$'s cost. **Part 2**, on LambdaCDM and QCD at production's 50 $k$, junctions $e^4$–$e^6$: whether every $k$ solves, self-convergence of $R$ to $z = 0.1$, checks against prompt 17's clean $K_c$ and against production's own numerical $T$ from the stop to $z_{e6}$, the admixture above the junction and above each break point crossed, the repair's size and cost. Readings fixed in `terms.md` before any run. | 18 | ✅ **Done, 2026-12-14**, on the laptop at `adbe0322`, Ray-free, no store, no production change; 24 min of wall time in 8 parallel shards. **The copies** of 16's and 17's scripts are byte-identical; **the controls** reproduce 16's $K$ cell (8/8 lines) and 17's QCD $e^5$ cell (6/6). **Part 1** (stand-ins, $x_j = x(e^4), x(e^5), x(e^6), 10^3$): at production's $T$ and $G$ hand-over the worst error is $1.95\times10^{-2}$ of the band $B$, set by $K$'s tolerance ($|e_\alpha| \approx 2\times10^{-14}$ at 1e-11), independent of $x_j$; phase $\le 5.5\times10^{-13}$ rad; $K_c$'s junction error $\le 1.6\times10^{-15}$, $K$'s $2\theta$ admixture $\le 6.0\times10^{-13}$. **Part 2** (600 cells, 50 $k$ × two sectors × two models × $n$ = 4, 5, 6, eight settings): every $K_c$ interval accepted and every $K$ run complete; the stricter test holds at $n$ = 5 and 6, fails in one QCD cell per sector at $n = 4$. The 150-rad rule moves 6 ($T$) and 5 ($G$) QCD $k$ at $n = 5$ (5 and 4 at 100 rad), none on LambdaCDM. Self-convergence of $R$ at $z = 0.1$ $\le 1.3\times10^{-12}$ (LambdaCDM) and $8.5\times10^{-11}$ rad (QCD); across $n$ $4\times10^{-14}$ and $2.1\times10^{-4}$ ($T$). **Against production's numerical $T$ and $G$**, stop to $z_{e6}$, bar 10× their measured own error ($\le 3.9\times10^{-8}$, $2.8\times10^{-7}$): LambdaCDM 50/50, worst 1.03× own error; QCD 37/50 ($T$) and 36/50 ($G$), failing exactly where $z = 8.64\times10^{11}$ is in the window, at $1.7$–$4.1\times10^{-4}$ ($T$), because the prompt's same-state restart makes $\alpha$ jump with $\alpha_{\rm lead}$; a continuous restart (variant c) leaves $6.9\times10^{-5}$, $\tfrac12\Delta H/H$. Production's present representation: $1.41\times10^{-4}$ / $2.6\times10^{-7}$ (LambdaCDM $T$/$G$), $4.96\times10^{-3}$ / $1.69\times10^{-3}$ (QCD). **Cost:** no step explosion (1e-11 steps 1.4–3.4× those at 1e-10); hybrid/clean $K_c$ from $z_{e3}$ ×14–67 median wall ($T$), hybrid/residual table ×1.0–3.5 ($T$), ×0.11–2.1 ($G$). **`terms.md`**, as the readings came out: 1 holds; 2 holds in Part 1, in Part 2 on LambdaCDM and in 304/400 ($T$) and 364/400 ($G$) on QCD; 3, 4 and 7 hold; 5 holds on LambdaCDM, partly on QCD; 6 holds on LambdaCDM, 37/50 and 36/50 on QCD; 8 material except LambdaCDM $G$. Records: [`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md), [`docs/handover/hybrid-phase/`](../../docs/handover/hybrid-phase/). *Before it ran:* ✍️ **Written 2026-12-14.** |
| 19 | **MEASUREMENT** | Before choosing between option (d) and the hand-over at $e^5$ with (b)+(c), measure what the hybrid does at a declared break point in $K$'s band. **Part 1**, QCD, both sectors, $n$ = 4–6, every $k$ with a declared point between the numerical stop and the junction: R1 (carry $\alpha$ continuously, re-match $B$ and $\delta\theta$ by production's formula), R2 (re-select the non-oscillatory $\alpha$ above the point by $K_c$ up to $z_{e2}$, re-match), R3 (numerical solution carried below the point for that $k$; its phase per source-grid interval); against the numerical $T$ and $G$ at 10× their own error, with the re-matched constants, the $2\theta$ ripple and the cost. **Part 2**: R1's ripple as `AdaptiveLevin` sees it, on a model integral against dense quadrature. **Part 3**: option (d) whole, re-matched at every declared point, LambdaCDM and QCD, all 50 $k$, $n$ = 4–6: the numerical check, the across-depth difference, the repair's size and cost. **Part 4**, the other side: the off-node error production's consumer splines would hand on with the hand-over at $e^5$ (numerical $T$, $dT/dz$ and $G$ splined as `TkSourceFunctions` and `GkSourcePolicyData` spline them), against option (d)'s smooth parts splined the same way, against the same tight-tolerance reference; and the numerical-side cost. The document opens with direct answers to eight stated questions and a side-by-side table of the two designs. Controls: 18's two cells, and a null declared point on a stand-in. Break points only from `_cosmology_break_points`, passed as a list. Readings fixed in `terms.md` before any run. | 19 | ✅ **Done, 2026-12-15** (run 2026-12-14), on the laptop at `0e3d296f`, Ray-free, no store, no production change; the runs of record took about 37 min in at most 8 processes. **The copies** of 18's scripts are byte-identical (14 files). **The controls:** C1 and C2 reproduce 18's cells (37/37 lines each); C3, a null declared point on the stand-in, agrees within $B$ in 24/24 and leaves $B$ and $\delta$ unchanged to $10^{-13}$; LambdaCDM's 300 Part 3 cells reproduce 18's lines. **Part 1** (163 QCD cells, $n$ = 4–6, bar 10× the numerical error): R1 82/82 ($T$) and 81/81 ($G$), worst 1.3×; R2 33/82 and 54/81, available in 12/163, and at 423× at $T$, $k = 2.5478\times10^8$ where readable; R3 80/82 and 80/81, undefined in 3. The re-match moves $B$ by $\sqrt{H_-/H_+}$ to $2.4\times10^{-9}$, and the worst error falls from $6.895\times10^{-5}$ to $2.78\times10^{-7}$. **Part 2:** `AdaptiveLevin` within tolerance in every integral (R1 worst $2.3\times10^{-9}$); work within 2× of a window below the point in 102/163, up to 78.9×. **Part 3** (600 cells, two settings): 50/50 everywhere, worst 1.3 ($T$) and 1.03 ($G$); on QCD $R$ differs across $n$ by $2.16\times10^{-4}$ ($T$) and $6.89\times10^{-5}$ ($G$), at the 7 and 11 $k$ whose point changes side; repair material in 648/648 ($T$) and 645/648 ($G$) QCD readings. **Part 4**, worst off-node error over the envelope in the band, (d) / hand-over at $e^5$ / today's hand-over: LambdaCDM $T$ $1.2\times10^{-7}$ / 0.171 / $4.6\times10^{-5}$, $G$ $1.1\times10^{-7}$ / 1.83 / $5.6\times10^{-2}$; QCD $T$ $1.46\times10^{-4}$ / 0.162 / $6.7\times10^{-5}$, $dT/dz$ $2.40\times10^{-4}$ / 0.136 / $4.5\times10^{-5}$, $G$ $1.41\times10^{-4}$ / 1.82 / $5.2\times10^{-2}$; the $e^5$ hand-over costs +76–186 $T$ samples and +43–100 $G$ solves per $k$. **`terms.md`**, as the readings came out: 1 R1 yes, R2 no, R3 in 160/163; 2 no (12/163); 3 accuracy yes, work no; 4 no; 5 yes; 6 up to 1.60 ($T$) and 4.12 ($G$) rad per interval; 7, 8 and 9 yes. Records: [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md), [`docs/handover/hybrid-breakpoints/`](../../docs/handover/hybrid-breakpoints/). *Before it ran:* ✍️ **Written 2026-12-14.** |
| 20 | **FACILITY** | The phase repair's library (design §2, P1): `Collocation/`, with `chebyshev.py` (the four Chebyshev functions moved from `AdaptiveLevin`, which binds its old names to them), `kummer_collocation.py` ($K_c$) and `kummer_ivp.py` ($K$), against a problem given as five callables on $t$, with break points as a list and the standoff a parameter. A failed solve raises `KummerSolveError` (P3). `AdaptiveLevin` stays bit-identical, by a before-and-after record of at least 20 calls, and loses its import of `utilities`. Equivalence with prompt 19's harness: $K_c$ bit for bit with the harness's matrix substituted, $K$ bit for bit with `run_K`'s continuous restart. The record opens with direct answers to seven questions. | 20 | ✅ **Done, 2026-12-15**, on the laptop at `d867763e`, Ray-free, no store. **Q1** Levin bit-identical: 23 of 23 calls in every `float.hex` (plain 4, knots 2, stationary 9, Clenshaw–Curtis 18, double-double 18), `levin_before.json` = `levin_after.json` (`5040bdb8…`); `AdaptiveLevin/tests` 163 → 170, the new tests only. **Q2** yes and yes: `Collocation` imports the standard library, `numpy` and `scipy`; `AdaptiveLevin`'s one project import is `Collocation.chebyshev`, its three lazy imports at their named sites. **Q3** $K_c$ against the harness on the stand-ins: at most $\lvert\Delta y\rvert = 1.9\times10^{-15}$, $\lvert\Delta R\rvert = 9.9\times10^{-16}$ rad (32 runs: $T$, $G$, four $w$, degrees 24 and 32); with the harness's operators substituted, bit for bit in 32 of 32; $\max\lvert D_{\rm package}-D_{\rm Trefethen}\rvert = 8.53\times10^{-13}$ (24), $5.91\times10^{-12}$ (32). **Q4** $K$ bit for bit against `run_K(restart="continuous")`: 1,328 of 1,328 states, counters equal. **Q5** at the reference setting, against prompt 16's 40-digit reference: $K_c$ $y$ $4.7\times10^{-15}$, $R$ $2.5\times10^{-15}$ rad; $K$ $y$ $1.31\times10^{-13}$, $R$ $9.2\times10^{-14}$ rad; thresholds at least 11× `scipy.special`'s own error. **Q6** a null point costs nothing: $K_c$ with and without it within $9.9\times10^{-15}$; $\alpha$'s jump across $K$'s restart $\le 2.2\times10^{-16}$; $K$'s states above it move by $\approx 2\sigma m$ (`[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]`). **Q7** yes, yes, yes: max depth, the stricter test and $K$'s step cap each raise `KummerSolveError` by name. Four issues opened. **Prompt 21 inherits:** the Chebyshev `lru_cache`s (32 entries) shared between Levin and the solvers in one process, which can cost time and never a value (`issues.md` item 7); C3's 1.6–1.8e-12 is $\alpha$'s own change over $2\sigma$, not a disagreement between solves (item 1). Records: [`COLLOCATION-PACKAGE.md`](../../docs/handover/COLLOCATION-PACKAGE.md), [`docs/handover/collocation-package/`](../../docs/handover/collocation-package/). *Before it ran:* ✍️ **Written 2026-12-15.** |
| 21 | **FACILITY** | The phase repair's adapter (design §2, P2–P4; §3's first item): `ComputeTargets/exact_phase.py`. `SectorProblem` forms $\alpha_{\rm lead}$, $(\ln\alpha_{\rm lead})'$, $Q_t - \alpha_{\rm lead}^2$, the starting guess and $a_t$ from production's split of $Q_z$, operation for operation as prompt 19's harness. The domain is $z = 0.1$ to $z_{e2}$; the junction $z_{e5}$, moved below a declared point within 150 rad; break points from `_cosmology_break_points` only. $K$ is integrated once per (model, $k$, sector) over a fixed stop set (the grid in its band, the junction, $z_{e2}$, each point $\pm\sigma$ and $\pm 2\sigma$), and read between stops by a short integration that never joins the set. `cached_exact_phase` keyed as `cached_phase_residual`, with its guard and a measured cap; `KummerSolveError` propagates with a note, and nothing failed is cached. Acceptance: a decomposition bit for bit against the live harness on a stated sample (C1, C2, their $G$ and LambdaCDM analogues, a moved junction per sector), and all 200 Part 3 cells at $n = 5$ within $10^{-9}$ in $\alpha$, $p$, $R$ and $d\ln M/dz$, the bars fixed in `rules.md` before the run. The record opens with direct answers to eight questions. | 21 | ✅ **Done, 2026-12-15**, on the laptop at `ded999fe9`, Ray-free, no store. **Q1** yes: with the harness's operators and stops, 10 of 10 sampled cells and 768 of 768 reading fields bit for bit against the live harness, which equals prompt 19's JSON; four are moved junctions ($T$ and $G$ at $k = 3.6405\times10^6$ and $3\times10^8$). **Q2** within every bar, 1,832 of 1,832 readings over 200 cells: worst $\alpha$ $8.0\times10^{-12}$, $p$ $1.25\times10^{-10}$, $R$ $4.2\times10^{-12}$ rad, scaled $d\ln M/dz$ $6.2\times10^{-11}$, all on QCD $G$; the $p$ worst ($k = 3.6957\times10^5$, `bp1`) is where prompt 19's own two settings differ by $1.8\times10^{-10}$. **Q3** yes: 200 of 200 junctions bit for bit (11 moved), segment lists and interval lists identical, 2,011 intervals and 2,218 attempts. **Q4** yes: 200 of 200 solve with every interval accepted and the stricter test holding, as prompt 19's. **Q5** no dependence on order or cache. **Q6** 4.1× the residual table over the 200 cells (96.4 s against 23.5 s); median wall ratios 2.86, 0.57, 3.04, 1.76 against prompt 19's 1.54, 0.154, 1.63, 1.08, from the stop set (`[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]`); one short integration 0.16–14.6 ms; 0.226 MB a cache entry, cap 256. **Q7** yes for `MAX_DEPTH`, `STRICT_TEST`, `RADAU_FAILED` and `STEP_CAP`. **Q8** no: no bar reaches $10^{-12}$. `ComputeTargets/tests` 795 → 821. **Prompt 22 inherits:** `cached_exact_phase(model, k_exit, sector, z_grid, store_id)` and `read`/`read_t`, `exact_phase_settings()` for its key, and the stop-set cost question. Records: [`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md), [`docs/handover/exact-phase-adapter/`](../../docs/handover/exact-phase-adapter/). *Before it ran:* ✍️ **Written 2026-12-15.** |
| 22 | **FACILITY** | The phase repair's $T$ (design §1.2–§1.3, §3, §5–§6): production's transfer function on the exact phase, producer, storage and consumers together. `TkWKBIntegration` calls `cached_exact_phase` in its Ray task; piece 0 is matched at $z_{\rm init}$ by production's formula with the exact $\omega$ and $d\ln\omega/dz$, and each declared point below it starts a re-matched piece (`bp_rep.Rep`'s construction). $\varphi = c_j + \delta_j - R_{a_j} + R(z)$ with $c_j$ reduced exactly, never a float difference of two numbers of size $k\,x$. Storage: `TkWKBPiece`, $M$, $d\ln M/dz$ and exact $\omega$ per sample, the adapter's settings in the key, `FINGERPRINT_FORMAT` 7. Consumers: `TkSourceFunctions` with splines split per piece through a segmented `PrimitivePhase` (one segment bit-identical to today's), and declared points as `build_partition` edges for $T$. Whether the source grid's straddling pair can end a piece in place of side samples at $u\pm2\sigma$ is measured first, in the harness, by a rule fixed in advance. Acceptance: all 100 Part 4 $T$ cells reproduced within $10^{-9}$ of the envelope (rows and consumer), $T$ continuous at every re-match, $c_2$ gone at constant $w$, $G$ identical in `float.hex`. No rehearsal pair: design §4 gives the certificate to prompt 24. The record opens with direct answers to ten questions. | 22 | ✅ **Done, 2026-12-15**, on the laptop at `261f53eb0`, Ray-free, no store beyond `StoreFixtures`. **Q1** yes: stored rows against `Rep` within $8.2\times10^{-14}$ (LambdaCDM) and $7.6\times10^{-13}$ (QCD) of the envelope on 100 of 100 cells; pieces, anchors and counts equal. **Q2** yes: the consumer against `consumer_d` within $1.6\times10^{-13}$ and $9.2\times10^{-13}$; against the tight reference $T$ $1.169\times10^{-7}$ / $1.457\times10^{-4}$ and $dT/dz$ $5.94\times10^{-8}$ / $2.394\times10^{-4}$ (Part 4's $6.02\times10^{-8}$ / $2.40\times10^{-4}$). **Q3** yes: 101 QCD re-matches, $T$ continuous to $3.7\times10^{-16}$, $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$ at the discontinuity. **Q4** no: the straddling pair leaves 3 points unrepresented (QCD $k$ index 37); side samples kept. **Q5** yes: $\lvert c_2\rvert \le 8.9\times10^{-8}$ (`omega`) and $4.9\times10^{-9}$ (`dlnM_dz`) at four $w$, after the user's option (b). **Q6** no: 147,091 of 147,091 $G$ values identical. **Q7–Q9** yes, each test seen to fail on its mutation; `FINGERPRINT_FORMAT` 6 → 7. **Q10** 0.211 s against 0.105 s (LambdaCDM), 2.04 s against 1.16 s (QCD); the sparse stop set 6.7× and 10.3× more, changing no $T$ beyond $7.3\times10^{-13}$. `ComputeTargets/tests` 821 → 837, `ObjectFactories/tests` 285 → 286. Records: [`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md), [`docs/handover/t-exact-phase/`](../../docs/handover/t-exact-phase/). *Before it ran:* ✍️ **Written 2026-12-15.** |
| 23 | **FACILITY** | The phase repair's $G$ (design §1.2–§1.3, §3, §5–§6), and the end of $\rho$: production's Green's function on the exact phase, producer, storage and consumer together, as prompt 22 did for $T$. Seeded objects are reproduced against prompt 19's Part 3 and pure-WKB objects and the consumer against its Part 4; the end arrangement in $z_s$ is measured before any production change. `cached_phase_residual`, `phase_residual.py` and `WKB_phase_function` go; the source grid's integrand stays bit for bit; one solver label for the exact phase; both amplitudes splined as their logarithms, the user's decision. The record opens with direct answers to twelve questions. | 23 | ✅ **Done, 2026-12-16**, on the laptop at `8492f61b0`, Ray-free, no store beyond `StoreFixtures`. **Q1** yes: stored rows against `Rep` within $8.09\times10^{-15}$ (seeded, 100 cells) and $3.11\times10^{-13}$ (pure WKB, 12 cells) of the envelope; pieces and anchors equal. **Q2** yes: the consumer against Part 4's, changed to $\ln A$, within $3.26\times10^{-13}$; against the tight reference $7.19\times10^{-10}$ (LambdaCDM; Part 4 $1.12\times10^{-7}$) and $1.423\times10^{-4}$ (QCD; $1.41\times10^{-4}$). **Q3** yes: 479 re-matches, $G$ continuous to $4.7\times10^{-16}$, $-2.370\times10^{-9}$ in all 225 at the discontinuity. **Q4** unsplit, by the rule fixed in advance: $1.42\times10^{-4}$ unsplit and side, $2.70\times10^{-4}$ pair; near a point $6.17\times10^{-6}$ against $1.54\times10^{-5}$ (per cell, side is better in 18 of 21: `[23-q4s-rule-…]`). **Q5** yes: $\lvert c_2\rvert \le 6.2\times10^{-10}$ (phase rate) and $1.7\times10^{-10}$ ($\omega$). **Q6** no: 94,314 $T$ values and 160 pieces identical, only the labels differing; only $M$ moves; source grids identical. **Q7–Q9** yes, each test seen to fail on its mutation; `FINGERPRINT_FORMAT` 7 → 8. **Q10** a cached object 0.067 s against 0.045 s (LambdaCDM), 0.194 against 0.154 (QCD); the first of a $k$ up to 3.6 s at $k = 3\times10^8$. **Q11** yes: `phase_residual.py` and `WKB_phase_function` deleted, one label `exact-phase-stepping0`. **Q12** $G$ LambdaCDM $1.12\times10^{-7} \to 7.19\times10^{-10}$, QCD $1.407 \to 1.423\times10^{-4}$; $T$ LambdaCDM $1.169\times10^{-7} \to 1.45\times10^{-9}$, $dT/dz$ $5.94\times10^{-8} \to 1.80\times10^{-9}$, QCD $1.457 \to 1.391\times10^{-4}$ and $2.394 \to 2.342\times10^{-4}$; $M$'s spline set LambdaCDM's $T$ figure. `ComputeTargets/tests` 837 → 833, `ObjectFactories/tests` 286 → 295, `tools/tests` 64 → 65. **Prompt 24 inherits** record §7: the moved classes, the label and `FINGERPRINT_FORMAT` 8. Records: [`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md), [`docs/handover/g-exact-phase/`](../../docs/handover/g-exact-phase/). *Before it ran:* ✍️ **Written 2026-12-16**, revised the same day for the logarithm's spline. |
| 24 | **CERTIFICATION** | The phase repair's store-level certificate (design §4): rehearsal pairs before and after prompts 22–23 and the rectifier's removal, compared by physical identity, with everything outside the WKB classes and their descendants bit-identical and the moves inside them tabulated against predictions fixed before the builds. | 24 | ✅ **Done, 2026-12-17**: Part A at `3329c5da7` on the laptop; Part B on the Mac Studio, L-b and Q-b at `261f53eb0`, L-a and Q-a at `3329c5da7`, the R35 rebuild at `9ac989ae`; exit 1 in all three comparisons, as predicted. **Q1** yes: every outside class bit-identical but for timing and `label`, `QuadSource` included (2,447 and 2,728 value rows). **Q2** yes: unpaired only the two solver rows and the piece tables (3 / 3,477 L, 10 / 9,743 Q). **Q3** within prediction or explained: L $T$ $1.40\times10^{-4}$ rad, $G$ $1.02\times10^{-8}$; Q $T$ $1.51\times10^{-3}$, $G$ phase $1.63\times10^{-3}$ and `G_WKB` $2.32\times10^{-3}$ of the amplitude, an amplitude move below a point; `QuadSourceIntegral` beyond the bar only where it cancels or both $T$ move. **Q4** yes: $1 + n$ pieces on every QCD object; 1,822 partition edges, all at declared points. **Q5** no move, for a rebuild of R35. **Q6** L 55.6 → 34.2 min (Levin work 0.46×); Q 16 h 41 m → 5 h 31 m, per-evaluation, load not separable; WKB $T$ on QCD 5.6×. [`CERTIFICATION.md`](../../docs/handover/CERTIFICATION.md). |
| 25 | **INSTRUMENT + MEASUREMENT** | Replaces B2a. Part A: production's repaired producers (`TkWKBIntegration`, and `GkWKBIntegration` if it can be driven) write the realistic fixture's WKB rows offline. Part B: B2's 208-cell attribution re-taken with prompt 14's split of the $T$ terms (`f`, `Tnum`, `Tphase`, `Tamp`, `G`), with Filon references at `together` 980 and $10^8$. Answers whether the Liouville–Green term is gone **in $N$**, and what is left for 28 to trade against depth. | 25 | ✅ **Done, 2026-12-18.** **Part A** (laptop worktree, from `fa91dc6a8`): `Case(exact=False)`'s $T$ rows are production's `TkWKBIntegration` rows, matched at $z_{\rm init}$ and run offline on the fixture's own background (`FakeModel` with production's tables, `ComputeTargets/tests/realistic_producers.py`); its $G$ is `GkWKBIntegration`'s rows under `GkSourceFunctions` in 14 of the 18 `test_realistic_fixtures` cells (`BesselPhaseGk` kept at `T-first` 30 and 100, where production builds no WKB $G$). Stored $T$ within $3.4\times10^{-13}$ of the envelope of the exact $T$, $G$ within $4.0\times10^{-13}$ of its amplitude; `test_realistic_fixtures` passes, prompt 14's cell `b=0.2 q-smooth x_resp=100` at Levin $1.040\times10^{-5}$ of scale (unmoved to $10^{-12}$; prompt 14 had $9.03\times10^{-4}$). Six tests added (`test_realistic_producers`); three breakages caught; three existing tests adapted to the producer's rows on the user's ruling of 2026-12-18 (log deviation 10). **Part B, done 2026-12-18:** **Q3** `f` bounds $D$ on `together` (0.907–0.988 of it) and `T-first` (1.106–1.126), `Tnum` on `q-smooth` (0.9985–1.0001); additive at all 16 rungs (interactions $\le4.2\times10^{-11}$ in $N$); $A_i = B_i$ with no exception in 80 (worst 0.059 of the errors). **Q4** yes: `Tphase` and `Tamp` below `terms.md`'s level in all 64 verdicts, at most 0.0020 and 0.0026 of it. **Q5** yes: 8 of 8 `G±q±r` calls honest, worst 0.101 of the declared error. **Q6** `Tphase` flat ($\le2.9\times10^{-10}$ of the scale, no trend); $A_G$ grows as $x_{\rm resp}^{0.91\text{–}1.07}$ to $-2.74\times10^{-9}$ in $N$ at `together` $10^8$, tracking Part A's (a), which grows as $(1.8$–$4.5)\times10^{-16}x_{\rm resp}$ (`[25-the-g-term-…]`). `together` 980: $D = +3.512\times10^{-3}$, `f` 96.1 %, `Tnum` 3.9 %; B2's `TLG` of $1.106\times10^{-4}$ is gone. B2's `R` at the dispatch SHA is not like for like with B2-AT-HEAD's references, since the fixture changed under it in prompt 22. `[13-…]` closed; `[00-tk-lg-…]` and `[07-lg-derivative-…]` closed on their boards; `[05-…]`, `[06-…]` narrowed. Records: [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8, [`docs/handover/residue-25/`](../../docs/handover/residue-25/). |
| 26 | **MEASUREMENT** | Read-only on prompt 24's QCD stores, on the Mac Studio, Ray-free: where the 65 unconverged rows' failing groups sit against QCD's declared points; their true errors against Filon and tightened references; whether `total_converged` means what it says; the 27 rows that flipped the other way; Levin's work on each side of a point. No production change; a remedy is 26R. | 26 | ✅ **Done, 2026-12-18**, on the Mac Studio at `fa91dc6a8`, read-only and Ray-free; prompt 24's stores and readings byte-identical before and after. The replay (`handover-26-replay-qcd-20261218T003013`) reproduced 67 of 67 rows bit for bit; the references (`handover-26-refs-qcd-20261218T010722`, 113 calls, 3.1 h, cut to 6 h projected) stopped at §7's scatter condition, ruled a limit of the reference tool. **Q1** all 76 failing groups are just below QCD's `T_LO` point ($z = 4.25\times10^7$), declared by $G$, $T_q$ and $T_r$, on sub-intervals 2.67–12.04 wide in $\log(1+z)$. **Q2** 12 referenced: all within their row's request (≤ 0.0041 of it); against their declared error 3 honest, 6 between, 3 dishonest (2.75–7.86×, FCC-only). **Q3** all 8 scored unconverged rows within their request. **Q4** `total_converged` False here means a group stopped at the depth cap with an untrusted leaf, its budget met. **Q5** neither the ripple nor an edge: the depth cap. **Q6** the 27 False→True rows' failures sat in wide Q-b sub-intervals holding the points. **Q7** above/below evaluations per unit $\log(1+z)$: median 0.594, maximum 107 at $K$, $k = 3\times10^8$. **Q8** options (a)–(e), none recommended; the user chose (a) and (b). Closed `[24-qcds-re-match-edges-…]` and `[19-levins-work-…]`; opened `[26-depth-cap-…]`, `[26-route-b-…]` and `[26-tksourcesegment-…]`; a note on `levin-phase-floor`'s `[07b-large-raw-phase-…]`. [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md). |
| 27 | **MEASUREMENT + REMEDY** | B3 + C2. Part A reads whether the $G$ policy layer still decides anything after the repair, and stops with options for the user: keep it and do B3 + C2, remove the classifier and policy objects, or between. Part B implements the choice; C2's deletion of `maximize-numeric` under every option. A rehearsal pair only if the diff can move a stored value. | 27 | ✅ **Part A landed 2026-12-18** (`5301e4a05`). **Re-scoped the same day by the user** (prompt §8): Part B is C2 alone, with no pair; B3 and the layer's removal go to 30. **Part B done 2026-12-18 and reviewed 7/7:** C2 as below; `ComputeTargets/tests` +2 and `ObjectFactories/tests` +8, no test deleted. |
| B3 | **REMEDY** | Make `quality = "incomplete"` and `type = "fail"` load-bearing; add the missing `_classify_crossover` tests; fix the ungated dump at `main.py:2929`. No prerequisites. | — | ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 27** (README §3). **Moved to prompt 30 on 2026-12-18** by the user: B3 becomes a construction-time coverage assertion, designed with the layer's replacement after 29. |
| B4 | **REMEDY** | Size the $G$ overlap by construction with L1/L2 so that `_classify_crossover` cannot fail on the grid that ships. Needs A3 (the unit is grid intervals) and README §7 **D7**. | — | ✅ **Measured by prompt 29:** with every setting joined at one depth no consumed row is mixed or lacks data. **D7 decided 2026-12-24:** a row $G$ cannot represent stops the run. The remedy is prompt 30's. **Planned 2026-12-17 as prompt 29 and 30 or 31** (README §3); 31 became **31a** on 2026-12-24. |
| C1 | **REMEDY** | Tighten `find_phase_extremum`'s `root_scalar` to a floor justified by the method; key the two WKB row types on the numeric row rather than on an absolute-`1e-7` match of a $z\sim10^{12}$ float; filter the stored initial values. | — | ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 30** (README §3). |
| C2 | **REMEDY** | One spelling of `numeric_policy` across both metadata objects, and the maximise-numeric branch either reachable or deleted; fix the two warning messages that lose the offending value. Changes a datastore key, which is free. | 27 | ✅ **Done 2026-12-18 by prompt 27 Part B, reviewed 7/7.** `_allowed_numeric_policies` is `["maximize-WKB"]` in both `MetadataConcepts` classes, and each warning names the value it rejected; `_classify_crossover`'s other branches are deleted; both factories store what the constructor accepted (`accepted_numeric_policy`); the fixture's two rows take the legal value. The branch was deleted, not made reachable (the user, prompt 27 §8.1). No production key and no stored value changed, so no key changed after all. Closed `[03-gksource-policy-accepts-…]` and `[03-quadsource-policy-vocabulary-differs]`; the third issue, `[03-gk-classification-…]`, went to 30 with B3. *Before it ran:* ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 27** (README §3). Owns the three issues README §2 (o) and (p) record, which **prompt 03 opens formally**. |
| D1 | **REMEDY** | The $G_k$ consumer spline at the hand-over: `GkSourcePolicyData.py:638-752` splines the numeric $G$ over source-grid nodes carrying up to 1.24 rad of oscillation per interval, at ×631–×37,700 the solver's error. | — | ✅ **Measured by prompt 29 and decided 2026-12-24 by the user (README §7 D11): $G$ at $N = 0$, every setting joined there.** The remedy is prompt 30's. **Planned 2026-12-17 as prompt 29 and 30** (README §3). Needs A3 first (README §4 item 1). |
| D2 | **SCOPE QUESTION** | The phase as carried producer→consumer, $\delta\theta\simeq h^4x/384$ growing linearly in $x$, plus the anchoring floor and the storage granularity beneath it. The largest scope question in the campaign — README §7 **D4**. | — | ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 25** (README §3). |
| E1 | **MEASUREMENT** | Re-take `[06-source-spline-residual-vs-handover]`'s stale trade-off table on the curvature-criterion grid, at $b = 0$ **and** $b \ne 0$ — which A1 has now made scoreable. | 28 | ✅ **Measured 2026-12-20 by prompt 28** ([`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md)). On production's grids, per stop ($x_T$ 5.76 to 31.5): $f$'s spline error per envelope is $1.3$–$2.6\times10^{-6}$ at the minimum #1, $1.6$–$2.7\times10^{-5}$ at the maximum #2, $2.3$–$3.5\times10^{-4}$ at today's #4 and to $1.4\times10^{-2}$ at #9 on LambdaCDM, $x_T^{5.1}$ between #2 and #8; the numerical $T$'s consumer spline $2.9\times10^{-7}$ (#1) to $4.8\times10^{-5}$ (today's). On 25's fixture at $b = 0$ and $0.2$, $|D|$ is least at the shallowest depth measured ($N = 2.25$, $x_T \approx 5.4$) at 20 of 32 (b, shape, rung): median $7.8\times10^{-7}$ against $8.0\times10^{-5}$ at $N = 3.5$ ($b = 0$), $3.1\times10^{-7}$ against $1.4\times10^{-5}$ ($b = 0.2$); `f` or `Tnum` bounds it at every depth. *Before that:* ✍️ **Written 2026-12-18 as prompt 28**, not dispatched: Part A takes $f$ and $T_{\rm num}$ per stop on production's version-2 grids, Part B on 25's fixture at $b = 0$ and $0.2$. *Before that:* ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 28** (README §3). |
| E2 | **DECISION** | Scan $x_T$ against both oracles at large response $x$, at $b = 0$ and $b = 0.2$, with the gap gone and the residue attributed. Move `TkNumericIntegration.py:148-149`'s window, or record on measurement that it stays. | 28, 28a, 30 | ✅ **Decided 2026-12-22 by the user, README §7 D10: $T$ hands over at $N = 1.5$ e-folds inside the horizon ($x_T \approx 2.59$) on LambdaCDM and QCD, provisionally until 30.** Measured by prompt 28a ([`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md)) with the exact phase's top raised: the phase solves at every $k$ up to horizon crossing, and nothing below $z_{e2}$ changes. The worst consumer error in $T$ and $dT/dz$ goes from $4.50\times10^{-5}$ to $6.92\times10^{-8}$ (LambdaCDM) and from $3.75\times10^{-5}$ to $6.61\times10^{-6}$ (QCD, set by its discontinuity and ripple); on the fixture median $\lvert D\rvert$ goes from $7.97\times10^{-5}$ to $1.71\times10^{-8}$ ($b = 0$) and from $1.40\times10^{-5}$ to $4.16\times10^{-9}$ ($b = 0.2$). *Before that:* ✅ **Decided 2026-12-20 by the user, README §7 D9: option (d), the minimum #1 ($x_T \approx 5.8$, 2.30 e-folds inside), now; a later prompt optimises where the hand-over happens, balancing the solver's and the representation's fidelity on both sides, for $T$ and $G$ alike, including a hand-over a fixed number of e-folds inside the horizon. (d) needs `find_phase_extremum` to return a minimum (C1, prompt 30); the sequence from 29 is to be replanned.** *Before that:* ⏸️ **Measured 2026-12-20 by prompt 28.** [`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md) §3 lists (a) today's window (#4), (b) a window from $z_{e2.25}$ (the maximum #2), (c) the shallowest holding the bar on both models (no stop distinct from (a)) and (d) the minimum #1 (needs `find_phase_extremum`, C1's surface), each with its $D$, terms, representation figures, §0.1 lines and QCD's newly-in-band points; none recommended. *Before that:* ✍️ **The measurement written 2026-12-18 as prompt 28**, not dispatched: $D$ against depth on 25's fixture (E certified by KT at $b = 0$ and the Domènech object at $b = 0.2$), ending in the user's decision on the window, recorded as README §7 D9; the remedy is prompt 30's. *Before that:* ⬜ **Grouping only.** **Planned 2026-12-17 as prompt 28 and 30** (README §3). Last, by README §4 item 3. |
| 05 | **REMEDY** | Make `main.py` and the six `extract_*.py` start their own Ray instance unless told otherwise: `--ray-address` defaults to `local`, not `auto`, which attaches to any Ray instance on the machine. The flag stays optional, because the A3 v2 launcher passes none. Assigned here by the user on 2026-10-12, to land before the A3 v2 launch or with it. | 05 | ✅ **Done, 2026-10-16.** `DEFAULT_RAY_ADDRESS` and the six readers' defaults read `local`, with their help text and the comment above each `ray.init` saying so; `ComputeTargets/tests/test_ray_address_default.py` (7 tests) reads the seven scripts with `ast` and pins Ray's own resolution of `local`. `quadsource_atol_sweep.py` unchanged (SHA-256 `2a985303…`). `ComputeTargets` 693 → **700**; the other six roots unchanged. |
| 06 | **SET-UP** | Bring the Mac Studio's checkout to this branch and give it a Python 3.12 venv equal to the laptop's; run R3's four launches there (R4) at the current launcher and `datastorekit` 0.5.0, which no rehearsal build has run. Runs on the Mac Studio; the records are committed on the laptop. | 06 | ✅ **Done, 2026-10-22. R4 holds on the Mac Studio:** both stores `39809dca…`, equal to each other, their sidecars and R3's recorded `reference` and `resumed-c` (`compare_with_recorded.py` verdict `equal`). The venv is Python 3.12.15 with a `pip freeze` identical to the laptop's (101 lines); the three packages at their pins, none editable; the seven roots pass (`ObjectFactories` 280, the tree's count, where the prompt quoted the pre-`v0.5.0` 279; `RunDrivers` 115 with one skip, a test that reads a laptop-only gitignored manifest). Four manifests: `git_dirty` `false`, `HEAD` `3152af9`, host `d120d1cf03551e6f`, launcher `b2fa4ef1…`. The Mac Studio is 2–13 % faster per stage than the laptop at `--cpus 6`. One stop-and-ask before any launch (the venv not ignored), resolved by `.git/info/exclude`; ten deviations logged, four of them shell slips under zsh. Record: [`A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §1. **R4's two stores were retired on 2026-10-25** (user's decision) with `store retire` at `b90752d`, each after a dry run in which a fresh fingerprint matched `39809dca…` and only R4's own runs named it: ten files went, the two sidecars stay as `retired` tombstones and R4's four run directories as the record; the 06 archive `var/handover-06.tar.gz` was deleted. |
| 07 | **LAUNCH** | Launch A3 v2 on the Mac Studio by the launcher's production scope at (1e-32, 1e-7), `--cpus 6`, into `var/datastores/handover-A3-v2-lambdacdm.sqlite`; one check; end. | 07 | ✅ **Launched 2026-10-22 21:11:54 BST** as `handover-07-a3-v2-20261022T211155` (driver pid 84436, the lock's owner), at `b90752d`, clean, on host `d120d1cf03551e6f`. Scope `full build: main.py's own 9280-item QuadSourceIntegral work list at atol=1e-32 rtol=1e-07, 6 cpus, LambdaCDM, 8 log-spaced k over 100000-3e+08 /Mpc`; four `replaced 1 occurrence`, `--zend 0.1`, no `--no-prune-unvalidated`, local Ray. Estimate **39–44 h** (R4's QSI stage ×0.97 of R3's). The session's permission classifier refused the first launch attempt; the user approved it. **The build is running; the Mac Studio's checkout stays at `b90752d` until 08.** Record: [`A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §2. |
| 08 | **MEASUREMENT** | After the build: the sidecar and fingerprint, the after-build checklist, the readers, the depth-cap census against the A3 baseline's, the archive. | 08 | ✅ **Done, 2026-10-25.** The sidecar's fingerprint is `0e32f24a…`, the run's; every store file byte-identical from before `store create` to after the last reader. Census `no divergence`, soundness `clean` (integrity `ok`, no foreign-key row, inventory without problem), one `version` row per shard, no journal or in-flight row. Readers: five of six and `extract_Gk_data` without `--models` exit 0; **`extract_GkWKB_data` exits 1** in a plot (`[08-the-gkwkb-reader-fails-plotting-a-full-range-green-function-on-the-a3-v2-store]`), a §8 stop the user resolved: "Release the lock, close 08". **Depth census** (the baseline's method, reproduced as `depth_census.py`, tested on R4's 864 rows; re-counted by the orchestrator with `sqlite3` `mode=ro`, equal in every bin): 9280 rows at (1e-32, 1e-7); NULL 2489, depth 0 99, 1–19 4427, **20: 2265 at mean 454 s, 1179 unconverged (52.1 %)**; **286.3 CPU-hr, 285.8 at depth 20**, 249 of them in the low band; up to 966,508 regions. **`rtol = 1e-7` did not remove the depth-20 cliff.** The run took 48.74 h wall; the serial tail was ≤ 2.52 h (5.2 %); 15 `IntegrationWarning`s, none tied to a row. The lock was released 00:51:03; the Mac Studio's checkout is free. Record: [`A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §3. |
| 09 | **REMEDY** | `compute_analytic_G`/`Gprime` return `None` where $1+3w\le0$ (spec 02 R2's domain) or on overflow; one reader helper plots only finite points within three decades of $|G|$; `safe_fabs` in the GkWKB reader; `extract_Gk_data`'s CSV columns. A laptop rehearsal must stay `39809dca…`. | 09 | ✅ **Done, 2026-10-25.** `constant_w_form_applies(w)` (`1 + 3w > 0`, no band) gates both functions before any Bessel call, and a non-finite value is `None`; inside the domain every value is **bit-identical** to the old expression (tested to the bit at $w = 1/3, 0, 0.9, -1/3+10^{-3}$). `extract_common.sensible_log_points` (`ANALYTIC_PLOT_DECADES = 3`, a `signed` form for `extract_Gk_data`'s linear-$y$ plot) filters every `analytic_G_w` plot series in the four readers against that plot's $|G|$; `extract_GkWKB_data` uses `safe_fabs` for every analytic column; `extract_Gk_data`'s CSV `analytic_G_w`/`analytic_Gprime_w` hold the $w(z)$ form. 32 new tests in three modules; all six deliberate breakages caught by named tests. `ComputeTargets` 700 → **732**, the other six roots unchanged (the known wall-clock flake failed before and after). **Rehearsal R5** (`handover-09-r5-reference-20261025T094215`, `git_dirty` true at `1739e0d`): `done` in 18 m 55 s, fingerprint **`39809dca…`**, `compare_with_recorded.py` `equal` against R3's `reference`; no `NULL` in any `analytic_G_w`/`analytic_Gprime_w` row; the six readers exit 0 with the store unchanged. **R5's store was retired on 2026-10-25** (user's decision) with `store retire` at `bacbab6`, after a dry run in which a fresh fingerprint matched `39809dca…` and only R5's own run named it: the five store files went, the sidecar stays as a `retired` tombstone, and R5's run directory, its launch log and the text records in `var/handover-09/` stay as the record; the readers' output, `var/handover-09/extract/` (183 MB), was deleted. Log: [`logs/09-…`](logs/09-analytic-g-w-outside-its-domain.md). |
| 10 | **MEASUREMENT** | Every reader on A3 v2 at 09's tree, on the Mac Studio; the GkWKB read-back complete; the store unchanged. | 10 | ✅ **Done, 2026-10-25**, at `57f67a9` on the Mac Studio, whose checkout moved from `b90752d` for the first time since the launch; `raypoolkit` moved to `v0.3.0` (`67a75b97…`), the one line of `pip freeze` that differs from `pip_06.txt`. **All seven readers exit 0** (six with `--models LambdaCDM`, `extract_Gk_data` without), 10:50–10:57 GMT, 879 MB; every store file identical after each, and `store fingerprint` afterwards matches the sidecar's `0e32f24a…`. **The GkWKB read-back is complete:** 1392 full-range PDFs, 1392 PNGs and 1392 CSVs, equal to each other and to the reader's work list (8 k × 174 sampled `z_source`, its log's `Queue summary: 1392 lookup`), counted by the agent, the remote orchestrator and the laptop. The pair 08 died on, $k = 10^5$, $z_{\rm source} = 1.3633\times10^{16}$, has a 30,366 B PDF (08: a 1,039 B fragment), its PNG and its CSV; `sensible_log_points` drops 35 of its 154 `analytic_G_w` points, the largest 7.57e+243, and 5162 of 109,594 over this run's 1392 pairs. **That pair was in the sample by chance** (about 1 in 10): the readers draw unseeded (`[10-the-readers-draw-their-work-lists-unseeded]`). The lock (`v0.3.0`, at `~/.raypoolkit/rehearsal-lock`) was taken and released, `ray-processes` empty. Review check 9 failed on `verification.md`'s links (`reread/…`, copied from §3's equally broken `after/…`); corrected to `a3-v2/reread/…` on committing, by the user's decision. The note's expectation that `status` exits 3 while held with no pid was the note's misreading of RayPoolKit's layout table, not a package defect. Records: [`A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §4, [`docs/handover/a3-v2/reread/`](../../docs/handover/a3-v2/reread/). |
| 11 | **MEASUREMENT** | Findings §3.3 items 2–3 on A3 v2, read-only and Ray-free on the Mac Studio. First, the `GkSourcePolicyData` summary block from the build's `stdout.log`, checked against a count of the table. Then the measured clamp gaps (`partition.subintervals[].clamp_gaps_log1pz`; findings §3.3 named the allowance `max_clamp_gap_log1pz` instead) for `Tq`, `Tr` and the source spline on all 9280 rows, set beside the 2026-09 one-run figures. Last, $|{\rm total}/{\tt analytic\_rad}-1|$ by clamped-factor count in the seam band. The input to A3 (03) and to **D1**. | 11 | ✅ **Done, 2026-10-25**, at `757ef01` on the Mac Studio, in parallel with `levin-phase-floor` 01. Read-only and Ray-free; the store, its sidecar and `stdout.log` are byte-identical, and the fingerprint is `0e32f24a…`. **The policy:** the block agrees with the table in every cell, re-counted on the Mac Studio and again from the laptop: `numeric` 363, `mixed` 71 + 1 `minimal`, `WKB` 725, and no `fail` or `incomplete`. The `minimal` row is $k = 3.09\times10^6$, $z_{\rm response} = 3.96\times10^{10}$. **The gaps**, on 9280 rows and 19,289 sub-intervals: the clamp is on 6791 rows (every row with a Levin sub-interval). `Tq` is non-zero on 12,880 sub-intervals and `Tr` on 13,582, with median 1.15e-02 and max 2.26e-02 in $\log(1+z)$ (0.98 mean grid step). The source spline is clamped on 423. None is near the allowance. **The oracle**, over 6080 seam-band rows: unclamped median 4.98e-06, one clamp 6.6e-02, two 5.5e-03, maxima to 96.9. The strata are tied to $z_{\rm response}$, so this does not separate the clamp's error. It narrows `[12-handover-clamp-error-in-production]` and answers README §2 (p)'s shipping-grid question, and it opened one issue. Record: [`A3-V2-VERIFICATION.md`](../../docs/handover/A3-V2-VERIFICATION.md) §5, [`docs/handover/a3-v2/seam/`](../../docs/handover/a3-v2/seam/). |

---

## 3. Active and unresolved issues

- **[29a-a-levin-call-ending-at-a-declared-point-reads-the-background-from-the-far-side]** *(opened 2027-01-02 by prompt 29a, its
  `issues.md` I1)* — On `QCD_Cosmology`, a sub-interval whose top end is a declared point reads $H$, $w$ and $c_s^2$ there from the
  segment above, because `phase_groups.py`'s `evaluate` and $T$'s $\omega$ take a bare $z$, and `bisect_right` gives an edge to the segment above.
  At $z = 4.253\times10^7$ that is $H$ by 0.197 %, and the integrand by 0.6 to 0.8 %; at $8.645\times10^{11}$ mainly $c_s^2$, by 0.48 %. **Impact:** one sampled call missed its
  declared error by 1,204 times, which is $1.1\times10^{-7}$ of its integral's total; four of the five undecided calls are undecided because the
  reference reads the same end. Of the 158,605 calls there that hold a stationary point, 92,748 end at one of the two discontinuities; how many others
  do, and how many fail, is not known. LambdaCDM and `QCD_Consistent` declare no point. No depth of $T$ avoids it. **Next step:** choose
  how a sub-interval's side reaches every read; I1 lists eight things a fix must settle. Not assigned. [`issues.md`](../../docs/handover/t-depth-and-stationary-points/issues.md) I1. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[29a-one-declared-error-fails-by-ten-times-on-a-one-sided-integrand]** *(opened 2027-01-02 by prompt 29a, its `issues.md` I2)* — With
  the fault above removed from its integrand, the same call (`QCD_Cosmology`, $k$, $q$, $r$ = $1.633\times10^5$, $5.048\times10^6$, $5.048\times10^6$) is still 10.5 times its declared error from the reference. The
  reference there is one rule (FCC) at four resolutions, which agree. **Impact:** $10^{-9}$ of the total in this call; eight others read whole the same way are
  within 0.039 of theirs. Cause not established. **Next step:** the same region at other tolerances and split, and a second rule over the whole call. Not assigned.
  [`issues.md`](../../docs/handover/t-depth-and-stationary-points/issues.md) I2. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[29a-the-numerical-T-errs-by-6e-5-at-one-k-on-qcd-cosmology]** *(opened 2027-01-02 by prompt 29a, its `issues.md` I3)* — At
  $k = 1.345\times10^7$ production's numerical $T$ errs by $7.6\times10^{-6}$ in $T$ and $6.0\times10^{-5}$ in $dT/dz$, outside the horizon, at every depth. It is the
  solver's and not the spline's. Smaller cases on `QCD_Consistent`, the largest $3.2\times10^{-6}$ in $dT/dz$ at $k = 5.048\times10^6$. **Impact:** it sets the numerical side's largest error at $N = 1.5$ on
  `QCD_Cosmology`. Cause not established. **Next step:** the accepted steps of that solve. Not assigned. [`issues.md`](../../docs/handover/t-depth-and-stationary-points/issues.md) I3. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[29a-gs-consumed-phase-rate-differs-from-the-exact-one-by-two-parts-in-a-thousand]** *(opened 2027-01-02 by prompt 29a, its
  `issues.md` I4)* — On `QCD_Cosmology`, for responses below $z = 4.253\times10^7$ and sources above it, the phase rate from $G$'s splines is up to 0.2 % off the exact phase's. Stationary points move by up
  to 0.025 in $\log(1+z)$, and one close pair is not there. The pattern is `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`'s, which
  the user accepted; that it is the same thing was not tested. **Impact:** none on a declared error; on the source integral not measured. **Next step:** $G$ of one such row between its
  nodes, against a numerical solution. Not assigned. [`issues.md`](../../docs/handover/t-depth-and-stationary-points/issues.md) I4. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[29a-the-phase-sides-dT-error-jumps-between-neighbouring-depths]** *(opened 2027-01-02 by prompt 29a, its `issues.md` I5, for prompt
  30a to read)* — On `QCD_Consistent` the phase side's $dT/dz$ error at one $k$ changes by 4.4 times in the median between depths 0.025 e-folds apart, and by 28 times
  over $N = 1.25$ to 1.75. At $N = 1.5$ the worst reading is in the first source interval below the hand-over at 32 of 50 $k$, and is larger in the
  crossover. Inferred, not tested: the end interval of `[28a-the-consumers-omega-is-worst-at-its-first-node]`. **Impact:** two depths
  compared at one $k$ say little. **Next step:** with that issue, in 30a. Not assigned. [`issues.md`](../../docs/handover/t-depth-and-stationary-points/issues.md) I5. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[29-a-source-node-at-the-hand-over-depth-is-decided-by-rounding]** *(opened 2026-12-24 by prompt 29, its
  `issues.md` I1)* — The producers' limits compare differently at a node that lies exactly on a depth: the cut is
  strict (`main.py:2058`, with an absolute tolerance of 1e-7 that does nothing above $z\sim10^9$), while the switch
  (`main.py:466`) and the sample limit are inclusive. With a node put there on purpose and every limit at one depth,
  exactly one row a $k$ is bad, at 50 of 50 $k$, on both models. **Impact:** none on the grids that ship, where no
  node equals any depth from 0 to 6 in halves. D11 puts the limits at one depth, so another grid or $k$ list could meet
  it. **Next step:** prompt 30: one comparison, made once, used by all. [`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md) Q2; [`g-hand-over-place/issues.md`](../../docs/handover/g-hand-over-place/issues.md) I1. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.
  **Assigned (2026-12-24):** prompt 30, which puts the limits at one depth.

- **[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]** *(opened 2026-12-24 by prompt 29, its `issues.md`
  I2)* — On QCD $H$ steps by $1.97\times10^{-3}$ at $z = 4.253\times10^7$. In a row below it, $G$'s amplitude ripples at twice the
  phase for every source above it, and the source grid does not resolve that inside the horizon. In the lowest row
  ($z\approx0.1$) the consumer's splines err by $1.95\times10^{-3}$ to $2.77\times10^{-3}$ of the envelope at all 50 $k$ (median
  $2.31\times10^{-3}$), 14 to 20 times the figure D8 accepted for the upper step. **Shown** to be $G$'s own at the 7 lowest $k$;
  inferred from the exact phase at the other 43. **Impact:** no hand-over depth moves it. Its effect on the source
  integral, and $T$'s share, are not measured. A response evaluated above the step does not meet it. **Next step:**
  a decision of D8's kind, or source nodes that resolve the ripple, or a smooth phase chosen on each side of the step.
  [`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md) Q5; [`g-hand-over-place/issues.md`](../../docs/handover/g-hand-over-place/issues.md) I2. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-24):** prompt 31b.

  **Accepted 2026-12-30 by the user; Inert 2026-12-31.** `QCD_Consistent` is the target and has no such step, so the ripple is left
  as it is on `QCD_Cosmology`. The late integrals of the one-loop design always run below the step, so they meet it there. Its effect on the source
  integral stays unmeasured. 31b is not to be written. The index row moves to its Inert section.

  **Measured 2026-12-31** by `qcd-consistent-eos` 05, on a store of $k$ from 1e3 to 1e5/Mpc. For $k=r=10^5$ and a response below the step, the source integral is wrong by **4.2 %** at $q = 10^3$, 0.4 % at 3.162e3 and 0.2 % at 1e4, and the stored error
  says at most 5.5e-7. Elsewhere in that store, up to $k(1+z)/H = 10^5$, it is at most 2.5e-4; in the triangle $(10^5)^3$, the only one of the production range, 1.6e-4. The splined $G$ alone reproduces the store's wrong values, so this is the cause. It takes a source still large at the step. **The user, the same day:** nothing to do but
  record it. Records: [`LOW_K.md`](../qcd-consistent-eos/LOW_K.md).

  **The ripple is in the split, not in $G$ (2026-12-31, the same prompt).** With another partner solution for each response, two constants, $G$ at the nodes is unchanged and the splines' error falls from 2.1e-3 to 5.7e-8 on stored rows. So "a smooth phase chosen on each side of the step" works for $G$ with no more nodes and no collocation solve.
  Not tried in production, on $T$ or on the upper step. Still Inert. The advice for a new model with a sharp feature is in the docstring of `GenericEOSBase.discontinuity_temperatures_GeV`.

- **[29-the-test-oracles-exact-bessel-phase-miscounts-turns-at-small-x]** *(opened 2026-12-24 by prompt 29, its
  `issues.md` I3)* — `bessel_modulus_phase` in `ComputeTargets/tests/test_phase_groups.py` counts whole turns from a large-$x$
  formula. For $\nu \ne 1/2$ the count is wrong at small $x$: it raises over part of the range and is silently wrong over the
  rest (below $x = 0.0215$ at $\nu = 0.7$, 0.149 at 1.5, 0.189 at 1.7). The value modulo $2\pi$, the rate and the amplitude are
  right. **Impact:** none found on a committed figure; 245 tests run under a recorder read no wrong count. **Next step:**
  count zero turns below the first zero of $J$. Not assigned. [`g-hand-over-place/issues.md`](../../docs/handover/g-hand-over-place/issues.md) I3. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[31-qcds-t-depends-on-where-it-starts]** *(opened 2026-12-24, planning prompt 31)* — On `QCD_Cosmology`, $T$ at
  horizon crossing changes by $1.9\times10^{-3}$ (median over the 50 $k$; largest $5.8\times10^{-3}$) between a start 5 e-folds
  outside the horizon, which is production's, and one at 11. It does not converge with depth: at 8 the largest is still
  $5.4\times10^{-3}$. On LambdaCDM the same comparison gives $2.5\times10^{-6}$, falling by about 7 per e-fold. **Two causes:** $T = 1$
  is imposed where $w^* \ne 1/3$, against spec 03 §0.2's requirement of a start deep in an epoch of constant $w$; and
  $c_s^2 = p/\rho$ does not conserve the curvature perturbation outside the horizon
  (`[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]`, index §1.16). **Shown:** with $T$ multiplied by $c_*(w^*)$ and
  $c_s^2$ taken adiabatically from the background's own $H$, the start's effect is LambdaCDM's, $2.5\times10^{-6}$ at 5 and
  $5.9\times10^{-9}$ at 8. Neither is enough alone: $c_*$ alone leaves a median of $1.3\times10^{-3}$, and the sound speed alone
  the change in $c_*$, up to $4.5\times10^{-3}$. **Impact:** every
  stored QCD $T$, and what is built on it. The size in the source integral is not measured. **Record:**
  [`ACCURACY-COMPARISON.md`](../../docs/one-loop-planning/ACCURACY-COMPARISON.md) §3a. **Next step:** the sound speed, by its own campaign,
  then prompt 31. **Added 2026-12-24:** the "shown" result took $c_s^2$ from $H$. The formula that campaign installs, from $g_s$, leaves up to $1.7\times10^{-3}$
  between starts 5 and 11 e-folds outside, until `[00-the-g-rho-and-g-s-fits-disagree]` is settled ([its board](../perturbation-sound-speed/IMPLEMENTATION_STATE.md)).
  **Assigned (2026-12-24):** prompt 31.

- **[11-seam-band-rows-deviate-from-the-oracle-by-up-to-two-orders]** *(opened 2026-10-25 by prompt
  11's review)* — In A3 v2's seam band ($z_{\rm response} > 10^5$, 6080 rows),
  $|{\rm total}/{\tt analytic\_rad} - 1|$ has a median of 5.3e-04 but a maximum of **96.9**. The
  tail:
  - 20.5 at the $10^8$ decade;
  - 17.8 and 96.9 at $10^{10}$;
  - every stratum that has a clamp has maxima above 1.

  A2 bounded the clamp term at 0.91 of `total`. So rows two orders out are not obviously the clamp
  alone. They may be rows where `analytic_rad` is near a zero, or rows where something else fails.
  Prompt 11 tabulated them and did not look further (its `issues.md` item 5). **Impact:** unknown
  until the rows are identified. If they are near-zero oracles, it is none; otherwise they are the
  worst stored `total`s on the grid. **Next step:** list the top rows from
  `var/handover-11/out/subintervals_11.csv` on the Mac Studio (not committed; `*.csv` is excluded) with $|{\tt analytic\_rad}|$ against its
  neighbours in $(k, q, r)$, read-only. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Prompt 15 written 2026-12-13** to take that step, from A3 v2 directly rather than the CSV, and
  to set each row beside its re-evaluation in `levin-phase-floor` 08's census, which is today's
  computation at both `rtol`s. No status change.

  **Narrowed 2026-12-13 by prompt 15** ([`SEAM-BAND-ROWS.md`](../../docs/handover/SEAM-BAND-ROWS.md)).
  The large values were A3 v2's code: at today's (08's census, H7) the 96.9 row has $\rho = 0.072$
  and the 20.5 row 8.9e-3, and rows classed D fall from 172 to 42. **What is left:** 42 seam-band
  rows at $z$ 1.1e10–1.1e11 are D at A, H7 and H8. On every one `analytic_rad` reports itself
  unconverged; the `total`s are converged and stable from `1e-7` to `1e-8`; $\delta$ lies within the
  oracle's declared `abserr` on 40 of them (`1-10806` 1.78×, `1-10841` 1.66×). 35 listed rows are U
  at H7, 31 of them in the decades $10^5$–$10^8$, where the bound is read off the rows it judges.
  Not settled without a reference that converges there: that is
  `[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]`. Also recorded: 3165 of 6080
  seam-band rows move from A3 v2 to today's code by more than their declared errors, so A3 v2's
  stored seam band is not today's computation. **Next step:** score the 42 D rows and the 35 U rows
  against a converged reference. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]** *(opened
  2026-12-14 by prompt 17, its `issues.md` item 3)* — On production's QCD background, 260 of 800
  $K_c$ solves (50 $k$ × two sectors × $z_{\rm top} \in \{z_{e3}, z_{e2}\}$ × degrees 24, 32 × two
  tolerances) have intervals that were not accepted; LambdaCDM has none in 800. The failures lie
  between $z_{\rm top}$ and the first break point below it, or just above a break point; at $T$,
  $z_{e3}$, degree 24 the stop's own interval fails at 7 of 50 $k$ (1e-10) and 10 (1e-11). Where the
  segment's phase span $2(x_{\rm bp} - x_{\rm top})$ is short (down to 0.95) the mechanism is Part
  1's: collocation with no boundary condition needs $2\omega L \gtrsim 30$, and bisection cannot
  supply it. For spans of 75–1480 it is not established. Beside it (`issues.md` item 5): where every
  interval was accepted, QCD's solves still differ between degrees or tolerances by up to
  $1.9\times10^{-5}$ rad at $z = 0.1$, and the a-priori phase budget does not bound the difference
  (smallest budget/observed $8\times10^{-5}$), so the acceptance test does not separate them; and
  (item 4) $\alpha$ jumps with $H$ at $z = 4.25\times10^7$ and $8.6\times10^{11}$. **Impact:** a
  production $K_c$ on QCD with prompt 17's partition and acceptance test would not deliver the phase
  at every $k$, and would not know when it had not. **Next step:** the solver's domain rule,
  acceptance test and break-point treatment, which the user decides; not acted on here. Records:
  [`collocation-domain/issues.md`](../../docs/handover/collocation-domain/issues.md) items 3–5,
  `out/r2_readings.txt`. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-14 by prompt 17's addendum 1** ([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md)
  §10; `collocation-domain/out/a1_tables.md`). Starting at $z_{en}$, $n = 3, \dots, 7$, all 50 $k$, both degrees and
  tolerances: the $k$ failing at some setting fall from 18 ($T$) and 10 ($G$) at $e^3$ to 2 and 1 at $e^5$ and 1 and 1
  at $e^7$; none at any start on LambdaCDM. Every failed interval lies within 126 rad of the start. A top segment
  under 10 rad fails at every setting; from 150 rad one cell in 415 fails. Accepted solves disagree by up to
  $3.5\times10^{-4}$ rad ($T$, $e^4$, $k = 1.13\times10^8$) where the condition number reaches $10^8$–$10^{10}$, which the
  acceptance test does not read. Setting aside the $k$ whose top segment is under 100 rad leaves, at $e^5$, 45 ($T$)
  and 46 ($G$) $k$ solved at every setting to $1.7\times10^{-11}$ rad, with no accepted condition number above
  $5\times10^2$; the set-aside $k$ were not solved from below their break point. **Next step:** unchanged, the
  user's decision on the start, a per-$k$ domain rule and the acceptance test.

  **Next step (2026-12-14):** prompt 18 measures a hybrid that starts $K_c$ at a deep junction,
  with the per-$k$ rule, and carries $\alpha$ up to the hand-over by Kummer's equation as an
  initial-value problem, so the hand-over need not move.

  **Narrowed 2026-12-14 by prompt 18** ([`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §4–§5, [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md)). Below a junction at $z_{e5}$, moved
  below a break point less than 150 rad beneath it (6 $T$ and 5 $G$ $k$ on QCD), $K_c$ accepted
  every interval at all eight settings, at all 50 $k$, both sectors and both models, and passed the
  stricter test (every accepted condition number $\le 10^4$, no halving under 30 rad): largest
  accepted condition number 236 ($T$) and 107 ($G$). At $z_{e6}$ the same; at $z_{e4}$ every cell
  solves but one per sector fails the stricter test ($1.19\times10^4$, $5.31\times10^5$). What
  remains is not $K_c$'s within its segments but how a solution crosses QCD's break points: the
  three `[18-…]` issues. **Next step:** the user's choice between the hybrid, a deeper hand-over
  and neither, and with it the break-point treatment.

  **Narrowed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.3 and §7, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). Below the junction,
  with a re-match at every declared point, $K_c$ accepted every interval in all 600 Part 3 cells at
  both settings. Above a declared point in $K$'s band, on $[u_b + 10^{-12}, t(z_{e2})]$ (R2), it
  does not: it is available (every interval accepted and the stricter test held, at all four
  settings) in 12 of 163 cells, none for $T$. The unavailable segments span 22.8–555.6 rad ($T$)
  and 35.2–494.8 rad ($G$); with the top at $z_{e1}$, none of the 151 is available. Where every
  interval was accepted it can still be wrong: $T$, $k = 2.5478\times10^8$, at 423 times the
  numerical error, with condition numbers up to $1.78\times10^9$. `issues.md` proposed this as
  `[19-kc-cannot-solve-the-segment-above-a-qcd-break-point-at-most-k]`; it is recorded here
  instead, because it is this issue on a new segment. **Next step:** unchanged, the user's.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1. R2 is not taken, so $K_c$ is never asked to solve the segment
  above a break point in $K$'s band. What stays open is $K_c$ below the junction: its domain rule (the
  150-rad per-$k$ rule) and acceptance test (prompt 18's stricter test), which the repair adopts, and
  the unexplained failure of long top segments near the hand-over. **Next step:** the repair adopts
  prompt 18's rule and test, and records in a comment why $K_c$ does not start at the hand-over.

  **Narrowed 2026-12-15 by prompt 21** ([`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md) §1, Q3–Q4; design §6). Both of the
  comments D8 requires for this issue are in the code: at `Collocation`'s segment solver (prompt 20)
  and at the junction in `ComputeTargets/exact_phase.py`, which adopts the 150-rad rule and the
  stricter test, and refuses rather than warns. As production will call it, the adapter chooses
  prompt 19's junction in 200 of 200 cells at $n = 5$ (11 moved), and every cell solves with every
  interval accepted and the stricter test holding. What stays open is the top-segment question
  alone: why long top segments near the hand-over fail (on QCD, 2 of 50 $k$ for $T$ still fail
  from $e^5$; the mechanism for spans of 75–1480 rad is not established). Production never asks
  $K_c$ for such a segment. **Next step:** none scheduled.

  **Inert 2026-12-20, prompt 28, on the user's decision** (README §7 **D9**). D9 moves the
  hand-over shallower, to the minimum #1, and leaves $K_c$'s junction at $z_{e5}$, so production
  never asks $K_c$ for a top segment near the hand-over. It is a trap only for a later prompt that
  moves the junction, or starts $K_c$ above it; the optimisation D9 asks for must read it if it
  does. The index row moves to its Inert section.

- **[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]** *(opened
  2026-12-15 by prompt 19, its `issues.md`)* — Under option (d) with R1, $\alpha$ and the amplitude
  carry the $2\theta$ ripple above $z = 8.64\times10^{11}$. Production's consumers spline the phase,
  the amplitude and $d\ln M/dz$ through source-grid samples, and at 0.2–1.4 rad per interval a
  cubic spline cannot follow a ripple at $2\theta$. Measured in Part 4 on QCD, off the nodes, over
  the envelope: $T$ up to $1.46\times10^{-4}$, $dT/dz$ $2.40\times10^{-4}$, $G$ $1.41\times10^{-4}$
  (all at $k = 3\times10^8$), with 293, 571 and 115 intervals above $10^{-6}$; below every
  discontinuity at most $1.48\times10^{-7}$. Read directly at the same points the representation is
  within $1.55\times10^{-8}$ ($T$) and $1.91\times10^{-9}$ ($G$); on LambdaCDM the consumer's worst
  is $1.16\times10^{-7}$. The error grows with $k$, from $1.07\times10^{-6}$ at $6.89\times10^7$; it
  is above today's hand-over baseline at 3 of 50 $k$ for $T$ and 7 for $dT/dz$, below it at all
  6 $G$ $k$. **Impact:** what option (d) with R1 hands production's consumers above QCD's
  discontinuity; still $10^2$–$10^3$ times below a hand-over at $e^5$. **Next step:** the user's.
  Records: [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md), `out/p5_readings_part4.txt`. Assigned to
  this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Accepted 2026-12-15 by the user** (README §7 **D8**): the ripple and its aliasing stay. The
  measure is the error over the local envelope, pointwise, off the source-grid nodes, which prompt
  19 did not carry into a `QuadSourceIntegral`. **Next step:** the repair records it in a code
  comment; the row then moves to the index's Inert section.

  **Inert 2026-12-15, prompt 22** (design §6): both comments are in, prompt 21's at `ComputeTargets/exact_phase.py`
  and prompt 22's at `TkSourceFunctions`' segmented splines. The index row moves to its Inert section.
  Prompt 22 measured what the consumer hands on, now production's: $T$ $1.457\times10^{-4}$ and $dT/dz$
  $2.394\times10^{-4}$ of the envelope at QCD $k = 3\times10^8$, against prompt 19's $1.46$ and
  $2.40\times10^{-4}$.

  **2026-12-16, prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) §1, Q2 and Q12; `g-exact-phase/issues.md` item 3): $G$'s
  consumer, now production's, hands on $1.423\times10^{-4}$ at QCD $k = 3\times10^8$ (prompt 19's
  $1.41\times10^{-4}$), and with $\ln M$ splined $T$ $1.391\times10^{-4}$ and $dT/dz$
  $2.342\times10^{-4}$. On the jump stand-in ($H$ jumping by $2\times10^{-2}$) the unsplit consumer
  errs by $1.8\times10^{-2}$ at re-matched sources and carries the ripple a few intervals into the
  one-piece sources beside a point, decaying by $2-\sqrt3$ per interval. The comment is at
  `GkSourcePolicyData`'s spline.

  **Assigned (2026-12-24):** prompt 31b, which re-takes D8's choice at the new hand-over; the ripple stays accepted until then.

  **2026-12-30, the user:** the ripple stays, and 31b is not to be written (README §3). No prompt holds this row now.

  **Measured again 2027-01-02, prompt 29a** ([record](../../docs/handover/T-DEPTH-AND-STATIONARY-POINTS.md) Q5), at the corrected sound speed: on `QCD_Cosmology` $T$'s part is now $6.5\times10^{-4}$ and
  $dT/dz$'s $1.5\times10^{-3}$, 4.7 and 5.3 times 28a's, at $k = 3\times10^8$ and the same at every depth. `QCD_Consistent` has none. Still Inert.

- **[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]** *(opened
  2026-12-15 by prompt 19, its `issues.md`)* — Under option (d) with R1, $R$ from the stop down
  depends on the junction depth $n$ where a declared point lies in $K$'s band at some $n$ and below
  the junction at others: above the point, $K$'s rippled $\alpha$ is used at one depth and $K_c$'s
  non-oscillatory one at the other. Both are exact phases, and the numerical check holds at every
  $n$. Measured on QCD (reference setting): at the 7 $T$ $k$ concerned, $R$ to $z = 0.1$ differs
  across $n$ by up to $2.16\times10^{-4}$ rad and $\alpha$ at the stop by $5.0\times10^{-4}$, while
  $R_{\rm eff}$ plus the stop's matched $\delta$ agrees to $4.8\times10^{-8}$; at the 11 $G$ $k$, $R$
  differs by $6.89\times10^{-5}$ and that sum does not close ($1.03\times10^{-4}$), which is not
  explained (formed after the runs; log deviation 12). At the other 43 and 39 $k$, $R$ agrees to
  $1.3$–$1.4\times10^{-10}$, though $\alpha$ at the stop only to $2.9$–$3.8\times10^{-10}$, above
  $B$. Prompt 18 had $2.08\times10^{-4}$ and $1.40\times10^{-5}$. **Impact:** the phase handed on
  below the stop is not unique at those $k$. **Next step:** the user's: whether the phase must be
  depth-independent as a function, or only the representation. Records: [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md),
  `out/p5_readings_part3.txt`. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Decided 2026-12-15** (README §7 **D8**): production fixes the junction at $n = 5$, so the
  representation is unique; the dependence is recorded in a code comment. **Still open:** why $G$'s
  $R_{\rm eff} + \delta_{\rm stop}$ does not close across depths. **Next step:** the user's.

- **[20-a-null-point-shifts-ks-states-above-it-by-the-standoff]** *(opened 2026-12-15 by prompt
  20, its `issues.md` item 2)* — $K$'s continuous restart carries $\alpha$ unchanged from
  $u - \sigma$ to $u + \sigma$, while the true $\alpha$ moves by $2\sigma\,d\ln\alpha/dt$ over that
  gap. On the constant-$w$ stand-in, with a null point at $\sigma = 10^{-12}$, the states above it
  differ from an uninterrupted run's by 1.61–1.95$\times10^{-12}$ in $y$ and
  0.83–1.05$\times10^{-12}$ rad in $R$, which is $2\sigma m$; $\alpha$'s jump across the restart
  is at most $2.2\times10^{-16}$. It is the rule prompts 18–19 measured, which the package
  reproduces bit for bit. Shrinking $\sigma$, or adding $2\sigma$ times the mean slope to
  $y_{\rm hi}$, would remove it, at the cost of that bit-identity. **Impact:** an $O(\sigma)$
  offset per point crossed, below the tolerance ($10^{-11}$) and every bar prompts 18–19 used.
  **Next step:** the user's, only if prompt 21's anchors or bars reach $10^{-12}$. Records:
  [`collocation-package/issues.md`](../../docs/handover/collocation-package/issues.md),
  `out/harness_equivalence.txt` §5. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md`
  §1.1.

  **Prompt 21 (2026-12-15)** answered the condition ([`EXACT-PHASE-ADAPTER.md`](../../docs/handover/EXACT-PHASE-ADAPTER.md) §1, Q8): no bar
  there reaches $10^{-12}$; its bars are all $10^{-9}$. In its tests' null-point case the shift is
  $1.67\times10^{-12}$ in $y$ and $9.3\times10^{-13}$ rad in $R$. **Next step:** unchanged, and it
  arises again only where a later prompt's bar reaches $10^{-12}$.

  **Inert 2026-12-17, at the re-plan, on the user's word.** No bar in prompts 22–24 reached
  $10^{-12}$, and none planned does. It is a trap only for a test that asserts $K$'s states above
  a point to $10^{-12}$. The index row moves to its Inert section.

- **[20-adaptivelevins-parent-comparison-tests-need-this-repositorys-history]** *(opened
  2026-12-15 by a follow-up commit to prompt 20)* — Five `AdaptiveLevin` test modules
  (`test_levin_cc_estimate`, `test_levin_end_nodes`, `test_levin_knots`, `test_levin_leaf_values`,
  `test_levin_trust_yardstick`) compare today's `levin_quadrature` with an earlier one: they read
  `AdaptiveLevin/levin_quadrature.py` at a fixed commit of this repository with `git show` and
  execute it under another name. Each of those six sources (4f4f9ed, 50277f3, 5ff8a5e, ca1d8cf and
  d405658, plus the 3f2a36d that `test_levin_global_budget` cites but does not run) has
  `from utilities import format_time` at module scope. The import-boundary test reads the tests'
  own imports with `ast` and cannot see these. **Impact:** `AdaptiveLevin`'s tests still need this
  repository's git history and its `utilities` module, so `AdaptiveLevin` cannot be extracted with
  them as they stand. **Next step:** at extraction, either carry each parent source in as a fixture
  file and drop its `utilities` import, or retire the comparisons whose campaign has closed.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-17), at the re-plan, on the user's word:** to the `AdaptiveLevin` campaign
  (index §1.3). It is the package's extractability, not seam work, and `handover`'s acceptance needs
  §1.1 empty. The entry stays here; its index row moves to §1.3.

- **[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]** *(opened 2026-12-15 by
  prompt 22, its `issues.md` §2)* — The user's option (b) splines $(1+z)\,d\ln M/dz$ and divides
  by $1+z$; in the interior it is far better than a spline of $d\ln M/dz$ (Q5's largest relative
  error at $w = 1/5$ falls from $7.3\times10^{-10}$ to $7.3\times10^{-12}$). In the spline's end
  interval at the top of the WKB region it can be worse: at QCD $k$ index 23, against the adapter's
  exact $d\ln M/dz$, $1.95\times10^{-9}$ against $2.0\times10^{-10}$ per $\omega$. **Impact:**
  below every tight-reference figure; production's $dT/dz$ worst against the tight reference
  improved ($6.018\to5.936\times10^{-8}$ LambdaCDM, $2.403\to2.394\times10^{-4}$ QCD).
  **Next step:** none unless the end intervals are treated together with
  `[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`. Records:
  [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md). Assigned to this
  campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Inert 2026-12-17, at the re-plan, on the user's word.** Its condition, a treatment of the
  spline's end intervals together with `[22-the-consumers-cubic-spline-of-m-…]`, is closed (§4),
  and every figure is below the tight references. The index row moves to its Inert section.

- **[23-q4s-rule-chose-unsplit-where-side-samples-are-up-to-541-times-better-near-a-point]**
  *(opened 2026-12-16 by prompt 23's review; its `issues.md` item 2)* — Q4's rule, fixed in
  `rules.md` before the run, chose the end arrangement for $G$'s consumer in $z_s$ by model-wide
  worsts: $1.42\times10^{-4}$ unsplit and with side samples over QCD's band (both set by the
  representation above the discontinuity at $k$ index 49, where the arrangement does not matter), and
  near a point $6.17\times10^{-6}$ unsplit against $1.54\times10^{-5}$ side, the side figure from
  another cell. Cell by cell, near a point, side samples are better in 18 of the 21 cells with near
  intervals, by up to 541× (QCD $k$ index 37: $1.23\times10^{-6}$ unsplit against $2.28\times10^{-9}$;
  312× at 38, 33× at 40); at QCD $k$ index 40 production's consumer reads $2.32\times10^{-6}$ against
  Part 4's $6.55\times10^{-7}$ for that reason. **Impact:** every such figure is at least 23 times
  below the band's worst, so nothing production hands on is worse than the ripple already accepted;
  but near a point the unsplit spline gives away up to $1.2\times10^{-6}$ that side samples would not,
  and that becomes the floor if the ripple's worst ever falls. Side samples cost a stop: each is an
  object at a source that cannot be a `redshift` row. **Next step:** the user's. Records:
  `docs/handover/g-exact-phase/out/q4_summary.txt`, [`g-exact-phase/issues.md`](../../docs/handover/g-exact-phase/issues.md), the log's orchestrator review. Assigned to
  this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Inert 2026-12-16, on the user's decision:** unsplit stays. Side samples would lower no
  worst-case figure while the ripple of `[19-the-ripple-…]` stands, and each costs a $G$ object at a
  source off the source grid. The reasoning and the per-cell figures are in a code comment at
  `GkSourcePolicyData`'s spline, which names this slug and says when to revisit it: if the ripple's
  floor falls, unsplit's error beside a point (up to $1.2\times10^{-6}$ of the envelope) becomes the
  floor there. The index row moves to its Inert section.

- **[26-depth-cap-unconverges-qcd-group-calls-whose-budget-is-met]** *(opened 2026-12-18 by prompt
  26, its `issues.md` I1)* — On QCD, 96 group calls in prompt 24's Q-a store report `converged`
  False for one reason: a leaf they return is untrusted at `depth_max` = 20
  (`AdaptiveLevin/levin_quadrature.py:6046–6058`), with the budget met (abserr $2\times10^{-8}$ to
  0.771 of the request, median $1.6\times10^{-6}$). All are phase-limited, all in the sub-interval
  below QCD's `T_LO` point ($z = 4.25\times10^7$); 76 of them make `total_converged` False in the 65
  rows of `[24-qcds-re-match-edges-…]` (§4). The 12 re-run have `num_untrusted_regions` 1–4 and
  `num_guard_at_depth_max` 0. In the same sub-intervals 8 converged calls also reach depth 20 and 192
  stop earlier. It bears on `levin-phase-floor` G3's Q4 (iii), decided 2026-12-08 as "a cost guard
  only, kept at 20" on 08's census, where the cap held 1 call of 144,741; here it holds 96 of 10,327.
  **Impact:** no value is wrong (12 of 12 referenced calls within their row's request), but the flag
  is False on QCD rows whose totals are right; consumers read `total_within_request` (the user's
  decision, 2026-12-18). **Next step:** none chosen; a change would be 26R, prompt 26's Q8 (c), a
  production change to `AdaptiveLevin/` with its own rehearsal pair. Records:
  [`qcd-levin/issues.md`](../../docs/handover/qcd-levin/issues.md) I1,
  [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md) Q4, Q5 and Q8. Not assigned.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[26-route-b-cannot-settle-declared-errors-above-1e8-cycles]** *(opened 2026-12-18 by prompt 26,
  its `issues.md` I3)* — On QCD group calls of $2\times10^8$–$4.7\times10^{10}$ cycles,
  `tools/filon_reference.py`'s route B cannot settle a declared error. FCC at resolutions 1 and 2
  disagrees by more than the call's declared error in 18 of 32 calls (scatter 1.2–10.9× the
  declared error, 0.2–6.5% of the value); QAWO for those 18 is projected at 2.6–260 cpu-h a call,
  1,258 cpu-h in all; reference (a), the Levin route at tighter tolerances, repeats production to
  about $10^{-44}$ and is no independent check there. Every reference does settle the call's
  request. **Impact:** it caused prompt 26's §7 stop, ruled by the user a limit of the reference tool;
  any honesty check at the declared-error level above about $10^8$ cycles needs a better reference.
  **Next step:** a route-B reading whose cost does not grow with cycles and that settles below the
  declared error; one option is FCC at a third resolution (`RESOLUTIONS = (1, 2)` today). Records:
  [`qcd-levin/issues.md`](../../docs/handover/qcd-levin/issues.md) I3,
  [`qcd-levin/STOPPED.md`](../../docs/handover/qcd-levin/STOPPED.md). Indexed at
  `docs/OPEN_ISSUES.md` §1.26, beside `[07d-v4-cannot-reference-high-v-levin-leaves]`,
  `[07d-route-a-qawo-cost-scales-with-k-and-span]` and `[07d-leaf-reference-understates-its-own-error]`.

  **Assigned (2026-12-18):** to "Levin accuracy after `levin-phase-floor`", group "reference tools",
  as `issues.md` I3 proposed and the user opened it: it is the same tool's limit as those three.

- **[26-tksourcesegment-getattr-recurses-when-unpickled]** *(opened 2026-12-18 by prompt 26, its
  `issues.md` I4)* — `TkSourceSegment.__getattr__` (`ComputeTargets/TkSourceFunctions.py:1065`)
  reads `self._parent`. When cloudpickle restores an instance, `__getattr__` is called before
  `_parent` is set, and it recurses until `RecursionError`. Seen loading a captured phase-group call;
  `harness26.load_record` guards it for the load only (prompt 26's log, deviation 7). **Impact:** no
  production path unpickles one; any tool that captures and reloads calls whose integrand holds a
  `TkSourceSegment` needs the same guard (`tools/filon_reference.py`'s `call_source` loaders are the
  likely next). **Next step:** a two-line guard in `__getattr__` for `_parent` and for dunder names,
  with a test that pickles one. Records: [`qcd-levin/issues.md`](../../docs/handover/qcd-levin/issues.md)
  I4. Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[15-analytic-rad-is-unconverged-where-the-seam-band-disagrees]** *(opened 2026-12-13 by prompt
  15, its `issues.md` item 2)* — The oracle `analytic_rad` reports itself unconverged on 605 of
  6080 seam-band rows at today's code (938 in A3 v2 as stored), on 307 of the 308 listed rows with
  $\rho > 0.1$ at H7, and on all 42 rows classed D. Its declared `abserr` reaches 342×
  $|{\tt analytic\_rad}|$, and its value at `rtol = 1e-8` differs from A3 v2's at `1e-7` by up to 0.68
  relative (more than $10^{-6}$ on 977 rows). It sits beside `qsi-phase-groups`'
  `[06-analytic-rad-is-computed-at-the-callers-tolerance]` and `levin-refactor`'s
  `[09-abserr-does-not-bound-phase-spline-floor]`; whether it is either is not established.
  **Impact:** where it is unconverged the oracle cannot judge `total`, so the seam band's worst rows
  cannot be scored against it. **Next step:** a reference that converges on those rows. Not
  assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Where it is now (2027-01-01, `constant-w-integral` prompt 02):** the value is
  `ConstantWSourceIntegral.value`, and its flag and bound are columns beside it, `converged` and
  `abserr`. `QuadSourceIntegral` no longer holds either. No value changed, so the issue stands.

- **[03-gk-classification-is-diagnosed-and-ignored]** *(opened 2026-10-25 by prompt 03 (A3), from
  README §2 (p); narrowed in the index the same day by prompt 11)* — `_classify_crossover`
  (`GkSourcePolicyData.py:287-504`) can return `quality = "incomplete"` (`:358`, `:374`, `:390`) or
  `type = "fail"` (`:342-344`), and nothing acts on either. The readers of `quality` are a plot
  label, the summary block, an `incomplete` list used only for a dump, and `_classify_Levin`'s
  early return. `main.py:385` takes the policy for a work item with no test of either field, and an
  `incomplete` route then raises in `build_partition` (`QuadSourceIntegral.py:325-345`). The dump at
  `main.py:3224-3225` is not gated on `--dump-incomplete`, so with the flag unset it raises a
  `TypeError` in a Ray task whose reference is discarded (`:2801-2804`, `:2812-2814`).
  `_classify_crossover` has no test. **On A3 v2, none of these routes was taken:** no `fail` and no
  `incomplete` row among 1160 (11, reproduced by A3). **Impact:** a fail-late contract,
  unenforced and unexercised on the grid that ships. **Owner: B3** (the contract), with B4 (the
  invariant). Measurement: the same `issues.md`, item 3. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-18): prompt 30**, by the user, re-scoping prompt 27. Prompt 27 Part A found the classifier
  decides nothing, so this issue's contract is to be a construction-time coverage assertion, built with the layer's
  replacement once 29 has measured $G$'s geometry, when it is known what that interface must do (the user: "we are
  better off designing the interface when we know what it is supposed to do and how it must work").
  ([`g-policy/READING.md`](../../docs/handover/g-policy/READING.md) §1 Q2, Q3; prompt 27 §8.)

  **Note (2026-12-18, prompt 27 Part B), from Part A's log observations 1 and 2.** Two corrections for prompt 30:
  - **No incomplete-row dump can run today, flag or no flag.** `validate_GkSourcePolicy_work`
    (`main.py:3221-3228`), the "ungated dump" above, is never passed to a `RayWorkPool` (`GkSourcePolicy_queue`
    passes `validation_handler=None`, `:3262-3276`). The gated path (`:3131-3144`) lists only rows that existed
    before the run. `dump_incomplete_GkSourcePolicy` (`:2813-2884`) reads `obj.z_response`, which
    `GkSourcePolicyData` lacks, so it would raise `AttributeError` in a Ray task whose reference is discarded.
    The user: the dump "is there to be switched on if it's wanted"; whether it is repaired, gated or removed is
    30's, with B3.
  - **A `fail` row's comment is false when its numeric region has 1–4 points.** `GkSourcePolicyData.py:421` writes
    "No WKB region and no numeric region" on every `fail`. The top-of-grid rows
    (`[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]`) have a numeric region of 2–4 points, recorded
    beside it as `numeric_spline_points`. B3's refusal must name the geometric reason.

  Prompt 27 Part B deleted `_classify_crossover`'s branches for values other than `"maximize-WKB"`; the lines cited
  above `:470` are unchanged, and the routes this issue names are unchanged.

- **[03-the-g-crossover-is-one-super-horizon-node-on-every-complete-row]** *(opened 2026-10-25 by
  prompt 03 (A3), from its census; not acted on)* — On all 71 `mixed`/`complete` rows of A3 v2,
  `crossover_z` is the same grid node, $3.121867\times10^{15}$, at every $k$ and every
  $z_{\rm response}$, 82 intervals below the grid top.
  - `primary_WKB_largest_z` is the grid top ($2.0636\times10^{16}$) on those rows. So
    `maximize-WKB` takes the first node whose WKB clearance exceeds `CLEARANCE_GOOD` = 0.05, and the
    82 is that clearance in intervals at the top of this grid (ratio 1.0055 on every row).
  - That node is super-horizon at every $k$: 3.11 e-folds outside at $k = 3\times10^8$/Mpc, 4.26 at
    $9.56\times10^7$, more than 5 at every smaller $k$. Numeric $G$ is consumed above it and WKB $G$
    below it.
  - The overlap runs from $z_{e4}$ to the grid top, 8.8–17.0 e-folds, not the half e-fold README
    §2 (q) describes. The half-e-fold band itself carries both representations on all 72 rows, so
    the lever map is not falsified (prompt 03 §7).

  **Impact:** unmeasured, and possibly large for the plan. The seam on the grid that ships is not
  where README §2 (q), B4 and D1 assume it sits. `[03-numeric-g-consumer-spline-is-the-dominant-error-near-the-hand-over]`
  (tolerance-convergence) measures the numeric $G$ spline three to four e-folds inside the horizon,
  where these rows do not consume it. Whether the WKB $G$ is accurate where it is consumed, from a
  super-horizon node down, is not measured here. **Next step:** the user rules whether README
  §2 (q), B4's lever map and D1's scope are re-read on this, before B4 or D1 is written.
  Measurement: [`POLICY-GEOMETRY.md`](../../docs/handover/POLICY-GEOMETRY.md) §3, §5, §6;
  `issues.md` items 4 and 5. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-24 by prompt 29** ([`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md) Q1): at such a crossover the numerical side errs by about $8\times10^{-8}$ on
  LambdaCDM ($2\times10^{-7}$ on QCD) and the phase by about $1.5\times10^{-8}$, medians over $k$. So $G$ on the phase is accurate where these
  rows consume it. The ruling asked for is README §7 **D11**: under it no consumed row is mixed and no crossover is searched
  for. **Assigned (2026-12-24):** prompt 30, whose change closes this.

- **[03-gksource-wkb-holes-above-the-primary-run]** *(opened 2026-10-25 by prompt 03 (A3), from its
  census; not acted on)* — 12 of 1160 `GkSource` rows have a hole in their WKB values with
  $z_{\rm response} \ge z_{e4}$: 11 `numeric` and the `minimal` row. No row has one with
  $z_{\rm response} < z_{e4}$, which is the case `GkSource.py:283-305` warns about. On the `minimal`
  row the hole is what cuts the overlap to 7 intervals: the WKB run ends at $N = 3.507$, the hole is
  at 3.484, and values resume at 3.438. 17 rows have WKB nodes above their primary run.
  **Impact:** small. It explains A3 v2's one `minimal` row, and it says nothing about the
  `complete` rows. Whether a hole is the producer's or the grid's is not measured. **Next step:**
  none until B4. Measurement: `POLICY-GEOMETRY.md` §8; `issues.md` item 6. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-24):** prompt 30b (31a until then).

- **[27-wkb-reference-production-z-init-lambdacdm-is-stale]** *(opened 2026-12-18 by prompt 27 Part B, from Part
  A's log observation 5)* — `ComputeTargets/tests/wkb_reference.PRODUCTION_Z_INIT_LAMBDACDM` is
  $2.0636395964161516\times10^{16}$. At `e59d650ef`, `_solve_horizon_exit(LambdaCDM, k = 3\times10^8, -5)` gives
  $2.0636395964154036\times10^{16}$, a relative difference of $3.6\times10^{-13}$. The comment above it
  (`wkb_reference.py:99-100`) says both constants "reproduce to the digits below on this tree"; the QCD constant does.
  The version-2 source grid built at the constant has 1740 nodes but digest `9ccf7e6a`, not A3 v2's `8d1d43b6`, which
  the solver's value gives. **Impact:** a figure taken at the constant is taken on a grid that differs from
  production's in its node values, not its count. The `tolerance-convergence` scripts that import the constant were
  run on the tree that wrote it, and are records. Which change moved the solver's value is not established.
  **Next step:** find the change; then either recompute the constant, with a test that it equals the solver's value,
  or replace it by a call. Not assigned. Measurement: [`g-policy/READING.md`](../../docs/handover/g-policy/READING.md)
  preamble; Part A's log, deviation 3. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **2027-01-02, prompt 29a:** a difference of this size cost it 40 calls. LambdaCDM's response grid built two ways differs by up to
  $3.5\times10^{-13}$, and code that looks a response up by exact value fails between them. The two QCD cosmologies' grids are equal.

- **[27-the-default-lambdacdm-grid-stores-unconsumed-fail-rows]** *(opened 2026-12-18 by prompt 27 Part B, from
  Part A's log observations 6 and 4)* — On `main.py`'s default LambdaCDM grid, `_classify_crossover` writes a
  `fail` `GkSourcePolicyData` at the top response node of every $k$: 50 rows. `winnow(12)` anchors the response grid
  at the lowest source node, so the top response node has $(N-1) \bmod 12 + 1$ source nodes at or above it, all
  super-horizon with no WKB data. When that is below `MIN_SPLINE_DATA_POINTS` = 5, the row is `fail`. $N = 1778$
  gives 2. The same arithmetic gives the 3 `fail` rows on prompt 24's QCD stores ($N = 1468$) and **explains the 7
  `fail` rows of verification 5.5's 462-row store** ($N = 784$, 7 $k$), which `POLICY-GEOMETRY.md` §2 (`:352`)
  left "unexplained". That record is another prompt's and is not edited. `main.py` builds a `QuadSourceIntegral`
  only for responses strictly below `z_source_sample[10]` (`main.py:3296-3304`), so no such row is ever consumed.
  **Impact:** none on a computed value. Every run at the defaults stores the rows and prints them in its statistics,
  and a refusal placed where `fail` is detected would fire on them (READING.md §3.4). **Next step:** decide with B3
  whether the response grid stops below the top source node, the policy stage skips responses the integral will not
  read, or the rows stay and are labelled. Measurement:
  [`g-policy/READING.md`](../../docs/handover/g-policy/READING.md) §1 Q3, §3.1–§3.2. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-18): prompts 29 and 30**, by prompt 27 §8.5, on the user's re-scope: 29 measures $G$'s
  geometry, of which this row's coverage is part, and 30 designs B3's construction-time assertion, which must not
  fire on a row nobody reads.

  **Narrowed 2026-12-24 by prompt 29** ([`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md) Q2): the 50 rows fail under every arrangement measured, and none is
  consumed. By D7 a row $G$ cannot represent stops the run, so 30's check must be on consumed rows only.

- **[27-classify-levin-builds-the-wkb-phase-twice]** *(opened 2026-12-18 by prompt 27 Part B, from Part A's log
  observation 7)* — `_classify_Levin` (`GkSourcePolicyData.py:313`) builds the WKB phase for its diagnostic
  `Levin_z`, as `_create_functions` does again for the consumer (`:825`). **Impact:** cost only, once per
  `GkSourcePolicyData`; no value depends on it, since `Levin_z` is a diagnostic (Part A, §0.1 item 2). Not
  measured. **Next step:** goes with `Levin_z` and `Levin_threshold`, whose future is prompt 30's.
  Measurement: none; prompt 27's log, Part A observation 7. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-18): prompt 30**, by prompt 27 §8.5, with `Levin_z`, which prompt 27 §8.2 leaves to 30.

- **[28-the-wkb-rows-keep-the-two-stage-phase-builds-fields]** *(opened 2026-12-18 by the user, at prompt 28's §0.1 stop; not by
  prompt 28's agent)* — Both WKB producers still fill the fields of the two-stage phase ODE, which
  `GkTk-remedial` prompt 06 removed and handover prompt 23 retired with `WKB_phase_function`:
  - **`stage_1_data` and `stage_2_data`** are now cost bookkeeping under the old names: stage 1
    is the Kummer solve's time, steps and problem calls, and stage 2 the sample pass's time and
    sample count (`TkWKBIntegration.py:330`, `GkWKBIntegration.py:261`). Each factory keeps twelve
    `stage_*` columns for them (`ObjectFactories/TkWKBIntegration.py:257`,
    `ObjectFactories/GkWKBIntegration.py:251`);
  - **$T$'s `friction_data`** is always empty (`TkWKBIntegration.py:346`), its factory keeps six
    `friction_*` columns and `friction_solver_serial` for it, and `friction_solver_label` repeats
    the phase solver's label (`:348`). The stored per-sample friction $F$ is read only to check
    the table against the datastore (`TkSourceFunctions.py:535`);
  - helpers in `LiouvilleGreen/WKBtools.py` that the file itself marks "not used by production"
    (`:58`), and docstrings that still describe `WKB_phase_function` and `phase_residual` as the
    route (`ObjectFactories/TkWKBIntegration.py:9–24`).

  Only the factories and two tests (`test_tk_wkb_phase.py:752`, `test_gk_wkb_phase.py:820`) read
  the `stage_*` fields; no production value does. This list is what a short search found on
  2026-12-18, not an audit. **Impact:** no value. Names that describe a solve that no longer
  happens, and columns that are always empty, mislead every reader of the producers and the stores.
  A schema change costs nothing to rebuild. **Next step:** prompt 34 audits the producers, the
  factories, `LiouvilleGreen/` and their tests for everything the two-stage ODE and the residual
  phase $\rho$ left. It removes each item, or renames it for what it now holds. Measurement: none.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-18): prompt 34**, by the user: "assign the stage 1/2 cleanup, and any other
  unused infrastructure from the old phase build, into a separate prompt of its own". It shares the
  two producers with 30 (the guard at `TkWKBIntegration.py:522`, the stop window), so the order of
  30 and 34 is set when 34 is written. It lands before 32.

**Assigned here, held on another board:**

- **[03-a-sigkilled-drivers-gcs-server-deadlocks-in-shutdown]** — *opened 2026-10-19 by
  `rrk-v020-adoption` prompt 03, narrowed by its prompt 04, **held by that board**
  ([`../rrk-v020-adoption/IMPLEMENTATION_STATE.md`](../rrk-v020-adoption/IMPLEMENTATION_STATE.md)
  §3), and assigned to this campaign by the user on 2026-10-19, since it owns the A3 v2 launch.* After
  a `SIGKILL` of a build's driver, Ray's GCS server can be left reparented to pid 1, stuck in its own
  shutdown, where a `SIGTERM` cannot end it; until it is gone the rehearsal lock cannot be released.
  Seen at R3's `hardkill-a` (Ray 2.43.0), and again on 2026-10-25 at `py313-venv` 01's (Ray 2.59.0,
  the same stack, alive about 1 h 56 m until a person's `SIGKILL`); the other board holds both
  measurements. `CLAUDE.md` rule 5 has the manual step (after `end`, a person
  checks `ray-processes` and ends a GCS server still listed with `kill -KILL <pid>`); A3 v2's
  inheritance is `docs/rrk-v020-adoption-verification.md` §3.5. **What is left here** is the cause
  and any fix: for example a parent-death watch on the GCS server in
  `docs/handover/quadsource_atol_sweep.py`, or a report to Ray. Not yet scheduled; the user may not
  take it up at once. The entry and its measurements stay on the other board, which is right where
  the two differ; indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[25-the-g-term-and-the-stored-rows-grow-with-x-resp]** *(opened 2026-12-18 by prompt 25)* —
  on the realistic fixture with production's producers, two things grow almost in proportion to
  $x_{\rm resp}$ over A2's ladder, 980 to $10^8$:
  - **the stored rows' error against the exact solution (Part A's (a)):** $T$ per envelope,
    $2.5\times10^{-13}$ at 980 to $3.75\times10^{-8}$ at `together` $10^8$; $G$ per amplitude,
    $2.8\times10^{-13}$ to $1.69\times10^{-8}$. Overall, $(1.8$–$4.5)\times10^{-16}\,x_{\rm resp}$;
  - **the residue's `G` term $A_G$:** slope $+0.94$ (`together`), $+0.91$ (`T-first`) and $+1.07$
    (`q-smooth`) in $\log\lvert A_G\rvert$ against $\log x_{\rm resp}$. It reaches
    $-2.74\times10^{-9}$ in $N$ at `together` $10^8$ and $-7.6\times10^{-9}$ at `q-smooth`
    $10^7$, and is 0.13–0.31 of (a) for $G$ on `together`.

  The rate is a few ulp of a phase of size $x_{\rm resp}$. At these rungs it cannot be separated
  between the producer and the exact reference, since both carry such a phase in double
  precision. `Tphase` and `Tamp` do not grow ($\le2.9\times10^{-10}$ of the scale, no trend).
  **Impact:** none measurable to $10^8$, where $A_G$ is $10^{-5}$–$10^{-4}$ of the `f` and `Tnum`
  terms. Production reaches $x\sim4\times10^{12}$, where a proportional continuation would no
  longer be negligible. That is not measured, and is not extrapolated here.
  **Next step:** separate the reference's share from the producer's at $10^8$, with an
  extended-precision exact phase. Then measure $A_G$ or (a) beyond $10^8$ on a fixture that
  reaches it. That belongs with the $G$ geometry, prompt 29, or with a prompt of its own.
  [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8.0 (6), §8.5. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]** *(opened
  2026-12-20 by prompt 28, its `issues.md` I1)* — On QCD at $k = 3.696\times10^5$, the maximum #2
  ($x_T = 9.10$) puts the declared point $z = 1.1872\times10^{10}$ in the first grid interval below
  the stop, with no interval above it inside the WKB band. Read through `TkSourceFunctions`, the
  representation's $dT/dz$ there is $2.51\times10^{-6}$ of $M\omega$, 10 times prompt 18's bar.
  Its $T$ is $3.4\times10^{-9}$, inside the bar. Every other newly-in-band point, at every stop, is
  $\le 4.1\times10^{-8}$ ($dT/dz$) and $\le 5.9\times10^{-9}$ ($T$) on its interval.
  **Impact:** only if the decision moves the stop to #2 or shallower; it is one $(k, \text{stop})$
  of 450. **Next step:** read the consumer's switch-node and overlap nodes against the point's
  standoff there, and say whether the stop–point distance needs a rule of its own. Prompt 30 if the
  window moves. [`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md) Q4 and §3 (b);
  [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I1. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.
  **Narrowed 2026-12-22 by prompt 28a** (table A.4e), over 24 points and 50 $k$. The case is unchanged at
  the maximum #2, and recurs in kind once: QCD $k = 4.287\times10^6$ at $N = 1$, where no sample of the
  representation falls in the interval, so its size is not known. One new case has an interval above the
  point: $k = 2.626\times10^6$ at $N = 0.5$, $7.91\times10^{-7}$, 3.1 times the bar. Every other newly-in-band
  point is at most $4.34\times10^{-8}$. **It does not occur at the minimum #1 or at $N = 1.5$**, the place
  chosen in README §7 D10. It stays open until prompt 30 fixes the place.

- **[28-the-b02-target-is-farther-from-e-than-its-own-o1x-at-x-980]** *(opened 2026-12-20 by
  prompt 28, its `issues.md` I2)* — At $b = 0.2$, $N = 3.5$, E is within the Domènech target's
  $O(1/x)$ at 12 of 16 rungs. It is outside both the $b = 0$ figure and $1/(c_s\min(u,v)x)$ at:
  - `together` 980, by $1.4\times$;
  - `T-first` 980, by $33\times$ ($|N_E + K| = 4.0\times10^{-2}$);
  - `q-smooth` 980, by $1.4\times$;
  - `T-first` $10^5$, by $3.2\times$.

  **Impact:** none on $D$, $A_i$ or $B_i$, since the reference cancels. E at $b = 0.2$ is
  certified by nothing at those four rungs. **Next step:** say whether the excess is the target's,
  the head's quadrature, or E's. A $b = 0.2$ reference exact at finite $x$ would settle it.
  [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I2. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28-q-smooths-f-term-does-not-move-with-the-t-depth]** *(opened 2026-12-20 by prompt 28, its
  `issues.md` I3)* — `terms.md` predicted $|A_f| \propto x_T^4$ at fixed density. On `q-smooth`,
  $|A_f(N)|/|A_f(3.5)|$ is 0.91–1.4 over all eight depths at $b = 0$, and 0.55–1.3 at $b = 0.2$,
  across a factor of $10^3$ in $x_T^4$. On `together` and `T-first` it scatters around the
  prediction. **Impact:** on `q-smooth` the stop's depth does not move $A_f$. $D$ there is bounded
  by `Tnum`, and least at $N = 2.5$–3.25 on 9 of 10 rungs. **Next step:** locate `q-smooth`'s
  $A_f$ in $z$; the prediction's basis puts it at the bottom of the smooth region, and it is not
  there. [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I3. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.
  **Narrowed 2026-12-22 by prompt 28a: it does move, but only above $N = 1.5$** (table B.6). The median of
  $|A_f(N)|/|A_f(3.5)|$ over the five rungs is 0.99 ($b = 0$) and 0.97 ($b = 0.2$) at $N = 1.5$, 0.78 and 0.83 at
  1.25, and 0.081 and 0.046 at 1.0. So its source is an error that leaves the numerical region only when
  the hand-over is between $N = 1.5$ and 1.0. **Still open:** where in $z$ it is.

- **[28-the-2theta-self-fit-reads-1e-7-to-8e-4-at-some-qcd-k-at-every-stop]** *(opened 2026-12-20
  by prompt 28, its `issues.md` I4)* — Prompt 18's $2\theta$ self-fit for $K$'s admixture reads
  $\le 1.3\times10^{-13}$ on LambdaCDM. On QCD it reads:
  - $1$–$5\times10^{-7}$ at $k = 1.37$–$5.94\times10^6$;
  - $6$–$8\times10^{-4}$ at $k \ge 9.56\times10^7$;
  - $\le 3\times10^{-10}$ elsewhere.

  The figure is the same at every stop of a $k$; $\max(\delta_j, B) \le 1.7\times10^{-10}$. At those
  $k$ the fit's window ends at QCD's declared point $1.1872\times10^{10}$ or $8.6448\times10^{11}$.
  (c)'s $T$ error there ($4\times10^{-9}$–$6\times10^{-8}$) is far below what an admixture of
  $10^{-7}$ would give. **Impact:** what the fit reads there is not established; as a measure of
  $K$'s start error it is not usable on QCD near a declared point. It does not vary with depth.
  **Next step:** fit over a window that stops one standoff above the point, and read the residual's
  frequency content. [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I4.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

- **[28-the-dt-dz-control-is-12-to-21-percent-above-prompt-23s-q12]** *(opened 2026-12-20 by prompt 28 on the user's word, its
  `issues.md` I5)* — Part A's control of prompt 23's Q12 at today's stop agrees in $T$ to four
  figures, but in $dT/dz$ reads $2.02\times10^{-9}$ against $1.797\times10^{-9}$ (LambdaCDM,
  $k = 2.67\times10^5$, 1.12×) and $2.83\times10^{-4}$ against $2.342\times10^{-4}$ (QCD,
  $3\times10^8$, 1.21×). `TkSourceFunctions.py` is unchanged since prompt 23's `1f53628bb`, and
  `TkWKBIntegration.py` and `exact_phase.py` changed only in an error message and a cache key, so
  the difference is in what is measured, not in the code. Not investigated. **Impact:** none on the
  record's verdicts; the control is unreconciled. **Next step:** read (c) in $dT/dz$ on prompt 23's
  own band and point set at the same two $k$.
  [`T-STOP-DEPTH.md`](../../docs/handover/T-STOP-DEPTH.md) Q7;
  [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I5. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28-which-outputs-a-record-keeps-is-not-decided]** *(opened 2026-12-20 by prompt 28 on the user's word, its `issues.md`
  I6)* — On the user's answer, prompt 28 copied its runs' `cells/` into `out/`, taking
  `docs/handover/t-stop-depth/out/` from 47 MB to 104 MB. The user: "for now, move the cells into `out/`. We should revisit the question of which outputs should be kept, though, so that we are not pointlessly storing data". No rule says which of a
  registered run's outputs a record keeps. **Impact:** repository size, and a convention later
  records inherit; nothing in the tree is wrong. **Next step:** the user decides what a record keeps
  (checkpoints, `cells/`, logs) and whether this record's `out/` is trimmed to match.
  [`t-stop-depth/issues.md`](../../docs/handover/t-stop-depth/issues.md) I6. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28a-the-stop-search-jumps-its-window-where-omega-is-small]** *(opened 2026-12-22 by prompt 28a, its
  `issues.md` I1)* — `find_phase_extremum` steps by a sixteenth of a cycle of $\omega_{\rm eff}$, so where
  $\omega_{\rm eff}$ is small one step can exceed the window. Started from $z_{e0}$ it raises at 100 of 100
  $(\text{model}, k)$. From $z_{e1}$ it misses the first maximum at six QCD $k$, $5.05\times10^6$ to
  $1.14\times10^7$: at four it raises, and **at two it returns a deeper maximum with no error**. At three
  of the four, formatting the error message raises a `TypeError` that hides the reason.
  **Impact:** none today; the window starts at $z_{e3}$, and today's stop is reproduced at 100 of 100.
  **Next step:** prompt 30, if anything still searches from there: bound the step, and make the message
  safe when no sample was taken. A fixed-depth stop (README §7 D10) would not search for $T$.
  [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) §3.1;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I1. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-24):** prompt 30a, where a fixed depth retires the search.

- **[28a-t-and-g-share-one-top-efolds]** *(opened 2026-12-22 by prompt 28a, its `issues.md` I2)* —
  `exact_phase.TOP_EFOLDS` is one constant read by both sectors' solves, with no recorded reason for
  sharing it. It is in the lookup key of both sectors' WKB rows. At top 0 the code reads
  `z_exit_subh_e0`, which production does not store: depth 0 is `z_exit`. **Impact:** raising the top for
  $T$, which $N = 1.5$ needs (to 1 as the code stands, which takes whole numbers only), recomputes every
  $T$ and $G$ WKB row. No value below $z_{e2}$ moved, for $T$
  on production's models and for both sectors on the fixture; $G$ on production's models was not
  measured. **Next step:** prompt 29 measures $G$ at a raised top; prompt 30 derives each
  sector's top from its declared depth, 1.5 for $T$ (README §7 D10). [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) §4.1;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I2. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-24 by prompt 29** ([`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md) Q3): on production's models $G$'s exact phase solves with its top at 1, 0 and
  $-1$ at 50 of 50 $k$, and no value below $z_{e2}$ changes. The declared depths are now $T$ 1.5 (D10) and $G$ 0 (D11), so the two
  tops differ and 30 must separate them.

  **Assigned (2026-12-24):** prompt 30a.

- **[28a-the-consumers-omega-is-worst-at-its-first-node]** *(opened 2026-12-22 by prompt 28a, its
  `issues.md` I3)* — The consumer's $\omega$ comes from the derivative of its $\phi$ spline. Its largest
  error is mostly at the switch node, the spline's end, and grows towards the horizon: on LambdaCDM the
  median is $7.9\times10^{-9}$ of $\omega$ at today's stop, $3.77\times10^{-7}$ at $N = 1.5$ and
  $1.12\times10^{-5}$ at $N = 0$. The exact phase evaluated directly is good to $1.55\times10^{-9}$ in
  $dT/dz$ there. **Impact:** it sets the representation's error in $dT/dz$, and with it how shallow the
  hand-over can go; at $N = 1.5$ the bar still holds at 50 of 50 $k$ on LambdaCDM.
  `[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]` is the same end effect in another
  spline. **Next step:** prompt 30: read it on a refined grid, and against $\omega$ taken from the exact
  phase's own samples. [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) Q4;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I3. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-24** (a plan check, [`plan-checks-2026-12-24/`](../../docs/handover/plan-checks-2026-12-24/), 25 $k$ a model): a spline of the stored exact rate, read with no
  derivative, has a worst error of 3 to $5\times10^{-9}$ at $N = 1.5$ on LambdaCDM against $3.8\times10^{-7}$ today, and
  $1.1\times10^{-7}$ against $1.4\times10^{-6}$ on QCD (medians). Beside QCD's discontinuity it does not help: the worst $k$ stays
  near $3\times10^{-4}$. **Next step:** make that change. **Assigned (2026-12-24):** prompt 30a.

- **[28a-tphase-passes-prompt-25s-level-on-q-smooth-at-shallow-depth]** *(opened 2026-12-22 by prompt
  28a, its `issues.md` I4)* — On the fixture's `q-smooth` rungs, `Tphase` is above prompt 25's level at
  $N = 0.75$ to 1.25 ($b = 0$) and 0.5 to 1.25 ($b = 0.2$), by up to 22.8 times. `Tamp` is above its own at
  $b = 0.2$, $N = 0.5$ and 1.0, by up to 2.25 times. Both stay below on `together` and `T-first`.
  **Impact:** it sets the largest $|D|$ at those depths ($1.37\times10^{-5}$ at $b = 0.2$, $N = 1.0$, where the
  median is $6.37\times10^{-10}$). At D10's $N = 1.5$ no verdict is above; one, at `q-smooth` 980 and
  $b = 0.2$, is undecided at the level itself. None of the 16 Filon references is on `q-smooth`.
  **Next step:** split `Tphase` into the phase and $\omega$ on `q-smooth`, and reference one of its calls.
  [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) Q6;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I4. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]** *(opened 2026-12-22 by prompt 28a, its
  `issues.md` I5)* — On QCD, where the numerical region contains $z = 8.6448\times10^{11}$, the consumer's
  $dT/dz$ and $f$'s spline are worst in the grid interval beside it. The medians are $1.93\times10^{-6}$ and
  $1.66\times10^{-5}$ at the minimum #1, and $1.50\times10^{-6}$ and $1.24\times10^{-5}$ at $N = 1.5$.
  **Impact:** no hand-over between the minimum #1 and $N = 0$ removes it, nor does refining the grid near
  the hand-over. It is why QCD's figures do not single out a depth. **Next step:** prompt 30: say whether
  the consumers' numerical-side splines should be split at a declared point, as the representation's
  pieces are, with `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`.
  [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) Q3, Q5;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I5. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-24):** prompt 31b; 29a re-reads it at the corrected sound speed.

  **Re-assigned (2026-12-31):** prompt 29a alone, since 31b is not to be written. It is not one of the ripples the user accepted.

  **Narrowed 2027-01-02** by 29a ([record](../../docs/handover/T-DEPTH-AND-STATIONARY-POINTS.md) Q6), at $N = 1.5$ and the corrected sound speed. On `QCD_Cosmology` a declared point sets $f$'s worst at 25 of 50 $k$, and where $T$
  starts sets it at 24. On `QCD_Consistent`, which declares none, where $T$ starts sets it at 47. Splitting the numerical side's splines at the
  points would halve $f$'s median ($6.9\times10^{-6}$ to $3.6\times10^{-6}$) and take $dT/dz$'s from $1.9\times10^{-6}$ to $6.1\times10^{-8}$; at no $k$ is it worse. **Next step:** whether to split them, which
  concerns `QCD_Cosmology` alone. No longer assigned.

- **[28a-compute-refuses-a-hand-over-above-the-turning-point]** *(opened 2026-12-22 by prompt 28a, its
  `issues.md` I6)* — `TkWKBIntegration.compute()` raises where the Liouville–Green
  $\omega_{\rm eff}^2 < 0$ at the hand-over: every $k$ at $N \le 0.75$, and QCD $k = 6.998\times10^6$ at $N = 1$. The
  exact phase, which is what is stored, solves at all of them. **Impact:** none at $N = 1.5$, which is
  clear of it at every $k$ on both models. The user prefers to stay away from the region "without making
  that an immutable piece of dogma" (README §7 D10). **Next step:** only if a hand-over is placed there:
  say what the check protects now. [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md) §3;
  [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I6. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

- **[28a-g-seed-comment-no-longer-describes-the-fixture]** *(opened 2026-12-22 by prompt 28a, its
  `issues.md` I7)* — The comment on `G_SEED_EFOLDS_SUBH` says it makes both factors of the fixture hand
  over at one depth. In prompts 28 and 28a $T$ moves and $G$ stays at 3.5, on purpose. **Impact:** a
  misleading comment; no value depends on it. **Next step:** correct it when prompt 29 or 30 settles
  $G$'s depth. [`t-hand-over-place/issues.md`](../../docs/handover/t-hand-over-place/issues.md) I7.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-24:** $G$'s depth is settled at $N = 0$ (README §7 D11), which is not $T$'s, so the comment's premise goes.
  **Assigned (2026-12-24):** prompt 30.

---

## 4. Resolved issues

Closed by prompt 29a, 2027-01-02:

- **[29-shallower-hand-overs-bring-more-stationary-points-into-the-phase-region]** *(opened 2026-12-24 by prompt 29, its
  `issues.md` I4)* — `G+q+r` is stationary once where $k < c_s(q+r)$: the Kohri–Terada resonance. With $T$ at $N = 1.5$ and $q = r$
  the point falls in the all-phase region for $k/(c_s(q+r))$ from 0.870 to 1, against 0.996 to 1 at today's hand-over. The
  integrator's guard (`levin-phase-floor` 07) located the point in every call tried, and those checked against references were
  within their declared errors. **Impact:** how many production $(k, q, r)$ gain a point at D10's and D11's places is not
  measured, nor whether their declared errors hold. **Next step:** count them on LambdaCDM and QCD, and take references on a
  sample. [`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md); [`g-hand-over-place/issues.md`](../../docs/handover/g-hand-over-place/issues.md) I4. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-12-24):** prompt 29a.

  **Closed 2027-01-02 by prompt 29a.** Both questions are answered ([`T-DEPTH-AND-STATIONARY-POINTS.md`](../../docs/handover/T-DEPTH-AND-STATIONARY-POINTS.md) Q7, Q8, Q10). At $T$ 1.5 and $G$ 0 the triangles with an early
  point, of 5,133, go from 0 to 279 (LambdaCDM), 176 to 460 (`QCD_Consistent`) and 285 to 479 (`QCD_Cosmology`); 2,371 have a late point on each, at
  either place. Of 120 sampled calls 114 declared errors are confirmed, 5 undecided and 1 missed, all six on `QCD_Cosmology`. The sample was drawn by class, so it gives no rate.
  What it found goes on as `[29a-a-levin-call-ending-at-a-declared-point-…]` and `[29a-one-declared-error-fails-by-ten-times-…]`.

Closed by prompt 27 Part B (C2), 2026-12-18:

- **[03-gksource-policy-accepts-a-value-that-raises]** *(opened 2026-10-25 by prompt 03 (A3), from
  README §2 (o) item 1; indexed since 2026-09-19 as "none yet")* — `GkSourcePolicy` accepts
  `numeric_policy = "maximize-numeric"` (`MetadataConcepts/GkSourcePolicy.py:6`, checked at
  `:25-30`). The value persists and joins `GkSourcePolicyData`'s key, and `_classify_crossover`
  raises on it (`ComputeTargets/GkSourcePolicyData.py:472-475`): it branches only on
  `"maximize-WKB"` (`:457`) and `"minimize-WKB"` (`:465`), and the latter fails the constructor's
  check. So the branch at `:465-470` cannot be reached by any constructible value. The raise fires
  only on a `mixed` row with a non-empty band, inside a Ray remote. **Impact:** latent; every caller
  passes `"maximize-WKB"` (`main.py:4321-4344`, `extract_QuadSourceIntegral_data.py:1189-1197`,
  `config/defaults.py:190-202`), and only the fixture store writes `"maximize-numeric"`
  (`StoreFixtures/real_store_fixtures.py:464`, `:480`). **Owner: C2.** Measurement:
  [`a3-v2/policy-geometry/issues.md`](../../docs/handover/a3-v2/policy-geometry/issues.md) item 1.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-18 by prompt 27 Part B (C2), on the user's decision (prompt 27 §8.1).** `"maximize-numeric"` left
  `_allowed_numeric_policies`, which is now `["maximize-WKB"]`, and `_classify_crossover`'s `"minimize-WKB"` branch
  and its `raise` were deleted: what `"maximize-WKB"` computes is unchanged, and
  `ComputeTargets/tests/test_gk_crossover_pinned.py` pins `crossover_z` bit for bit on six hand-built `GkSource`s,
  written and passing before the change. `ObjectFactories/GkSourcePolicy.py` now stores the value the constructor
  accepts. The fixture's row took `"maximize-WKB"`, and stays distinct by `Levin_threshold`. No production key or
  value moved, so no rehearsal pair ([`state/predictions.md`](../../docs/handover/g-policy/state/predictions.md)).
  Tests: `ObjectFactories/tests/test_policy_vocabulary.py`.

- **[03-quadsource-policy-vocabulary-differs]** *(opened 2026-10-25 by prompt 03 (A3), from README
  §2 (o) item 2)* — `QuadSourcePolicy` spells the value `"maximize_numeric"`
  (`MetadataConcepts/QuadSourcePolicy.py:6`), a third spelling beside `"maximize-numeric"` and
  `"minimize-WKB"`. Nothing reads the field, though it keys `QuadSourceIntegral`. Both constructors
  reassign the offending value to the default before formatting their warning
  (`GkSourcePolicy.py:25-30`, `QuadSourcePolicy.py:60-65`), so the warning prints the default.
  **Impact:** none on a run today. **Owner: C2.** Measurement: the same `issues.md`, item 2.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-18 by prompt 27 Part B (C2).** `QuadSourcePolicy`'s vocabulary is `["maximize-WKB"]`, spelled as
  `GkSourcePolicy`'s; `"maximize_numeric"` is gone. Both constructors now call `accepted_numeric_policy`, whose
  warning names the rejected value and then the default it substitutes, and both factories store the accepted value.
  Tests: `ObjectFactories/tests/test_policy_vocabulary.py`, each mutated and seen to fail (prompt 27's log).

Closed by prompt 25, 2026-12-18:

- **[13-the-tlg-term-depends-on-the-levin-subdivision]** *(opened 2026-10-27 by prompt 13, B2)* —
  on the realistic fixture the contribution of the Liouville–Green closed forms (`T.omega`,
  `T.dlnM_dz`, term `TLG`) to the seam's residue depends on what else in the cell is realistic,
  and the dependence follows the Levin driver's subdivision.
  - **The interactions.** On every `q-smooth` rung the add-one interaction $\sum A_i - D$ is
    0.50–0.62 of the largest single term, while the remove-one sum matches $D$ to
    $\le1.3\times10^{-7}$. On `together` at $10^5$, $10^7$ and $10^8$, $G$'s remove-one term is
    $-1.1\times10^{-5}$, $+4.05\times10^{-5}$ and $+8.8\times10^{-6}$, where its add-one term is
    $\le1.6\times10^{-9}$.
  - **The pairs.** A post-run probe of pairwise hybrids (`docs/handover/b2/out/probe_pairs.txt`)
    puts both interactions in pairs with `TLG`. At `q-smooth` 980 the interaction of `TLG` with
    `G` is $-3.674\times10^{-5}$ and with `Tnum` $-3.679\times10^{-5}$. At `q-smooth` $10^7$ both
    are $+5.381\times10^{-5}$. At `together` $10^7$, `TLG`×`G` is $+4.050\times10^{-5}$. `TLG`×`f`
    and `TLG`×`Trep` are 0, and every pair of `G` with a term other than `TLG` is
    $\le3\times10^{-11}$.
  - **The common thing.** `G` and `Tnum` share only one effect on the cell: each raises its Levin
    region count from 9–20 to several hundred (`q-smooth` 980: E′+TLG 10 regions, R−TLG 674).
  - **A plausible mechanism, not demonstrated.** The driver's phase derivative for $T$ is
    `omega`, the Liouville–Green closed form. The phase it oscillates with is the stored one,
    which on this fixture is the exact Bessel phase. If the two differ by the Liouville–Green
    truncation, the Levin result depends on how finely the range is cut.

  **Impact:** on this fixture, `TLG`'s per-term value is not well defined on `q-smooth`, and $B_G$
  on `together`'s upper rungs is an interaction. [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md)
  §4.6 reports them jointly. Whether production has the effect, and how large it is, is not
  measured: production's stored $T$ phase comes from its own WKB integration, not from a closed
  form, so its consistency with `omega` may be better or worse than the fixture's. E1, E2 and
  anything else that scores a per-term budget at the seam meets it. **Next step:** test the
  mechanism directly. Re-run E′+TLG at `q-smooth` 980 with the Levin phase derivative taken from
  `phase.theta_deriv` instead of `omega` (a hybrid that changes only the derivative), and with a
  forced fine subdivision. If either brings `TLG`'s add-one term to its remove-one value, the
  mechanism is confirmed. Then measure the stored phase's consistency with `omega` on real
  `TkWKBValue` rows. [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.6. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-10-27, from the laptop (the mechanism confirmed; on the fixture an artefact).**
  An in-process probe on B2's recorded cells (`docs/handover/b2/scripts/probe13.py`, outputs in
  `docs/handover/b2/probe13/`) formed $A_{\rm TLG}$ and $B_{\rm TLG}$ three ways at four places:
  - **as B2 ran it** (Levin's $T$ derivative $\omega(1+z)$): $A-B$ = $+3.68\times10^{-5}$
    (`q-smooth` 980), $-5.38\times10^{-5}$ (`q-smooth` $10^7$), $-4.05\times10^{-5}$ (`together`
    $10^7$), $+9.8\times10^{-10}$ (`together` 980), reproducing the run;
  - **with Levin's $T$ derivative taken from the phase it oscillates with**
    (`phase.theta_deriv`, $\omega$ still in the integrand's $b=(1+z)M\omega$): $A-B$ is
    $4\times10^{-16}$, $3\times10^{-14}$, $-3.6\times10^{-10}$ and $9.8\times10^{-10}$, against summed
    declared errors of $2\times10^{-10}$–$6\times10^{-8}$. The interactions vanish;
  - **with no derivative supplied** (`LEVIN_USE_THETA_DERIV = False`, the driver differentiates
    $\theta$ itself): at the two `q-smooth` places $A_{\rm TLG} = B_{\rm TLG}$ to $5\times10^{-14}$, at
    the same values as the phase arm ($+1.7843\times10^{-5}$, $-3.6498\times10^{-5}$). The two
    `together` places did not finish inside the probe's 40-minute limit.

  So the mechanism is the one proposed. The Levin driver is handed $T$'s phase derivative from
  `omega`, the Liouville–Green closed form, while it oscillates with the stored phase. Where the
  two disagree, its result depends on the subdivision, and its error estimate cannot see it.
  **On B2's fixture they disagree by construction:** the realistic $T$'s stored phase is the exact
  Bessel phase (`closed_form_residual`), while `omega` and `dlnM_dz` are Liouville–Green.
  **Production is consistent by construction:** `TkWKBIntegration` stores
  $\theta_T = -[k\,\tau_s + \rho_T]$, with $\rho_T$ tabulated from the same $\omega_{\rm eff}$ that
  `TkSourceFunctions.omega` returns, and `PrimitivePhase.theta_deriv` is $k\,c_s/H$ in closed form
  plus the $\varphi$ spline's derivative. Production's mismatch is that spline's derivative error
  alone, not measured here.

  **What it changes in B2's numbers.** With the derivative consistent, `together` 980 has
  $A_{\rm TLG} = B_{\rm TLG} = -4.07\times10^{-5}$ (B2: $+1.106\times10^{-4}$) and
  $N_R + 9/8 = +3.471\times10^{-3}$ (B2: $+3.623\times10^{-3}$). About $1.5\times10^{-4}$ of B2's
  residue there is the fixture's mismatch. The `f` term, 93 % of that residue as run and 97 % with the derivative consistent, is untouched:
  `f` is read only on the all-smooth sub-interval, where no Levin call is made.
  [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.7 records this.

  **Impact now:** B2's `TLG` column, and the `Tnum`/`G` interactions on `q-smooth` and `together`'s
  upper rungs, carry a fixture artefact. E1 and E2 trade the `f` spline against the
  Liouville–Green truncation, so they would score one side of that trade on it.
  **Next step:**
  1. make the realistic fixture's $T$ self-consistent, as production's is: its stored phase and
     amplitude Liouville–Green-integrated from the same $\omega_{\rm eff}$, not the exact Bessel
     ones. That also makes `[00-tk-lg-truncation-floor]`'s amplitude and phase truncation
     measurable, which B2 could not do;
  2. measure $|\theta'_{\rm phase} - \omega(1+z)|$ on real `TkWKBValue` rows, which bounds
     production's version.

  Both come before E1.

  **Narrowed 2026-11-20, from the laptop (at `HEAD` the effect on $N$ is small; the declared errors
  still miss it).** The orchestrator re-ran B2's `R` and `E` ladders at `c1a91d73` with B2's
  unchanged `b2_cells.py`, and took a Filon reference on two calls ([`B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md)):
  - at `HEAD` the `R` cells reach probe13's consistent values without the fixture changing:
    `together` 980 gives $N_R+9/8 = +3.4714\times10^{-3}$ (B2 $+3.623\times10^{-3}$, probe13
    $+3.471\times10^{-3}$), and probe13's other three places agree to $\le5\times10^{-9}$;
  - with the derivative taken from the phase, `together` 980's $N$ moves by $4.5\times10^{-8}$
    and `together` $10^8$'s by nothing visible. So `HEAD`'s driver subdivides the mismatch almost
    away;
  - its declared errors do not see what is left. On `together` 980, $z\in(6.07, 294.1)$, `G+q+r`
    and `G-q+r` lie $5.3\times10^3$ and $1.2\times10^3$ times their declared errors from the
    reference, and `G+q+r` says it converged. With the derivative from the phase they agree with the
    reference to the last digit and to $0.012\times$. Between the two arms the four `G±q±r` calls
    move by 618–44,000 times their summed declared errors. B2's driver was $1.9\times10^8$ and
    $2.9\times10^6$ times its declared errors from the reference on the same two calls.

  **Impact now:** a declared error on an `R`-like cell with both $T$s oscillatory is not an error
  bar until the fixture is self-consistent; the values themselves are off by $\le5\times10^{-8}$
  in $N$ at `HEAD`. B2a's Part A removes the cause. **Next step:** unchanged (item 1 above, B2a);
  item 2 is unchanged too.

  **Closed 2026-12-18 by prompt 25 (acceptance items 6 and 7).** Prompt 25 did item 1 of the next
  step, and more: its Part A gave the realistic fixture production's repaired producers. Its
  stored $T$ rows are `TkWKBIntegration`'s, with `omega` and `dlnM_dz` from the same solve. Its
  $G$ is `GkWKBIntegration`'s. On it, B2's attribution was re-taken
  ([`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §8):
  - **no interaction is left:** $A_i = B_i$ for every term at every rung within the declared
    errors, 0 exceptions in 80, the worst at 0.059 of them. Every rung is additive, with
    interactions at most $4.2\times10^{-11}$ in $N$. The Liouville–Green terms (`Tphase`, `Tamp`)
    are at most $2.9\times10^{-10}$ of the scale;
  - **the declared errors are error bars again:** the four `G±q±r` calls at `together` 980 and
    the four at $10^8$ are all honest, at 0.0021–0.101 and $2.6\times10^{-5}$–0.024 of their
    declared errors.

  Item 2, $|\theta'_{\rm phase} - \omega(1+z)|$ on real `TkWKBValue` rows, was not measured on a
  store. Part A's (b) measured the consumer's consistency on the producer's rows at
  $5.2\times10^{-9}$ relative in the phase rate. Since prompt 22, production stores the exact
  $\omega$ beside the phase it solved for. What grows with $x_{\rm resp}$ is
  `[25-the-g-term-and-the-stored-rows-grow-with-x-resp]`'s, not this entry's.

Closed by prompt 26's records commit, 2026-12-18, on the user's decisions:

- **[24-qcds-re-match-edges-leave-65-quadsource-rows-unconverged]** *(opened 2026-12-17 by prompt 24's
  review, `CERTIFICATION.md` §8.3)* — In the QCD pair, `QuadSourceIntegral.total_converged` goes from
  True to False in 65 of 1,161 rows and from False to True in 27. Every flip is in a row whose
  partition gained sub-intervals at the declared points (769 rows); none is among the 392 whose
  partition did not change. In the 65, new phase groups' Levin calls report themselves unconverged:
  one group in 56 rows, two in 8, four in 1, where none did before. LambdaCDM has no flip.
  `total_within_request` moves less and the other way on net (10 False→True, 5 True→False).
  **Impact:** values are unaffected beyond P3's bars, but on QCD 76 rows now say unconverged where
  38 did, and anything that gates on the flag sees it. **Next step:** look at the new sub-intervals
  whose groups fail: their width, where they sit against the point, and the atol share each gets.
  Records: [`certification/review/out/qsi_flips_Q.txt`](../../docs/handover/certification/review/out/qsi_flips_Q.txt),
  `CERTIFICATION.md` §8.3. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-18 by prompt 26, on the user's decision: options (a) and (b) of its Q8.** The
  failing groups are all in one place: the sub-interval just below QCD's `T_LO` point
  ($z = 4.25\times10^7$), declared by $G$, $T_q$ and $T_r$, down to $z_{\rm response}$ (2.67–12.04 wide
  in $\log(1+z)$, $6\times10^5$–$6\times10^{10}$ cycles). It is not a short sub-interval, a small atol
  share or a flat phase. **What `total_converged` False means on these rows (Q4):** a group call
  stopped at the depth cap of 20 with an untrusted leaf, its budget met. It does not mark a wrong
  value. Of the 76 failing groups, 12 were referenced: all 12 are within their row's request (at most
  0.0041 of it); against their own declared error 3 are honest, 6 between and 3 dishonest
  (2.75–7.86×, FCC-only). All 8 scored rows with `total_converged` False are within their request.
  **Consumers read `total_within_request`**, which is already stored: True on 63 of the 65 rows,
  never True in a scored row whose error exceeded its request, and False on 2 rows whose true error
  is 1.5% of it. No code changes. The 64 unreferenced failing groups are not established (the
  6-hour cut). The depth cap's part is opened as `[26-depth-cap-unconverges-qcd-group-calls-whose-budget-is-met]`.
  Record: [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md) Q1–Q4 and Q8.

- **[19-levins-work-on-a-window-above-a-qcd-break-point-is-up-to-79-times-a-window-below]**
  *(opened 2026-12-15 by prompt 19, its `issues.md`)* — `AdaptiveLevin`, called as production calls
  it for a `QuadSourceIntegral`, integrating the representation over the window from the lowest
  point in $K$'s band to the stop, stays within tolerance, but its work is within a factor 2 of a
  window of the same length just below the point in only 102 of 163 cells (42 of 77 above
  $8.64\times10^{11}$, 60 of 86 above $1.19\times10^{10}$). R1 against that baseline in $f$
  evaluations: 0.23–78.9. Above the discontinuity, in the 17 cells where R2 was read, the medians
  are 5.40 (R1) and 1.65 (R2); above the kink both are 1.00; R2, with no ripple, reaches 31.7, so
  not all of the excess is the ripple. The baseline can hold up to $1.1\times10^3$ cycles against
  R1's 62.4 (log, observation 3). **Impact:** a cost, not an accuracy loss. **Next step:** the
  user's. Records: [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md), `out/p5_readings_part2.txt`. Assigned to this campaign.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1 is taken with this open.
  **Next step:** the user's; it can be measured in a real `QuadSourceIntegral` once the repair lands.

  **2026-12-15, prompt 22:** the comment D8 requires is in for $T$, at `QuadSourceIntegral.build_partition`, where
  every declared point inside $T_q$'s or $T_r$'s oscillatory range is now a partition edge. Still
  open (design §6): the extra work is not measured in a real `QuadSourceIntegral`; the test fixtures
  declare no point.

  **2026-12-16, prompt 23:** the comment is in for $G$ too: $G$'s declared points inside its
  oscillatory range in $z_s$ are partition edges (`TestGreensFunctionPointsAreEdges`). Still open: the
  extra work is not measured in a real `QuadSourceIntegral`.

  **Closed 2026-12-18 by prompt 26, on the user's decision: the cost is accepted.** Measured in a
  real `QuadSourceIntegral` (prompt 24's QCD after store, 1,161 rows, 1,822 pairs): the ratio of
  Levin evaluations per unit $\log(1+z)$, the sub-interval just above a point to the one just below,
  has a median of 0.594 (quartiles 0.216 and 1.49). Above $D$ the work is mostly lower (medians
  0.044–0.258 by $k$); at $4.25\times10^7$ 1.36–1.94; at $K$ 0.79–2.28, with the one excursion past
  prompt 19's 78.9, a maximum of 107 at $k = 3\times10^8$. A group call in these sub-intervals takes
  7 to 1,400 evaluations. LambdaCDM's adjacent sub-intervals give a median of 0.132. Record:
  [`QCD-LEVIN-AT-POINTS.md`](../../docs/handover/QCD-LEVIN-AT-POINTS.md) Q7.

Closed by follow-up commits after prompt 24, 2026-12-17, on the user's word:

- **[24-the-registry-reads-100-percent-while-quadsource-integrals-run-for-hours]** *(opened
  2026-12-17 from prompt 24 Part B's `issues.md` §5)* — In `CALCULATE QUADRATIC SOURCE INTEGRALS`,
  `RayWorkPool` counts batches and reports "0 of 2 work items remaining = 100.00%" from the first
  minutes, once both batches are dispatched. `RunDrivers/scoped_pipeline_run.py` copies that line
  into the run's `stage` and beats the heartbeat only when a line is printed, which in this stage
  is every 30–80 minutes. So `runregistrykit list` showed Q-b, a live QCD build, at 100% and `!!`
  stale for most of 16 hours. The driver's docstring says a silent stage reads stale ("stale means
  go and look"); the 100% is new. **Impact:** discovery (CLAUDE.md rule 1) reads a live run as
  finished and stale; liveness (rule 2) is still decided by `kill -0`. **Next step:** the user's:
  the driver could take its stage from the line `RayWorkPool` prints below it (in-flight and
  completed counts), or beat on a timer; how `RayWorkPool` counts is `raypoolkit`'s. Records:
  [`certification/issues.md`](../../docs/handover/certification/issues.md) §5. Assigned to this
  campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-17 (follow-up commit, on the user's word): the stage text is fixed; the
  heartbeat's cadence is not.** `RunDrivers/scoped_pipeline_run.py`'s `StageTracker` now says what
  `RayWorkPool`'s count is: "… (0 of 2 work items remaining to queue)". It appends the in-flight
  counts of the line `RayWorkPool` prints under it ("; in flight: 0 lookup, 2 compute, 0 store"),
  so Q-b would have read as two integrals computing, not done. `RunDrivers/tests` passes (128),
  with a test on Q-b's lines. `main.py` is untouched and runs as before without the registry: the
  registered driver is the only code that knows the registry. **What stays open:** the heartbeat
  still beats only when a line is printed, every 30–80 minutes in this stage, so `list` shows the
  run `!!` stale while it works. A timer beat in the driver would end that, but it would weaken a
  fresh heartbeat from "work completed recently" to "the driver is alive", which the driver's
  docstring chose against. Decision: the user's.
  **Closed 2026-12-17 (follow-up commit), on the user's decision: a timer beat.** Both registered
  pipeline drivers (`RunDrivers/scoped_pipeline_run.py`, and `quadsource_atol_sweep.py --build`
  through it) start a daemon timer that beats every 300 s in which no line has, a third of the
  900 s staleness window. Its stage is the current one with ", no output for <duration>" after it.
  A fresh heartbeat now means the driver is alive, and the stage says how long since work last
  completed. The docstring and the manifest's `heartbeat_means` say so. The timer stops before
  any terminal state is written, in `finish_after_exec` and in both kill handlers. A beat after
  `finish` could only refresh the timestamp, because a heartbeat carries no `state` and
  runregistrykit never replaces a terminal state with a payload read before it; a test shows it.
  `main.py` is untouched and runs without the registry as before. `RunDrivers/tests` passes
  (137, nine of them new).

- **[04-production-phase-gk-tau-table-has-a-zero-width-bottom-interval]** *(opened 2026-10-26 by
  prompt 04, A4, its `issues.md` item 2)* — `levin-phase-floor` 05's `_ProductionPhaseGk`
  (`test_g_phase_reanchor.py:652`) builds its `tau` table on its grid plus $z_{\rm resp}$. Given
  the realistic `Case`'s $G$ grid, whose last node is $z_{\rm resp}$ less one ulp at 13 of 15
  rungs, the table has two nodes identical in $\log(1+z)$: a zero-width bottom interval. Any
  point one ulp below is then refused. It failed A4's run 1 in six cells. `CumulativeTable`
  requires its nodes strictly descending in $z$, not distinct in $\log(1+z)$
  (`cumulative_table.py:111`); whether production's background grid can hold such a pair is
  not checked. **Impact:** test-fixture only, as found. **Next step:** dedupe the fixture's nodes
  in $\log(1+z)$, and decide whether `CumulativeTable` should refuse such a pair.
  `docs/handover/a4/issues.md` item 2.

  **Narrowed 2026-10-27 by prompt 13 (B2), Part A (`28ade78`): the fixture half is fixed.**
  `test_phase_groups.response_anchored_grid` sets any grid node within 8 ulp of
  $\log(1+z_{\rm resp})$ exactly to $z_{\rm resp}$, and raises if the table's nodes are not
  distinct in $\log(1+z)$. `BesselPhaseGk`, which `_ProductionPhaseGk` now is, builds on it. Test
  (c) builds $G$ on a grid whose last node is $z_{\rm resp}$ less one ulp and evaluates one ulp
  below the anchor; restoring the duplicate node makes it raise "lies more than one grid interval
  below the table". **What stays open:** whether `CumulativeTable` should refuse nodes that are not
  distinct in $\log(1+z)$, and whether production's background grid can hold such a pair. Neither
  is B2's.
  **Closed 2026-12-17**, both open halves. `CumulativeTable` now refuses nodes that are one node in $u = \log(1+z)$, naming the first pair and the count (`ComputeTargets/cumulative_table.py`, with a comment citing this slug). `test_cumulative_table.test_nodes_one_in_log1p_are_refused` builds such a pair at $z = 5\times10^{14}$ and checks that a pair one ulp apart in $u$ is accepted. Production's grid cannot hold such a pair: distinct redshift rows differ by more than the $10^{-7}$ relative that `ObjectFactories/redshift.py` matches by, far above the $\sim10^{-14}$ where $\log(1+z)$ merges nodes. The ten `ComputeTargets` modules that build tables (122 tests) pass.

- **[20-the-collocation-tests-cannot-see-a-kc-regression-below-1e-13]** *(opened 2026-12-15 by
  prompt 20, its `issues.md` item 4)* — The `Collocation` tests read $K_c$'s error against
  `scipy.special`'s exact solution. At the reference setting that figure is $4.8\times10^{-15}$ to
  $9.4\times10^{-14}$ in $y$ and $1.1$–$1.5\times10^{-13}$ rad in $R$, while against prompt 16's
  40-digit reference the same solutions are within $4.7\times10^{-15}$ and $2.5\times10^{-15}$ rad:
  the tests mostly measure `scipy.special`. Thresholds are $10^{-12}$ ($y$) and
  $2\times10^{-12}$ ($R$), at least 11× scipy's own error, as §2.7 required. **Impact:** a
  regression in $K_c$ smaller than about $10^{-13}$ passes the tests. **Next step:** a sharper
  reference in the tests (`mpmath`, which tests may import and the package may not). Records:
  [`collocation-package/issues.md`](../../docs/handover/collocation-package/issues.md),
  `out/harness_equivalence.txt` §4. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** the K_c and K accuracy tests score against a 40-digit `mpmath` solution (`Collocation/tests/standin.errors_mp`; test-side only, and the import boundary is unchanged). Measured against it: K_c reads $y$ 4.69e-15 and $R$ 2.49e-15 rad worst over the four cells, so its thresholds are 5e-14 and 3e-14 (were 1e-12 and 2e-12, 20–70× looser). K reads 1.31e-13 and 9.22e-14, its own integration error, and keeps 2e-12. The Collocation root (26 tests) passes in 8 s.

- **[22-the-exact-phase-cache-shares-a-solve-between-models-given-one-store-id]** *(opened
  2026-12-15 by prompt 22, its `issues.md` §3)* — `cached_exact_phase` keys a model by its
  `store_id` when given one, so two models given the same id in one process share a solve. In
  production every model has its own id in a store, so it cannot happen there. It did in prompt
  22's own record script: both models had id 1, and QCD's store round trip was served LambdaCDM's
  solve (one piece, not four) and reported 0 differences, until the script cleared the cache.
  **Impact:** a trap for scripts and tests; none in production unless a worker serves two stores.
  **Next step:** the user's; prompt 23's scripts must not repeat it. Records:
  [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md). Assigned to this
  campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** the store-id key of `cached_exact_phase` also carries `exact_phase._model_signature`. That is the model's and cosmology's types, the cosmology's name and store id, the model's Gauss orders, and $H$, $w_{\rm background}$ and $w_{\rm perturbations}$ at $z \in \{0, 10^3, 10^9\}$, bit for bit, from the model's functions and from its cosmology. So two models given one id miss. `test_exact_phase.TestCache.test_two_models_given_one_store_id_do_not_share_a_solve` gives two constant-$w$ stand-ins one id and one $k$. It fails with the signature replaced by `()` and passes with it. The Tk and Gk WKB phase tests (63) and the ObjectFactories root (287) pass.

- **[24-store-value-diffs-json-report-writes-every-differing-value-row]** *(opened 2026-12-17 from
  prompt 24 Part B's `issues.md` §4)* — `tools/store_value_diff.py --compare --json` writes every
  differing value row: 2.3 GB for the QCD pair and 1.3 GB for LambdaCDM, against 378 KB and 376 KB
  of text, and Part B's classifier took 6.5 GB to load the QCD report. **Impact:** a review's
  cost, not its correctness; the reports stay on the Mac Studio. **Next step:** a summary-only JSON
  mode, if a later certification needs one. Records: [`certification/issues.md`](../../docs/handover/certification/issues.md)
  §4. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** `--json-summary` writes the JSON report with each table's lists of rows cut to `--max-rows` and every count kept, and every table now carries `n_only_in_a`, `n_only_in_b` and `n_unmatched`. Test (t7) in `tools/tests/test_store_value_diff.py`. The same commit closes levin-phase-floor's `[05-store-value-diff-compares-volatile-columns]` (volatile columns reported apart), which was assigned here.

- **[09-two-readers-plot-the-radiation-form-under-the-w-label]** *(opened 2026-10-25 by prompt 09,
  on reading the readers; not acted on, by `CLAUDE.md` rule 4)* — `extract_GkSource_data.py` (its
  log–log $G_k$ plot, `plot_Gk`) and `extract_QuadSourceIntegral_data.py` (`plot_Gk`, its `GkSource.pdf`)
  each draw a curve labelled "Analytic $G_k$ [$w=w(z)$]" from `abs_analytic_G_rad_x`/`_y`, the
  **radiation** form, plotted twice under two labels. Their `abs_analytic_G_w_points` are built (and,
  since prompt 09, filtered through `sensible_log_points`) but used only in the plot's `if`. In
  any case the `GkSource` value table stores no `analytic_G_w` column (`ObjectFactories/GkSource.py`
  holds the two `_rad` columns only), so a `GkSource` read back from a store carries
  `analytic_G_w = None`. **Impact:** a reader of either plot sees the radiation form twice and takes
  one of them for the $w(z)$ form; no computation reads it. The same kind of mislabel as
  `[08-extract-gk-data-writes-the-radiation-form-into-its-w-columns]` (closed, §4). **Next step:**
  decide whether these plots should show the $w(z)$ form at all. If they should, `GkSource` must
  store it (a schema change) and each plot must draw `abs_analytic_G_w_x`/`_y`, through the helper.
  If not, the second curve and its label go. Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** both plots draw the "$w=w(z)$" curve from `abs_analytic_G_w_x`/`_y`, and only when that series has points; the radiation curve keeps its own label. `GkSource` still stores no $w$-form column, so a `GkSource` read from a store has none and the curve is absent: whether it should store one was not decided here. `ComputeTargets/tests/test_reader_sampling_and_columns.py` checks that the label sits on the $w$ series, once, in each reader.

- **[09-extract-gk-data-writes-redshift-objects-into-its-z-response-column]** *(opened 2026-10-25 by
  prompt 09, seen while checking the `analytic_G_w` CSV columns on the rehearsal store; not acted
  on, by `CLAUDE.md` rule 4)* — `extract_Gk_data.py:294` builds `z_response_column` as
  `[value.z for value in values]`, and `GkNumericValue.z` is a `CosmologyConcepts.redshift` object,
  so every `z_response` cell of every `extract_Gk_data` CSV reads
  `<CosmologyConcepts.redshift.redshift object at 0x…>`. Seen in all 52 CSVs that reader wrote on
  `handover-09-reference` (`var/handover-09/gk-csv-check.txt`). The `sort_values(by="z_response")`
  then orders by the objects' own comparison. **Impact:** the CSVs cannot be read back against
  response redshift; their other columns are right, and the plots are unaffected. The other readers
  write `value.z.z`. **Next step:** `value.z.z`, as the other readers do, with a test like
  `test_analytic_g_w_readers`'s CSV test. Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** `extract_Gk_data.py` writes `value.z.z`; the same test module pins it.

- **[10-the-readers-draw-their-work-lists-unseeded]** *(opened 2026-10-25 by prompt 10's review,
  from the agent's `issues.md` item 1; not acted on, by `CLAUDE.md` rule 4)* — every reader draws
  its `k` and `z_source` subsamples with an unseeded `random.sample`: `extract_GkWKB_data.py:472`
  takes 174 of A3 v2's ~1740 source redshifts, and `extract_Gk_data.py:416` and `:432`,
  `extract_GkSource_data`, `extract_TkWKB_data`, `extract_tensor_source_data` and
  `extract_QuadSourceIntegral_data` draw the same way. **Impact:** a reader's output is a different
  sample on every run, so a re-run cannot be compared count for count with an earlier one
  (`extract_Gk_data` wrote 1251 files with `--models` and 1980 without, from the same 522 lookups,
  against 08's 1593 and 1593); a check that names a pair passes only when the draw includes it
  (prompt 10's acceptance 2 held at odds of about 1 in 10); and a "complete" read-back is complete
  for the sample, not the store. **Next step:** a `--seed`, or a mode that plots a named pair or the
  full grid. Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17:** every reader takes `--seed` (`extract_common.add_seed_argument`) and draws all its subsamples from `extract_common.seeded_sampler(args.seed)`. Without `--seed` a seed is drawn from the operating system and printed, so any run can be drawn again. The sample depends on the order of draws too, so `--models` changes the draws of later models. No mode plotting a named pair or the full grid was added. The same test module checks that one seed gives one sample, that a printed seed reproduces it, and that no reader imports `random` or draws other than from the seeded generator.

- **[01-recon-off-cut-closed-form-is-ill-conditioned]** *(opened 2026-09-20 by prompt 01)* —
  [`DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md) §9's implementation
  brief prescribes §5.2's second boxed form for the **off-cut** coefficient $C(\tilde y)$, a
  difference of two ${}_2F_1$ at argument $\tfrac{1-\tilde y}{2}$. The form is correct — it
  reproduces `mpmath`'s `legenq(..., type=3)` to $10^{-48}$ term by term at 50 digits — but it is
  **catastrophically ill-conditioned away from $\tilde y = 1$**. At $b = 0.2$, $\tilde y = 150$ its
  two terms are each $2.2426\times10^{5}$ and their difference is $1.02\times10^{-8}$: a 13-order
  cancellation, which amplifies the $1.1\times10^{-17}$ by which a double's `b` differs from the
  number meant into a per-cent-level error in the result. Measured against the raw Olver call, and
  **identical at `mp.dps` 30, 60 and 120** — raising the working precision does not help, because
  the loss is in the inputs: **6.2e-15 at $\tilde y = 1.5$, 9.5e-10 at $\tilde y = 40$, 8.6e-08 at
  $\tilde y = 150$.** The `q-smooth` fixture at $b = 0.2$ sits at $\tilde y = 149.5$, so this is a
  fixture shape and not a corner. Recon §10 item 5 left exactly this untested and this is its
  answer. **Impact:** documentary and prospective. Nothing in the tree is wrong — prompt 01 used the
  2020 paper's own $1/\tilde y^2$ form instead (`1912.tex:743-747`, DLMF 14.3.7), which has no
  cancellation anywhere, is regular at $b = 0$, and agrees with the raw call to rounding at every
  $\tilde y$ tried — but a later agent re-implementing from §9 would inherit the defect, and §5.2's
  box is still the right form **on-cut**, where `domenech._R_nu` uses it. **Next step:** an
  additive subsection or an inline caveat in recon §5.2 and §9 saying which form to use where, by
  whoever next owns `docs/handover/DOMENECH-KERNEL-RECON.md` (CLAUDE.md invariant 6 — the document
  was correct for what it measured, so this is an addition, not a rewrite). Measurement:
  [`logs/01-domenech-general-b-oracle.md`](logs/01-domenech-general-b-oracle.md), "Deviations from
  the prompt" §1. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17** by an additive section, [`DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md) §12.1: off the cut, use the 2020 paper's $1/\tilde y^2$ form (DLMF 14.3.7), as `domenech._S_nu` does; on the cut §5.2's first box stays. §5.2 and §9 are left as written.

- **[01-recon-section-7-N-symbol-drops-a-pi]** *(opened 2026-09-20 by prompt 01)* —
  [`DOMENECH-KERNEL-RECON.md`](../../docs/handover/DOMENECH-KERNEL-RECON.md) §2.2 defines
  $\mathcal N \equiv \pi4^b\Gamma^2[b+\tfrac32]\frac{2b+3}{b+2}$, which at $b = 0$ is
  $\pi\cdot\tfrac\pi4\cdot\tfrac32 = \tfrac{3\pi^2}{8}$. §7's $b\to0$ reduction prints
  "$\mathcal N = \tfrac{3\pi}{8}$" — the same constant **without** the $\pi$, i.e. the object
  `domenech.kernel_constant(b)` and not $\mathcal N$. **Impact:** documentary only. §7's displayed
  reduction of $I_{\rm target}(b=0)$ to $\tfrac98\times$ Kohri & Terada's eq. (25) is correct as
  written and was reproduced here to rounding (prompt 01's test 5 holds at $\le4.7\times10^{-15}$
  away from $u = 0.01$), so no arithmetic depends on the symbol. But a reader hand-checking §7
  against §2.2 loses a factor of $\pi$ and will conclude one of the two is wrong. **Next step:**
  one symbol, by whoever next owns that document — naturally together with the issue above, which
  touches the same file. Measurement:
  [`logs/01-domenech-general-b-oracle.md`](logs/01-domenech-general-b-oracle.md), "Observations not
  acted on" item 2. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-17** by the same section, §12.2: §7's $\tfrac{3\pi}{8}$ is $\mathcal N/\pi$, `domenech.kernel_constant(0)`; §7 is left as written.

Closed by follow-up commits to prompt 23, 2026-12-16:

- **[23-gksources-rectifier-rewrites-the-cycle-count-of-re-matched-values]** *(opened 2026-12-16 by
  prompt 23's review)* — `GkSource.assemble_GkSource_values` walks `theta_div_2pi` in ascending
  $z_s$ and re-blocks it to remove wraps; prompt 23 kept it (log deviation 9). On a piece $\ge 1$,
  $\Theta$ is anchored at $z(u)$ and $c_j$ is reduced modulo $2\pi$, so its cycle count is not
  comparable with a neighbour's, and the rectifier rewrites it: at 162 of 165 sources at QCD $k$ index
  22, 57 of 152 at 40, 145 of 147 at 49; 0 of 124 at LambdaCDM $k$ index 22. Every value it changes
  is on piece 1; at QCD $k$ index 40 its 88 piece-0 values are untouched (re-checked before the
  scratch was deleted, the first value's shift being 0 in all four cells). **Impact:** none on a
  value: $G_{\rm WKB}$ depends on $\Theta$ modulo $2\pi$, `GkSourcePolicyData` reads $\varphi$ and
  compares with the rectifier only on piece 0, and only `extract_GkSource_data.py` and
  `extract_QuadSourceIntegral_data.py` write the count out, where it no longer equals the
  producer's. **Next step:** the user's: confine the rectifier to piece 0, or remove it now that
  $\varphi$ carries the phase. Records: the log's orchestrator review. The script that counted (an
  orchestrator review script) went with the deleted `var/handover-23-scratch/`; every `GkSource`
  value stores both counts, so the figure is `raw_theta_div_2pi - theta_div_2pi` counted over a
  `GkSource`'s values with `piece_index` $\ge 1$. Assigned to this campaign. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.
  **Closed 2026-12-16, on the user's decision ("remove the rectifier"):** `assemble_GkSource_values`
  stores the producer's count unchanged, the `raw_theta_div_2pi` column and field are gone, and
  `GkSourcePolicyData._phi_samples` no longer cross-checks its unwrap against the rectifier. A comment
  at the loop's head says why, citing this slug. 5,773 consumer readings (`WKB_Gk`, the amplitude, the
  phase and its derivatives, the break points and φ samples, on six stand-in cases with 1–3 pieces,
  seeded and pure WKB) are bit-identical before and after; the cross-check had been warning wrongly at
  HEAD on seeded stand-in sources, even on piece 0 (1 of 12 and 10 of 10 pairs). The fingerprint is
  unchanged: `GkSource`'s inventory spec names no value column. The stored `theta_div_2pi` changes
  on every WKB value, and prompt 24's rehearsal pair carries it.

- **[23-an-objectfactories-test-imports-a-stand-in-from-computetargets-tests]** *(opened 2026-12-16 by
  prompt 23; its `issues.md` item 9)* — `ObjectFactories/tests/test_gk_wkb_exact_phase_store.py`
  imports `ComputeTargets.tests.gk_exact_phase_standin`. CLAUDE.md lets any root import
  `StoreFixtures/`; a cross-root import of another root's stand-in is new, and works because every
  root runs from the repository root. **Impact:** none today. **Next step:** move the $G$ and $T$
  stand-ins where both roots may import them (record scripts under `docs/` import them too, and are
  read at their own SHA). Records: [`g-exact-phase/issues.md`](../../docs/handover/g-exact-phase/issues.md). Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md`
  §1.1.

  **Closed 2026-12-16 by a follow-up commit to prompt 23**, on the user's word ("can you tidy this up
  too?"). The test module moved to `ComputeTargets/tests/test_gk_wkb_exact_phase_store.py`, beside
  `test_tk_wkb_phase.TestStoreRoundTrip`, which is $T$'s store round trip and has always lived
  there; the stand-ins stay where they are. No `ObjectFactories`, `StoreFixtures`, `tools` or
  `RunDrivers` module now imports from `ComputeTargets.tests`. **Correction:** the entry above
  calls a cross-root import "new". It is not: six `ComputeTargets` tests already import from other
  roots' tests (`ObjectFactories.tests` three times, `tools.tests`, `CosmologyModels.tests`,
  `Collocation.tests`). This was the only import in the other direction. `ObjectFactories/tests`
  295 → 287, `ComputeTargets/tests` 835 → 843.

- **[23-gs-factory-imports-ts-private-key-helpers]** *(opened 2026-12-16 by prompt 23; its
  `issues.md` item 6)* — `ObjectFactories/GkWKBIntegration.py` builds its six `ep_*` key columns with
  `_exact_phase_key_filter` and `_exact_phase_key_schema`, private helpers of
  `ObjectFactories/TkWKBIntegration.py`. Sharing one definition is right. **Impact:** none on a value;
  a dependence on another module's private names. **Next step:** a public home for the helpers,
  beside both factories or in `config/`. Records: [`g-exact-phase/issues.md`](../../docs/handover/g-exact-phase/issues.md). Assigned to this campaign. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-16 by a follow-up commit to prompt 23**, on the user's word ("Can we make them
  shared, rather than private to `T`?"). The helpers live in `ObjectFactories/exact_phase_key.py`,
  public, and both factories, `StoreFixtures/real_store_fixtures.py` and the tests import them from
  there; the one refusal message names its owner by an argument. No column, key or value changes:
  `ObjectFactories/tests` 295 OK, the fingerprint golden among them.

Closed by prompt 23, 2026-12-16:

- **[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]** *(opened 2026-12-14 by
  prompt 16, its `issues.md` item 2)* — Production's Liouville–Green frequency for $G_k$,
  $\sqrt{Q_z}$ from `WKB_Gk.Gk_omegaEff_sq`, is off by $(1-m^2)/(8m^2x^2)$ with $x = k\tau$,
  exactly as `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` is for $T_k$; the
  coefficient does not depend on the Bessel index. Fitted $c_2$ = 0.05499996, 0.07031245 and
  0.15624992 at $w$ = 2/9, 1/5 and 1/9 (predicted 0.055, 0.0703125, 0.15625); exact at $w = 1/3$. At
  $x = 19$ the $\omega$ error is $+1.5$–$4.3\times10^{-4}$, and the phase error accumulated from
  $10^3$ is $+2.8$–$8.0\times10^{-3}$ rad. $G$ has no closed-form `dlnM_dz` consumer:
  `GkSourcePolicyData` splines the amplitude `sin_coeff*sqrt(H_ratio/sqrt(omega_WKB_sq))`, which
  carries the error to a quarter power, and the phase carries it as the accumulated integral.
  **Impact:** zero in radiation; $O(x^{-2})$ wherever $w \ne 1/3$, towards equality on LambdaCDM
  and across the QCD transition. **Next step:** whatever repair is chosen for `[14-…]` applies to
  $G$ unchanged; 16 measured $L_x$, $K$ and $K_c$ for $G$ as well. Records:
  `docs/handover/exact-phase/issues.md` item 2, `out/s02_control_and_Lx.txt`. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Repair chosen 2026-12-14 by the user: $K_c$**, as for `[14-…]`. **Next step:** prompt 17
  measures it for $G$ beside $T$.

  **Narrowed 2026-12-14 by prompt 17** ([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md),
  [`collocation-domain/issues.md`](../../docs/handover/collocation-domain/issues.md) §2). Measured on
  production's QCD, $K_c$ against production from $G$'s stop, estimated one cycle below $z_{e3}$, to
  $z = 0.1$: phase $2\times10^{-6}$–$1.35\times10^{-3}$ rad, of one sign at every $k$; matched
  amplitude $\le 1.4\times10^{-5}$; `dlnM_dz` (scaled) $\le 6.3\times10^{-5}$; at the 41–44 of 50 $k$
  where $K_c$ solved the whole domain. On LambdaCDM $\le 1.3\times10^{-8}$ rad, falling as $1/k$.
  **Next step:** as `[14-…]`.

  **Narrowed 2026-12-14 by prompt 18** ([`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §5.3, [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md)): against a numerical $G$ run
  Ray-free for one source per $k$ (its own error, measured, $\le 2.8\times10^{-7}$), production's
  present representation errs by up to $2.6\times10^{-7}$ of the envelope on LambdaCDM and
  $1.69\times10^{-3}$ on QCD, from the stop to $z_{e6}$; the hybrid is within the numerical error
  at all 50 $k$ on LambdaCDM and at 36 of 50 on QCD (the rest are the two `[18-…]` break-point
  issues). **Next step:** as `[14-…]`.

  **Narrowed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §7, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). Option (d), as in `[14-…]`,
  reproduces production's numerical $G$ at 50 of 50 $k$ on QCD (worst 1.03×), against 36 of 50 in
  prompt 18; the repair is material at 645 of 648 QCD readings, largest $1.39\times10^{-3}$. Off the
  nodes in the band it hands the consumers $1.41\times10^{-4}$ on QCD and $1.1\times10^{-7}$ on
  LambdaCDM; a hand-over at $e^5$ hands them up to 1.83. **Next step:** as `[14-…]`.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1. **Next step:** as `[14-…]`.

  **Narrowed 2026-12-15 by prompt 22** ([`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) §7, [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md) §5).
  `[14-…]`, $T$'s half, is closed. Its control found one more thing $G$ will meet: a consumer that
  splines $d\ln M/dz$ itself is wrong by $h^4/384$ relative at mid-interval ($7.3\times10^{-10}$ at
  100 samples a decade), which the $c_2$ fit reads as $\sim6\times10^{-5}$. $T$'s consumer splines
  $(1+z)\,d\ln M/dz$ (the user's choice); prompt 19's harness `G_part` still splines $d\ln M/dz$.
  **Next step:** prompt 23, $G$ end to end, with the same control.

  **Corrected 2026-12-16** (the orchestrator): the line above is wrong about `G_part`. Neither it
  nor `GkSourcePolicyData` splines $d\ln M/dz$: $G$'s consumer splines the amplitude and
  $\varphi_G$ in $\log(1+z_s)$, and its frequency is the phase's rate, $\varphi_G'$ beside the
  leading term. So $G$ does not meet $T$'s $d\ln M/dz$ question. It meets the amplitude's, which is
  `[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]`. Prompt 22's `issues.md` §5
  says the same as the line above, and is left as written.

  **Closed 2026-12-16 by prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) §1, Q5; design §6).
  Production's $G$ is now built on the exact phase, producer to consumer: `GkWKBIntegration` from
  `cached_exact_phase`, matched at its anchor and re-matched at every declared point below it, and
  `GkSourcePolicyData` with one spline of $\ln A$ and one phase $\varphi_G$ in $\log(1+z_s)$. Prompt
  16's control, repeated on prompt 21's `ConstWModel`, fits $\lvert c_2\rvert \le 6.2\times10^{-10}$
  for the consumer's phase rate and $\le 1.7\times10^{-10}$ for the stored $\omega$ at $w$ = 1/3, 2/9,
  1/5 and 1/9, against a threshold of $5\times10^{-6}$ fixed in `rules.md` before the run and
  0.05499996 before at $w = 2/9$. Prompt 19's Part 3 and Part 4 are reproduced within
  $3.3\times10^{-13}$ of the envelope; the orchestrator re-ran four cells with its own code.

- **[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]** *(opened 2026-12-14 by
  prompt 18, its `issues.md`)* — QCD's $H$ is discontinuous at its break points ($+1.97\times10^{-3}$
  at $z = 4.25\times10^7$, $+1.377\times10^{-4}$ at $8.64\times10^{11}$), while the numerical $T$
  and $G$ are continuous with continuous derivative. Production's representation carries
  $\sqrt{H_s/H}$ in its amplitude, so it jumps by $\tfrac12\Delta H/H$. Measured: with $\alpha$
  carried continuously the hybrid's error against the numerical solution is
  $6.88$–$6.89\times10^{-5}$ in every QCD cell whose check window holds $8.64\times10^{11}$, the same
  in both sectors; production's present representation carries the same factor. **Impact:** a
  floor on any representation in production's form matched on one side of such a point and used
  on the other, whatever the phase. Whether the background should be discontinuous in $H$ is
  `qcd-background-audit`'s ground; whether the representation should carry it is this campaign's.
  **Next step:** the user's. Records: [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md). Assigned to this campaign. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Next step (2026-12-14):** prompt 19 measures carry-and-re-match (R1), re-select-and-re-match
  (R2) and hand-over-below (R3) at every declared break point in $K$'s band, against the numerical
  $T$ and $G$, and R1's ripple as Levin sees it.

  **Narrowed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.2, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). A re-match at the point, by
  production's own matching formula from $T$ and $T'$ on the side above, removes it. At all 77
  re-matches at $8.64\times10^{11}$, $B'/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.37\times10^{-9}$,
  the square root's second-order term, and $\delta$ moves by at most $6.7\times10^{-14}$ rad; the
  orchestrator re-derived one re-match by hand to $2\times10^{-16}$. At the 163 affected cells the
  worst error against the numerical solution falls from up to $6.895\times10^{-5}$ to at most
  $2.78\times10^{-7}$. **What remains:** production's representation has no re-match, and carries
  the factor wherever it is matched on one side of a discontinuity and used on the other.
  **Next step:** the user's, with the choice of design.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1. The repair re-matches at every declared point. **Next step:**
  the repair; this closes when it lands.

  **Narrowed 2026-12-15 by prompt 22** ([`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) §1, Q3; design §6). For $T$ it is
  repaired: `TkWKBIntegration` re-matches at every declared point below its anchor, and the comment
  D8 requires is at the re-match. Across QCD's 101 re-matches over 50 $k$, $T$ is continuous to
  $3.7\times10^{-16}$ of the envelope, and at the 13 at $8.64\times10^{11}$
  $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$, prompt 19's figure; the
  orchestrator recomputed six re-matches by hand, bit for bit. **Open for $G$**, which prompt 23
  re-matches.

  **Closed 2026-12-16 by prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) §1, Q3). For $G$ too:
  `GkWKBIntegration` re-matches at every declared point below its anchor, and the comment D8 requires
  is at the re-match. Across QCD's 479 re-matches $G$ is continuous to $4.7\times10^{-16}$ of the
  envelope and $G'$ to $3.1\times10^{-14}$; at the 225 at $8.645\times10^{11}$
  $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$. The orchestrator computed the
  three re-matches of QCD $k$ index 47 at 50 digits: within an ulp.

- **[18-the-exact-phase-is-not-non-oscillatory-across-a-qcd-break-point]** *(opened 2026-12-14 by
  prompt 18, its `issues.md`)* — Where $\alpha$ is continued across a QCD break point, as the
  numerical solution is, the result above it carries a $2\theta$ admixture: $K_c$ with no boundary
  condition is non-oscillatory on each side separately, so one $K_c$ solution spanning a break
  point does not represent one solution across it. Prompt 17's reading 4 measured only $\alpha$'s
  jump; the jump in $p$, over $2\alpha$, matters too. Measured: above $1.19\times10^{10}$ ($T$) an
  admixture of $1.98\times10^{-7}$, from the jump in `wPerturbations`' derivative; where $K_c$ spans
  that point inside the check window, the hybrid's error against the numerical $T$ at the tight
  level is $0.5$–$1.0\times10^{-7}$ against own errors under $10^{-9}$ (hidden at production's
  tolerances). Above $8.64\times10^{11}$, with the continuous restart, $6.0\times10^{-4}$ ($T$) and
  $1.38\times10^{-4}$ ($G$). **Impact:** whether a non-oscillatory phase can be carried across QCD's
  break points without re-matching, the premise of `[14-…]`'s repair on QCD. **Next step:** the
  user's. Records: [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md). Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Next step (2026-12-14):** prompt 19 measures carry-and-re-match (R1), re-select-and-re-match
  (R2) and hand-over-below (R3) at every declared break point in $K$'s band, against the numerical
  $T$ and $G$, and R1's ripple as Levin sees it.

  **Narrowed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.4, §6 and §7.5, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). R1's ripple
  above a point equals $\sqrt{\Delta y^2 + (\Delta p/2\alpha)^2}$ at the point: $1.38$–$5.82\times10^{-4}$
  above $8.64\times10^{11}$, up to $7.5\times10^{-7}$ above $1.19\times10^{10}$. It costs
  `AdaptiveLevin`, called as production calls it, no accuracy: all 163 integrals are within
  tolerance, worst $2.3\times10^{-9}$. Where $K_c$ spans the kink at $1.19\times10^{10}$ inside the
  check window, a re-match there brings the tight-level error from $1.0\times10^{-7}$ and
  $5.4\times10^{-8}$ to $5.16$ and $5.97\times10^{-10}$; all 16 such cells are within 1.33 times the
  own error. What remains is in `[19-the-ripple-…]`, `[19-the-phase-differs-…]` and
  `[19-levins-work-…]`; the re-selection that would remove the ripple is `[17-kc-…]`'s. **Next
  step:** the user's.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1. **Next step:** the repair, with its code comments; this closes
  when it lands, leaving the `[19-…]` issues.

  **Closed 2026-12-16 by prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md); design §6). The repair has landed in
  both sectors (prompt 22 for $T$, prompt 23 for $G$): neither representation carries $\alpha$ across a
  declared point without re-matching, and the comments D8 requires are at the adapter, both
  re-matches, both consumers and the partition. What remains is in `[19-the-ripple-…]` (inert),
  `[19-the-phase-differs-…]` and `[19-levins-work-…]`.

- **[22-phase-residual-integrand-builds-the-source-grid-and-must-outlive-phase-residual]**
  *(opened 2026-12-15 by prompt 22, its `issues.md` §6)* — `main.py`'s
  `source_grid_spacing_profile` builds the source grid from `phase_residual_integrand`, for both
  sectors (`main.py:785-940`). Prompt 23 retires `phase_residual.py` with $G$'s $\rho$ path.
  **Impact:** if the function goes or changes, the grid moves and every stored value with it.
  **Next step:** prompt 23 keeps it, or moves it bit for bit. Records:
  [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md). Assigned to this
  campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-16 by prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) §1, Q6 and Q11). `phase_residual.py`
  is deleted; `phase_residual_integrand` and its helpers moved byte for byte to
  `ComputeTargets/source_grid_density.py`. The source grids (LambdaCDM 1,778 nodes, QCD 2,034) are
  identical in `float.hex` before and after; the orchestrator compared the moved bodies with the
  dispatch's and QCD's grid itself.

- **[22-the-consumers-cubic-spline-of-m-is-wrong-by-h4-p4-over-384]** *(opened 2026-12-15 by
  prompt 22, its `issues.md` §1)* — `TkSourceFunctions` splines the amplitude $M \sim e^{pu}$
  itself in $u = \log(1+z)$, per piece, as design §1.3 and `consumer_d` do. A cubic spline of it is
  wrong by $h^4p^4/384$ relative at mid-interval: measured at the stored samples' log-midpoints,
  the median matches that to four figures on the constant-$w$ stand-ins ($1.17\times10^{-8}$ at
  $w = 1/3$), and end intervals reach $1.19\times10^{-7}$; on LambdaCDM at $k = 2.16\times10^8$,
  $1.17\times10^{-7}$. A spline of $\ln M$ would be $2\times10^{-10}$. On QCD's ripple cells the
  ripple ($3.4\times10^{-5}$) dominates either way. **Impact:** an error of $T$ per unit envelope;
  probably what sets production's LambdaCDM $T$ error against the tight reference,
  $1.169\times10^{-7}$ (not established cell by cell). The same class as the $d\ln M/dz$ error the
  user removed after prompt 22's Q5 stop. **Next step:** the user's. Records:
  [`t-exact-phase/issues.md`](../../docs/handover/t-exact-phase/issues.md), `out/m_spline_error.txt`.
  Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.
  **Assigned (2026-12-16):** prompt 23, on the user's decision: "If we already know the logarithm is going to be
  better, then we should use that." Prompt 22's figures already show it, so prompt 23 splines the logarithm of
  $T$'s $M$ and of $G$'s amplitude, changes the harness to match, and measures both sectors before and after (its
  Q12). It closes this issue.

  **Closed 2026-12-16 by prompt 23** ([`G-ON-THE-EXACT-PHASE.md`](../../docs/handover/G-ON-THE-EXACT-PHASE.md) §1, Q12). `TkSourceFunctions` splines
  $\ln M$ and `GkSourcePolicyData` $\ln A$, each with a comment giving the figures; the harness was
  changed to match. On LambdaCDM against the tight reference: $T$ $1.169\times10^{-7} \to
  1.45\times10^{-9}$, $dT/dz$ $5.94\times10^{-8} \to 1.80\times10^{-9}$, $G$ $1.12\times10^{-7} \to
  7.19\times10^{-10}$; $M$'s own spline $1.179\times10^{-7} \to 2.230\times10^{-10}$. It did set
  LambdaCDM's $T$ figure: the worst now sits at the representation's own error, $1.44\times10^{-9}$.
  On QCD the ripple dominates either way ($T$ $1.457 \to 1.391\times10^{-4}$; $G$ $1.407 \to
  1.423\times10^{-4}$, 1.1% worse).

Closed by the user's decision, 2026-12-16:

- **[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]** *(opened
  2026-12-15 by prompt 21, its `issues.md` item 1)* — Prompt 21 §2.4 makes every model-grid node
  in $K$'s band a stop, with each declared point's $u\pm\sigma$ and $u\pm2\sigma$: 132–280 stops a
  cell, each restarting $K$'s stepper. Over the 200 cells at $n = 5$, `build_exact_phase` takes
  96.4 s against 23.5 s for `cached_phase_residual` on the same cells (4.1×); the median wall
  ratios are 2.86 (LambdaCDM $T$), 0.57 ($G$), 3.04 (QCD $T$) and 1.76 ($G$), against the 1.54,
  0.154, 1.63 and 1.08 design §2 P2 took from prompt 19. $K$ takes 1.35–8.3× the steps of prompt
  19's run without reading stops (medians per model and sector). A sparser stop set ($t_j$,
  $t_{\rm top}$ and the side stops, with grid nodes read by short integrations of 0.16–14.6 ms
  each) would cost less, and values would still depend on the stop set alone. **Impact:** cost
  only; every reading is within its bar. A change of stop set moves every value of $K$ in its last
  bits, which costs nothing: schema and stored-value changes are free here, and prompt 24's
  rehearsal pair certifies whatever is stored then. **Next step:** prompt 22 measures the sparse
  set for $T$ (its Q10), where the consumers read at grid nodes; the choice is then the user's
  (design §2, P4). Records:
  [`exact-phase-adapter/issues.md`](../../docs/handover/exact-phase-adapter/issues.md),
  `out/cost_summary.txt`. Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-15 by prompt 22** ([`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) §1, Q10, §6), for $T$. On
  11 cells a model, best of three, one arm after the other on the laptop: a $T$ object (compute,
  store, then `TkSourceFunctions`) costs a median 0.211 s on LambdaCDM against 0.105 s today, and
  2.04 s on QCD against 1.16 s (per cell 1.95× and 1.61×; up to 7.3 s at $k = 3\times10^8$). The
  sparse stop set ($t_j$, $t_{\rm top}$ and the side stops) costs **more**: medians 1.41 s and
  17.7 s, 6.7× and 10.3× the fixed set, up to 482 s, because every stored sample is then read by
  a short integration; its solve alone is cheap (0.06 s, 0.75 s). It changes no stored $T$ by more
  than $7.3\times10^{-13}$ of the envelope. Production keeps the fixed set. **Next step:** the
  user's, for $T$; $G$ is prompt 23's.

  **Closed 2026-12-16 by the user's decision**, on prompt 22's Q10. The user: *"In which case it seems
  we should stick with the fixed stop set, and that closes issue 21."* The sparse set's solve is
  cheaper, but its reads are not: every stored sample is then a short integration, so a $T$ object
  costs 6.7× (LambdaCDM) and 10.3× (QCD) the fixed set's, and the values differ by at most
  $7.3\times10^{-13}$ of the envelope. Production keeps the fixed stop set for both sectors.
  Prompt 23 measures $G$'s cost on it (its Q10) and does not measure a sparse arm.

Closed by prompt 22, 2026-12-15:

- **[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]** *(opened 2026-12-14 at prompt
  14's Part A stop)* — Production's Liouville–Green frequency $\omega = \sqrt{Q_z}$
  (`WKB_Tk.Tk_omegaEff_sq`, read by `TkSourceFunctions.omega`) differs from the exact phase rate
  by $(1-m^2)/(8m^2x^2)$, with $m = (1+3w)/2$ and $x = k\tau_s \propto (1+z)^{-m}$ at constant $w$;
  `dlnM_dz` correspondingly. Measured against `mpmath` Bessel functions over $x = 10$–$1000$:
  $c_2 = 0.0550013$ at $w = 2/9$ (predicted 0.055) and $0.0703142$ at $w = 1/5$ (0.0703125);
  zero at $w = 1/3$, where the error is $O(x^{-4})$. No term is missing from $Q_z$; first-order
  Liouville–Green drops $\tfrac12\{\theta, z\}$, which in $z$ contains the Schwarzian $\{x, z\}$,
  zero only for the Möbius map of exact radiation. **Impact:** production's $T$ freezes a phase
  offset of $c_2/x$ at the hand-over (2.9e-3 rad at $x \approx 19$, $w = 2/9$), wherever
  $w \ne 1/3$: small near the QCD transition, up to $c_2 = 0.375$ towards matter domination.
  `[07-lg-derivative-truncation-at-handover]`'s $O(x^{-4})$, the 5e-4
  `REALISTIC_LEVIN_THRESHOLD` and `test_tk_source_functions.Fixture.theta_exact`'s docstring
  rest on the radiation-only premise. `WKB_Gk` forms $G$'s frequency the same way and very likely
  carries the same error. The measurement is prompt 14's, in its paused worktree
  (`docs/handover/b2a/measurement/omega_scaling.py`, uncommitted); prompt 16's control arm
  reproduces it in committed records. **Next step:** prompt 16 measures the two repairs; the user
  then chooses one, and it lands before B2a resumes and before E1. Assigned to this campaign.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-12-14 by prompt 16** ([`EXACT-PHASE-PROTOTYPE.md`](../../docs/handover/EXACT-PHASE-PROTOTYPE.md)).
  Confirmed by its control on constant-$w$ stand-ins, with production's `TkSourceFunctions.omega`
  and `.dlnM_dz`: $c_2$ within $3\times10^{-6}$ relative of $(1-m^2)/(8m^2)$ at $w$ = 2/9, 1/5 and
  1/9. $G$ carries the same coefficient:
  `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, opened. $L_x$ removes it
  ($|c_2| \le 1.1\times10^{-7}$; slope −4.00). On production's LambdaCDM it is second order in the
  hand-over window, where $L_x$ and $L_z$ agree to rounding and production's error is the radiation
  $-1.5/x^4$; it acts near $x_{\rm prod}$ ($\le 9\times10^{-8}$ rad of phase). QCD not measured.
  Repair not chosen: 16 reports $L_x$, $K$ and $K_c$ side by side and recommends nothing. **Next
  step:** the user chooses a repair; it lands before B2a resumes and before E1.

  **Repair chosen 2026-12-14 by the user: $K_c$**, the exact non-oscillatory phase by collocation.
  It is to be built as a generic Kummer solver in a package shared with `AdaptiveLevin`, which
  stays extractable, and the phase keeps its form
  $\theta = -[k\,\tau_s.\text{delta} + R.\text{delta}]$. **Next step:** prompt 17 measures where
  the solve can start for $T$, whether its phase holds to $z = 0.1$, and its size and cost on
  LambdaCDM and QCD. The user then decides on the hand-over window, and the repair's prompts
  follow.

  **Narrowed 2026-12-14 by prompt 17** ([`COLLOCATION-DOMAIN.md`](../../docs/handover/COLLOCATION-DOMAIN.md),
  [`collocation-domain/issues.md`](../../docs/handover/collocation-domain/issues.md) §1). Measured on
  production's QCD, $K_c$ against production from $T$'s numeric stop to $z = 0.1$
  ($z_{\rm top} = z_{e3}$, degree 24): phase $3\times10^{-6}$–$3\times10^{-3}$ rad, matched amplitude
  $\le 1.0\times10^{-4}$, `dlnM_dz` $\le 2.8\times10^{-4}$ relative, at the 35–38 of 50 $k$ where
  $K_c$ solved the whole domain (the rest are
  `[17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]`). Across the
  transition $1 - 3c_s^2$ at the stop runs from $-7\times10^{-4}$ to 0.248. On LambdaCDM the repair
  is $+1.34\times10^{-4}$ rad at every $k$, `[00-tk-lg-truncation-floor]`'s $0.5/x_T^3$ at
  $x_T = 15.51$, not this term; the orchestrator recomputed it at $k = 10^5$ from its own call of
  `cached_phase_residual`. **Next step:** the user decides the hand-over window and the solver's
  domain rule, acceptance test and break-point treatment; the repair's prompts follow.

  **Narrowed 2026-12-14 by prompt 18** ([`HYBRID-PHASE.md`](../../docs/handover/HYBRID-PHASE.md) §5.3, [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md)): the first check against the
  numerical solution itself. Production's present representation ($L_z$'s $\omega$,
  `cached_phase_residual`'s $\rho$), matched at the numerical stop by production's formula and read
  against production's numerical $T$ at every source-grid sample from the stop to $z_{e6}$, errs by
  up to $1.41\times10^{-4}$ of the envelope on LambdaCDM and $4.96\times10^{-3}$ on QCD. The
  numerical $T$'s own error there, measured by tighter re-runs, is at most $3.9\times10^{-8}$. The
  hybrid ($K_c$ below a junction at $e^5$, prompt 16's $K$ above it) reproduces the numerical $T$
  to within that error at all 50 $k$ on LambdaCDM, and on QCD wherever no break point lies in the
  window (`[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]`,
  `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`). **Next step:** the user
  decides between the hybrid, a deeper hand-over and neither; the repair's prompts follow.

  **Narrowed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §7, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). With $K$ carried continuously across
  every declared point in its band and the representation re-matched at every declared point,
  option (d) reproduces production's numerical $T$ within 10× its own error at 50 of 50 $k$ on QCD
  too (every $n$ and setting, worst 1.3×), against 37 of 50 in prompt 18. The repair from
  production's present phase is material at all 648 QCD readings, largest $9.88\times10^{-3}$. In
  the band from $z_{e5}$ to today's stop, (d) hands production's consumer splines at most
  $1.46\times10^{-4}$ ($T$) and $2.40\times10^{-4}$ ($dT/dz$) of the envelope on QCD, all above the
  discontinuity (`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`),
  and $1.2\times10^{-7}$ on LambdaCDM. A hand-over at $e^5$ with (b)+(c) hands them up to 0.17
  (`[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]`). **Next step:** the user
  decides between option (d) and a hand-over at $e^5$, and the break-point treatment; the repair's
  prompts follow.

  **Decided 2026-12-15** (README §7 **D8**): option (d) with R1. **Next step:** the production repair,
  designed in [`docs/handover/PHASE-REPAIR-DESIGN.md`](../../docs/handover/PHASE-REPAIR-DESIGN.md); its prompts follow the design's review.

  **Closed 2026-12-15 by prompt 22** ([`T-ON-THE-EXACT-PHASE.md`](../../docs/handover/T-ON-THE-EXACT-PHASE.md) §1, Q5; design §6).
  Production's $T$ is now built on the exact phase, producer to consumer: `TkWKBIntegration` from
  `cached_exact_phase`, `TkSourceFunctions` with $\omega = \sqrt A + \varphi'$. Prompt 16's control,
  repeated on prompt 21's `ConstWModel` with production's `TkSourceFunctions.omega` and `.dlnM_dz`,
  fits $\lvert c_2\rvert \le 8.9\times10^{-8}$ in `omega` and $\le 4.9\times10^{-9}$ in `dlnM_dz` at
  $w$ = 1/3, 2/9, 1/5 and 1/9, against a threshold of $5\times10^{-6}$ fixed in `rules.md` before the
  run and $0.0550013$ before at $w = 2/9$. On the way it stopped once: the consumer's cubic spline
  of $d\ln M/dz \sim e^{-u}$ itself is wrong by $h^4/384$ at mid-interval, which the fit read as
  $c_2 \approx -6.8\times10^{-5}$ at $w = 1/5$; the user chose to spline $(1+z)\,d\ln M/dz$ instead,
  and the code comment at the segmented splines says why. $G$'s half is
  `[16-the-gk-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]`, open until prompt 23.

Closed by follow-up commits to prompt 20, 2026-12-15:

- **[20-ks-radau-failure-refusal-has-no-test]** *(opened 2026-12-15 by prompt 20, its `issues.md`
  item 6)* — `integrate_kummer` refuses when `scipy`'s Radau reports failure
  (`KummerSolveError.RADAU_FAILED`), as design §2 P3 requires, but no test reaches that branch: on
  the stand-ins Radau does not fail. The prompt asked for three refusal tests (max depth, the
  stricter test, the step cap), and each was seen to fail with its refusal removed. **Impact:** the
  fourth refusal is untested. **Next step:** a test problem built to make the stepper fail.
  Records: [`collocation-package/issues.md`](../../docs/handover/collocation-package/issues.md).
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-15 by a follow-up commit to prompt 20.** `Collocation/tests/test_kummer_ivp.py`
  adds `Blowup`, a problem on which $p' = p^2/2$ (with $\alpha_{\rm lead}$ negligible and
  `dln_alpha_lead` and `q_rest` zero), so that from $p(0) = 1$ the solution $p = 2/(2-t)$ blows up
  at $t = 2$. Radau's step falls below the spacing of the floats there and the stepper fails.
  `test_a_failed_radau_step_refuses` checks that the run raises `KummerSolveError` with reason
  `RADAU_FAILED`. It also checks that with `refuse=False` the result says so, names a failure $t$
  within $10^{-6}$ of 2 (measured: 2.00000000000003, after 5,175 steps), and holds no state at
  $t_{\rm top}$. With the refusal branch made unreachable, the test failed. `Collocation/tests`
  went from 25 to 26 tests, all passing.

- **[20-adaptivelevins-tests-still-import-utilities]** *(opened 2026-12-15 by prompt 20, its
  `issues.md` item 3)* — `AdaptiveLevin` no longer imports `utilities`, but
  `AdaptiveLevin/tests/test_levin_quadrature.py:21` still does, for `format_time` in progress
  prints. Prompt 20 forbade editing an existing `AdaptiveLevin` test, and §2.5's boundary covers the
  library, not its tests. The prompt's Gate grep, written as finding one line, found these two.
  **Impact:** `AdaptiveLevin` cannot be extracted with its tests as they stand. **Next step:** the
  test imports `levin_quadrature._format_time` instead. Records:
  [`collocation-package/issues.md`](../../docs/handover/collocation-package/issues.md). Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-15 by a follow-up commit to prompt 20.** `test_levin_quadrature.py` imports
  `levin_quadrature._format_time` (as `format_time`, so its four progress prints are unchanged), and
  `test_levin_format_time.py` compares `_format_time` with `utilities.format_time`'s strings, taken
  at b3ec00810 and written into the test. A new test in `test_levin_import_boundary.py` checks that
  no module under `AdaptiveLevin/tests/` imports a module of this repository other than
  `AdaptiveLevin` and `Collocation`. It was seen to fail with a `utilities` import put back.
  `AdaptiveLevin/tests` went from 170 to 171 tests, all passing. Tests that execute old sources
  fetched with `git show` are outside what an `ast` check sees:
  `[20-adaptivelevins-parent-comparison-tests-need-this-repositorys-history]`, opened in §3.

Closed by the user's decision D8, 2026-12-15:

- **[19-a-hand-over-at-e5-hands-the-consumers-errors-of-order-one]** *(opened 2026-12-15 by prompt
  19, its `issues.md`)* — With the hand-over moved to $e^5$ under prompt 17's rules (b)+(c), the
  consumers read the numerical solution through their splines in the band between that stop and
  today's (`TkSourceFunctions._build_numeric`'s $T$ and $dT/dz$, `GkSourcePolicyData`'s $G$), at up
  to 2.1 rad ($T$) and 3.5 rad ($G$) per source-grid interval. Measured in Part 4, off the nodes,
  over the envelope: LambdaCDM $T$ $0.171$, $dT/dz$ $0.143$, $G$ $1.83$; QCD $0.162$, $0.136$,
  $1.82$. The node values' own error is at most $1.6\times10^{-8}$ ($T$) and $1.1\times10^{-7}$
  ($G$), so the splines, not the solution, set the error; the orchestrator recomputed two
  intervals from its own spline and reference (0.1648 against 0.1652; 0.0194 against 0.0192).
  Today's hand-over, read the same way over its last intervals, is $4.6$–$6.7\times10^{-5}$ ($T$)
  and $5.2$–$5.6\times10^{-2}$ ($G$), which item D1 and `[06-source-spline-residual-vs-handover]`
  describe. **Impact:** under that design the error handed on in the band is of order one for
  $G$. **Next step:** the user's. Records: [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md), `out/p5_readings_part4.txt`.
  Assigned to this campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-12-15 by the user's decision** (README §7 **D8**). The hand-over stays at today's stop
  under option (d), so no consumer reads the numerical solution at $e^5$'s spacing. The measurement
  stands as the reason. Today's hand-over baseline it read beside it ($T$ $4.6$–$6.7\times10^{-5}$, $G$
  $5.2$–$5.6\times10^{-2}$) belongs to `[06-source-spline-residual-vs-handover]`, which stays open.

Closed by prompt 19, 2026-12-15 (records in [`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) and [`docs/handover/hybrid-breakpoints/`](../../docs/handover/hybrid-breakpoints/)):

- **[18-k-restarted-with-the-same-state-at-a-break-point-is-not-the-continued-solution]** *(opened
  2026-12-14 by prompt 18, its `issues.md`)* — Prompt 18 restarts $K$ across a break point with
  the state $(y, p, R)$ unchanged. Because $y = \ln(\alpha/\alpha_{\rm lead})$, $\alpha$ then jumps
  with $\alpha_{\rm lead}$, while the numerical $T$ and $G$ carry the function and its derivative
  across, so that $\alpha$ is continuous and $p$ jumps by $-\Delta a_t$ (the friction coefficient
  in $t$). At $z = 8.64\times10^{11}$ $\alpha_{\rm lead}$ jumps by $-5.27\times10^{-4}$ ($T$) and
  $-1.38\times10^{-4}$ ($G$); at $1.19\times10^{10}$ by $\sim10^{-12}$–$10^{-9}$, harmless. Measured
  on QCD at every $n$, at the 13 ($T$, $k \ge 4.22\times10^7$) and 14 ($G$, $k \ge 3.59\times10^7$)
  $k$ where $8.64\times10^{11}$ lies between the stop and $z_{e6}$: the hybrid's error against the
  numerical solution is $1.7$–$4.1\times10^{-4}$ ($T$) and $0.56$–$2.1\times10^{-4}$ ($G$) of the
  envelope, 210–14,000 times the numerical error; the eight settings agree to $10^{-10}$, so
  self-convergence cannot see it. A continuous restart (18's variant c) brings every such cell to
  $6.88$–$6.89\times10^{-5}$, the next issue. **Impact:** the hybrid's rule at a break point, not
  $K_c$. **Next step:** the user's. Records: [`hybrid-phase/issues.md`](../../docs/handover/hybrid-phase/issues.md), `out/p3_readings.txt`. Assigned to this
  campaign. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Next step (2026-12-14):** prompt 19 measures carry-and-re-match (R1), re-select-and-re-match
  (R2) and hand-over-below (R3) at every declared break point in $K$'s band, against the numerical
  $T$ and $G$, and R1's ripple as Levin sees it.

  **Closed 2026-12-15 by prompt 19** ([`HYBRID-BREAKPOINTS.md`](../../docs/handover/HYBRID-BREAKPOINTS.md) §5.1 and §7.1, [`hybrid-breakpoints/issues.md`](../../docs/handover/hybrid-breakpoints/issues.md)). The same-state restart is
  not used. $K$ restarted continuously at every point it crosses (18's variant c: $\alpha$
  continuous, $p$ moved by $-\Delta a_t$), with the representation re-matched there (R1), is within
  10 times the numerical solution's own error in all 163 QCD cells with a declared point in $K$'s
  band (1,304 of 1,304 cell-settings, worst 1.3×). Option (d) built that way is within it at 50 of
  50 $k$ on both models, both sectors, $n$ = 4–6 and both settings. What the continuous restart
  left, $\tfrac12\Delta H/H$, is `[18-the-representations-amplitude-jumps-with-h-at-qcds-break-points]`,
  narrowed the same day.

Closed at `levin-phase-floor`'s close, 2026-12-12, on the user's word (that board's Decisions, **Campaign close**). Each was assigned to that campaign on 2026-10-25 and stayed here:

- **[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]** *(opened 2026-09-23
  by the A3 baseline run, not by a prompt)* — on production's **squeezed** triples the source
  integral's tolerance pair cannot be met, the Levin bisection runs to
  `DEFAULT_LEVIN_MAX_DEPTH = 20`, and the row is stored unconverged at **220× the cost of a row
  that stops short of the cap**. Measured over all **7600** `QuadSourceIntegral` rows in
  `var/datastores/handover-A3-baseline-lambdacdm-shard*.sqlite`, on the tree at `704a12e` (clean):

  | `WKB_Levin_max_depth` | rows | mean `compute_time` |
  |---|---|---|
  | NULL (no Levin call) | 2489 | 0.062 s |
  | 1–19 | 3054 | 0.776 s |
  | **20** | **2057** | **170.6 s** |

  The cap is a cliff, not a scaling: `max_depth` on the expensive rows is **20 exactly, with zero
  variance**. Depth-20 rows carry **97.5 of the store's 98.2 CPU-hours**, and **43.2 %** of them
  (889) are stored with `total_converged = 0`. Of the 195 rows costing more than 60 s, **74.4 %**
  are unconverged. The cost is **entirely Levin**: `WKB_Levin_elapsed` sums to **351,296 s** of the
  **353,489 s** of `compute_time`, against **9 s** of `numeric_quad_compute_time` across all 7600
  rows.

  **The mechanism.** `_adaptive_levin` accepts a region on
  `resolved = abserr < local_atol or relerr < rtol` (`AdaptiveLevin/levin_quadrature.py:1991`, and
  again at `:2179`), and `local_atol` is `atol` distributed across subregions **by length share**
  (`_local_atol`, `:1672`). These rows reach `WKB_Levin_num_regions` of up to **1,530,190**, so a
  region's share of `atol = 1e-32` is around **1e-38** and the first branch is dead. Everything
  must then clear `rtol = 1e-8` against a phase representation that delivers about six digits: the
  median `total_abserr / |total|` on the expensive rows is **2.15e-06**. `levin_quadrature.py:2327`
  describes this state in its own words — *"the cost can be two orders of magnitude higher than
  necessary"* — and the measured ratio is 220.

  **Which constant, and why the change that caused it was reasonable.** `5255ac0` (2026-09-10)
  tightened `DEFAULT_QUADRATURE_ATOL` from `1e-25` to `1e-32`, on `prompts/source-remediation`
  log 12's finding that at `1e-25` ~58 % of production work items "converged" before doing any
  work. That finding is not in dispute and the direction was right. What the change also did,
  unmeasured, is remove the only reachable branch for **this** geometry: the expensive rows have
  median `|total| = 3.31e-24`, so at `1e-25` `atol` was met immediately and at `1e-32` it cannot be
  met at any subdivision. The regime moved from `atol`-bound to `rtol`-bound, and `rtol = 1e-8` is
  unattainable here. **The defect is the pair, not the tightening**: nothing sized `rtol` for a
  phase that cannot deliver eight digits, because until `5255ac0` `atol` was hiding it.

  **Why the sweep that already exists did not see it.** `prompts/tolerance-convergence` prompt 06
  swept exactly this axis and reported `atol` **inert over twenty-eight decades**
  ([`QUADSOURCE-READONLY.md`](../../docs/tolerance-convergence/QUADSOURCE-READONLY.md) §0
  finding 1, §4). **That measurement stands and is not superseded.** It measured the *residual*, on
  the eighteen offline cases of `test_quadsource_integral.py`, and on those cases `atol` is inert.
  It could not see this for two reasons, both structural: its instrument has **no `(k, q, r)`
  triangle** — the squeezed geometry below does not occur in a single constant-$w$ configuration —
  and the statistic that moves is the **cost**, which a residual sweep does not record. Its own
  finding 4 recorded `DEFAULT_LEVIN_MAX_DEPTH = 20` and `limit = 100` as **never chosen**; this
  entry is what that costs. A different question on a different instrument, not a contradiction.

  **The geometry, exactly — three conditions, all necessary.** (i) **`r == k ≫ q`**, the hard leg
  on the response and a soft `q`: every worst triple has this shape, and the mirror `k ≪ q ≈ r`
  costs 0.3 s. (ii) **mid-range `k`**: the blow-up peaks at `k = 9.7e6`/Mpc and is **absent at both
  ends** — `k = 1e5` has zero rows over 60 s, and so does `k = 3e8`. (iii) **low `z_response`**,
  i.e. large `eta_response`: within one triple the cost grows roughly as $\eta_R^3$ and then
  flattens as the cap binds. For `(k, q, r) = (9.7e6, 9.85e5, 9.7e6)`: **15.5 s** at $z = 8343$
  ($\eta_R = 50.8$), **737 s** at $z = 1589$, **6245 s** at $z = 174$, **12,714 s** at $z = 11$.
  Binned by $k\eta_R$ the **median** cost is flat at ~1.3 s across **twelve decades** — Levin is
  doing what Levin is for — and only the mean moves. Any statistic that does not separate the tail
  will miss this.

  **Impact.** Cost, and what a stored `total` is worth. At the settings that shipped, finishing the
  baseline costs **8–10 wall-days** on six CPUs (the issue below), and 74 % of what it would add is
  unconverged. It also reaches **E1** and **B2**, which re-score against this store, and it
  narrows `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]` below.

  **Measured 2026-09-23** by
  [`docs/handover/quadsource_atol_sweep.py`](../../docs/handover/quadsource_atol_sweep.py) — nine
  fixed production work items (four severe, three moderate, two controls) over eight tolerance
  pairs, through main.py's own pipeline by five exact substitutions. The zero point is the
  baseline's own rows, read back as lookups: 7237.2 s over the nine, 7 at depth 20, 5 unconverged.
  Each cell is the worst relative difference of `total` against that zero point over the nine:

  | `atol` | `rtol` | worst $\lvert\Delta\rvert/\lvert total\rvert$ | time, 9 cases | speed-up |
  |---|---|---|---|---|
  | 1e-22 | 1e-8 | 1.8e+00 | 3.0 s | — |
  | 1e-25 | 1e-8 | 1.8e+00 | 2.5 s | — |
  | 1e-28 | 1e-8 | 3.2e-01 | 5.6 s | — |
  | 1e-30 | 1e-8 | 1.1e-02 | 100.5 s | — |
  | 1e-32 | 1e-5 | 1.1e-02 | 4.9 s | ×1477 |
  | 1e-32 | 1e-6 | 1.1e-02 | 31.1 s | **×233** |
  | **1e-32** | **1e-7** | **1.9e-06** | **1060.5 s** | **×6.8** |
  | 1e-32 | 1e-8 | — (reference) | 7237.2 s | 1 |

  **`rtol` is the lever and `atol` is not**, which is the opposite of what the cost alone
  suggested. Relaxing `atol` collapses the cost and **destroys the answer**: at 1e-22 and 1e-25
  several cases return with the *wrong sign*, and 1e-28 is still 32 % out. So `5255ac0` was right
  in a stronger sense than log 12 claimed for it — 1e-25 is too loose on *this* geometry, not only
  on the grounds log 12 gave — and `atol` is emphatically **not** inert here, which is a second
  way prompt 06's finding does not transfer. At production `atol`, `rtol = 1e-7` reproduces every
  one of the nine to **1.9e-06** at **1/6.8** of the cost, and `rtol = 1e-6` gives seven digits on
  eight of nine at **1/233**, with one case (the $z = 1589$ moderate) pinned at 1.1e-02 — that
  same case pins the 1e-30 and 1e-5 rows too, so it is a property of the case and not of the
  tolerance.

  **Two qualifications ship with this table, and the first is the binding one.** (i) The
  `(1e-32, 1e-8)` reference is itself stored `total_converged = 0` on **5 of the 9** cases, so
  "agrees to 1.9e-06" means *agrees with a number the code declined to certify*, not with truth.
  This sweep has no independent oracle and `analytic_rad` cannot be one — prompt 06's finding 3
  established that it is computed at the caller's own pair and moves with it. (ii) All nine cases
  sit at $z_{\rm response} \ge 43.7$; the 1024 items at $z \le 6.32$ that
  `[a3-baseline-quadsource-integrals-are-1680-short]` records as never attempted are **unmeasured
  at every tolerance**, and their $\eta_R$ reaches 2.8× the largest sampled here. The speed-ups
  above must not be extrapolated into that block, which is where most of the cost is.

  Incidentally confirming the issue below: at `rtol = 1e-6` seven of the nine rows are still
  flagged unconverged while agreeing to seven digits. At `atol = 1e-32` the `atol` branch of
  `resolved` can never fire, so `total_converged` carries almost no information.

  **The full record, with every table and the structural correction of §6, is
  [`docs/handover/QUADSOURCE-TOLERANCE-SWEEP.md`](../../docs/handover/QUADSOURCE-TOLERANCE-SWEEP.md)**,
  written against `050a7e3` on a clean tree. It is transcribed rather than regenerable: the sweep
  store it was measured on is disposable and is being deleted, so the numbers live in the document
  (`prompts/run-registry` README §0 item 4).

  **Phases 2, 3a and 3b, measured 2026-09-23/24**, extend that table into the two bands phase 1
  could not see. Phase 1's nine cases all sit at $z_{\rm response}$ between 43.7 and 1589, which
  is one band of three.

  | band | cases | `rtol` 1e-6 | `rtol` 1e-7 | cost at 1e-7 | what limits it |
  |---|---|---|---|---|---|
  | seam, $z_{\rm response} > z_{\rm min}$ | 9 | 1.01e-06 | 9.97e-07 | 7.7 s | floor ~1e-06 |
  | mid, $z_{\rm response}\sim10^3$ (c5) | 9 | **1.1e-02** | 1.9e-06 | 1060 s | **quadrature** |
  | low, $z_{\rm response} \le 6.32$ | 4 | 1.08e-05 | 2.84e-06 | 2598 s | floor ~1e-05 |

  (Each figure is the worst relative difference over that band's cases against its own tightest
  rung, which is 1e-8 for the seam and low bands and 1e-8 for the mid band.)

  **Corrected 2026-10-02** (`a3-v2-readiness`, the orchestrator's review of prompt 01): the seam
  row's `rtol` 1e-7 cell, 9.97e-07, is not against the tightest rung. The sweep's §4 gives
  9.97e-07 for **1e-6 against 1e-7**, and **8.26e-07** for 1e-7 against 1e-8, which is the figure
  this column means. The conclusion is unchanged. The seam row's 1e-6 cell, 1.01e-06, is not in
  §4, and was not re-derived.

  **`rtol = 1e-7` is the loosest rung converged in all three bands, and 1e-6 is ruled out by the
  mid band alone.** c5 — $(k, q, r) = (3.09\text{e}6, 1\text{e}5, 3.09\text{e}6)$ at
  $z_{\rm response} = 1589$ — is the case that decides it: there `rtol` 1e-5 and 1e-6 agree with
  *each other* to 3.6e-04 and are both **1.1e-02** from the converged value, which 1e-7 reaches in
  245 regions and 1e-8 confirms to 1.0e-06 after 24,015. Two loose rungs agreeing is not
  convergence, and c5 is the counterexample inside this sweep.

  **Phase 3b settles the low band, and the plateau there is real.** Four rungs across three
  decades agree to ~1e-05; on $k = q = r = 3.05\text{e}7$, $z = 0.1$ the 1e-7 and 1e-8 answers are
  **bit-identical** (same value, same 50,043 regions); and the 1e-7 → 1e-8 step is *smaller* than
  the 1e-6 → 1e-8 step, which is the opposite of the c5 signature. So low $z$ is limited by the
  representation and not by the quadrature, and no tolerance reaches beneath that floor — the
  lever there is **D1**/**D2**, not this constant. The region counts say the same thing: 52 → 698
  → 152,634 → 1,238,448 across the four rungs on one case, for a change of 1e-05 in the answer.

  **For science outputs, someone should re-run at `rtol = 1e-9`** (user, 2026-09-24). There is no
  oracle that could substitute: `domenech.py` and `kohri_terada.py` are both constant-$w$ and
  production is LambdaCDM with the Saikawa–Shirai QCD equation of state, so self-convergence is
  the only instrument and one rung tighter is the only way to use it. The qualification to carry
  with that recommendation is the band structure above — at low $z$ a tighter rung will buy cost
  and no accuracy, because the floor is not quadrature; the band where 1e-9 could still bite is
  the mid one, where 1e-7 was still moving.

  **Clarified by the user, 2026-10-02** (`prompts/a3-v2-readiness` README §6.1, D1): `1e-9` meant
  **one rung tighter than the pair a store is built at**. It was said when `1e-8` was the shipped
  `rtol`. A3 v2 is built at `(1e-32, 1e-7)`, so its science check is `1e-8`. The same day the user
  decided that `DEFAULT_QUADRATURE_RTOL` itself becomes `1e-7` (D2, that campaign's prompt 01), so
  that `main.py`, `--build` and `extract_QuadSourceIntegral_data.py` share the pair. That is a change
  to a constant this board says is not its to take; the decision is the user's, recorded there.

  **Shipped 2026-10-02** (`prompts/a3-v2-readiness` prompt 01, `2a44f7e`):
  `DEFAULT_QUADRATURE_RTOL` is now `1e-7`. **This issue stays open.** The dead `local_atol` branch
  and the depth cap `DEFAULT_LEVIN_MAX_DEPTH = 20` described above are unchanged, and
  `DEFAULT_QUADRATURE_ATOL` is still `1e-32`; what changed is that the shipped pair is the one the
  sweep found converged in all three bands.

  **Next step:** regenerate the store at `(atol, rtol) = (1e-32, 1e-7)` (see that issue for the
  decision and the scope). **The remedy for the constant itself is not this campaign's to take.** `DEFAULT_QUADRATURE_ATOL` and `DEFAULT_QUADRATURE_RTOL` belong to
  `prompts/levin-refactor` and `prompts/qsi-phase-groups` (`tolerance-convergence` README §0.4),
  and `DEFAULT_LEVIN_MAX_DEPTH` is owned by nobody. This board measures and hands over. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-10-25 by prompt 08 (the user's decision the same day): the cliff survives at
  `rtol = 1e-7`.** A3 v2, the store regenerated at `(1e-32, 1e-7)`, holds all 9280 rows, and prompt
  08's depth census (the method of the table above, reproduced as
  `docs/handover/a3-v2/after/scripts/depth_census.py` and re-counted by the orchestrator with
  `sqlite3` `mode=ro`) gives: NULL 2489 rows, depth 0 99, 1–19 4427, **depth 20: 2265 rows at a mean
  454 s, 1179 of them unconverged (52.1 %)**; **286.3 CPU-hours, 285.8 of them at depth 20**, 249 in
  the low band ($z < 9$) the baseline never reached; up to 966,508 regions. The most expensive rows
  have this entry's `r == k ≫ q` geometry. So `rtol = 1e-8` was not the cause: the length-share
  `local_atol` mechanism above, on squeezed triples, is, and it persists one decade looser. **What
  stands:** the sweep's finding that `rtol = 1e-7` is converged *in value* in every band; it does not
  relieve the *cost*, and the low band is representation-limited (D1/D2). **What remains:** the
  remedy, owned as before by `levin-refactor` / `qsi-phase-groups`, with `DEFAULT_LEVIN_MAX_DEPTH`
  owned by nobody. The comparison is not like-for-like (the pair differs, the baseline lacked 1680
  items, no per-band baseline figure exists): `docs/handover/A3-V2-VERIFICATION.md` §3.

  **Narrowed 2026-10-25 by an analysis of A3 v2, not a prompt — a hypothesis, not yet a
  measurement.** [`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md) §2.
  - **The finding.** On the depth-20 rows, the declared `total_abserr/|total|` tracks
    $\varepsilon k\eta(z_{\rm response})$, the double-precision floor of the phase the driver is
    handed: log–log slope 0.84 over 1666 mid- and low-band rows, median ratio 2.2
    (`docs/handover/a3-v2/findings/depth20_floor.txt`). `gktk-remedial` Layer 1 measured the phase
    delivered at exactly that floor.
  - **The proposed mechanism.** On `r == k`, the slow phase group is a sum of separately reduced
    remainders whose large $\tau_s$ terms should cancel. What is left is non-smooth jitter at the
    floor, which no subdivision resolves. Only `depth_max` can end the bisection: the
    length-share `local_atol` above is dead, and `phase_limited`'s eq. (151) floor has no term for
    error in the input phase.
  - **The refinement.** The length-share mechanism is the reason no exit exists; the floor is what
    drives the bisection to the cap.
  - **What would decide it.** Findings §2.6 is the test, read-only or offline, and §2.7 is a
    three-layer remedy.
  - **Owner: still none.** The findings document is written to plan a campaign from.

  **Assigned (2026-10-25):** to [`prompts/levin-phase-floor`](../levin-phase-floor/README.md), opened
  that day from findings §2 on the user's decision. It owns the cliff's cause and remedy (§2.7
  layers 1–3); this entry stays here and is narrowed or closed here. Its planning reconnaissance
  (that README §0.2) refines "the slow group" above. Over the 629 depth-20 rows of more than
  100 s:
  - the slow `G+r` on `r == k` carries 52.7 % of the per-group Levin time;
  - the fast `G-r` carries 33.5 %, and the lone `G` 6.3 %.

  So the campaign carries a second hypothesis beside this one: $G$'s own remainder carries the floor
  into every group containing $G$.

  **Narrowed 2026-10-25 by `levin-phase-floor` prompt 01**, a census of every per-group record in
  A3 v2:
  - **The floor is not confined to cancelling groups.** 43.9 % of the depth-20 Levin time is on
    groups with no cancelling pair ($S = 0.4385$).
  - **Both classes track $\varepsilon k\eta_R$.** Cancelling groups have a slope of 0.968 and a
    median $e_g/F$ of 2.12; the rest have 0.822 and 1.49.
  - **So H-cancel fails as the whole account, and H-anchor holds** (P1–P2).
  - **The "slow group" above does not cancel exactly** (that campaign's
    `[01-slow-group-leading-terms-do-not-cancel]`). $G$'s phase runs at $k/H$ and $T$'s at
    $c_s k/H$, so on `r == k` the slow group `G+r` is about 3.7 times slower than `G-r`, not
    stationary. The "cancel identically" of the second bullet above is overstated.

  The cost still sits where the floor exceeds `rtol`. [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §1.

  **Narrowed (2026-10-25, levin-phase-floor 03):** seven depth-20 rows re-run bit-identically and
  instrumented.
  - **Every depth-20 region is a Clenshaw–Curtis fallback region**, 189,196 of 189,196, so the
    bisection to the cap is in `_adaptive_levin`'s `is_direct` branch (that campaign's
    `[03-depth20-regions-are-all-clenshaw-curtis]`).
  - **The discrepancy that drives it does not fall with refinement:** flat in $h$ from depth 10 to
    20 (slopes 0.027–0.089), at $D/\sigma_\theta$ 0.078–0.113.
  - **Removing the phase jitter alone lowers it by 3.1e6–2.4e8**, to round-off; and `phase_err`
    reaches `abserr` in only 0.85 % of the depth-20 regions.
  - Prompt 03's M3 fails on its slope clause as written, so the mechanism verdict as written does
    not hold; that campaign's gate G1 decides how it is read.

  [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §3.

  **Narrowed (2026-10-25, `levin-phase-floor` 04):** on 03's seven depth-20 rows the cap is the
  phase floor's.
  - **With it removed,** whether by exact remainders or by taking $k\tau_R$ out of $G$'s phase
    alone, the rows need 66–167 regions instead of 22,147–52,909, and none reaches depth 20 at
    `rtol = 1e-7`. The `1e-7` pair is then reachable on them.
  - **At `1e-8`** a single short chain per group still reaches the cap
    (`[04-x-at-1e-8-still-reaches-depth-20]`). The jitter-free totals at `1e-7` and `1e-8` differ by
    at most 6.7e-6 relative.

  [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §4.

  **Narrowed (2026-10-26, `levin-phase-floor` 05): the cap goes in production code, where it is
  still there.** Layer 1(a) (`120fdfe`) takes $k\tau_R$ out of $G$'s phase.
  - **The capped rows.** On the 11 sampled A3 v2 depth-20 rows still capped under B1's code, no
    region reaches depth 18 at `rtol = 1e-7`. The maximum depth is 5–11 at `1e-7` and at `1e-8`,
    and the time is 644 s → 4.4 s.
  - **The declared error.** It holds against `1e-8` on all 11.
  - **On two uncapped mid rows** the `1e-7` error misses the change to `1e-8`: by 1.29× on
    `mid-G-r-3` (2.7e-6 relative) and 1.70× on `mid-G-3` (3.0e-7). That is an ordinary-row
    tolerance effect, not the floor (its W5).
  - **20 of the 31 sampled stored depth-20 rows** are not capped under B1's code at all
    (`[05-b1-uncaps-most-cheap-depth-20-rows]`).

  [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.2.

  **Closed 2026-12-12 at `levin-phase-floor`'s close, on the user's word** (that board's Decisions, **Campaign close**; [`closing-triage.md`](../levin-phase-floor/orchestrator/closing-triage.md) §8). The depth-20 cliff this entry records is gone. At `levin-phase-floor` 08's code, on its census of A3 v2's 9,280 rows at `1e-7` and `1e-8`, the length-share `local_atol` this entry blames is removed (since that campaign's 06c), no call at `1e-7` reaches the depth cap, and one call of 144,741 at `1e-8` does, held by its own round-off floor (that board's §2.4, D-cap and D-atol). The pair `(1e-32, 1e-7)` is reachable, and that campaign's G3 kept `DEFAULT_LEVIN_MAX_DEPTH = 20` as a cost guard. The user: *"Yes, I accept the table and all four decisions"*

- **[a3-baseline-unconverged-rows-are-stored-and-cannot-be-removed]** *(opened 2026-09-23 by the A3
  baseline run, not by a prompt)* — `QuadSourceIntegral` records `total_converged` and
  `total_phase_limited`, and **nothing reads either**. A row whose bisection ran to the depth cap
  without meeting a tolerance is written, keyed, and served to every later consumer exactly like a
  row that converged. In the A3 baseline store that is **889 rows** (43.2 % of the 2057 at depth
  20, 11.7 % of all 7600). The flag is there, so the data is recoverable by anyone who thinks to
  select on it; nothing in the pipeline does, and no `QuadSourceIntegral` consumer joins on it.

  **Impact.** Every downstream use of this store, and of any store built at a tolerance pair that
  reaches the cap — so it is the same population as the issue above and disappears with it if that
  pair changes. Today it is latent rather than wrong: the stored `total` is the integral the code
  computed, and `levin_quadrature.py:2328` says the estimate is "usually still good". What is
  missing is any way for a consumer to *decline* it.

  **Next step: subsumed by the regeneration — user decision, 2026-09-23.** The store is to be
  rebuilt from scratch at the chosen tolerance pair, so these rows are not cleaned, they cease to
  exist. What survives the rebuild is the *design* question, and only if the adopted pair still
  reaches the depth cap: recorded so that it is not lost, not so that it is acted on now. Two things are true about it. First, there is **no defined
  route to remove such rows**: the only mechanism in the tree is `main.py --prune-unvalidated`,
  which drops rows whose validation flag is clear, so removing these would mean clearing that flag
  by hand on a selection the schema was not designed to express — a hand edit against a datastore,
  which is the kind of thing this project does not do. Second, it may not need doing: if the sweep
  above moves the tolerance pair, **every one of these rows is regenerated anyway**, because the
  pair is part of the datastore key. The decision therefore waits on the sweep. If the pair does
  *not* move, the right shape is probably a filter at the consumer and a `--require-converged`
  gate, not a deletion. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-10-25 by prompt 08 (the user's decision the same day): live again.** The pair
  moved, and the regeneration made the rows above cease to exist, as the subsumption said. But its
  condition holds — the adopted pair, `(1e-32, 1e-7)`, **still reaches the depth cap** — so the
  design question survives on the new store: A3 v2 stores **2262** rows with `total_converged = 0`,
  **1179** of them at depth 20, and `total_phase_limited = 1` on 525, each keyed and served like any
  converged row, with nothing reading either flag and no defined route to remove one. The shape
  suggested above — a filter at the consumer and a `--require-converged` gate, not a deletion — is
  now the live question. Counts: `docs/handover/a3-v2/after/out/depth_census_08.txt`.

  **Narrowed 2026-10-25 by an analysis of A3 v2, not a prompt: the flag is the wrong thing to gate
  on.** `total_converged` ANDs per-group flags, and each Levin call checks `rtol` against its
  **own** group's value (`ComputeTargets/QuadSourceIntegral.py:1080`), while the groups cancel in
  `total`. So the flag says little about `total_abserr/|total|`:
  - of the 1086 depth-20 rows flagged converged, 257 declare above 1e-6 and 132 above 1e-4;
  - the largest is **5.0e-2**.

  A `--require-converged` gate on the flag would admit those rows, so any gate belongs on
  `total_abserr/|total|`. Five depth-20 rows store a declared error of +inf (see `levin-refactor`'s
  `[04-roundoff-floor-can-be-infinite]`). Measurement:
  [`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md) §2.5.

  **Assigned (2026-10-25):** to [`prompts/levin-phase-floor`](../levin-phase-floor/README.md). What
  `total_converged` should mean, and whether a consumer gate reads `total_abserr/|total|`, is that
  campaign's layer 3, decided by the user at its gate G2 (its README §6.3 Q4). Its prompt 01
  re-counts §2.5's figures on the store, at group level too. This entry stays here.

  **Narrowed 2026-10-25 by `levin-phase-floor` prompt 01.** §2.5's counts reproduce exactly:
  1086 / 257 / 132, largest 5.03e-2. The census also found:
  - **At group level**, 2541 of the depth-20 rows' converged group records declare $e_g > 10^{-6}$.
  - **558 rows store `total_abserr = +inf`**, not five, and all are unconverged. A gate on
    `total_abserr/|total|` would reject all of them, which may or may not be right (`levin-refactor`
    `[04-roundoff-floor-can-be-infinite]`).

  [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §1.

  **Narrowed (2026-10-25, `levin-phase-floor` 04, N4): the stored error can also be understated.**
  - **On 3 of 7 depth-20 rows** (R3, R6 and R7), $|{\rm total}_{\rm stored} - {\rm total}_X|$ is
    1.16–1.94× the stored `total_abserr`. That is 2.7e-4 relative on R3's cancelling total and
    6.6–7.3e-7 on R6 and R7.
  - **On R6 and R7** the stored row is unconverged, while the jitter-free re-run at `1e-8` converges
    with a declared error 30–41× smaller.
  - **The caveat.** $X$ keeps $\varphi$'s sample noise and the `TWO_PI` modulus, so it is the
    jitter-free limit, not the truth.

  [`docs/levin-phase-floor/04/issues.md`](../../docs/levin-phase-floor/04/issues.md) I8.

  **Narrowed (2026-10-26, `levin-phase-floor` 05): with the floor gone, most capped rows still
  store `total_converged` False, and the stored error is not always honest.**
  - **Convergence.** Under layer 1(a), 21 of 31 sampled depth-20 rows are unconverged at `1e-7`,
    and 19 of 31 at `1e-8`. On the 11 rows still capped under B1's code, 9 stay unconverged,
    although their depth falls to 5–11. The unconverged pieces are Levin groups with 1–17 regions,
    often `Gqr` groups. 3 rows have an infinite `total_abserr` under both codes (its W7).
  - **The error.** On `low-G-3` the change moves the total by 2.48× the error declared before it.
    At B1's code, R3, R6 and R7 are now within it (0.41, 0.40, 0.17; W6).
  - **In the rehearsal pair** R9/R10, one of 864 rows, $(10^6, 3.162\times10^5, 10^6, 329.64)$,
    moves by 28× its declared error; the next largest moves by 0.60×.
  - **A3 v2 itself** is pre-B1. B1 moves its stored totals by up to 1.5e5× their error
    (`[05-b1-moves-stored-a3v2-totals-beyond-their-error]`).

  [`docs/levin-phase-floor/VERIFICATION.md`](../../docs/levin-phase-floor/VERIFICATION.md) §5.

  **Narrowed (2026-10-26, a measurement on `levin-phase-floor` 05's run, writing its 05a): once
  the cap is gone, the flag fails for two reasons, neither the cap.** Under 05's code, on its 31
  sampled depth-20 rows, every unconverged Levin call was classified. At `1e-7` there are 67 of
  them, and none has a region at depth 20.
  - **18 fail on resolution.** These are multi-region groups (`G`, `G±r`, one `G+q+r`; 6–42
    regions, depth 3–11), whose summed residual is 1.0–31× the group's request. Every region
    passed `rtol` against its **own** value, so the regions cancel in the group's total by at least
    that factor. The per-region test cannot add up to a relative tolerance on a cancelling sum.
  - **49 are single regions at depth 0,** all in `Gqr` groups: the whole sub-interval accepted at
    once.
    - **32 meet the request on resolution.** The residual is 3e-5 to 0.9 of the request, but the
      declared error is 1.4–199× it, or infinite on 4. That excess is the eq. (151) round-off
      bound or the truncation term; the records do not separate them.
    - **17 are `phase_limited`.** The driver accepted them unresolved, at 1.0–183× the request,
      because its bound exceeded the request.
  - **At `1e-8`** the split is 21 / 24 / 27, and the declared bound on the single regions reaches
    4.9e3× the request.
  - **The phase groups declare no `theta_abserr`** (`phase_groups.py`, `levin_theta`), so no phase
    error enters the bound. These are questions for G2's Q4: what the flag tests, and how tight
    eq. (151) is on a whole sub-interval at depth 0.

  [`prompts/levin-phase-floor/measure/convergence_kinds.py`](../levin-phase-floor/measure/convergence_kinds.py);
  output [`measure/out/convergence_kinds.txt`](../levin-phase-floor/measure/out/convergence_kinds.txt).

  **Closed 2026-12-12 at `levin-phase-floor`'s close, on the user's word** (that board's Decisions, **Campaign close**; [`closing-triage.md`](../levin-phase-floor/orchestrator/closing-triage.md) §8). Its live question, what the flag means and what a consumer gates on, is answered at that campaign's G3 and G4. `total_converged` is documented as the AND of the Levin calls' own convergence (its 08a–08c), and at its 08's code it is false on 1 of 9,280 rows at `1e-7` and 17 at `1e-8`. Since its 09 (`5573c5e8`) each row also stores `numeric_quad_converged` and `total_within_request` (`total_abserr <= max(rtol·|total|, A_row)`, with `A_row` in the row's metadata), so a consumer can decline a row on what the row met, without deleting it. The filter itself belongs to whoever writes the consumer. The user: *"Yes, I accept the table and all four decisions"*

- **[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]** *(opened 2026-09-20 by prompt 02)* —
  the Levin driver's region count is **flat in $x$ on the exact flavour and grows steeply on the
  realistic one**, and the growth may be a property of the fixture rather than of production.
  Measured over the $x_{\rm resp}$ ladder (`REALISTIC-LARGE-X.md` Table 8): exact **7→9**
  (`together`, six rungs), **7→13** (`T-first`), **17→30** (`q-smooth`) — flat, which is what
  Levin quadrature is for. Realistic **1,304→50,463** (`together`, peaking at $10^7$ and falling to
  15,827 at $10^8$), **720→75,570** (`T-first`), **855→31,358** (`q-smooth` over 980 to $10^5$).
  Wall time follows: 33× to 3,239× the exact flavour, growing 1.7× / 3.6× / **8.6×** per decade of
  $x_{\rm resp}$ by shape, which is what forced `q-smooth` realistic to stop at $10^5$.

  **The level is understood; the growth is not.** At the base rung the integration range spans
  5.40 decades of $(1+z)$, i.e. ~540 cells of the 100-per-$\log_{10}z$ grid, against 720–1,304
  regions — the driver bisects to about the spline knot scale, which a piecewise-cubic phase
  forces. But the knot count grows only **540 → 1,041** across the ladder (the range widens by one
  decade per rung, because `z_source_max` tracks $k$ while $z_{\rm response}$ is fixed), a factor of
  1.9, while the region count grows by 12× (`together`), 105× (`T-first`) and 37× (`q-smooth`).
  Regions per knot therefore rise from **1.3–2.4** at the base rung to **15–80** at the top: four to
  six extra levels of bisection the knot count does not account for.

  **Why it may be an artefact.** The fixture's $G$ half is the superseded raw `phase_spline` of the
  issue above, whose representation floor is $\delta\theta \simeq h^4x/384$ — **linear in $x$**.
  `_adaptive_levin` accepts a region on `resolved or phase_limited or depth_max`, and
  `phase_limited` requires `abserr <= phase_err`, so a region is forgiven only once its quadrature
  error has fallen *to* the representation floor. A floor that grows linearly in $x$ forces
  bisection that grows with $x$. If that is the mechanism, **production does not have it** — its
  $G$ phase is a `PrimitivePhase` — and this harness's whole cost curve, including the `q-smooth`
  ceiling, is a statement about the instrument rather than about the pipeline.
  **Impact:** bounded and cost-only. It does **not** touch any $N$ in `REALISTIC-LARGE-X.md`: every
  term in its Table 3 is a difference taken at fixed flavour, so a region count affects both sides
  identically, and the measured additivity (interaction $\le$ 2.82e-05 of the clamp term) would not
  survive if it did. What it touches is how far **B2** and any later re-run of this harness can
  reach, and whether `q-smooth` above $10^5$ is genuinely out of range or merely out of range for a
  stale fixture.
  **Next step:** re-run **one** cell — `q-smooth`, realistic, closed seam, $x_{\rm resp} = 10^5$ —
  with the $G$ phase built as a `PrimitivePhase`, and compare `Levin_regions` (31,358) and
  `integral_time` (514.8 s) against what is recorded here. A collapse confirms the mechanism; no
  change refutes it and points instead at the weakly-oscillatory gate (`Levin_fraction` swings
  0.09–29.1 across the factorial) or at the reference tolerance pair itself. **Deliberately not run
  by prompt 02** — out of its scope, and it needs the fixture change the issue above owns.
  Measurement: [`logs/02-realistic-flavour-large-x-harness.md`](logs/02-realistic-flavour-large-x-harness.md),
  "Observations not acted on" item 2. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-09-23 by the A3 baseline run.** The strong form of the hypothesis above —
  *"If that is the mechanism, **production does not have it**"* — is **refuted by measurement**.
  Production's $G$ phase **is** a `PrimitivePhase`, and production has a Levin blow-up anyway:
  2057 of 7600 stored `QuadSourceIntegral` rows sit at `max_depth = 20` with up to 1,530,190
  regions, at 220× the mean cost of a row that stops short of the cap
  (`[a3-baseline-quadrature-tolerance-is-unreachable-on-squeezed-triangles]` above). So a stale
  `phase_spline` floor cannot be the whole explanation of unbounded subdivision in this driver.
  What the new measurement supplies is a **second, sufficient mechanism** that the harness shares:
  `local_atol` is `atol` divided by a region's length share, so at 1e6 regions the `atol` branch
  of `resolved` is dead whatever the phase is, and `rtol` alone must be met. That is present in
  the harness too. **This issue is not closed**: its own question — whether the *fixture's* 12–105×
  growth in $x$ is the fixture's or production's — is still open, and the one-cell experiment
  above is still the way to answer it. What has changed is that a null result there no longer
  means the cost curve is safe, and that the experiment should record `max_depth` and the region
  count against `local_atol` rather than against `phase_err` alone.

  **Narrowed 2026-10-25 by an analysis of A3 v2, not a prompt.** A3 v2 reaches 966,508 regions
  with production's `PrimitivePhase` $G$. The proposed mechanism in
  [`docs/handover/A3-V2-FINDINGS.md`](../../docs/handover/A3-V2-FINDINGS.md) §2 is a phase floor
  $\varepsilon k\eta$ that `phase_limited` cannot see, and a candidate third explanation for the
  realistic flavour's growth in $x$. The harness's $T$ half carries that floor too, so it does not
  need the stale $G$ phase. The harness runs at `REF_RTOL = 1e-12`
  (`realistic_large_x.py:122`), and $\varepsilon x_{\rm resp}$ exceeds that from
  $x_{\rm resp} \approx 4.5\times10^3$, so on nearly every rung. This does not explain why the exact
  flavour stays flat, unless its composed phases are exact where the realistic flavour's are not;
  that is not checked. The one-cell experiment above stands, and it should also
  record which group carries the deepest regions (findings §2.6 item 1).

  **Assigned (2026-10-25):** to [`prompts/levin-phase-floor`](../levin-phase-floor/README.md). Its
  prompt 02 injects deterministic phase noise into A2's fixtures, the exact flavour included, at
  production's `rtol`. Its prediction N2 asks whether noise alone makes the exact flavour grow as
  the realistic one does. If it does, that answers this entry by sufficiency, and the entry is
  narrowed rather than closed. It stays here.

  **Planning note (2026-10-25, the refresh of prompt 04):** `levin-phase-floor` 02 was stopped and
  superseded by its 03 the same day, and N2's original form was not tested (that campaign's
  README §2). So nothing on that campaign's plan answers this entry any longer. **A4
  ([`04-gk-phase-decision-test.md`](04-gk-phase-decision-test.md)) is now the only planned answer:**
  it runs the one-cell experiment above, on both `q-smooth` seams, with the old phase reproduced
  beside the new, and records `max_depth`, the regions per group and the phase-limited regions,
  as the two narrowings above ask. It runs at `98e68d3`, because the harness raises at `HEAD`.
  The assignment to `levin-phase-floor` is unchanged: that campaign still owns the depth-20
  mechanism this entry's narrowings point at, and lists the entry under its C5.

  **Planning note (2026-10-26, the rewrite of prompt 04, the user's decision):** A4 now runs at
  `HEAD`, on the Mac Studio, in four arms that differ in $G$'s phase alone: exact; A2's
  `phase_spline`; a `PrimitivePhase` without `levin-phase-floor` 05's node anchor; and
  production's since 05. $T$ is production's (05a) in every realistic arm. So the experiment
  separates this entry's own mechanism, the `phase_spline` floor, from the anchoring floor its
  2026-10-25 narrowing names. It runs A2's whole ladder, `q-smooth` to $10^6$. Two readings are
  fixed before the run, in the prompt's §4. If production's arm is flat like the exact one, this
  entry closes; if it still grows, the entry is narrowed. Which applies is the user's decision
  in A4's records commit.

  **Narrowed 2026-10-26 by A4, on the user's word (neither reading cleanly).** At `HEAD`, over
  A2's whole ladder (`q-smooth` to $10^6$), the growth of Levin regions from 980 to the top rung,
  `together` / `T-first` / `q-smooth`:
  - exact arm E: 1.29 / 1.86 / 0.94;
  - A2's `phase_spline` $G$ (S): 6.8 / 46.9 / 40.2;
  - a `PrimitivePhase` $G$ without `levin-phase-floor` 05's node anchor (P₀): 8,935 / 2,356 / 619;
  - **production's $G$ since 05 (P): 6.26 / 3.29 / 2.16**, from 46, 34 and 686 regions to 288, 112
    and 1,480.

  So the stale `phase_spline` is not the whole of it. The anchoring floor is the larger mechanism
  (P₀ against P), and production's phase removes most of the growth on two shapes but not on
  `together`. Production is still not flat, and `q-smooth` keeps a level 40× E's at 980 in P₀ and
  P alike. P never reaches the depth cap. **Next step:** re-run A4's arm P after `levin-phase-floor`
  06 lands. `_ProductionPhaseGk` forms its samples as the producer does, one double of size
  $k\tau$ reduced by `WKB_mod_2pi`, so P's $\varphi_G$ carries the stored-phase quantisation 06
  removes. That attribution is the laptop orchestrator's inference, not A4's measurement.
  [`docs/handover/GK-PHASE-COST-GROWTH.md`](../../docs/handover/GK-PHASE-COST-GROWTH.md) §2–§4.

  **Narrowed 2026-11-20, from the laptop (at `HEAD` `together` grows 161×, and not from the
  fixture).** This is the re-run of A4's arm P that the narrowing above asked for: B2's `R` ladder,
  re-run at `c1a91d73` with B2's unchanged `b2_cells.py` ([`B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md) §4).
  Levin regions from 980 to the top rung, `together` / `T-first` / `q-smooth`: **161 / 8.8 / 1.4×**
  (125 → 20,131, 49 → 432, 1,473 → 2,078). B2 had 6.5 / 3.4 / 1.8× on the same cells, and A4's arm
  P 6.26 / 3.29 / 2.16×. `R|together|1e8` takes 20,131 regions at depth 20 in 481 s, against B2's
  286 in 4.5 s. Almost all of it is the four `G±q±r` calls on $z\in(6.07, 3.01\times10^7)$: three
  at depth 20, with 2,448–3,276 regions each at the deepest level, none converged. With $T$'s
  Levin derivative taken from the phase the cell takes 20,032 regions at depth 20 and its total
  agrees to $2.6\times10^{-14}$, so this is not `[13-the-tlg-term-depends-on-the-levin-subdivision]`'s
  mismatch. It is the driver at `rtol = 1e-12` on a consistent integrand. The exact flavour now
  grows too: `E` 4.7 / 4.0 / 4.1× (B2 1.3 / 1.9 / 1.8×). The `R` ladder costs 821 s against B2's
  68.5 s, the `E` ladder 33.6 s against 6.0 s. **Not measured:** whether `together` $10^8$'s
  values are honest (no reference was taken there), and which `levin-phase-floor` prompt since A4
  raised the cost. **Next step:** both of those, before B2a's Part B, whose cost the $10^8$ cells
  dominate. The depth cap is `levin-phase-floor` 08's.

  **Narrowed 2026-11-21, from the laptop (the cost is 06e's commit, and on this cell it buys
  neither honesty nor $N$).** Both of the last narrowing's questions answered, on `R|together|1e8`
  ([`B2-AT-HEAD.md`](../../docs/handover/B2-AT-HEAD.md) §7). Filon references for its four
  `G±q±r` calls put `HEAD` at 0.06–0.49 times its declared errors on each, so it is honest there. A
  ladder of the 13 code trees from B2's `d88faec8` to 07c's `67b5af74` (the cell run on each, B2's
  tree reproducing B2's checkpoint exactly) puts the growth in one commit: `levin-phase-floor`
  06e's `f4d8e173` takes the cell from 1,085 regions at depth 13 in 30 s to 25,639 at depth 20 in
  665 s, and 06g and 06m bring it to `HEAD`'s 20,131. The tree before it, 06d's `3d70db93`, was
  honest on all four calls, its cell $2.5\times10^{-13}$ of the total from the truth against a
  declared $4.8\times10^{-9}$, and its $N$ is `HEAD`'s to $2.2\times10^{-13}$. What 06e's cost buys
  is declared errors 50 times smaller, 100–330 times by `HEAD`, while the true errors stay of the
  same order and no call meets the harness's `rtol = 1e-12`: three of the four calls subdivide to
  the depth cap for a per-call `rtol` they do not reach, on groups that are 0.3–4.3% of the cell
  total. The $10^7$ cells grow far less under 06e (1.6× and 1.2×), so the 161× is the $10^8$
  rung's. Also found: in B2's own tree this cell is outside its declared error,
  $8.3\times10^{-8}$ of its total against $3.9\times10^{-8}$, through one call integrated in one
  region; B2a's Part B re-runs it at `HEAD`. **Not shown:** whether 06e's change is needed
  elsewhere; it was made for its own measured reason, on its own census. **Next step:**
  `levin-phase-floor` 08, whose question this now is: whether a call should subdivide to the depth
  cap for a per-call `rtol` it cannot reach (G2's L2 as reopened, the depth cap, Q5). This cell is
  a measured case for it. Nothing here blocks B2a: its `together` $10^8$ cells are honest at
  `HEAD`, at about 480 s each on the laptop.

  **Closed 2026-12-12 at `levin-phase-floor`'s close, on the user's word** (that board's Decisions, **Campaign close**; [`closing-triage.md`](../levin-phase-floor/orchestrator/closing-triage.md) §8). Its question, whether the realistic fixture's growth in $x$ is the fixture's, is answered: it is not. The 2026-11-21 narrowing above puts the growth at the $10^8$ rung in `levin-phase-floor` 06e's commit, honest, chased at the harness's `rtol = 1e-12`. That campaign's G3 made the depth cap a cost guard, and a call held by its own floor past the cap changes nothing by going deeper. What a B2a cell costs at `1e-12` is the harness's own choice. The user: *"Yes, I accept the table and all four decisions"*

Closed by prompt 13 (B2), 2026-10-27 (Part A `28ade78`; records in [`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) and [`docs/handover/b2/`](../../docs/handover/b2/)):

- **[02-realistic-fixture-Gk-phase-is-the-superseded-construction]** *(opened 2026-09-20 by prompt
  02)* — `ComputeTargets/tests/test_phase_groups.py:299` documents `BesselPhaseGk` as built *"the
  way `GkSourcePolicyData._create_functions` builds the real one: the phase is a `phase_spline`
  over $\log(1+z')$ through (div 2pi, mod 2pi) samples"*. **That has not been true since
  `prompts/GkTk-remedial` prompt 09.** Production's `GkSourcePolicyData._build_phase`
  (`:145-190`, consumed at `:726`) returns a `PrimitivePhase` — the leading $-k\,\Delta\tau$ from
  the background table with only a small residual splined — which is precisely how that campaign
  discharged `[12-phase-spline-error-grows-with-x]`'s $\delta\theta \simeq h^4x/384$ for $G_k$
  (board M14: 4.189e-08 rad against 7.286e-03 for the same samples, a ratio of 1.739e+05).
  `TkSourceFunctions` *is* current — prompt 10 gave it a `PrimitivePhase` too — so the realistic
  flavour's $T$ half is production's and its $G$ half is the construction production abandoned.
  Consequences, in order of how much they matter: the module docstring of
  `test_quadsource_integral.py` claims the realistic flavour "is the accuracy production can
  expect", and that is **stale for $G$**; prompt 02's representation term (4.08e-05 – 2.68e-03,
  `REALISTIC-LARGE-X.md` §4) is therefore an **upper bound** on production's rather than an
  estimate of it, because it carries a term production has already removed; and the Levin cost
  growth of the issue below may be the same staleness seen from the cost side.
  **Impact:** **B2**, which re-runs this harness once the gap is gone and attributes what is left —
  it should fix the fixture before it scores the residue, or its numbers will be pessimistic by an
  unknown factor for $G$. Also any later reader of the test module's docstring. Nothing in
  production is wrong; this is an instrument that has fallen behind the thing it models.
  **Next step:** rebuild `BesselPhaseGk`/`OffsetBesselPhaseGk` on `PrimitivePhase` as
  `_build_phase` does, and correct both docstrings. Not done here: prompt 02 §5 forbids editing
  `test_quadsource_integral.py`, and `test_phase_groups.py` is not in its scope either.
  Measurement: [`logs/02-realistic-flavour-large-x-harness.md`](logs/02-realistic-flavour-large-x-harness.md),
  "Observations not acted on" item 1. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-10-26 by A4:** at `HEAD`, with $G$'s phase built as production builds it, the
  realistic flavour's representation term is recorded per cell beside the `phase_spline` arm's,
  with both declared errors and no verdict ([`GK-PHASE-COST-GROWTH.md`](../../docs/handover/GK-PHASE-COST-GROWTH.md) §5).
  A4 built production's $G$ in its own script (`docs/handover/a4/scripts/a4_cells.py`); the
  fixture itself is unchanged and stays B2's to fix.

  **Closed 2026-10-27 by prompt 13 (B2).** Part A (`28ade78`) rebuilt `BesselPhaseGk` on
  `GkSourcePolicyData._build_phase` itself (a `PrimitivePhase` on a `CumulativeTable` of $1/H$,
  `exact_remainder` on), reduced `_ProductionPhaseGk` to it plus `old_phase`, deleted
  `OffsetBesselPhaseGk`, and corrected both docstrings, which now name what is still not
  production's (amplitude, `numeric_Gk`, grid). Part B measured what the old construction cost:
  with production's $G$, the $G$ term of the seam's residue is $|A_G|\le1.6\times10^{-9}$ in $N$
  on `together` and `T-first` and $\le1.4\times10^{-8}$ on `q-smooth`, three to eight orders below
  the largest term at every rung. So A2's representation term was an upper bound in the way this
  entry said, and $G$'s construction is not where the residue lives
  ([`SEAM-RESIDUE.md`](../../docs/handover/SEAM-RESIDUE.md) §4.4).

- **[04-table-cs-tau-fixture-does-not-cover-z-init-when-the-first-sample-is-dropped]** *(opened
  2026-10-26 by prompt 04, A4, its `issues.md` item 1)* — `levin-phase-floor` 05's
  `_TableCsTauFixture` (`ComputeTargets/tests/test_g_phase_reanchor.py:448`) builds its `cs_tau`
  table on the fixture's own `z_WKB`. With `drop_first_WKB_sample=True`, production's seam, that
  grid starts one step below $z_{\rm init}$, where $T$ is anchored. `CumulativeTable` refuses a
  point more than one interval above its top node, so one ulp of `log1p` decides whether $T$
  builds: on A2's ladder it raises at $10^4$–$10^6$. The fixture's numeric grid also ends exactly
  on $z_{\rm init}$, so a table on numeric and WKB nodes makes $z_{\rm init}$ a node, unlike
  production. **Impact:** test-fixture only; production's `cs_tau` covers the whole grid. B2 and
  any instrument on production's seam meets it. A4 built its own table, on the user's answer.
  **Next step:** build the fixture's table on nodes covering $z_{\rm init}$, off a node.
  `docs/handover/a4/issues.md` item 1.

  **Closed 2026-10-27 by prompt 13 (B2), Part A (`28ade78`).** `_TableCsTauFixture` now builds
  its table on A4's union of the fixture's numeric and WKB nodes without the node equal to
  $z_{\rm init}$ (`cs_tau_nodes()`), so the table covers $z_{\rm init}$ off a node, as production's
  grid does. Test (b) (`TestRealisticFlavourIsProductions`) builds $T$ at `together` $10^4$, one of
  the configurations A4 recorded raising, and fails when the table is built on the dropped
  `z_WKB` again. The `levin-phase-floor` 05a tests pass. Log 13, Part A.

- **[12-realistic-large-x-reads-the-retired-clamp-records]** *(opened 2026-10-25 by prompt 12, B1;
  not acted on, by the prompt's own §4.1)* — B1 removed `metadata["partition"]["max_clamp_gap_log1pz"]`
  and every `subintervals[i]["clamp_gaps_log1pz"]`. `docs/handover/realistic_large_x.py`, A2's
  harness, reads `item["clamp_gaps_log1pz"]` (`:332`, `:666`) and `partition["max_clamp_gap_log1pz"]`
  (`:356`), so at `HEAD` every cell raises `KeyError`; its docstring also describes `_ClampedTk`
  (`:45`, `:194`). The prompt forbids editing it (its checkpoint is gated on its own SHA-256) and
  makes a re-run after B1 B2's. Three related records of the same removal:
  - `docs/levin-phase-floor/noise_injection.py` (another session's, untracked when B1 ran) imports
    that module and `test_quadsource_integral`'s `Case`, and is now a record of its own SHA;
  - `ComputeTargets/primitive_phase.py:73`, `:102` and `ComputeTargets/tests/test_primitive_phase.py:416`
    name `QuadSourceIntegral._ClampedPhase`, and `main.py:1887-1893` says `QuadSource`'s values end at
    the larger hand-over;
  - a pre-B1 store's `QuadSource` rows (A3 v2's) stop at the last node above $z_{\rm init}$, and
    B1's strict source check refuses them, so a resume of an old store at B1's tree must recompute
    `QuadSource` first.

  `seam_census.py` is a byte-identical record and stays; `analyse_quadsource_integral.py` reads the
  keys with `.get` and does not raise. **Impact:** A2's tables cannot be regenerated, or extended
  to B2's configurations, until the two reads are replaced; the stale comments mislead a reader.
  **Owner: B2**, which re-runs A2 after B1 (prompt 12 §4.1). **Next step:** in B2, read
  `partition["handover"]` where the gaps were read, and correct the three comments. Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed 2026-10-26 by A4:** its sibling `docs/handover/a4/scripts/a4_cells.py` imports from
  `realistic_large_x.py` and replaces only the clamp reads, with reads of `partition["handover"]`,
  and runs A2's whole ladder at `HEAD`. So B2 has a working pattern; `realistic_large_x.py` itself
  and the three stale comments are unchanged.

  **Closed 2026-10-27 by prompt 13 (B2).** Part A (`28ade78`) corrected the stale clamp comments
  (`primitive_phase.py`, twice; `test_primitive_phase.py`; `main.py`'s `QuadSource` comment). The
  clamp grep outside `venv/`, `docs/` and `prompts/` now finds only the three `assertNotIn` checks
  of `test_quadsource_integral.py`. Part B's [`docs/handover/b2/scripts/b2_cells.py`](../../docs/handover/b2/scripts/b2_cells.py)
  is `realistic_large_x.py`'s successor at `HEAD`. It imports what still holds and reads
  `partition["handover"]` where A2 read the clamp records, and it ran A2's whole ladder in
  `handover-13-residue-20261027T110832`. `realistic_large_x.py` itself is A2's record and stays
  unedited; it runs at A2's tree. The pre-B1-store point is unchanged and belongs to whoever
  resumes such a store.

Closed at `levin-phase-floor`'s gate G1, 2026-10-26:

- **[12-the-fingerprint-cannot-see-a-quadsourceintegral-change]** *(opened 2026-10-25 by prompt 12's
  rehearsal R8, on the Mac Studio; opened on this board by the user's ruling on R8's review)* — B1
  changed the stored integrals, and the store fingerprint shows no difference in
  `QuadSourceIntegral`.
  - **What was found.** `compare_with_recorded.py`, R8 against R3, reports one differing class,
    `QuadSource`: its rows' value count, 3 more `QuadSourceValue` rows each. `QuadSourceIntegral`
    has R3's digest (`8913eda5ce7b` in both). Yet on the one triple both readers' extracts hold,
    63 of 96 `total`s differ from R4's (R3-equal) values, by up to 1.8e-03 of the row set's largest
    $|{\rm total}|$, and all 864 rows carry B1's `partition.handover`.
  - **Why.** Format 6's `inventory_spec()` for `QuadSourceIntegral`
    (`ObjectFactories/QuadSourceIntegral.py:965`) is its identity only, parents and tags, with "no
    validated flag and no value table", so it does not see `total`, `metadata` or the partition. Its
    cross-shard `source` parent resolves to the `QuadSource` row's `reference_digest(key, tags)`,
    which does not include that row's value count.
  - **What it did here.** Prompt 12 §6.4 and §7.3 and the orchestrator note expected R8 to differ
    in `QuadSourceIntegral` too. The user ruled that a `QuadSource`-only difference meets them
    (log 12 §6, "The user's rulings").

  **Impact:** a rehearsal that checks "equal to the reference fingerprint" cannot catch a
  regression in `QuadSourceIntegral` values. A change to how integrals are computed, with
  `QuadSource` unchanged, leaves the fingerprint equal; every R-rehearsal's "equal to `39809dca`"
  certified the integrals' identities and counts, not their values. **Next step:** the likely fix
  adds a value table to `QuadSourceIntegral`'s `inventory_spec`; a fingerprint change costs nothing
  to make. **Assigned (2026-10-26):** to a prompt of this campaign, by the user at `levin-phase-floor`'s
  gate G1. It must land, with a new rehearsal reference, before that campaign's layer 1 prompt
  (05), which changes `QuadSourceIntegral` values and must be seen to. Measurement: [`HANDOVER-B1.md`](../../docs/handover/HANDOVER-B1.md) §5.3
  and §5.4; [`docs/handover/b1/r8/issues.md`](../../docs/handover/b1/r8/issues.md). Indexed at
  `docs/OPEN_ISSUES.md` §1.1.

  **Narrowed (2026-10-26), and the next step above corrected: the gap is in `datastorekit`, and it
  covers every class.**
  - **What the fingerprint holds.** `datastorekit.store_inventory` (pinned `v0.5.0`) builds each
    record from its identity (leaves and parent digests), its tags, its validated flag and a
    **count** of its value-table rows. Its module docstring says the value tables are "counted …
    and never listed", and that "a computed-values field can be added to `Record` later".
  - **Why the next step was wrong.** A value table in `QuadSourceIntegral`'s `inventory_spec` would
    add a row count, not a value.
  - **The reach.** No class's computed values are in any fingerprint. Every rehearsal certified
    "equal to the reference" for identities, tags and counts only. Where a value was certified, a
    separate comparison did it, as B1's did.

  **Assigned (2026-10-26), by the user at `levin-phase-floor`'s G1:**
  - **The fix is DatastoreKit's.** A computed-values field on `Record`, declared per class, with
    floats canonicalised bit-exactly. It is released there, and the pin is moved here in a commit of
    its own (`CLAUDE.md`), followed by this repository's specs declaring their value columns and a
    new rehearsal reference.
  - **It is not on 05's path.** It must land **before the next production build**.
    `levin-phase-floor` 05 goes ahead in parallel and certifies its own `QuadSourceIntegral` values
    by a direct comparison.

  **Closed 2026-10-26 as a misreading, by the user's decision.** The fingerprint never claimed
  to hold computed values. `datastorekit.store_inventory` says so in its module docstring. What a
  fingerprint certifies is what a store holds, which is what resume and integrity checks need:
  its work items, their parents and tags, and how many value rows each has. So:
  - **No DatastoreKit change is made.** The first assignment of the same day, to a computed-values
    feature, is withdrawn as out of proportion.
  - **What earlier records mean.** Wherever a record says a rehearsal reproduced or equalled a
    reference fingerprint, it means identities, tags and value-row counts. Where values were
    certified, a separate comparison did it, as B1's did. The records are left as written
    (`CLAUDE.md`, campaign conventions rule 6).
  - **The need is met by a standing rule and a tool.** A prompt that changes how values are
    computed certifies them directly: a rehearsal pair, compared by physical identity (`CLAUDE.md`,
    campaign conventions rule 7). The tool is `tools/store_value_diff.py`, which `levin-phase-floor` 05 adds and is the
    first to use.

Closed by `py313-venv` prompt 01, 2026-10-25:

- **[a3-v2-origin-main-moved-to-python-3.13-without-this-branch]** *(opened 2026-10-22 by the
  planning of prompts 06 and 07, from a read of the Mac Studio's checkout; not by a prompt)* —
  `origin/main` carries `9678f28` (2026-10-06, "Bump scipy and ray pins for macOS update and Python
  3.13"), committed on the Mac Studio, which this branch does not: it moves `ray` from 2.43.0 to
  2.45.0, the earliest release with a Python 3.13 wheel, and `scipy` to 1.16.3. This branch took the
  `scipy` half independently (`8abb3da`) and stays on Python 3.12 (MacPorts 3.12.15) with
  `ray==2.43.0` (`requirements.txt:75`), which every rehearsal R0–R3 ran on. The two branches
  therefore disagree on the interpreter and on `ray`, and a merge of this branch into `main`
  conflicts at `requirements.txt:75`. **Impact:** none on A3 v2 — the user decided on 2026-10-22
  that the Mac Studio's venv is Python 3.12 from this branch's pins (prompt 06 §0.2). It is a
  `ray` pin move with its own rehearsal, which `CLAUDE.md` keeps as this repository's to make.
  **Next step:** the user's — "we should move this checkout onto it at some point soon"
  (2026-10-22); not before A3 v2 has ended. Indexed at `docs/OPEN_ISSUES.md` §1.23.

  **Assigned (2026-10-25):** to [`py313-venv`](../py313-venv/README.md), planned the same day
  after A3 v2 and prompt 10, on the user's decision to move both hosts before the queued analysis
  jobs. It moves both venvs to Python 3.13.16 with `ray` 2.59.0 and `SQLAlchemy` 2.0.55, rehearsed
  on each host (R6, R7). Its prompt 01 closes this entry.

  **Closed 2026-10-25 by py313-venv 01:** this branch is now on Python 3.13.16 (MacPorts), with
  `ray` **2.59.0**, later than `main`'s 2.45.0, and `SQLAlchemy` 2.0.55. The laptop's venv was
  rebuilt from `requirements.txt` and its freeze differs from 3.12's in those two lines only. R6
  reproduced `39809dca…` on all three of its stores, through the four launches and the hard-kill
  pair, equal to R3's recorded fingerprints. A merge of this branch into `main` resolves
  `requirements.txt:75` to this branch's line, `ray==2.59.0`. The Mac Studio's venv follows in
  py313-venv 02. Record:
  [`docs/py313-venv-verification.md`](../../docs/py313-venv-verification.md) §1;
  [`../py313-venv/logs/01-move-the-laptop-venv-to-python-3.13.md`](../py313-venv/logs/01-move-the-laptop-venv-to-python-3.13.md).
  Its row left `docs/OPEN_ISSUES.md` §1.23.

Closed by a direct commit, 2026-10-25:

- **[10-extract-gkwkb-data-never-closes-its-theta-figure]** *(opened 2026-10-25 by prompt 10's
  review, from the agent's `issues.md` item 3; not acted on, by `CLAUDE.md` rule 4)* — `plot_Gk` in
  `extract_GkWKB_data.py` closes its main figure (`plt.close()`, `:319`) and then opens a second for
  the theta plot (`:322`), which is never closed. Each plotting worker keeps one figure per pair, and
  matplotlib's "More than 20 figures have been opened" `RuntimeWarning` appears twice in prompt 10's
  GkWKB log; 08's run died before any worker reached 20. **Impact:** memory in the plotting workers
  only; all 1392 pairs were written. Pre-existing, not 09's. **Next step:** close the theta figure.
  Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-10-25 by a direct commit, outside the campaign's prompts (user's decision):**
  `plot_Gk` now calls `plt.close()` after saving the theta figure. `extract_TkWKB_data.py` had the
  same defect twice, its theta and friction figures, and both are closed the same way.
  `ComputeTargets/tests/test_readers_close_their_figures.py` reads every `extract_*_data.py` with
  `ast` and requires each `fig = plt.figure()` to be followed by a `plt.close()` in its block or an
  enclosing one, not past a loop. On the old readers it fails at exactly the three lines
  (`extract_GkWKB_data.py:322`, `extract_TkWKB_data.py:308` and `:330`). `ComputeTargets` 732 → 737;
  the known wall-clock flake failed with and without the change. Not re-run on A3 v2.

Closed by prompt 10, 2026-10-25:

- **[08-the-gkwkb-reader-fails-plotting-a-full-range-green-function-on-the-a3-v2-store]** *(opened
  2026-10-25 by prompt 08, on the Mac Studio; it stopped the prompt at §3, under §8)*.
  `extract_GkWKB_data.py --database var/datastores/handover-A3-v2-lambdacdm.sqlite --ray-address local
  --models LambdaCDM` **exits 1** after 24 s and 344 files.
  - **The error.** A `ray::plot_Gk()` task raises `OverflowError: cannot convert float infinity to
    integer`, from `extract_GkWKB_data.py:285` → `fig.savefig` (PDF backend) → matplotlib's tick
    formatter (`ticker.py:2327`, `_is_close_to_int`). Full traceback:
    `var/handover-08/extract/extract_GkWKB_data.log:32-101`.
  - **The failing pair**, identified by what it left behind.
    - `plots/full-range/k=1e+05-k-serial=1/zsource=1.3633e+16-z-serial=19.pdf` is a 1,039-byte
      fragment with no `.png` beside it and no CSV. It is the only full-range PDF without its PNG:
      50 PDFs against 49 PNGs and 49 CSVs.
    - `extract_GkWKB_data.py:285` is exactly that plot's `fig.savefig(fig_path)`, the full-range PDF.
    - So the failure is on `k = 1e5`/Mpc at `z_source = 1.3633e16` (serial 19), near the top of the
      source grid (whose largest is 2.0636e16), at the full-range log–log plot of `|G_WKB|`, `|G|`
      and the analytic forms.
    - A tick at infinity means an axis limit at infinity, so a plotted value there is presumably
      `0`, `inf` or `nan` on a log axis. **The data were not read to confirm this** (§8: stop and
      report).
  - **Corrected on the way:** this session first suspected the single-point Green's function at
    `z_source = 0.1259` (serial 1730, the first source redshift above `--zend 0.1`, whose CSV has
    one row). That pair's full-range and zoom plots were written, so it is **not** the failing one.
  - **Why no rehearsal saw it** (inferred). R0–R4 read rehearsal stores of 3 k over 1e5–1e6 at
    `--zend 250`, whose source grid differs. A3 v2 is the first store read at production scope.
  - **The store is not implicated.** Every store file had the same SHA-256, size and mtime before and
    after this reader and every other. `store fingerprint` afterwards matches the sidecar
    (`0e32f24a…`). The five other readers, and `extract_Gk_data` without `--models`, exit 0.
  - **Impact.** A3 v2's GkWKB read-back (CSVs and plots) is incomplete: it stops at `(k = 1e5, z_source = 1.3633e16)`,
    after 8 lookups and 50 of its plots. The other readers are unaffected. Nothing was recomputed or changed.
  - **Resolution of the stop.** The user ruled on 2026-10-25: **"Release the lock, close 08"**. 08
    closed with this issue open, and the lock was released.
  - **Next step.** Fix the reader, as its own work, and re-run `extract_GkWKB_data.py` on the A3 v2
    store. First establish what `(k = 1e5, z_source = 1.3633e16)` plots, read-only. **Not
    assigned.**
  **Diagnosed 2026-10-25 by the orchestrator, read-only on the Mac Studio** (`sqlite3`/`mode=ro` over
  the four shards; nothing written). **The data are finite; one stored diagnostic column is
  astronomically large.** For the failing pair (`GkWKBIntegration` serial 106 on shard 3, 86
  `GkWKBValue` rows, $z$ 0.1–1.6e9), `G_WKB` and `analytic_G_rad` agree and lie in 9.6e18–4.0e21,
  but **`analytic_G_w` reaches 7.57e+243**; it exceeds 1e30 on the 12 rows at $z \le 0.4$ (1.4e34 at
  $z = 0.1$, 2.1e57 at $z = 0.398$). The numeric branch (serial 346, 68 rows) is finite throughout.
  - **Why the column is that large.** `compute_analytic_G` (`ComputeTargets/analytic_Gk.py:5-24`)
    is the constant-$w$ Bessel form, with $b = (1-3w)/(1+3w)$ and order $\tfrac12 + b$, and
    `GkWKBIntegration` (`:544`) and `GkNumericIntegration` (`:475`) evaluate it at each response
    point with that point's `wBackground`. In LambdaCDM $w(z)$ crosses $-1/3$ at late times, where
    $1 + 3w \to 0$, the order diverges, and $Y_\nu$ of a large order is astronomically large. The
    form is outside its domain there: it is a comparison aid, valid for constant $w$.
  - **Why the reader dies.** It plots $|$`analytic_G_w`$|$ beside $|G|$ on log–log axes
    (`extract_GkWKB_data.py:205-266`, `set_loglog_axes` in `extract_common.py:426`), so the $y$-axis
    spans ~230 decades. Matplotlib's log locator then proposes tick locations past the largest
    double, which are `inf`, and `LogFormatter` calls `round(log10(inf))`: the traceback's
    `OverflowError` (`ticker.py:2327`). That last step is read from the traceback and matplotlib's
    behaviour, not reproduced.
  - **How widespread.** Over all four shards, `GkWKBValue` rows with $|$`analytic_G_w`$|$ in
    [1e30, 1e100): 11,432 rows on 3770 pairs; [1e100, 1e200): 1913 on 1913; [1e200, 1e308): **293 rows
    on 293 pairs**. The reader stopped at its first such pair. Every pair whose response grid reaches
    the $w = -1/3$ crossing is presumably exposed. No rehearsal could see it: their `--zend 250`
    never reaches $z < 1$.
  - **What it touches.** `analytic_G_w` feeds no computation: it is stored, copied into `GkSource`
    values (`GkSource.py:498-506`) and plotted or written to CSV by four readers. `G_WKB`, `G` and
    `QuadSourceIntegral` do not read it. **Not a defect of the store's science content.**
  - **Seen in passing, not part of this issue:** opened as
    `[08-extract-gk-data-writes-the-radiation-form-into-its-w-columns]`, below.
  - **Next step**, narrowed. Two decisions, either sufficient for the reader: (a) **reader-side**, plot
    `analytic_G_w` only where it is finite and within some decades of $|G|$, or where $|1+3w|$ is not
    small (no store change); or (b) **compute-side**, store `analytic_G_w` (nullable) as `NULL`
    outside the constant-$w$ form's domain, which changes new stores' payloads and their
    fingerprints, and leaves A3 v2 as it is. (a) is the fix for A3 v2's read-back in any case.
  **The user decided both (2026-10-25):** "plot only where the value is sensible, but also store
  `NULL` in future runs outside the valid range. Changing new store's fingerprints can never be an
  argument not to make a useful fix." **Assigned to prompt 09** (the code) **and prompt 10** (the
  re-read of A3 v2 on the Mac Studio, which closes it).
  (`var/handover-08/extract/` is on the Mac Studio; it was not copied.)
  **Narrowed 2026-10-25 by prompt 09: fixed in code at `1c19998`; closes when prompt 10 has
  re-read A3 v2.** `compute_analytic_G`/`Gprime` now return `None` outside $1+3w>0$ and on a value
  that is not finite, so new stores hold `NULL` there; every plotted `analytic_G_w` series in the four
  readers goes through `extract_common.sensible_log_points`, which drops `None`, non-finite and zero
  points and any more than three decades above the plot's $|G|$; `extract_GkWKB_data.py` applies
  `safe_fabs`, not `fabs`, to every analytic column. A3 v2 keeps what it stores; the reader fix is
  what reads it, and has not yet been run on it. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-10-25 by prompt 10**, on the Mac Studio at `57f67a9`: `extract_GkWKB_data.py` on
  the A3 v2 store exits 0 after 171 s and 9744 files, and its read-back is complete: 1392
  full-range PDFs, PNGs and CSVs, equal to its work list. The pair above has a 30,366 B PDF, its PNG
  and its CSV, with 35 of 154 `analytic_G_w` points dropped by `sensible_log_points`. The store's
  files are unchanged and its fingerprint is the sidecar's. Whether the pair is drawn at all is a
  matter of chance, which is `[10-the-readers-draw-their-work-lists-unseeded]` (§3). Record:
  `docs/handover/A3-V2-VERIFICATION.md` §4; log: `logs/10-…`.

Closed by prompt 09, 2026-10-25:

- **[08-extract-gk-data-writes-the-radiation-form-into-its-w-columns]** *(opened 2026-10-25 by the
  orchestrator's diagnosis of the issue above, read-only; not by a prompt)* —
  `extract_Gk_data.py:282-283` builds its CSV columns `analytic_G_w` and `analytic_Gprime_w` from
  `value.analytic_G_rad` and `value.analytic_Gprime_rad`, so every `extract_Gk_data` CSV labels the
  radiation form as the $w(z)$ form, and the $w(z)$ form is never written. The plots in the same
  reader (`:142-240`) use the right attribute. **Impact:** any reading of those CSVs that compares
  the two forms sees them identical. **Assigned to prompt 09** (2026-10-25), which closes it.
  Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-10-25 by prompt 09:** `extract_Gk_data.py:299-300` now builds `analytic_G_w_column`
  and `analytic_Gprime_w_column` from `value.analytic_G_w` and `value.analytic_Gprime_w`, so its CSVs
  carry the $w(z)$ form under its own name; a `None` (new stores, outside $1+3w>0$) is written as an
  empty cell. Guarded by `ComputeTargets/tests/test_analytic_g_w_readers.py`
  `test_the_csv_maps_each_w_column_to_its_own_attribute`, which caught the mislabel restored as
  deliberate breakage (e). Log: `logs/09-…`.

Closed on the user's decision, 2026-10-25 (a `.gitignore` line):

- **[06-nothing-tracked-ignores-venv]** *(opened 2026-10-22 by prompt 06, on the Mac Studio)* —
  **nothing this repository tracks ignores `venv/`.** `handover-remedial`'s `.gitignore` holds only
  `var/` (`main`'s is empty), so a checkout with a venv in it is clean only if something untracked
  ignores it: on the laptop `.git/info/exclude:40` is `venv`; on the Mac Studio the Python 3.13 venv
  carried its own `venv/.gitignore` (`*`), which `python3.13 -m venv` writes and `python3.12 -m venv`
  does not. The new 3.12 venv therefore showed `?? venv/`. **Impact:** `runregistrykit` 0.2.0 stamps
  `git_dirty = bool(git status --porcelain)`, which counts untracked files, so every manifest of a run
  launched from such a checkout records `git_dirty: true` — a stop for every rehearsal, and a dirty
  provenance for A3 v2. No R4 run was affected: 06 stopped before any launch, and on the
  orchestrator's ruling appended `venv` to the Mac Studio checkout's `.git/info/exclude` (line 28),
  untracked; all four manifests record `git_dirty: false`. A fresh clone meets it again.
  **Next step:** add `venv/` to the tracked `.gitignore` in a commit of its own, or record that every
  checkout must carry the exclude line; not in 06, and not during A3 v2 (the Mac Studio's checkout is
  frozen while it runs, and a `.gitignore` commit would not be on it). Measurement: `logs/06-…`,
  deviation 2. Not assigned. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-10-25, on the user's decision the same day:** `.gitignore` now names `venv/`, with a
  comment saying why, so a checkout with a venv in it is clean whatever wrote the venv and whatever
  its `.git/info/exclude` holds. The laptop's and the Mac Studio's exclude lines are harmless and
  stay. Checked: `git check-ignore -v venv` resolves through `.gitignore` before
  `.git/info/exclude`.

Closed by prompt 08's review, 2026-10-25:

- **[a3-baseline-quadsource-integrals-are-1680-short]** *(opened 2026-09-23 by the A3 baseline run,
  not by a prompt)* — the LambdaCDM baseline store holds **7600 of the 9280**
  `QuadSourceIntegral` objects its own geometry defines, and the run that was filling it was
  **stopped by the user on 2026-09-23** rather than allowed to finish. The count is exact and is
  set arithmetic on store serials, not on floats: 145 response redshifts × 64 triangle-closing
  `(k, q, r)` triples = 9280; the store holds 7600; **1680 are missing**. (A first pass over
  round-tripped CSV floats gave 2581 and was wrong — `redshift.z` does not survive a CSV round
  trip, and 901 rows appeared to be off-grid when they were not.)

  **What is missing is the expensive end, entirely.** All 1680 are at `z_response ≤ 174.1`, and
  **1024 of them at `z_response ≤ 6.32` have no row at all** — that block has never been attempted.
  Its $\eta_R$ runs out to **13,728** at $z = 0.1$ (main.py's own "latest tau" line) against a
  largest *measured* $\eta_R$ of **4936** at $z = 8.33$, so the untouched block is a factor 2.8
  beyond anything the cost model above is fitted on. Two independent projections of the remainder
  at the shipped settings: a per-triple power law in $\eta_R$, extrapolated and capped at 4× each
  triple's largest measured cost, gives **1021 CPU-hr ≈ 8.2 wall-days** at the 5.2 effective CPUs
  the run achieved; the flat rate from the run's own last session (48 items in 6 h 55 m at a mean
  of 2710 s) gives **~10.1 wall-days**, and that is a *lower* bound because that session only
  reached $z \ge 8.3$. About **300 of the 1680** — the squeezed triples at
  $k = 3.1\times10^6$, $9.7\times10^6$ and $3.0\times10^7$ — carry roughly **90 %** of it.

  **Impact.** **E1** and **B2**, which need this store as the comparator for the hand-over change,
  and **A3** itself, whose policy rows are complete but whose integral outcomes are not. The store
  is *usable* — 7600 rows over the full $k$ grid and the whole high-$z$ range — but it is **not a
  complete response-redshift grid** and nothing that assumes one may be run against it.

  **Superseded 2026-09-23 by a user decision: the store is to be regenerated from scratch** at
  the tolerance pair the sweep above settles, rather than finished at the shipped one. That closes
  three things at once — the 1680, the 889 unconverged rows of the issue above, and **54 rows the
  first run of the sweep wrote into this store in error** (a copied `ShardedPool` primary still
  names the *source* store's shard files, fixed in `2ebb7b6`; the rows are at six non-production
  pairs and the production population was left at exactly 7600, so nothing was lost). Rebuilding
  costs **~16 minutes** for everything upstream of the integral — measured from this store's own
  timestamps, 21:02:30 to the first `QuadSourceIntegral` row at 21:18:24, covering the background
  model, both $T_k$ sectors, both $G_k$ sectors, `GkSource` and the policies — so there is no case
  for reusing any of it.

  **Note (2026-09-26): the sweep store has been retired.** `var/datastores/handover-atol-sweep`,
  the working copy whose first run wrote the 54 rows above, was retired by the user with
  `store retire` on 2026-09-25 (completed `23:35:57`), under
  [`store-retirement`](../store-retirement/IMPLEMENTATION_STATE.md) prompt 05. Its four shards and
  its primary are gone. Its sidecar stays as the tombstone, recording when, why and the
  fingerprint of what it held. The four sweep runs still name its path, and following them now
  lands on that tombstone. So `docs/handover/QUADSOURCE-TOLERANCE-SWEEP.md:15-17`, which says the
  store was "**deleted after this document was written**", is now true. It was written in
  anticipation, and it was not edited. The 54 rows in the live A3 store are unaffected, and so is
  that store. Record:
  [`../store-retirement/logs/05-retire-the-two-stores.md`](../store-retirement/logs/05-retire-the-two-stores.md).

  **Note (2026-10-04): the A3 baseline has been retired too.** `var/datastores/handover-A3-baseline-lambdacdm`
  was retired by the user with `store retire` on 2026-10-04 (completed `21:31:59`). The registry
  ran at `81c0a9a`, because at `HEAD` its format-1 fingerprint could not be compared and its rows
  could no longer be read; at `81c0a9a` a fresh fingerprint matched, digest `433b7fc3…`. Its four
  shards and its primary are gone; its sidecar is the tombstone. The measurements in the three
  `a3-baseline-*` entries were taken from it and stand; nothing can re-take them, and the
  regeneration (A3 v2) is what they point to. Recorded in
  [`../datastore-generic/IMPLEMENTATION_STATE.md`](../datastore-generic/IMPLEMENTATION_STATE.md)
  §3, the fallbacks issue.

  **Next step:** do **not** restart it at the shipped tolerance pair. The sweep named in the first
  issue above decides the pair; if the pair moves, the whole store is regenerated anyway and the
  1680 are moot, and if it does not, the 8–10 days is the honest price and is a decision for
  whoever owns E1. The run itself is recorded at
  `var/runs/handover-03-a3-baseline-resume-20260923T024847` (state `killed`, stage
  "CALCULATE QUADRATIC SOURCE INTEGRALS, 92.31%" — that percentage counts **batches of 750
  dispatched**, not integrals completed, which is what made the remaining work look small). All
  four shards pass `PRAGMA quick_check` after the stop. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Closed 2026-10-25 by prompt 08's review, on the user's decision the same day.** The
  regeneration this entry's next step called for was made: A3 v2
  (`var/datastores/handover-A3-v2-lambdacdm.sqlite` on the Mac Studio, built by
  `handover-07-a3-v2-20261022T211155` at `b90752d`, fingerprint `0e32f24a…`) holds **all 9280**
  `QuadSourceIntegral` rows at `(1e-32, 1e-7)`, 2320 on each shard, among them every one of the 1088
  low-band items ($z_{\rm response} < 9$), the 1024 at $z \le 6.32$ included. The price was 48.74
  wall-hours and 286.3 CPU-hours, against this entry's 8–10 wall-days at the shipped pair.
  Record: `docs/handover/A3-V2-VERIFICATION.md` §3; `logs/08-after-the-a3-v2-build.md`.

Closed by `rrk-v020-adoption` prompt 03, 2026-10-19:

- **[a3-v2-a-hard-killed-run-blocks-its-store]** *(opened 2026-10-16 by a measurement ahead of the
  A3 v2 launch, not by a prompt; a `runregistrykit` defect at `v0.1.0`, drafted for RunRegistryKit
  in [`runregistrykit-stale-run-brief.md`](runregistrykit-stale-run-brief.md))* — after a hard
  kill, the registry blocks the store's fingerprint, copy, move, retire and amend, and no registry
  command clears the block. A run killed by `SIGKILL`, power loss, a reboot or the OOM killer never
  reaches `Run.finish`, so its `status.json` says `state: running` for ever. `list` shows it stale
  (`!!`), correctly. But every store operation that checks for a running run counts it "alive
  **or stale**": `_running_runs_naming` (`runregistrykit/stores.py:998`, the filter at `:1017`),
  called by copy and move (`_refuse_if_in_use`, `:1029`), fingerprint (`:1338`), retire (`:1664`)
  and amend (`:2017`). A later run on the same store finishes with `fingerprint=True`. It excludes
  only itself (`taken_by=self`, `__init__.py:476`), so it records `fingerprint_error` and never
  writes the sidecar. `begin` (`__init__.py:604`) refuses a tombstone (`:686-698`) and nothing else,
  so it does not refuse a new run on a store that a `running` run names.

  **This is by design, and the remedy is incomplete.** Each refusal names its own remedy: "a
  stale run is ended by a person, with Run.finish" (`stores.py:1038`, `:1344`, `:1667`, `:2020`).
  RunRegistryKit tests that message (`tests/test_store_retire.py:436`, against a stand-in dead pid).
  But `Run.finish` is the Python API only. The command line has `list` and `store
  show|create|adopt|copy|move|fingerprint|retire|amend` (`__main__.py:418-522`), and none of them
  writes a `status.json`. `Run.finish` itself checks neither the pid nor the heartbeat
  (`__init__.py:424-459`), so it would end a live run just as readily.

  **Measured 2026-10-16** at SGK `f1a7de3` (clean), with `runregistrykit` 0.1.0 (commit `9f8ebe4`;
  the installed `__init__.py`, `stores.py` and `__main__.py` are byte-identical to the tag). There
  was no Ray and no build. The store was a throwaway `StoreFixtures.real_store_fixtures` store,
  `var/datastores/handover-stale-run-probe.sqlite` (two shards, `store_id` `dab353cd…`), and the
  runs went in the main checkout's `var/runs/`. The sequence:
  1. `store create`, then `store fingerprint --write`: digest `d9328538…`.
  2. A child process ran `runregistrykit.begin(..., results=<store>)` and one heartbeat, and was
     sent `SIGKILL` (returncode −9). Its `status.json` was unchanged by the kill: `state: running`,
     `pid 88637`, `exit_code: null`.
  3. `list` showed `!! handover-stale-run-probe-killed-20261016T110844  running`, then "44 run(s)
     … 41 finished, 1 stale, 2 unknown".
  4. A second `begin` on the same store **was not refused** (`results_store_id` `dab353cd…`).
     `finish("done", exit_code=0, fingerprint=True)` returned `state: done` with
     `fingerprint_error: "RuntimeError: Cannot fingerprint …: run
     handover-stale-run-probe-killed-20261016T110844 is running (stale, pid 88637) and names this
     store by its results and results_store_id. … Nothing was read or written"`. There was no
     `fingerprint_sidecar` field.
  5. `store fingerprint --write`, `store retire --dry-run`, `store retire --without-fingerprint
     --dry-run` and `store copy` each exited 1, with the same "is running (stale, pid 88637)"
     refusal. The sidecar's SHA-256 was unchanged by all four.
  6. Then `kill -0 88637` gave "no such process", and a person's
     `runregistrykit.Run("<run dir>").finish("killed", exit_code=137)` ended the run. After that,
     `list` showed it `killed` with no `!!`, `store fingerprint` matched `d9328538…`, `store retire
     --dry-run` passed, and `store retire` deleted the primary and its two shards. The sidecar is
     the tombstone, `completed 2026-10-16T11:11:25+01:00`. The two probe run directories stay in
     `var/runs/` as `killed` and `done`, and nothing under `var/datastores/` is live. The full
     transcript is not committed; the outputs quoted here are exact.

  **Impact on A3 v2.** A `SIGTERM` is unaffected: the driver's handler ends the run `killed`/143,
  as rehearsed (`docs/runregistry-extraction-verification.md` §3.2–3.3). After a **hard** kill,
  the store **can be resumed**. Neither `begin` nor the driver's `--resume` pre-check
  (`docs/handover/quadsource_atol_sweep.py:535-545`, which reads the store and not the registry)
  refuses. The resumed run ends `done`. But it **cannot be fingerprinted, copied, moved, retired
  or amended through any registry command**. The resumed run's own
  `finish(..., fingerprint=True)` (`docs/gktk-remedial/scoped_pipeline_run.py:476`, through
  `quadsource_atol_sweep.py:654-656`) records `fingerprint_error`, and the sidecar keeps whatever
  fingerprint it had before: none, for a new A3 v2 store. The only route out is the one the
  refusal names, step 6 above: a person calls the package's Python API on the dead run's
  directory, after checking `kill -0` by hand, and then runs `store fingerprint --write`. That is
  the package's documented API and not a patch. Whether a person uses it is the user's call; SGK
  adds no code for it. The block does not stop the launch or a resume, and it costs no rows. The
  related inherited issue `[04-a-signal-inside-a-heartbeat-write-can-leave-status-json-unparseable]`
  (now RunRegistryKit's) can leave a `SIGTERM`'d run reading `running` by another route, and would
  meet the same block.

  **Next step:** the brief above is for the user to hand to RunRegistryKit. It names options, and
  RunRegistryKit's choice decides the fix. Until RunRegistryKit's index lists the issue, it stays
  open here. Then it moves to §4 as transferred, and its row leaves `docs/OPEN_ISSUES.md` §1.1.
  A fix reaches SGK by a pin move, in a commit of its own. Indexed at `docs/OPEN_ISSUES.md` §1.1.

  **Assigned (2026-10-18): [`prompts/rrk-v020-adoption`](../rrk-v020-adoption/README.md).** The
  user handed the brief over, and RunRegistryKit's `interrupted-runs` campaign answered it: `end`
  (its prompt 04) and `begin`'s refusal of a store an unfinished run names (05), released as
  `runregistrykit` `v0.2.0` on 2026-10-18. Its board indexed and closed the issue, so it is not
  open there to be transferred. The fix reaches SGK by that campaign's pin, its prompt 01. Its
  prompt 03 closes this entry, once the route of `end` and then the resume has been shown on A3
  v2's own launcher, a build killed by `SIGKILL` (its README §2.2, 03, acceptance 3). The index
  row has moved to `docs/OPEN_ISSUES.md` §1.22.

  **Resolution (2026-10-19).** Closed by `rrk-v020-adoption` prompt 03, at `17916cb`: the route
  of `end` and then the resume was shown on A3 v2's own launcher, `docs/handover/quadsource_atol_sweep.py`,
  with `runregistrykit` `v0.2.0` (`0bae3a3c…`) installed by that campaign's prompt 01. The build
  `rrk-v020-adoption-03-hardkill-a-20261018T234619` was killed by `SIGKILL` in `CALCULATE QUADRATIC
  SOURCE INTEGRALS`; its status stayed `running` and `list` marked it stale, `!!`. A `--resume` was
  then refused by `v0.2.0`'s `begin` (`runregistrykit/__init__.py:1119` at the tag), naming the dead
  run, `stale` and `python -m runregistrykit end`, with no run directory created and every store
  file byte-identical. `v0.2.0`'s `end` recorded the dead run `lost`, verified (evidence `host`
  `this`, `boot` `this`, `pid_answers` `false`), and refused a second `end`. The resume,
  `rrk-v020-adoption-03-hardkill-b-20261019T001145`, then ended `done` with its fingerprint
  `39809dca…` recorded and `fingerprint_sidecar` `written`: step 4 above, which `v0.1.0` refused.
  The store equals the reference store and R2's recorded fingerprints and passes every read-only
  check. `Run.finish` was called by hand on no run. Record:
  [`docs/rrk-v020-adoption-verification.md`](../../docs/rrk-v020-adoption-verification.md) §2 and
  [`../rrk-v020-adoption/logs/03-rehearse-through-v0.2.0.md`](../rrk-v020-adoption/logs/03-rehearse-through-v0.2.0.md).
  The row leaves `docs/OPEN_ISSUES.md` §1.22. The same rehearsal found that Ray's GCS server can
  outlive a `SIGKILL`ed driver; that is a new issue on the `rrk-v020-adoption` board,
  `[03-a-sigkilled-drivers-gcs-server-deadlocks-in-shutdown]`, and not part of this one.

Closed by prompt 05, 2026-10-16:

- **[00-main-and-the-readers-default-to-ray-address-auto]** — *opened 2026-10-12 by the
  `runregistry-extraction` plan, **held by that board**, and assigned to this campaign by the user
  on 2026-10-12, since it owns the A3 v2 launch.* `main.py` and the six readers defaulted
  `--ray-address` to `auto`, which attaches to any Ray instance on the machine.

  **Resolution.** The seven defaults are `local`, which starts a fresh instance and ignores
  `RAY_ADDRESS`; the flag stays optional, because `quadsource_atol_sweep._main_py_argv` passes
  none. `ComputeTargets/tests/test_ray_address_default.py` pins the defaults, the single
  `ray.init(address=args.ray_address)` in each script, and Ray's resolution of `local`. **Closed on
  the `runregistry-extraction` board's §4**, which holds the resolution in full; the row is deleted
  from `docs/OPEN_ISSUES.md` §1.1. Record:
  [`logs/05-ray-address-defaults-to-local.md`](logs/05-ray-address-defaults-to-local.md).

Closed by prompt 01, 2026-09-20:

- **[01-general-w-normalisation-is-predicted-not-measured]** — *opened 2026-09-18 with the
  Kohri–Terada audit, and **owned by the `radiation-oracle` board**, where it is closed.* That
  campaign's oracle covers $b = 0$ only, so $N = -9/8$ was measured there and the general-$w$
  $N(b) = -(3+2b)^2/(2(2+b)^2)$ was **predicted and unchecked**, with the nine $b = 0.2$ fixture
  cases unscored.

  **Resolution.** Prompt 01 measured it. `total_from_I_rev` scores
  `evaluate_QuadSource_integral`'s `total` against a quadrature of Domènech (4.11)
  `eq:Isimpledef` inside the corrected (4.10), integrated between the code's own limits, on all
  nine $b = 0.2$ cases of `test_quadsource_integral` in the exact flavour at the reference pair
  $(10^{-45}, 10^{-12})$. **$N = -1.194214876033$, constant: min and max agree to 5.285e-13
  (4.425e-13 relative), over $x$ from 5.3 to $1.9\times10^3$, $u$ from 0.01 to 10, and both
  Gervois–Navelet branches.** The worst deviation from the derived
  $-\frac{(3+2b)^2}{2(2+b)^2} = -1.194214876033$ is **4.130e-13**, and against $I_{\rm rev}$ —
  where the prediction is $-1$ exactly — **3.461e-13**. Every per-case deviation is inside the sum
  of the two sides' own declared errors (the quadrature's 1.7e-14 to 6.9e-12, the pipeline's
  1.0e-12 to 1.1e-11). The constancy is the load-bearing statistic
  (`KOHRI-TERADA-ORACLE.md` §0) and it is what the test asserts first; the value is asserted
  separately, and prompt 01's breakage 1 shows the two failing independently. This also removes
  that issue's stated obstacle — its "next step" asked whether a general-$w$ quadrature oracle
  built from the code's own $\Phi$ was worth having "given that it shares machinery with the thing
  it checks". It does **not** share machinery: `domenech.py` is a transcription of two published
  papers, with the outer Bessels from `scipy.special` and the Legendre sector from `mpmath`, and
  it is bridged at $b = 0$ to `kohri_terada.py`, which a different campaign transcribed from a
  third paper. **Closed on the `radiation-oracle` board's §4**, per that campaign's ownership and
  campaign README §5 rule 4; the row is deleted from `docs/OPEN_ISSUES.md` §1.9, which is now
  empty. Measurement:
  [`logs/01-domenech-general-b-oracle.md`](logs/01-domenech-general-b-oracle.md), "Verification
  performed", acceptance item 4.
