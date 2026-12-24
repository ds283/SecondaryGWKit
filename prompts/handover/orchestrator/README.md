# Orchestrator prompts — the hand-over campaign

One orchestrator prompt per campaign prompt. Each dispatches a single fresh-context subagent,
reviews its commit against fixed criteria, and either hands back or stops and reports to the user.

| # | Prompt | File | Written? | Character |
|---|---|---|---|---|
| 00 | Domènech reconnaissance | — | n/a | **Already landed** (`ab5c0ed`), executed outside this flow on a separate account. Read-and-report; no orchestration |
| 01 | The Domènech general-$b$ oracle | [`prompt-01.md`](prompt-01.md) | **yes** | One new module and its tests; **no production file is modified**. Like `radiation-oracle` prompt 01, the review is about whether the tests *would fail*: the source paper's own kernel is mis-signed, and a faithful transcription is wrong by an overall sign while looking entirely plausible. Turns on the deliberate-breakage record and on test 5, the only comparison with an object this campaign did not write |
| 02 | The realistic-flavour large-$x$ harness | [`prompt-02.md`](prompt-02.md) | **yes** | A `docs/` measurement script and a document; **no production file and no test**. Suite counts must be *unchanged*, not risen. The review turns on the control cell reproducing KT §8 Table 8.1 and on whether the attribution of the two terms is honest about its own error |
| 03 | The policy-geometry census | [`prompt-03.md`](prompt-03.md) | **yes** (2026-10-25) | **Ran 2026-10-25 on the Mac Studio, in parallel with `levin-phase-floor` 04, and passed review 7 / 7**, check 5 on the user's ruling (the §5.5 shape difference is the old run's recorded response range, `--zend 1e7`, which prompt §2.2 omitted); three rows re-counted from the laptop. **Before it ran:** refreshed 2026-10-25. A `docs/` census script and a document; **no production file and no test**. Re-pointed from the A3 baseline store to **A3 v2 on the Mac Studio** (`0e32f24a…`, `SourceGridConstruction_2`), read-only and Ray-free at `HEAD`, orchestrated there as 10 and 11, in parallel with `levin-phase-floor` 04 and A4; it commits nothing there. It checks 11's policy count rather than re-taking it. The review turns on the interval counts being taken by node index rather than by converting $\log(1+z)$ back to $z$, on three rows recounted by hand, on the §5.5 comparison being one of **shape** (prompt 03 §2.2 says why), and on the agent having drafted the three §2 (o)/(p) issues **without fixing them** |
| 04 | A2's Levin cost growth under production's phases | [`prompt-04.md`](prompt-04.md) | **yes**; refreshed 2026-10-25; **rewritten 2026-10-26** | **Ran 2026-10-26 on the Mac Studio and landed.** Three stops, each answered by the user: the realistic $T$'s `cs_tau` table (built on numeric and WKB nodes without $z_{\rm init}$'s, off a node); and a degenerate $G$ `tau` table that failed run 1, fixed in A4's script for run 2. Run 2 60/60 `ok`, reviewed 9 / 9 there; growth re-derived from the checkpoint by the laptop. **Neither reading cleanly**; the user narrowed `[02-levin-cost-growth-…]`. *As rewritten:* **Rewritten 2026-10-26 with its prompt, on the user's decision; not run.** Orchestrated **on the Mac Studio**, Ray-free, at `HEAD`, as 11 was; it commits nothing there. Four arms of $G$'s phase (exact, `phase_spline`, `PrimitivePhase` without and with `levin-phase-floor` 05's node anchor) over A2's ladder; two readings fixed before the run and no threshold. The review turns on the arms being built as stated (checked by class and `exact_remainder`, independently), the wrapper's transparency, the readings' file predating the run, and one cell re-run bit for bit. *As refreshed 2026-10-25:* **Refreshed 2026-10-25, not run; dispatchable.** A `docs/` script and a short memo; **no production file and no test**. Added after A2 landed, because A2's fixture turned out to carry a $G$ phase one campaign behind production. It decides whether A2's numbers stand, and is now the only planned answer to `[02-levin-cost-growth-may-be-a-stale-Gk-phase-artefact]`. **On the laptop, in a worktree at `98e68d3`**: its harness raises at `HEAD` since B1. Lands by rebase, as B1 did. The review turns on one thing a green suite cannot see: whether the threshold for "material" was fixed **before** the numbers were seen — so the prompt fixes it and the dispatch restates it |
| 05 | The Ray address default | [`prompt-05.md`](prompt-05.md) | **yes** | Added 2026-10-16 for an issue the user assigned here on 2026-10-12; **not seam work** and independent of every other prompt. Seven `--ray-address` defaults go from `auto` to `local`, plus one `ast` test module. The review turns on the A3 v2 launcher, `quadsource_atol_sweep.py`, being byte-identical, and on the test reading the scripts rather than restating them. Lands before the A3 v2 launch or with it |
| 06 | The A3 v2 host and R4 | [`prompt-06.md`](prompt-06.md) | **yes** | Added 2026-10-22; **not seam work**. **Runs on the Mac Studio**, in a Claude Code session over the saved `MacStudio` SSH connection, and **commits nothing there**: everything it writes is under `var/handover-06/`, which the orchestrator copies back, reviews and commits here. Before dispatch the orchestrator pushes the dispatch commit and copies R3's two recorded run directories to the Mac Studio. The review turns on the venv's `pip freeze` equalling the laptop's and on both R4 stores reproducing `39809dca…` |
| 07 | Launch A3 v2 | [`prompt-07.md`](prompt-07.md) | **yes** | Added 2026-10-22, held on 06. One launch on the Mac Studio, one check, end. Its gate includes the user's confirmation that automatic macOS update installs are off there. Its records are committed here while the build runs; **the Mac Studio's checkout is not moved until 08** |
| 08 | After the A3 v2 build | [`prompt-08.md`](prompt-08.md) | **yes** | Added 2026-10-25, when the build had ended. On the Mac Studio, as 06 and 07. The store's sidecar and fingerprint, the after-build checks, the readers, a reproduction of the A3 baseline's depth census, and the lock's release. The review turns on the sidecar's digest equalling the run's `0e32f24a…`, the store files being unchanged by everything after it, and the depth census reproducing the baseline's method on R4's store before the real one |
| 09 | `analytic_G_w` outside its domain | [`prompt-09.md`](prompt-09.md) | **yes** | **Landed `1c19998`, reviewed 2026-10-25.** Added 2026-10-25. **On the laptop**, a fresh-context subagent as 01–05. The compute-side `None` and the reader helper, with a laptop rehearsal that must stay `39809dca…`. The review turns on bit-identity inside the domain, the breakage record, and the rehearsal fingerprint. One ruling at dispatch: the signed `Gk-linear` plot is filtered too, keeping its sign |
| 10 | Re-read A3 v2 | [`prompt-10.md`](prompt-10.md) | **yes** | **Ran 2026-10-25, reviewed on the Mac Studio**; check 9 (link form) failed and was corrected on committing, by the user's decision. Added 2026-10-25, held on 09. On the Mac Studio, as 06–08; its checkout moves to 09's tree for the first time since the launch, and `raypoolkit` to `v0.3.0`. **The orchestrator runs on the Mac Studio too**, in an SSH session, and commits nothing; the bookkeeping commit is made on the laptop. The review turns on the GkWKB read-back being complete and the store unchanged |
| 11 | A3 v2's seam record | [`prompt-11.md`](prompt-11.md) | **yes** | **Ran 2026-10-25 and passed review on the Mac Studio (7 / 7).** Added 2026-10-25. On the Mac Studio, read-only and Ray-free, orchestrated there as 10, and **run in parallel with `levin-phase-floor` 01** in the same checkout: the laptop fast-forwards the checkout first, and neither session runs a git command that writes. The review turns on the policy block agreeing with the table, the gap census reading `clamp_gaps_log1pz` rather than the allowance, and the store and `stdout.log` unchanged |
| 12 | B1: remove the $T_k$ gap, by overlap | [`prompt-12.md`](prompt-12.md) | **yes** | **Ran 2026-10-25: Part A (the code, `049c7c8`) reviewed 8 / 8 in its worktree; R8 on the Mac Studio reviewed 7 / 7, check 3 on the user's ruling; records in B1's records commit, `ad23a29`.** Written 2026-10-25, dispatched with `levin-phase-floor` 03. **Two parts.** The code on the laptop, in a worktree of its own (`levin-phase-floor` 02's running script imports two files B1 changes), landing only after 02 has landed; then rehearsal R8 on the Mac Studio, only after 03's orchestrator has ended there, because 03 needs the pre-B1 tree. The review turns on the clamp's removal being complete, the switch node matched by redshift identity, the breakage record, and R8 differing from R3 in `QuadSource` and `QuadSourceIntegral` only |
| 13 | B2: score the residue the gap was masking | [`prompt-13.md`](prompt-13.md) | **yes** (2026-10-27) | **On the laptop**, orchestrated there, one subagent continued across three stops: Part A (the realistic fixture made production's, one commit), Part B's launch (a registered, detached, Ray-free run), and Part B's records after the run. In a worktree of its own, landing by rebase, because `levin-phase-floor` 06a's records land on the branch meanwhile. The review turns on the fixture being production's by construction, the five terms' completeness bit for bit, `state/terms.md` predating the run, the geometry control, and the attribution's arithmetic recomputed from the checkpoint |
| 14 | B2a: give the realistic $T$ production's Liouville–Green construction | [`prompt-14.md`](prompt-14.md) | **yes** (2026-10-29; refreshed 2026-12-13) | **On the laptop**, as 13: a worktree of its own, one subagent across four stops (Part A the fixture; Part B's launch; the references' launch; Part B's records), landing by rebase. Records are committed by explicit path, because the main checkout may carry another session's work. The review turns on the realistic $T$ being production's construction by a named route, test (a)'s measured mismatch, no ladder cell before `terms.md`, $A_i = B_i$ recomputed from the checkpoint, and the references' verdicts. Runs beside 15 |
| 15 | The seam-band rows at A3 v2's code and at today's | [`prompt-15.md`](prompt-15.md) | **yes** (2026-12-13) | **Ran 2026-12-13 and passed review on the Mac Studio (8 / 8)**, check 1's scope note — three `levin-phase-floor` stores retired in the window by that campaign's close — accepted by the user; the records committed on the laptop after four rows were re-read there. **On the Mac Studio**, orchestrated there as 10 and 11, read-only and Ray-free; it commits nothing there, and the laptop pushes, fast-forwards its checkout first and makes the records commit. It reads A3 v2 `mode=ro` and `levin-phase-floor` 08's census index. The review turns on the join being bit for bit, `rules.md` predating every listing, five rows' classes recomputed, and nothing recommending a build. Runs beside 14 |
| 16 | The exact-phase prototype | [`prompt-16.md`](prompt-16.md) | **yes** (2026-12-14) | **Ran 2026-12-14 and reviewed on the laptop, 7 / 8**: check 6 failed on §3's $K_c$ cost table, a copy of $K$'s rows, which the orchestrator replaced from the script's own `out/s06_tables.md` on committing, by the user's ruling (log deviation 13). Amended after dispatch with its §6, the arm $K_c$, relayed to the same subagent; check 5 re-ran a $K_c$ cell as well. **On the laptop**, in its own worktree, Ray-free, no store, no lock, no production change; one Opus subagent, one stop after an eight-check review (the references and the control re-computed by hand, `terms.md` before any $K$ run, one $K$ cell re-run). Written while prompt 14 is paused at its Part A stop; shares nothing with it |
| 17 | The collocation phase's domain | [`prompt-17.md`](prompt-17.md) | **yes** (2026-12-14) | **Ran 2026-12-14 and reviewed on the laptop, 8 / 8**, with no stop raised by the subagent; the control, the hand-over points, one Part 1 and one Part 2 cell and the repair's size at $k = 10^5$ were recomputed by the orchestrator. **On the laptop**, as 16: a worktree of its own, Ray-free, with no store, no lock and no production change. One Opus subagent and one stop, after an eight-check review: the copies of 16's solver and its control cell, the hand-over points recomputed by hand, `terms.md` before any run, one Part 1 and one Part 2 cell re-run, and the repair's size spot-checked against `cached_phase_residual`. Prompt 14 stays paused |
| 18 | The hybrid phase from a deep start | [`prompt-18.md`](prompt-18.md) | **yes** (2026-12-14) | **Ran 2026-12-14 and reviewed on the laptop, 8 / 8**, with no stop raised by the subagent (one usage-limit interruption, after the controls and before `terms.md`, resumed in the same subagent); both controls, the moved junction and an unmoved one, one Part 1 and one Part 2 cell and one sample of the numerical-$T$ check were recomputed by the orchestrator. **On the laptop**, as 16 and 17: a worktree of its own, Ray-free, with no store, no lock and no production change. One Opus subagent and one stop, after an eight-check review: the copies of 16's and 17's scripts and their two controls, the per-$k$ junction recomputed by hand, `terms.md` before any run, one Part 1 and one Part 2 cell re-run, and one sample of the numerical-$T$ check recomputed. Likely stops: a subset of $k$ if $K$'s step count at 1e-11 blows the time budget, and a numerical $T$ that cannot run without Ray. Prompt 14 stays paused |
| 19 | The hybrid at the break points | [`prompt-19.md`](prompt-19.md) | **yes** (2026-12-14) | **Ran 2026-12-14 and reviewed on the laptop, 9 / 9**, committed 2026-12-15, with no stop raised by the subagent; C1, C2 and C3, one re-match by hand with production's formula, the Part 1 cell and two Part 3 cells, and one Part 4 off-node error at two $k$ were recomputed by the orchestrator. In the review the orchestrator overwrote `out/c00_controls.txt` by running prompt 18's copy of its control script (`bp_common` puts `from_18/` first on `sys.path`), and restored it from the run's JSON and console output, which agree line for line; the log's "Orchestrator review" records it. **On the laptop**, as 16–18: a worktree of its own, Ray-free, with no store, no lock and no production change. One Opus subagent and one stop, after a nine-check review: the copies of 18's scripts and three controls (18's two cells and a null declared break point), a grep for literal break points, `terms.md` and its one addendum before the runs they govern, one re-match by hand with production's formula, three cells re-run, and the document's direct answers to the prompt's eight questions traced to the outputs, with one Part 4 off-node error recomputed. Likely stops: a subset under the time budget, and production's Levin call needing Ray. Prompt 14 stays paused |
| 20 | The `Collocation` package | [`prompt-20.md`](prompt-20.md) | **yes** (2026-12-15) | **Ran and reviewed on the laptop 2026-12-15, 9 / 9**, committed the same day, with no stop raised by the subagent. The orchestrator re-took Levin's identity in a second worktree at the dispatch SHA and on the subagent's tree (byte-identical to both records), diffed the four moved bodies, saw both boundary tests and all three refusal tests fail on scratch mutations, re-ran the harness equivalence (identical but the wall time), recomputed $\max\lvert\Delta D\rvert$ from Trefethen's formula, checked D8's two comments and the constants' bases in their sources, and ran all eight roots. Four issues opened. The first of the phase repair's prompts, and it changes production code (`AdaptiveLevin`). **On the laptop**, in a worktree of its own, Ray-free, with no store and no lock. One Opus subagent and one stop, after a nine-check review: `AdaptiveLevin`'s identity re-taken by the orchestrator at the dispatch SHA and after; the moved functions diffed against their old bodies; both boundary tests seen to fail on a forbidden import; the harness equivalence re-run, with the substituted-matrix $K_c$ bit for bit; each refusal test seen to fail without its refusal; and D8's two comments checked figure by figure against their sources. Prompt 14 stays paused; Levin's bit-identity is what makes landing under it safe |
| 21 | The exact-phase adapter | [`prompt-21.md`](prompt-21.md) | **yes** (2026-12-15) | **Ran and reviewed on the laptop 2026-12-15, 9 / 9**, committed the same day, with no stop raised by the subagent. The orchestrator re-ran the decomposition against prompt 19's own `run_cell` (not the record's reconstruction) on QCD $G$ $k = 3\times10^8$ (moved) and C2, 88 of 88 fields bit for bit each; reproduced shard 0 of the production comparison exactly and one cell's worst differences by hand; computed four junctions by hand; read `SectorProblem` beside the harness; saw the scheduling, cache-key and refusal tests fail on scratch mutations; checked D8's three comments figure by figure; and ran all eight roots. One issue opened; `[17-kc-…]` narrowed. The second of the phase repair's prompts. It adds `ComputeTargets/exact_phase.py`, which nothing in production calls yet. **On the laptop**, in a worktree of its own, Ray-free, with no store and no lock. One Opus subagent and one stop, after a nine-check review: the decomposition against the live harness re-run by the orchestrator on a moved-junction cell and on C2, bit for bit; the production comparison re-run on a shard, with one cell's worst differences recomputed by hand; a moved and an unmoved junction computed by hand; `SectorProblem` read beside the harness's arithmetic; the stop set, cache and refusal tests seen to fail on scratch mutations; and D8's three comments checked figure by figure. `Collocation/` must be unchanged: the moved junction's zero-length first segment, found while writing the prompt, is crossed in the adapter. Prompt 14 stays paused |
| 22 | The transfer function on the exact phase | [`prompt-22.md`](prompt-22.md) | **yes** (2026-12-15) | **Ran and reviewed on the laptop 2026-12-15, 9 / 9**, committed the same day, after two stops relayed to the user and decided by them (Q5: the consumer splines $(1+z)\,d\ln M/dz$; Q2: prompt 19's `consumer_d` changed to match). The first orchestrator session ran out of quota mid-prompt and handed over through [`prompt-22-resume.md`](prompt-22-resume.md); a fresh prompt agent finished. The orchestrator re-ran the reproduction on C2 and a LambdaCDM cell with its own comparison, recomputed six re-matches by hand (bit for bit), rebuilt $\Theta$ from the stored $\varphi$ exactly, compared $G$ on one cell against a dispatch-SHA checkout, saw the ten mutations fail, ran all eight roots, removed the records-only `phase=` keyword from production, and re-ran every record at the final tree so that each names the committed files. Four issues opened, `[14-the-lg-frequency-…]` closed. The third of the phase repair's prompts. It puts production's $T$ on the exact phase end to end: producer, piece table and key, fingerprint, consumers and partition edges, in one commit, with $G$ left on $\rho$ bit for bit. **On the laptop**, in a worktree of its own, Ray-free, with no store beyond `StoreFixtures/` and no lock. One Opus subagent and one stop, after a nine-check review: the Part 4 reproduction re-run by the orchestrator on C2 and a LambdaCDM cell with its own comparison; a shard re-run; one QCD re-match computed by hand; $\varphi$'s exact formation rebuilt by hand; the re-match, partition-edge, key, $\varphi$ and failed-solve mutations seen to fail their tests; the fingerprint, round trip and $G$'s values checked; D8's three comments checked figure by figure. No rehearsal pair (prompt 24's). Prompt 14 stays paused |
| 23 | The Green's function on the exact phase | [`prompt-23.md`](prompt-23.md) | **yes** (2026-12-16) | **Ran and reviewed on the laptop 2026-12-16, 9 / 9**, committed the same day, with no stop raised by the subagent; Q4 chose unsplit. The orchestrator re-ran the reproduction on four cells (pure-WKB QCD $k$ index 40 and LambdaCDM 22, seeded LambdaCDM 30 and C2) through the real `compute()` and `store()` with its own unsplit consumer, recomputed Q4's verdict from the shards and re-ran eleven cells, computed C2's three re-matches at 50 digits (within an ulp), compared $T$, its stored values and QCD's source grid against a dispatch-SHA checkout (identical but for $M$ and the labels), saw seven mutations fail, checked every output's provenance and D8's comments, and ran all eight roots. It found that `GkSource`'s rectifier rewrites re-matched cycle counts (inert), and that per cell side samples beat unsplit near a point by up to 541×. Four issues opened, five closed. The fourth of the phase repair's prompts. It puts production's $G$ on the exact phase end to end: producer, piece table and key, fingerprint, consumer and partition edges, in one commit, and retires the $\rho$ path whole, with $T$ and the source grid unmoved. **On the laptop**, in a worktree of its own, Ray-free, with no store beyond `StoreFixtures/`. Its first measurement (Q4, the end arrangement in $z_s$) can stop it before any production code changes. The note carries what prompt 22's run taught: harnesses changed in place to match a decision, no records-only hooks in production, every quoted record re-run at the final tree, the cache cleared between models, the cost arms timed together. |
| 24 | Certify the phase repair | [`prompt-24.md`](prompt-24.md) | **yes** (2026-12-16) | **Part A ran and was reviewed on the laptop 2026-12-16, 6 / 6**, committed and pushed on the user's word. **Part B ran on the Mac Studio 2026-12-16 to 17** (the user gave no end time), five builds under one hold of the lock: R35's store had been retired, so the user approved a rebuild for B-R35. Q-b took 16 h 41 m against an unmeasured 2–4 h. **Reviewed on the laptop 2026-12-17, 7 / 7**: L's comparison re-run byte-identical, every headline maximum reproduced from the readings, Q4 recounted from Q-a's shards, the stores against `KEPT`. The review explained every P3 exceedance (cancellation and two $T$ factors in `QuadSourceIntegral`; QCD $G$'s amplitude below a point, the before tree's error; `theta_div_2pi` the before tree's raw count) and found QCD's `total_converged` flips, opened with two of Part B's issues. Records committed the same day. |
| 25 | The seam's residue at the repaired code | [`prompt-25.md`](prompt-25.md) | **yes** (2026-12-17) | Replaces B2a; prompt 14 is superseded. **On the laptop**, as 13 and 14 were to run: a worktree of its own, one subagent continued across its stops. Part A puts production's producers into the realistic fixture; Part B re-takes B2's attribution in two registered runs. May run beside 26 and 27 |
| 26 | Levin at QCD's declared points | [`prompt-26.md`](prompt-26.md) | **yes** (2026-12-17) | **Ran on the Mac Studio 2026-12-18**, read-only and Ray-free, no lock, at `fa91dc6a8`. One session there carried the prompt out and then ran §3's eight checks itself (a self-review, 8 / 8, which says so). It stopped at §7's scatter condition (FCC-only references above $2\times10^8$ cycles do not settle the declared error in 18 of 32 calls); the user ruled it a limit of the reference tool and declined 1,258 cpu-h of QAWO. **Records committed on the laptop 2026-12-18**: the copy-back checked by SHA-256 (371 files, the capture pickles and readings caches kept on the Mac Studio), and review check 4's three rows re-checked over ssh with a reader of its own: the seed draws the same rows, and a re-run of the three from a copy of the scripts equals the store bit for bit in every total, flag and group value and abserr ([`qcd-levin/laptop_recheck/`](../../../docs/handover/qcd-levin/laptop_recheck/README.md)). The user chose Q8 (a) and (b), accepted Q7's cost and opened `issues.md` I1–I4; no 26R. Before: **On the Mac Studio**, read-only and Ray-free, no lock, orchestrated there as 15 was; records committed on the laptop. Reads prompt 24's QCD pairs; changes no production code, and a remedy, if one is needed, is a separate prompt 26R. May run beside 25 and 27 |
| 27 | The $G$ policy's contract and vocabulary | [`prompt-27.md`](prompt-27.md) | **yes** (2026-12-17) | **Part A ran and was reviewed on the laptop 2026-12-18, 6 / 6** (`5301e4a05`). **Re-scoped the same day by the user: Part B is C2 alone**; B3 and the $G$ policy layer's removal go to prompt 30, after 29 (the prompt's §8, the note's §9). *As written:* B3 + C2. **On the laptop**, a worktree of its own, one subagent continued across the stop after Part A's reading, where the user chooses whether the $G$ policy layer stays. A rehearsal pair on the Mac Studio only if Part B's diff can move a stored value. May run beside 25 and 26; meets 25 in `ComputeTargets/tests/test_quadsource_integral.py` |
| 28 | The $T$ hand-over depth after the repair | [`prompt-28.md`](prompt-28.md) | **yes** (2026-12-18) | E1 and E2's measurement, after 25. **On the laptop**, a worktree of its own, Ray-free, one subagent continued across three registered runs (Part A on production's models, Part B on 25's fixture, the references). The review turns on the one stand-in (the producer's $z_{e3}$ guard, for stops above $z_{e3}$), the $N = 3.5$ control against 25's checkpoint, and `terms.md` coming first. Ends in the user's decision on the stop window, put to them before the records commit. May run beside 29 |
| 28a | Where the $T$ hand-over belongs | [`prompt-28a.md`](prompt-28a.md) | **yes** (2026-12-20) | D9's optimisation for $T$, added by the user's sequence of 2026-12-20; after 28, before 29. **On the Mac Studio** (moved 2026-12-20 by the user), in 26's arrangement: a Mac Studio session dispatches one subagent across three registered runs and reviews; the laptop session pushes, fast-forwards the Mac Studio, copies back and commits. Ray-free, no lock. The stand-ins are 28's plus `TOP_EFOLDS` raised in-process and fixed-depth points. Ends in the user's choice of method (for 29) and of $T$'s place (D10). Its §0 is a hand-off for a session that did not orchestrate 28. Not parallel with 29, which applies its method. **Done 2026-12-22**: the user's decision is README §7 D10. The app's saved connection is named `Mac Studio`, with a space, not `MacStudio` as the notes say |
| 29 | Where the $G$ hand-over belongs | [`prompt-29.md`](prompt-29.md) | **yes** (2026-12-22) | D1, B4's measurement and D9 for $G$, by 28a's method; after 28a, before 30. **On the Mac Studio**, in 28a's arrangement. Ray-free, no store, no lock. It reports to the user after its Part A, before the long runs. Ends in the user's choice of $G$'s arrangement and depth (D11) and of D7. **Done 2026-12-24**: the user's decisions are README §7 D11 and D7 |

## Running them

**25, 26 and 27 may run at the same time** (the user, 2026-12-17), each under its own
orchestrator: 25 and 27 on the laptop, each in its own worktree; 26 on the Mac Studio. They meet on
the board and `docs/OPEN_ISSUES.md`, and whichever lands second resolves both by reading both sides
and re-counts the index. 25 and 27 may also meet in `ComputeTargets/tests/`; each note says how.

> Read `prompts/handover/orchestrator/prompt-04.md` and follow it.

and, in the Mac Studio session,

> Read `prompts/handover/orchestrator/prompt-03.md` and follow it.

**01 and 02 have landed** (`c414451`, `0d7c05c`). **03 and 04 were refreshed on 2026-10-25 and
run in parallel, on different hosts** (the user, 2026-10-25): 03 on the Mac Studio, read-only on
A3 v2 at `HEAD` ([`prompt-03.md`](prompt-03.md)); 04 on the laptop, in a worktree at `98e68d3`
([`prompt-04.md`](prompt-04.md)). `levin-phase-floor` 04 runs on the Mac Studio at the same time.
They share no file but the board and `docs/OPEN_ISSUES.md`; whichever lands second resolves the
conflict there by reading both sides. After them: B2 (after A4), a fix for
`[12-the-fingerprint-cannot-see-a-quadsourceintegral-change]`, then `levin-phase-floor`'s G1.

**05 is outside that order** (added 2026-10-16). It shares no file with 01–04 and depends on none of
them; its only constraint is to land before the A3 v2 launch or with it. Run it whenever that
launch is near, serialised with the others only because they all update the board.

**04 was rewritten on 2026-10-26** (the user): it now runs at `HEAD` on the Mac Studio, in four
arms of $G$'s phase, as [`prompt-04.md`](prompt-04.md) says. The arrangement above, a laptop
worktree at `98e68d3`, is superseded; 03 has landed.

*(Until 2026-10-25 this file said "04 comes next, before 03", serialised on one host. The
paragraphs below are why 04 was put first; the refresh made the two independent of each other in
files and hosts, so they now run together.)*

That ordering is not the one this file originally carried, and the reason it changed is worth
stating: 04 did not exist when the campaign was planned. It exists because A2, on landing, was
found to rest on a fixture whose $G_k$ phase is one campaign behind production — so **04 decides
whether A2's numbers stand**, and A2 is the instrument B2, D and E are scored on. Sequencing by
epistemic dependency rather than by the order things were written puts it first. 03 is unaffected
either way; it reads stored rows and does not touch A2's results.

The original three were independent work — campaign README §4 says A1, A2 and A3 have no
prerequisites and no dependency on each other — but **01 created `IMPLEMENTATION_STATE.md`**, which
the others update. Running any two concurrently in separate worktrees means conflicting on the
board and on `docs/OPEN_ISSUES.md`. Serialise them. *(03 and 04 are the exception the user made on
2026-10-25: their commits are made apart, and the second to land resolves the board and the index.)*

**03 has a precondition the others do not**: a datastore written on the current source grid, i.e.
after `qcd-background-audit` prompt 15 replaced the base density with the measured curvature
criterion. A census on the superseded grid answers a question nobody asked, and prompt 03 §7 makes
that a stop. Establish which datastore you are dispatching against **before** you dispatch, not
after. **Established 2026-10-25:** A3 v2, whose `GkSource` rows carry
`SourceGridConstruction_2`.

**Take the baselines before dispatching anything.** They cannot be reconstructed after the fact, and
prompt 01 is one that *raises* `ComputeTargets` — so "did not fall" is not enough; the rise must
equal the tests the agent added.

## The rules that bind the orchestrator

The same ones `prompts/radiation-oracle/orchestrator/README.md`,
`prompts/GkTk-remedial/orchestrator/README.md` and
`prompts/tolerance-convergence/orchestrator/README.md` set out, unchanged:

1. **You do not write code.** Not a fix, not a test, not a docstring — and **not the deliberate
   breakage either**. Prompt 01 §3 makes the agent break its own implementation and record what
   failed; you check the record, you do not reproduce it by editing the tree.
2. **One prompt, one subagent, one commit.**
3. **Do not re-derive the work.** Check that the prompt's own tests pass when *you* run them, that
   the log classifies every deviation, that the board and `docs/OPEN_ISSUES.md` were updated in the
   same commit, and that the diff stayed inside its allowed files.
4. **Give the subagent only its own prompt** and the files that prompt tells it to read.
5. **Relay every subagent question verbatim.** Do not answer it yourself.
6. **Stop rather than repair.** Do not fix a failed check, revert it, or dispatch a follow-up agent
   to patch it. Report the specific check and what the log says about it.
7. **An agent must never assume `HEAD` is its own** — planning, reconnaissance and orchestration
   commits land on this branch. The dispatch says so.
8. **No urgency, no cost.** Campaign README §0.4. If a subagent argues for a shortcut on the grounds
   that something is cheap, slow or expensive to regenerate, that is a deviation to record, not a
   reason to accept.

## Baselines

> **Since 2026-12-17** (added when 25–27 were written; the original below is kept as written).
> There are **eight roots**, not three: `CLAUDE.md`'s list, `AdaptiveLevin`, `Collocation`,
> `ComputeTargets`, `CosmologyModels`, `LiouvilleGreen`, `ObjectFactories`, `RunDrivers` and
> `tools`. `ComputeTargets` alone now takes about 1600–2000 s, so run the roots serially and in the
> background. **There is no known flake:** `TestCost.test_wall_time_per_object` was removed by
> prompt 22, so any failure is a signal. Take the baselines in the worktree, at the dispatch SHA.

Measured at **`b80b0f5`**, the merge of `main`, on 2026-09-19. The campaign runs on
**`handover-remedial`**, which starts at `d6afa05`; the two commits between them touch only
markdown, so these figures hold there unchanged. Re-take them at your actual `HEAD` anyway —
the full tree is under three minutes.

| Suite | Count | Verdict | Wall |
|---|---|---|---|
| `ComputeTargets/tests` | **530** | OK | 140 s |
| `CosmologyModels/tests` | **39** | OK | 0.8 s |
| `LiouvilleGreen/tests` | **148** | OK (skipped=1) | 25 s |

**Full tree: ~2.8 minutes.** Before the merge it was ~24.5 — `LiouvilleGreen` alone measured
**1346.7 s** on this branch at `3f786ec`. Verify freely; there is no longer a reason to ration it.

```bash
PYTHONPATH=. ./venv/bin/python -m unittest discover -s ComputeTargets/tests -t . 2>&1 | tail -40
```

```bash
PYTHONPATH=. ./venv/bin/python -m unittest discover -s CosmologyModels/tests -t . 2>&1 | tail -40
```

```bash
PYTHONPATH=. ./venv/bin/python -m unittest discover -s LiouvilleGreen/tests -t . 2>&1 | tail -40
```

```bash
./venv/bin/python -m black --check $(git diff --name-only HEAD~1 HEAD -- '*.py')
```

- Both suites print model banners on stdout, so **`| tail -5` will not show the verdict**. Capture
  to a file and grep it, or use `tail -40`.
- **Do not set `THREE_BESSEL_DIAGNOSTIC_PLOTS`.** `main`'s `07c6041` gated
  `test_3bessel_analytic`'s convergence figures behind it, which is the whole of the 1346.7 s →
  25 s fall; setting it to anything other than `0`/`false` restores a ~22-minute run and 4.2 MB of
  figures per invocation. The skipped test is `test_YJJ_log_scaling`, which asserts nothing and is
  `skipUnless` the same flag — **`skipped=1` is the expected state, not a problem to fix.**
- Neither workstream A prompt touches `LiouvilleGreen`, so it is a control rather than a target; it
  is cheap enough now to take every time.
- **The known flake is not a stop.**
  `ComputeTargets.tests.test_tk_wkb_phase.TestCost.test_wall_time_per_object` asserts a wall-clock
  figure with about a 1× margin and fails roughly one run in three. `ComputeTargets`'s own wall
  time varies with machine load — 122 s and 140 s on two runs of the same 530 tests — so treat
  the count as the signal and the time as an aside. Confirm by re-running that
  module alone before attributing anything to the commit.
- **`./venv` does not exist in a fresh worktree.** Symlink the main checkout's and add it to
  `.git/worktrees/<name>/info/exclude`.
