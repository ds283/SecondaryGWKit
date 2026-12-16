# Prompt 23 — found and not acted on

Written by `handover` prompt 23 (the Green's function on the exact phase). Each item was found
during the prompt, lies outside what it asked for, and is left for the orchestrator to open as a
board issue or to fold into later work. The measurements are in
[`G-ON-THE-EXACT-PHASE.md`](../G-ON-THE-EXACT-PHASE.md) and the prompt's log.

1. **Prompt 19's harness cannot re-run end to end now that the residual path is retired.**
   `p2_hybrid.k_setup` (the copy under
   `docs/handover/hybrid-breakpoints/scripts/from_18/`) calls `p2_backgrounds.production_rho`,
   which imports `ComputeTargets.phase_residual.cached_phase_residual`. `p4_consumers.main` and
   `p3_option_d` go through it (`p3_option_d` also reads `S["rho"]`). This prompt's records
   never call it: `ge_common.k_setup` rebuilds only the facts `G_part` reads. Copies under
   `hybrid-phase/` and `collocation-domain/` have the same dependence. The records are read at
   their own SHA (CLAUDE.md, "no version-aware readers"), so nothing here needs them to run at
   this tree; the point is that `harness_rerun_{G,T}.txt`, taken before the retirement, is the
   last run of Part 4's own `main` at a tree with the residual path.

2. **The Q4 rule against the per-cell evidence.** The rule (`state/rules.md` §1) compares
   model-wide worsts, and it chose "unsplit". Cell by cell, near QCD's discontinuity at
   z = 8.64e11, the side samples are better by up to ×50 (k index 37: unsplit 1.23e-6, side
   2.49e-8), and the near-point worst is 6.17e-6 unsplit against 1.54e-5 side only because the
   side arrangement's worst near a point comes from another cell. Every one of those figures is
   at least 23 times below the band's worst (1.42e-4, set by the representation's own error
   above the discontinuity at k index 49). Whether a later prompt should revisit the
   arrangement once the band's worst falls is open (`out/q4_summary.txt`).

3. **The ripple of a re-matched source is aliased by the consumer's splines in z_source**
   (`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`, already
   open). For a source above a declared point, read at a z_R below it, the re-match puts a
   2 Theta(u) ripple into the amplitude and the phase as functions of z_s. On the jump stand-in
   (H jumps by 2e-2) the consumer's error is 1.8e-2 per amplitude at re-matched sources and their
   neighbours, against 2e-11 fifteen or more intervals from a point
   (`ComputeTargets/tests/test_gk_wkb_phase.TestTheConsumerInZSource`); without a point the
   constant-w stand-in gives 9.3e-12. The unsplit consumer also carries the ripple a few
   intervals into the one-piece sources beside a point (it decays by 2 - sqrt(3) per interval).
   In QCD this is consistent with Part 4's band worst; the issue stays open, with this as a
   further measurement.

4. **`GkWKBIntegration.__init__` formats a `wavenumber` with `:.5g`.** Its `ValueError`
   messages (the z_sample checks, carried over unchanged from before this prompt: `HEAD`'s line
   172 and the "within 3 e-folds of re-entry" check) format `k_wavenumber` with `{...:.5g}`.
   `wavenumber` has no `__format__`, so each such path raises `TypeError` in place of the
   intended `ValueError`. Seen by the Q5 records (a sample within 3 e-folds of re-entry); not
   touched, because the prompt did not ask for it and no production path is meant to reach it.

5. **Leftover residual-path prose outside the files this prompt changed.**
   `ObjectFactories/TkWKBIntegration.py`'s module docstring (lines 5, 21, 45) and comments (375,
   1078), and `extract_TkWKB_data.py:488`, still describe `rho_gauss_order`'s history. They are
   accurate as history; no code reads the name (Q11's scan).

6. **G's factory imports T's private key helpers.** `ObjectFactories/GkWKBIntegration.py` builds
   its six `ep_*` key columns with the helpers `ObjectFactories/TkWKBIntegration.py` defines for
   T (leading underscore). Sharing one definition is right; a public home for it (for example in
   `config/` or a small module beside both factories) would make the dependence explicit.

7. **Records and scripts of earlier campaigns that imported the residual tests' helpers.**
   This prompt kept, verbatim, the four background helpers of the old
   `ComputeTargets/tests/test_gk_wkb_phase.py` that other modules import
   (`_attach_tables_from_integrands`, `radiation_model_with_tables`,
   `lambdacdm_model_with_tables`, `qcd_model_with_tables`). Three scripts also imported the
   residual path's own helpers (`_run_Gk`, `_unwrapped`, `store_algebra`), which went with it:
   `docs/qcd-background-audit/consumer_knot_scheme_scan.py`,
   `docs/gktk-remedial/analyse_scoped_run.py` and `docs/gktk-remedial/verify_production_path.py`.
   The two `gktk-remedial` scripts (and the scan's late import) already asked for `_run_Tk`,
   which the module did not define at the dispatch SHA, so they were not importable before this
   prompt either. They are records, read at their own SHA.

8. **`docs/tolerance-convergence/TOLERANCE-INVENTORY.md:245`** quotes a test count for the
   retired residual tests that is now stale. It is a dated record; left as written.

9. **The store-round-trip test in `ObjectFactories/tests/` imports a stand-in from another test
   root** (`ComputeTargets.tests.gk_exact_phase_standin`). Any root may import `StoreFixtures/`;
   a cross-root import of a stand-in is new. It works because the tests run from the repository
   root; moving the G stand-in somewhere both roots can import would be tidier.
