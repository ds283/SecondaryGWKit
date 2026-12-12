# Issues seen by the 09 Part C rehearsal agent (R35), not acted on

For the orchestrator, at Part C's records commit. None is a stop, and none blocks a verdict of §8.3. None is proposed as
a new board issue: each is either by design (§8.2) or a record.

1. **A store written before `5573c5e8` cannot be fingerprinted, or opened by the store layer, at Part B's code or
   later.**
   - **Measured:** `runregistrykit store fingerprint` on R34 at the dispatch tree refuses: *"its table
     QuadSourceIntegral lacks the column(s) numeric_quad_converged, total_within_request), so nothing was read"*
     (`out/r34_fingerprint_at_partB_code_refused.txt`). It reads R34 at Part A's tree, which holds `0f4f04df`'s
     code, with `--client-root` naming that tree (`out/r34_fingerprint_own.txt`, `1b332ffa…`).
   - **By design:** §8.2 item 2 says *"nothing is backfilled; no reader of an old store is taught to do without
     them"*. `tools/store_value_diff.py` already reads such a store without the columns its files lack (prompt 06
     §1.5), and so compared R34 with R35.
   - **Bearing:** every earlier store (R8–R34, A3 v2, its scratch copy) is fingerprinted, or read through
     `open_read_only`, only from a tree before `5573c5e8`. Two traps met here on the way: `python -m` puts the cwd
     ahead of `PYTHONPATH`, and `runregistrykit` loads the fingerprinter from the client root it finds from the cwd.
     So `PYTHONPATH` alone does not select the older tree. `-P` with `--client-root <older tree>` does.
   - **Next step:** none here. Recorded in case a later prompt needs to fingerprint an older store from a current tree.

2. **`total_within_request` is False on 310 of R35's 864 rows (36 %)**, against 938 of the census's 9,280 (10 %) at
   rtol 1e-7 (`out/r35_flags_by_band.md`).
   - R35 has no B1 row, and its B7 rows are 126 of 864, against 2,304 of 9,280 in the census. Each band's share False
     in R35 (B2 56 %, B3 52 %, B4 56 %, B5 49 %, B6 3 %, B7 0 %) is above the census's (16 %, 14 %, 16 %, 16 %, 3 %,
     0 %) in B2–B5. The rehearsal's scope (3 k over 1e5–1e6/Mpc, zend 250) differs from the census's, so the shares
     are not comparable as they stand.
   - It is a record (§8.3), not a prediction, and P4 (a) shows each value is its definition.
   - **Next step:** none here.

3. **`rho_reuse` touched 27 GkWKBIntegration rows**, against 24 at R33 → R34 and 32 at R32 → R33. It is one of the
   four volatile kinds (the per-process residual memo), and the value tables are identical.
   - **Next step:** none.
