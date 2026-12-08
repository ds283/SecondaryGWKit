# Deviations so far (turns 1-2), classified (to be carried into log.md)

1. **s0prime.py's tree clauses changed** (marked "prompt 08"; out/s0prime.diff). 07d's asserted that the code commit
   touches only levin_quadrature.py and its tests, that the dispatch equals the code commit outside docs/prompts, and
   that R32's tree to the dispatch is empty under the build's paths including ComputeTargets. 08's code commit also
   touches QuadSourceIntegral.py and its tests, and 2fe8c438 changes CLAUDE.md after it, so those clauses would fail
   on a tree the dispatch describes correctly. They now state the dispatch's facts, and QuadSourceIntegral.py's
   SHA-256 is checked beside levin_quadrature.py's. S0' itself is unchanged. **STRUCTURALLY REQUIRED.**
2. **The protected listing leaves out var/levin-phase-floor-08/review/** (the orchestrator's; it may change during
   the rehearsal). This agent never writes there. **IMPLEMENTATION CHOICE.**
3. **02-stores-before's first comparison was loosely posed** (07d's stores_sha256_final.txt holds R29-R32 only, so
   R33's five lines showed as extra); made exact in 02b. No check was skipped. **UNINTENDED DRIFT** (corrected).
4. **The classifier's exit line** is written to the .stderr file of each run, where 07d's normalised run had it in
   the .txt. No output is changed. **IMPLEMENTATION CHOICE.**
5. **A pilot-look script was written as a file** (scripts/pilot_look_blocks1.py) where 07d ran a heredoc; read-only, same
   checks plus the knot counts. **IMPLEMENTATION CHOICE.**
6. **The replay records more than 07d's** (prompt 08: knot_08 per call, rows_knot_08 per row over every call of a unit,
   the calls given no knots and those with a reversed span given knots), so that section 9.3.4's row prediction can be
   scored, which the store alone cannot. **STRUCTURALLY REQUIRED.**
7. **block_score_r34.py compares the block calls' keyword arguments with R29's capture without "knots"** (marked "prompt
   08 r34"). 51ed6f69's QuadSourceIntegral passes knots (7 on each S4 block), which R29's code had no argument for; the
   07d form would read every block as differing in kw and fail S4 for that reason alone. The other keywords, x_span and the
   integrand (1001 samples) are still compared bit for bit; the knots list's length is recorded. **STRUCTURALLY REQUIRED.**
8. **knot_counts_r34.py and replay_row_totals_look.py** are new scripts where 07d had cc_counts_r33.py and a heredoc; they
   score section 9.3.4's knot prediction every way round and the row totals. **IMPLEMENTATION CHOICE.**
