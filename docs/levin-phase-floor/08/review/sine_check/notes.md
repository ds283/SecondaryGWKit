# The sine-component measurement: the orchestrator's check (2026-12-07)

My own reader, `rescore_sine_own.py`, is independent of the agent's `tables_sine.py`. Its output is
`rescore_sine_own.out`, and the SHA-256s are in `sha256.txt`. It reads only each leaf record's census hex values and
its final reference.

- **The records:** 480 leaf records, all distinct and all settled.
- **The census fields hold together on every leaf:**
  - the value returned is K at 5 knots or more, else Q;
  - `knot_term_08` is |K − Q| exactly;
  - `declared_resolution` is the float sum fl(D + |K − Q|) (`classify_probs.out`). The 176 "problems" in my output are
    D + |K − Q| taken as an exact Fraction against that float sum;
  - `budget_err` ≥ D + |K − Q| on every leaf.
- **The verdicts, re-formed in exact Fractions by the brief's rules, equal the agent's tables in every cell:**
  - T0: 207 scored, 273 undecided;
  - T2-all against e′₀₈ (the leaf's `budget_err`): 207 bounded, 0 understate, 273 undecided; the largest decided ratio
    is 0.224 (`5-19|60-1e3#0029`);
  - against e′₀₈ + |K − Q|: the same counts, largest 0.193;
  - against D + |K − Q|: 186 bounded, **12 understate**, 282 undecided; the largest is 9.16 (`1-4|60-1e3#0143`);
  - K against Q, unscreened: 64 K closer, 101 Q closer, 315 undecided;
  - each leaf's `decl` and `K_vs_Q` verdicts equal the worker's.
- **The 12 leaves where D + |K − Q| understates.** On each, e′₀₈ is 5.7–129 × D + |K − Q|. Against e′₀₈ itself the
  ratio is 0.0086–0.224. So 08's declaration bounds every decided leaf only because of the terms of `budget_err` beyond
  D + |K − Q|. Neither the agent nor I attribute this.
