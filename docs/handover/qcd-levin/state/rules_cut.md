# handover prompt 26 — the cut of the reference run, fixed before it is launched

Written 2026-12-18 on the Mac Studio after the replay (`handover-26-replay-qcd-20261218T003013`, 67 rows, every one
bit for bit) and `plan_refs26.py`, and before any reference of the run was taken. rules.md and rules_refs.md are not
changed.

**The projection** (`logs/plan_refs26.out`): 177 calls (the rule's sample 104, the supplement 73), 49.4 cpu-h, 8.31 h
wall on 6 processes on an unloaded machine. The FCC readings are 31.8 cpu-h of it, the QAWO readings 15.6 and the
Levin re-runs and references (a) 2.0. The prompt (§3.2): "A projected run over 6 hours is a stop: the sample is then
cut to fit, by the rule's own order, and the cut is reported."

**The cut** (`scripts/cut_refs26.py`, `logs/cut_refs26.out`):
1. The rule's sample (rules.md §4: 3 rows and 4 controls, 104 calls) is kept whole: 4.30 h projected.
2. The supplement (rules_refs.md A2) is outside the rule's order and so comes after all of it. Its rows are walked in
   §1's order taken round-robin across $k$ (as rules.md §4 step 2 takes classes), whole rows at a time, and a row is
   kept while the projected wall time times 1.2 (the load of the machine's other users) is at most 6 h. The first row
   that does not fit ends the walk.
3. Result: 5 of the supplement's 62 rows (9 of its 73 calls) are kept (2 at $k=3.64\times10^6$, 2 at
   $3.30\times10^7$, 1 at $3\times10^8$); 57 rows (64 calls) are cut. 113 calls in all, 12 of the 76 failing calls;
   29.6 cpu-h, 4.95 h wall projected, 5.94 h with the margin.

The cut rows and calls are listed in `state/refs_plan_cut.json` and reported in the record as not referenced. No
second run is made for them.
