# Prompt 28 §2.7: the references' projection, made before the launch

**About 3,200 s (53 min), range 40–100 min.** This is 1.04 times terms.md §C's 3,070 s, which
was formed from prompt 25's 767 s per four calls.

**Basis** (`state/refs_timing.json`, `scripts/refs_d28_time.py`): one call timed at the dispatch
SHA on the laptop, through the run's own route.
- The call was b = 0.2, N = 2.25, `together` 980, G+q+r, which has 1,267 edges.
- Route B, 6 workers, four readings:
  - QAWO resolution 1: 24 s;
  - FCC resolution 1: 50 s;
  - QAWO resolution 2: 25 s;
  - FCC resolution 2: 146 s.
- That is **246 s for the call**, at a load average of 10–15.

**Edges of the 16 calls** (the call's own production knots; B2-AT-HEAD's patched walk agrees on
all 16):

| (b, N) | edges per call |
|---|---|
| (0, 2.25) | 1,004 |
| (0, 4.0) | 842 |
| (0.2, 2.25) | 1,267 |
| (0.2, 4.0) | 1,017 |

That is 16,520 edges in all. Scaled by edges from the timed call, 246 s × 16,520 / 1,267 =
3,207 s. The range allows for load, which other applications put at 10–37 during this session.

**Off-ladder test** (`offladder/refs_test/`): `refs_d28_driver.py --out-dir` at `together` 300
(off the ladder), b = 0.2, N = 2.25, G+q+r, with QAWO 1 and FCC 1. Both readings landed: 899
edges, 23 s and 41 s, agreeing to 17 figures.
