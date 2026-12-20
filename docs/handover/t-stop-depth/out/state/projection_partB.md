# Part B's projection, re-derived from the cells timed in the §2.5 checks

Written after the checks and before the launch. It is compared with terms.md §C, which is not
edited: 9.7 h at two at once, high case 29 h.

**The timed cells** (`timings` in `check_control.json`, `check_determinism_*.json` and
`check_transparency_*.json`). Each is in-process run_cell wall, at `together` 980 and 1e8, two
checks at once.

| (b, N) | E | E′ | R |
|---|---|---|---|
| (0, 3.5), control | – | 14.2 s (980), 21.0 s (1e8) | 16.2 s (980), 17.8 s (1e8) |
| (0, 2.25) | 5.4 | 12.4 | 22.6 |
| (0, 4.0) | 5.2 | 11.6 | 16.9 |
| (0.2, 2.25) | 9.9 | 44.6 | 29.3 |
| (0.2, 4.0) | 9.9 | 26.1 | 25.5 |

**Calibration to driver wall.** The same four control cells took 18.4, 28.5, 20.3 and 26.6 s of
driver wall in prompt 25's run, which includes process start-up. Ours over prompt 25's is
0.67–0.80, mean 0.745.

**Factor per (b, N)** against (0, 3.5) at 980, each N averaged over the two ends:

| weighting | b = 0 | b = 0.2 |
|---|---|---|
| E′ and R equally | 1.03 | 2.09 |
| by the ladder's mix (six E′-like objects to one R) | 0.90 | 2.37 |

**Projection:** 1,100 cells per b × 21.9 s (prompt 25's driver wall per cell at N = 3.5, b = 0)
× the factor.
- Equal weighting: 75,000 s of cell time, **10.4 h** at two at once.
- Mix weighting: 78,800 s, **10.9 h**. High case (three times): 31–33 h.

**Against terms.md §C:** 1.08 to 1.13 times its 9.7 h. This is within a factor of two, so the
launch goes ahead, and the manifest carries terms.md §C's estimate as the orchestrator asked.

**The plan** (`d28_fixture_driver.py --plan-only`): 2,200 units. All 2,200 cells run, and none is
`not reachable`: every rung is reachable at every (b, N), including b = 0.2 above 1e4.
