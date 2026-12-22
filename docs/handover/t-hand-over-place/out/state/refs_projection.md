# Prompt 28a §2.7: the references' projection, made before the launch (2026-12-21)

A separate file: `terms.md` is not changed. Its section D projected about 1 h for this run, from
prompt 28's elapsed 56 minutes with 6 workers, to be re-timed before the launch. This is that
re-timing, with 2 workers.

**About 8,507 s (2.4 h); high case twice that (4.7 h).**

- Timed (`state/refs_timing.json`, `scripts/refs_d28a_time.py`): b = 0.2, N = 0.5, `together` 980,
  G+q+r, 1,268 edges, route B, 2 workers. QAWO 1: 48 s, FCC 1: 115 s, QAWO 2: 52 s, FCC 2: 378 s. The call: 593 s.
- Edges: 1,004 per call at b = 0 and 1,268 at b = 0.2, at both N; 18,176 in all.
- 2 workers, not prompt 28's 6: the session's limit of two processes. A reading does not depend on
  `workers` (off the ladder, QAWO 1 and FCC 1 were identical to 30 digits with 1 and 2).
