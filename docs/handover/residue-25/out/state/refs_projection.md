# Prompt 25 §2.6: the references' projection, made before the launch

**About 55 minutes (range 45–90).**

| | calls | edges per call | readings | projected time |
|---|---|---|---|---|
| `together` 1e8 | 4 | 3,978 | 16 | 43 min |
| `together` 980 | 4 | 973 | 16 | about 11 min |

**How it was formed.**
- B2-AT-HEAD took the same 16 readings of `tools/filon_reference` at `together` 1e8 on the
  laptop: route B, 6 workers, QAWO and FCC at resolutions 1 and 2. They took **2,606 s (43 min)**
  in all (`docs/handover/b2-at-head/reference-1e8/readings-without-segments.jsonl`).
- The new R's 1e8 calls have the same z span, (6.0696, 3.01122e7), and 3,978 edges each.
- At 980 the calls span (6.0696, 294.106) with 973 edges each (`refs/probe_build.py`). Scaling
  by edges, about 0.25 × 43 min ≈ 11 min.
- The range allows for machine load, which reached 35–47 from other processes during the checks.

**The edges.** They are the call's own production knots, `_phase_group_knots`, with the span's
ends. At both rungs they are identical to B2-AT-HEAD's `tolerant_edges` on the same call.
