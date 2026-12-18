# Prompt 26 — the laptop orchestrator's re-check of review check 4

Written 2026-12-18 by the laptop orchestrator (orchestrator note `prompt-26.md` §4), over
`ssh macstudio-tunnel`, against the Mac Studio's checkout at `fa91dc6a8`. The Mac Studio review was a
self-review, so this is the first independent reading of check 4's three rows.

**1. The draw and the totals** (`check4.py`, output `out/check4.out`). A reader of its own, importing
nothing from `scripts/` or `review/`, loads Q-a's and Q-b's readings, lists the 65 True→False rows
sorted by key as doubles, takes the 4 controls from `state/sample.json`, and draws with
`random.Random(20261218)` as `review/seed.txt` states. It draws the same three rows as the review. For
each, the re-replay's `total`, `total_abserr`, both flags, `numeric_quad`, `WKB_Levin` and
`analytic_rad` equal Q-a's reading by hex.

Its group test prints False, and that is the reader's mistake, not a mismatch: it compared the store's
group values with the replay's raw Levin calls (`calls[].value`), which are a different quantity
(before scaling). `replay26.compare` compares the store's groups with the result's metadata groups,
which the replay's output does not keep.

**2. The group values** (`recheck_wrap.py`, `spec_recheck.json`, `check4b.py`; outputs
`out/recheck.out`, `out/recheck.log`, `out/recheck.jsonl`, `out/check4b.out`). The three rows were
re-run from a byte-identical copy of `scripts/` in the Mac Studio's `var/laptop-recheck-26/`, so that
nothing under `var/handover-26/` was written (its files still equal `COPY_SHA256.txt` afterwards).
`recheck_wrap.py` wraps `replay26.compare` only to record the result's own group values and totals.
`check4b.py` then compares them with the store's metadata, by this reader:
- every sub-interval's bounds, and every group's label, `value`, `abserr` and `converged`, are equal
  by hex in all three rows (17, 14 and 16 groups);
- `total`, `total_abserr` and both flags equal Q-a's reading by hex;
- the re-run's result and every call (wall time aside) equal the review's re-replay.

Ray-free (stand-in actors); no Ray process under `/tmp/ray-sgk` afterwards; the checkout clean.
