# X10 independent check: the draw, fixed before it is made (review reader, prompt 08 Part C)

Written 2026-12-04 before any draw, read of a capture or read of 08's census record for these calls.

- **Seed:** 804081204 (Python `random.Random(804081204)`).
- **Population:** every file of `var/levin-phase-floor-08/measurement-add/out/replays/VKDH5/` whose
  `header`-independent field `capture.census` names a census call `h-<rtol>-<shard>-<serial>|<g|a><index>`
  (so `R:r31`'s record is out). Each such call has a captured integrand at `capture.path`/`offset`/`length`
  (SHA-256 `capture.sha256`). One entry per distinct census call (first file in sorted order).
- **Strata** (list emptiness from `measurement-add/state/knots_lists_add.json`'s `new_n` for the record's sid; kind
  from the census name; J/Y from the record's `notify_label`), per rtol (1e-7, 1e-8):
  - group, non-empty list: 5
  - analytic J (cosine component), non-empty list: 2
  - analytic Y (sine component), non-empty list: 2
  - analytic, empty list: 2
  - group, empty list: 1 if the stratum is non-empty, else 1 more analytic with an empty list
  = 12 per rtol, 24 in all. Each stratum: candidates sorted by census name, `rng.sample(candidates, n)`, strata drawn
  in the order listed, 1e-7 first.
- **My route:** load the capture's bytes (SHA-256 checked), unpickle, and read the knots from the integrand by my own
  closure search (not `tools.filon_reference.production_edges`, not `knots_add.call_knots_add`), applying the readers'
  rules as the prompt states them (§1.2): strictly inside the span; group calls merged where closer than 1e-9 (as
  `production_edges` merges, its end-points excluded); then the SHA-256 of the JSON of the hex list (separators `,`
  and `:`), compared with 08's census record's `knots_08.x10.sha256_passed` and `sha256_reader` for that call.
