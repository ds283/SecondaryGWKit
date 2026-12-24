# Review of prompt 29, by the Mac Studio session (2026-12-23)

**Result: PASS.** Nothing is recommended here or in the record: G's arrangement and depth (D11), and D7, are the user's.

The scripts named below are mine, in `review/`; each reads saved outputs with its own arithmetic, and is run from the repository root as
`./venv/bin/python -B var/handover-29/review/NAME.py` (`r9_partC.py` also takes the fixture's run directory). All output is in
`review/recount_output.txt`, in the order it was made. It holds two early passes of `r15_final.py` (the first stopped on a missing scale at b = 0.2) and the first
pass of `r16_scan.py`, which had both sign labels reversed. The later passes stand.

## The ten items of prompt-29.md section 3

| item | result | how |
|---|---|---|
| 1. Scope | **holds** | `git status` empty, HEAD `9329bfa54`; `find -newer` the dispatch marker lists no file outside `var/handover-29/` and the 13 run directories; no process under `/tmp/ray-sgk` |
| 2. Stand-ins | **hold** | below |
| 3. Provenance | **holds** | `r13_provenance.py`: 13 runs, 4,191 records, every one at the dispatch SHA with a clean tree; every script hash is that of a file present (two drivers changed later are kept in `state/`). `terms.md` (`9b7c3ec8`) is 11 s older than Part B's manifest; each addition is older than the runs it governs |
| 4. Geometry, own reader | **holds** | `recount.py`, `r2.py`, `r3.py`: 817,500 rows, 0 disagreements; `joined(N)/N` has no mixed row, hole or overlap |
| 5. Controls | **hold** | `r10_anchors.py`: 6 of 6 of prompt 23's anchors bit-identical. `r9_partC.py`: 106 of 106 cells at (1.5, 3.5) equal 28a's by `float.hex` |
| 6. Cells re-run | **hold** | QCD 2.263645e5, LambdaCDM 3.091682e6, and the fixture's `together` 980, R, b = 0.2, N_G = -0.5, as built and whole phase (`r12_cells_refs.py`): identical apart from timings and provenance fields |
| 7. Errors by hand | **hold** | `r8_partB.py`: my own integration of G at one midpoint a side agrees with the reference to 2.8e-14 and 6.3e-12 of the amplitude |
| 8. Arithmetic | **holds** | `r14_arith.py`, `r15_final.py`: the terms add up at 72 of 72 points of the independence grid; no pair of the 11 N_G differs beyond its errors in E'+G or R. `r11_picks.py`: 120 of 120 Part B picks and 108 of 108 bar counts. `r8_partB.py`: 13,500 of 13,500 figures |
| 9. The answers | **hold** | below; the fixture's picks say they see the represented side only; no recommendation found |
| 10. References re-scored | **holds** | `r12_cells_refs.py`: all 32, from their readings: 32 honest, error at most 0.023 of the declared one |

**Stand-ins.** The patches in `scripts/` are those of section 0.4 (exit times, G's top around G's solve alone, stop, switch/cut/limit, the fixture's seed) and the ones approved during the work: the storage depth, `G_type="WKB"` rows for
the whole-phase cells, and stand-in 6 (the Bessel turn count, whole-phase rows only). The others change no answer: Ray replaced by its stand-in, one k a process, tighter settings for reference solves, a solved phase passed on instead of
solved again, and spies. For section 3.2's numerical rows the fixture's unused phase object is replaced by the exact G, because it cannot be built there. No break redshift is written as a literal.

**Stationary points** (`r16_scan.py`, 40,001 points a range, rates from scipy's Bessel functions). All 22,950 group calls: 298 points in 298 cells, the two confirmed ones and no other.
G+q+r on `together`, b = 0, N_T = 1 (42 cells); G-q+r on `T-first`, b = 0.2 (256 cells).

## Two differences I followed up
- **My figures against table C** differed in how many A_G lie below their error (4 and 8 against 6 and 9) and in the small-x_resp figures at b = 0.2. The record is right by `terms.md`: a declared error is never taken below 1e-12, and the scale is the actual total, where I had used the asymptotic one.
- **One correction to the record, made.** It gave QCD's plain error of up to 1.5e-4 at the highest k without its cause. It is the ripple above z = 8.645e11 that D8 accepted (1.41e-4 for G), not the kink beside the step. I checked it at the seven highest k: one value and one place under all 45 arrangements,
  49 to 56 source intervals above the step. At the two highest k it is 1.47e-4 and 1.48e-4, slightly above D8's figure.

## Prompt errors found, and settled during the work
- Section 0.1: a numerical run does not end at its stop; it is stored to z_e6. So the storage depth was measured as a fifth setting.
- Sections 0.4 item 5 and 3.1: the seed depth does not move the fixture's hand-over. So whole-phase cells were added, and Q7, Q8 and C-d are read from them.
- Section 3.5: the 32 references are 16 different calls. They certify the integrator and say nothing about N_G.

## One line per question
1. **Today:** numerical rows end at about N = 3.45, where one source interval spans about 0.7 rad. The consumer's error there is typically 3.9e-3 (LambdaCDM) and 2.6e-3 (QCD) of G's amplitude, at most 8.4e-3 and 8.0e-3.
2. **Geometry:** `joined(N)`, stored to N, has no mixed row at any N on either model. Stored to 6 it has them at every N, all complete.
3. **Above z_e2:** G's exact phase solves with its top at 1, 0 and -1 at all 50 k on both models, and no value below z_e2 changes.
4. **The two sides:** the numerical side grows steeply below about N = 1.25; the represented side stays near 1e-8 to 1e-7. In the median the numerical side is the larger from N = 0 down, by more than twice from 1.5.
5. **What sets the represented side:** on LambdaCDM the numerical seeds, not the splines. The step at the join is at most 3.5e-9. On QCD the splines miss the kinks and ripples of the two discontinuities, and no hand-over depth changes that.
6. **Position against density:** halving the source interval at 3.5 gains a factor of about 30; moving from 3.5 to 1.5 gains about 9,000 to 13,000. At equal N, `shifted` has the larger error.
7. **End to end:** the fixture does not tell G's depths apart. G's term is at most 3.0e-8 of the integral at any seeding depth. This sees the represented side only, on exact seeds.
8. **Independence:** the two sectors are independent within the fixture's errors. It is a weak test, because G's depth has no resolvable effect there.
9. **Picks:** the bar and minimax name -1 where they pick, which is the edge of what was measured; the crossing names 0; minimax by the largest cannot separate depths on QCD; the fixture names none. N = 1.5 has a median error of 2.8e-7 (LambdaCDM) and 2.0e-7 (QCD), 7.8 and 4.9 times the least.
   The bar counts are not steady in N: at 10 times, 1.5 misses today's count by 1 k of 50 and 2 of 40.
10. **What moves in production:** any `joined` depth below 3 meets the sample-limit check in `GkWKBIntegration.py`, needs an exit time production does not store if it is fractional or negative, and needs a shallower top if N < 2. Storing to N removes the mixed rows.

**D7.** Storing the numerical runs deeper than the hand-over does not make G better: in the rows it changes, G's error is typically 2 to 8 times larger, though still below 3e-7 of its amplitude (QCD away from its discontinuities).

## Not established
- The effect on the source integral of QCD's ripple below z = 4.253e7 (error 2e-3 to 2.8e-3 of G's amplitude, not covered by D8).
- How many production triples gain a stationary point at new places for T and G. G+q+r's point is on triples that close, so it matters for prompt 30.
- Depths shallower than -1, other shapes, other grids and k lists.

## For the laptop session
- `MANIFEST.sha256` lists the files to copy back. It leaves out `scratch/`, `state/partB_cells/` (links into the run directories), `__pycache__` and the re-run Part B cell under `review/cell/`. Copy by its list, not the whole directory.
- `out/partB.json`, `out/partB_more.json` and the gzipped `g-refs` checkpoint are 42 MB of `out/`. Whether to commit them is yours; the two JSONs can be made again from cells kept here.
- `docs/UNFORMATTED_RECORDS.md` needs the scripts' directory, `review/` included.

**PASS**
