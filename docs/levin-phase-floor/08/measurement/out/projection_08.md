# levin-phase-floor 08 Part A: the projection, before the main readings

Written 2026-11-30T13:07Z on mps026298, at six processes. Every reference rule costed.

| step | what | basis | projected elapsed |
|---|---|---|---|
| done | knot pass (18,560 units, capture-only) | run `08-knots-20261130T122501` | 16 min (taken) |
| done | captures: batch 1 + carriers (1,363 calls), (Rb) (30) | runs `08-capture1-…`, `08-capturerb-…` | 7 min (taken) |
| B-M batch 1 | 1,296 leaves, 48 a stratum, 27 strata | probe (13 leaves): wall = 2 s + 0.15 s per knot (v4 included), summed 5,879 s; ref48 where v4 does not settle: diag5's rate 15 of 841 (1.8%), median 142 s, tail 1,244 s, so 24 x 142 + 2 x 1,250 = 5,900 s | (5,879 + 5,900) / 6 x 1.5 = 49 min |
| B-M carriers | 350 leaves of the carrier calls (V/pi < 1e3) + 07c's control leaf k22 | the same model, 1,525 s; k22's ref48 1,300 s (diag5: 1,244 s); 7 x 142 s ref48 | (1,525 + 1,300 + 1,000) / 6 x 1.5, with k22 alone ≥ 22 min = 22 min |
| B-M batch 2 | top-up to 40 scored a stratum, at most the saved 400 a stratum | allowance: half of batch 1 | 25 min |
| (Rb) readings | 30 calls: split FCC r1+r2, QAWO r1/r2 where ≤ 30 min (18 dropped) | refs7's model unchanged (`out/refs/refs_projection_rb08.json`): 102 readings, job wall 21,719 s, three at a time x 1.2 | 2.41 h |
| replays at 07d's code | 4,220 V93T10 calls + carriers + (Rb) at both rtols | V93T10's recorded replay walls, summed 3,893 s, x 1.5 | 17 min |
| variants | at most 8, each on the same calls | 3,893 s x 2.5 (Part A′'s variants ran 1.5–2.3x, K-type knot splits up to 10x for G) per variant / 6 | 8 x 27 min = 3.6 h |

**Total, remaining: about 8 h** (B-M 1.6 h, (Rb) 2.4 h, replays and variants 3.9 h). Beyond 36 hours is the stop;
this is well inside it. The 48-point rule is costed in each B-M row. QAWO readings projected beyond 30 minutes are
dropped, as refs7's rule does.
