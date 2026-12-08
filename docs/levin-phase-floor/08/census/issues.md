# levin-phase-floor 08 census agent: proposed issues (for the laptop and the user; none opened here)

1. **Seven 1e-8 group calls are newly unconverged against 07d's census, each just over its request** (1.00003–1.0047).
   §9.3.4 predicted none; descriptive. 3 group calls are newly converged. Listed in `out/stop3/newly_unconverged.md`.
   Candidate for D-conv (§10.3).
2. **55 group calls move past the sum of 08's and 07d's abserrs**, all converged under both codes (move/sum
   1.001–8.25), so one code's declaration understates on each. None was referenced here. They are listed with their
   identity for references (`out/scores/values_past_the_sum.md`).
3. **35,801 of 38,464 analytic acted calls keep their abserr bit-identical to 07d's**, though their 49,179 re-solved
   leaves each add |K − Q| to their declaration (per call, the largest |K−Q|/D: median 1.14, p90 39). This is the
   rehearsal agent's observation at census scale. Not attributed.
4. **76,867 re-solved leaves are returned floor-limited** (`trusted` None, value kind "own"), outside X9's population.
   Their declaration includes |K − Q| (checked on K0). On 3 group calls a re-solved returned leaf has no declared
   resolution in the arrays.
5. **Four untouched rows differ from 07d's whole only in the harness's own diagnostics** (`route_07a_post_unit.n_solves`;
   the LiouvilleGreen oracle's `parent_counterfactual`): `h-1e-*-2-21699`, `h-1e-*-3-877`. These are not call outputs.
6. **Cost:** the census took 38.1 h (1.73× 07d's; unit wall 2.05–2.12×), against §9.3.3's estimate of about 49 h.
