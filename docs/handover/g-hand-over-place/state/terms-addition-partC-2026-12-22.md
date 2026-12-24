# Addition to `terms.md` for Part C, 2026-12-22 22:57

`terms.md` is unchanged. This is written after the ruling on log deviation 14 and before any whole-phase cell or check of the ladder ran.
Prompt 29's choice is G's; T is provisionally at N = 1.5 (D10), and prompt 30 fixes both.

**Seen when this was written:** the checks of the as-built rows (E', R and E'+G at each shape's 980 and `together` 1e8 at N_G = 3.5; E'+G at 980 at five N_G on two shapes); 28a's checkpoint;
and off the ladder, at `together` 300, b = 0, with whole-phase rows: E', R at two N_G and E'+G at five, where E'+G moved by at most 4.1e-24 over N_G = -0.5 to 3.5, against a declared error of 6.0e-22. So the outcome
"the fixture does not discriminate" is expected.

## 1. The families of cells, and what N_G means in each
| family | G's row | what N_G does |
|---|---|---|
| **as built** (`mixed`; parts 3.1, 3.1-T, 3.1-rest, 3.3) | read from the exact G down to the fixture's own fixed place, from the phase below | **It is not a hand-over depth.** It decides which phase sources below that place start from a seed and which from (0, 1). Where it seeds none, the cells are one calculation |
| **whole phase** (`phase`; parts 3.1p, 3.1p-T, 3.1p-proof, 3.3p, and 3.2's phase rows) | read from the phase at every source | **The seeding depth on a row that is all phase:** sources above z_eN_G are seeded there, those below start at their own z_s. Under `joined(N)/N` a deep row is of this kind. **The seeds are the exact G**, so no error of a numerical solution enters |
| **numerical row** (`numeric`; part 3.2, small x_resp only) | read from production's numerical solution and spline | Nothing. The depth is that of z_resp |

No family has the numerical side's error at a depth N_G. Part B measures the seed's error: the step at the join is at most 3.5e-9.

## 2. Which family each answer is read from
- **C-d, Q7 and Q8: the whole-phase family.** E' and T's terms are taken from the same family (E' on the whole-phase row), so that A_G differs from E' in G alone.
- The as-built family is tabulated apart, with the number of distinct calculations: the number of different (total, error) pairs by `float.hex` over the 11 N_G, beside the number of different sets of seeded sources.
- S_N = |N_R| on the rung (28a's). A quantity's declared error is |N| times the cell's declared relative error, summed over the cells it is formed from.

## 3. When N_G's effect counts as below the declared error
Let e(N_G) be the declared error of N_{E'+G} at a rung. E' does not enter: it holds G exact, and must be the same to the last bit at every N_G (checked; if it is not, its errors are added).
- **At a rung**, N_G has an effect if for some pair of depths |N_{E'+G}(a) - N_{E'+G}(b)| > e(a) + e(b). The largest difference over pairs is given whatever its size, with that sum beside it.
- **C-d, for one b:**
  1. If no rung shows an effect, the answer is **"the fixture does not discriminate"**. No depth is named, not even by the convention of the shallowest, and the statistics are tabulated without a mark.
  2. If some do, each statistic (the median and the largest of |A_G|/S_N over the 16 rungs) is formed again at both ends of |A_G| -+ its declared error. Two depths are told apart if those ranges do not overlap. If no two are, the answer is
     "it discriminates at these rungs, but no statistic does", and no depth is named.
  3. Otherwise the pick is C.0's: the depths within a factor 2 of the least, and those not told apart from the least.
- **Beside any result:** it is about seeding from exact values on a phase row. It does not test the numerical side, and says nothing about where a numerical solution should stop.
- The same test is made on N_R, and on D, so that an effect in R that E'+G does not show is not missed.

## 4. Q8, and what is independent by construction
T's four terms E'+i hold G exact, so N_G cannot enter them; E'+G holds T exact, so N_T can enter only through where the integral is divided. The tests that could fail are: A_G over N_T; the additivity rule for D, whose R holds both at once;
and N_R itself: |N_R(N_T, N_G) - N_R(N_T, N_G') - N_R(N_T', N_G) + N_R(N_T', N_G')| against the sum of the four declared errors, over every pair of depths of the grid.

## 5. Section 3.5's references
If R's four calls are one calculation at the two N_G on the as-built row, all 32 are taken on the whole-phase row.

## 6. Expectations, added
9. The T terms and R-G on the whole-phase row agree with those of the as-built row within the sum of their declared errors. *Basis:* the same integral of the same exact G.
10. N_G's effect on the whole-phase rungs is below the declared error at every rung. *Basis:* the off-list probe at `together` 300 only.
