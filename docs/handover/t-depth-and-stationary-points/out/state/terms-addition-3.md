# Addition 3 to terms.md: the repeats of the missed call (Q11) and the diagnosis of calls already scored

Written 2027-01-02T02:59Z, after the 120 calls were scored (`out/refs_scores.json`: 114 confirmed, 5 undecided, 1 missed) and before any repeat. No verdict, rule or term is changed by what follows.

**The repeats.** One call is missed: `QCD_Cosmology__30` (index 3, 24, 24). By D.1 it is made again at the other depths of T that Part A read: the fixed depths N = 1, 1.25, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5; today's stop; and Part A's other extrema at this k, min#1 (N = 2.32543), max#1 (N = 2.77594), min#2 (N = 3.07815), min#3 (N = 3.49124), max#3 (N = 3.64599), min#4 (N = 3.77958), max#4 (N = 3.8972), named by their N to five decimals, which is what ExitTimes can name.
Not made: N = 0 to 0.75, which Part A's exact phase refuses; and the fine depths of Q3, which are not labels. G stays at N = 0. Same script, readings and score (`c29a_depth.py` changes the depth only).

**The diagnosis** (`c29a_where.py`), of the missed call, the five undecided, two confirmed late calls on QCD_Cosmology (`__33`, `__35`) and, as a control, the same call as the missed one on QCD_Consistent (`QCD_Consistent__30`). Tried first, unregistered and each under five minutes, on `__23`, `__00` and `__09`.
What those trials and a look at the ends of calls 30, 23, 00 and 35 showed: at a declared point that is the top end of a call, the integrand read exactly at the end differs from its value one rounding step inside, by 0.3 to 0.8 %. So the diagnosis also reads the call with its callables held one rounding step inside each end, by both the references and production's own integrator. These wrappers are in the diagnosis only.
The sample is unchanged. A reading of this kind is called *one-sided* wherever it is reported, and enters no verdict.

**For Q9**, at every call where the located points and Part B's differ by more than 1e-3: the consumed and the exact rate at both places, factor by factor.
