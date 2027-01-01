# Prompt 29a — $T$'s depth on `QCD_Consistent`, and the stationary points

**Campaign:** [`README.md`](README.md) · **Board item:** **29a** (README §3, added 2026-12-24) · **Board:**
[`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2027-01-01, at `d6d993022`, after `perturbation-sound-speed`, `qcd-consistent-eos` and `phase-arrays` landed.
**Where it runs:** on the Mac Studio, in its checkout at the dispatch SHA, Ray-free, with no datastore and no lock
([`orchestrator/prompt-29a.md`](orchestrator/prompt-29a.md)). **It writes only under `var/handover-29a/`** and its registered runs'
directories, and runs no git command that writes. The laptop copies the records back and commits them.
**Changes production:** no. **Changes tests:** no.
**Recommended model:** **Opus**.

README §7 **D10** puts $T$'s hand-over at $N = 1.5$ e-folds inside the horizon and **D11** puts $G$'s at $N = 0$. Prompt 30a writes $T$'s
depth into each cosmology. Two things have to be known first.

- **Part A (§1): is 1.5 still right for $T$ on QCD?** D10's QCD evidence was taken on `QCD_Cosmology` with the old sound speed. Since
  then the sound speed has changed, and `QCD_Consistent` has become the cosmology the science runs on.
- **Parts B and C (§2, §3): the stationary points.** Shallower hand-overs put more of the source integral on the phases, and with
  it more points where a combined phase is stationary. Part B counts them on production's wavenumbers. Part C checks the integrator's
  declared errors on a sample, against independent references.

**It ends in the user's decision** (§4.3): the depth each cosmology declares for $T$.

**Owns:** `[29-shallower-hand-overs-bring-more-stationary-points-into-the-phase-region]` and
`[28a-the-numerical-side-has-a-floor-at-qcds-discontinuity]`.

---

## 0. What is known

### 0.1 The three cosmologies, and the part each plays

| | part | declared break points | junction |
|---|---|---|---|
| `QCD_Consistent` | **$T$'s depth is chosen here** (`qcd-consistent-eos` D5) | none | 6 |
| `QCD_Cosmology` | the choice is **checked** here | some, one at $z = 8.64\times10^{11}$ | 5 |
| LambdaCDM | a control: 28a's half stands | none | 5 |

`QCD_Cosmology`'s ripples are left as they are by the user's decision (README §3, 2026-12-30). An error of it that has no counterpart on
`QCD_Consistent` is reported, and is no reason to move a depth.

Write `QCD_Consistent` and `QCD_Cosmology` in full everywhere in the record. "QCD" alone means `QCD_Cosmology` in 28a's and 29's.

### 0.2 What was checked when this was written

In [`docs/handover/plan-checks-2027-01-01/`](../../docs/handover/plan-checks-2027-01-01/), on the laptop. These size the work. They are
not the measurement, and no answer in the record may rest on them.

- **28a's Part A scripts still run, unedited** (`t_cell.txt`). On LambdaCDM at $k = 10^5$/Mpc today's cell equals 28a's in all 40,962
  values. So 28a's LambdaCDM half needs a control, not a repeat.
- **They run on `QCD_Consistent`** through the seam in `t_cell.py`: the class takes `QCD_Cosmology`'s place in the process, and the grid's
  top is set from it.
- **$N = 1.5$ is clear of $T$'s turning point** on all three (`stationary_count.txt`). The deepest $N$ with $\omega_{\rm eff}^2 < 0$ is 0.89 on
  LambdaCDM and 1.05 on the other two. The exact phase solves for $T$ with its top at 1 and for $G$ with its top at 0, at every $k$.
- **A depth's figure can depend on where it falls between grid nodes.** At $k = 2\times10^7$/Mpc on `QCD_Consistent`, the phase
  side's worst error in $dT/dz$ is $3.9\times10^{-6}$ at $N = 1.5$, $4.1\times10^{-5}$ at 1.75, $1.4\times10^{-5}$ at 2 and $4.6\times10^{-5}$ at 2.25. The large ones
  sit in the first grid interval below the hand-over. So 1.5 may look good there by luck, and a scan in steps of 0.25 cannot tell (Q3).
- **The floor is not always the discontinuity.** At that $k$, $f$'s spline error at every $N \le 2.5$ is set at $z = 2.2\times10^{15}$, near where
  the numerical $T$ starts, on both QCD cosmologies.

### 0.3 The stationary points

A phase group is stationary where its factors' phase rates cancel. `G+q+r` is stationary where $k = c_s[q f(x_q) + r f(x_r)]$, with
$f(x) = x^2/(1+x^2)$ in radiation: the Kohri–Terada resonance
([`g-hand-over-place/issues.md`](../../docs/handover/g-hand-over-place/issues.md) I4). The plan check counted the triangles $(k, q \le r)$ that hold one,
out of 5,133 on each cosmology:

| | LambdaCDM | `QCD_Cosmology` | `QCD_Consistent` |
|---|---|---|---|
| `G+q+r`, a **late** point ($z < 10^5$), at either place | 2,371 | 2,371 | 2,371 |
| `G+q+r`, **early** points, $T$ at 3.29 (today) | 0 | 266 | 156 |
| `G+q+r`, early points, $T$ at 1.5 | 95 | 363 | 333 |
| `G+r`, $q$ still numerical, today → at 1.5 | 0 → 184 | 22 → 115 | 20 → 127 |
| no other group has any | | | |

Four things follow.
1. **Early and late points are different things.** The late one is there today and does not depend on any hand-over. It is taken here
   to come from $c_s$ falling as matter takes over; that reading has not been checked. The hand-overs add early ones.
2. **The group with $q$ still numerical counts too.** I4 did not consider it.
3. **On the QCD cosmologies one call can hold several early points**, because $c_s$ varies through the transition: 663 points in 333
   triangles on `QCD_Consistent`. Two that lie close together in phase are the hard case for the integrator.
4. **A point matters to a source integral only if the response is later than it.** The count that matters is per $(k, q, r, z_r)$.

What the check cannot see: two points inside one grid interval, near-misses where the rate comes close to zero without crossing it, sources
outside $k$'s horizon, and anything in the functions the consumer builds as against the exact rates.

36 calls with a point were checked against references in prompt 29, on the constant-$b$ fixture. Their errors were at most 0.007 of the declared.

### 0.4 The stand-ins

No production file changes. Each is in the harness's own process, and the log lists every one.
1. 28a's: the exit-time object (`d28a_common.ExitTimes`), `TOP_EFOLDS` around one solve, and the fixed-depth stop from the dense replica.
2. 29's: the same for $G$, with every setting joined at $N = 0$ (`g29_common.py`, `g29_prod.py`).
3. The cosmology seam of `t_cell.py`.

The junction is never stood in for: each cosmology's own is used. If a point needs any other stand-in, stop and ask.

---

## The questions

The record opens with a direct answer to each, in plain language, with its number and the output it comes from. "Not established" is an
answer, with its reason. A difference between cosmologies, or between today and the new place, is measured the same way on both sides.

| | question | answered by |
|---|---|---|
| **Q1** | On `QCD_Consistent`, what is each side's error against $T$'s depth, and which depth does each criterion of 28a §4 pick? How flat is it round the pick? | A |
| **Q2** | **Does $N = 1.5$ stand on `QCD_Consistent`?** What does it cost against each pick, in the median and at the worst $k$? What does it gain on today's stop? | A |
| **Q3** | Is the figure at 1.5 typical of depths near it, or luck? How much does the phase side's error change as the hand-over moves through one grid interval? What sets the size of that change? | A |
| **Q4** | On `QCD_Cosmology`, does 1.5 cost more than it does on `QCD_Consistent`? Where it does, is the cause a declared break point? | A |
| **Q5** | How large is $T$'s ripple above $z = 8.64\times10^{11}$ on `QCD_Cosmology` at the new sound speed? Was it $1.5\times10^{-4}$, and is it now about $10^{-3}$ as README §3 estimated? What does `QCD_Consistent` show over the same redshifts? | A |
| **Q6** | What sets the numerical side's floor, for each $k$: a declared point, the place where $T$ starts, the crossover, or the hand-over? At how many $k$ is it each, on each QCD cosmology? If the consumer's numerical-side splines were split at the declared points, what would the floor become? | A |
| **Q7** | How many production $(k, q, r)$, and how many $(k, q, r, z_r)$, have a stationary point inside a Levin sub-interval today, and how many at $T$ 1.5 and $G$ 0? By group, early and late apart. | B |
| **Q8** | How many calls hold two or more? How close are the closest, in radians of the group's phase? How many calls have a near-miss? How many points lie within a few radians of a sub-interval's end? | B |
| **Q9** | Does the integrator find every point that Part B finds? | B, C |
| **Q10** | **Do the declared errors hold on the sample?** For each class of §3.1: how many calls confirmed, missed and undecided, and the largest error over the declared one? | C |
| **Q11** | Where a declared error is missed, how large is the error against the source integral's `total`, and would another depth for $T$ avoid it? | C |
| **Q12** | What do the points cost: the integrator's evaluations and time in a call that gains one, against the same row at today's place? Recorded; no reason for a depth (README §0.4). | C |

---

## Read first

At the dispatch SHA:
1. README §3 (the row for 29a and "Re-planned 2026-12-24"); §7 **D7**, **D10**, **D11**. `qcd-consistent-eos` README §6 D5 and D9.
2. [`T-HAND-OVER-PLACE.md`](../../docs/handover/T-HAND-OVER-PLACE.md): the answers, **§4 (the method)**, §5, §8. Its `out/state/terms.md` and
   [`scripts/`](../../docs/handover/t-hand-over-place/scripts/).
3. [`G-HAND-OVER-PLACE.md`](../../docs/handover/G-HAND-OVER-PLACE.md): Q2, Q4, Q7, Q8. Its [`issues.md`](../../docs/handover/g-hand-over-place/issues.md) I4. Its scripts
   `g29_common.py`, `g29_prod.py`, and for references `g29_refs_build.py`, `g29_refs_point.py`, `g29_refs_point_score.py`, with the additions 3 and 4 to
   its terms in `out/state/`.
4. The plan checks of §0.2: both scripts and both outputs.
5. The issues this prompt owns, and `[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`,
   `[22-the-scaled-dlnm-dz-spline-is-worse-in-the-top-end-interval]`, `[28a-the-consumers-omega-is-worst-at-its-first-node]`.
6. The code: `ComputeTargets/QuadSourceIntegral.py` (`build_partition`, `phase_group_Levin_integral`, `evaluate_QuadSource_integral`);
   `ComputeTargets/phase_groups.py`; `ComputeTargets/TkSourceFunctions.py`; `AdaptiveLevin/levin_quadrature.py` (`_locate_stationary_points`, and the
   result's `stationary_points`, `stationary_windows` and `unlocated_minima`); `tools/filon_reference.py`; `main.py`'s `closes_triangle`, the source
   integral's work list and `z_source_integral_max_z`.
7. README §5 and §5.1; `CLAUDE.md`, the run registry.

**Gate** (saved in the log): the checkout is at the dispatch SHA and clean; `./venv/bin/python -m runregistrykit list` shows nothing
`running` or stale on this host; the scripts of 28, 28a and 29 that you import hash as their records say; `uptime`.

---

## 1. Part A — $T$'s depth

### 1.1 The cells

- **Cosmologies and $k$:** `QCD_Consistent` and `QCD_Cosmology`, each on its own version-2 source grid, at production's 50 $k$. LambdaCDM at five $k$, the two
  ends among them.
- **Points:** 28a's: fixed depths from 0 to 3.5 in steps of 0.25, and the extrema.
- **A fine scan for Q3**, on both QCD cosmologies: eight depths across the one grid interval that holds $N = 1.5$, and about 20 evenly spaced between
  $N = 1.25$ and 1.75. Record each one's place between its two nodes. Say how many grid intervals the wider scan spans.
- **What is read:** 28a's (a), (b) and (c) with its split, at the same tolerances and with the same envelopes. Also, for (b) and (c), the worst error in each
  band of redshift that Q5 and Q6 need.
- **Splitting** (Q6), on `QCD_Cosmology` alone: read (a) and (b) a second time with the consumer's numerical-side splines built piece by piece between the
  declared points. The points come from the cosmology's declaration, never from a literal.

The fixture is not run again. 28a's Part B is on constant-$b$ backgrounds, which the change of sound speed does not reach. Quote its pick beside the others, and say that it
is the fixture's.

### 1.2 The controls

- The five LambdaCDM cells equal 28a's, value for value (`t_cell.py same`). If one does not, stop.
- On both QCD cosmologies, today's stop by the harness equals `numeric_T_stop` bit for bit, as 28a's cells check.
- On `QCD_Cosmology`, each criterion's pick beside 28a's. A difference is the sound speed's or is explained; 28a's record stays as written.

### 1.3 The run

Registered: campaign `handover`, prompt `29a`, slug `t-depth`. Detached. 28a's Part A took under two hours with its 100 cells.

---

## 2. Part B — counting the points

### 2.1 The count

- Three cosmologies; every triangle `closes_triangle` keeps; every $z_r$ the source integral consumes; two places: **today's**, with each $k$'s own stop, and
  **new**, $T$ at 1.5 and $G$ at 0. If Part A makes another depth a candidate, that one too.
- The sub-intervals, and the groups in each, are `build_partition`'s and `build_phase_groups`'s. **Every group of every regime with an oscillating factor
  is scanned**, whatever §0.3 found empty.
- The rates are the exact phases'. Find a point by its root, not by a sign change between nodes: scan finely enough to separate two points in one grid interval,
  look at each minimum of $|{\rm rate}|$, and polish. Show on a few triangles that doubling the scan's density finds no more.
- For each point keep: its group, $z$, the depth of each factor, the phase to the next point and to each end of the sub-interval, and
  $\theta'^2/|\theta''|$'s scale there.
- **Early and late:** put the divide in the gap of the distribution, and say where the gap is. If there is no gap, say so and divide by what makes the point.
- State what makes the late point, from $c_s$ and the rates, and test the statement. §0.3's is a reading, not a finding.

### 2.2 Exact against consumed (Q9)

The integrator sees the rates that the consumer's splines give, not the exact ones. On every call of Part C's sample, compare the points found from the exact rates with
those the integrator located. Any point that one has and the other lacks is reported by itself.

### 2.3 The run

It is light: the plan check took 90 seconds for three cosmologies. Register it if it will take more than ten minutes, slug `stationary-count`.

---

## 3. Part C — the declared errors

### 3.1 The sample

Drawn from Part B's list by a rule written in `terms.md` (§3.4) before any call of it is made. On each cosmology:

| class | calls | how chosen |
|---|---|---|
| **early**, `G+q+r`, gained at 1.5 | 8 | spread in $k$, and in the depth of the shallower leg |
| **partial**, `G+r`, gained at 1.5 | 6 | spread in $k$ |
| **several** points in one call | 8 | the four closest pairs in phase, and four spread over the rest; the QCD cosmologies only, unless LambdaCDM has some |
| **near an end** | 4 | the points nearest in phase to a sub-interval's end |
| **near-miss** | 4 | the smallest $\lvert{\rm rate}\rvert$ that does not vanish |
| **late** | 6 | spread in $k$ |
| **none** | 4 | rows like the early ones without a point, as the comparison |

Each at a response just later than the point and at one much later, alternating over the class. A class with fewer members than asked is taken whole. Do not thin it to save
time: if the projection exceeds three days, tell the user the figure before launching.

### 3.2 The call

Production's: $T$'s numerical and phase objects from Part A's route at $N = 1.5$, $G$'s row from 29's at $N = 0$, `build_partition`, and then
`phase_group_Levin_integral` at production's tolerances. Capture the sampled group's Levin call and its result. For Q11 and Q12 also take:
- the whole row's `total`, so that a missed error can be set against it;
- the same row at today's place, for its time and its evaluations.

**First show the route is production's.** One row at today's place, on each of LambdaCDM and `QCD_Consistent`, against a stored row's `total` if a reading of one is at hand in
`var/` or the repository. No store is opened. If none is at hand, check the pieces against 28a's and 29's controls, and say that the whole was not checked.

### 3.3 The references

Prompt 29's, for a call with a point: `tools/filon_reference.py` by both rules at two resolutions, and a direct rule on the stretch round the point, with the edges halved
(`g29_refs_point.py`). Two points close together share one stretch. The reference's own error is the largest of the scatter, the fit noise and the stretch's two checks. Score by 29's rule:

- **confirmed**: error + reference's error ≤ declared;
- **missed**: error − reference's error > declared;
- **undecided**: otherwise. Say how far the reference would have to improve.

### 3.4 Before any run of Parts A or C: `state/terms.md`

Nothing in it is edited after a result is seen. It holds:
- 28a's envelopes, bar, readings and criteria Q8-a to Q8-d, copied unchanged;
- what "1.5 stands" is to be read from: the cost at 1.5 against each pick, and Q3's spread. It sets no threshold: the user decides;
- the sampling rule of §3.1 and the scoring rule of §3.3;
- the expectations, each with its basis. At least: the LambdaCDM controls; Q5's factor of about six; §0.3's counts; prompt 29's 0.007;
- each run's projection, from timed cells off the lists.

Part B may run before it is finished, because §3.1's rule reads Part B's list. The rule is fixed before the first call.

### 3.5 The run

Registered, slug `stationary-refs`. Detached. One check that it started, then end the turn.

---

## 4. What to write down

### 4.1 The record

`var/handover-29a/T-DEPTH-AND-STATIONARY-POINTS.md`, placed by the laptop as `docs/handover/T-DEPTH-AND-STATIONARY-POINTS.md`, with `log.md` and `issues.md`. It opens with Q1–Q12. Then: each side
against depth on each cosmology, median and largest over $k$; the fine scan; the floor's causes; the criteria's picks; the counts; the sample, call by call; the controls; each
expectation held or not; and what it does not cover. A reader who knows D10 and not this prompt should be able to follow the answers.

Gather checkpoints, state, tables and run metadata under `var/handover-29a/out/`. Per-cell outputs stay on the Mac Studio, listed in `KEPT_ON_MAC_STUDIO.txt`.

### 4.2 Additive

28a's and 29's records stay as written.

### 4.3 The decision, put to the user before the commit

**The depth each of the three cosmologies declares for $T$**: 1.5 on all, or another with its reason. Give the figures of Q2, Q3, Q4 and Q10. If Q10 finds a missed error, say first whether any depth
avoids it: if none does, it is the integrator's and not a reason to move $T$.

Nothing is recommended in the record. That does not excuse a question left unanswered. The commit records the choice under README §7 D10.

---

## 5. What this prompt does not do

- No production code, test or remedy. 30a declares the depth; a defect in the integrator is an issue, assigned by the user.
- Not $G$'s place (D11), not the junctions, not where $T$ starts (31), though Q6 may say how often that start sets the floor.
- No change to the source grid. Q3 says what a hand-over's place between nodes costs; what to do about it is 30a's.
- No store, no Ray, no lock.

## 6. Acceptance

1. Every run is registered and `done`, each cell `ok` or reported with its reason. `terms.md` is older than the manifests of Parts A and C.
2. §1.2's controls hold, or each difference is explained.
3. Q1–Q12 are answered, each traced to an output, with the reference's own error beside every error.
4. §0.4's stand-ins are the only ones, and the log lists them.
5. Every sampled call is scored, and the undecided ones are counted as undecided.
6. The user's decision is recorded in the laptop's records commit, with the board, the two issues and `docs/OPEN_ISSUES.md`.

## 7. Stop and ask if

- the Gate fails, or a LambdaCDM cell differs from 28a's;
- the exact phase refuses $T$ at a $k$ on `QCD_Consistent` with its top at 1, or $G$ with its top at 0;
- a stand-in outside §0.4 is needed, or a production file or test module would have to change;
- Part C's route cannot be made without Ray or a store;
- more than a quarter of the sampled calls are undecided;
- a write would fall outside `var/handover-29a/` and the runs' directories;
- the prompt is wrong about the code. Say what is right.

A missed declared error is a finding, not a stop.

**The log** is `var/handover-29a/log.md`, placed as `logs/29a-ts-depth-on-qcd-consistent-and-the-stationary-points.md`, in the form README §5 rule 3 names, with every deviation classified. **The records commit** is the laptop session's, and
holds: the record, `docs/handover/t-depth-and-stationary-points/` (`scripts/`, `out/`, `issues.md`, `review.md`), the log, the decision, the board, `docs/OPEN_ISSUES.md` corrected by counting, and
`docs/UNFORMATTED_RECORDS.md` if the scripts are not `black`-clean. No push without the user's word.
