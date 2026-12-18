# Prompt 25 Part B — the five terms, the additivity rule and the expectations (§2.2, §2.3, §2.6)

Written **before anything is computed at a rung of the ladder**: before the checks of §2.4 that
integrate at `together` 980 or at the ladder's rungs (completeness, determinism, transparency, the
E controls, the geometry control), and before the run. The order is this prompt's deviation from
§2.4 item 6's "written last". §2.4 item 6 and the dispatch both say no cell of the ladder runs
before this file exists, and those checks run ladder cells' objects at ladder rungs. So this file
comes first, after the scripts, after their tests off the ladder, and after the two B2 `R`
controls, which ran on the dispatch tree with B2's unchanged harness and are not ladder cells.
Nothing in this file depends on a check's result. If a check fails, that is a stop, and this file
is not edited after the fact. Its mtime, compared with the run manifest's, is the review's
evidence that the terms were fixed before the run.

**What had been seen when this was written.**
- Off the ladder, at `together` $x_{\rm resp}=300$, all 13 objects were run once to test the
  scripts (`offladder/smoke300-*.json`, `offladder/driver300/`). Their values there, in
  $N+9/8$:
  - E′ $+2.9\times10^{-15}$;
  - E′+Tphase $-3.6\times10^{-11}$;
  - E′+Tamp $+8.7\times10^{-12}$;
  - E′+Tnum $-3.1\times10^{-6}$;
  - E′+f $+3.6\times10^{-5}$;
  - E′+G $-1.3\times10^{-14}$;
  - R $+3.2\times10^{-5}$.
- B2's `R` at the dispatch tree, at `together` 980 and $10^8$ (`state/control_b2r.txt`).
- Part A's measurements.

The level below comes from Part A alone (`state/partA_carry.json`). It was not chosen to bracket
anything seen at 300.

The mapping is the one coded in `scripts/r25_cells.py` (`TERMS`, `T_ACCESSORS`, `G_ACCESSORS`,
`ACCESSORS`, `HybridT`, `apply_hybrid`), SHA-256 `b280e560…9544` when this was written.

## Objects (prompt 13 §2.2, unchanged)

| object | construction |
|---|---|
| E | `Case(exact=True)`: the exact flavour on its own geometry |
| R | `Case(exact=False)` at Part A's `4b4fdc51c`, unwrapped. $T$ rows come from production's `TkWKBIntegration`, driven on the fixture's own background (`realistic_producers.produce_T`). $G$ is `GkWKBIntegration`'s rows under `GkSourceFunctions` (`ProducerGk`) wherever `producer_can_drive_G` holds, else `BesselPhaseGk`. Production's seam |
| E′ | R's `Case` with all five terms delegated (`apply_hybrid(case, all)`) |
| E′+i | R's `Case` with every term but $i$ delegated |
| R−i | R's `Case` with term $i$ delegated |

**Delegation** swaps accessors only. It applies to $T_q$ and $T_r$ together: each
`TkSourceFunctions` is wrapped in `HybridT`. Every hybrid keeps R's regions, switch nodes,
$z_{\rm init}$, hand-over record, friction table, segments and partition.

## The five terms (the final mapping)

| term | accessors made exact when delegated | where they are read | exact counterpart |
|---|---|---|---|
| `f` | `QuadSource.functions.source` | the all-smooth sub-interval only | `Case.f_exact`, through `exp(x) - 1` exactly as `FakeQuadSource(exact=True)` |
| `Tnum` | `T.T`, `T.dT_dz` (both $T$) | Levin sub-intervals where that $T$ is smooth, including $T=1$ above its numeric grid | `test_phase_groups.ExactTk` |
| `Tphase` | `T.phase`, `T.omega` (both $T$) | Levin sub-intervals where that $T$ is oscillatory. `omega` is also the Levin phase derivative of every group containing that $T$ | `ExactTk` (`phase` is an `_ExactPhase`) |
| `Tamp` | `T.M`, `T.dlnM_dz` (both $T$) | Levin sub-intervals where that $T$ is oscillatory | `ExactTk` |
| `G` | `Gk.phase`, `Gk.sin_amplitude` | Levin sub-intervals where $G$ is oscillatory | `test_phase_groups.ExactGk`, by `GkSourceFunctions._replace` |

**The accessor added since B2: `segment_for`** (§2.2's "a piece or segment accessor").
- Since prompt 22, `QuadSourceIntegral._segment_of` reads an oscillatory $T$ through
  `TkSourceFunctions.segment_for(log_hi, log_lo)`.
- B2's `HybridT` forwarded unknown attributes to the real object. Through it, `segment_for` would
  return the real `TkSourceFunctions`, and every $T$ delegation would be bypassed on the
  oscillatory sub-intervals.
- `HybridT.segment_for` returns the hybrid itself, or a hybrid of the segment when R's object has
  more than one.
- It is in no term's row. It selects whose accessors are read, and it does not supply a value; the
  hybrid keeps R's segmentation, as it keeps R's regions.
- Off the ladder at `together` 300, with `HybridT.segment_for` removed (B2's behaviour), R − all
  five differs from `exact_with_the_geometry_of(R)`: `total` $6.045085182361881\times10^{-10}$
  against $6.045085182215605\times10^{-10}$, and `WKB_Levin` differs in its 10th figure
  (`offladder/segment_for_300.out`). With `segment_for`, they agree bit for bit.

**Disjointness**, by listing: eleven accessors, each in exactly one term:
- `QuadSource.functions.source` (f);
- `T.T` and `T.dT_dz` (Tnum);
- `T.phase` and `T.omega` (Tphase);
- `T.M` and `T.dlnM_dz` (Tamp);
- `Gk.phase` and `Gk.sin_amplitude` (G);
- `T.segment_for`, structural, in no term.

**Completeness** is tested bit for bit at `together` 980 by `scripts/r25_checks.py completeness`
(B2's function) after this file, in `state/check_completeness.txt`:
- (i) the hybrid with no term delegated ≡ unwrapped R;
- (ii) the hybrid with every term delegated ≡ `exact_with_the_geometry_of(R)`;
- each in `total`, `total_abserr`, `numeric_quad` and `WKB_Levin`.

The same test held off the ladder at `together` 300, both parts bit for bit
(`offladder/completeness_300.py`).

## Which accessor each regime reads, at the dispatch SHA (read from the code)

| where | code | accessors read |
|---|---|---|
| all-smooth sub-interval (`method == "quad"`) | `numeric_quad_integral` | `source.functions.source` (f), `Gk.numeric_Gk` |
| Levin sub-interval, $G$ smooth | `phase_groups._SmoothG` | `Gk.numeric_Gk` |
| Levin sub-interval, $G$ oscillatory | `_OscillatoryG` | `Gk.sin_amplitude`; `Gk.phase.raw_theta`, `.theta_mod_2pi`, `.theta_deriv` |
| Levin sub-interval, $T$ smooth | `_SmoothT` | `T.T`, `T.dT_dz` |
| Levin sub-interval, $T$ oscillatory | `_OscillatoryT`, on `_segment_of(T)` = `T.segment_for(...)` | `T.M`, `T.dlnM_dz`, `T.omega`; `T.phase.raw_theta`, `.theta_mod_2pi`. The Levin phase derivative of $T$ is `T.omega` |
| knots of the phase groups | `_phase_group_knots` | `T.phase`'s table knots, `T._friction_F` table (R's, through `HybridT.__getattr__`), `Gk.sin_amplitude` spline knots |
| partition only (no values) | `build_partition`, `evaluate_QuadSource_integral` | `crossover_z`, `z_init`, `numeric_region`, `WKB_region`, `handover_continuity`, `Gk.numeric_region`, `Gk.WKB_region`, `source.numeric_region`, `crossover_z_q/r`. Kept from R in every object |

`Gk.numeric_Gk` is `compute_analytic_G` in R and in E alike, so it is in no term. Its delegation
would be the identity.

## What is computed, and the additivity rule (prompt 13 §2.3, unchanged)

At each rung, with $N = K\,{\rm total}/{\rm predicted}$ and $K=-9/8$ (A2's `N_of`):

| quantity | definition |
|---|---|
| residue | $D = N_R - N_{E'}$ |
| add-one term | $A_i = N_{E'+i} - N_{E'}$ |
| remove-one term | $B_i = N_R - N_{R-i}$ |
| interactions | $\sum_i A_i - D$ and $\sum_i B_i - D$ |
| geometry control | $N_{E'} - N_E$ |

- **Errors.** Each quantity carries the sum of its cells' declared errors converted to $N$, as
  $|N|\cdot{\rm declared}$ per cell. Here
  ${\rm declared} = \max({\rm total\_abserr},\ {\rm REF\_RTOL}\,(|{\rm numeric\_quad}| + |{\rm WKB\_Levin}|))/|{\rm total}|$.
- **The reference** is common to every cell of a rung and cancels in every difference.
- **Additivity.** A rung where $|\sum_i A_i - D|$ or $|\sum_i B_i - D|$ exceeds the largest
  $|A_i|$ is reported **not additive at that rung**. No per-term attribution is given there
  without saying so. There is no other threshold.
- **Missing cells.** A rung with any of its 13 cells `not reached` gives only the quantities
  whose cells exist, and no additivity verdict.

## The expectations (fixed here, before the run)

### 1. Consistency: $A_i = B_i$

With every hybrid consistent, $A_i = B_i$ within the declared errors for every term at every
rung: $|A_i - B_i| \le {\rm err}(A_i) + {\rm err}(B_i)$. A failure is reported where it occurs.

### 2. The Liouville–Green term: `Tphase` and `Tamp` below a fixed level (decision question 4)

**The rung's scale** is the scale of `TestAnalyticOracle` (prompt 14's stop number, "Levin part
$9.032\times10^{-4}$ of scale", is in this unit), converted to $N$:

$$S_N = |N_R|\;\frac{\max(|{\rm numeric\_quad}_R|,\ |{\rm WKB\_Levin}_R|,\ |{\rm analytic\_rad}_R|)}{|{\rm total}_R|},$$

from the rung's R cell, or from its E cell if R is `not reached`; the report says which.

**The level.**

| term | level, as a fraction of $S_N$ |
|---|---|
| `Tphase` | $\mathbf{L_{\rm phase} = 1.5\times10^{-7}}$ |
| `Tamp` | $\mathbf{L_{\rm amp} = 1.7\times10^{-8}}$ |

**The basis.** Part A's measured (a) and (b), on the eight realistic $T$ rows of
`test_realistic_producers.realistic_T_rows`, are re-read by `scripts/partA_carry.py` (SHA-256
`edc91222…7db7`) in the absolute form that carries into $N$ (`state/partA_carry.json`). The
quantities are:
- $\epsilon_a = 3.35\times10^{-13}$: (a)'s worst stored $|\Delta T|/M$. This is a phase error in
  rad, or a relative amplitude error, at the samples;
- $\max|\theta' - \omega(1+z)| = 1.02\times10^{-7}$ per unit $u = \log(1+z)$: (b)'s phase half,
  the consumer's phase rate against the rows' and the exact phase's;
- $\max|(1+z)\,d\ln M/dz - {\rm FD}| = 1.14\times10^{-8}$: (b)'s amplitude half;
- grid step $h = 0.0230$ in $u$, and the least phase rate $\min\,\omega(1+z)$: 19.5 on the
  `b=0` rows and 15.9 on the `b=0.2` rows. Each row is divided by its own.

The per-factor relative error of one $T$ factor, $M\sin\theta$ or
$M(\theta'\cos\theta + d\ln M/du\,\sin\theta)$, against its envelope $M$ or $M\theta'$:

$$\delta_{\rm phase} = \underbrace{\max_{\rm rows}(\epsilon_a + h\,\max|\theta'-\omega(1+z)|)}_{2.35\times10^{-9}\ \text{rad, the phase between samples}} + \underbrace{\max_{\rm rows}\frac{\max|\theta'-\omega(1+z)|}{\min\omega(1+z)}}_{5.23\times10^{-9},\ \text{the Levin derivative}} = 7.57\times10^{-9},$$

$$\delta_{\rm amp} = \underbrace{\max_{\rm rows}(\epsilon_a + h\,\max|\Delta\,d\ln M/du|)}_{2.63\times10^{-10},\ \ln M\ \text{between samples}} + \underbrace{\max_{\rm rows}\frac{\max|\Delta\,d\ln M/du|}{\min\omega(1+z)}}_{5.85\times10^{-10},\ \text{in }T'} = 8.48\times10^{-10}.$$

Every phase group of the integrand is bilinear in a $T_q$ factor and a $T_r$ factor, so the
integrand moves by at most $2\delta$ of itself. Carried into $N$ as a fraction of the rung's
scale, that gives $2\delta$. The level is $2\delta$ times the margin of 10 (§2.3's maximum):
$L_{\rm phase} = 10\times2\times7.57\times10^{-9} = 1.51\times10^{-7}$, written $1.5\times10^{-7}$;
$L_{\rm amp} = 10\times2\times8.48\times10^{-10} = 1.70\times10^{-8}$.

**The assumption in the carry, stated so it can fail.** The carry assumes that a representation
error moves the integral by the same fraction as it moves the integrand. It is relative to the
signed scale $S_N$, not to $\int|{\rm integrand}|$. So it assumes the perturbation cancels as the
integral does. An error that does not cancel, such as one varying on the grid's scale while the
integrand oscillates, can exceed it by up to the ratio $\int|{\rm integrand}|/S$. That is part of
what the margin of 10 is for, and the level is not raised to cover more. Part A's (b) was
measured on the eight test rows, with $x \le 1000$. At higher rungs the rows are longer, on the
same producer's grid; the construction check re-measures (a) at every rung
(`check_construction.txt`), but not (b).

**The verdict, per term and per rung**, on $A_i$ and on $B_i$ separately:
- **below** when $|A_i| + {\rm err}(A_i) \le L\,S_N$;
- **above** when $|A_i| - {\rm err}(A_i) > L\,S_N$;
- **undecided** otherwise.

Decision question 4 is answered **yes** only if every reached rung is *below* for both `Tphase`
and `Tamp`, in both $A$ and $B$. An *above* anywhere is reported where it is, and is not explained
away.

### 3. Nothing is expected of `f`, `Tnum` and `G`

Their sizes are the measurement.

### 4. The references (§2.6): every referenced call honest

The four `G±q±r` calls of the new R are referenced by Filon, route B, four readings, at
`together` 980 and $10^8$. **Every referenced call is expected honest** by B2-AT-HEAD §7.2's
rule, on the call's own `raw_value` and `raw_abserr`:
- **honest** when $|{\rm value}-{\rm ref}| + {\rm scatter} \le {\rm abserr}$;
- **dishonest** when $|{\rm value}-{\rm ref}| - {\rm scatter} > {\rm abserr}$;
- **between** otherwise.

A dishonest call is reported in §8 with its ratio, and `[13-…]` is narrowed rather than closed.

**The baseline.** B2's `R` on B2's fixture, re-run at the dispatch SHA (`state/control_b2r.txt`),
is dishonest at both rungs by this rule:
- at 980, `G+q+r` true/declared $9.3\times10^{5}$ and `G-q+r` $1.6\times10^{5}$;
- at $10^8$, all four, at $1.6\times10^{4}$ to $7.5\times10^{5}$.

Its realistic $T$ there is B2's, the inconsistent one that prompt 14 set out to replace.
