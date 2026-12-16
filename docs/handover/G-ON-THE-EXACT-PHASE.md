# The Green's function on the exact phase (`handover` prompt 23)

**Prompt:** [`prompts/handover/23-the-greens-function-on-the-exact-phase.md`](../../prompts/handover/23-the-greens-function-on-the-exact-phase.md).
**Log:** [`prompts/handover/logs/23-the-greens-function-on-the-exact-phase.md`](../../prompts/handover/logs/23-the-greens-function-on-the-exact-phase.md).
**Records:**
- [`g-exact-phase/state/rules.md`](g-exact-phase/state/rules.md): the bars, the cells, the Q4 rule and the Q5
  threshold, written before any script read prompt 19's numbers;
- [`g-exact-phase/scripts/`](g-exact-phase/scripts/);
- [`g-exact-phase/out/`](g-exact-phase/out/);
- [`g-exact-phase/issues.md`](g-exact-phase/issues.md).

**Where and when.** Run on 2026-12-16, in the worktree `../SecondaryGWKit-handover-23`, on the laptop, from the
dispatch SHA `8492f61b0`. No Ray, no store beyond `StoreFixtures` and temporary SQLite files, no lock. Every output
under `out/` names its script's SHA-256, `ge_common.py`'s and `rules.md`'s, the git SHA (the tree marked dirty), the
SHA-256 of each production file it exercises and of each harness copy. Every output quoted here was re-run at the
final tree, last; the "before" outputs ran at a checkout of the dispatch SHA with the final scripts. Q4's outputs
decided the consumer and are kept as measured.

"Part 4" is prompt 19's `p4_consumers.py` `G_part`; "Part 3" its `p3_option_d.py`'s $G$ sector, with production's
numerical $G$ at the `prod` level. "env" is a representation's envelope (its amplitude) and $\omega$ the exact phase
rate. "Rep" is prompt 19's `bp_rep.Rep`.

**One change to the harness,** made by the prompt (§2.1 step 3) and recorded as a deviation in the log: Part 4's
consumers (`G_part`, `T_part`, and prompt 22's `te_common.T_part_d`) spline the amplitude's logarithm. Every Part 4
figure below is from after that change unless it says "as committed".

---

## 1. The answers

**Q1. Do production's stored $G$ rows reproduce prompt 19's representation? Yes, on every cell, to
$3.1\times10^{-13}$ of the envelope at worst, against a bar of $10^{-9}$.** (`out/q123_summary.txt`.)

| model | kind | stored samples | $\lvert\Delta G\rvert/{\rm env}$ | $\lvert\Delta G'\rvert/({\rm env}\,\omega)$ | $\lvert B/B_{\rm Rep}-1\rvert$ | $\lvert\Delta\delta\rvert$ (rad) |
|---|---|---|---|---|---|---|
| LambdaCDM | (a) seeded, 50 $k$ | 61,567 | $4.06\times10^{-15}$ | $3.85\times10^{-15}$ | $2.0\times10^{-15}$ | $2.2\times10^{-16}$ |
| QCD | (a) seeded, 50 $k$ | 66,495 | $8.09\times10^{-15}$ | $8.98\times10^{-15}$ | $2.3\times10^{-15}$ | $1.1\times10^{-14}$ |
| LambdaCDM | (b) pure WKB, 6 cells, 569 sources | 27,865 | $2.86\times10^{-14}$ | $3.00\times10^{-14}$ | $3.1\times10^{-15}$ | 0 |
| QCD | (b) pure WKB, 6 cells, 787 sources | 54,181 | $3.11\times10^{-13}$ | $3.10\times10^{-13}$ | $3.0\times10^{-13}$ | $2.0\times10^{-13}$ |

- Every object has as many pieces as `Rep`, with anchors identical in `float.hex`. The seeded QCD objects have 2, 3
  or 4 pieces (11, 25 and 14 of the 50); the pure-WKB ones up to 2.
- In every stored row `G_WKB` equals $A\sin\Theta$ from the stored columns exactly. The seeded anchor is the
  numerical stop in all 100 cells.
- The worst seeded reading lies above QCD's discontinuity at $k$ index 41; the worst pure-WKB reading above it at
  index 0. Both are four orders below the bar; $\varphi$'s exact formation leaves differences at the rounding.

**Q2. Does production's consumer reproduce Part 4's $G$ consumer, changed to spline the amplitude's logarithm? Yes:
$3.26\times10^{-13}$ at worst (QCD; LambdaCDM $3.37\times10^{-14}$), against a bar of $10^{-9}$.** Against the tight
reference, production hands on $7.19\times10^{-10}$ on LambdaCDM (Part 4: $1.12\times10^{-7}$) and $1.423\times10^{-4}$
on QCD (Part 4: $1.41\times10^{-4}$). (`out/q123_summary.txt`.)
- The consumer is the one Q4 chose, unsplit (§3), scored at Part 4's off-node sources: 2,163 on QCD, 1,509 on
  LambdaCDM. No unwrap warning was printed.
- On LambdaCDM the error against the tight reference is now the representation's own ($7.19\times10^{-10}$ is
  `d_exact`, Part 4's own reading of the representation): the amplitude's own spline set Part 4's $1.12\times10^{-7}$.
- On QCD the worst is at $k = 3\times10^8$, above the discontinuity, and is the ripple there
  ([`issues.md`](g-exact-phase/issues.md) item 3): the logarithm's spline is $1.1\%$ worse than the amplitude's own
  there ($1.4226\times10^{-4}$ against Part 4's $1.4071\times10^{-4}$). In the end intervals it is $2.26\times10^{-5}$.
- At QCD $k$ index 40 the error is $2.32\times10^{-6}$ against Part 4's $6.55\times10^{-7}$: Part 4 split at the point
  with side samples, and Q4's rule took the unsplit spline, whose worst near this point is that cell's (§3).

**Q3. Is $G$ continuous across every re-match? Yes. Across 479 re-matches on QCD, the largest jump in $G$ is
$4.7\times10^{-16}$ of the envelope and in $G'$ $3.1\times10^{-14}$ of ${\rm env}\,\omega$.** At the discontinuity in
$K$'s band ($z = 8.645\times10^{11}$, 225 objects) $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$ in
every object, prompt 19's figure. (`out/q123_summary.txt`; §4.2.)

**Q4. Which arrangement ends each piece in $z_s$? Unsplit: one spline of $\ln A$ and one phase across every declared
point.** On QCD's 50 cells the worst over the band is $1.42\times10^{-4}$ unsplit, $1.42\times10^{-4}$ with side samples
and $2.70\times10^{-4}$ for the straddling pair; near a point it is $6.17\times10^{-6}$ unsplit against
$1.54\times10^{-5}$ with side samples. LambdaCDM declares no point, and all three give $3.79\times10^{-14}$. A declared
point lies in a consumer's seeded $z_s$ range in 4 of 100 cells up to Part 4's band top, and in 39 of 100 up to the
grid's top. (`out/q4_summary.txt`; §3.)

**Q5. Is `[16-the-gk-lg-frequency-…]` gone from $G$? Yes.** The fitted $\lvert c_2\rvert$ is at most
$6.2\times10^{-10}$ for the consumer's phase rate and $1.7\times10^{-10}$ for the stored $\omega$, against a threshold
of $5\times10^{-6}$, where prompt 16 fitted 0.05499996, 0.07031245 and 0.15624992 at $w = 2/9, 1/5, 1/9$.
(`out/q5_controls.txt`; §5.)

**Q6. Does anything outside $G$ change, but $T$'s amplitude spline? No.** (`out/q6_compare.txt`.)
- **$T$'s stored values:** 94,314 of 94,314 values and 160 of 160 pieces identical in `float.hex` on prompt 22's
  sample; of each object's 34 fields, only the two solver labels differ (`wkb-primitive-stepping4` to
  `exact-phase-stepping0`), the difference §0.1 item 3 allows.
- **$T$'s consumer:** within the bar of the changed `T_part_d`: $8.4\times10^{-13}$ for $T$ and $9.3\times10^{-13}$ for
  $dT/dz$ at worst, against $10^{-9}$.
- **Only $M$ moves:** `theta_mod_2pi`, `dlnM_dz` and `omega` are identical in `float.hex` at 31,560 of 31,560 points.
- **The source grids** (LambdaCDM 1,778 nodes, QCD 2,034) and **the background's tables** are identical in
  `float.hex`.

**Q7. Is every declared point inside $G$'s oscillatory range in $z_s$ a partition edge, beside $T$'s? Yes.**
`QuadSourceIntegral`'s declared-points loop now includes $G$. `test_quadsource_integral.TestGreensFunctionPointsAreEdges`
finds the point at $z = 500$ an edge with factor `G`; with $G$ dropped from the loop it fails (the edge list is empty).
No phase group spans an edge, by the existing partition rule (each edge closes a group).

**Q8. Does a failed solve fail the $G$ object loudly, naming its store id, $k$ and sector, with nothing stored? Yes,
for all four refusals** (`MAX_DEPTH`, `STRICT_TEST`, `STEP_CAP`, `RADAU_FAILED`), each for a seeded and a pure-WKB
object (`test_gk_wkb_phase.TestRefusals`). The note names "store id 11", $k$ and "sector Gk"; the cache is empty and
`values`, `pieces` and `exact_phase_settings` raise. With `store()` made to swallow the error, all eight subtests fail.

**Q9. Does $G$ survive the store? Yes.**
- `ObjectFactories/tests/test_gk_wkb_exact_phase_store.TestTheConsumerFunctionsRoundTrip`: ten real objects on the
  jump stand-in (1 to 3 pieces) written through the factory to a SQLite store, read back by `build()`, and assembled
  into a `GkSource` written and read back, build `GkSourcePolicyData` functions identical to the in-memory ones in
  152 of 152 `float.hex` readings. Each of three mutations (a value column written wrongly, two ways, and the
  `GkSource` read of the wrong column) makes it fail.
- On a real background: QCD and LambdaCDM $k$ index 22 (165 and 124 objects) through the same path give 0 differences
  in 3,696 and 2,712 readings (`out/q123_summary.txt`).
- The key holds the adapter's six settings and not `rho_gauss_order`; another setting misses the row.
  `FINGERPRINT_FORMAT` goes from 7 to 8.

**Q10. What does a $G$ object cost now? About 1.3–1.5 times today's for an object served by a cached solve
(medians 0.067 s against 0.045 s on LambdaCDM, 0.194 s against 0.154 s on QCD), and the same for a
`GkSourcePolicyData` build (0.3 ms in both).** The first object of a $k$ pays the solve: a median of 0.097 s against
0.094 s on LambdaCDM, and 0.42 s against 0.34 s on QCD, rising to 3.6 s at $k = 3\times10^8$, where today's is 0.38 s.
(`out/q10_summary.txt`; §6.1.)

**Q11. Is $\rho$ gone? Yes.** `ComputeTargets/phase_residual.py` and `Quadrature/integrators/WKB_phase_function.py`
are deleted; `test_gk_wkb_phase.TestRhoIsGone` scans 272 modules outside `docs/`, `prompts/` and `var/` and finds no
import of either and no use of `cached_phase_residual`, `clear_phase_residual_cache`, `build_phase_residual`,
`RHO_GAUSS_ORDER`, `RHO_ADAPTIVE_FALLBACK_REQUIRED`, `WKB_phase_function` or `rho_gauss_order` as code. Both sectors
record one solver label, `exact-phase-stepping0` (`ComputeTargets/exact_phase_solver.py`). The integrand
`phase_residual_integrand`, which `main.py`'s source grid needs, moved byte for byte to
`ComputeTargets/source_grid_density.py`.

**Q12. What did splining the logarithm change? For both sectors, the amplitude's spline error at mid-interval falls
from $h^4p^4/384$ to the rounding wherever the amplitude is smooth, and LambdaCDM's consumers fall to the
representation's own error.** (§6.2.)
- **$G$, against the tight reference:** LambdaCDM $1.12\times10^{-7} \to 7.19\times10^{-10}$; QCD
  $1.407\times10^{-4} \to 1.423\times10^{-4}$, the ripple above the discontinuity, which neither spline follows.
- **$T$, against the tight reference:** LambdaCDM $1.169\times10^{-7} \to 1.45\times10^{-9}$ ($T$) and
  $5.94\times10^{-8} \to 1.80\times10^{-9}$ ($dT/dz$); QCD $1.457\times10^{-4} \to 1.391\times10^{-4}$ and
  $2.394\times10^{-4} \to 2.342\times10^{-4}$.
- **Yes, $M$'s spline set LambdaCDM's $T$ figure:** after the change the worst sits at the representation's own
  error against the tight reference, $1.44\times10^{-9}$.

---

## 2. What production now does

**The task** (`ComputeTargets/GkWKBIntegration.py`, `Gk_WKB_payload`):
- It takes the exact phase from `cached_exact_phase(model, k, "Gk", model.z_sample, store_id)`, once per $(model, k)$
  per worker, serving every source of that $k$. It no longer calls `WKB_phase_function` or `cached_phase_residual`.
- **Piece 0** is matched to $(G_{\rm init}, G'_{\rm init})$ at $z_{\rm init}$ (the numerical stop for a seeded object,
  $z_s$ with $(0, 1)$ for a pure-WKB one), with production's matching formula and the exact $\omega$ and
  $d\ln\omega/dz$. $B > 0$ by construction.
- **Every declared point** $u$ between the lowest sample and the anchor starts a new piece, re-matched to the piece
  above's $G$ and $G'$ at $u$ (state at $u+\sigma$, phase and $1+z$ at $u$; the lower side read at $u-\sigma$).
  The points come from the cosmology's declaration, through the adapter. None is a literal.
- A refusal of the adapter propagates with its note; nothing is returned or stored.

**The representation.** On piece $j$,

$$G = B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}\sin\Theta_j, \qquad \Theta_j = -k\,\tau.{\rm delta}(z_{\rm init}, z) + \varphi,\quad \varphi = c_j + \delta_j - R_{a_j} + R(z),$$

with $c_j = k\,\tau.{\rm delta}(z_{\rm init}, z_{a_j})$ reduced modulo $2\pi$ exactly. $\varphi$ is formed from small
terms; `TestPhiIsExact` rebuilds $\Theta_j$ from it within 1.00 ulp($2\pi$), and 217 ulp (one piece) and 86.5 (three)
under the mutation that forms it as a float difference.

**The columns, the pieces and the key** (`ObjectFactories/GkWKBIntegration.py`):
- **The key:** `rho_gauss_order` leaves it; the adapter's six settings (`ep_*`) take its place, through $T$'s helpers.
- **The value rows:** `GkWKBValue` gains `amplitude`, `omega` and `piece_index`; `theta_residual` holds $\varphi$;
  `G_WKB` $= A\sin\Theta$. $G$ stores no $d\ln M/dz$ (no consumer reads it).
- **The pieces:** the child table `GkWKBPiece` holds each piece's bounds, anchor, $B$, $\delta$, $c$, $R_a$ and $H_a$,
  written and read with its parent. $G$ has no end samples: the consumer splines across sources, not along $z$.
- `GkSource` carries the three new value fields through its assembly, which refuses an amplitude or $\omega$ that is
  not positive. `extract_GkWKB_data.py`, `extract_GkSource_data.py` and `tools/store_value_diff.py` learned them.

**The consumer** (`ComputeTargets/GkSourcePolicyData.py`): one spline of $\ln A$ in $\log(1+z_s)$, read back
exponentiated, and one `PrimitivePhase` of $\varphi_G$, across the whole WKB region (Q4). `GkSourceFunctions` gains
`break_points`, the declared points inside the WKB region, from the cosmology. The unwrap's agreement check compares
neighbouring values only where both lie on piece 0 (on later pieces $c_j$ is reduced, so $\varphi$ moves by whole
cycles between sources); the rectifier is kept.

**The partition** (`QuadSourceIntegral`): $G$'s declared points are partition edges beside $T_q$'s and $T_r$'s. The
metadata key `T_points` is now `declared_points`.

**$T$'s consumer** (`TkSourceFunctions`) splines $\ln M$ per piece and reads $M$ back exponentiated; nothing else of
$T$ changed.

**What of $\rho$ is gone:** the two modules (Q11), `rho_gauss_order` (attribute, key column, payload), the
`RHO_GAUSS_ORDER` entries of the Gauss-order tests, and the residual-path tests (log §7).

---

## 3. Q4: the end arrangement in $z_s$

Measured before any production change, on all 100 cells, by `rules.md` §1's rule (`out/q4_arrangements_shard*`,
`out/q4_summary.txt`):

| model | arrangement | worst over the band | worst near a point |
|---|---|---|---|
| LambdaCDM | unsplit / pair / side | $3.785\times10^{-14}$ | none (no point) |
| QCD | unsplit | $1.423\times10^{-4}$ | $6.168\times10^{-6}$ |
| QCD | pair | $2.700\times10^{-4}$ | $2.700\times10^{-4}$ |
| QCD | side | $1.423\times10^{-4}$ | $1.537\times10^{-5}$ |

- **The verdict:** unsplit is no larger than side at three significant figures in both models, over the band and
  near a point, so the rule takes it. "Side" reproduces `G_part` bit for bit on Part 4's 12 cells.
- **Per cell** the side samples do better near QCD's discontinuity at $8.64\times10^{11}$: by $\times50$ at $k$ index 37
  ($1.23\times10^{-6}$ against $2.49\times10^{-8}$) and $\times3.5$ at index 40. The rule counts the model's worst, and
  each of these is at least 23 times below the band's worst ([`issues.md`](g-exact-phase/issues.md) item 2).
- **The seeded count:** a declared point lies in the seeded $z_s$ range of 4 of 100 cells up to Part 4's band top, and
  39 of 100 up to the grid's top.

---

## 4. The reproduction

### 4.1 Worst values against the bars

Q1's table is in §1. By location (QCD): the worst seeded reading ($8.09\times10^{-15}$) and the worst pure-WKB one
($3.11\times10^{-13}$) are both above the discontinuity; below every discontinuity the readings are of the same
order. Part 3 had no per-sample production figure to set beside (`Rep` was its own reference); its per-cell records
are carried in each cell's `part3` entry of `out/q123_reproduction_shard*.json`.

Q2, per cell of Part 4 (production against `consumer_d`; both against the tight reference; Part 4's own worst):

| model | $k$ index | Q2 | tight: production | tight: `consumer_d` | Part 4 (as committed) |
|---|---|---|---|---|---|
| LambdaCDM | 0 | $3.4\times10^{-14}$ | $7.105\times10^{-10}$ | $7.105\times10^{-10}$ | $1.121\times10^{-7}$ |
| LambdaCDM | 10 | $3.2\times10^{-14}$ | $7.105\times10^{-10}$ | $7.105\times10^{-10}$ | $1.124\times10^{-7}$ |
| LambdaCDM | 22 | $3.1\times10^{-14}$ | $7.115\times10^{-10}$ | $7.114\times10^{-10}$ | $1.099\times10^{-7}$ |
| LambdaCDM | 30 | $2.9\times10^{-14}$ | $6.969\times10^{-10}$ | $6.969\times10^{-10}$ | $2.648\times10^{-8}$ |
| LambdaCDM | 40 | $2.5\times10^{-14}$ | $7.191\times10^{-10}$ | $7.191\times10^{-10}$ | $1.116\times10^{-7}$ |
| LambdaCDM | 49 | $3.2\times10^{-14}$ | $7.167\times10^{-10}$ | $7.167\times10^{-10}$ | $1.109\times10^{-7}$ |
| QCD | 0 | $3.3\times10^{-13}$ | $2.503\times10^{-9}$ | $2.503\times10^{-9}$ | $9.907\times10^{-8}$ |
| QCD | 10 | $1.1\times10^{-13}$ | $1.093\times10^{-9}$ | $1.093\times10^{-9}$ | $1.088\times10^{-7}$ |
| QCD | 22 | $1.5\times10^{-13}$ | $9.057\times10^{-10}$ | $9.057\times10^{-10}$ | $1.572\times10^{-8}$ |
| QCD | 30 | $1.0\times10^{-13}$ | $8.500\times10^{-10}$ | $8.500\times10^{-10}$ | $1.760\times10^{-8}$ |
| QCD | 40 | $1.2\times10^{-13}$ | $2.316\times10^{-6}$ | $2.316\times10^{-6}$ | $6.548\times10^{-7}$ |
| QCD | 49 | $1.2\times10^{-13}$ | $1.423\times10^{-4}$ | $1.423\times10^{-4}$ | $1.407\times10^{-4}$ |

Every QCD worst lies above the discontinuity. At index 40 the difference from Part 4 is the arrangement (§3); at 49
it is the logarithm against the amplitude, across the ripple.

### 4.2 The re-matches (Q3)

Every re-match of a stored object (seeded and pure WKB), against `Rep`'s own reading of the same re-match:

| $z$ of the point | region | objects | $\tfrac12\Delta H/H$ | $B_j/B_{\rm equiv}-1-\tfrac12\Delta H/H$ | `Rep`'s |
|---|---|---|---|---|---|
| $8.645\times10^{11}$ | $K$ | 225 | $-6.88\times10^{-5}$ | $-2.370\times10^{-9}$ (all) | $-2.370\times10^{-9}$ |
| $1.187\times10^{10}$ | $K$ | 179 | $-2.0\times10^{-12}$ | $[-1.2, 1.0]\times10^{-14}$ | $[-1.2, 1.1]\times10^{-14}$ |
| $1.187\times10^{10}$ | $K_c$ | 25 | $-2.0\times10^{-12}$ | $[-1.2, 1.6]\times10^{-12}$ | the same |
| $4.253\times10^{7}$ | $K_c$ | 50 | $-9.83\times10^{-4}$ | $[-9.83, 9.83]\times10^{-4}$ | the same |

In $K$'s band the figure is prompt 19's ($-2.37\times10^{-9}$, HYBRID-BREAKPOINTS §5.2). Below the junction $\alpha$ itself
changes across the point, so the reading is not prompt 19's quantity; it agrees with `Rep`'s to its printed figures.
$G$ and $G'$ are continuous to $4.7\times10^{-16}$ and $3.1\times10^{-14}$ everywhere.

---

## 5. The controls, and nothing else moved

**Q5** (`out/q5_controls.txt`). Prompt 16's fit, at its 41 points $x = 10$–$1000$, on `ConstWModel` ($G$ sector):

| $w$ | $c_2$, consumer's phase rate | $c_2$, stored $\omega$ | prompt 16's production |
|---|---|---|---|
| 1/3 | $1.8\times10^{-12}$ | $-1.4\times10^{-11}$ | — |
| 2/9 | $1.1\times10^{-10}$ | $-4.1\times10^{-11}$ | 0.05499996 |
| 1/5 | $1.6\times10^{-10}$ | $2.5\times10^{-12}$ | 0.07031245 |
| 1/9 | $-6.2\times10^{-10}$ | $-1.7\times10^{-10}$ | 0.15624992 |

The sources start at $\max(8, x(z_{e2}))$ (the adapter's domain ends at $z_{e2}$: $x = 8.9, 9.3, 11.1$ at the last three
$w$), so at $w = 1/9$ the fit reads 39 of the 41 points; the stored samples start at $x(z_{e3})$ (the producer refuses
samples within three e-folds of re-entry). Both are deviations in the log.

**Q6** (`out/q6_unchanged_{before,after}`, `out/q6_t_consumer_*`, `out/q6_compare.txt`):
- **$T$'s stored values**, QCD $k$ indices 22 and 47 and LambdaCDM 47: 28,578, 34,870 and 30,866 values and 61, 84 and
  15 pieces, every field identical in `float.hex`.
- **$T$'s consumer** against the changed `T_part_d` on all 100 of prompt 22's cells: LambdaCDM $8.8\times10^{-14}$ ($T$),
  $9.1\times10^{-14}$ ($dT/dz$); QCD $8.4\times10^{-13}$, $9.3\times10^{-13}$.
- **Only $M$ moves:** at 31,560 points the phase, $d\ln M/dz$ and $\omega$ are identical; $M$ moved by up to
  $1.18\times10^{-7}$ (LambdaCDM) and $1.67\times10^{-5}$ (QCD, across its ripple).
- **The source grids and the background** are identical in `float.hex`.

---

## 6. The cost, and the amplitude's spline

### 6.1 The cost (Q10)

Eleven $k$ per model, one seeded and four pure-WKB objects each; best of three per object; the two arms run one
straight after the other on the laptop (`out/q10_cost_{today,new}.txt`, `out/q10_summary.txt`). The load average was
about 14 falling to 8 across both arms, from other work on the machine; nothing else of this prompt ran.

| model | objects | today, median (range) | new, median (range) | new/today |
|---|---|---|---|---|
| LambdaCDM | first of a $k$ (seeded, pays the solve) | 0.094 s (0.083–0.098) | 0.097 s (0.088–0.105) | 1.03 |
| LambdaCDM | the rest (pure WKB, cached solve) | 0.045 s (0.035–0.049) | 0.067 s (0.054–0.077) | 1.48 |
| LambdaCDM | `GkSourcePolicyData` build | 0.3 ms | 0.3 ms | 1.00 |
| QCD | first of a $k$ | 0.335 s (0.249–0.377) | 0.418 s (0.327–3.618) | 1.25 |
| QCD | the rest | 0.154 s (0.108–0.186) | 0.194 s (0.138–0.243) | 1.26 |
| QCD | `GkSourcePolicyData` build | 0.3 ms | 0.3 ms | 1.01 |

- **The solve** grows with $k$ on QCD: the first object costs 0.72, 1.49, 2.50 and 3.62 s at $k$ indices 38, 44, 47 and
  49, where today's costs 0.35–0.38 s. It is paid once per $(model, k)$ per worker and serves every source of that $k$.
- **An object served by the cache** costs 1.2–1.6 times today's (per object, paired): the exact phase is read at
  every sample, and each value carries two more columns.

### 6.2 The amplitude's spline (Q12)

**(a) The spline error at mid-interval**, relative to the representation's own amplitude:

| sector | where | before (the amplitude's spline) | after (its logarithm's) | $h^4p^4/384$ |
|---|---|---|---|---|
| $T$ | `ConstWModel`, $w = 1/3, 2/9, 1/5, 1/9$ | $1.19, 0.84, 0.78, 0.57\times10^{-7}$ | $2.3, 1.5, 1.4, 0.93\times10^{-10}$ | $1.17, 0.83, 0.77, 0.57\times10^{-8}$ |
| $G$ | `ConstWModel`, the same $w$ | $1.19, 0.84, 0.78, 0.57\times10^{-7}$ | $9.3\times10^{-15}$; $3.2, 3.3, 3.0\times10^{-11}$ | $1.17, 0.83, 0.77, 0.57\times10^{-8}$ |
| $T$ | LambdaCDM, 50 cells | $1.18\times10^{-7}$ | $2.23\times10^{-10}$ | — |
| $T$ | QCD, 50 cells | $1.386\times10^{-4}$ | $1.364\times10^{-4}$ | — |
| $G$ | LambdaCDM, Part 4's 6 cells | $1.194\times10^{-7}$ | $3.33\times10^{-14}$ | $1.17\times10^{-8}$ |
| $G$ | QCD, Part 4's 6 cells | $1.480\times10^{-4}$ | $1.468\times10^{-4}$ | — |

The amplitude's own worst is in the top end interval, about ten times $h^4p^4/384$; its median equals $h^4p^4/384$
(`out/q12_constw_*`, `out/q12_g_part_*`, `out/q6_t_consumer_*`, `out/q123_summary.txt`). On QCD both splines meet the
ripple above the discontinuity, which neither follows.

**(b) The consumer against the tight reference**, before (as committed) and after:

| sector | model | over the band, before → after | end intervals, before → after |
|---|---|---|---|
| $T$ | LambdaCDM | $1.1694\times10^{-7} \to 1.454\times10^{-9}$ | $1.1694\times10^{-7} \to 1.360\times10^{-9}$ |
| $dT/dz$ | LambdaCDM | $5.936\times10^{-8} \to 1.797\times10^{-9}$ | $5.936\times10^{-8} \to 1.688\times10^{-9}$ |
| $T$ | QCD | $1.4575\times10^{-4} \to 1.3909\times10^{-4}$ | $1.843\times10^{-5} \to 1.812\times10^{-6}$ |
| $dT/dz$ | QCD | $2.3940\times10^{-4} \to 2.3420\times10^{-4}$ | $4.938\times10^{-6} \to 5.300\times10^{-6}$ |
| $G$ | LambdaCDM | $1.1239\times10^{-7} \to 7.191\times10^{-10}$ | $1.124\times10^{-7} \to 7.115\times10^{-10}$ |
| $G$ | QCD | $1.4071\times10^{-4} \to 1.4226\times10^{-4}$ | $2.268\times10^{-5} \to 2.258\times10^{-5}$ |

The "before" figures reproduce prompt 22's ($T$) and Part 4's shards ($G$, 12 of 12 cells bit for bit), the control of
the live recomputation. Where the logarithm is worse: QCD's $G$ over the band, by $1.1\%$, and QCD's $dT/dz$ in the end
intervals, by $7\%$; neither breaks a bar.

**(c) $M$'s spline set LambdaCDM's $T$ figure.** Before, the worst ($1.169\times10^{-7}$) is the amplitude's own spline
error; after, it is $1.454\times10^{-9}$, at the representation's own error against the tight reference
($1.440\times10^{-9}$, unchanged).

---

## 7. What prompt 24 inherits, and what was not acted on

**The rehearsal pair** (design §4) is prompt 24's. It inherits:
- **the classes whose values move:** `GkWKBIntegration` and `GkWKBValue` (the new columns, $\varphi$, the pieces),
  `GkWKBPiece` (new), `GkSource` and `GkSourceValue` (the carried fields), and everything downstream of $G$'s consumer
  (`QuadSource` and its integrals, which now also split at $G$'s points), and `TkWKBIntegration`'s solver label;
- **the label:** `exact-phase-stepping0` for both sectors;
- **the fingerprint:** `FINGERPRINT_FORMAT` 8, with the golden
  `ObjectFactories/tests/data/full_store_fingerprint_handover-23.json`.

**Not acted on:** [`g-exact-phase/issues.md`](g-exact-phase/issues.md), nine items. Among them: prompt 19's harness
cannot run its own `main` at this tree (it calls `cached_phase_residual`); the ripple of re-matched sources in
$z_s$; the `wavenumber` format defect in `GkWKBIntegration.__init__`'s errors.
