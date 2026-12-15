# The transfer function on the exact phase (`handover` prompt 22)

**Prompt:** [`prompts/handover/22-the-transfer-function-on-the-exact-phase.md`](../../prompts/handover/22-the-transfer-function-on-the-exact-phase.md).
**Log:** [`prompts/handover/logs/22-the-transfer-function-on-the-exact-phase.md`](../../prompts/handover/logs/22-the-transfer-function-on-the-exact-phase.md).
**Records:**
- [`t-exact-phase/state/rules.md`](t-exact-phase/state/rules.md): the bars, the samples and the comparison rules,
  written before any script read prompt 19's numbers;
- [`t-exact-phase/scripts/`](t-exact-phase/scripts/);
- [`t-exact-phase/out/`](t-exact-phase/out/);
- [`t-exact-phase/issues.md`](t-exact-phase/issues.md).

**Where and when.** Run on 2026-12-15, in the worktree, on the laptop, from the dispatch SHA `261f53eb0`. No Ray, no
store beyond `StoreFixtures`, no lock. Every output under `out/` names:
- its script's SHA-256, `te_common.py`'s and `rules.md`'s;
- the git SHA, with the tree marked dirty;
- the SHA-256 of each production file it exercises.

"Part 4" is prompt 19's `p4_consumers.py` `T_part`, and "the shards" are its five JSON outputs (100 $T$ cells, 50 per
model). "env" is the envelope $M$, and $\omega$ is the exact phase rate.

**Two decisions made by the user during this prompt** changed what was measured:
- **Option (b), after the Q5 stop.** `TkSourceFunctions` splines $(1+z)\,d\ln M/dz$ in $u = \log(1+z)$, per piece,
  and divides by $1+z$. Before that it splined $d\ln M/dz$ itself, and Q5 fitted $c_2 \approx -6\times10^{-5}$.
- **`consumer_d` changed to match, after the Q2 stop.** `p4_consumers.py`'s $T$ consumer was changed the same way.
  Before that, Q2 $dT$ on QCD read up to $1.12\times10^{-5}$ against a bar of $10^{-9}$.

Both decisions are in the log's deviations. Every number below is from after both changes, unless it says otherwise.

---

## 1. The answers

**Q1. Do production's stored $T$ rows reproduce prompt 19's representation on all 100 cells? Yes. The worst is
$7.6\times10^{-13}$ of the envelope, against a bar of $10^{-9}$.**
([`out/q123_summary.txt`](t-exact-phase/out/q123_summary.txt))

The largest differences from `Rep`, over every stored sample:

| model | $\lvert\Delta T\rvert/{\rm env}$ | $\lvert\Delta T'\rvert/({\rm env}\,\omega)$ |
|---|---|---|
| LambdaCDM | $8.20\times10^{-14}$ | $7.10\times10^{-14}$ |
| QCD | $7.65\times10^{-13}$ | $7.64\times10^{-13}$ |

- **The pieces.** $\lvert B_j/B_j^{\rm Rep} - 1\rvert \le 4.2\times10^{-13}$ and
  $\lvert{\rm wrap}(\delta_j - \delta_j^{\rm Rep})\rvert \le 1.3\times10^{-12}$ rad. Every anchor is identical in
  `float.hex`, and every cell has the same number of pieces as `Rep`: LambdaCDM 1 per cell, QCD 2–4.
- **Against `Rep` exactly as Part 4 builds it** (its float leading phase, at Part 4's own samples), the worst is
  $8.4\times10^{-14}$ on LambdaCDM and $7.7\times10^{-13}$ on QCD.
- **What the differences are made of.** They are the size of $\varphi$'s exact formation against the harness's
  rounding, and are far below the bar.

**Q2. Does production's consumer reproduce Part 4's `consumer_d`? Yes. The worst is $9.2\times10^{-13}$, against a bar
of $10^{-9}$.** Against the tight reference, production hands on $T$ to $1.169\times10^{-7}$ and $dT/dz$ to
$5.94\times10^{-8}$ on LambdaCDM, and $1.457\times10^{-4}$ and $2.394\times10^{-4}$ on QCD.
([`out/q123_summary.txt`](t-exact-phase/out/q123_summary.txt))

The largest differences from `consumer_d`, at every off-node point of the band:

| model | $\lvert\Delta T\rvert/{\rm env}$ | $\lvert\Delta T'\rvert/({\rm env}\,\omega)$ |
|---|---|---|
| LambdaCDM | $1.57\times10^{-13}$ | $1.52\times10^{-13}$ |
| QCD | $8.35\times10^{-13}$ | $9.15\times10^{-13}$ |

Against the tight reference, as Part 4 scores it:

| model | production $T$ | production $dT/dz$ | `consumer_d` $T$ | `consumer_d` $dT/dz$ | Part 4's $T$ | Part 4's $dT/dz$ |
|---|---|---|---|---|---|---|
| LambdaCDM | $1.169\times10^{-7}$ | $5.936\times10^{-8}$ | $1.169\times10^{-7}$ | $5.936\times10^{-8}$ | $1.170\times10^{-7}$ | $6.020\times10^{-8}$ |
| QCD | $1.457\times10^{-4}$ | $2.394\times10^{-4}$ | $1.457\times10^{-4}$ | $2.394\times10^{-4}$ | $1.460\times10^{-4}$ | $2.400\times10^{-4}$ |

**How `consumer_d` was changed, and its control.** `consumer_d` now splines $(1+z)\,d\ln M/dz$, as production does
(§4.3).
- **$T$:** Part 4's per-cell worst is reproduced bit for bit in every cell.
- **$dT/dz$:** it is not, because $T$'s derivative uses $d\ln M/dz$. Now over Part 4 is 0.969–0.989 on LambdaCDM and
  0.948–1.071 on QCD.

**Q3. Is $T$ continuous across every re-match? Yes. Across QCD's 101 re-matches, the largest jump in $T$ is
$3.7\times10^{-16}$ of the envelope, and in $T'$ it is $6.7\times10^{-14}$ of ${\rm env}\,\omega$.**
LambdaCDM declares no point in any cell, so it has no re-match.
([`out/q123_summary.txt`](t-exact-phase/out/q123_summary.txt))
- **At the discontinuity in $K$'s band** ($z = 8.6448\times10^{11}$, 13 re-matches),
  $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H = -2.370\times10^{-9}$ in every one. This is prompt 19's
  $-2.37\times10^{-9} = -(\Delta H/H)^2/8$. Production differs from `Rep` there by at most $6.7\times10^{-16}$.
- **Every other point** gives the same reading as `Rep` to within $8.9\times10^{-16}$ (§4.2).

**Q4. Can the source grid's straddling pair end each piece in place of the side samples? No.** On QCD the pair leaves
three points unrepresented in one cell ($k$ index 37). It is up to 22 times worse in $dT/dz$ where it does represent
them. So the side samples are kept, and `TkWKBPiece` carries the end samples at $u\pm2\sigma$.
([`out/q4_summary.txt`](t-exact-phase/out/q4_summary.txt))

**Q5. Is `[14-the-lg-frequency-in-z-is-off-by-x-minus-2-away-from-radiation]` gone from $T$? Yes.** The fitted
$\lvert c_2\rvert$ is at most $8.9\times10^{-8}$ in `omega` and $4.9\times10^{-9}$ in `dlnM_dz` over the four $w$. The
threshold is $5\times10^{-6}$. Prompt 16's production figure was $0.0550013$ at $w = 2/9$.
([`out/q5_controls.txt`](t-exact-phase/out/q5_controls.txt))

| $w$ | `omega` $c_2$ | `dlnM_dz` $c_2$ | LG `omega` $c_2$ (the before) |
|---|---|---|---|
| 1/3 | $-8.91\times10^{-8}$ | $1.41\times10^{-10}$ | $-5.4\times10^{-10}$ |
| 2/9 | $-6.81\times10^{-8}$ | $3.38\times10^{-9}$ | $0.0550$ |
| 1/5 | $-6.36\times10^{-8}$ | $-4.94\times10^{-9}$ | $0.0703$ |
| 1/9 | $-5.20\times10^{-8}$ | $-7.54\times10^{-10}$ | $0.1563$ |

- **The first `dlnM_dz` reading failed.** With $d\ln M/dz$ itself splined, $c_2$ read $-6.8\times10^{-5}$ at
  $w = 1/5$, over the threshold.
- **Why.** A cubic spline of $d\ln M/dz \sim e^{-u}$ is wrong by $h^4/384 = 7.3\times10^{-10}$ relative at
  mid-interval. At fixed $h$ that error is a constant, which the fit reads as a large $c_2$ against a small $c_4$ and
  $c_6$.
- **What changed.** Option (b) takes out that error. The consumer's largest relative error in `dlnM_dz` at $w = 1/5$
  fell from $7.3\times10^{-10}$ to $7.3\times10^{-12}$.

**Q6. Does anything outside $T$ change? No.** 147,091 of 147,091 recorded $G$ values are identical in `float.hex`
before and after. The 366 `PrimitivePhase` readings on $G$'s use (122 per $(model, k)$) are included in that count.
([`out/q6_g_after.txt`](t-exact-phase/out/q6_g_after.txt), against `q6_g_before.json`, taken at the dispatch SHA)

**Q7. Is every declared point inside a transfer function's oscillatory range a partition edge? Yes.**
- **The test.** `test_quadsource_integral.TestTransferFunctionPointsAreEdges` checks two things: the point is an edge,
  and no phase group spans it. A point outside every oscillatory range is not added.
- **The mutation.** With `edges.append(u)` replaced by `pass` in `build_partition`, the test fails: "a sub-interval
  holds the declared point 6.2166…".

**Q8. Does a failed solve fail the $T$ object loudly, with nothing stored? Yes, for all four refusals.**
- **The test.** `test_tk_wkb_phase.TestRefusals` covers `MAX_DEPTH`, `STRICT_TEST`, `STEP_CAP` and `RADAU_FAILED`. Each
  raises, its note names the store id, $k$ and the sector, and no object is stored.
- **The mutation.** It replaced the solve with a fall-back to `build_exact_phase(refuse=False)`. All four tests fail:
  - `max_depth` and `strict_test`: "KummerSolveError not raised";
  - `step_cap` and `radau_failed`: `KeyError`.

**Q9. Does $T$ survive the store? Yes.**
- **The test.** `test_tk_wkb_phase.TestStoreRoundTrip` writes a `TkWKBIntegration`, pieces included, through the
  factory to a `StoreFixtures` store and reads it back. The `TkSourceFunctions` it builds is identical in `float.hex`.
- **The reproduction.** Its round trip at $k$ index 47 finds:
  - LambdaCDM: 30,871 readings with 0 different (1 piece);
  - QCD: 34,968 readings with 0 different (4 pieces).
- **The key** holds the adapter's six settings (`ep_*`) and not `rho_gauss_order`. A lookup with different settings
  misses.
- **The format.** `FINGERPRINT_FORMAT` goes from 6 to 7, and the golden fingerprint test passes at 7.

**Q10. What does a $T$ object cost now, and what would the sparse stop set cost? About twice today's: a median of
0.211 s on LambdaCDM (today 0.105 s) and 2.04 s on QCD (today 1.16 s). The sparse stop set costs 7–10 times more
again, and changes no stored $T$ by more than $7.3\times10^{-13}$ of the envelope.**
([`out/q10_cost_today.txt`](t-exact-phase/out/q10_cost_today.txt),
[`out/q10_cost_new.txt`](t-exact-phase/out/q10_cost_new.txt))

---

## 2. What production now does

**The task** (`ComputeTargets/TkWKBIntegration.py`, `Tk_WKB_payload`):
- It takes the exact phase from `cached_exact_phase(model, k, "Tk", z_sample)`. It no longer calls
  `WKB_phase_function` or `cached_phase_residual`. The friction $F$ is still read from the background's `friction_F`
  table, as before.
- **Piece 0** is matched to $(T_{\rm init}, T'_{\rm init})$ at $z_{\rm init}$, with production's matching formula and
  the exact $\omega$ and $d\ln\omega/dz$.
- **Every declared point** $u$ in the sampled range below the anchor starts a new piece. That piece is re-matched to
  the piece above's $T$ and $T'$ at $u$. The amplitude carries $\sqrt H$, so without the re-match it would jump by
  $\tfrac12\Delta H/H$. The re-match takes the jump out, leaving $-2.37\times10^{-9}$ at QCD's discontinuity (Q3).
- The points come from the cosmology's declaration, through the adapter. None is a literal.

**The representation.** On piece $j$:

$$T = B_j\sqrt{H_{a_j}/H}\,\omega^{-1/2}e^{F}\sin\Theta_j, \qquad \Theta_j = -[k\,x.{\rm delta}(z_{a_j}, z) + R_{a_j} - R(z)] + \delta_j.$$

- **The stored phase.** The stored $\varphi = c_j + \delta_j - R_{a_j} + R$ is formed from small terms.
  $c_j = k\,x.{\rm delta}(z_{\rm init}, z_{a_j})$ is reduced modulo $2\pi$ exactly (`exact_leading_phase`,
  `reduce_exactly_mod_2pi`).
- **Why exactly.** `TestPhiIsExact` finds $\Theta_j$ rebuilt from $\varphi$ within 1.00 ulp($2\pi$) of the exact
  value. Under the mutation that forms $\varphi$ as a float difference, it reads 81 ulp($2\pi$) on three pieces and 154
  on one.

**The columns, the pieces and the key** (`ObjectFactories/TkWKBIntegration.py`):
- **The key.** `rho_gauss_order` leaves it, and the adapter's settings take its place, read at call time.
- **The value rows.** `TkWKBValue` gains `M`, `dlnM_dz`, `omega` and `piece_index`, and `theta_residual` now holds
  $\varphi$.
- **The pieces.** The child table `TkWKBPiece`, sharded on $k$ and dropped with the `tk-wkb` group, holds one row per
  piece. Its columns are:
  - the bounds, the anchor, $B$, $\delta$, $c$, $R_a$ and $H_a$;
  - the end samples at $u\mp2\sigma$ ($t$, $M$, $d\ln M/dz$, $\varphi$, $\omega$), NULL where the piece does not end
    at a point.
- **Writes and reads.** The pieces are written and read with their parent, in its transaction.
- **Consumers of the stored rows.** `extract_TkWKB_data.py` and `tools/store_value_diff.py` learned the new columns
  and the ordinal `piece_index`.

**The consumer** (`ComputeTargets/TkSourceFunctions.py`):
- **The splines.** $\varphi$, $M$ and $(1+z)\,d\ln M/dz$ are splined in $u$ once per piece, split at every declared
  point. Each piece runs to its point through its end samples.
- **The values.** $\omega = \sqrt A + \varphi'/(1+z)$ and $d\ln M/dz = [\text{spline}]/(1+z)$.
- **The phase.** It is a `SegmentedPrimitivePhase` (`ComputeTargets/primitive_phase.py`). A one-segment phase is
  today's `PrimitivePhase` in `float.hex`. A read at a point needs a side, and a read between segments is refused.

**The partition** (`QuadSourceIntegral.build_partition`). Every declared point of $T_q$ or $T_r$ inside its
oscillatory range is a partition edge, because the composed phase jumps there. $G$'s points are prompt 23's.

**What of the $\rho$ path is gone:**
- `WKB_phase_function` refuses the `Tk` sector;
- $T$'s use of `cached_phase_residual`;
- the `Tk` subtests built on it (§7 of the log lists every one).

**What stays for prompt 23:**
- `phase_residual.py`, `cached_phase_residual` and `WKB_phase_function`'s `Gk` path, which $G$ still uses;
- `phase_residual_integrand`, which `main.py`'s source-grid spacing uses for both sectors and which must outlive
  `phase_residual.py` ([`issues.md`](t-exact-phase/issues.md) §6);
- the solver label `PHASE_SOLVER_LABEL`, which $T$ still records.

---

## 3. Q4: the end samples

([`out/q4_summary.txt`](t-exact-phase/out/q4_summary.txt), measured on Part 4's own harness before any production file
changed; `rules.md` §1)

- **The control.** The "side" arrangement's per-cell worst $T$ equals the shard's in 100 of 100 cells. Its $dT/dz$
  does not, by construction, since `consumer_d` splines $(1+z)\,d\ln M/dz$ (now/Part 4 0.948–1.071).
- **When.** The verdict was first measured before any production file changed, with `consumer_d` as Part 4 ran it,
  and decided the piece table. The outputs here are the orchestrator's re-run at the final tree, so that they name
  the committed scripts; the verdict, and the pair's figures, did not change.

The worst consumer error per model:

| model | quantity | side samples | straddling pair | pair no larger at 3 s.f.? |
|---|---|---|---|---|
| LambdaCDM | $T$ | $1.169\times10^{-7}$ | $1.169\times10^{-7}$ | yes |
| LambdaCDM | $dT/dz$ | $5.936\times10^{-8}$ | $5.936\times10^{-8}$ | yes |
| QCD | $T$ | $1.457\times10^{-4}$ | $\infty$ | no |
| QCD | $dT/dz$ | $2.394\times10^{-4}$ | $\infty$ | no |

- **Where the pair fails.**
  - **LambdaCDM** has no side samples in any cell.
  - **On QCD** the pair leaves 3 points with no piece at $k$ index 37, the "$\infty$".
  - **Elsewhere on QCD** it is up to 22 times worse in $dT/dz$ ($k$ index 41: $5.73\times10^{-5}$ against
    $2.60\times10^{-6}$). That is always in the interval holding the discontinuity at $z = 8.64\times10^{11}$.
- **Verdict** (`rules.md` §1): the side samples are kept, and the piece table carries the end samples.

---

## 4. The reproduction

### 4.1 Worst values against the bars

([`out/q123_summary.txt`](t-exact-phase/out/q123_summary.txt); per cell in `out/q123_reproduction_shard{0..4}of5.txt`.)
All 100 cells; bars from `rules.md` §2. "Part 4's" is Part 4's own option-(d) worst for the same cell, from the
shards.

| reading | LambdaCDM | where | QCD | where | bar |
|---|---|---|---|---|---|
| Q1 $T$ | $8.20\times10^{-14}$ | $k$ 19, $z = 2.25\times10^{10}$, above a discontinuity; Part 4's $1.14\times10^{-7}$ | $7.65\times10^{-13}$ | $k$ 5, $z = 2.21\times10^{8}$, above; Part 4's $1.21\times10^{-7}$ | $10^{-9}$ |
| Q1 $T'$ | $7.10\times10^{-14}$ | $k$ 18 | $7.64\times10^{-13}$ | $k$ 5 | $10^{-9}$ |
| Q2 $T$ | $1.57\times10^{-13}$ | $k$ 9, above | $8.35\times10^{-13}$ | $k$ 5, above | $10^{-9}$ |
| Q2 $T'$ | $1.52\times10^{-13}$ | $k$ 46, above | $9.15\times10^{-13}$ | $k$ 5, above | $10^{-9}$ |

**Before option (b)** (`p22b/q123_summary.before_b.txt` in the log's scratch), Q2 $dT$ was $1.521\times10^{-13}$ on
LambdaCDM and $9.148\times10^{-13}$ on QCD. Between (b) and the change to `consumer_d` it was $9.4\times10^{-10}$ and
$1.12\times10^{-5}$: the stop.

**Against the tight reference, production before and after (b):**

| model | $dT/dz$ before | $dT/dz$ after | $T$ (unchanged) |
|---|---|---|---|
| LambdaCDM | $6.018\times10^{-8}$ | $5.936\times10^{-8}$ | $1.169\times10^{-7}$ |
| QCD | $2.403\times10^{-4}$ | $2.394\times10^{-4}$ | $1.457\times10^{-4}$ |

By location (Part 4's figures, `out/q4_summary.txt`), QCD's worst lies above the discontinuity: it is
`[19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines]`. Below every discontinuity of
`p5_readings.py`'s set, QCD's $T$ is $1.48\times10^{-7}$.

### 4.2 The re-matches (Q3)

QCD, 101 re-matches over 50 cells; production against `Rep`, which forms `B_equiv` and `H_jump_half`:

| point $z$ | solved by | re-matches | $B_j/B_{\rm equiv} - 1 - \tfrac12\Delta H/H$ | $\tfrac12\Delta H/H$ | production − `Rep` |
|---|---|---|---|---|---|
| $8.6448\times10^{11}$ | $K$ | 13 | $-2.370\times10^{-9}$ (every one) | $-6.88\times10^{-5}$ | $\le 6.7\times10^{-16}$ |
| $1.1872\times10^{10}$ | $K$ | 14 | $-1.1\times10^{-14}$ to $2.0\times10^{-14}$ | $-2.0\times10^{-12}$ | $\le 4.4\times10^{-16}$ |
| $1.1872\times10^{10}$ | $K_c$ | 24 | $-3.5\times10^{-8}$ to $4.3\times10^{-8}$ | $-2.0\times10^{-12}$ | $\le 8.9\times10^{-16}$ |
| $4.2534\times10^{7}$ | $K_c$ | 50 | $-9.7\times10^{-4}$ to $9.8\times10^{-4}$ | $-9.83\times10^{-4}$ | $\le 5.6\times10^{-16}$ |

- **Where $K_c$ solves**, $\alpha$ itself changes across the point ($\lvert\Delta\alpha/\alpha\rvert$ up to
  $2.0\times10^{-3}$ at $z = 4.25\times10^7$). So $B_{\rm equiv}$, which assumes $\alpha$ continuous, is not the
  comparison prompt 19 made. Prompt 19 made it only at discontinuities in $K$'s band.
- **Production agrees with `Rep` in every case**, to $8.9\times10^{-16}$.
- **The continuity of $T$ and $T'$ across each re-match** is Q3's headline.

### 4.3 The harness change

`consumer_d` in `docs/handover/hybrid-breakpoints/scripts/p4_consumers.py` (`T_part`) now splines
$(1+z)\,d\ln M/dz$ and divides by $1+z$, by the user's decision after the Q2 stop. `te_common.T_part_d`, its
line-for-line copy, was changed the same way.

**What was not changed:**
- $G$'s `consumer_d` in `G_part`;
- Part 4's committed outputs, which name the earlier `p4_consumers.py` (SHA-256 `defd6bef…`) and were not re-run.

**Why production was more accurate before the change.** Production's consumer was then closer to the tight reference
than `consumer_d` was:
- **$dT$ per cell:** no larger in 50 of 50 LambdaCDM cells and 35 of 50 QCD cells;
- **per $\omega$, against the exact $d\ln M/dz$:** QCD $k$ index 49 (the ripple) $2.07\times10^{-4}$ against
  $2.17\times10^{-4}$.

**Where (b) is worse.** In the top end interval at QCD $k$ index 23, (b) is $1.95\times10^{-9}$ against
$2.0\times10^{-10}$ per $\omega$ ([`issues.md`](t-exact-phase/issues.md) §2).

---

## 5. The controls and $G$

**Q5** is in §1. The stored exact columns fit at $\lvert c_2\rvert \le 7.7\times10^{-10}$ at every $w$, beside the
consumer, not barred. The LG closed forms fit $c_2 = (1-m^2)/(8m^2)$ to four figures: $0.0550$ at $2/9$, $0.0703$ at
$1/5$, $0.156$ at $1/9$.

**The amplitude's spline error.** It was measured because Q5 found the same class of error in $d\ln M/dz$
([`out/m_spline_error.txt`](t-exact-phase/out/m_spline_error.txt)).

At the log-midpoints of the stored samples, $M$'s cubic spline is wrong by:

| case | median | worst | worst outside each piece's end intervals | a spline of $\ln M$ instead |
|---|---|---|---|---|
| stand-ins | $h^4p^4/384$ exactly: $1.171\times10^{-8}$ at $w = 1/3$ to $5.65\times10^{-9}$ at $1/9$ | $1.19\times10^{-7}$ | $4.8\times10^{-8}$ | worst $2.3\times10^{-10}$ |
| LambdaCDM $k$ index 47 | $1.135\times10^{-8}$ | $1.167\times10^{-7}$ | $4.8\times10^{-8}$ | $2.2\times10^{-10}$ |

- **Where the worst lies.** It is an end interval. LambdaCDM's worst production $T$ error against the tight reference
  is $1.169\times10^{-7}$, which is likely this.
- **QCD.** The ripple ($3.4\times10^{-5}$) dominates, and a spline of $\ln M$ does not change it.
- **Not acted on** ([`issues.md`](t-exact-phase/issues.md) §1).

**Q6** is in §1. The sample is `rules.md` §5's:
- QCD $k$ index 22 (C1) and 47 (C2), and LambdaCDM $k$ index 47;
- at each, a pure-WKB and a seeded `GkWKBIntegration`, and `GkSourcePolicyData._build_phase` on 16 pure-WKB sources;
- 147,091 recorded values in all, 0 differ;
- the comparison was made twice, by the prompt agent and again by the orchestrator, each time with a fresh "before"
  at the dispatch SHA: 0 differences both times.

---

## 6. The cost

Eleven cells per model ($k$ indices 0, 5, 11, 16, 22, 27, 33, 38, 44, 47, 49; `rules.md` §6), best of three, wall
seconds per object: compute and `store()` (fake Ray), then `TkSourceFunctions`.
- **Today** ran on a checkout of the dispatch SHA, with this prompt's final scripts copied in.
- **New and sparse** ran at the final tree, straight after, alone on the laptop.
- Both arms are the orchestrator's re-run, one after the other under the same load (log, "Orchestrator review").
  The prompt agent's earlier runs, in two sessions, read today 0.087 s / 0.965 s and new 0.228 s / 1.710 s.

| model | today: compute+store / functions / total (median, range) | new: compute+store / functions / total | new/today, per cell |
|---|---|---|---|
| LambdaCDM | 0.090 / 0.014 / **0.105** (0.083–0.122) | 0.195 / 0.015 / **0.211** (0.204–0.252) | median 1.95 (1.76–2.93) |
| QCD | 0.941 / 0.264 / **1.164** (0.733–1.544) | 1.743 / 0.242 / **2.041** (1.052–7.315) | median 1.61 (1.40–5.05) |

- **Where the cost goes.** The new cost is in compute (the solve). `TkSourceFunctions` costs about what it did.
- **QCD's high-$k$ cells cost most:** 3.9 s, 5.9 s and 7.3 s at $k$ indices 44, 47 and 49, where today took about
  1.5 s. Their $K$ band crosses the discontinuity at $z = 8.64\times10^{11}$.
- **Sum over the 11 cells:** today 1.1 s and 12.6 s; new 2.4 s and 31.0 s.

**The sparse stop set** ($t_j$, $t_{\rm top}$ and the side stops only; 2–6 stops against 132–245; script only):

| model | sparse total, median (range) | sparse/new per cell | largest change in a stored $T$ over env |
|---|---|---|---|
| LambdaCDM | 1.41 s (1.27–1.90) | median 6.7 (5.0–9.3) | $4.6\times10^{-14}$ |
| QCD | 17.7 s (9.1–482) | median 10.3 (7.6–65.8) | $7.3\times10^{-13}$ |

- **Its solve is cheap:** a median of 0.06 s on LambdaCDM and 0.75 s on QCD.
- **Its reads are not.** Every stored sample in $K$'s band is then read by a short integration from the nearest stop,
  rather than being a stop itself (prompt §0.1 item 3).
- **QCD is worst** at $k$ indices 22, 44, 47 and 49: 96 s, 109 s, 263 s and 482 s.
- **So for $T$, the sparse set costs much more than it saves.** Its values agree with the fixed set's to
  $7.3\times10^{-13}$, so the choice is cost only. Production keeps the fixed stop set. Whether that answers
  `[21-the-fixed-stop-set-makes-the-exact-phase-cost-four-times-the-residual-table]` for $T$ is the user's
  decision.

**`test_quadsource_integral`'s slowdown** (447 s → 1142 s in the first agent's runs) **is not reproduced.**
- **Run side by side** under the same load, the module takes 1272 s at the dispatch tree and 1170 s now.
- **One test is slower:** `TestHandOverSeam.test_g_production_seam_…`, 6.2 s → 37.8 s. Its fixtures now compute
  three more columns per sample, and the consumer splines them. That split was not measured.
- **Nothing in it measures Levin's extra work** above a declared point. Its fixtures declare none.
- Details are in [`issues.md`](t-exact-phase/issues.md) §4.

---

## 7. What prompt 23 inherits, and what was found

**Code it can reuse:**
- **`SegmentedPrimitivePhase`** (`primitive_phase.py`), already sector-neutral.
- **The piece-table pattern:** a child table written and read with its parent in one transaction, its end-sample
  columns, `VALUE_ORDINAL_COLUMNS` for `store_value_diff`, and the format-7 fingerprint test that names the classes
  the change moves.
- **The partition code** in `build_partition`, which reads each factor's `break_points`. $G$'s factors need to
  supply theirs.
- **The helpers:** `exact_leading_phase` and `reduce_exactly_mod_2pi` for $c_j$; `_match` and `_converted` for a
  re-match; and the stand-ins in `ComputeTargets/tests/tk_exact_phase_standin.py` (`JumpModel` with a tight split
  reference, and `run_T` through a fake Ray).
- **A question for $G$.** If $G$'s consumer splines $d\ln M/dz$ itself, it has the error option (b) took out of
  $T$'s.

**Found and not acted on** ([`issues.md`](t-exact-phase/issues.md)):
1. $M$'s cubic spline is wrong by $h^4p^4/384$, up to $1.2\times10^{-7}$ in end intervals, and probably sets
   LambdaCDM's $T$ error. A spline of $\ln M$ would be about $2\times10^{-10}$.
2. Option (b) is worse than the earlier spline in a top end interval: $1.95\times10^{-9}$ against $2.0\times10^{-10}$
   per $\omega$.
3. The adapter's cache is keyed by store id. Two models given one id in a script share a solve; this prompt's own
   round trip did, until fixed.
4. The cost of `test_quadsource_integral`. The 447 s → 1142 s slowdown was load; side by side it is 1272 s → 1170 s.
   One test is 6.2 s → 37.8 s: its fixtures now build the consumer's new columns.
5. `phase_residual_integrand` must outlive `phase_residual.py`.
6. `Tk_WKB_payload`'s records-only `phase=` keyword: removed in the orchestrator's review.
