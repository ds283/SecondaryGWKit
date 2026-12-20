# The $T$ hand-over depth after the repair

**Written:** 2026-12-20, from the records of four registered runs (§6). All four ran on the laptop
(`mps026088`; Python 3.13.16), in the worktree `SecondaryGWKit-handover-28` on the branch
`handover-28-depth`, at the dispatch SHA `f88fc000d`. Offline: no Ray, no datastore, no lock.
**Campaign:** [`prompts/handover`](../../prompts/handover/README.md); board items **E1** and **E2**'s
measurement; prompt [28](../../prompts/handover/28-the-t-hand-over-depth-after-the-repair.md).
**Records:** [`t-stop-depth/`](t-stop-depth/):
- `scripts/`, byte-identical to the scripts that ran ([`out/script_hashes.md`](t-stop-depth/out/script_hashes.md));
- `out/`, holding the tables, `state/` (`terms.md`, the checks, the projections and the Gate) and
  the four runs' manifests, status, logs and checkpoints, and the `cells/` of the three runs that
  have one;
- [`issues.md`](t-stop-depth/issues.md).

The tables this record quotes are
[`out/tables_partA.md`](t-stop-depth/out/tables_partA.md) (A.0–A.8) and
[`out/tables_partB.md`](t-stop-depth/out/tables_partB.md) (B.1–B.11). Both are the output of
`d28_tables.py`, which reads the run directories. The references' table is
[`out/refs.md`](t-stop-depth/out/refs.md), the output of `refs_d28_score.py`.
**Production behaviour stood in for:** one, the exit-time object of prompt 28 §0.1. On the user's
decision of 2026-12-18 its `z_exit_subh_e3` is $\max(z_{e3}, z_{\rm init})$; Part B swaps the
stand-in's `Exit` in-process to give the fixture the same object. Nothing else was stood in for.

Stops are numbered by $x_T = k\,c_s\tau$ from the shallowest. Each $k$ has nine extrema of
production's numerical $T$ between $z_{e2}$ and $z_{e4}$. The odd ones are minima, which today's
search cannot return; the even ones are maxima. Today's stop is the maximum #4. Errors are
fractions of the local envelope that `terms.md` §A.2 defines: $f$'s for (a), $T$'s or
$(1+z)T'$'s for (b), and $M$ or $M\omega$ for (c).

---

## The answers

**Q1. The stops.**
- **Per $k$:** nine extrema on both models, four of them maxima.
- **The maxima:**
  - LambdaCDM: $x_T$ = 9.10, 15.51, 21.85 and 28.17;
  - QCD: 9.10–9.31, 15.52–15.73, 21.85–22.07 and 28.17–28.39.
- **The minima,** "not reachable by today's search": $x_T$ = 5.76–5.98, 12.32–12.54, 18.69–18.91,
  25.01–25.23 and 31.32–31.54.
- **Today's search reaches** the maxima only.
- **Margin below $z_{e2}$,** in e-folds and in radians of $k\,c_s\tau$ (table A.1):

  | stop | kind | e-folds | radians |
  |---|---|---|---|
  | #1 | minimum | 0.30–0.33 | 1.49–1.67 |
  | #2 | maximum | 0.75–0.78 | 4.82–5.00 |
  | #4 (today's) | maximum | 1.28–1.30 | 11.24–11.42 |
  | #9 | minimum | 1.97–2.00 | 27.05–27.23 |

- **QCD's declared points between a stop and $z_{e6}$:** at most one per $(k, \text{stop})$:
  - $z = 1.1872\times10^{10}$:
    - above the junction at $k = 2.67\times10^5$–$5.94\times10^6$ for #1, narrowing to
      $1.37\times10^6$–$5.94\times10^6$ for #9;
    - below it at $7.00$–$8.24\times10^6$, at every stop;
  - the discontinuity $z = 8.6448\times10^{11}$, above the junction, at $k \ge 1.87\times10^7$ for
    #1, narrowing to $k \ge 9.56\times10^7$ for #9;
  - QCD's $T_{\rm LO}$ point ($4.25\times10^7$) is never in that range.
- **Today's stop** is #4 at every $(\text{model}, k)$. It equals `numeric_T_stop` bit for bit at
  100 of 100. It equals prompt 17's json at 100 of 100, and its table to the printed figures at 100
  of 100 (table A.0).

**Q2. $f$ on the grid that ships.**

Worst error per envelope (table A.2):

| stop | LambdaCDM | QCD |
|---|---|---|
| #1 ($x_T$ 5.76) | $1.25$–$2.57\times10^{-6}$ | $1.37\times10^{-6}$–$7.20\times10^{-5}$ |
| #2 (9.10) | $1.59$–$2.68\times10^{-5}$ | $3.80\times10^{-6}$–$7.20\times10^{-5}$ |
| today's #4 (15.51) | $2.27$–$3.47\times10^{-4}$ | $1.56\times10^{-5}$–$4.38\times10^{-4}$ |
| #8 (28.17) | $3.47$–$8.53\times10^{-3}$ | $1.74\times10^{-4}$–$7.62\times10^{-3}$ |
| #9 (31.32) | $6.27\times10^{-3}$–$1.37\times10^{-2}$ | $3.32\times10^{-4}$–$1.29\times10^{-2}$ |

- **Over the last e-fold:** the same as over the region at every LambdaCDM stop. On QCD it is the
  same from #4 down; at #1–#3 it is $1.9\times10^{-7}$–$1.3\times10^{-4}$.
- **Radians of $f$'s phase per grid interval at the switch node** ($2\Delta x_T$; table A.7):
  0.13–0.27 at #1, 0.21–0.42 at #2, 0.36–0.72 today and 1.43–1.46 at #9 on LambdaCDM. QCD's
  ranges reach lower (0.053 at #1), and have the same upper ends.
- **Scaling, LambdaCDM's worst between the maxima #2 and #8:** a factor of 318 for a factor of
  3.10 in $x_T$, i.e. $x_T^{5.1}$. The $x_T^4$ of `terms.md` would give 92.
- **The reference's own error** is $3$–$38\times10^{-12}$ (LambdaCDM) and
  $0.7$–$5.3\times10^{-9}$ (QCD).

**Q3. $T_{\rm num}$.** Table A.2.
- **The solver's own error**, production against tight, from the top to the switch node, does not
  depend on the stop:
  - $T$: $1.7\times10^{-10}$–$5.4\times10^{-9}$ (LambdaCDM), $1.2\times10^{-9}$–$1.6\times10^{-8}$ (QCD);
  - $(1+z)T'$: $1.3\times10^{-9}$–$5.0\times10^{-8}$ (LambdaCDM), $7.3\times10^{-9}$–$8.7\times10^{-8}$ (QCD).
- **The consumer's spline** between nodes grows with the stop's depth:

  | stop | model | $T$ | $(1+z)T'$ |
  |---|---|---|---|
  | #1 | LambdaCDM | $2.9$–$9.0\times10^{-7}$ | $5.0$–$7.3\times10^{-7}$ |
  | #1 | QCD | $1.7\times10^{-8}$–$8.8\times10^{-7}$ | $7.6\times10^{-8}$–$1.1\times10^{-5}$ |
  | #2 | LambdaCDM | $3.3$–$5.5\times10^{-6}$ | $3.2$–$4.4\times10^{-6}$ |
  | today's #4 | LambdaCDM | $2.0$–$4.8\times10^{-5}$ | $3.1$–$4.2\times10^{-5}$ |
  | today's #4 | QCD | $2.7\times10^{-6}$–$6.7\times10^{-5}$ | $2.2\times10^{-6}$–$4.5\times10^{-5}$ |
  | #9 | LambdaCDM | $5.1$–$9.7\times10^{-4}$ | $6.3$–$8.4\times10^{-4}$ |
  | #9 | QCD | $5.4\times10^{-5}$–$1.1\times10^{-3}$ | $3.8\times10^{-5}$–$9.9\times10^{-4}$ |

- **Radians of $T$ per interval at the switch node:** 0.066–0.134 at #1, 0.104–0.212 at #2,
  0.178–0.361 today and 0.713–0.730 at #9 (LambdaCDM).
- **The reference's own error** is $\le 2.1\times10^{-11}$ (LambdaCDM) and $\le 2.3\times10^{-9}$ (QCD).

**Q4. The exact representation at each stop.** Tables A.3, A.5, A.5b and A.6.
- **The bar:**
  - **LambdaCDM** holds prompt 18's bar in $T$ and in $dT/dz$ at all 9 stops and all 50 $k$. (c) is
    $\le 1.8\times10^{-9}$ in $T$ and $\le 7.2\times10^{-9}$ in $dT/dz$.
  - **QCD** fails it at eight $k$ at every stop: $k = 9.56\times10^7$–$3\times10^8$, the same as at
    today's stop. Prompt 23's Q12 figure is $1.391\times10^{-4}$, R1's ripple above the
    discontinuity.
  - **QCD beyond those eight,** $k$ failing per stop, in $T$ or $dT/dz$: #1 5, #2 7, #3 4, #4 3,
    #5 3, #6 2, #7 2, #8 1, #9 0. All are at $k = 2.59\times10^7$–$8.12\times10^7$, except one, at
    #2: $k = 3.70\times10^5$ (I1).
- **$K$'s own error at the stop** ($|\alpha_{\rm tight}/\alpha - 1|$ against $K$ re-solved at
  $10^{-13}$): $\le 1.3\times10^{-13}$ (LambdaCDM), $\le 6.7\times10^{-13}$ (QCD). Its error in $R$
  from the stop to $z_{e6}$ is $\le 7.3\times10^{-13}$ rad.
- **$K$'s $2\theta$ admixture** (self-fit over at least 4 cycles and 33 points):
  - LambdaCDM: $\le 1.3\times10^{-13}$ at every stop, beside $\max(\delta_j, B) = 1.0\times10^{-10}$;
  - QCD: no figure at 20 of 50 $k$ at #1, falling to 7 of 50 at #9, where the stretch above the
    floor is under 4 cycles;
  - QCD elsewhere, $\le 3\times10^{-10}$, except $1$–$5\times10^{-7}$ at
    $k = 1.37$–$5.94\times10^6$ and $6$–$8\times10^{-4}$ at $k \ge 9.56\times10^7$. Those are the
    same at every stop of a $k$ and do not agree with (c) there (I4).
- **The match:** $T$ and $T'$ continuous at the stop to $\le 9.2\times10^{-16}$ of the amplitude,
  the matching's arithmetic. Piece 0's $(B, \delta)$ is recorded per stop ($B$ from
  $8.2\times10^{-9}$ to $3.2\times10^{-6}$, $\delta$ from $-1.51$ to $1.81$ rad). The exact phase's
  own $\delta_j$ is $\le 1.7\times10^{-10}$, and its $B$ is $1.0\times10^{-10}$.
- **The Liouville–Green diagnostic** `WKB_violation_efolds_subh` fires at no stop on either model.
  $\omega^2 < 0$ at $z_{\rm init}$ at none.
- **On QCD, a declared point newly inside the WKB band:**
  - **where:** $1.1872\times10^{10}$ at $k = 2.67$–$6.03\times10^5$, and the discontinuity at
    $k = 1.87$–$3.59\times10^7$. That is 11 $k$ at #1, 7 at #2 and 3 at #3; none from #4 down,
    since those are already inside at today's stop;
  - **the consumer on the interval holding it:** $\le 5.9\times10^{-9}$ in $T$ and
    $\le 4.1\times10^{-8}$ in $dT/dz$;
  - **above it,** R1's ripple: $\le 7.8\times10^{-8}$ in $T$;
  - **the one exception** is $k = 3.70\times10^5$ at #2, where the point is in the first interval
    below the stop: $2.51\times10^{-6}$ in $dT/dz$, 10 times the bar (I1).

**Q5. $D$ against depth.** Tables B.1–B.3.
- **Where $|D|$ is least:** at the shallowest depth measured, $N = 2.25$ ($x_T$ = 5.48 at $b = 0$,
  5.37 at $b = 0.2$), at **20 of 32** $(b, \text{shape}, \text{rung})$:

  | $(b, \text{shape})$ | $N = 2.25$ least at | elsewhere |
  |---|---|---|
  | $b = 0$, `together` | 5 of 6 | 2.75 at 980 |
  | $b = 0$, `T-first` | 3 of 5 | 2.75 and 3.0 |
  | $b = 0$, `q-smooth` | 1 of 5 | 2.5 (2) and 2.75 (2) |
  | $b = 0.2$, `together` | 6 of 6 | — |
  | $b = 0.2$, `T-first` | 5 of 5 | — |
  | $b = 0.2$, `q-smooth` | 0 of 5 | 2.5 (3), 2.75 and 3.25 |

- **Median $|D|$ over the 16 rungs** (largest in brackets):

  | $b$ | $N = 3.5$ (fixture today) | $N = 2.25$ |
  |---|---|---|
  | 0 | $7.97\times10^{-5}$ ($3.51\times10^{-3}$) | $7.77\times10^{-7}$ ($6.82\times10^{-6}$) |
  | 0.2 | $1.40\times10^{-5}$ ($7.77\times10^{-5}$) | $3.13\times10^{-7}$ ($3.78\times10^{-6}$) |

- **The bounding term** at every depth is `f` or `Tnum`, never `Tphase`, `Tamp` or `G` (table B.3).
  Over the 16 $(\text{shape}, \text{rung})$:
  - at $b = 0$, `f` bounds 6–11 and `Tnum` 5–10;
  - at $b = 0.2$, `f` bounds 11 of 16 from $N = 2.25$ to 3.25, then 6, 7 and 1 at 3.5, 3.75 and 4.0.
- **Additivity** holds at all 64 full rungs, by prompt 25's rule. The interactions are
  $\le 3.4\times10^{-11}$ in $N$ (table B.5).

**Q6. What limits the shallow end.**
- **`Tphase` and `Tamp` stay below prompt 25's levels** at every depth and both $b$. Of 640
  verdicts, 633 are *below*, 0 *above* and 7 *undecided* (table B.4).
  - The worst are $5.79\times10^{-9}$ of $S_N$ for `Tphase` ($L_{\rm phase} = 1.5\times10^{-7}$) and
    $2.02\times10^{-10}$ for `Tamp` ($L_{\rm amp} = 1.7\times10^{-8}$).
  - The 7 *undecided* are all remove-one terms. Each is at most $2.6\times10^{-11}$ of $S_N$, and
    each has a declared error over $L\cdot S_N$.
- **Terms other than `f` and `Tnum` that grow shallower** (table B.11):
  - `Tphase`'s largest grows by 20 ($b = 0$: $2.9\times10^{-10} \to 5.8\times10^{-9}$ of $S_N$) and
    by 80 ($b = 0.2$: $4.9\times10^{-11} \to 3.9\times10^{-9}$), from $N = 3.5$ to 2.25. That is
    0.039 of $L_{\rm phase}$ at most;
  - `Tamp`'s largest grows by 2.5 and 16, to 0.012 of $L_{\rm amp}$ at most;
  - `G` does not move ($\le 2.6\times10^{-9}$ of $S_N$ at every depth).
- **What stops $D$ going shallower:** $D$ falls to the shallowest depth measured at 20 of 32. Below
  that, what stops it is **the margin below $z_{e2}$**:
  - #2 is the shallowest maximum below $z_{e2}$ at every $k$ on both models. The maximum before it
    has $x_T \approx 2.7$, about 1.55 e-folds inside, which is above $z_{e2}$;
  - #1, a minimum, is the shallowest extremum below $z_{e2}$, 0.30–0.33 e-folds (1.49–1.67 rad)
    inside it.

  Of the other candidates:
  - $K$'s own error ($\le 6.7\times10^{-13}$) and the match ($\le 9.2\times10^{-16}$) do not grow
    shallower;
  - the Liouville–Green diagnostic never fires;
  - on QCD, the declared points newly in the band cost one $(k, \text{stop})$ the bar (I1);
  - the bar's failures beyond the eight common $k$ number 5 at #1, 7 at #2 and 3 today
    (Q4, table A.5b).

**Q7. The controls and the references.**
- **Part B at today's fixture depth reproduces prompt 25's cells:** at $N = 3.5$, $b = 0$, E′ and R
  equal prompt 25's checkpoint bit for bit in `total`, `total_abserr`, `numeric_quad` and
  `WKB_Levin`, at all 16 rungs (table B.8).
- **The oracles:**
  - **$b = 0$:** KT eq. (22) certifies E at all 16 rungs: $|N_E + K| \le 1.8\times10^{-13}$, within
    E's declared error ($1.1\times10^{-12}$–$1.3\times10^{-11}$).
  - **$b = 0.2$:** the Domènech target is exact only to $O(1/x)$. E is within that at 12 of 16
    rungs, where the limit is the instrument's. It is outside it at the three 980 rungs
    ($\times1.4$, $\times33$, $\times1.4$) and at `T-first` $10^5$ ($\times3.2$). There E is not
    certified (table B.7; I2).
- **The references:** R's declared errors are honest at the extreme depths. All **16 of 16**
  `G±q±r` calls at `together` 980, $N \in \{2.25, 4\}$, both $b$, are honest. The largest
  true/declared is 0.0178 ($b = 0.2$, $N = 4$, `G-q+r`) ([`refs.md`](t-stop-depth/out/refs.md)).
- **Part A's controls:** today's stop is bit for bit at 100 of 100, and prompt 17's json and table
  agree at 100 of 100.
  - **Prompt 23's Q12, in $T$:** (c) at today's stop is $1.4539\times10^{-9}$ (LambdaCDM,
    $k = 2.67\times10^5$) against $1.454\times10^{-9}$, and $1.3911\times10^{-4}$ (QCD,
    $3\times10^8$) against $1.3909\times10^{-4}$.
  - **In $dT/dz$** it is $2.02\times10^{-9}$ and $2.83\times10^{-4}$, against Q12's
    $1.797\times10^{-9}$ and $2.342\times10^{-4}$: 1.12 and 1.21 times Q12. This is reported and not
    explained. This record's set (nodes and log-midpoints from the stop to $z_{e6}$) is not prompt
    23's band, and the splining code is unchanged since prompt 23, so the difference is in what
    is measured (I5).
  - **(a) at today's stop** is $2.27$–$3.47\times10^{-4}$ (LambdaCDM) and
    $1.56\times10^{-5}$–$4.38\times10^{-4}$ (QCD). `[06-…]`'s figure, taken on the superseded grid, is
    $1.4\times10^{-5}$–$1.4\times10^{-4}$.

**Q8. The decision.**
- **The options** are §3's (a) today's window, (b) a window from $z_{e2.25}$, (c) the shallowest
  holding the bar on both models, and (d) the minimum #1. Their stops, $D$, terms, representation
  figures, what each moves in §0.1's table and what each puts in QCD's WKB band are in §3.
- **The least $|D|$ on the fixture, as a fact.** Among the fixture depths nearest each option's
  stop:
  - (d)'s $N = 2.25$ gives the least $|D|$ at 25 of 32 $(b, \text{shape}, \text{rung})$;
  - (b)'s $N = 2.75$ at 6;
  - (a)'s $N = 3.25$ at 1 ($b = 0.2$, `q-smooth` 980);
  - (a)'s $N = 3.5$ at none.

  By $(b, \text{shape})$, (d) gives the least $|D|$ on `together` and `T-first` at both $b$
  (5 of 6, 4 of 5, 6 of 6 and 5 of 5) and on `q-smooth` at $b = 0$ (3 of 5). At $b = 0.2$
  `q-smooth`, (b) and (d) tie at 2 of 5 each.
- **By model:** $D$ is measured on the fixture only, which is constant-$w$. On LambdaCDM and QCD
  this record measures the ingredients:
  - $f$ and the numerical $T$'s consumer error are least at (d), then (b), then (a), on both models;
  - the representation holds the bar at every stop on LambdaCDM. On QCD it fails beyond the eight
    common $k$ at 3 $k$ for (a), 7 for (b) and 5 for (d).
- **The user chose on 2026-12-20** (README §7 **D9**, after this record was written): (d) now, and a
  later prompt optimises where the hand-over happens, for $T$ and $G$ alike.

---

## 1. Part A — the stops on production's models

LambdaCDM(Planck2018) and QCD_Cosmology(Planck2018, `max_z` = 1e20) are each built on their
version-2 grid by prompt 17's route, at production's 50 $k$ ($10^5$–$3\times10^8$/Mpc). The
numerical $T$ is taken at three levels: production's ($10^{-13}$, $3\times10^{-11}$), tight
($10^{-15}$, $3\times10^{-13}$) and tightest ($10^{-16}$, $3\times10^{-14}$). Each run is
`numeric_with_phase_cut`'s undecorated function, set up as `numeric_T_stop` sets it up.
- **The maxima** come from production's route: the window's start is moved to a quarter cycle below
  each stop found, until the stop falls below $z_{e4}$.
- **The minima** come from `find_phase_extremum` on $-T$ over a dense replica of the tight solution.
  The replica integrates the same right-hand side at the same tolerances to each node. It equals
  production's samples and stop bit for bit at 100 of 100 (table A.0). The minima's $(T, T')$ are
  taken from the production-level replica.

### 1.1 Per stop, the range over $k$

LambdaCDM's facts do not depend on $k$ in $x_T$, and barely in the errors. QCD's ranges are wider
because of its declared points and R1's ripple.

| # | kind | $x_T$ LambdaCDM | $x_T$ QCD | e-folds inside | margin below $z_{e2}$ (e-folds / rad) | (a) $f$, LambdaCDM | (a) $f$, QCD | (b) consumer $T$, LambdaCDM | (b) consumer $T$, QCD |
|---|---|---|---|---|---|---|---|---|---|
| 1 | min | 5.76 | 5.76–5.98 | 2.30–2.33 | 0.30–0.33 / 1.49–1.67 | 1.3–2.6e-6 | 1.4e-6–7.2e-5 | 2.9–9.0e-7 | 1.7e-8–8.8e-7 |
| 2 | max | 9.10 | 9.10–9.31 | 2.75–2.78 | 0.75–0.78 / 4.82–5.00 | 1.6–2.7e-5 | 3.8e-6–7.2e-5 | 3.3–5.5e-6 | 3.4e-7–6.0e-6 |
| 3 | min | 12.32 | 12.32–12.54 | 3.05–3.08 | 1.05–1.08 / 8.05–8.23 | 7.2e-5–1.0e-4 | 8.7e-6–1.3e-4 | 1.5–2.0e-5 | 1.1e-6–2.4e-5 |
| **4** | **max, today's** | 15.51 | 15.52–15.73 | 3.28–3.30 | 1.28–1.30 / 11.24–11.42 | 2.3–3.5e-4 | 1.6e-5–4.4e-4 | 2.0–4.8e-5 | 2.7e-6–6.7e-5 |
| 5 | min | 18.69 | 18.69–18.91 | 3.46–3.49 | 1.46–1.49 / 14.42–14.59 | 4.0–7.7e-4 | 3.9e-5–8.1e-4 | 5.6e-5–1.2e-4 | 6.5e-6–1.4e-4 |
| 6 | max | 21.85 | 21.85–22.07 | 3.61–3.64 | 1.61–1.64 / 17.58–17.76 | 7.4e-4–2.0e-3 | 7.9e-5–2.0e-3 | 1.1–2.2e-4 | 9.3e-6–2.7e-4 |
| 7 | min | 25.01 | 25.01–25.23 | 3.75–3.78 | 1.75–1.78 / 20.74–20.92 | 1.5–4.2e-3 | 1.3e-4–3.8e-3 | 1.8–3.1e-4 | 2.4e-5–3.7e-4 |
| 8 | max | 28.17 | 28.17–28.39 | 3.86–3.89 | 1.86–1.89 / 23.90–24.07 | 3.5–8.5e-3 | 1.7e-4–7.6e-3 | 2.9–5.7e-4 | 2.9e-5–6.1e-4 |
| 9 | min | 31.32 | 31.32–31.54 | 3.97–4.00 | 1.97–2.00 / 27.05–27.23 | 6.3e-3–1.4e-2 | 3.3e-4–1.3e-2 | 5.1–9.7e-4 | 5.4e-5–1.1e-3 |

| # | (c) bar holds, LambdaCDM $T$/$dT$ | (c) bar holds, QCD $T$/$dT$ (of 50) | (c) $T$, LambdaCDM | $K$ own, QCD | admixture, LambdaCDM | QCD: no admixture figure (of 50) | match | LG fires |
|---|---|---|---|---|---|---|---|---|
| 1 | 50/50 | 41/37 | 5.6e-10–1.8e-9 | ≤ 6.7e-13 | ≤ 8.9e-14 | 20 | ≤ 9.2e-16 | 0 |
| 2 | 50/50 | 41/35 | 1.8e-10–1.4e-9 | ≤ 6.7e-13 | ≤ 7.5e-14 | 17 | ≤ 4.6e-16 | 0 |
| 3 | 50/50 | 40/38 | 2.0e-10–1.5e-9 | ≤ 6.6e-13 | ≤ 6.5e-14 | 14 | ≤ 4.1e-16 | 0 |
| **4** | 50/50 | 39/39 | 1.9e-10–1.5e-9 | ≤ 6.5e-13 | ≤ 6.4e-14 | 12 | ≤ 3.2e-16 | 0 |
| 5 | 50/50 | 40/40 | 2.6e-10–1.4e-9 | ≤ 6.4e-13 | ≤ 6.2e-14 | 10 | ≤ 3.1e-16 | 0 |
| 6 | 50/50 | 42/40 | 2.8e-10–1.3e-9 | ≤ 6.3e-13 | ≤ 5.9e-14 | 9 | ≤ 2.5e-16 | 0 |
| 7 | 50/50 | 42/40 | 3.1e-10–1.3e-9 | ≤ 6.2e-13 | ≤ 5.6e-14 | 9 | ≤ 2.5e-16 | 0 |
| 8 | 50/50 | 42/41 | 3.5e-10–1.4e-9 | ≤ 6.2e-13 | ≤ 5.2e-14 | 8 | ≤ 2.3e-16 | 0 |
| 9 | 50/50 | 42/42 | 3.7e-10–1.4e-9 | ≤ 6.6e-13 | ≤ 5.0e-14 | 7 | ≤ 1.8e-16 | 0 |

The full tables, with every reference's own error beside its figure, are A.1–A.3. QCD per $k$ is
in A.4 ((a)), A.5 ((c) in $T$, with the newly-in-band points marked), A.5b (every failure of the
bar, $T$ and $dT/dz$) and A.6 (each newly-in-band declared point and its cost).

### 1.2 The bridge (§1.3 (d))

The radians of $T$'s phase per grid interval at the switch node are given below. $f$'s are twice
these. The comparison is with the fixture's uniform 100-per-decade grid at the same $x_T$ (table
A.7).

| # | LambdaCDM production | QCD production | fixture, $b = 0$ | fixture, $b = 0.2$ |
|---|---|---|---|---|
| 1 | 0.066–0.134 | 0.026–0.132 | 0.131 | 0.110 |
| 2 | 0.104–0.212 | 0.034–0.210 | 0.207 | 0.173 |
| 4 | 0.178–0.361 | 0.067–0.363 | 0.353 | 0.295 |
| 9 | 0.713–0.730 | 0.223–0.731 | 0.713 | 0.595 |

The fixture's grid matches the top of production's range at every stop, so Part B reads the
coarsest end of production's grid.

---

## 2. Part B — $D$ against depth, on prompt 25's fixture

$N$ = K·total/predicted (terms.md §B.2). $D = N_R - N_{E'}$. $A_i = N_{E'+i} - N_{E'}$ and
$B_i = N_R - N_{R-i}$, each with the sum of its cells' $|N|\cdot$declared. The fixture's $T$
depth is $N \in \{2.25, \dots, 4.0\}$, for $b \in \{0, 0.2\}$, on the 16 rungs of prompt 25's
ladder. $G$ stays seeded at 3.5. All 2,200 cells are `ok` after the top-up (§6).

- **$D$ and its five terms** per $(b, N, \text{shape}, \text{rung})$, each with its error and with
  the least $|D|$ marked: table B.1. That is 32 blocks of 8 depths.
- **The depth of least $|D|$** and the bounding term there: table B.2.
- **The bounding term at each depth:** table B.3.

From B.2, per $(b, \text{shape}, \text{rung})$:

| $b$ | shape | $x_{\rm resp}$ | $N^*$ | $x_T(N^*)$ | $\lvert D\rvert$ at $N^*$ | $\lvert D\rvert$ at 3.5 | bound at $N^*$ | bound at 3.5 |
|---|---|---|---|---|---|---|---|---|
| 0 | together | 980 | 2.75 | 9.03 | 5.20e-06 | 3.51e-03 | Tnum | f |
| 0 | together | 1e4 | 2.25 | 5.48 | 6.08e-07 | 1.01e-04 | f | f |
| 0 | together | 1e5 | 2.25 | 5.48 | 7.97e-08 | 1.55e-04 | f | f |
| 0 | together | 1e6 | 2.25 | 5.48 | 5.75e-07 | 8.51e-05 | f | f |
| 0 | together | 1e7 | 2.25 | 5.48 | 2.67e-06 | 1.10e-03 | f | f |
| 0 | together | 1e8 | 2.25 | 5.48 | 1.07e-06 | 3.25e-04 | f | f |
| 0 | T-first | 980 | 2.25 | 5.48 | 8.53e-07 | 6.54e-05 | f | f |
| 0 | T-first | 1e4 | 3.0 | 11.60 | 7.69e-08 | 1.48e-05 | Tnum | f |
| 0 | T-first | 1e5 | 2.75 | 9.03 | 4.36e-08 | 1.53e-05 | Tnum | f |
| 0 | T-first | 1e6 | 2.25 | 5.48 | 2.55e-07 | 3.38e-05 | f | f |
| 0 | T-first | 1e7 | 2.25 | 5.48 | 1.77e-07 | 9.30e-06 | f | f |
| 0 | q-smooth | 980 | 2.25 | 5.48 | 7.00e-07 | 7.42e-05 | Tnum | Tnum |
| 0 | q-smooth | 1e4 | 2.75 | 9.03 | 1.79e-06 | 1.43e-04 | Tnum | Tnum |
| 0 | q-smooth | 1e5 | 2.5 | 7.03 | 1.02e-06 | 1.33e-05 | Tnum | Tnum |
| 0 | q-smooth | 1e6 | 2.75 | 9.03 | 1.94e-06 | 1.37e-04 | Tnum | Tnum |
| 0 | q-smooth | 1e7 | 2.5 | 7.03 | 3.65e-07 | 3.72e-05 | Tnum | Tnum |
| 0.2 | together | 980–1e8 | 2.25 | 5.37 | 3.03–3.38e-07 | 2.16e-06–2.52e-05 | f | f (Tnum at 1e6) |
| 0.2 | T-first | 980–1e7 | 2.25 | 5.37 | 3.92e-08–1.32e-07 | 2.57e-07–1.14e-06 | f | f at 980, Tnum above |
| 0.2 | q-smooth | 980 | 3.25 | 14.59 | 2.12e-07 | 4.55e-05 | Tnum | Tnum |
| 0.2 | q-smooth | 1e4 | 2.5 | 6.89 | 5.28e-07 | 4.67e-05 | Tnum | Tnum |
| 0.2 | q-smooth | 1e5 | 2.5 | 6.89 | 7.88e-07 | 7.77e-05 | Tnum | Tnum |
| 0.2 | q-smooth | 1e6 | 2.75 | 8.85 | 1.29e-06 | 1.03e-05 | Tnum | Tnum |
| 0.2 | q-smooth | 1e7 | 2.5 | 6.89 | 1.28e-07 | 5.60e-05 | Tnum | Tnum |

**Additivity** (table B.5) holds at every full rung (`together` 980, each shape's top rung, both $b$,
every $N$: 64 of 64). There, $|\Sigma A_i - D|$ and $|\Sigma B_i - D| \le 3.4\times10^{-11}$.
The geometry control $N_{E'} - N_E$ is $\le 1.2\times10^{-12}$, within its error at every rung.

---

## 3. The options for $T$'s stop window

As prompt 28 §3.3 lists them. **No option is recommended.**

$|D|$ is read at the fixture depth nearest each option's stop in $x_T$, because the fixture places
$z_{\rm init}$ at $N$, not at an extremum. The nearest depths are:

| option's stop | $x_T$ | fixture depth | fixture $x_T$ ($b = 0$ / 0.2) |
|---|---|---|---|
| (a), today's #4 | 15.5 | $N = 3.25$ | 14.9 / 14.6 |
| (a), the fixture's today (prompt 25's) | — | $N = 3.5$ | 19.1 / 18.7 |
| (b), #2 | 9.1 | $N = 2.75$ | 9.03 / 8.85 |
| (d), #1 | 5.8 | $N = 2.25$ | 5.48 / 5.37 |

Each option's representation figures are Part A's (§1.1). Table B.10 gives the per-rung $|D|$ for
all four.

### (a) Today's window, $[z_{e3}, z_{e6}]$

- **The stop:** the maximum #4.
  - LambdaCDM: $x_T = 15.51$, 3.29 e-folds inside, 1.29 e-folds (11.25 rad) below $z_{e2}$;
  - QCD: $x_T$ 15.52–15.73, 3.28–3.30 e-folds.
- **$D$** (median, with the largest in brackets):

  | depth | $b = 0$ | $b = 0.2$ |
  |---|---|---|
  | $N = 3.5$ | $7.97\times10^{-5}$ ($3.51\times10^{-3}$) | $1.40\times10^{-5}$ ($7.77\times10^{-5}$) |
  | $N = 3.25$ | $1.83\times10^{-5}$ ($9.89\times10^{-4}$) | $7.29\times10^{-6}$ ($1.25\times10^{-4}$) |

- **The bounding term:**
  - at 3.5, `f` 11 and `Tnum` 5 of 16 ($b = 0$), and `f` 6 and `Tnum` 10 ($b = 0.2$);
  - at 3.25, `f` 8 and `Tnum` 8 ($b = 0$), and `f` 11 and `Tnum` 5 ($b = 0.2$).
- **Representation:**
  - **LambdaCDM:** holds the bar at 50/50 in $T$ and $dT/dz$. (c) $\le 1.45\times10^{-9}$ in $T$,
    $\le 2.0\times10^{-9}$ in $dT/dz$.
  - **QCD:** holds at 39/39. It fails at the eight common $k$, and at $4.22\times10^7$,
    $6.89\times10^7$ and $8.12\times10^7$ (table A.5b).
  - **(a) $f$:** $2.3$–$3.5\times10^{-4}$ (LambdaCDM), $1.6\times10^{-5}$–$4.4\times10^{-4}$ (QCD).
  - **(b) consumer $T$:** $2.0$–$4.8\times10^{-5}$ (LambdaCDM), $2.7\times10^{-6}$–$6.7\times10^{-5}$ (QCD).
- **Moves in §0.1's table:** nothing.
- **In QCD's WKB band:** nothing new. This is the reference for "newly inside".

### (b) A window starting at the measured best depth, $z_{e2.25}$

$N^* = 2.25$ is where $|D|$ is least at 20 of 32. With the stop a maximum, the first maximum below
$z_{e2.25}$ is #2: #1 is a minimum. Any window start from $z_{e2}$ down to just above #2 gives the
same stop.
- **The stop:** the maximum #2.
  - LambdaCDM: $x_T = 9.10$, 2.76 e-folds inside, 0.76 e-folds (4.83 rad) below $z_{e2}$;
  - QCD: $x_T$ 9.10–9.31, 2.75–2.78 e-folds, 0.75–0.78 e-folds (4.82–5.00 rad).
- **$D$ at $N = 2.75$:** median $5.04\times10^{-6}$ (largest $7.94\times10^{-6}$) at $b = 0$;
  $2.77\times10^{-6}$ ($3.88\times10^{-6}$) at $b = 0.2$.
- **The bounding term:** `f` 9 and `Tnum` 7 ($b = 0$); `f` 11 and `Tnum` 5 ($b = 0.2$).
- **Representation:**
  - **LambdaCDM:** 50/50, (c) $\le 1.4\times10^{-9}$; $K$ $\le 1.2\times10^{-13}$; admixture
    $\le 7.5\times10^{-14}$; match $\le 2.8\times10^{-16}$.
  - **QCD:** holds at 41 in $T$ and 35 in $dT/dz$. Beyond the eight common $k$ it fails at
    $3.70\times10^5$ (I1), $2.59\times10^7$, $4.22\times10^7$, $4.97\times10^7$, $5.85\times10^7$,
    $6.89\times10^7$ and $8.12\times10^7$, mostly in $dT/dz$ (1.4–10 times the bar).
  - **(a) $f$:** $1.6$–$2.7\times10^{-5}$ (LambdaCDM), $3.8\times10^{-6}$–$7.2\times10^{-5}$ (QCD).
  - **(b) consumer $T$:** $3.3$–$5.5\times10^{-6}$ (LambdaCDM), $3.4\times10^{-7}$–$6.0\times10^{-6}$ (QCD).
- **Moves in §0.1's table:**
  - the window's start, `TkNumericIntegration.py:149–150`, up to $z_{e2.25}$;
  - the WKB row's grid top, `main.py:1599`, to $z_{\rm init}$;
  - the producer's guard, `TkWKBIntegration.py:522`, with the window.

  Not `find_phase_extremum`, the exact phase (the stop is 0.75 e-folds below $z_{e2}$), the
  consumers or the numerical $T$'s samples.
- **In QCD's WKB band:**
  - $1.1872\times10^{10}$ at $k = 3.70$, 4.35, 5.12 and $6.03\times10^5$;
  - the discontinuity at $k = 2.59$, 3.05 and $3.59\times10^7$.

  The consumer on the interval holding each is $\le 5.9\times10^{-9}$ in $T$. In $dT/dz$ it is
  $\le 4.1\times10^{-8}$, except $2.51\times10^{-6}$ at $3.70\times10^5$.

### (c) The shallowest stop whose representation holds the bar on both models

- **On LambdaCDM** every stop holds it, at every $k$.
- **On QCD** no stop holds it at every $k$, today's included. Eight $k$ fail at every stop.
- **Read as "holds wherever today's holds":** no stop shallower than today's qualifies.
  - #2 adds $3.70\times10^5$, $2.59\times10^7$, $4.97\times10^7$ and $5.85\times10^7$;
  - #3, a minimum, adds $3.59\times10^7$ and $5.85\times10^7$.
- **Read as "fails at no more $k$ than today's 11":** no shallower stop qualifies either. #1 fails
  at 13, #2 at 15 and #3 at 12.
- **On either reading,** (c) gives no stop distinct from (a). Its figures are (a)'s.

### (d) A stop at a minimum: #1

- **The stop:** the minimum #1.
  - LambdaCDM: $x_T = 5.76$, 2.30 e-folds inside, 0.30 e-folds (1.50 rad) below $z_{e2}$;
  - QCD: $x_T$ 5.76–5.98, 2.30–2.33, 0.30–0.33 e-folds (1.49–1.67 rad).
- **$D$ at $N = 2.25$:** median $7.77\times10^{-7}$ (largest $6.82\times10^{-6}$) at $b = 0$;
  $3.13\times10^{-7}$ ($3.78\times10^{-6}$) at $b = 0.2$.
- **The bounding term:** `f` 11 and `Tnum` 5 at both $b$.
- **Representation:**
  - **LambdaCDM:** 50/50, (c) $\le 1.8\times10^{-9}$; $K$ $\le 1.3\times10^{-13}$; admixture
    $\le 8.9\times10^{-14}$; match $\le 4.4\times10^{-16}$.
  - **QCD:** holds at 41 in $T$ and 37 in $dT/dz$. Beyond the eight common $k$ it fails at
    $2.59\times10^7$ ($dT/dz$ 6.6×), $4.97\times10^7$, $5.85\times10^7$, $6.89\times10^7$ and
    $8.12\times10^7$.
  - **No admixture figure** at 20 QCD $k$, where the stretch is under 4 cycles.
  - **(a) $f$:** $1.3$–$2.6\times10^{-6}$ (LambdaCDM), $1.4\times10^{-6}$–$7.2\times10^{-5}$ (QCD).
  - **(b) consumer $T$:** $2.9$–$9.0\times10^{-7}$ (LambdaCDM), $1.7\times10^{-8}$–$8.8\times10^{-7}$ (QCD).
- **Moves in §0.1's table:** as (b), and also `find_phase_extremum`, `integration_tools.py:15`, so
  that the stop can be a minimum. That is C1's surface, prompt 30. The stop is 0.30 e-folds below
  the exact phase's domain top.
- **In QCD's WKB band:**
  - $1.1872\times10^{10}$ at six $k$, $2.67$–$6.03\times10^5$;
  - the discontinuity at five $k$, $1.87$–$3.59\times10^7$.

  The consumer is $\le 5.8\times10^{-9}$ ($T$) and $\le 4.1\times10^{-8}$ ($dT/dz$) on the interval
  holding each. Above it, R1's ripple reaches $\le 4.5\times10^{-8}$.

### Which option gives the least $|D|$, as a fact

Among (a) at 3.5, (a) at 3.25, (b) and (d) (table B.10):

| $(b, \text{shape})$ | least at |
|---|---|
| $b = 0$, `together` | (d) 5 of 6; (b) 1 (980) |
| $b = 0$, `T-first` | (d) 4 of 5; (b) 1 |
| $b = 0$, `q-smooth` | (d) 3 of 5; (b) 2 |
| $b = 0.2$, `together` | (d) 6 of 6 |
| $b = 0.2$, `T-first` | (d) 5 of 5 |
| $b = 0.2$, `q-smooth` | (b) 2, (d) 2, (a) at 3.25 1 |

On the models, $D$ is not measured. Of the ingredients:
- $f$ and the numerical $T$'s consumer are least at (d), then (b), then (a), on both models;
- the representation's failures beyond the eight common QCD $k$ are fewest at (a) (3), then (d)
  (5), then (b) (7). On LambdaCDM there are none at any option.

---

## 4. The expectations of `terms.md`, each held or not

`terms.md` was written last before Part A's launch (mtime 2026-12-19T00:08:07). It is older than
all four manifests (00:08:14, 08:31:39, 2026-12-20T07:53:21 and 08:18:47), and no ladder cell or
stop ran before it.

1. **At $N = 3.5$, $b = 0$, E′ and R equal prompt 25's checkpoint bit for bit**, at every rung.
   **Held,** 16 of 16 rungs, in all four fields (table B.8). §2.5's control also matched
   `Levin_regions` at 980 and $10^8$.
2. **`Tphase` and `Tamp` stay below $L_{\rm phase}$ and $L_{\rm amp}$** at every depth, both $b$,
   in $A_i$ and $B_i$. **Held, with 7 *undecided*:** 633 *below*, 0 *above* (table B.4). The
   seven are listed there. Each is $\le 2.6\times10^{-11}$ of $S_N$, and undecided because its
   cells' declared errors exceed $L\cdot S_N$:
   - $b = 0$: `Tphase` $B$ at $N = 3.75$ `together` 980;
   - $b = 0$: `Tamp` $B$ at 3.75 and 4.0, `together` 980;
   - $b = 0$: `Tamp` $B$ at 3.75 and 4.0, `T-first` $10^7$;
   - $b = 0.2$: `Tamp` $B$ at 2.5 and 4.0, `together` $10^8$.
3. **$A_i = B_i$ within the declared errors** wherever both are computed. **Held,** 320 of 320
   (64 full rungs × 5 terms). The worst $|A_i - B_i|/(\text{err}A + \text{err}B)$ is 0.0072
   (table B.5).
4. **`f` and `Tnum` scale as $x_T^4$ at fixed density.** **Not held** (table B.6). Counted at
   $N \ne 3.5$, terms not at their floor:

   | term | $b$ | shape | within ×3 of the prediction | over | under |
   |---|---|---|---|---|---|
   | `f` | 0 | `together` | 26 | 0 | 16 |
   | `f` | 0 | `T-first` | 20 | 0 | 15 |
   | `f` | 0 | `q-smooth` | 10 | 20 | 5 |
   | `f` | 0.2 | `together` | 26 | 10 | 6 |
   | `f` | 0.2 | `T-first` | 3 | 32 | 0 |
   | `f` | 0.2 | `q-smooth` | 10 | 20 | 5 |
   | `Tnum` | 0 | `together` | 29 | 6 | 7 |
   | `Tnum` | 0 | `T-first` | 21 | 9 | 5 |
   | `Tnum` | 0 | `q-smooth` | 20 | 11 | 4 |
   | `Tnum` | 0.2 | `together` | 20 | 0 | 22 |
   | `Tnum` | 0.2 | `T-first` | 24 | 7 | 4 |
   | `Tnum` | 0.2 | `q-smooth` | 22 | 10 | 3 |

   **Where it fails, and by how much:**
   - **`f` on `q-smooth`:** $|A_f|$ does not move with depth: 0.91–1.4 of its $N = 3.5$ value at
     $b = 0$, and 0.55–1.3 at $b = 0.2$ (I3);
   - **`f` at $b = 0.2$ on `T-first`:** $|A_f(3.5)|$ is small, and the ratios run to $2.5\times10^3$;
   - **elsewhere:** `f` and `Tnum` scatter around the prediction in both directions, by up to
     $\sim10^2$, as a term passes near zero at some depths.

   Part A's (a), read on production's grid, grows as $x_T^{5.1}$ between #2 and #8 on LambdaCDM
   (Q2).
5. **Every Filon reference call is honest.** **Held,** 16 of 16 (Q7).

---

## 5. What this does not cover

- **$G$'s depth** (prompt 29). In Part B, $G$ stays seeded at 3.5 at every $T$ depth.
- **The numerical $G$'s consumer spline** (`[03-numeric-g-consumer-spline-…]`).
- **Part B's fixture:** a uniform grid, exact numerical-$T$ and $f$ samples, constant $w$, and
  $x_{\rm resp} \le 10^8$. $D$ is not measured on LambdaCDM or QCD. Production's $x_{\rm resp}$ of
  about $4\times10^{12}$ is not reached.
- **The stop's root tolerance** (C1, prompt 30).
- **The stop's effect on the source grid's density criterion** (README §0.3; `qcd-background-audit`).
- **The fixture's depth is not a stop.** It places $z_{\rm init}$ at $N$, not at an extremum, so
  Part B's $D$ at a depth is the nearest measured to an option's stop, not the same $x_T$.
- **$f$'s and $T$'s integrals on production's models.** Part A measures the ingredients only.

---

## 6. The runs, as they happened

Registered in the main checkout's `var/runs/`; their manifests, status, logs and checkpoints are in
`out/run-*/`, with copies of the `cells/` of Part A, Part B and the top-up (the references' run has
none). The copies are identical to the run directories, which stay where they are, and
`d28_tables.py` run on them reproduces `tables_partA.md`, `tables_partB.md` and `summary.json`.

| run | state | cells | what |
|---|---|---|---|
| `handover-28-depth-prod-20261219T000813` | `done` | 100 of 100 `ok` | Part A |
| `handover-28-depth-fixture-20261219T083139` | **`failed`** (exit 2) | 2,190 `ok`, 10 `not reached` | Part B |
| `handover-28-depth-fixture-topup-20261220T075320` | `done` | 10 of 10 `ok` | Part B's ten, again |
| `handover-28-refs-20261220T081846` | `done` | 64 of 64 readings | the 16 references |

**Part B's main run is `failed` in the registry. Acceptance item 5 ("both runs `done`") does not
hold as written.**
- **The sleep:** the laptop, on battery with its lid closed, slept from 09:57:43 to 16:42:38 on
  2026-12-19 (`pmset -g log`: "Clamshell Sleep" to "DarkWake to FullWake … Using AC").
- **The kills:** in seven dark wakes the driver found ten cells over their one-hour budget and
  killed them, at 10:59:23, 12:00:55, 13:02:18, 14:17:11, 14:31:27, 15:19:55 and 15:32:29. All ten
  are $b = 0$, $N = 3$, `together`, at $10^4$–$10^6$.
- **The top-up:** with the user's agreement of 2026-12-19 it re-ran those ten, with the same cell
  script (`d28_cells.py` `e446ec35…`), in a run of its own, `done`. It stands in for the main run's
  ten, and replaces nothing else. `d28_tables.py` checks that each top-up cell was `not reached` in
  the main run.
- **Values:** the sleep does not change any value, by §2.5's determinism check.

**Contaminated walls.** Nine `ok` cells of the main run ran through some of the sleep. Their values
are normal and their walls are not (table B.9):

| cell | wall |
|---|---|
| `Ep+Tphase` $10^4$ | 27.8 s, 5 s of it before the sleep |
| `Ep+Tamp` $10^5$ | 955.8 s |
| `Ep+Tnum` $10^6$ | 2,785.8 s |
| `Ep+Tphase` $10^6$ | 2,321.3 s |
| `Ep+Tamp` $10^6$ | 47.6 s |
| `Ep+G` $10^6$ | 1,383.8 s |
| `Ep` $10^7$ | 1,380.5 s |
| `R` $10^7$ | 556.3 s |
| `Ep+f` $10^7$ | 567.0 s |

All are $b = 0$, $N = 3$, `together`. Every cost figure here leaves those walls out.

**Cost** (recorded, never a reason):
- **Part A:** 1,746 s of cell time (LambdaCDM 227 s, QCD 1,519 s), against a projection of about
  2,100 s.
- **Part B:** 56,368 s of uncontaminated cell time (table B.9), against `terms.md`'s 70,000 s and
  the re-derived 10.4–10.9 h at two at once. The top-up's ten took 261 s.
- **The references:** 3,320 s of reading wall, against a re-timed projection of 3,207 s.
