# Handover prompt 28 — issues found and not fixed

Each is opened on the `handover` board's §3 and indexed in `docs/OPEN_ISSUES.md` §1.1. The figures
are from [`out/tables_partA.md`](out/tables_partA.md) and [`out/tables_partB.md`](out/tables_partB.md),
read from the four registered runs (the record's §6).

## I1. `[28-a-declared-point-in-the-first-interval-below-a-stop-fails-the-bar-in-dt-dz]`

On QCD at $k = 3.696\times10^5$/Mpc, the maximum #2 ($x_T = 9.10$) puts the declared point
$z = 1.1872\times10^{10}$ in the first grid interval below the stop. Read through
`TkSourceFunctions`, the representation's $dT/dz$ there is $2.51\times10^{-6}$ of $M\omega$: 10 times
prompt 18's bar ($10\times$ the solver's own error). Its $T$ on the same interval is
$3.36\times10^{-9}$, inside the bar. At the other stops of that $k$, and at every other $k$ where
a declared point is newly inside the WKB band (tables A.5, A.5b and A.6), the interval holding the
point is at most $4.1\times10^{-8}$ in $dT/dz$ and $5.9\times10^{-9}$ in $T$. The point has no grid
interval above it inside the band here ("intervals above: 0"), and at no other measured (stop, $k$)
is that so.

- **Impact:** only if the decision moves the stop to #2 or shallower. It is one $k$ of 50 at one
  stop, so it is a property of where a stop falls relative to a declared point, not of the depth
  itself.
- **Next step:** read the consumer's switch-node and overlap nodes at that $(k, \text{stop})$ against
  the point's standoff, and say whether the stop–point distance needs its own rule. Prompt 30 if
  the window moves.

## I2. `[28-the-b02-target-is-farther-from-e-than-its-own-o1x-at-x-980]`

At $b = 0.2$ the oracle is the Domènech target $I_{\rm target}$ less the head, which is exact only
to $O(1/x)$. Its $O(1/x)$ is measured beside it, at $b = 0$ on the same $(u, v, x)$, together with
the scale $1/(c_s\min(u, v)x)$. At $N = 3.5$, E is within the larger of the two at 12 of 16 rungs.
It is outside both at the three 980 rungs, by $1.4\times$ (`together`, $|N_E + K| = 2.15\times10^{-3}$),
$33\times$ (`T-first`, $4.00\times10^{-2}$) and $1.4\times$ (`q-smooth`, $0.157$), and at `T-first`
$10^5$ by $3.2\times$ ($3.78\times10^{-5}$) (table B.7). At `T-first` the $b = 0$ figure cannot be
formed: $c_s|u - v| \ge 1$ there is outside the Gervois–Navelet cases.

- **Impact:** none on $D$ or on any $A_i$ or $B_i$, since the reference is common to a rung's cells
  and cancels. E at $b = 0.2$ is certified at those four rungs by nothing.
- **Next step:** say whether the excess is the target's own error (the $O(1/x)$ estimate does not
  bound it at $x = 980$), the head's quadrature, or E. A $b = 0.2$ reference that is exact at
  finite $x$ would settle it.

## I3. `[28-q-smooths-f-term-does-not-move-with-the-t-depth]`

`terms.md` §B.3 item 4 predicted that $|A_f|$ scales as $x_T^4$ at fixed density. On `q-smooth`,
$|A_f|$ is flat in depth instead: $|A_f(N)|/|A_f(3.5)|$ is 0.91–1.4 over all eight depths at
$b = 0$, and 0.55–1.3 at $b = 0.2$. Those are factors of $6.7\times10^{-3}$ to 7.4 apart in
$x_T^4$ (table B.6). On `together` and `T-first`, $|A_f|$ follows the prediction within a factor of
3 at 46 of 77 points at $b = 0$, and scatters both ways around it.

- **Impact:** on `q-smooth`, moving the stop does not move $A_f$. $D$ there is bounded by `Tnum`
  (table B.3), and its least $|D|$ is at $N = 2.5$–3.25 on nine of `q-smooth`'s ten (b, rung), and at the
  shallowest depth on one (table B.2).
- **Next step:** locate `q-smooth`'s $A_f$ in $z$. It is not at the bottom of the smooth region,
  which is where the prediction's basis puts it. One candidate is the top of the source range,
  where the $q$-row's own scale differs.

## I4. `[28-the-2theta-self-fit-reads-1e-7-to-8e-4-at-some-qcd-k-at-every-stop]`

Prompt 18's $2\theta$ self-fit for $K$'s admixture reads $\le 1.3\times10^{-13}$ on LambdaCDM at
every stop. On QCD it reads:
- $1.2$–$5\times10^{-7}$ at $k = 1.37$–$5.94\times10^6$;
- $5.7$–$8.4\times10^{-4}$ at $k = 9.56\times10^7$–$3\times10^8$;
- $\le 3\times10^{-10}$ elsewhere.

The figure is the same at every stop of a given $k$. Beside it, $\max(\delta_j, B)$ is at most
$1.7\times10^{-10}$.

At every such $k$ the fit's window ends at QCD's declared point $1.1872\times10^{10}$ or
$8.6448\times10^{11}$: either at the point's standoff edge, or at a junction placed on the point.
The figure does not match (c) at the same $k$:
- (c)'s $T$ error at $1.89$–$5.94\times10^6$ is $3.7\times10^{-9}$–$5.5\times10^{-8}$ of $M$;
- an admixture of $10^{-7}$ in $K$'s state would show in $T$ at about that size.

- **Impact:** what the fit reads there is not established. As a measure of $K$'s start error it is
  not usable on QCD near a declared point. The figure does not vary with depth, so it does not bear
  on the decision.
- **Next step:** fit over a window that stops one standoff above the point, and read the residual's
  frequency content.

## I5. `[28-the-dt-dz-control-is-12-to-21-percent-above-prompt-23s-q12]`

*Opened 2026-12-20 on the user's word ("Yes, please open both issues").*

Prompt 23's Q12 ([`G-ON-THE-EXACT-PHASE.md`](../G-ON-THE-EXACT-PHASE.md) Q12 and §6.2) is the
amplitude's spline error after the $\ln M$ and $(1+z)\,d\ln M/dz$ splines went in, taken over its
band. Part A's control reads (c) at today's stop, on nodes and log-midpoints from the stop to
$z_{e6}$ (table A.3):

| model, $k$ | | this record | Q12 | ratio |
|---|---|---|---|---|
| LambdaCDM, $2.67\times10^5$ | $T$ | $1.4539\times10^{-9}$ | $1.454\times10^{-9}$ | 1.000 |
| | $dT/dz$ | $2.02\times10^{-9}$ | $1.797\times10^{-9}$ | 1.12 |
| QCD, $3\times10^8$ | $T$ | $1.3911\times10^{-4}$ | $1.3909\times10^{-4}$ | 1.000 |
| | $dT/dz$ | $2.83\times10^{-4}$ | $2.342\times10^{-4}$ | 1.21 |

$T$ agrees to four figures; $dT/dz$ does not.

**The code is not the difference.** The orchestrator checked, and this prompt confirmed with
`git log`, that between prompt 23's landing `1f53628bb` and this prompt's `f88fc000d`:
- `ComputeTargets/TkSourceFunctions.py`, which splines $T$, is unchanged;
- `TkWKBIntegration.py` changed only in an error message (`690820f0e`);
- `exact_phase.py` changed only in its cache key (`37506f389`).

So the difference is in what is measured (the point set, the band, or the error's normalisation in
$dT/dz$), not in the code. **Not investigated**, on the orchestrator's instruction.

- **Impact:** none on this record's verdicts. Both figures are far inside the bar on LambdaCDM. On
  QCD both are at the eight $k$ that fail at every stop. It leaves the $dT/dz$ control unreconciled
  with Q12.
- **Next step:** read (c) in $dT/dz$ on prompt 23's own band and point set at the same two $k$.
  That says whether the factor is the set or something else.

## I6. `[28-which-outputs-a-record-keeps-is-not-decided]`

*Opened 2026-12-20 on the user's word ("Yes, please open both issues").*

On the user's answer to this prompt's question, the runs' `cells/` were copied into `out/` (the
log's deviation 24). That took `out/` from 47 MB to 104 MB:

| what | size |
|---|---|
| Part A's `cells/` | 24 MB |
| Part B's `cells/` | 34 MB |
| the top-up's `cells/` | 160 KB |
| Part B's checkpoint | 15 MB |
| the references' checkpoint | 24 MB |

The user, 2026-12-20: "for now, move the cells into `out/`. We should revisit the question of which outputs should be kept, though, so that we are not pointlessly storing data".

No rule says which of a registered run's outputs a record keeps beside its tables and scripts.
Here the tables reproduce from `out/` alone, as deviation 24 checks, but the same figures are
also in the checkpoints. The run directories in `var/runs/` stay as they are.

- **Impact:** repository size, and a convention every record that copies a run's outputs
  inherits. Nothing in the tree is wrong.
- **Next step:** the user decides which outputs a record keeps (checkpoints, `cells/`, logs), and
  whether this record's `out/` is trimmed to match. That is for the campaign, or for a CLAUDE.md
  convention, not for prompt 28.
