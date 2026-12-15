# Prompt 21: findings not acted on

These are proposals only. The orchestrator writes the board's §3 and `docs/OPEN_ISSUES.md`.

Every number comes from an output under [`out/`](out/). None of these items blocks prompt 21's acceptance, and none
proposes closing or narrowing a board issue.

## 1. The fixed stop set makes the adapter cost more than prompt 19's run

**What was measured** ([`out/cost_summary.txt`](out/cost_summary.txt)). On the 200 cells at $n = 5$, the adapter's
median wall ratio to `cached_phase_residual` is 2.86 (LambdaCDM $T$), 0.57 ($G$), 3.04 (QCD $T$) and 1.76 ($G$).
Prompt 19 reported 1.54, 0.154, 1.63 and 1.08 (design §2, P2). Over all 200 cells the adapter takes 96.4 s and the
residual 23.5 s, a ratio of 4.1.

**Why.** Prompt 21 §2.4 makes every grid node in $K$'s band a stop, with $u\pm\sigma$ and $u\pm2\sigma$: 132–280
stops a cell. Each restarts the stepper. Against prompt 19's own runs of the same cells, the adapter's $K$ takes, as
medians per model and sector:
- 1.35–8.28× the steps of prompt 19's run without reading stops (the run its cost figures came from);
- 1.13–1.47× the steps of its run with its reading stops.

LambdaCDM $G$ is the extreme case, because unstopped $K$ there takes only tens of steps.

**Why it was not acted on.** The stop set is §2.4's, fixed by the prompt, and the values depend only on it.
- **A sparser stop set** would be cheaper: $t_j$, $t_{\rm top}$ and the side stops only, with grid nodes read by
  short integrations. Its values would still depend only on the stop set, so Q5 would still hold.
- **The price** would be one short integration per grid-node read: 0.16–14.6 ms each
  ([`out/cost_extras.txt`](out/cost_extras.txt)).

**Proposal.** This is a cost decision for the user (design §2, P4). Prompt 22's consumers read at grid nodes, so
whichever arrangement they settle on should be measured there.

## 2. `DECADES_SLACK` has no recorded basis

$K_c$'s initial partition is `ceil(log10(x_hi/x_lo) - 1e-12)`, from `kc_solver.n_decades` (prompt 17). Prompts 16–19
record no basis for the $10^{-12}$. The adapter keeps it so that its partition is the harness's (Q3: 200 of 200 interval
lists identical). The comment at `DECADES_SLACK` says so.

**Proposal.** A record note. If a later prompt changes the partition rule, it should state a basis then.

## 3. A figure's section in prompt 21 §2.7

Prompt 21 §2.7 attributes R2's "wrong in one where every interval was accepted" to HYBRID-BREAKPOINTS §5.3. §5.3
gives the 12 of 163. The wrong cell ($T$, $k = 2.5478\times10^8$: every interval accepted at (24, $10^{-11}$), 423×
the numerical solution's own error, failed by the stricter test) is in §5.1. The comment cites §5.1.

**Proposal.** None beyond the record.

## 4. The closest reading to its bar

$|\Delta p| = 1.25\times10^{-10}$ at QCD $G$, $k = 3.6957\times10^5$, `bp1` (a $K$ stop at $u - \sigma$), 8× below
the $10^{-9}$ bar ([`out/production_comparison_summary.txt`](out/production_comparison_summary.txt)). The JSON's own
two settings differ there by $1.8\times10^{-10}$, so it is the solution's own resolution, not a defect.

**Proposal.** Prompt 22 should set its own bars on $p$ near QCD's points with this scale in view.
