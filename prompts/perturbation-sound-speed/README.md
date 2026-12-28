# The perturbation sound speed

**Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md) · **Audit:** [`AUDIT.md`](AUDIT.md), with its corrections in §9
**Planned:** 2026-12-24, at `bc9311305`, with the user.

## 1. Why this exists

The transfer-function equation needs the sound speed of the plasma, $c_s^2 = dp/d\rho$. The code gives it
$p/\rho = 4g_s/3g_\rho - 1$. The two are equal only while $g_*$ is constant. For the plasma,

$$c_s^2 = \frac{1}{3 + d\ln g_s/d\ln T}.$$

On `QCD_Cosmology` they differ by up to 0.050, at 0.143 GeV. Against a background that obeys $d\rho = T\,ds$, today's $T$ at
0.02 GeV is wrong by 2 % to 8 % in amplitude for $k$ from $5\times10^5$ to $10^7$/Mpc, and by up to 0.39 rad in phase. With the
formula above those errors fall to between $5\times10^{-5}$ and $9\times10^{-3}$, and to 0.017 rad (AUDIT.md §9.3).

**The equation itself is right.** Its mass term $3(1+c_s^2) - 2\epsilon$ is the author's hand calculation (NUM 01 p. 3, spec 01
R14), with $\epsilon$ and $c_s^2$ both general. The step $c_s^2 \to w$ is taken after it (R4, and NUM 01 p. 4). Only what
`wPerturbations` returns has to change.

**One change, one cause.** This campaign makes the switch and nothing else. $H$, $w$ and $G$ do not move, on any model, so every
value that moves on QCD moves because of $c_s^2$.

## 2. Scope

**In scope**
- `CosmologyModels/GenericEOS/`: $d\ln g_s/d\ln T$ and $c_s^2$ on the equation of state; `LambdaCDM_GenericEOS.wPerturbations`.
- The recorded values that follow from $c_s^2$ on QCD: the `QCDModel` references, and the grids pinned in tests.
- A rehearsal pair on QCD and one on LambdaCDM (CLAUDE.md rule 7).

**Out of scope**
- **The disagreement between the $g_\rho$ and $g_s$ fits.** It is a separate error, which the switch does not cure:
  `[00-the-g-rho-and-g-s-fits-disagree]`, §6.
- **The matter weighting**, $\rho_r/(\rho_r+\rho_m)$ (D3): `[00-the-matter-weighting-of-cs2-is-p-over-rho]`.
- `wBackground`, `eos.w`, $H$, $\epsilon$, the declared break points, and where $T$ starts (`handover` 31).
- Renaming `wPerturbations` (D1).

**What the planning checks showed** ([`plan_checks.py`](plan_checks.py), and a prototype of the switch in a scratch worktree):
- `BackgroundModel`'s splined derivatives of $c_s^2$ stay good, 1.3e-11 at worst at the nodes, so **no analytic second derivative is
  needed**. AUDIT.md §6's prompt 02 is dropped.
- Gauss order 4 still suffices for the `cs_tau` and friction tables.
- Production's QCD source grid does not move. A small rehearsal's may, and then the two stores cannot be compared. For three $k$
  from $2\times10^6$ to $3\times10^8$/Mpc at `zend 250` it does not.
- The 36 test modules that touch this code were run on the prototype. 32 pass. Six tests in the other four fail, and all six
  hold values recorded with the old $c_s^2$. All four modules pass on the unchanged tree.

## 3. The prompts

| # | Prompt | Where | What it decides or certifies | Written? |
|---|---|---|---|---|
| 01 | [The adiabatic sound speed](01-the-adiabatic-sound-speed.md) | laptop, worktree, Ray-free | the switch, its tests, the recorded values that follow it, and the start test of AUDIT.md §8 as a measurement | ✍️ yes |
| 02 | [Certify the switch with rehearsal pairs](02-certify-the-switch-with-rehearsal-pairs.md) | Mac Studio, under the lock, about 13 h | rule 7: LambdaCDM bit-identical; on QCD only the $T$ side moves; how far the source integral moves | ✍️ yes |

**02, in brief.** It was written on 2026-12-26, once 01 had landed, because its predictions come from 01's tree.
- **Two pairs**, before and after 01, through `RunDrivers/scoped_pipeline_run.py`, with `handover` 24's `main.py` arguments. LambdaCDM: three $k$
  from $10^5$ to $10^6$/Mpc. QCD: three $k$ from $2\times10^6$ to $3\times10^8$/Mpc, not 24's $3.6405\times10^6$, where one grid node moves.
- **The comparison.** 01 changes `T_z_representation` from 6 to 7, so every QCD identity changes. Read each store at its own tree with `--read`, then use
  `--compare` with `--pair 'row:QCD_Cosmology:T_z_representation=6->T_z_representation=7'`. A `key:` spec is refused, because both stores have the column.
  Checked on two fixture stores: every class but `QCD_Cosmology` pairs. The LambdaCDM pair is compared without it: the tool refuses a spec that pairs no row.
- **Predictions fixed before the builds:** LambdaCDM is bit-identical in every class, but for two things that are not values of that model: the unused `QCD_Cosmology`
  row that every store holds, and the key `reused` in `GkWKBIntegration`'s metadata, which depends on scheduling. On QCD the background's $H$, $\epsilon$, $w$ and $\tau$,
  the exit times and every $G$ class are bit-identical. The background's $c_s^2$ columns, `cs_tau` and `friction_F`, and every $T$, `QuadSource`
  and `QuadSourceIntegral` value may move.
- **It reports** how far the source integral moves on QCD. Nothing had measured that.
- **Done 2026-12-28.** Every prediction held. Over the 445 QCD rows converged and not phase-limited, the source integral moved by 3.6e-3 in the median and by up to
  4.7 % of its peak ([`CERTIFICATION.md`](CERTIFICATION.md)).

## 4. Rules

[`CLAUDE.md`](../../CLAUDE.md)'s campaign conventions apply unchanged: one commit per prompt; a log in `logs/` that classifies every deviation;
the board and [`docs/OPEN_ISSUES.md`](../../docs/OPEN_ISSUES.md) in the same commit; nothing fixed that the prompt did not ask for. Also:
- **Break points come from the cosmology's declaration,** never from a literal in a solver.
- **No recorded value is changed without its new value being measured,** and the log gives the old value beside it.

**Log format:** front matter (Prompt, Commit, Model, Date, Result), then `## What shipped`, `## Answers`, `## Deviations from the prompt`,
`## Verification performed`, `## Observations not acted on`, `## State handed to the next prompt`.

## 5. Acceptance

1. `wPerturbations` on `QCD_Cosmology` is $\rho_r/(\rho_r+\rho_m)$ times $1/(3 + d\ln g_s/d\ln T)$, and all eight test roots pass.
2. 02's LambdaCDM pair is bit-identical but for the two exceptions named in §3, and its QCD pair moves nothing outside the predicted classes. *Met 2026-12-28
   ([`CERTIFICATION.md`](CERTIFICATION.md)).*
3. The start test's result at the 50 $k$ is recorded, whatever it is. **It is not a pass condition:** the switch cannot reach LambdaCDM's
   $2.5\times10^{-6}$ while the two fits disagree (AUDIT.md §9.3). *Measured 2026-12-26: it comes within a factor of about two in the
   median, 5.4e-6, and 3.0e-5 at most (log 01, Q4).*

## 6. After this campaign

`[00-the-g-rho-and-g-s-fits-disagree]` is settled before `handover` 29a. A repair would change $H$, and so every QCD value again, $G$'s included.
29a and the later QCD pairs would then have to be done twice. `handover` 31's QCD half needs it settled in any case.

## 7. Decisions

| # | Question | State |
|---|---|---|
| D1 | The name `wPerturbations` | **Open; blocks nothing.** Kept here: it is also a stored column, so renaming it in the same change would hide it from 02's comparison. |
| D2 | $c_s^2$ below 2 MeV | **Decided 2026-12-26:** $c_s^2 = 1/(3 + d\ln g_s/d\ln T)$ is used below 2 MeV as it is above, with no clamp. Below 10 keV (`T_LO`) $g_s$ is constant, so it gives exactly 1/3. The user had first accepted holding the 2 MeV value on 2026-12-24. The planning checks then found that this never lets $c_s^2$ reach 1/3: at $k = 10^6$/Mpc the sound phase is off by −352 rad by $z = 10^6$, against −31 rad and constant for the formula with no clamp (AUDIT.md §9.4). |
| D3 | The matter weighting | **Decided 2026-12-24:** unchanged. |
| D4 | Existing QCD stores | **Open; blocks nothing.** The new representation number keeps their rows from being served to new code. |
| D5 | An addendum to spec 01 at R4 | **Open.** 01 drafts the wording in its log; it goes into the spec when the user approves it. |
