# The design of the one-loop integral

**Date:** 2026-12-31 · **Branch:** `one-loop-reference` · **Author:** Claude Opus 5.6 ·
**Status:** the design as it stands, in one place. **Start here.** Nothing in it is built: `ComputeTargets/OneLoopIntegral.py` is a stub.
There is no campaign yet.

Every part is marked:

- **DECIDED**: the user has said so, on the date given.
- **PROPOSED**: my recommendation. The user has not ruled on it.
- **OPEN**: not measured, or not worked out.

The measurements stay in the documents they were made in, and are linked. If a figure here disagrees with its source, the source is right.

## 1. The design in brief

The target is spec 03 §0.3's formula for the tensor power spectrum of one polarisation, averaged over its late oscillation. It is computed in four stages, each stored before the next begins:

| Stage | Computes | Depends on $\mathcal P_\zeta$? | State |
|---|---|---|---|
| 1. $T$ and $G$ | the transfer function on a catalogue of momenta $p$; the Green's function at each output $k$ | no | exists; $T$'s catalogue is too sparse (§4) |
| 2. **The kernel**, a new stage | for each $k$, the averaged square of the source time integral, on panels in $(\Sigma, \Delta)$ | no | not built (§3, §5, §6) |
| 3. `OneLoopIntegral` | the sum over panels, weighted by $\mathcal P_\zeta(q)\,\mathcal P_\zeta(r)$ | **yes** | stub (§7) |
| 4. The observable | $\Omega_{\rm GW}$, or $\mathcal P_h$ at any late redshift | through stage 3 | not built (§7) |

Three ideas carry it:

- **The oscillation is averaged analytically,** from two integrals at one late redshift. Nothing is fitted, and no grid of response redshifts is needed (§2).
- **The kernel does not know the spectrum.** One set of kernels serves every $\mathcal P_\zeta$, provided it runs late enough for it (§3).
- **The resonance is located before anything is integrated,** from $1/c_s(z)$, and the panels are placed on it (§5).

**The largest obstacle is cost.** With today's code one $k$ takes about 45 core-hours in an easy case and at least 370 in a hard one (§8).

## 2. The kernel: two integrals at one late redshift

**DECIDED 2026-12-24:** build this first. The derivation is [`QCD-CROSSOVER-KERNELS-REVIEW.md`](QCD-CROSSOVER-KERNELS-REVIEW.md) §3.

At a late redshift $z_r$ the Green's function is $A_G\sin\theta_G$. Take $J_1$, the source integral as it is today, and $J_2$, the same with $\cos\theta_G$ in place of $\sin\theta_G$.
The average of $h^2$ over a period is proportional to $J_1^2 + J_2^2$.

With $\Sigma = (q+r)/k$ and $\Delta = (q-r)/k$, spec 03 §0.3's formula becomes

$$
P^h_{22}(k) = \frac{324\,\pi^2}{k^3}\left(\frac{1+w^*}{5+3w^*}\right)^4\int_1^\infty\! d\Sigma\int_{-1}^{1}\! d\Delta
\left[\frac{(\Sigma^2-1)(1-\Delta^2)}{\Sigma^2-\Delta^2}\right]^2 \mathcal P_\zeta(q)\,\mathcal P_\zeta(r)\;\big(k_{\rm phys}^2\, I\big)^2 ,
$$
$$
I = \int_{z}^{z_{\rm init}} dz'\,\bar G_k(z,z')\,\frac{1+z}{1+z'}\,\frac{f(z')}{H(z')^2},\qquad q, r = \tfrac k2(\Sigma\pm\Delta).
$$

Only the variables have changed. The change was checked numerically with a smooth stand-in for the last three factors: the two forms agree to $5\times10^{-12}$. Averaging replaces $I^2$ by the $J_1^2+J_2^2$ form.
The weight vanishes at $\Sigma = 1$ and $\Delta = \pm1$, so the edges of the triangle region are quiet.

**PROPOSED.**
- **Store $J_1$, $J_2$ and both error estimates**, not only the sum of squares. From $|\delta J_i| \le e_i$, the sum is good to $2(|J_1|e_1 + |J_2|e_2) + e_1^2 + e_2^2$.
- **$J_2$ needs a small addition to `phase_groups.py`:** the same four phases, with the amplitudes combined differently. Since the phases and amplitudes are shared between groups (`phase-arrays` 01a), $J_2$ should cost less than $J_1$ did. **OPEN:** by how much.

**OPEN.** The factor $[(1+w^*)/(5+3w^*)]^4$ assumes that both transfer functions start at one $w^*$. Production starts each at its own depth, so each leg needs its own factor. On QCD this is worth up to
1.3 % of $P_h$, and $1.6\times10^{-5}$ or less once it is right ([`SOURCE-LATENESS.md`](SOURCE-LATENESS.md) §5). `handover` 31 decides where it is applied.

## 3. How late the integral runs

**DECIDED 2026-12-30:** lateness follows from the source. One chooses the narrowest width $\sigma$ in $\ln k$, and the redshift follows from it. The measurements are [`SOURCE-LATENESS.md`](SOURCE-LATENESS.md) §§1–4.

Lateness is given as $x = k/(aH)$ at $z_r$. The largest error in $P_h$ found on `QCD_Consistent`:

| spectrum | $x=10^3$ | $10^4$ | $10^5$ | $10^6$ |
|---|---|---|---|---|
| flat | 0.6 % | 0.1 % | < 0.1 % | < 0.1 % |
| $\sigma = 0.01$ | 15 % | 1.5 % | 0.7 % | 0.2 % |
| $\sigma = 10^{-3}$ | 57 % | 3.3 % | 1.1 % | 0.2 % |

**PROPOSED.**
1. **The rule:** stop at $x = 10^6$ or at $z = 3\times10^7$, whichever is later in time, and never below $z = 10^4$. It serves smooth and narrow spectra alike. It is not shown to be enough for $\sigma < 10^{-3}$, nor for narrow bumps at $k \lesssim 10^4$/Mpc.
2. **The policy is stored with the kernel and is part of its key,** with the $z_r(k)$ that it gave.
3. **The spectrum declares its narrowest width. `OneLoopIntegral` refuses a kernel that stops too early for it.** An object for the primordial spectrum does not exist yet.
4. **Two checks, and both are needed.** A second redshift must give the same average. The map of $1/c_s(z)$ must show no crossing still to come. The first alone is not enough on QCD: in one case $P_h$ stood still to 0.4 % over a decade in $x$ while it was 11 % low.

**DECIDED 2026-12-30:** the ripple that the steps in $H$ put into $G$ on `QCD_Cosmology` is left as it is. `QCD_Consistent` is the target, and has no such steps.

## 4. Interpolating $T$, and why not $G$

**PROPOSED:** $T$ is interpolated in $\ln p$ at 100 samples a decade. $G$ is not interpolated in $k$, because the output $k$ are ours to choose. The measurements are [`SOURCE-LATENESS.md`](SOURCE-LATENESS.md) §5a.

**How.** Take out the known phase first: $T_p = A_p\sin(pX + \delta_p)$, with $X = \int c_s\,d\tau$. What is left, $\ln A_p$ and $\delta_p$, is smooth, and a cubic follows it. Through horizon entry, interpolate $T$ itself at fixed $pX$, not at fixed redshift.

| samples a decade | 14 (production today) | 25 | 50 | **100** |
|---|---|---|---|---|
| largest error in $\ln A$, `QCD_Consistent` | $1.3\times10^{-2}$ | $1.3\times10^{-3}$ | $4.7\times10^{-5}$ | $2.5\times10^{-6}$ |

That is about 350 solves from $10^5$ to $3\times10^8$/Mpc. On $\Lambda$CDM 14 a decade is enough.

**OPEN.**
- **The range of $p$.** The tests covered $10^5$ to $3\times10^8$/Mpc. A flat spectrum needs $\Sigma$ to 60 or more, so $p$ up to about $30k$. The low end, $q \ll k$, is suppressed by the weight in §2, by how much is not measured.
- **Production's own objects.** The test used the scan's solutions. Production must give a phase group $\theta$, $\theta'$, the amplitude and its derivative at any $p$, on both sides of the hand-over, and the interpolation error must reach the declared error.
- **`QCD_Cosmology`.** Its steps in $H$ probably put a ripple into $T$ against $p$ too. That is an inference.

## 5. The resonance

**Where it is.** The time integral's phase is stationary when $k = c_s(z)\,(q+r)$, that is at $\Sigma = 1/c_s(z)$. In $q$ alone it is a different angle at each $|\mathbf q|$; in $(\Sigma, \Delta)$ it is a line of constant $\Sigma$, to leading order.
With a constant $c_s = 1/\sqrt3$ there is one line, $\Sigma = \sqrt3$. On QCD there is a band, because each $\Sigma$ resonates at its own time, and some resonate several times:

| epoch | $z$ | $1/c_s$ |
|---|---|---|
| QCD transition and just after | $10^{10}$ to $2\times10^{13}$ | up to 2.163 |
| $e^+e^-$ annihilation | $10^8$ to $2\times10^9$ | up to 1.833 |
| after annihilation | $3\times10^7$ down to $10^6$ | $\sqrt3$ to 1.735 |
| approach to equality | $10^6$ down to $10^4$ | 1.735 to 2.005 |

**In time it is solved.** The Levin integrator finds each zero of $\theta'$ before it integrates, and treats a window round it separately (`levin-phase-floor`). The guard that the [original design](resonance-scaffolding-v2/sigw-resonance-scaffolding.md) asks for in its §5.5 exists.

**In momentum nothing is built.** What makes it hard is not only the peak. When a triangle has crossed twice, the two contributions interfere, and the kernel ripples with $\Sigma$. At $k = 2\times10^6$/Mpc the ripple is 26 % rms with a period near 0.02;
at $3\times10^8$ it is 4 % with a period near $2\times10^{-4}$. That costs nodes, not accuracy, and is no reason to stop early.

**PROPOSED:** tabulate $\Sigma_{\rm res}(z) = 1/c_s(z)$ for each cosmology before any integral, and place the first panels from it: on the band, on its turning points and on $\sqrt3$. The method is §5.1 of the original design. No search in $q$ is needed.

**OPEN: a second feature, on the diagonal.** Where $G$ is still smooth and $q \approx r$, the group with phase $\theta_q - \theta_r$ hardly oscillates, which gives a ridge along $\Delta = 0$ (`[07-equal-momenta-difference-group-beats-at-zero-frequency]`).
The panels were tested only near the resonance, where 28 nodes in $\Delta$ were enough. Its width at large $\Sigma$ has not been looked at, and may need panels cut at $\Delta = 0$.

## 6. Panels, and how they are refined

**DECIDED 2026-12-30:** a stage between $T$, $G$ and `OneLoopIntegral` computes and stores the kernel on panels.

**The grid.** It is not uniform, but it is made of simple pieces: rectangles in $(\Sigma, \Delta)$, narrow near the resonance and wide elsewhere, each with the same Gauss–Legendre nodes. A panel that is not accurate enough is halved. The kernel on a panel is the polynomial through its nodes.

**When new nodes need new source integrals:**

| Why the node is added | New source integrals? |
|---|---|
| to resolve the kernel: the resonance, the ripples | **yes** |
| to resolve $\mathcal P_\zeta$, such as a narrow bump | **no**: the polynomial is evaluated at more points, and $\mathcal P_\zeta$ is known exactly |

**What the test showed** ([`panels.txt`](lateness/panels.txt), [`delta.txt`](lateness/delta.txt)):

| case | kernels kept | interpolated against direct, median / 95 % |
|---|---|---|
| $k = 2\times10^6$, $x = 10^5$ | 8,330 on 119 panels | $1.7\times10^{-4}$ / $8\times10^{-4}$ |
| $k = 3\times10^7$, $x = 10^6$ | at least 68,000, unfinished | not converged |

- The tolerance was loose, $10^{-3}$. A tighter one costs more panels.
- **The accuracy must be tested in $\Delta$ as well as in $\Sigma$.** The test looked only along $\Sigma$, and missed an error of $4\times10^{-3}$ in $\Delta$. 28 nodes there brought it to $7\times10^{-6}$; 14 did not.
- About half the kernels computed in the first case were thrown away when their panel was halved. Placing the panels well at the start is worth a factor of up to two.

**PROPOSED: refinement in rounds, run by the main process.**
1. The main process queues a $k$'s first panels on the existing `RayWorkPool`. Workers compute them and return plain results. The main process stores them, as it does now.
2. It checks each panel's error, which is cheap.
3. It halves the panels that fail and queues those as the next round, until all pass.

A restart finds the stored panels and goes on from there. **A panel is stored as one object holding its node values,** not as one row for each $(q,r)$. All the panels of one $k$ go to one shard, as `QuadSourceIntegral` and `OneLoopIntegral` rows do now.

**No new Ray actors are needed.** `Datastore` (one for each shard), `SerialPoolBroker` and `ProfileAgent` are actors; `ShardedPool` and `RayWorkPool` live in the main process, and no worker writes to the store. That stays as it is. The price is idle time while the last panels of a round finish, which several $k$ at once would hide.

**`OneLoopIntegral` never makes kernels.** If the panels are not accurate enough for a spectrum, it reports which ones, the main process runs another round, and the integral is repeated.

**OPEN.** What the test on a panel compares with, and against which tolerance, when the kernel must serve spectra not yet chosen. Whether the $J_i$ or $J_1^2 + J_2^2$ should be interpolated: only the second was tried.

**This replaces two parts of the original design:** the smooth partition into a band piece and a bulk piece (its §§5.2–5.4), and its loop that sums as it computes (§5.7). Its analysis of the resonance (§2, §5.1), of the edges and tail (§5.6) and its validation ladder (§7.2) still stand.

## 7. The momentum integral and the observable

**PROPOSED.**
- **`OneLoopIntegral`** reads the panels of one $k$, multiplies by the weight of §2 and by $\mathcal P_\zeta(q)\mathcal P_\zeta(r)$, and sums. Where $\mathcal P_\zeta$ has structure it adds points inside a panel. Its error combines the kernels' declared errors, the panels' interpolation error and the tail beyond the last panel.
- **The tail in $\Sigma$** needs an estimate for a flat spectrum: stopping at $\Sigma = 60$ leaves out $5\times10^{-4}$.
- **The response redshift leaves its key.** The key becomes the kernel set, the spectrum and the tolerances.
- **A study in $\sigma$** needs one set of kernels for each $k$, made for the smallest $\sigma$. After that $\sigma$ enters only through $\mathcal P_\zeta$.

**The observable is a separate layer.** **DECIDED 2026-09-07** (spec 03 §0.3): the stored spectrum is that of one polarisation, and $\Omega_{\rm GW}$ is built from it elsewhere. Once $k$ is deep inside the horizon,
$\Omega_{\rm GW}(z) = \tfrac1{24}(k/aH)^2\,\overline{\mathcal P_h}(z)$, and $\overline{\mathcal P_h}$ is carried to any later redshift by $G$'s known amplitude ([review](QCD-CROSSOVER-KERNELS-REVIEW.md) §3.3).
The sum over polarisations and the normalisation are to be checked against the known radiation result, $\Omega_{\rm GW} = 0.8222\,A^2$ for a flat spectrum of amplitude $A$.

**Two old issues on the stub's store rows** become part of this build: `[00-oneloop-factory-cannot-round-trip-a-row]` and `[02-oneloopintegral-is-a-ninth-keyed-object-type]`.

## 8. What happens to the existing objects, and what it costs

**PROPOSED:**

| Object | What becomes of it |
|---|---|
| `QuadSourceIntegral`, **the calculation** | **Kept: it is the engine of the kernel stage.** It splits the time range, builds the phase groups and calls Levin. It gains $T$ at any momentum (§4) and $J_2$ (§2). |
| `QuadSourceIntegral`, **the stored rows** | No longer made for every $(k,q,r)$ and redshift. Kept for a few triangles, because they hold the time dependence and the analytic check, and are what has been certified. |
| `QuadSource` | Not needed by the kernel stage, which builds the source from the interpolated $T$. **Retired only when the new stage reproduces existing `QuadSourceIntegral` values.** |
| `GkSource` | Needed at $z_r(k)$ and at the checking redshift, not on a grid of response redshifts. |

**The cost of a kernel stage,** for one $k$, at two integrals a kernel:

| | seconds an integral | 8,330 kernels | 68,000 kernels |
|---|---|---|---|
| as stored, before `phase-arrays` | 75 | 350 core-hours | 2,900 |
| **today's code** | **9.7** | **45** | **370** |
| with interpolation tables, not built | 3.3 | 15 | 125 |

- Today's figure is the mean of the six late rows in [`phase-arrays` log 01a](../../prompts/phase-arrays/logs/01a-share-values-between-the-groups.md) ($z \le 1.44\times10^8$). It includes the analytic check, 3 to 4 s, which a kernel does not need, and it counts $J_2$ at the full price of $J_1$. So it should come down.
- It counts only kernels that are kept, and takes these rows as typical.
- **The hard case is still too dear for many $k$.** On six processes 370 core-hours are about 60 hours.
- **What can still be gained** is in the [`phase-arrays` README](../../prompts/phase-arrays/README.md) §6. For the kernel stage, $G$'s values are the same for every kernel of one $k$, and could be shared.

**Levin stays the production method.** The scan's late-time form takes 0.02 to 0.05 s a kernel, but it has no error estimate, and its shortcut for the three fast phase groups was wrong by $1.5\times10^{-4}$ to $4\times10^{-3}$ of the total
on two QCD integrals ([`LEVIN-PROFILE.md`](levin-profile/LEVIN-PROFILE.md) §3).

## 9. How the accuracy is tested

**DECIDED 2026-12-30:** $10^{-4}$ in $P_h$ is a working target, not a ruling. What is reached, and what limits it, is measured and reported either way. It is the accuracy of the calculation on a given cosmology, not of the physical prediction:
the knot spacing chosen in `QCD_Consistent` alone moves some amplitudes by 0.4 %.

**PROPOSED:** four tests.

| # | Test | Needs |
|---|---|---|
| 1 | **An independent reference for $P_h$**, good to about $2\times10^{-5}$: flat spectra, and bumps down to the smallest $\sigma$ | nothing; can start now |
| 2 | **Production's $J_1$, $J_2$ against it**, on about 100 triangles, resonant ones among them, at $x = 10^4$ to $10^6$ | $J_2$; `handover` 30a, 30b and 31 |
| 3 | **$T$ interpolated in $\ln p$**, in production's own objects | §4 |
| 4 | **$P_h$ from end to end** against the reference, for several $k$ and widths | stages 1 to 3 |

**The reference.** The user wants it (2026-12-30). It has not been started.
- It refines [`source_lateness.py`](source_lateness.py), with nodes placed from $1/c_s(z)$, for six $k$, and a second run on fewer nodes to measure its error.
- **Settings:** the match at 1,000 radians per e-fold and a late step of $3\times10^{-5}$ give $2\times10^{-5}$ or better in nine shapes in exact radiation ([`kernels.txt`](lateness/kernels.txt)). The integral must also go beyond $\Sigma = 60$, or estimate the rest.
- **Those settings may not be enough on QCD.** At 1,000 radians per e-fold the shortcut for the fast groups was still off by 1.5 and $1.9\times10^{-4}$ of the total on the two QCD integrals tried (`LEVIN-PROFILE.md` §3). The next term of the end-point series is probably needed. This is to be settled first.
- **Time:** I estimated three hours, detached and registered. That was before the counts of §6, and is likely to be low at high $k$.
- **Placing nodes evenly is not enough for narrow bumps:** at $3\times10^7$/Mpc the last doubling still moved $P_h$ by up to $3.7\times10^{-3}$.

## 10. The order of the work

**DECIDED 2026-12-24:** the averaged pair first, then the resonance map, then the momentum integral. **PROPOSED:** what was learned since, fitted round it:

1. **The reference** (test 1). It uses production's cosmology, but none of its $T$, $G$ or source integrals, so it need not wait for `handover`.
2. **The averaged pair** $J_1$, $J_2$ at one late redshift, then test 2. After `handover` 30a, 30b and 31, which change the values of $T$ and $G$.
3. **The resonance map**, for each cosmology.
4. **$T$ at any momentum**, then test 3.
5. **The kernel stage**: panels, rounds, storage. Its cost is measured on one easy and one hard $k$ before a build is planned.
6. **`OneLoopIntegral`**, then test 4, and the original design's validation ladder.
7. **The observable layer.** Then `QuadSource` can go.

## 11. Questions for the user

1. **The existing objects** (§8), and **refinement in rounds** by the main process (§6): are these agreed?
2. **The lateness rule** (§3): is $x = 10^6$ or $z = 3\times10^7$, not below $z = 10^4$, agreed as the starting point?
3. **The smallest $\sigma$** that the reference should cover. I suggested 0.01.
4. **The output $k$.** Their range and density set the total cost, and were chosen for another purpose (`[04-the-production-k-grid-was-chosen-for-a-pbh-spike]`).

## 12. The other documents here

| Document | What it is for |
|---|---|
| [`SOURCE-LATENESS.md`](SOURCE-LATENESS.md) | the measurements behind §§3–6: lateness, convergence, the interpolation of $T$, the panels |
| [`DESIGN-REVIEW-AND-DAMPING.md`](DESIGN-REVIEW-AND-DAMPING.md) | a review of this design (2026-12-31), and a test of what damping of the scalar modes does to the ripple, the lateness and the cost. Nothing in it is decided |
| [`levin-profile/LEVIN-PROFILE.md`](levin-profile/LEVIN-PROFILE.md) | where a source integral spends its time; Levin against the scan's late-time form |
| [`QCD-CROSSOVER-KERNELS-REVIEW.md`](QCD-CROSSOVER-KERNELS-REVIEW.md) | the derivation of the average (§3), and a review of arXiv:2609.29078 |
| [`ACCURACY-COMPARISON.md`](ACCURACY-COMPARISON.md) | the accuracy of our source integral and of that paper's |
| [`sigw-resonance-scaffolding.md`](resonance-scaffolding-v2/sigw-resonance-scaffolding.md) | the original design of the momentum integral; §6 above says which parts still stand |
| [`prompts/phase-arrays/`](../../prompts/phase-arrays/README.md) | the campaign that made the source integral faster, and what could follow |
| [spec 03](../spec/03-source-term.md) §0.3 | the signed-off formula |
