# A review of the one-loop design, and what damping of the scalar modes does to it

**Date:** 2026-12-31 · **Tree:** `claude/happy-lumiere-d2c743` at `570f9b8c3` plus the script below · **Author:** Claude Fable 5.2 ·
**Status:** a review of [`ONE-LOOP-DESIGN.md`](ONE-LOOP-DESIGN.md) asked for by the user, and one measurement that came out of it. No production file changed. Nothing here is decided.

Every part is marked:

- **MEASURED**: a number from a script in this folder.
- **ESTIMATED**: my arithmetic, or an extrapolation from someone else's measurement. Not run.
- **PROPOSED**: my recommendation. The user has not ruled on it.

**Script.** [`source_lateness_damping.py`](source_lateness_damping.py), outputs in [`lateness/`](lateness/): `damping-check.txt`, `damping.txt`, `damping-ripple.txt`, `damping-panels.txt`.
It reuses [`source_lateness.py`](source_lateness.py) and [`source_lateness_panels.py`](source_lateness_panels.py), which are untouched.

## The answers

**1. Is the design sound?** Yes, in its three ideas: the averaged pair $J_1^2+J_2^2$ at one late redshift, a kernel that does not know the spectrum, and a resonance located from $1/c_s(z)$ before anything is integrated. I would build on it.

**2. What does it not consider?** Six things (§1). The two that matter most:
- **The kernel is stored as a squared modulus, so the number of kernels grows roughly in proportion to $k$** (§2).
- **Everything that makes the design expensive happens after the scalar modes would, physically, have been damped away** (§3, §4). No document here mentions dissipation of the scalar modes.

**3. What does damping do?** **MEASURED**, on `QCD_Consistent`, with a crude model of neutrino and photon diffusion (§4):
- A flat spectrum falls by 18 % at $k = 2\times10^6$/Mpc, 7 % at $10^5$, 3 % at $3\times10^7$ and 0.5 % at $3\times10^8$. A narrow bump on the resonance falls to a third or less at $2\times10^6$ and $3\times10^7$.
- The fast ripple of the kernel disappears.
- $P_h$ is within 0.1 % of its final value by $x = 10^4$ at every $k$ and width tried. Without damping some cases need $10^6$ to $10^7$.
- The panel test of `SOURCE-LATENESS.md` §5a keeps 630, 840 and 2,100 kernels at $k = 2\times10^6$, $3\times10^7$ and $3\times10^8$, where it kept 8,330 and more than 68,000 (unfinished) at the first two.

**4. What does a spectrum cost?** **ESTIMATED** (§5). As the design stands: a few hundred core-hours for a lognormal bump on $\Lambda$CDM, and a few thousand for the QCD transition, with a range of 1,500 to 24,000. With damping, the QCD case is a few hundred to about a thousand.

**5. Is the split by crossing of §2 still needed?** **PROPOSED:** not now. With damping it is not needed at any $k$ tested. Without damping it is, at high $k$. The design should leave room for it (§6).

**6. What does flexibility at low $k$ need?** **PROPOSED:** a wider interface for $T$ and $G$, not a different panel scheme. Below $k \approx 2\times10^4$/Mpc the ripple is slow, but the single-fluid transfer function is wrong at the 10 % level (§6).

## 1. The review

**What is strong.**
- The averaged pair is exact in the Liouville–Green form and removes the grid of response redshifts.
- Structure in $\mathcal P_\zeta$ costs quadrature points, not source integrals.
- A check with two redshifts was shown to be necessary and not sufficient on QCD, and the map of $1/c_s(z)$ supplies what it lacks.
- Most of the gaps I looked for are already marked OPEN.

**What does not seem to have been considered.**

| # | Weakness | Where |
|---|---|---|
| 1 | Interpolating $J_1^2+J_2^2$ on panels makes the number of kernels grow roughly as $k$. The original design's §9 says to sum complex amplitudes, not squared moduli. | §2 |
| 2 | The late regime that sets the lateness rule and the cost is where a single perfect fluid is least physical: the matter weighting of $c_s^2$, diffusion damping, and neutrinos. | §3, §4 |
| 3 | The cost of one integral was not measured where the nodes are. The six rows behind 9.7 s have $\Sigma$ = 2, 2, 24.5, 1.08, 1.08 and 300. In `panels.txt` 111 of 119 panels, and 237 of 245, lie in $\Sigma$ from 1.72 to 1.9. | `phase-arrays` log 01a |
| 4 | $J_2$ is counted at the full price of $J_1$. For each phase group they are the imaginary and real parts of one complex integral, and the driver already solves its collocation system in complex form (`AdaptiveLevin/levin_quadrature.py`, near line 3208). **ESTIMATED**: $J_2$ should be nearly free. Not prototyped. | design §2, §8 |
| 5 | The count behind "45 core-hours" is a lower bound: tolerance $10^{-3}$, $\Sigma \le 3.2$, $x = 10^5$, 14 nodes in $\Delta$. The design's own rule asks for $x = 10^6$ at that $k$, $\Sigma$ to 60 or more, and a target of $10^{-4}$. | design §6, §8 |
| 6 | A set of kernels has no declared coverage in $(\Sigma,\Delta)$. A bump needs only a small region round $\Sigma = 2k_*/k$, and its infrared tail needs $\Sigma$ far above 60. Coverage belongs in the key beside lateness. | design §3, §7 |

**Smaller points.**
- Levin's declared errors are conservative by two to five orders ([review](QCD-CROSSOVER-KERNELS-REVIEW.md) §5.2). Summed as bounds over $10^4$ to $10^5$ kernels they will not give a usable error for $P_h$.
- Nested nodes would reuse the kernels that are now thrown away when a panel is halved, about half of those made.
- The factor $c_*(w^*)$ for each leg should be applied in `OneLoopIntegral`, not stored in the kernel. Then what `handover` 31 decides does not invalidate stored kernels.
- The reference of the design's §9 shares the spec and the cosmology with production. It cannot catch an error in either on a background where $w$ varies.
- On $\Lambda$CDM the kernel does not depend on $k$ at fixed $x$, up to corrections of order $(1+z_{\rm eq})/(1+z_r)$. One set of kernels would serve every $k$ for $\sigma \ge 0.01$. The design computes a set for each $k$.

## 2. Why the kernel ripples, and what a split by crossing would do

**The ripple.** Near the band the kernel is $|w|^2$ with $w = \int A\,e^{i\Psi}\,d\tau$ and $\Psi' = k\,(1 - c_s\Sigma)$ in conformal time. A triangle that crosses the resonance twice has two stationary points, so

$$
|w|^2 = |a_1|^2 + |a_2|^2 + 2|a_1a_2|\cos(\Psi_1 - \Psi_2), \qquad \frac{d(\Psi_1-\Psi_2)}{d\Sigma} = -k\,\Delta X ,
$$

where $\Delta X$ is the sound horizon $\int c_s\,d\tau$ that elapses between the two crossings. The second relation is exact, because each $\Psi_j$ is taken at a stationary point. **The period in $\Sigma$ is $2\pi/(k\,\Delta X)$.**

It accounts for the three periods in [`ripple.txt`](lateness/ripple.txt):

| $k$ [1/Mpc] | period | $\Delta X$ [Mpc] | which is |
|---|---|---|---|
| $2\times10^6$ | 0.02 | $1.6\times10^{-4}$ | the sound horizon at $z \approx 1$ to $2\times10^9$: annihilation |
| $3\times10^8$ | $2\times10^{-4}$ | $1.0\times10^{-4}$ | the same |
| $2\times10^6$, at $x = 10^6$ only | $1.1\times10^{-5}$ | 0.29 | the sound horizon at the stopping redshift: the end-point term |

**Why panels struggle.** A polynomial needs a few nodes for each period. The number of periods across the band is its width times $k\,\Delta X/2\pi$: about 4, 70 and 700 at $k = 2\times10^6$, $3\times10^7$ and $3\times10^8$. A tighter tolerance does not help.

**What a split would do.** **PROPOSED, not built or tested.** A piece of the time integral that holds one stationary point carries one fast phase, and that phase is known from the tables of $\tau$, $X$ and $1/c_s$. Divided out, what is left varies on the scale of $c_s(z)$ and not of $1/k$.
- The phase that is divided out need not be exact, only reproducible: the same phase is multiplied back.
- The ripple is then made analytically, when the pieces are summed and squared.
- The pieces are also smooth in $\ln k$, so kernels could be interpolated in $k$.

**What it costs.**
- One piece for each stretch over which $1/c_s(z)$ rises or falls, not one for each epoch: an epoch is crossed on the way up and on the way down. On `QCD_Consistent` that is five to eight pieces.
- The pieces need smooth windows in time. A hard cut leaves end-point terms that oscillate.
- Where two stationary points merge, at $\Sigma = 2.163$ and 1.833, the structure has a width of order $k^{-2/3}$ and needs its own refinement.
- At low $k$ there are too few oscillations between crossings for a clean split, and the plain scheme stays.
- In code: a window on the amplitudes in `phase_groups.py`; several shorter integrals for each kernel (**ESTIMATED** at 1.2 to 1.5 times the work); panels that hold a complex number for each piece and are cut at the edges of the band; a phase function that is part of the key.
- One test is free: the windows sum to the unsplit integral exactly.

**ESTIMATED**: about half as much work again as the kernel stage.

## 3. The physics that the late regime leaves out

**The matter weighting of $c_s^2$** (`[00-the-matter-weighting-of-cs2-is-p-over-rho]`, left alone by the user's decision). Three candidates near equality:

| | $c_s^2$ | $1/c_s$ at $z = 10^6$ | at $z = 10^4$ |
|---|---|---|---|
| the code | $\tfrac13\,\rho_r/(\rho_r+\rho_m)$ | 1.7350 | 2.005 |
| one adiabatic fluid, $dp/d\rho$ | $\tfrac13\big/(1 + 3\rho_m/4\rho_r)$ | 1.7343 | 1.94 |
| the photon–baryon plasma | $\tfrac13\big/(1 + 3\rho_b/4\rho_\gamma)$ | 1.7326 | 1.79 |

- The third is the physical one. Cold dark matter takes no part in the oscillation. It adds a part of the potential that does not oscillate, of relative size about $(\rho_c/\rho_r)\ln x$, which no single-fluid equation gives.
- The code's choice makes the fourth row of the design's resonance map, and sets how fast the coherence at $\Sigma = \sqrt3$ ends: about five times faster than the photon–baryon drift at $z = 10^6$.
- It matters only where the integral reaches $z \lesssim 10^7$.

**Diffusion.** A species that is coupled, but not perfectly, gives the fluid a shear viscosity $\eta$, and an acoustic mode of momentum $p$ falls as $e^{-p^2/k_D^2}$ with

$$
k_D^{-2}(\tau) = \int \frac{2\,\eta}{3\,a\,(\rho+p)}\,d\tau, \qquad \eta = \tfrac{16}{45}\,\rho_\gamma t_\gamma + \tfrac{4}{15}\,\rho_\nu t_\nu .
$$

This is a diffusion length, not an optical depth. An optical depth says only when a species stops being a fluid at all. Jeong, Pradler, Chluba and Kamionkowski ([arXiv:1403.3697](https://arxiv.org/abs/1403.3697)) give:

| epoch | $k_D$ [1/Mpc] | set by |
|---|---|---|
| before neutrinos decouple, $T > 1.5$ MeV | $5\times10^4\,(T/{\rm MeV})^{2.7}$ | neutrinos |
| from there to $T \approx 2$ keV | about $10^5$ | neutrinos, already decoupled |
| below 2 keV | falls | photons |

**So every one of production's $k$ is damped by neutrinos**, long before the late resonances. **A correction to what I first said in this review:** I named photon diffusion at $x \approx 10^4$ to $10^5$. In production's range it is neutrinos, at $x \approx 40$ to 1,000.

**In the literature.** Yu and Wang ([arXiv:2405.02960](https://arxiv.org/abs/2405.02960)) put the envelope on $\Phi$ and find the induced spectrum cut to 0.3 to 0.5 of its undamped value near nanohertz frequencies. Zhang, Zhou and Chang ([arXiv:2208.12948](https://arxiv.org/abs/2208.12948)) treat free-streaming neutrinos at second order and find about 30 % at low frequency. I have read summaries of the three papers, not checked their derivations.

**Three ways to model it.**
1. **An envelope** on the oscillating part of $T_p$, as Yu and Wang.
2. **A friction term** $4\eta\,p^2/[3a(\rho+p)]$ in the equation for $T_p$. It fits the Liouville–Green form: the amplitude gains the envelope, and the derivative terms of the source come out consistently. It needs one table of $k_D^{-2}(z)$ for each cosmology. §4 does this.
3. **A Boltzmann hierarchy.** Far more than the production range needs.

**Neutrinos need no fluid of their own in production's range.** They enter as the viscosity above. A separate treatment is needed only for $k \lesssim 2\times10^4$/Mpc, which enter the horizon after neutrinos decouple. There they stream freely, and a fluid closure would be wrong: it needs anisotropic stress, a truncated hierarchy, and the damping term in the tensor equation.

## 4. The damping test

### 4.1 What was computed

Each transfer function gets the friction $2p^2\,dD/dN$, with $D = 1/k_D^2$ and $N = -\ln(1+z)$. The tensor equation is not changed.
- **Neutrinos:** the fit above, joined smoothly to $10^5$/Mpc.
- **Photons:** $k_D = 4.06\times10^{-6}\,(1+z)^{3/2}$/Mpc, the radiation-era diffusion length with the electrons of the baryons only. **ESTIMATED** by me; it meets the paper's $10^5$/Mpc at 2 keV.
- **$T(z)$** is `QCD_Consistent`'s.

Where a mode dies, $p^2D = 1$:

| $p$ [1/Mpc] | $10^3$ | $10^4$ | $10^5$ | $2\times10^6$ | $3\times10^7$ | $3\times10^8$ | $10^{10}$ |
|---|---|---|---|---|---|---|---|
| $T$ | 92 eV | 430 eV | 0.31 MeV | 3.9 MeV | 10.7 MeV | 25 MeV | 92 MeV |
| $p/(aH)$ | 1,170 | 2,530 | 28 | 44 | 240 | 1,000 | 8,500 |
| by | photons | photons | neutrinos | neutrinos | neutrinos | neutrinos | neutrinos |

**Checks** ([`damping-check.txt`](lateness/damping-check.txt)), all **MEASURED**:

| check | result |
|---|---|
| with the damping off, against `source_lateness.py` | no difference, to the last bit |
| the late form against a direct solve of the damped equations, 7 triangles, $x$ from 200 to 3,000 | $1.5\times10^{-5}$ or better |
| the envelope of $T_p$ against $e^{-p^2D}$, $p \ge 5\times10^6$ | a few per cent, while the friction is well below the oscillation rate |
| the same, $p = 1.5\times10^5$ to $10^6$ | **it does not hold**: 0.035 against $1.2\times10^{-4}$ at $p = 3\times10^5$ |

The last row is not an error of the script. These modes are damped within a few oscillations of horizon entry, where the friction exceeds the oscillation rate, and a friction term then damps less than an envelope would. It is also where the diffusion picture itself fails.

### 4.2 $P_h$

**MEASURED** ([`damping.txt`](lateness/damping.txt)): $P_h$ with the damping over $P_h$ without, both at the stop. 9,180 triangles for each $k$, or 3,120 on a narrow bump.

| spectrum | $k = 10^3$ | $10^4$ | $10^5$ | $2\times10^6$ | $3\times10^7$ | $3\times10^8$ |
|---|---|---|---|---|---|---|
| flat | 0.991 | 1.009 | 0.930 | **0.820** | 0.974 | 0.995 |
| bump $\sigma = 0.5$, $k = k_*$ | 0.990 | 0.997 | 0.921 | **0.789** | 0.968 | 0.994 |
| bump $\sigma = 0.1$, $k = 2k_*/\sqrt3$ | 0.993 | 0.995 | 0.823 | **0.686** | 0.911 | 0.992 |
| bump $\sigma = 0.01$, $k = 2k_*/\sqrt3$ | 0.969 | 0.979 | 0.794 | **0.317** | **0.318** | 0.963 |
| bump $\sigma = 10^{-3}$, $k = 2k_*/\sqrt3$ | 1.029 | 0.934 | 0.920 | **0.296** | **0.172** | 0.822 |
| bump $\sigma = 0.1$, $k = 0.3\,k_*$ | 1.000 | 1.070 | 1.310 | 1.000 | 1.000 | 1.000 |

- **The flat spectrum** follows the rule of `SOURCE-LATENESS.md` §2, that stopping at $x$ costs about $5.6/x$: it gives 13 %, 2.3 % and 0.6 % at the three largest $k$, against 18 %, 2.6 % and 0.5 % measured.
- **Production's grid was set for a solar-mass spike near $k = 2\times10^6$/Mpc** (`[04-the-production-k-grid-was-chosen-for-a-pbh-spike]`). That is where the damping is strongest.
- **The last row, and all of $k = 10^5$, are the least reliable.** Their legs sit at $p \approx 10^5$ to $10^6$, where §4.1's last check fails. The rise of 31 % comes from a source that is cut off as $k$ enters the horizon, and how sharply it is cut is a property of the fit.

### 4.3 Lateness

**MEASURED**: the first $x$ of the scan's grid from which $P_h$ stays within 0.1 % of its own final value, the worst over the spectra of [`damping.txt`](lateness/damping.txt).

| | $k = 10^3$ | $10^4$ | $10^5$ | $2\times10^6$ | $3\times10^7$ | $3\times10^8$ |
|---|---|---|---|---|---|---|
| without damping | $2\times10^4$ | $10^5$ | $2\times10^5$ | $10^6$ | $2\times10^6$ | $10^7$ |
| with damping | $2\times10^3$ | $4\times10^3$ | $10^4$ | 100 or less | 400 | $2\times10^3$ |

At $k = 10^5$ the neutrinos leave $e^{-1}$ of the mode, and it lives until the photons end it. That is why it is the latest.

### 4.4 The ripple and the panels

**MEASURED** ([`damping-ripple.txt`](lateness/damping-ripple.txt)): $|w|^2$ along $q = r$, 241 points, its rms about a cubic in $\Sigma$ and how often it crosses the cubic.

| $k$, range of $\Sigma$ | without | with |
|---|---|---|
| $2\times10^6$, 1.74 to 1.80 | 0.27, 8 crossings | 0.00, 4 |
| $3\times10^7$, 1.74 to 1.80 | 0.25, 81 | 0.05, 5 |
| $3\times10^8$, 1.74 to 1.80 | 0.17, 17 (too few points to follow it) | 0.07, 4 |
| $3\times10^8$, 1.90 to 2.10 | 0.81, 4 | 0.81, 4 |

A cubic is crossed four or five times by anything smooth, so what is left with damping is not a ripple. The last row is the QCD crossing itself, which comes before the damping and does not change.

**MEASURED** ([`damping-panels.txt`](lateness/damping-panels.txt)): the test of `SOURCE-LATENESS.md` §5a, unchanged but for the damping. Tolerance $10^{-3}$, $\Sigma$ to 3.2, 14 nodes in $\Delta$.

| $k$ | kernels kept, without | with | narrowest panel, with |
|---|---|---|---|
| $2\times10^6$ | 8,330 on 119 panels | **630** on 9 | 0.15 |
| $3\times10^7$ | more than 68,000, unfinished | **840** on 12 | 0.037 |
| $3\times10^8$ | not tried | **2,100** on 30 | 0.0094 |

- All three finish, with no panel left over.
- At $3\times10^7$ the interpolant is still off by $5\times10^{-3}$ at the 95th percentile, as it was without damping. That is probably the 28 nodes in $\Delta$ that `delta.txt` found necessary there. `delta` was not run again.
- At $3\times10^8$ one of 300 test points is off by 0.14.

**A rule for the number of ripples. ESTIMATED.** $\Delta X$ cannot exceed the sound horizon at which the source dies, $x_D/(\sqrt3\,k)$, so the period is at least $11/x_D$, and the QCD band, 0.43 wide, holds at most $0.04\,x_D$ periods. Above $k = 10^6$/Mpc the fit gives $x_D \approx 44\,(k/2\times10^6)^{0.63}$. That is at most 40 periods at $3\times10^8$, where 17 of the 30 panels lie in the band, and several hundred near $10^{10}$. Nothing above $3\times10^8$ was run.

### 4.5 What the test does not show

- **$k_D$ is uncertain at order one** near decoupling, where the neutrino mean free path has passed the wavelength. That would dominate any error budget, far above $10^{-4}$.
- **Left out:** the anisotropic stress that the same viscosity gives; free-streaming neutrinos, so every $k$ below about $2\times10^4$/Mpc; the damping term in the tensor equation; and electron–positron pairs in the photon diffusion length, which make it shorter above $z \approx 10^8$.
- **The scan's own limits:** differences below about 0.3 % are not resolved (`SOURCE-LATENESS.md` §1). The nodes on narrow bumps were not doubled.
- **`QCD_Consistent` only.** On $\Lambda$CDM the same $D(z)$ would apply, but that model has no thermal history to give it a meaning.
- **Production was not run.** Whether Levin, the phase groups and the exact phase accept a friction term was not looked at.

## 5. What a spectrum costs

**ESTIMATED** throughout. Two prices for a kernel: the design's 19.4 core-seconds (two integrals at 9.7 s), and 6.5 s if $J_2$ shares $J_1$'s solve and the analytic check is dropped. $\Lambda$CDM has not been timed since `phase-arrays`; I take 3 to 6 s. $T$, $G$ and the final sum are tens of core-hours at most.

| case | assumptions | kernels | core-hours at 19.4 s | at 6.5 s |
|---|---|---|---|---|
| (i) lognormal bump, $\Lambda$CDM | $\sigma \ge 0.1$, 40 $k$, $x = 10^4$, 6,000 kernels a $k$ | $2.4\times10^5$ | 1,300 | 200 to 400 |
| (ii) QCD, the design as written | 50 $k$, the $x = 10^6$ rule, the ripple resolved | $4\times10^6$ | 24,000 | 8,000 |
| (ii) QCD, a smooth spectrum to $10^{-3}$ | 50 $k$, 17,000 to 34,000 kernels a $k$ | 0.9 to $1.7\times10^6$ | 4,600 to 9,200 | 1,500 to 3,000 |
| (ii) QCD, $k \le 3\times10^7$ only | 36 $k$, as written | $8\times10^5$ | 4,300 | 1,400 |
| **(ii) QCD, with damping** | 50 $k$, 4,000 kernels a $k$ | $2\times10^5$ | 1,100 | 360 |

- **Case (i)** is really a validation run. The closed form of Kohri and Terada gives the same answer to about $10^{-3}$ in seconds, and one set of kernels, about 10 core-hours, would serve every $k$.
- **Case (ii) as written** rests on kernels growing as $k^{0.8}$, a line through two points, one of them unfinished. The top decade of $k$ is about 80 % of it.
- **With damping**, 4,000 a $k$ is §4.4's 630 to 2,100 with allowance for 28 nodes in $\Delta$, $\Sigma$ to 60 and a tighter tolerance. The integrals are also shorter: the stored code took 14 s at $x \approx 100$ against 85 s at $x \ge 10^4$ for $k = q = r = 2\times10^6$ ([`levin_times.txt`](lateness/levin_times.txt)). That is not in the table.
- Interpolation tables (`phase-arrays` README §6) would roughly halve the last column.

The design's step 5, the cost measured on one easy and one hard $k$ before a build is planned, is the right gate. I would add to it a $\Lambda$CDM timing and a triangle in the band.

## 6. Proposals

All **PROPOSED**.

1. **Decide the damping first.** It changes the lateness rule, the number of kernels, whether §2's split is needed, and the answer itself by up to 18 % for a flat spectrum. It is a decision about the physical model, so it is the user's.
2. **If it is taken up, make it a property of the transfer function's model**: a table of $k_D^{-2}(z)$, which may be zero, in $T$'s key. Then the undamped calculation remains available, for comparison with the literature and for other cosmologies.
3. **Lateness becomes "both legs are dead"**, for each triangle, with the design's rule in $x$ as the fallback where there is no damping.
4. **Do not build the split by crossing now. Leave room for it:**
   - a stored kernel that can hold more than one segment of time;
   - a budget of kernels for each $k$, and a report of the ripple's density when it is exceeded, so that the plain scheme fails loudly.
5. **For low $k$ and for spectra made by hand, widen the interface of $T$ and $G$**, so that the kernel stage does not depend on how they were made:
   - a leg that has a smooth part and an oscillating part at once. Today it is one or the other over a given range, so this needs more phase groups;
   - $\Phi$ and $\Psi$ separately in the source;
   - a damping term in $G$.
6. **The cheapest next measurements:** `delta` with damping at $k = 3\times10^7$; the panel test above $3\times10^8$; one production source integral with a friction term.

## 7. Reproduction

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_damping.py check
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_damping.py ripple
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_damping.py spectra
PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_damping.py panels
```

About ten seconds, one minute, five minutes and one minute on the laptop, with eight processes. Each needs a C compiler, `cc`. None needs Ray or a datastore.
