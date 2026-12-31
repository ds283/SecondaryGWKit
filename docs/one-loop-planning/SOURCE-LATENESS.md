# How late must the source time integral run?

**Date:** 2026-12-30 · **Tree:** `consistent-eos-03` at `5bc255c84` plus the script below ·
**Author:** Claude Opus 5.6 · **Status:** measurement and a proposal, for the user to choose from. No production
file changed. It bears on `[06-time-integrals-must-reach-late-resonances]` and on the late redshift that
`handover` 31b waits for ([`OPEN_ISSUES.md`](../OPEN_ISSUES.md) §1.25).

**The design that these measurements led to is [`ONE-LOOP-DESIGN.md`](ONE-LOOP-DESIGN.md)** (2026-12-31). Read that first.

"Late" is measured by $x = k/(aH)$ at the redshift $z_r$ where the source integral stops. In the radiation era
$z_r \approx 4.6\times10^5\,(k\,\mathrm{Mpc})/x$, to about 10 % on QCD. $\Sigma = (q+r)/k$. A bump is
$\mathcal P_\zeta \propto \exp[-\ln^2(p/k_*)/2\sigma^2]$.

## The answers

**1. Does the lateness depend on the source?** Yes, and on one property of it: the width in $\ln k$ of the
narrowest feature in $\mathcal P_\zeta$. The table gives the largest error in $P_h(k)$ found on `QCD_Consistent`,
over six $k$ from $10^3$ to $3\times10^8$/Mpc and every placement of the bump that was tried (§2).

| spectrum | $x=400$ | $10^3$ | $4\times10^3$ | $10^4$ | $10^5$ | $10^6$ |
|---|---|---|---|---|---|---|
| flat | 1.4 % | 0.6 % | 0.2 % | 0.1 % | < 0.1 % | < 0.1 % |
| bump, $\sigma = 0.5$ | 2.0 % | 0.7 % | 0.2 % | 0.1 % | < 0.1 % | < 0.1 % |
| bump, $\sigma = 0.1$ | 3.7 % | 1.3 % | 0.2 % | 0.3 % | < 0.1 % | < 0.1 % |
| bump, $\sigma = 0.01$ | 47 % | 15 % | 5 % | 1.5 % | 0.7 % | 0.2 % |
| bump, $\sigma = 10^{-3}$ | 97 % | 57 % | 11 % | 3.3 % | 1.1 % | 0.2 % |
| bump, $\sigma = 10^{-4}$ | 98 % | 68 % | 73 % | 11 % | 11 % | 1.0 % |

**2. What does the QCD transition need, with a smooth primordial spectrum?** Only $x \approx 10^3$ for 1 %, the same as
$\Lambda$CDM (0.6 % there too). The resonances during the transition and during $e^+e^-$ annihilation are real and
large in single triangles, but they are narrow in $\Sigma$, and the integral over $q$ and $r$ leaves little of the late ones.

**3. What does a narrow bump need?** For $\sigma \le 0.01$, one to three decades more. It matters only for $k$ near the peak,
where $2k_*/k$ lies in the band of $1/c_s$, from $\sqrt3$ to 2.16 on QCD. At $k = 0.3\,k_*$ the bumps tried ($\sigma$ from 0.1 to 1) are within 0.7 % by $x = 400$.

**4. How accurate can the result be?** Lateness and the momentum integral need not limit it at 0.3 %, or at 0.1 %. In exact radiation the
momentum integral converges to a few parts in $10^8$. On `QCD_Consistent`, for a flat spectrum, it converges to about $10^{-4}$ in the
nodes, and there stopping at $x = 10^5$ or later costs no more than that (§5).

**5. Does comparing two redshifts prove that the integral ran late enough?** **No, not on QCD.** For
$k = 3\times10^7$, $\sigma = 10^{-4}$, $P_h$ stands still to 0.4 % from $x = 10^4$ to $10^5$ while 11 % low, then
reaches its final value by $x = 10^6$, as annihilation ends. This is the check that
[`QCD-CROSSOVER-KERNELS-REVIEW.md`](QCD-CROSSOVER-KERNELS-REVIEW.md) §3.2 proposes. It is necessary, not sufficient.

**6. Can it run too late?** Matter–radiation equality did no harm where it was tried, $k = 10^3$ and $10^4$/Mpc. The direct
solution was carried to $z = 300$ ([`late.txt`](lateness/late.txt)), and $J_1^2+J_2^2$ stays constant except for steps of up to 1.8 % at each shape's own crossing.

## 1. What was computed

[`source_lateness.py`](source_lateness.py), outputs in [`lateness/`](lateness/). For each $(k,q,r)$ it follows
$|w|^2$, the quantity that $J_1^2+J_2^2$ gives, as a function of the time at which the source is cut off. It uses the full source
term, with $T_q$, $T_r$ and the integral solved together until all of them oscillate at 100 radians per e-fold. After that, $T$ is
in Liouville–Green form and the four phase groups are treated separately. $P_h(k)$ then follows from spec 03 §0.3's integral, over
16,920 triangles per $k$, or 1,272 to 3,120 placed on a narrow bump.

| check | result |
|---|---|
| $\lvert w\rvert^2$ in exact radiation, against Kohri and Terada's closed form, 11 shapes, one of them on the resonance | $1.5\times10^{-3}$ or better |
| late amplitude on `QCD_Consistent`, against the store of `qcd-consistent-eos` 04, 9 triangles | $2.6\times10^{-3}$ or better |
| flat spectrum in radiation, late | 19.724, against $24\times0.8222 = 19.73$ |
| doubling the nodes, flat spectrum, 3 cases | $2.6\times10^{-3}$ or better |

At $q=r=k=10^5$/Mpc the amplitude is 0.9 % below the earlier direct solution's. Most of that is where $T$ starts, which
moves the level by about as much; the ratio to the late value, which is all that is used here, does not move with it.
**In the tables of this scan, differences below about 0.3 % are not resolved.** That is the scan's settings, not a limit of the
method (§5): its nodes, and its kernels, which are good only to about $10^{-3}$ at late times. The nodes on narrow bumps were not doubled, so their figures are less certain.

## 2. By spectrum

[`worst.txt`](lateness/worst.txt) is the table above with $\Lambda$CDM beside it; [`spectra.txt`](lateness/spectra.txt) and
[`band.txt`](lateness/band.txt) have each case.

- **Smooth spectra.** For a flat spectrum the error is at most about $5.6/x$ up to $x = 10^3$, on both backgrounds and at every $k$ tried. At $x = 400$, the
  published choice of [`ACCURACY-COMPARISON.md`](ACCURACY-COMPARISON.md) §2b, the flat spectrum is 0.8 to 1.4 % low.
- **Narrow bumps.** The kernel's peak sharpens as the integral runs on, so a bump narrower than the peak feels every
  later contribution. The growth stops where $c_s$ has drifted far enough from $1/\sqrt3$ to end the coherence. That is why
  lateness does not grow without limit as $\sigma \to 0$, and why it depends on $k$: on $\Lambda$CDM, $\sigma = 10^{-4}$ needs
  $x = 4\times10^3$ at $k = 10^3$/Mpc and $10^5$ at $3\times10^8$.
- **No simple law in $\sigma$ was found** that is safe on QCD, so §4 proposes a table and not a formula.
- **The placements are a sample.** On QCD the bumps with $\sigma \le 0.01$ sat at $2k_*/k$ = 1.72, $\sqrt3$, 1.74, 1.76, 1.8, 1.9 and 2.0
  ($10^{-4}$ at $\sqrt3$ only). The worst case between them may be larger.

## 3. When the late contributions arrive

On `QCD_Consistent`, a triangle resonates when $1/c_s(z) = \Sigma$:

| epoch | $z$ | $1/c_s$ |
|---|---|---|
| QCD transition and just after | $10^{10}$ to $2\times10^{13}$ | up to 2.163 |
| $e^+e^-$ annihilation | $10^8$ to $2\times10^9$ | up to 1.833 |
| after annihilation | $3\times10^7$ down to $10^6$ | $\sqrt3$ to 1.735 |
| approach to equality | $10^6$ down to $10^4$ | 1.735 to 2.005 |

A triangle can therefore cross several times, with quiet stretches between. That is the plateau of answer 5. Of 1,270 pairs of
neighbouring times where $P_h$ changed by less than 0.5 %, 24 were still more than 1 % from the final value, all on QCD and
all with $\sigma \le 0.1$ ([`worst.txt`](lateness/worst.txt)). The map of $1/c_s(z)$ is known before any integral is done, so it
can say what a comparison of two redshifts cannot: whether a crossing is still to come.

## 4. A design that has the flexibility

This section is a proposal.

1. **Keep the spectrum out of the kernel.** $J_1$ and $J_2$ depend on $(k,q,r)$, the cosmology and $z_r$, not on $\mathcal P_\zeta$.
   `QuadSourceIntegral` stays ignorant of the source, and a stored kernel can serve any spectrum that needs no more than its $x$.
2. **Make lateness a policy, given as $x_r$ and not as a redshift.** Each $k$ gets $z_r(k)$ from $x_r$ and the cosmology. The policy
   and the $z_r$ it gave are stored with the kernel, and the policy is part of its key.
3. **Let the spectrum state its need.** A primordial-spectrum object does not exist yet. When it does, it declares its narrowest
   width in $\ln k$, and the policy turns that and a tolerance into $x_r$. `OneLoopIntegral` refuses a kernel whose $x_r$ is below
   the need of the spectrum it is given.
4. **Let the same object place the $q$ and $r$ nodes.** A bump with $\sigma = 0.01$ needs nodes inside the bump, which a grid made for a
   smooth spectrum does not have. So a narrow spectrum needs its own kernels whatever $x_r$ is.
5. **Check with the map and with a second redshift.** From $1/c_s(z)$ below $z_r$ and the spectrum's range of $\Sigma$, list the
   crossings still to come. If there are any and the spectrum is narrow, the integral is not late enough, whatever the second
   redshift says.

**Proposed rule.** The inputs are a tolerance and the narrowest width. For the best accuracy the simplest choice covers both kinds of
spectrum: stop at $x = 10^6$ or at $z = 3\times10^7$, whichever is later in time, and never below $z = 10^4$. The first condition is the
coherence, the second puts every $k$ past $e^+e^-$ annihilation, and the third is where this scan stopped. For $\sigma < 10^{-3}$, and for narrow
bumps at $k \lesssim 10^4$/Mpc, it is not shown to be enough: at $10^3$/Mpc a single triangle with $\Sigma = 1.8$ is still 7 % off at $x = 10^4$
([`shapes.txt`](lateness/shapes.txt)), because larger $\Sigma$ crosses on the approach to equality.

**A study in $\sigma$** needs one set of kernels for each $k$, not one for each $\sigma$. With $k_*$ fixed, take nodes graded towards $q = r = k_*$ and the
lateness of the smallest $\sigma$. Then $\sigma$ enters only through the weights.

## 5. What limits the accuracy

[`source_lateness_limits.py`](source_lateness_limits.py), outputs [`radiation.txt`](lateness/radiation.txt),
[`convergence.txt`](lateness/convergence.txt) and [`ripple.txt`](lateness/ripple.txt).

- **Exact radiation, flat spectrum.** $\Omega_{\rm GW}/A^2$ converges to 0.82224018, moving by $1.6\times10^{-8}$ on the last doubling. Stopping
  at $x$ costs $5/x$ to $9/x$ for $x$ from 400 to $10^4$, and the coefficient grows slowly. A bump with $\sigma = 0.01$ on the peak costs about $30/x$.
- **`QCD_Consistent`, flat spectrum, $k = 2\times10^6$/Mpc.** With 9,180 triangles the answer at $x \ge 10^4$ is $2.2\times10^{-3}$ off. From 16,920
  on, each doubling moves it by about $10^{-4}$ or less. Stopping at $x = 10^4$ costs $4$ to $5\times10^{-4}$, and at $10^5$ less than $10^{-4}$.
- **That is convergence in the nodes only.** The scan's own kernels are off by up to $10^{-3}$ at $x = 10^4$ in exact radiation, and stopping at $\Sigma = 60$
  leaves out $5\times10^{-4}$ of a flat spectrum. With the match at 1,000 radians per e-fold and a late step of $3\times10^{-5}$ the kernels are good to
  $2\times10^{-5}$ or better in all nine shapes tried, at 0.05 s each on one process ([`kernels.txt`](lateness/kernels.txt)). A reference at $10^{-4}$ or better needs those settings.
- **Why a late kernel needs more nodes.** Once a triangle has crossed the resonance twice, the two contributions interfere, and
  $\lvert w\rvert^2$ ripples with $\Sigma$. At $k = 2\times10^6$ on QCD the ripple for $\Sigma$ from 1.74 to 1.8 is 26 % rms with a period near 0.02. At
  $3\times10^8$, near $\Sigma = 1.75$, it is 4 % with a period near $2\times10^{-4}$, and it appears only once annihilation is inside the integral. This is a cost in nodes, not
  a loss of accuracy, and no reason to stop early.
- **The other errors.** The inner integral is good to $3\times10^{-5}$ in the median in radiation today, and should reach $5\times10^{-6}$ with `handover` 30
  ([`ACCURACY-COMPARISON.md`](ACCURACY-COMPARISON.md), answer 2).
- **Where $T$ starts, on `QCD_Consistent`.** Starting 5 to 9 e-folds outside the horizon moves $P_h$ by up to $1.3\times10^{-2}$ if the prefactor
  $[(1+w^*)/(5+3w^*)]^4$ of spec 03 §0.3 is left out, and by at most $1.6\times10^{-5}$ if it is included with $w^*$ at the start
  ([`start.txt`](lateness/start.txt), six triangles). Here both legs start together. Production starts each leg at its own depth, so each leg
  needs its own factor. `handover` 31 decides this; no code applies it yet.
- **Narrow bumps on the resonance do not converge to $10^{-4}$ by adding nodes evenly** ([`bumps.txt`](lateness/bumps.txt)). The last doubling, to 11,856
  triangles, still moves $P_h$ by up to $2.5\times10^{-4}$ ($\sigma = 0.01$) and $1.3\times10^{-3}$ ($\sigma = 10^{-3}$) at $k = 2\times10^6$/Mpc for $x \ge 10^5$, and by up to
  $3.7\times10^{-3}$ at $3\times10^7$. Nodes placed from the map of $1/c_s(z)$ are needed there.

**`handover` 31b.** Its ripples come from two steps in $H$, at $z = 4.25\times10^7$ and $8.64\times10^{11}$. Only `QCD_Cosmology` has them:
`QCD_Consistent` declares no discontinuity. The rule above takes the integral below the lower step at every $k$, so on `QCD_Cosmology` the ripple is always met.
**The user's view, 2026-12-30: leave it.** `QCD_Consistent` is the target, and `QCD_Cosmology` is kept for comparison. Recorded on `handover`'s board on 2026-12-31: 31b is not to be written.

## 5a. How to get enough nodes: interpolate $T$, $G$ or the source integral?

The one-loop integral wants tens of thousands of $(q,r)$ for each $k$, far more than there are transfer functions.

- **$T$ interpolates well in $\ln p$, once the known phase is taken out.** Write $T_p = A_p\sin(pX + \delta_p)$ with $X = \int c_s\,d\tau$, and normalise by $c_*(w^*)$.
  A cubic through samples of $\ln A_p$ and $\delta_p$ on `QCD_Consistent`, $p$ from $10^5$ to $3\times10^8$/Mpc ([`transfer.txt`](lateness/transfer.txt)):

  | samples a decade | 14 (production) | 25 | 50 | 100 | 200 |
  |---|---|---|---|---|---|
  | largest error in $\ln A$, at $z = 10^6$ | $1.3\times10^{-2}$ | $1.3\times10^{-3}$ | $4.7\times10^{-5}$ | $2.5\times10^{-6}$ | $1.4\times10^{-7}$ |
  | largest error in $\delta$ [rad] | $1.3\times10^{-2}$ | $1.4\times10^{-3}$ | $5.0\times10^{-5}$ | $2.4\times10^{-6}$ | $9\times10^{-7}$ |

  So 100 a decade, some 350 solves over this range, is ample. On $\Lambda$CDM 14 is enough. Through horizon entry, $T$ itself interpolates as well if it is taken at
  fixed $pX$ and not at fixed redshift: $3\times10^{-6}$ of the envelope at 100 a decade, for $pX$ from 0.03 to 100 ([`entry.txt`](lateness/entry.txt)).
- **$G$ needs no interpolation in $k$,** since the $k$ of the output are ours to choose. It is interpolated in redshift, which is where the ripple of 31b comes in.
- **The averaged kernel $J_1^2+J_2^2$ can be interpolated, but not on the grid of $k$.** It needs panels that follow the resonance. On panels in $(\Sigma,\Delta)$ of 10 Gauss nodes
  in $\Sigma$, halved where needed, the polynomial through a panel's nodes was compared with fresh kernels at random points ([`panels.txt`](lateness/panels.txt), tolerance $10^{-3}$, $\Sigma$ to 3.2):

  | case | panels | kernels kept | error, median / 95 % |
  |---|---|---|---|
  | $k=2\times10^6$, $x=10^5$ | 119 | 8,330 (16,240 made) | $1.7\times10^{-4}$ / $8\times10^{-4}$ |
  | $k=3\times10^7$, $x=10^6$ | 489 and not finished | over 34,000 | not converged |

  The second case also needs 28 nodes in $\Delta$ and not 14 ([`delta.txt`](lateness/delta.txt)): 14 leave $4\times10^{-3}$, 28 leave $7\times10^{-6}$. The stopping test looked only along $\Sigma$ and missed that.
- **So structure in $\mathcal P_\zeta$ needs no new kernels.** The kernel is a polynomial on each panel, and $\mathcal P_\zeta$ is known exactly. A narrow bump needs more points in the
  quadrature, at which the kernel is read from the polynomial. Only the kernel's own structure needs new source integrals.
- **Production's Levin integral is too slow for this as it stands.** On `QCD_Consistent` at $x > 10^3$ one takes 65 to 75 s in the median ([`levin_times.txt`](lateness/levin_times.txt), Mac Studio, six
  processes), and a kernel needs two. That is about 350 core-hours for the first case above, and 2,900 for the second with 28 nodes in $\Delta$, for one $k$. The solver itself is not
  the reason: [`LEVIN-PROFILE.md`](levin-profile/LEVIN-PROFILE.md) finds that some 3 s of 85 are its own, and that the rest is the phases and amplitudes evaluated point by point. This scan's
  Liouville–Green form takes 0.02 to 0.05 s a kernel, but it is less accurate and has no error estimate.
- **Proposal.** Keep the pipeline's shape: compute first, store, then integrate. A stage between $T$, $G$ and `OneLoopIntegral` computes the kernel panel by panel for each $k$, with $T$ interpolated, at one late redshift.
  It stores a panel as one object holding its node values. `OneLoopIntegral` reads the panels, multiplies by $\mathcal P_\zeta$ and sums. The kernels do not depend on $\mathcal P_\zeta$, so one set serves every spectrum
  whose lateness it meets.
- **The ripple of 31b again.** A sudden step in $H$ would put a ripple into $T_p$ against $p$ as well, which this interpolation would have to follow. That is an inference, not measured on `QCD_Cosmology`.

## 6. Not settled

- **Exactness of $c_s^2$ near equality.** The code weights the plasma's $c_s^2$ by $p/\rho$ there
  (`[00-the-matter-weighting-of-cs2-is-p-over-rho]`). This scan uses the code's $c_s^2$, so it does not test that. It affects narrow
  bumps at low $k$ most.
- **Accuracy at $10^{-4}$ for narrow bumps on QCD.** Shown only for flat spectra. The figures for $\sigma \le 0.01$ at $x = 10^6$ are 0.2 %, on nodes that
  were not doubled.
- **Production's own accuracy at $x_r = 10^6$.** This is a separate calculation. How the stored phases and the Levin integrals hold
  there, and what they cost, was not measured.
- **Other features.** Only flat spectra and lognormal bumps were tried. A sharp cut-off or oscillations in $\mathcal P_\zeta$ should be
  judged by their narrowest width, but that is an inference.
- **$\sigma < 10^{-3}$**, narrow bumps at $k \lesssim 10^4$/Mpc, and any $k$ below $10^3$/Mpc.

## Decisions for the user

1. **Taken 2026-12-30:** $10^{-4}$ in $P_h$ is the working target. It is not a ruling: if better is within reach we want to know, and falling short is a measurement.
2. **Taken 2026-12-30:** leave `QCD_Cosmology`'s ripple as it is.
3. **Taken 2026-12-30:** a stage between $T$, $G$ and `OneLoopIntegral` computes and stores the kernel on panels, as §5a proposes.
4. How to give the Levin solver its phases and amplitudes as arrays: vectorise production's own callables, or tabulate them ([`LEVIN-PROFILE.md`](levin-profile/LEVIN-PROFILE.md)). **Decided 2026-12-30:** production's callables first, planned in [`prompts/phase-arrays/`](../../prompts/phase-arrays/README.md). Tables can follow, built from them. **Built 2026-12-30** (`phase-arrays` 01 and 01a): a late integral takes 7 to 13 s, not 75.
5. The narrowest bump that the reference should cover.
