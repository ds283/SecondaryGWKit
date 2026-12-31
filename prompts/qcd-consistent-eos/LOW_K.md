# The two QCD cosmologies at low $k$, `5bc255c84`

**Prompt:** [`05-low-k-builds.md`](05-low-k-builds.md) · **Log:** [`logs/05-low-k-builds.md`](logs/05-low-k-builds.md)
**Taken:** 2026-12-30 and 2026-12-31 (UTC). Part A on the Mac Studio, Part B on the laptop. Scripts and outputs: [`certification-05/`](certification-05/), [`measure_low_k.txt`](measure_low_k.txt).

**The large differences at low $k$ are real: the stores give what the direct solution predicted, up to 33 % in amplitude. The `QCD_Consistent` store is right. The `QCD_Cosmology` store is wrong by up to 4.2 % in one triangle, and by up to 0.4 % in two more, because production's spline of $G$ misses the ripple that
its step in $H$ at 10 keV causes. The stored errors do not show it. The user has decided to record this and leave it (2026-12-31).**

| Store | Model | $k$ [1/Mpc] | `zend` |
|---|---|---|---|
| CL, `consistent-eos-05-consistent-lowk` | `QCD_Consistent` | 1e3, 3.162e3, 1e4, 3.162e4, 1e5 | 250 |
| QL, `consistent-eos-05-qcd-lowk` | `QCD_Cosmology` | the same | 250 |

## Answers

| # | Question | Answer |
|---|---|---|
| Q1 | Does production agree with the direct solution? | **`QCD_Consistent`: yes,** to **5.0e-6** up to $k(1+z)/H = 10$ and **7.2e-4** from there to $10^5$. **`QCD_Cosmology`: not everywhere,** 1.5e-4 and **4.2e-2**. Outside three triangles with $k=r=10^5$ it is 2.5e-4 or better |
| Q2 | How far do the two cosmologies differ, from the stores? | For $q=r=k$, $\ln$ of the ratio of $A$ is **−0.138, −0.235, −0.183, −0.326, +0.131** from 1e3 to 1e5. Of the other 20 triangles, one differs by −0.132, one by −0.059 and the rest by at most 0.030 (table below) |
| Q3 | Does $T$ grow outside the horizon on `QCD_Cosmology`? | **It stays up where it should fall.** At $k = 10^3$ and $z = 5\times10^8$, just before entry, $T$ is **0.9960** on `QCD_Cosmology` and **0.9643** on `QCD_Consistent`. Both stores agree with the direct solution to 5.1e-9 |
| Q4 | Are the stored integrals as good as at high $k$? | **On `QCD_Consistent`, yes:** 10 of 3100 not converged. **On `QCD_Cosmology`, no:** 1411 of 6175 not converged, all but 4 of them below the step at 10 keV |
| Q5 | What did it cost? | CL 4 h 45 min 47 s, 5.5 s a source integral. QL 25 h 36 min 50 s, 14.9 s each |

### Q1 — the stores against the direct solution

Largest difference of `total` over the local envelope, by $k(1+z)/H$ ([`measure_low_k.txt`](measure_low_k.txt), "Q1", which has each triangle):

| Store | Rows | < 0.1 | 0.1–1 | 1–10 | 10–100 | 100–1e5 | > 1e5 |
|---|---|---|---|---|---|---|---|
| **`QCD_Consistent`** | 2825 | 3.9e-6 | 1.5e-6 | 5.0e-6 | 7.2e-4 | 1.2e-4 | 3.7e-3 |
| `QCD_Cosmology` | 5884 | 1.5e-4 | 1.5e-4 | 1.5e-4 | 1.6e-4 | **4.2e-2** | **3.9e-2** |
| median, converged | | 4.4e-8 | 2.8e-8 | 3.1e-8 | 1.4e-6 | 9.8e-6 | 2.3e-4 |
| median, not converged | | | | 4.1e-5 | 4.0e-7 | 2.5e-5 | 2.4e-4 |

- The last 275 and 291 rows are later than the direct solution goes.
- At $q=r=k$ the direct solution moves by at most 4.5e-6 up to $10^5$ with twice as many steps again.
- On `QCD_Cosmology` the 1.5e-4 is in the triangles that hold $k = 10^5$; without it the figure is 4e-6 or better up to 10. It is inside P2, and its cause was not looked for.

### What is wrong on `QCD_Cosmology`

| $k$, $q$, $r$ [1/Mpc] | above $z = 4.253\times10^7$ | below it | rows below it off by more than 1e-3 | their largest stored error |
|---|---|---|---|---|
| 1e5, 1e3, 1e5 | 8.0e-5 | **4.2e-2** | 38 of 40 | 4.3e-7 |
| 1e5, 3.162e3, 1e5 | 8.0e-5 | **3.8e-3** | 36 of 40 | 5.5e-7 |
| 1e5, 1e4, 1e5 | 7.6e-5 | **1.9e-3** | 27 of 40 | 3.1e-7 |

(Rows up to $k(1+z)/H = 10^5$. Seven of the 101 are marked converged. [`measure_low_k.txt`](measure_low_k.txt), "below its step".)

**The cause is the ripple of `[29-the-ripple-of-qcds-lower-step-is-aliased-by-gs-splines]`,** shown in four steps ([`certification-05/laptop_recheck/`](certification-05/laptop_recheck/)):
1. **The direct solution is not at fault.** Below the step it is the same to five digits with four times its steps, and with another integrator (DOP853). Treating the step in $H$ the other way, with its delta function in $d\ln H/d\ln(1+z)$, moves it by 0.1 to 1.3 %, not by the 6 to 18 % that separates the store there ([`step_in_h.txt`](certification-05/laptop_recheck/step_in_h.txt)).
2. **Nearly all of the error comes from source redshifts between the step and 1.84e9,** and only when the response is below the step. For $q = 10^3$ that is one Levin interval, from 1.84e9 to 4.253e7. In these triangles every other interval agrees to 2e-4 of itself or better ([`interval_by_interval.txt`](certification-05/laptop_recheck/interval_by_interval.txt)).
3. **The stored values of $G$ are right,** to 4.3e-8 at the 725 nodes of that interval. **The spline through them is wrong by 2.1e-3** of the envelope. For a response above the step it is right to 5.8e-8.
4. **That spline alone reproduces the store.** With the exact $G$ replaced by one splined as production does it, and nothing else changed ([`splined_g.txt`](certification-05/laptop_recheck/splined_g.txt)):

   | $q$, response $z$ | exact $G$ | $G$ splined through the store's nodes | the store |
   |---|---|---|---|
   | 1e3, 4.229e7 | +8.382e-14 | **+8.767e-14** | +8.781e-14 |
   | 1e3, 2.491e6 | −5.554e-15 | **−5.157e-15** | −5.154e-15 |
   | 3.162e3, 4.229e7 | +1.21404e-13 | **+1.22087e-13** | +1.22090e-13 |
   | 1e3, 4.278e7, above the step | +1.60818e-13 | +1.60818e-13 | +1.60830e-13 |

**Why 0.2 % in $G$ becomes 4 % here.** The difference builds up at $z$ below 1e8, next to the step. So it needs a source that is still large there, and $q = 10^3$ is only 11 radians per e-fold inside the horizon by then. The error falls as $q$ rises, 4.2e-2, 3.8e-3 and 1.9e-3, and at $q = 3.162\times10^4$ it is 2.0e-4.
**In the production range,** $k$, $q$ and $r$ from 1e5 up, the one triangle here is within 1.6e-4.

**The stored error does not see it,** by a factor of up to $10^5$. It bounds the quadrature of the integrand that it is given, and here the integrand is wrong (`[09-abserr-is-a-quadrature-bound]`).

**The 1411 rows not converged are another matter.** Outside the three triangles they agree with the direct solution to 2.5e-4 up to $k(1+z)/H = 10^5$. Why the integrator gives up on them was not looked for.

### The ripple is in the split, not in $G$

*(Added 2026-12-31, after this record was committed, on the user's question why a Liouville–Green phase does not follow the ripple. [`smooth_pair.py`](certification-05/laptop_recheck/smooth_pair.py), [`smooth_pair.txt`](certification-05/laptop_recheck/smooth_pair.txt).)*

**$G$ as a function of the source has no ripple. Its amplitude and phase have one, because they are the wrong pair for that side of the step. With the right pair, production's spline through production's nodes is right.**

- **Why there is a choice.** $G = A\sin\theta$ does not fix $A$ and $\theta$. They also need a second solution, the partner $A\cos\theta$. One choice of partner makes both smooth, and any other makes them ripple at $2\theta$.
- **Why the step matters.** The smooth pair is a different one on each side of a jump in $H$. Production's is smooth on the response's side. For a response below the step and a source above it, it ripples by 9.84e-4 in $\ln A$, half the step in $\ln H$.
- **The test.** In each stored row above the step the partner $C$ was replaced by $pC + qG$, with two constants for each response. $G$ at the nodes is unchanged to 2e-16. $\ln A$ then follows the row just above the step to 3e-15, and the largest error of the splined $G$ falls from 2.1e-3 to **5.7e-8** in the first case:

  | $q$, response $z$ | exact $G$ | splined, production's pair | splined, smooth pair |
  |---|---|---|---|
  | 1e3, 4.229e7 | +8.38170e-14 | +8.76712e-14 | **+8.38170e-14** |
  | 1e3, 2.491e6 | −5.55432e-15 | −5.15708e-15 | **−5.55431e-15** |
  | 3.162e3, 4.229e7 | +1.21404e-13 | +1.22087e-13 | **+1.21404e-13** |

**Production's phase is monotonic, and right at every node.** Its rate is that of the smooth pair to within ±0.197 % everywhere, and it never turns back in 1063 rad. The ripple adds no growth. It is a wiggle of 9.84e-4 rad about the smooth phase, which averages to nothing every half turn.
What is fast is the wiggle's own rate, twice the phase's: about 2000 rad per e-fold next to the step at $k = 10^5$, with 11 rad of it between neighbouring nodes. The splines hold only what is left of the phase after $k\tau$ is taken out, so they see the wiggle at isolated points, and between them are wrong by up to 2.3e-3 rad.

**For any other model with a sharp feature.** The same happens at a jump in $H$ (for $G$ and $T$) or in $c_s^2$ (for $T$), and at any feature that is sharp compared with one oscillation. Such a model needs one of two things:
1. **A source grid that resolves the ripple,** with neighbouring nodes well under $\pi$ apart in $2\theta$. The nodes needed grow in proportion to $k$: next to this step $\theta$ runs at about 1e3 rad per e-fold at $k = 10^5$, and so at about 3e6 at $3\times10^8$.
2. **The pair that is smooth on the source's side,** as above. It needs no more nodes.

Broad features do not do this. $c_s^2$ dips at the crossover and at $e^\pm$ annihilation on `QCD_Consistent` too, and its store has no such error. The advice is also at the place where a model declares its jumps, `discontinuity_temperatures_GeV` in [`GenericEOS.py`](../../CosmologyModels/GenericEOS/GenericEOS.py).

**What was not done.** The constants were found by comparing with a stored row just above the step. Finding them by matching at the step was not tried. Nor was $T$, nor the upper step, at $z = 8.64\times10^{11}$, where $\ln H$ jumps by 1.4e-4 and $c_s^2$ by 0.5 %. Nothing in production uses this.

### Q2 — the two cosmologies, from the stores

$A$ and $\varphi$ of `total`$/(1+z) = A\sin(k\tau+\varphi)$, fitted at $240 \le z < 5000$, 12 rows on QL and 11 on CL. *Can resolve* is the larger of the fits' residuals and the stores' `total_abserr`, over $A$. It does not hold the ripple's error, which is given for the three triangles that have it.
([`measure_low_k.txt`](measure_low_k.txt), "Q2"; the same from the stores' files by separate code, [`recompute_q2.txt`](certification-05/laptop_recheck/recompute_q2.txt).)

| $k$, $q$, $r$ [1/Mpc] | **$\ln$ ratio** | **$\Delta\varphi$ [rad]** | can resolve | $\ln$ ratio less P3 | $\Delta\varphi$ less P3 |
|---|---|---|---|---|---|
| **1e3, 1e3, 1e3** | **−0.1376** | +0.0247 | 3.0e-5 | +3.5e-5 | −2.6e-4 |
| **3.162e3, 3.162e3, 3.162e3** | **−0.2352** | +0.0685 | 5.2e-6 | −4.0e-5 | +1e-6 |
| **1e4, 1e4, 1e4** | **−0.1832** | +0.2675 | 3.1e-6 | +4e-6 | +5e-6 |
| **3.162e4, 3.162e4, 3.162e4** | **−0.3255** | +0.1564 | 9.0e-7 | +5.0e-4 | +3.7e-3 |
| **1e5, 1e5, 1e5** | **+0.1309** | +0.1428 | 4.6e-7 | +1.1e-3 | **+5.6e-3** |
| 1e3, 3.162e3, 3.162e3 | **−0.1319** | +0.0916 | 2.0e-4 | −2.4e-5 | +3.6e-5 |
| 1e3, 1e4, 1e4 | −0.0226 | +0.0392 | 2.7e-6 | +1.7e-5 | −2.1e-5 |
| 1e3, 3.162e4, 3.162e4 | +0.0096 | +0.0283 | 2.0e-6 | +7e-6 | +4.1e-5 |
| 1e3, 1e5, 1e5 | +0.0086 | +0.0201 | 1.5e-6 | −1.1e-4 | −2.8e-5 |
| 3.162e3, 1e3, 3.162e3 | −0.0591 | +0.2082 | 2.1e-5 | −2.9e-5 | +1.6e-5 |
| 3.162e3, 1e4, 1e4 | +0.0031 | +0.0080 | 1.1e-4 | −1.0e-5 | −4e-6 |
| 3.162e3, 3.162e4, 3.162e4 | +0.0169 | −0.0046 | 8.6e-7 | +3.3e-5 | −1.5e-5 |
| 3.162e3, 1e5, 1e5 | +0.0098 | −0.0050 | 5.3e-7 | −1.6e-4 | +3.5e-5 |
| 1e4, 1e3, 1e4 | +0.0244 | −0.0229 | 4.8e-5 | +4e-6 | 0 |
| 1e4, 3.162e3, 1e4 | +0.0296 | −0.0727 | 6.5e-6 | −3.6e-5 | +6e-6 |
| 1e4, 3.162e4, 3.162e4 | +0.0038 | −0.0070 | 5.9e-5 | +1.2e-5 | −1.7e-5 |
| 1e4, 1e5, 1e5 | −0.0008 | −0.0025 | 4.0e-7 | −1.9e-4 | −2.3e-5 |
| 3.162e4, 1e3, 3.162e4 | −0.0038 | −0.0097 | 3.6e-5 | +3.3e-4 | +2.6e-4 |
| 3.162e4, 3.162e3, 3.162e4 | −0.0041 | −0.0110 | 6.8e-6 | −1.0e-4 | +1.5e-4 |
| 3.162e4, 1e4, 3.162e4 | 0.0000 | −0.0269 | 2.7e-6 | +7.2e-5 | −1.0e-4 |
| 3.162e4, 1e5, 1e5 | −0.0006 | −0.0002 | 3.4e-5 | −1.4e-4 | +8e-6 |
| 1e5, 1e3, 1e5 | **not a result:** +0.0259 | −0.0275 | 2.4e-2, the ripple | **+2.4e-2** | **−2.8e-2** |
| 1e5, 3.162e3, 1e5 | **not a result:** +0.0004 | −0.0034 | 3.6e-3, the ripple | −5.4e-4 | **−3.6e-3** |
| 1e5, 1e4, 1e5 | **not a result:** +0.0012 | +0.0013 | 1.3e-3, the ripple | +1.2e-3 | +1.3e-3 |
| 1e5, 3.162e4, 1e5 | −0.0010 | −0.0005 | 1.0e-6 | −2.0e-4 | −3.4e-5 |

**These are properties of the two cosmologies as we solve them.** They come from D2's choice of $c_s^2$ below 10 MeV (prompt §0 item 1). They do not say which choice is right.

### Q5 — cost

([`times.txt`](certification-05/out/times.txt), [`row_times.txt`](certification-05/out/row_times.txt).) `--cpus 6`, one build at a time.

| | CL | QL | QL / CL |
|---|---|---|---|
| Wall, launch to last heartbeat | 4 h 45 min 47 s | 25 h 36 min 50 s | 5.4 |
| Source-integral stage [s] | 16,710 | 90,330 | 5.4 |
| Source integrals | 3100 | 6175 | 2.0 |
| Levin evaluations, summed | 1.154e6 | 6.540e6 | 5.7 |

An evaluation costs the same on both, 0.077 and 0.076 s. `QCD_Cosmology` needs twice the integrals, and 2.8 times the evaluations in each.

## The predictions

| | | Verdict |
|---|---|---|
| **P1** | The shape | **Held:** 1493 source redshifts, 125 response redshifts (124 with source integrals), 3100 integrals; and 2900, 248 (247), 6175 |
| **P2** | Agreement to 2e-4 up to 10, and to 1e-3 from there to $10^5$ | **Held on `QCD_Consistent`. Missed on `QCD_Cosmology`,** by a factor of 42 in one triangle: the ripple. That is past prompt §5's limit, so the work stopped there and the user was asked |
| **P3** | The 25 differences | **Held in 22, missed in 3,** all with $k=r=10^5$. Two are the ripple. In the third, $(10^5)^3$, $\Delta\varphi$ is 5.6e-3 off against 3e-3: the prediction was read at $z$ from 2e4 to 2e5, where the wave has not settled. The stores' own $\varphi$ moves by +3.1e-3 and −2.4e-3 from that window to theirs |
| **P4** | $T$ at $k = 10^3$ is higher on `QCD_Cosmology` before entry | **Held:** by 0.0139 at $z = 10^9$ and 0.0317 at $5\times10^8$, as the direct solution gives |

**The plan check has a mistake, and P3 does not feel it.** `low_k.py`'s `modes` hands the solver all five starts, and the solver takes the fourth as the integral's upper limit. So it starts the integral where $T$ at 3.162e4 starts, and is wrong while $k(1+z)/H < 1$, by 100 % at first.
With the right limit every number of P3 is the same to its printed digits. [`measure_low_k.py`](measure_low_k.py) has the right limit; `plan-checks/low_k.py` is a record and is left. Its `scan` was right.

## The stores can be used

- **Fingerprints,** `problems: none`, each equal to its run's ([`fingerprint_compare.txt`](certification-05/out/fingerprint_compare.txt)): CL `9ccfa37438bd26dea0e51c1aa028b754b6b9ad47ad610bbe4936d01609afea02`, QL `e88e96b9a447ba679070807f77785d57ef61e25b1eb2d0d613605be5bd6bb587`.
- **Readers:** all twelve exit 0 and leave every file identical. **Unchanged:** all 10 files have the SHA-256 they had at the end of their builds.
- **QL is not to be used below $z = 4.253\times10^7$ in the three triangles above.**

## What this does not cover

- **A finer $k$ grid near $q=r=k$,** where the difference is large and changes sign.
- **What the integral over $q$ and $r$ leaves of it.** `OneLoopIntegral` holds no rows.
- **The production `zend` of 0.1.**
- **Neutrinos that stream freely.** Neither $c_s^2$ below 10 MeV is exact (D2).
- **The ripple's effect at high $k$ on `QCD_Cosmology`.** 04 has a store and direct solution that differ by 3.2e-3 in $A$ at (2.449e7, 2e6, 2.449e7) and by 1.6e-5 on `QCD_Consistent`. Whether that is a step's ripple too was not tested.
