# What the sources say, and what was measured

**Measured:** 2026-12-28, at `3045f526c`, laptop, Ray-free. Scripts and outputs: [`plan-checks/`](plan-checks/). ChamPBH was read, not changed.

**The published table.** `standardmodel2018.dat`, the ancillary file of arXiv:1803.01038v2 (Saikawa and Shirai):
`https://arxiv.org/src/1803.01038v2/anc/standardmodel2018.dat`, 545,033 bytes, SHA-256
`a4bf5f18dacb084a00e7202a29c689b4ae385950cfeb00be69c98aeb30e8014b`, downloaded 2026-12-28 with the user's agreement. 10,000 rows, evenly spaced in
$\ln T$ (0.00523), from 2 keV to $10^{17}$ GeV. Columns: $T$ [GeV], $g_\rho$, its error, $g_s$, its error. **It is not in this repository** (README §6 D3).

## 1. ChamPBH does not cure the mismatch

- Its 2026-11 update changed only its table of $w(T)$, above about 22 GeV. Its $g_\rho$ and $g_s$ are still the Saikawa and Shirai fits, so it has our mismatch,
  and an open issue of its own about it (`[05-kicking-table-and-saikawa-shirai-gs-disagree-through-qcd-and-ew]`).
- Building $\rho$ and $s$ from its $w$ alone, from 5 MeV up, moves them by up to 5.7 % and 5.5 % from the fits. How the table was made is not recorded there.
- **It is used here as a check only,** with Laine and Meyer's table (arXiv:1503.04935), which ChamPBH also keeps.

## 2. What is wrong with `QCD_Cosmology`

$w_H$ is the $w$ that the code's own $H(z)$ implies, $(4 + d\ln g_\rho/d\ln T)/(3 + d\ln g_s/d\ln T) - 1$.

| Where | `wBackground` $- w_H$ | Cause |
|---|---|---|
| 0.145 GeV | +0.032 | the two fits disagree |
| 0.16 MeV | +0.034 | our clamp of $w$ below 2 MeV (`EOS_T_LO`, commits `947a2d3e7` and `1cd3ed301`, 2025-05-15) removes the $e^\pm$ dip |

- **The clamp is ours, not Saikawa and Shirai's,** and nothing jumps at 2 MeV: $w$ has a kink there. It exists because $4g_s/3g_\rho - 1$ fails once the neutrinos decouple.
- Below 2 MeV $w_H$ agrees with ChamPBH and with Laine and Meyer to 4e-4. So $H$ is right there, and only `wBackground` is wrong.
- The values today are 3.38 and 3.94, against the table's 3.3831 and 3.9309. $T(z)$ is anchored on the second, so $\rho_r$ at a fixed $z$ is 0.31 % too high **at every early time**.
- Published work may use another $c_s^2$. Abe, Tada and Ueda (arXiv:2010.06193) take $dp/d\rho$ with $p = Ts - \rho$, from both fits. Its minimum is 0.243,
  against 0.217 for `QCD_Cosmology`; the largest difference is 0.031, at 0.145 GeV.

## 3. The table obeys $d\rho = T\,ds$, but not exactly, and it is not smooth

- Rebuilding $\rho$ from the table's $g_s$, from 5 MeV: within 2.3e-4 up to 30 GeV, **4.3e-3 at 50 GeV**, 1.6e-3 at 100 GeV, 3e-6 at 300 GeV. The misfit is a sawtooth
  with corners at 10, 30, 35, 40, 45, 50, 80 and 100 GeV, which looks like coarse interpolation cells.
- Steps at 0.120 GeV (1.5 % in $g_\rho$), 135 GeV and 145 GeV (0.2 to 0.3 %), and kinks near 0.176, 0.185 and 0.258 GeV. The paper warns of discontinuous points.
- **The table and the fits are not the same function.** They differ by up to 4.4 % in $g_\rho$ and 2.6 % in $g_s$, at 0.185 GeV, and by 1.2 % at 135 GeV. The table's quoted
  uncertainty near 0.15 GeV is 13 %, so both are within it.

## 4. The construction: one smooth pressure

Write $p = \tfrac{\pi^2}{90} g_p T^4$. While everything has one temperature, $s = dp/dT$ and $\rho = Ts - p$ give, with $' = d/d\ln T$,

$$g_s = g_p + \tfrac14 g_p', \qquad g_\rho = g_p + \tfrac13 g_p'.$$

So any smooth $g_p$ satisfies $d\rho = T\,ds$ exactly. A spline for $g_p$ is fitted by linear least squares to the table's $g_\rho$ and $g_s$, and to $D = 12(g_\rho - g_s)$, which must equal
$g_p'$. $D$ is the trace anomaly $(\rho - 3p)/T^4$ up to a constant. The paper computes that first and derives the rest from it.

**The weights matter, because the table disagrees with itself near 50 GeV** (§3). There $D$ gives $w = 0.3212$, and the slopes of $g_\rho$ and $g_s$ give about 0.316. Laine and Meyer's
independent table, which obeys $d\rho = T\,ds$ to 1.5e-3, has 0.3211. So $D$ is the better known of the two, and the fit must be allowed to move $g_\rho$ and $g_s$ within their uncertainty.
$g_\rho$ and $g_s$ are weighted by the table's quoted errors, and $D/g_\rho$ by $\mu$; an error of $\mu$ in it is one of $\mu/9$ in $w$ ([`weighting.txt`](plan-checks/weighting.txt)).

| Weights | $w$ at 50 GeV | $c_s^2$ at 50 GeV | Largest $w - w_{\rm table}$, 5 GeV to 1 TeV | Largest move of $g_\rho$ | in quoted errors | Turning points in $c_s^2$ |
|---|---|---|---|---|---|---|
| Laine and Meyer | 0.3211 | 0.3204 | | | | |
| $g_\rho$, $g_s$ alone, equal | 0.3163 | 0.3157 | 0.0048 | 0.9 % | 0.07 | 14 |
| $\mu = 0.1$ | 0.3180 | 0.3171 | 0.0032 | 0.9 % | 0.11 | 11 |
| **$\mu = 0.03$** | 0.3198 | 0.3189 | 0.0017 | 1.9 % | 0.32 | 9 |
| $\mu = 0.01$ | 0.3205 | 0.3197 | 0.0013 | 2.6 % | 0.44 | 8 |
| $\mu = 0.003$ | 0.3207 | 0.3199 | 0.0011 | 2.4 % | 0.41 | 10 |

**$\mu = 0.03$ is recommended:** past it $w$ gains little. Its largest move, 1.9 %, is at 25 GeV, where the quoted uncertainty is about 6 %. At the QCD crossover every choice gives the same $w$ to 1e-4.

| Knot spacing in $\ln T$ at QCD, at the electroweak crossover (degree 6, $\mu = 0.03$) | min $w$ | min $c_s^2$ | Largest $w - w_{\rm table}$ | Turning points in $c_s^2$ |
|---|---|---|---|---|
| 0.05, 0.1 | 0.2291 | 0.2130 | 0.0021 | 31 |
| **0.1, 0.2** | 0.2293 | 0.2138 | 0.0025 | 9 |
| 0.2, 0.3 | 0.2305 | 0.2145 | 0.0028 | 9 |
| 0.35, 0.6 | 0.2363 | 0.2270 | 0.0078 | 12 |

The first three depart most from the table's $w$ at its own step at 0.12 GeV, which a smooth function cannot follow.

**Two constructions were rejected.** Integrating $D$ alone lets the misfit of §3 accumulate, to 2.7 % by 135 GeV. Building $\rho$ from $g_s$ alone, the candidate of
`[00-the-g-rho-and-g-s-fits-disagree]`, rests on the slope of one column: near 60 GeV it puts $w$ off by 0.006.

**The fits can be made consistent in the same way.** With equal weights on both and none on $D$, it moves the two fits by at most 0.74 % and 0.84 %. That variant repairs the
inconsistency and almost nothing else, so it separates "the fits disagree" from "the table is not the fits".

## 5. Below 10 MeV

The neutrinos decouple, and total $\rho$ and total $s$ no longer obey $d\rho = T\,ds$ at the photon temperature. **Imposing it there would be wrong.** What still holds is
conservation of energy and of total entropy. So $g_s$ gets an extra smooth term, built from splines that vanish above 10 MeV, and on the whole range

$$w = \frac{4 + g_\rho'/g_\rho}{3 + g_s'/g_s} - 1, \qquad c_s^2 = \frac{dp}{d\rho} = w + \frac{w'}{4 + g_\rho'/g_\rho}.$$

Above 10 MeV these equal $p/\rho$ and $1/(3 + d\ln g_s/d\ln T)$ to 4e-16. The paper's own table changes treatment at 10 MeV. The prototype:

- matches the table to 7.7e-4 in $g_\rho$ and 4.3e-4 in $g_s$ below 10 MeV, within the quoted errors, and the $w$ the table implies to 5.0e-5 (§7);
- matches Laine and Meyer's $w$ to 2.0e-4 at the temperatures tabulated there;
- has **no join**, so no step, no kink and no break point anywhere; `QCD_EOS` declares four;
- has its implied and stated $w$ equal to 1.4e-7 (that figure is the check's own differencing), against 0.034.

**The two forms of $c_s^2$ differ here,** by about 0.027 near 0.16 MeV. $1/(3 + d\ln g_s/d\ln T)$ is the photon and electron plasma's own sound speed. $dp/d\rho$ is that of all
the radiation as one fluid, which is what the code's equation describes. **Neither is exact:** free neutrinos do not oscillate with the plasma (README §6 D2).

| Sound phase at $k = 10^6$/Mpc [rad] | $z = 10^{10}$ | $10^9$ | $10^8$ | $10^7$ |
|---|---|---|---|---|
| new, $dp/d\rho$ | 29.284 | 281.91 | 2666.97 | 12561.0 |
| new, $1/(3 + d\ln g_s/d\ln T)$ | 29.274 | 276.60 | 2636.14 | 12530.2 |
| `QCD_Cosmology` | 29.234 | 276.18 | 2632.17 | 12523.6 |

These are estimates: radiation and matter only, not the pipeline's background.

## 6. How far $H$ moves

$\ln\rho_r$ at a fixed $z$, less `QCD_Cosmology`'s; $H$ moves by half as much. The columns give the temperature there. The table's rows use $\mu = 0.03$.

| Variant | 0.1 MeV | 10 MeV | 0.144 GeV | 0.18 GeV | 1 GeV | 50 GeV | 1 TeV |
|---|---|---|---|---|---|---|---|
| the table, its own value today | −0.0030 | −0.0028 | +0.0064 | +0.0101 | −0.0020 | −0.0022 | −0.0034 |
| the table, `QCD`'s value today | −0.0000 | +0.0003 | +0.0093 | +0.0130 | +0.0010 | +0.0008 | −0.0003 |
| the fits made consistent | +0.0002 | +0.0004 | +0.0112 | +0.0166 | +0.0024 | +0.0045 | −0.0002 |

**So `QCD_Cosmology` against `QCD_Consistent` changes four things at once:** the fits' disagreement, the table for the fits, the value of $g_s$ today, and the treatment below 10 MeV. The third
reaches every redshift, so a cut in response redshift cannot separate them. Prompt 03 does, with Ray-free variants.

## 7. The prototype in the real class

Added 2026-12-28, while writing prompt 01. Scripts: `prototype_eos.py`, `prototype_knots.py` and `prototype_cosmology.py` in [`plan-checks/`](plan-checks/). §5 and §6 quote this prototype.

**Below 10 MeV the implied $w$ has to be fitted too.** The table steps by 1.7e-4 in $g_\rho$ at 10 MeV. Fitted to $g_\rho$ and $g_s$ alone, the spline turns that into a wiggle in $w$ between 1 and 10 MeV, and takes $c_s^2$ above 1/3. The table's
own implied $w$ is smooth there, to 1e-5, so it is the better known. $\nu$ is the tolerance it is given:

| $\nu$ | Largest $w - w_{\rm table}$ | Largest $c_s^2$ | $g_\rho$ off by |
|---|---|---|---|
| none | 3.8e-4 | 0.33383 | 1.3e-4 |
| 1e-3 | 2.2e-4 | 0.33346 | 1.6e-4 |
| **1e-4** | 5.0e-5 | 0.33333 | 7.7e-4 |
| 1e-5 | 8.1e-6 | 0.33333 | 1.4e-3 |

The table's quoted error there is 1e-3 in both.

**How firm the construction is.** Other degrees (5 and 7), knots shifted by half a spacing, and knot spacings of 0.05 to 0.14 at the QCD crossover move $w$ by at most 6.4e-4 and $c_s^2$ by at most 5.1e-3, away from the table's steps.

**In `LambdaCDM_GenericEOS`, unchanged:** no break points; `wBackground` equal to the $w$ from its own $H$ to 2.9e-7; $T(z)$ splined to 9.2e-10 at worst (`QCD_Cosmology`: 5.6e-10); matter-radiation equality moved by −9.1e-4 in $z$; `G` 1.0 µs a call against 3.8, and `cs2` 2.1 against 13.

## 8. The exact phase and construction 1

Added 2026-12-28, by writing prompt 02 ([`plan-checks/exact_phase_scan.py`](plan-checks/exact_phase_scan.py), [`third_cosmology.py`](plan-checks/third_cosmology.py)). Sections 4 to 7 describe the degree-6 fit and stand as measured.

**The degree-6 fit is good enough for $H$ and not for $T$.** §7 ran it inside `LambdaCDM_GenericEOS` but never solved a phase on it. `build_exact_phase` refuses it at 48 of the 50 production $k$ for $T$ and 4 for $G$. The table is in [02](02-the-third-cosmology.md) §0:
from degree 7 up, with the junction 6 e-folds inside the horizon in place of 5, nothing is refused.

**Moving the junction from 5 to 6 e-folds on the two old cosmologies** changes the phase at the nodes below both depths by at most 2.2e-16 rad on LambdaCDM and 3.7e-11 rad on `QCD_Cosmology` (17 of the 50 $k$). The band between the depths was not compared; there `handover` found up to
2.2e-4 rad on QCD, where a break point changes side (`[19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side]`).

**The order-4 background tables,** accumulated above $z = 10^7$ at $k = 3\times10^8$/Mpc: `cs_tau` is off by 1.3e-6 rad on the degree-6 fit, 1.1e-9 on degree 8 and 1.4e-9 on `QCD_Cosmology`.

## 9. Construction 2, and the registered cosmology

Added 2026-12-28, by prompt 02 ([`measure_eos_construction_2.txt`](measure_eos_construction_2.txt), [`measure_cosmology.txt`](measure_cosmology.txt)). Construction 2 is the fit of §7 at degree 8 in place of 6. §4 to §8 stay as measured, on degree 6.

**Against construction 1** it moves $w$ by at most 6.7e-5, at 0.163 GeV, and $c_s^2$ by 3.8e-4, at 0.190 GeV, to $10^7$ GeV and away from the table's steps.

| | Construction 1 | Construction 2 |
|---|---|---|
| Halving $\delta = 0.1$ moves $w$ by | 6.2e-4 | 6.7e-4 |
| Degree and knots move $w$, $c_s^2$ by up to | 6.2e-4, 5.1e-3 | 6.7e-4, 5.0e-3 |
| Largest departure from the table's $g_\rho$, in quoted errors: above 10 MeV, below | 0.32, 0.77 | 0.35, **1.32** at 2.8 MeV |
| Largest departure from the implied $w$ below 10 MeV | 5.0e-5 | 7.1e-5 |
| Largest $c_s^2 - 1/3$ | 1.1e-6 | 3.1e-6 |
| `wBackground` against its own $H$ | 2.4e-7 | 1.2e-8 |
| $T(z)$ splined to | 9.2e-10 | 3.6e-11 |

**With its junction 6 e-folds inside, the exact phase accepts it everywhere** that was tried: 198 cases, deepest bisection 4 of the 6 allowed.

**$c_s^2$'s slope is harder to interpolate than `QCD_Cosmology`'s.** `BackgroundModel` stores $dc_s^2/dz$ at the grid's nodes and splines between them. At the crossover that is off by 9.2e-6 in $(1+z)\,dc_s^2/dz$, against 6.4e-8 on `QCD_Cosmology`, and it is the
whole of the 7.0e-8 by which $T$ misses its own equation at $k = 3\times10^8$/Mpc (`[02-the-sound-speeds-slope-is-splined-too-coarsely-at-the-crossover]`).

## 10. Construction 3: exact derivatives

Added 2026-12-28, by prompt 02a ([`measure_cosmology_02a.txt`](measure_cosmology_02a.txt), [`measure_derivatives.txt`](measure_derivatives.txt)). The coefficients are construction 2's, so §9's figures for the equation of state still hold. Its last paragraph describes construction 2.

**$H$'s first three derivatives and $c_s^2$'s first two follow exactly** from $w$, $c_s^2$ and two slopes of each spline's logarithm more, because this cosmology's $H$ and $w$ are consistent. They agree with five-point differences to rounding, except where
the differences meet the spline of $T(z)$ inside `Hubble`: 1.8e-8 in $d\ln H/d\ln(1+z)$ between $z = 10^{11}$ and $10^{14}$.

| | Construction 2 | Construction 3 |
|---|---|---|
| $T$ against its equation, worst of five $k$ | 7.0e-8 | 3.0e-10 |
| the same at $3\times10^8$/Mpc | 7.0e-8 | 2.5e-10 |
| Source grid | 2011 nodes | 1828 nodes |
| Consumer's phase of $T$ half-way between nodes, worst of five $k$ | 1.6e-7 rad | 1.5e-7 rad |
| Consumer's phase of $G$ there, by source, worst of five $k$ | 7.0e-10 rad | 6.7e-10 rad |

**The smaller grid is fine enough.** It is designed for 1e-6 rad. With construction 3 on both grids, the phase it makes worse by the largest factor is $T$'s at $k = 2.449\times10^7$/Mpc, near 0.07 GeV: 7.4e-9 rad, against 1.1e-9 on 2011 nodes. At $3\times10^8$/Mpc both give 1.5e-7.

**From construction 2 to 3,** on one grid, $T$ moves by up to 6.8e-8 of its envelope and $G$ by up to 1.0e-9, both at $3\times10^8$/Mpc.

## 11. What each difference does

Added 2026-12-29, by prompt 03 ([`measure_chain.txt`](measure_chain.txt), [log](logs/03-what-each-difference-does.md)). Changes are at fixed redshift, later variant less earlier. $T$ and $G$ are over the 50 production $k$, at $z = 10^8$: median, and largest with its $k$ in 1/Mpc.
$w$ and $c_s^2$ are the largest change at any time after 1 TeV. Step 1b acts only after 10 keV, so its $T$ and $G$ are at $z = 0.1$.

| Step | $\ln H$, largest | $w$ | $c_s^2$ | $\ln\lvert T\rvert$ | $\ln\lvert G\rvert$ |
|---|---|---|---|---|---|
| 1a $g_s$ today | −1.5e-3, all before 10 keV | 7.0e-5 | 2.7e-4 | −3.1e-3; −3.6e-3 at 1.1e7 | −1.5e-3; −1.5e-3 at 1.9e6 |
| 1b $g_\rho$ today | +4.6e-4, all after 10 keV | 7.6e-5 | 7.6e-5 | −5.3e-4; −6.8e-4 at 3.7e5 | +2.5e-4; +4.6e-4 at 1.4e6 |
| 2 the fits agree | +1.2e-2 at 0.18 GeV | −9.8e-3 | +2.0e-2 | +1.2e-3; +5.6e-2 at 1.3e7 | +1.7e-4; +1.2e-2 at 5.9e7 |
| 3 the table | −8.3e-3 at 0.22 GeV | −1.3e-2 | −1.7e-2 | −3.3e-4; −5.0e-2 at 1.3e7 | −2.0e-5; −8.2e-3 at 6.9e7 |
| 4 $w$ below 10 MeV | 0 | −3.3e-2 at 0.16 MeV | 0 | 0 | 0 |
| 5 $c_s^2$ below 10 MeV | 0 | 0 | +2.8e-2 at 0.14 MeV | −7.5e-2; −7.6e-2 at 2.3e5 | 0 |
| 2 and 3 together | +7.9e-3 at 0.16 GeV | −2.3e-2 | −1.2e-2 | +1.0e-3; +3.4e-2 at 2.2e7 | +1.6e-4; +7.7e-3 at 5.0e7 |
| 2e, equal weights, for 2 | +8.9e-3 at 0.17 GeV | −2.0e-2 | +3.2e-3 | +6.6e-4; +1.3e-2 at 1.1e7 | +1.8e-4; +8.6e-3 at 5.0e7 |

**Step 5 lowers $T$ by $\sqrt{g_\rho/g_s}$ today,** as derived: the friction term integrates to $\sqrt{\rho+p}$ with $dp/d\rho$ and to $\sqrt{sT}$ with the plasma's own $c_s^2$. The expected change is −0.075045.

| $k$ [1/Mpc] | $10^5$ | $1.4\times10^5$ | $2.3\times10^5$ | $5.1\times10^5$ | $10^6$ | above $10^7$ |
|---|---|---|---|---|---|---|
| e-folds inside at 2 MeV | 1.45 | 1.78 | 2.27 | 3.09 | 3.76 | over 6 |
| $\Delta\ln\lvert T\rvert$ at $z = 0.1$ | −0.07564 | −0.07364 | −0.07583 | −0.07507 | −0.07505 | −0.07505 |
| less the expected | −5.9e-4 | +1.4e-3 | −7.8e-4 | −2.9e-5 | +1.6e-8 | at most 3.9e-7 |

**The knot spacing is not converged for $T$'s amplitude above $k\approx1.7\times10^7$/Mpc.** Spacings of 0.05 and 0.2 in $\ln T$ in place of 0.1 move it by up to 3.9e-2 and 2.5e-2. §4 chose the spacing from $w$ and $c_s^2$, where the same changes are at most 1.5e-3 and 1.0e-2.

### 11.1 The knot spacing stays at 0.1

Added 2026-12-29, after the user's questions ([`measure_spacing.txt`](measure_spacing.txt), [log 03](logs/03-what-each-difference-does.md), addendum). $\ln\lvert T\rvert$ at $z = 10^8$, over the 21 production $k$ above $10^7$/Mpc.

| Spacings compared | largest | rms | Turning points of $c_s^2$, 60 to 600 MeV |
|---|---|---|---|
| 0.2 and 0.14 | 2.3e-2 | 9.7e-3 | 2 and 4 |
| **0.14 and 0.1** | **5.8e-3** | **2.0e-3** | 4 and 2 |
| 0.1 and 0.07 | 2.6e-2 | 9.9e-3 | 2 and 12 |
| 0.07 and 0.05 | 3.9e-2 | 1.4e-2 | 12 and 18 |
| 0.05 and 0.035 | 3.7e-2 | 1.4e-2 | 18 and 34 |

**Finer knots follow the table's corners, which are not physical.** They lie at round temperatures: 120, 130, 140, 165, 175, 185, 195, 260, 320 and 380 MeV, to about 1 MeV. Following them moves $g_\rho$ and $g_s$ by at most 0.04 of the quoted error. $c_s^2$ alone carries the effect to $T$, and $G$ does not hold it.
The $z$ grid is not the cause: twice its nodes move $T$ by 2.7e-5.

## 12. The source integral on the two QCD cosmologies

Added 2026-12-30, by prompt 04 ([`CERTIFICATION.md`](CERTIFICATION.md), [`measure_source.txt`](measure_source.txt), [log](logs/04-certify-and-compare-the-source-integral.md)). Late in time `total`$/(1+z)$ is a free wave, $A\sin(k\tau+\varphi)$. All changes are `QCD_Consistent` less `QCD_Cosmology`.

**The nine modes in the stores,** at $240 \le z < 5000$. The parts are from the direct solution above 10 keV, in units of $10^{-3}$ of $\ln A$; "construction" is the larger effect of a knot spacing of 0.14 and of smoothing the table's step at 0.12 GeV.

| $k$, $q$, $r$ [1/Mpc] | $\ln A$ | $\varphi$ [rad] | 1a | 2 | 3 | 4 and 5 | construction |
|---|---|---|---|---|---|---|---|
| 2e6, 2e6, 2e6 | −0.0003 | +0.0014 | −1.37 | +0.70 | −0.08 | −0.23 | 0.06 |
| 2e6, 2.449e7, 2.449e7 | **−0.0109** | −0.0060 | −1.57 | +6.57 | −16.0 | 0.00 | 0.42 |
| 2e6, 3e8, 3e8 | +0.0017 | +0.0032 | −1.53 | +2.18 | +0.52 | 0.00 | 0.05 |
| 2.449e7, 2e6, 2.449e7 | **+0.0200** | +0.0128 | −2.29 | +26.9 | −2.16 | −0.20 | 1.73 |
| 2.449e7, 2.449e7, 2.449e7 | **+0.0116** | −0.0359 | −1.31 | +32.6 | −21.0 | −0.01 | 0.76 |
| 2.449e7, 3e8, 3e8 | +0.0013 | −0.0035 | −1.53 | +7.62 | −4.73 | 0.00 | 0.09 |
| 3e8, 2e6, 3e8 | not resolved | not resolved | −1.83 | +1.41 | −0.97 | −0.07 | **4.12** |
| 3e8, 2.449e7, 3e8 | not resolved | −0.0140 | −1.60 | +0.27 | +2.17 | +0.03 | **2.13** |
| 3e8, 3e8, 3e8 | **−0.0321** | −0.0147 | −1.03 | +221 | −252 | 0.00 | 0.86 |

- **The construction of the fit is worth at most 0.41 %.** Where it exceeds the difference, in the two modes marked, there is no result about the physics.
- **The data is another matter:** the published fits made consistent, in place of the table, move $A$ by up to 25 %, at $(3\times10^8)^3$.
- **§11's step 5 does not reach these modes.** It lowers $T^2$ by 14 %, but after their source has died away.

**Over the 50 production $k$, for $q=r=k$,** from the direct solution alone:

| $k$ [1/Mpc] | median $\lvert\Delta\ln A\rvert$ | largest | mostly from |
|---|---|---|---|
| below 4e5 | **3.0e-2** | **+0.13** at 1e5 | step 5 |
| 4e5 to 5e6 | 8.2e-4 | 2.7e-3 at 4.3e6 | several |
| 5e6 to 2e7 | 6.3e-3 | 1.2e-2 at 7.0e6 | 2 and 3 |
| above 2e7 | 7.0e-3 | −3.2e-2 at 3.0e8 | 2 and 3, up to 0.26 each |

**Two regions, and two epochs.**
- **High $k$: the QCD crossover.** At $k = 3\times10^8$ the change is not there at $z = 5\times10^{12}$ and is complete by $5\times10^{11}$. That spans the time when $c_s^2$ is below 1/4 ($z$ from 0.9 to 1.86e12, 0.124 to 0.208 GeV). There a triangle with $q=r=k$ passes through resonance, $(q+r)c_s = k$. That the resonance is what makes it so sensitive is plausible and was not tested.
- **Low $k$: electron–positron annihilation.** At $k = 10^5$ the change arises at $z$ from 2.5e9 to 4e8. It is D2's: $dp/d\rho$ of all the radiation against the plasma's own $c_s^2$. The least $c_s^2$ there is 0.298 and 0.270.
  **No store reaches below $2\times10^6$/Mpc on either cosmology,** so the 13 % is not yet confirmed by production.

## 13. The same at low $k$, from stores (added 2026-12-31, by prompt 05)

Two stores of five $k$ from 1e3 to 1e5/Mpc, 25 triangles each. [`LOW_K.md`](LOW_K.md) has the tables.

- **§12's low-$k$ difference is confirmed by production.** For $q=r=k$, $\ln$ of the ratio of $A$ is −0.138, −0.235, −0.183, −0.326 and +0.131 at 1e3, 3.162e3, 1e4, 3.162e4 and 1e5. The other triangles differ by at most 0.030, but for two (−0.132 and −0.059).
- **The `QCD_Consistent` store agrees with the direct solution** to 5.0e-6 up to $k(1+z)/H = 10$ and 7.2e-4 to $10^5$.
- **The `QCD_Cosmology` store does not, below $z = 4.253\times10^7$ in three triangles** with $k=r=10^5$: 4.2 %, 0.4 % and 0.2 % for $q$ = 1e3, 3.162e3 and 1e4. Its step in $H$ at 10 keV puts a ripple into $G$ that production's spline misses by 2.1e-3, and that spline alone reproduces the wrong values.
  It needs a source still large at the step, so a $q$ or $r$ well below 1e5. `QCD_Consistent` has no step.
- **More exactly, the ripple is in the split of $G$ into an amplitude and a phase, not in $G$** (added the same day). With the pair of solutions that is smooth on the source's side, the same spline through the same nodes is right to 5.7e-8 ([`LOW_K.md`](LOW_K.md), "The ripple is in the split, not in $G$").
