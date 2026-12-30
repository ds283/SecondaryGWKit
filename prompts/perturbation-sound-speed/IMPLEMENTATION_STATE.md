# The perturbation sound speed — implementation state

**Last updated:** 2026-12-30 · **Status: complete, 2 / 2 prompts landed.** Prompt 01 made the switch on 2026-12-26: `wPerturbations` on `QCD_Cosmology`
is $dp/d\rho$ of the plasma, with no clamp (README §7 D2). Prompt 02 certified it on 2026-12-28 with rehearsal pairs on the Mac Studio
([`CERTIFICATION.md`](CERTIFICATION.md)): LambdaCDM did not move, and on QCD nothing outside the $T$ side did. One issue waits for the user:
`[00-the-matter-weighting-of-cs2-is-p-over-rho]`. `[00-the-g-rho-and-g-s-fits-disagree]` was closed on 2026-12-30 by `qcd-consistent-eos` prompt 04.

**Campaign:** [`README.md`](README.md) · **Audit:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Model | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|---|
| 01 | [The adiabatic sound speed](01-the-adiabatic-sound-speed.md) | **S1**, **S2** | Opus | ✍️ 2026-12-24 | ✅ 2026-12-26 | *"Give the transfer function the plasma's dp/drho"* | [log](logs/01-the-adiabatic-sound-speed.md) |
| 02 | [Certify the switch with rehearsal pairs](02-certify-the-switch-with-rehearsal-pairs.md) | **S3** | Sonnet to run | ✍️ 2026-12-26 | ✅ 2026-12-28 | *"Certify the sound-speed switch with rehearsal pairs"* | [log](logs/02-certify-the-switch-with-rehearsal-pairs.md) |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| S1 | **DEFECT** | `wPerturbations` returns $p/\rho$ of the plasma; it must return $dp/d\rho$ | 01 | ✅ |
| S2 | **RECORD** | The recorded values that follow from $c_s^2$ on QCD: the `QCDModel` references, two pinned grids and one count, the representation number | 01 | ✅ |
| S3 | **CERTIFICATE** | Rule 7's pairs, LambdaCDM and QCD | 02 | ✅ [`CERTIFICATION.md`](CERTIFICATION.md) |

## 3. Active and unresolved issues

- **[00-the-matter-weighting-of-cs2-is-p-over-rho]** *(opened 2026-12-24 while planning)* — `wPerturbations` weights the plasma's value by $\rho_r/(\rho_r+\rho_m)$ on
  every model. That is $p/\rho$ of radiation and matter together; $dp/d\rho$ for the two moving together is $\tfrac13/(1 + 3\rho_m/4\rho_r)$. **Impact:** on LambdaCDM
  at $k = 10^6$/Mpc the sound phase would change by 0.0057 rad at $z = 10^8$ and 0.57 at $10^7$, in proportion to $k$ (AUDIT.md §9.5). **Neither form is exact** deep inside
  the horizon, where cold dark matter does not move with the radiation. The effect on the source integral is not measured. The user decided on 2026-12-24 to leave
  the weighting alone in this campaign. **Next step:** measure the effect on the source integral at the response redshifts the one-loop design will use, then decide.

- **[02-gkwkb-metadata-reused-is-not-declared-volatile]** *(opened 2026-12-28 by prompt 02)* — `GkWKBIntegration`'s `metadata` holds the key `reused`: whether the
  worker process already had that $k$'s phase in its cache. That depends on how Ray shared out the tasks. The factory's `VOLATILE_COLUMNS` does not cover it, and lists whole columns
  only. **Impact:** `tools/store_value_diff.py` counts the row as different and exits 1 on two builds that agree in every value: 24 rows on the LambdaCDM pair and
  36 on QCD. No value is wrong. `TkWKBIntegration` has the same key; each $k$ has one $T$ task, and it did not differ. **Next step:** let a factory declare a key of a
  JSON column volatile and have the tool report it apart, or give `reused` a column of its own and declare that.

- **[02-qcd-levin-integrals-take-longer-per-evaluation]** *(opened 2026-12-28 by prompt 02)* — on the QCD pair the Levin part of the source integrals took 23 % longer after the switch
  (115,764 s to 142,458 s, summed over rows) for 3 % more evaluations; the build took 6 h 54 min against 5 h 41 min. The analytic integrals of the same rows took the
  same time, and on LambdaCDM nothing changed. The time per evaluation rose by 15 % in the median, spread over hundreds of rows. **Impact:** cost only. The cause has not been shown,
  and one build of each does not separate the code from the machine. **Next step:** time a few of the slowest rows ($k = q = r = 2\times10^6$/Mpc, $z_{\rm response} < 10^7$)
  in both trees, alone and without Ray.
  **Narrowed 2026-12-30** by `qcd-consistent-eos` prompt 04, which built the after side again with the same code for this cosmology. The rows' Levin time is 141,890 s against 142,458 s, for the same evaluations, and the build's wall time repeats to 0.1 %. So on that machine a build's time repeats to 0.4 %, and the 23 % is not scatter of that kind.
  The before side was built once only, and the cause is still not shown.

## 4. Resolved issues

- **[00-the-g-rho-and-g-s-fits-disagree]** *(opened 2026-12-24 while planning; **closed 2026-12-30 by `qcd-consistent-eos` prompt 04**)* — `QCD_EOS` takes $g_\rho$ and $g_s$ from two separate fits (arXiv:1803.01038,
  App. C), and together they do not satisfy $d\rho = T\,ds$. The code takes $T(z)$ from $g_s$ and $H$ from $g_\rho$, so the $w$ its own $H$ implies differs from
  `wBackground` by up to **0.0319**, at 0.144 GeV. The coefficients match the paper; this is not a transcription error. **Impact,** once the sound speed
  is corrected (AUDIT.md §9.1 to §9.3):
  - $T$ at 0.02 GeV keeps an error of $5\times10^{-5}$ to $9\times10^{-3}$ in amplitude and up to 0.017 rad, for $k$ from $5\times10^5$ to $10^7$/Mpc;
  - $T$ still depends on where it starts, by up to $1.7\times10^{-3}$ between 5 and 11 e-folds outside the horizon, against $2.5\times10^{-6}$ when $\rho$ obeys $d\rho = T\,ds$.
    **Corrected 2026-12-26 by prompt 01:** that is with the start normalised at the $w$ implied by $H$. Normalised at `wBackground`, as `accuracy_t_start.py` does, it
    is $5.4\times10^{-6}$ in the median and $3.0\times10^{-5}$ at most over 50 $k$ (log 01, Q4), so this is not a reason for a repair;
  - the source term's $1/(1+w_0)$ is 2.5 % too small at 0.144 GeV;
  - below 2 MeV the sound phase keeps an offset of −31 rad at $k = 10^6$/Mpc, in proportion to $k$. Separate photon and neutrino temperatures are part of this.

  **A candidate repair,** not decided: keep $g_s$ and build $\rho$ from it, $\rho(T) = \rho(T_*) + \int_{T_*}^{T} T'\,ds$. From 2 MeV this moves $\rho$ by at
  most 1.7 %, at 0.165 GeV. It changes $H$, and so every QCD value, $G$ included. To settle first: the $g_s$ fit or the paper's own table; the step in $g_s$ at
  0.12 GeV; and what holds below 2 MeV. **Next step:** the user's decision, after 02 and **before `handover` 29a**; `handover` 31's QCD half needs it.

  **Assigned (2026-12-28):** to [`qcd-consistent-eos`](../qcd-consistent-eos/README.md), planned on the user's decision to keep `QCD_Cosmology` as it is and to add a consistent
  cosmology beside it. The candidate repair above is not used: that campaign fits one pressure function to the paper's own table (its AUDIT.md §4).
  Its AUDIT.md §2 also finds that below 2 MeV the code's $H$ is right and `wBackground` is off by up to 0.034, because of this repository's own clamp.

  **Closed 2026-12-30,** by [`qcd-consistent-eos`](../qcd-consistent-eos/CERTIFICATION.md) prompt 04. `QCD_Cosmology` keeps the mismatch by the user's decision, for comparison with published work. `QCD_Consistent` has none, and its first store is certified.
  Removing the mismatch and taking the paper's table move the source integral's late amplitude by at most 3.2 % over the nine modes of the stores; each alone moves it by up to 25 %.

- **[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]** *(opened 2026-09-29 by the audit; moved here from the index 2026-12-24)* —
  `LambdaCDM_GenericEOS.wPerturbations` returned `eos.w(T)`$\,\rho_r/(\rho_r+\rho_m)$ with `eos.w` $= 4g_s/3g_\rho - 1 = p/\rho$. The transfer function
  needs $1/(3 + d\ln g_s/d\ln T)$. **Impact:** every $T$ on `QCD_Cosmology` and what is built on it: 2 % to 8 % in amplitude at 0.02 GeV for
  $k$ from $5\times10^5$ to $10^7$/Mpc (AUDIT.md §9.3), and 0.6 to 17 rad of sound phase from horizon entry to 2 MeV for $k$ from $10^7$ to $3\times10^8$ (§3.3).
  Radiation, LambdaCDM and the tensor sector are not affected.
  **Narrowed 2026-12-26 by prompt 01:** the code is fixed. `wPerturbations` calls `GenericEOSBase.cs2`, and `T_Z_REPRESENTATION_VERSION` is 7.
  Before against after, $T$ at 0.02 GeV moved by the 2.0 % to 7.4 % that AUDIT.md §9.3 predicted, and LambdaCDM and QCD's $H$, $\epsilon$, $w$, $\tau$, $T(z)$ and
  production source grid are bit-identical (log 01). Existing QCD stores still hold the old values.
  **Closed 2026-12-28 by prompt 02:** P1 and P2 hold on both pairs. LambdaCDM's 7,500 rows are bit-identical but for two things that are not values of that model, and on QCD
  every $G$ class and every column that $c_s^2$ does not reach is bit-identical. $T$ moved as predicted in every tabulated entry. The source integral moved, over the 445
  rows converged and not phase-limited, by 3.6e-3 in the median and by up to 4.7 % of its peak ([`CERTIFICATION.md`](CERTIFICATION.md)). QCD stores built before
  `cf34a7deb` still hold the old values; `T_z_representation` 7 keeps them from being served to the new code.

## 5. Standing notes

- **AUDIT.md §8's start test after the switch** (log 01, Q4): from 5 e-folds outside, 5.4e-6 in the median and 3.0e-5 at most, against 1.3e-3 and 3.5e-3 before
  and LambdaCDM's 2.5e-6. It holds only if the start is normalised at `wBackground`; at the $w$ implied by $H$ it is 2.8e-4 and 1.7e-3. Do not tune $c_s^2$ to improve it. Taking $c_s^2$ from $H$ passes by construction, but
  with these fits it steps from 0.291 to 0.198 at 0.12 GeV (AUDIT.md §9.3).
