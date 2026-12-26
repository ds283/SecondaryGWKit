# The perturbation sound speed — implementation state

**Last updated:** 2026-12-26 · **Status: planned, 0 / 2 prompts landed.** Prompt 01 is written and ready to dispatch: README §7 **D2** was
decided on 2026-12-26 ($c_s^2 = 1/(3 + d\ln g_s/d\ln T)$ below 2 MeV too, no clamp). Prompt 02 is held until 01 lands.

**Campaign:** [`README.md`](README.md) · **Audit:** [`AUDIT.md`](AUDIT.md)

## 1. Prompts

| # | Prompt | Covers | Model | Written? | Landed? | Commit | Log |
|---|---|---|---|---|---|---|---|
| 01 | [The adiabatic sound speed](01-the-adiabatic-sound-speed.md) | **S1**, **S2** | Opus | ✍️ 2026-12-24 | ⬜ | — | — |
| 02 | Certify the switch with rehearsal pairs | **S3** | Opus to write; Sonnet to run | ⬜ held until 01 lands | ⬜ | — | — |

## 2. Items

| Item | Kind | Description | Prompt | Status |
|---|---|---|---|---|
| S1 | **DEFECT** | `wPerturbations` returns $p/\rho$ of the plasma; it must return $dp/d\rho$ | 01 | ⬜ |
| S2 | **RECORD** | The recorded values that follow from $c_s^2$ on QCD: the `QCDModel` references, two pinned grids and one count, the representation number | 01 | ⬜ |
| S3 | **CERTIFICATE** | Rule 7's pairs, LambdaCDM and QCD | 02 | ⬜ |

## 3. Active and unresolved issues

- **[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]** *(opened 2026-09-29 by the audit; moved here from the index 2026-12-24)* —
  `LambdaCDM_GenericEOS.wPerturbations` returns `eos.w(T)`$\,\rho_r/(\rho_r+\rho_m)$ with `eos.w` $= 4g_s/3g_\rho - 1 = p/\rho$. The transfer function
  needs $1/(3 + d\ln g_s/d\ln T)$. **Impact:** every $T$ on `QCD_Cosmology` and what is built on it: 2 % to 8 % in amplitude at 0.02 GeV for
  $k$ from $5\times10^5$ to $10^7$/Mpc (AUDIT.md §9.3), and 0.6 to 17 rad of sound phase from horizon entry to 2 MeV for $k$ from $10^7$ to $3\times10^8$ (§3.3).
  Radiation, LambdaCDM and the tensor sector are not affected.
  **Next step:** prompt 01, then 02's certificate.

- **[00-the-g-rho-and-g-s-fits-disagree]** *(opened 2026-12-24 while planning)* — `QCD_EOS` takes $g_\rho$ and $g_s$ from two separate fits (arXiv:1803.01038,
  App. C), and together they do not satisfy $d\rho = T\,ds$. The code takes $T(z)$ from $g_s$ and $H$ from $g_\rho$, so the $w$ its own $H$ implies differs from
  `wBackground` by up to **0.0319**, at 0.144 GeV. The coefficients match the paper; this is not a transcription error. **Impact,** once the sound speed
  is corrected (AUDIT.md §9.1 to §9.3):
  - $T$ at 0.02 GeV keeps an error of $5\times10^{-5}$ to $9\times10^{-3}$ in amplitude and up to 0.017 rad, for $k$ from $5\times10^5$ to $10^7$/Mpc;
  - $T$ still depends on where it starts, by up to $1.7\times10^{-3}$ between 5 and 11 e-folds outside the horizon, against $2.5\times10^{-6}$ when $\rho$ obeys $d\rho = T\,ds$;
  - the source term's $1/(1+w_0)$ is 2.5 % too small at 0.144 GeV;
  - below 2 MeV the sound phase keeps an offset of −31 rad at $k = 10^6$/Mpc, in proportion to $k$. Separate photon and neutrino temperatures are part of this.

  **A candidate repair,** not decided: keep $g_s$ and build $\rho$ from it, $\rho(T) = \rho(T_*) + \int_{T_*}^{T} T'\,ds$. From 2 MeV this moves $\rho$ by at
  most 1.7 %, at 0.165 GeV. It changes $H$, and so every QCD value, $G$ included. To settle first: the $g_s$ fit or the paper's own table; the step in $g_s$ at
  0.12 GeV; and what holds below 2 MeV. **Next step:** the user's decision, after 02 and **before `handover` 29a**; `handover` 31's QCD half needs it.

- **[00-the-matter-weighting-of-cs2-is-p-over-rho]** *(opened 2026-12-24 while planning)* — `wPerturbations` weights the plasma's value by $\rho_r/(\rho_r+\rho_m)$ on
  every model. That is $p/\rho$ of radiation and matter together; $dp/d\rho$ for the two moving together is $\tfrac13/(1 + 3\rho_m/4\rho_r)$. **Impact:** on LambdaCDM
  at $k = 10^6$/Mpc the sound phase would change by 0.0057 rad at $z = 10^8$ and 0.57 at $10^7$, in proportion to $k$ (AUDIT.md §9.5). **Neither form is exact** deep inside
  the horizon, where cold dark matter does not move with the radiation. The effect on the source integral is not measured. The user decided on 2026-12-24 to leave
  the weighting alone in this campaign. **Next step:** measure the effect on the source integral at the response redshifts the one-loop design will use, then decide.

## 4. Resolved issues

None yet.

## 5. Standing notes

- **The switch does not pass AUDIT.md §8's start test**, and is not expected to. Do not tune $c_s^2$ to make it pass. Taking $c_s^2$ from $H$ passes by construction, but
  with these fits it steps from 0.291 to 0.198 at 0.12 GeV (AUDIT.md §9.3).
