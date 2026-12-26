# Prompt 01 — the adiabatic sound speed

**Campaign:** [`README.md`](README.md) · **Board items:** **S1**, **S2** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-24, at `bc9311305`.
**Decided (README §7 D2, 2026-12-26):** below 2 MeV $c_s^2$ is the same formula, $1/(3 + d\ln g_s/d\ln T)$, with no clamp. Nothing is left to confirm before dispatch.
**Where it runs:** the laptop, in a worktree of its own (symlink the venv). No Ray, no store, no lock.
**Changes production:** yes, `CosmologyModels/GenericEOS/`. **Commits:** one.
**Closes:** nothing. `[00-perturbation-sound-speed-is-p-over-rho-not-dp-drho]` closes with 02's certificate.
**Recommended model:** Opus.

---

## 0. What writing this prompt found

Read [`AUDIT.md`](AUDIT.md) §9 first; it corrects §0 to §8. The switch was prototyped in a scratch worktree and then discarded. From that:

1. **`BackgroundModel`, `main.py`, `WKB_Tk.py`, `exact_phase.py` and the $T$ equation need no change.** They read `wPerturbations` through the cosmology, and
   the splined derivatives stay good to 1.3e-11 at the nodes.
2. **Six tests fail after the switch.** Each holds a value recorded with the old $c_s^2$, and each passes on the unchanged tree:

   | Module (`ComputeTargets/tests/`) | Test | Holds |
   |---|---|---|
   | `test_background_cs_tau_friction` | `test_qcd_checkpoints` | `wkb_reference_data.json`, `QCDModel` |
   | `test_source_grid_density` | `test_rho_at_the_reference_checkpoints` | the same |
   | `test_convergence_reference` | `test_each_generation_is_the_grid_the_campaign_recorded` (v2, QCD) | 1996 nodes and a digest; the prototype gives 2001 |
   | `test_source_grid` | `test_the_production_grids_are_the_ones_the_campaign_recorded` | the same grid |
   | `test_source_grid` | `test_the_published_grids_are_bit_identical_and_guard_nothing` | the same grid |
   | `test_source_grid` | `test_the_guarded_nodes_are_counted_and_attributed` | 53 guarded nodes; the prototype gives 52 |

   The 1996-node grid is QCD at LambdaCDM's anchor, which only tests use. Production's own QCD grid does not move.
3. **`test_retire_samples_per_decade_tag` also pins `T_Z_REPRESENTATION_VERSION` at 6,** and fails once §1.2 raises it.
4. **The `QCDModel` references have a generator,** `docs/qcd-background-audit/generate_qcd_references.py`. On the prototype it took 145 s and cleared the first two failures above. In `QCDModel` it
   moved `cs_tau_minus_top`, `friction_F_minus_top`, `rho_T`, `primitives_at_rho_anchor` and `reference_floor`, besides its timings and `method`. `tau_minus_top`, `rho_G` and the
   other two models were identical.

---

## 1. What to change

### 1.1 The equation of state

1. **`GenericEOSBase.dlnGs_dlnT(T)`**, abstract. An equation of state that does not supply it must fail when it is constructed: a default of zero would
   silently give 1/3. The two test classes that subclass the base (`PureRadiationEOS`, and `_Smooth` in `test_numeric_break_points.py`) each supply their own.
2. **`GenericEOSBase.cs2(T)`** $= 1/(3 + d\ln g_s/d\ln T)$, concrete. Its docstring says that this is $dp/d\rho$ of a plasma in equilibrium, how it follows from
   $dp = s\,dT$ and $d\rho = T\,ds$, and how it differs from `w`.
3. **`QCD_EOS.dlnGs_dlnT(T)`**, analytic, one expression per piece of the fit:
   - the same comparisons against `T_LO`, `T_120_MEV` and `T_HI` as `Gs`, so that value and derivative always come from the same piece;
   - zero where `Gs` returns a constant, below `T_LO` and above `T_HI`;
   - **no clamp at `EOS_T_LO`**, unlike `w`. Say why in a comment: held at its 2 MeV value $c_s^2$ never returns to 1/3, and the sound phase drifts without limit (AUDIT.md §9.4).

   Build the derivative from the coefficients `Gs` already uses. Do not copy a coefficient: if a mass or a prefactor is a literal inside `Gs`, move it somewhere both can read, and
   show that `G` and `Gs` stay **bit-identical** on a dense set of temperatures.

### 1.2 The cosmology

1. **`LambdaCDM_GenericEOS.wPerturbations`** calls `eos.cs2(T)` in place of `eos.w(T)`. The weighting $\rho_r/(\rho_r+\rho_m)$ stays (D3). Its docstring says what it returns, and that the
   name is kept (D1).
2. **`wBackground` does not change.** Neither do `eos.w`, the declared break points or `LambdaCDM`.
3. **`T_Z_REPRESENTATION_VERSION` becomes 7,** with a row in the class's table. Version 6 set the precedent that the number covers the background a cosmology yields, not only $T(z)$. Without the change a store
   written before this prompt would serve its old `cs_tau`, `friction_F` and $T$ rows to the new code, with nothing to show it.

### 1.3 The recorded values

1. **`wkb_reference_data.json`:** regenerate the `QCDModel` block with its generator, and show that `RadiationModel` and
   `LambdaCDMModel` are byte-identical before and after, and that in `QCDModel` only what depends on $c_s^2$ moved: `tau_minus_top` and `rho_G` must not.
   Then the `convergence` block, with `docs/gktk-remedial/residual_convergence.py` (about nine minutes; run it in the background). It rewrites the whole block, LambdaCDM included, so first write it elsewhere
   with `--json-out`. If its decisions (scheme and orders) are unchanged and its LambdaCDM figures agree with the old ones to rounding, write it into the fixture. If not, stop and ask.
2. **The pinned grids and counts of §0 item 2:** measure the new values and record them, with the old ones in the log. Change no tolerance or threshold.
3. **Comments and docstrings that state the closure as $c_s^2 = w$ for every model,** in `CosmologyModels/` and `ComputeTargets/` (`_sound_speed_sq` among them), and the comment quoting the Gauss increment error (4.55e-15), which is re-measured.

### 1.4 Tests

In `CosmologyModels/tests/`, Ray-free, each seen to fail on the mutation named:
1. `QCD_EOS.dlnGs_dlnT` against a five-point difference of $\ln g_s$, on several hundred $T$ from `T_LO` to $10^4$ GeV that do not straddle a join. The prototype agrees to 1.3e-10. *Mutation:* drop one term.
2. One-sided values at 0.12 GeV: each side agrees with a one-sided difference of its own piece. *Mutation:* take the other piece's expression.
3. $c_s^2 = 1/3$ exactly where $g_s$ is constant, below `T_LO` and above `T_HI`, and **no plateau** between `T_LO` and 2 MeV. *Mutation:* add the clamp.
4. $c_s^2 \ne w$ in the crossover: at 0.143 GeV they differ by 0.050. *Mutation:* return `w`.
5. `wPerturbations` on `QCD_Cosmology` equals the weighted `eos.cs2`, and `wBackground` is bit-identical to its value before the change. *Mutation:* route `wBackground` through `cs2`.

---

## 2. Questions this prompt must answer

The log opens with these answers, each a number.

| # | Question | How |
|---|---|---|
| Q1 | Did anything move that should not have? | Bit for bit, before against after: `LambdaCDM`'s whole background; and on `QCD_Cosmology` $H$, $\epsilon$ and its derivatives, `wBackground`, $\tau$, $T(z)$, and production's source grid |
| Q2 | How far did $c_s^2$ move, and where? | The largest $\lvert\Delta c_s^2\rvert$ and its $T$; the step at 0.12 GeV before and after |
| Q3 | Are the tables still good? | The largest relative increment error of `cs_tau` and `friction_F` at order 4 against order 10 |
| Q4 | Does $T$ still depend on its start? | AUDIT.md §8's test on the real `QCD_Cosmology`, all 50 $k$: $T\,c_*(w^*)$ at horizon crossing from starts 5, 8 and 11 e-folds outside, before and after; median and largest. Instrument: `docs/one-loop-planning/accuracy_t_start.py`. **A measurement, not a pass condition** |
| Q5 | How far does $T$ move? | Amplitude and phase of $T$ at 0.02 GeV, after against before, at $k$ = 5e5, 1e6, 2e6, 3e6, 5e6 and 1e7/Mpc. AUDIT.md §9.3 predicts amplitude ratios, before over after, of −2.0e-2, −2.6e-2, −4.3e-2, −6.6e-2, −7.4e-2 and −2.8e-2 less one |

---

## 3. Acceptance

1. All eight test roots pass, at no lower a count than before. Run them concurrently, and `ComputeTargets` split by module.
2. Q1 finds **no** difference.
3. Every new test was seen to fail on its mutation.
4. `black --check` is clean on the changed files, and the diff holds only `CosmologyModels/`, the comments of §1.3, tests, the reference JSON, the two generators if they had to change, and this campaign's records.
5. The log holds a **draft addendum for spec 01 R4** (README D5): that $c_s^2 = w$ is the constant-$w$ closure and that the code uses $dp/d\rho$ of the plasma. The spec is not edited.

## 4. Stop and ask if

- Q1 finds any difference;
- a test fails that is not in §0 items 2 and 3;
- any consumer needs a change to work with the new $c_s^2$;
- Q4 comes out **worse** than today at the median.

## 5. The log and the commit

`logs/01-the-adiabatic-sound-speed.md`, in README §4's format, with the new answers to Q1 to Q5 first. The commit holds the code, tests, references, log, board (S1 and S2, the row for 01, the narrowed issue) and `docs/OPEN_ISSUES.md`.
