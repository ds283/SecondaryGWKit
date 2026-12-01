# levin-phase-floor 08, Part A (prompt section 2): the trust check's blind spot, measured — log of the measuring agent

**Subject:** prompt 08 section 2 (2.1–2.7) as dispatched by the laptop orchestrator (orchestrator note section A.2),
with the orchestrator's three messages during the run (state/orchestrator_messages_08.md).
**Commit:** none; the records are committed by the orchestrator.
**Result: at section 2.7's planned stop. No section 8 condition was met.** Every replay at 07d's code reproduces its record
bit for bit (4,294 calls, 2,619 leaves). Table 3: on the carriers, three signals catch every understating leaf; on the
whole sample none does, and the best (SKS, the leaf re-solved on its knot intervals) catches 84 of 86. Table 4: four
variants built on SKS qualify (VKR, VKR5, VKD, VKDV); VCKR qualifies with 15 calls more unconverged; VN2R does not.
Nothing is recommended here: the user chooses at the stop.

Run on the Mac Studio (mps026298), Python 3.13.16, in the worktree `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-b97e619`
detached at the dispatch SHA `b97e6198`, whose code is 07d's (`2e6fee05`; `AdaptiveLevin/levin_quadrature.py` `90e2cd3a…`,
`tools/filon_reference.py` `d37e633b…`; `git diff --stat 2e6fee05 HEAD -- AdaptiveLevin ComputeTargets LiouvilleGreen tools`
empty). Records: `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/` (below `R/`). Started
2026-11-30T12:12:33Z (`state/started_utc.txt`); stopped 2026-12-01T02:40Z. Ray-free (no Ray process at any time); no lock;
no store opened but A3 v2's certified scratch copy, read only. At most six computing processes at any time except as
deviation 7 says.

## What shipped

All under `R/`; nothing written in the worktree or in any protected input (verification.md).
- **`scripts/`:**
  - 07d's census harness, byte for byte (273 files; `out/scripts_07d_census_sha256_source.txt`), its `prov.py` changed only
    in its tree, marked "prompt 08" (`out/diff_prov_08.txt`); 07d Part A′'s scripts in `from_07d_a2/` (39 files), diag5's
    driver, launcher, `refs_diag5.py` and the addendum's `ref48_add.py` in `from_07d_diag5/` and `from_07d_a2_addendum/`,
    refs7's reading scripts in `from_07d_refs7/`, all byte for byte (`out/scripts_*_sha256_source.txt`);
  - changed copies, each with its diff in `out/`: `run_08.py`, `launch_08.py` (diag5's; cwd the worktree), and
    `leafref_rb08.py`, `refs_feats_rb08.py`, `refs_inputs_rb08.py`, `refs_projection_rb08.py`, `plan_refs_rb08.py` (refs7's);
  - new: `prov08.py`, `rec08.sh`, `index_census_08.py`, `extract_leaves_08.py`, `knots_worker_08.py`, `capture_worker_08.py`,
    `plan_capture_08.py`, `a2_loader_08.py`, `leaf_bm_08.py`, `make_bm_spec_08.py`, `plan_bm_08.py`, `select_sample_08.py`,
    `select_rb_08.py`, `ref48_bm_08.py`, `plan_ref48_08.py`, `score_rb_08.py`, `make_variants_08.py`, `make_sids_08.py`,
    `plan_replay_08.py`, `replay_08.py`, `tables_bc_08.py`, `tables_bm_08.py`, `tables_bs_08.py`, `tables_extra_08.py`,
    `score_variants_08.py`, `protected_08.py`, `kept_08.py`; the variants `variants_08/levin_quadrature_<V>.py`.
- **`state/`:** `seeds_08.json` (written before any draw), `sample_bm_order.json` and `selection_rb.json` (saved before any
  solve), `columns_tables.md` (fixed before any variant), `rule_ref48_and_topup_08.md` (fixed before either was read),
  `variants_08.json`, every plan, purpose and scope, the leaf specs, `census_index.json.gz`, `leaves/` and `knots/` (per
  leaf, 16 workers), `captures/` (capture1, capturerb, capture2), `orchestrator_messages_08.md`, `superseded/`.
- **`out/`:** **`tables/`** `t1_bc`, `t2_bm`, `t2b_accounting`, `t3_bs`, `t4_variants`, `t5_cost` (`.md` and `.json`);
  `bc_trusted_leaves.npz`, `bc_calls.json`, `bm_leaves.json`; `bm/` (2,620 leaf records), `bm_ref48/` (1,464), `replays/`
  (7 codes x 4,294), `refs/` ((Rb) inputs, projection, 72 reading files, `rb_refs.json`), `variants/` (diffs),
  `projection_08.md`, `protected_after.txt`, `cmd/` and `commands.log`, each run's `*_results.json`.
- **Registered runs** (`var/runs/levin-phase-floor-08-*`), all `done`, every command exit 0:

  | run | what | wall |
  |---|---|---|
  | `knots-20261130T122501` | knot pass, 18,560 units | 16 m |
  | `capture1-20261130T124653` | 1,363 calls captured | 5 m |
  | `capturerb-20261130T130257` | 30 calls | 2 m |
  | `bm1-20261130T130632` | B-M batch 1 + carriers, 1,646 leaves | 1 h 18 m |
  | `rb08-20261130T142541` | (Rb) readings, 72 commands | 2 h 07 m |
  | `ref48a-20261130T163326` | 48-point pass, 638 leaves | 2 h 41 m |
  | `capture2-20261130T191547` | 988 calls | 5 m |
  | `bm2-20261130T192043` | B-M batch 2, 974 leaves | 48 m |
  | `replay-20261130T200953` | 07d's code + 6 variants x 4,294 calls | 2 h 54 m |
  | `ref48b-20261130T230511` | 48-point pass, 826 leaves | 3 h 28 m |

- `KEPT_ON_MAC_STUDIO.txt` (every pickle and every file over 2 MB, SHA-256 and size), `verification.md`, `issues.md`.

## What the region pickles hold (section 2.2's first question)

07d's 16 `regions_*.pkl` hold, per returned leaf of every call (group `regions`, analytic `other_regions`), 07d's census
worker's `_region_arrays_06g` and `_region_arrays_07`: span, depth, type, abserr, phase_err, delta1, delta2, r, declared
resolution, trusted, value, V_P, value kind, e′ (budget_err), the floor's parts, window and guard flags; and per call
`route_07a`, every solve's span, **V** and role/flags (so V of each returned leaf is read there, matched by span and the
`returned` flag: 3,740,141 of 3,740,141 found). **They do not hold the knots.** No census replay with a leaf instrument
was needed for them: the knots were read by a capture-only pass (deviation 3), projected (27 min) and run registered
(16 min).

## The tables

### Table 1 — B-C (`out/tables/t1_bc.md`)

- **2,021,782 trusted Levin leaves in 211,579 calls** (both rtols). Knot pass: 0 units in error, 0 unmatched, 0 leaves
  not reached. Group calls are read by production_edges on every call; analytic calls by Part A′'s analytic reader
  where it reads (cosine components) and **unread** where it cannot (the three-Bessel sine component): 272,609 leaves.
- **Group leaves by knots** (1e-7 / 1e-8): 0: 2,483 / 2,547; 1–4: 170,038 / 170,415; 5–19: 359,683 / 362,178; 20–59:
  136,960 / 131,055; **60+: 69,829 / 71,632**. No analytic leaf has 20 or more knots read.
- **Calls whose trusted Levin leaves of a band declare ≥ 0.9 of the call's abserr:** 20–59 knots 2,350 / 1,987; 60+
  1,428 / 1,298; 5–19 1,386 / 1,360.

### Table 2 — B-M (`out/tables/t2_bm.md`; accounting `out/tables/t2b_accounting.md`)

- **Drawn:** 27 non-empty strata (knot band x kind x V/π band below 10³; the unread band its own), 48 a stratum (batch 1),
  and positions 48–143 in the 11 strata below 40 scored (batch 2); 2,270 sample leaves, plus 350 carrier leaves (every
  trusted Levin leaf of V/π < 10³ of the carrier calls at both rtols) and 07c's control leaf k22. 2,620 records in all.
- **Reproduced 2,619 of 2,619 07d leaves** (V_P, Q, δ1, δ2, r and V equal to the census by hex); the 07c leaf is measured
  without the check. Two leaves failed after reproducing, in the reference's v3 σ̂ least squares (`chebfit` SVD), not in
  any Levin solve: `0|g|60-1e3#133` (0 knots, V/π 654) and `unread|a|60-1e3#113` (unread, V/π 953).
- **Scored 1,414** (settled and the verdict of Q against e′ decided): **86 understate, 1,328 bounded**. Strata below 40
  scored, and why (t2b section 1): `0|g|20-60` (66 drawn, exhausted, 0 scored), `0|g|60-1e3` (140, exhausted, 0),
  `0|a|60-1e3` (6 of 144), `1-4|a|60-1e3` (5), `1-4|g|60-1e3` (14), `5-19|a|60-1e3` (11), `unread|a|60-1e3` (7): in each,
  nearly every unscored leaf is undecided with eps/e′ above 10, most above 10³ (the reference's own noise, not the
  leaf's error, decides). `1-4|g|60-1e3`'s scored share, 14/144 = 0.097, is below the rule's 10 %, so no batch 3 was
  drawn anywhere.
- **Where the understating leaves are:** 60+|g|60–1e3 50 (of 97 scored), carriers 16, 20–59|g|60–1e3 9, 60+|g|20–60 5,
  1–4|g|10–20 2, 5–19|g|60–1e3 2, 20–59|g|20–60 1, 0|a|60–1e3 1. Largest |te_Q|/e′ 27.6 (the analytic leaf below), else
  15.0 (12977 #3's carrying leaf).
- **The mechanism** (86 understating against 1,328 bounded, medians):
  - **the error is shared:** te_P, te_H, te_Q of one sign on 86/86 (bounded 35 %); the shared part s is 1.6 δ1
    (bounded 0.04 δ1);
  - **order:** the quarters at N − 8, N + 8, 2N leave |te_Q| at 0.99, 0.67, 0.19 of itself (bounded 1.32, 0.92, 0.80);
  - **knots:** the leaf re-solved on its knot intervals leaves 8.3 × 10⁻⁵ of |te_Q| (production route) and 3.0 × 10⁻⁴
    (Levin forced); groups of 8 intervals 0.067; **the split at the knot nearest the midpoint (07d's K) 1.00**; composite
    CC₉₃ on the intervals 8.3 × 10⁻⁵ (bounded: 0.72, 0.20, 3.1, 2.2, 0.92);
  - **another method on the whole leaf:** CC₉₃ and CC₁₈₅ do not resolve these leaves (V/π median 122);
  - **the value closest** (V_P, Q, CC₉₃): understating V_P 58, Q 25, CC₉₃ 1, undecided 2; bounded Q 520, V_P 83, CC₉₃ 36,
    undecided 689. V_P against Q: understating V_P 59 / Q 26; bounded Q 849 / V_P 99.
  - So the shared error is the collocation's failure to resolve the amplitudes' piecewise structure at the table knots:
    it moves with the order (partly), vanishes when the leaf is solved between its knots, and does not move when the
    leaf is halved at a knot.
- **The 48-point passes** (two registered runs, 1,464 leaves): of 1,464, 205 moved undecided → bounded, 4 undecided →
  understates, 5 understates → undecided, 1 understates → bounded, 72 confirmed understating, 1,154 stayed undecided;
  23 were "moving at 2,048" and kept v4 (each leaf's v4 verdict is kept beside its final one, `verdict_Q_v4`).
  **The batch-1 misses:** `0|a|60-1e3#020` (analytic, 0 knots) is bounded on ref48 (|te_Q|/e′ 0.13; it understated at 5.6
  on v4); `1-4|g|60-1e3#029` (3 knots) is undecided on ref48 (0.95, eps/e′ 1.47; 51.5 on v4).

### Table 3 — B-S (`out/tables/t3_bs.md`)

On 1,414 scored leaves (86 understating, 1,328 bounded); a signal refuses where signal/D > 1 (D = e′); qualified = refuses
every understating leaf:

| signal | detects | false refusals | carriers | qualified |
|---|---|---|---|---|
| SK1 (any knot) | 85/86 | 1,068/1,328 | 16/16 | no |
| SK20 / SK60 / SK80 | 81 / 71 / 63 | 362 / 142 / 79 | 16 / 16 / 15 | no |
| SN32 (Q at N + 8) | 45 | 30 | 7 | no |
| SN48 (Q at 2N) | 68 | 10 | 12 | no |
| SX185 (CC₁₈₅) | 83 | 271 | 16 | no |
| **SKS** (re-solve on the knot intervals) | **84** | **11** | **16/16** | no |
| SCK (composite CC₉₃ on the knot intervals) | 84 | 54 | 16/16 | no |

- **None qualifies on the whole sample** (section 2.4: "if none qualifies, say so, with the best"): the best is SKS. Its
  two misses: `0|a|60-1e3#139` (analytic, 0 knots, V/π 327: no knot signal can be formed; |te_Q|/e′ 27.6 on v4, eps/e′
  22.9, its ref48 moving at 2,048; V_P, the halves, Q and every order agree to ~10⁻²⁷ against a claimed error of
  5.6 × 10⁻²⁴ — consistent with a reference failure, not shown) and `20-59|g|60-1e3#143` (24 knots, V/π 131, |te_Q|/e′
  1.011 on ref48, SKS ratio 0.978).
- **The smallest ratio among SKS's detections**: 1.0045 on `60+|g|20-60#014` (98 knots, V/π 55, |te_Q|/e′ 1.0043 on
  its reference: a leaf that barely understates, and K is close to the truth, so |K − Q| ≈ |te_Q|); next 1.021 and
  1.083. The smallest ratio over all understating leaves is 0.978 (the miss above).
- **On the carriers every one of SKS, SCK, SK1–SK60, SX185 detects 16/16**, so section 8's "no signal qualifies on the
  carriers" is not met.
- **Value choices** (declaration unchanged): returning K makes 84 understating leaves bounded and 6 bounded leaves
  understate (of 1,153 with K); V_P 31 and 88; CC₉₃ 1 and 461.

### Table 4 — the variants (`out/tables/t4_variants.md`)

The variants (`state/variants_08.json`, diffs `out/variants/`), each 07d's module with marked blocks: knots arrive through a
new keyword `knots=None` of `adaptive_levin_sincos` (prompt section 1); on a trusted Levin leaf the signal is formed after
07d's test and rate rules; VKR refuse on SKS (any knot); VKR5 refuse on SKS (5+ knots); VKD declare D + |K − Q|; VKDV the
same and return K; VCKR refuse on SCK; VN2R refuse on SN48 (no knots). On calls whose knots cannot be read (1,760 of 3,499
analytic calls) the knot variants behave as 07d's code, counted.

| code | honest | dishonest | unconverged | conv lost / gained (4,294 calls) | qualifies |
|---|---|---|---|---|---|
| 07d's code | 480 | 12 | 1 | – | – |
| VKR, VKR5, VKD, VKDV | 492 | 0 | 1 | 0 / 0 | yes |
| VCKR | 478 | 0 | 15 | 16 / 0 | yes |
| VN2R | 488 | 4 | 1 | 0 / 0 | no (R2-28 at both rtols, 1.10) |

- 493 scored referenced calls: Part A′'s sets (Ra 60, Rt 60, regression 295, R2-28 4), refs7's seven at both rtols (14),
  (Rb) 30 at both rtols (60). At 07d's code the 12 dishonest are R2-28 (4, 1.10), refs7's six (the five 07d
  understates on at their census rtol, and 37337 #1 at 1e-7 too, 1.12) and (Rb)'s `h-1e-*-2-21710 #3` (1.10, both rtols); under the four SKS variants all are honest.
- **The carriers under each variant** (ratio |v − ref| / abserr): R2-28 0.0285 (VKR, VKR5), 0.515 (VKD), 0.00017 (VKDV),
  0.028 (VCKR), 1.10 (VN2R); refs7's calls 5 × 10⁻⁷–0.097 under VKR; the 07c control honest everywhere.
- **Leaf-level false refusals** (t2b section 4): VKR 11 bounded leaves of 1,328 (signal/D 1.01–1.88), VKR5 2, VCKR 54
  (signal/D up to 6 × 10⁷), VN2R 10; VKD/VKDV refuse nothing and multiply D on 1,068 bounded leaves by a median 1.022
  (90th percentile 1.38, max 2.88).

### Table 5 — cost (`out/tables/t5_cost.md`), against 07d's code, over the 4,294 replayed calls

| variant | group calls: regions / solves / wall | analytic: wall | extra solves (g) | refusals or re-declarations (g) |
|---|---|---|---|---|
| VKR | 1.144 / 1.146 / 2.50 | 1.036 | 714,554 | 3,692 refusals of 29,163 checks |
| VKR5 | 1.094 / 1.096 / 2.32 | 1.018 | 685,326 | 2,040 of 21,295 |
| VKD | 1.004 / 1.004 / 2.21 | 1.029 | 668,949 | 26,179 re-declared |
| VKDV | 1.004 / 1.004 / 2.21 | 1.033 | 668,949 | 26,179 re-declared, values changed |
| VCKR | 2.017 / 2.033 / 5.80 | 1.118 | 852,194 | 33,249 of 50,761 |
| VN2R | 1.057 / 1.057 / 1.57 | 1.177 | 112,272 | 1,101 of 28,068 |

(Solves counted by 07d's own counter exclude the signal's: the extra solves are the `num_08_extra_solves` column.)

## Predictions and verdicts

Section 2 states no numerical prediction. The stop conditions of section 8 that apply to Part A:
- **a replay at 07d's code that does not reproduce: not met** — 4,294 of 4,294 calls (4,220 against Part A′'s V93T10
  records in `replay` and every returned leaf; 74 against 07d's census in value, abserr, converged, num_regions,
  max_depth) and 2,619 of 2,619 leaves (V_P, Q, δ1, δ2, r, V against the census arrays).
- **the projection beyond 36 hours: not met** — about 8 h projected first (out/projection_08.md), 12 h and 16 h on the two
  additions, each reported before it ran; 14.4 h taken.
- **no signal qualifies on the carriers: not met** — SKS, SCK and others detect 16/16.

## Deviations from the prompt and the brief

1. **07d's census harness copied whole into `scripts/`, its `prov.py` changed in its tree** (the census's tree `80804e7` is
   removed; the worker checks the tree's HEAD). **STRUCTURALLY REQUIRED.**
2. **My provenance module is `prov08.py`,** not `prov.py` (the harness's name); the checkpoint index was re-run after the
   rename (v1 in `state/superseded/`). Part A′'s scripts, which import their own `prov`, are loaded by `a2_loader_08.py`
   (Part A′'s `prov` in `sys.modules` for their import only). **STRUCTURALLY REQUIRED.**
3. **Knots and integrands come from capture-only passes:** each unit rebuilt as 07d's census worker does it, its compute
   run with `adaptive_levin_sincos` replaced by a stub that solves nothing; every call's span, label and atol, and the
   number of calls, matched to 07d's census (all 18,560 units and all 2,381 captured calls matched). A capture proves no
   value: every leaf and call taken from one is reproduced against the census before anything is read. A full census
   replay would have cost about 22 h. **IMPLEMENTATION CHOICE.**
4. **Every command's cwd is the worktree** (the brief); diag5's driver ran its jobs in the records directory, so
   `run_08.py` and `launch_08.py` are copies changed only there. **STRUCTURALLY REQUIRED.**
5. **`py_compile` wrote a `__pycache__` into `R/scripts/`** (five `.pyc`, my own scripts); removed at once. Nothing was
   written in the worktree. **UNINTENDED DRIFT.**
6. **The knot smoke v1 chose units with no calls** (`state/superseded/`); v2 used units with calls. **UNINTENDED DRIFT.**
7. **The cost probe ran unregistered and one worker passed ten minutes.** 13 leaves (out of 14) took 1–23 s; the sixth
   worker held 07c's control leaf k22 (ref48, 21 min in diag5) and its 0|a leaf; I stopped it by pid at 10 min
   (`out/cmd/11-probe-w5.txt`, exit 143, nothing written for it). k22 was then measured in the registered B-M run
   (1,307 s). The orchestrator: log it so, and register from the start anything that could pass ten minutes.
   **UNINTENDED DRIFT.**
8. **The probe's 13 leaves were read (v4) before the projection was reported**, to cost the B-M step; they sit in
   `state/probe/` and are not in any table (the same leaves were re-measured in the registered runs). **IMPLEMENTATION CHOICE.**
9. **refs7's scripts copied with a fault refs7 recorded** (a comment inside a call; three title lines): found by an `ast`
   parse before anything ran, fixed by moving the marker. **UNINTENDED DRIFT.**
10. **(Rb)'s plan backstop raised by hand** from refs7's 7,200 s to 14,400 s (the projection was 8,688 s; the original
    plan is in `state/superseded/`). **IMPLEMENTATION CHOICE.**
11. **The 48-point rule where v4 is undecided:** batch 1 read ref48 only where v4 did not settle (diag5's `one_leaf`); the
    prompt asks for it where v4 is undecided, so a second pass was fixed (state/rule_ref48_and_topup_08.md section 1) and
    run on both batches. It also re-read every understating leaf to confirm it (v4 can understate its own error).
    The rule's screen for leaves ref48 cannot decide excluded none (v4's eps on those leaves is set by its change term,
    not its noise). **STRUCTURALLY REQUIRED** (the prompt) / **IMPLEMENTATION CHOICE** (the confirmation and the screen).
12. **The top-up stops short of "exhausted":** batch 2 (96 more) in strata below 40, batch 3 only where 400 draws could
    plausibly reach 40 (scored share ≥ 10 %); none qualified (the nearest 9.7 %). Seven strata end below 40, two of them
    exhausted. **IMPLEMENTATION CHOICE.**
13. **Strata:** the unread knot band is a stratum of its own (analytic sine components); call kind is group/analytic;
    both rtols are pooled in a stratum. **IMPLEMENTATION CHOICE.**
14. **D is e′** (`budget_err`, what enters the call's abserr), as diag5; the trust declaration max(abserr, δ1)/(1 − r) is
    recorded beside it. **IMPLEMENTATION CHOICE.**
15. **The carriers' leaves** are every trusted Levin leaf of V/π < 10³ of the carrier calls at both rtols (350), with
    diag5's carrying leaves among them; 07c's control leaf k22 is measured at 07d's module without the census check (it
    is not a leaf of 07d's census). R:a:W2-0-12977-5's 59.4π region is not a returned trusted leaf at 07d's code (refused
    at 10π) and is represented by the call's leaves and the call. **STRUCTURALLY REQUIRED.**
16. **The signals and variants were chosen on batch 1 and the carriers,** before batch 2 and the second 48-point pass
    were read; table 3 is re-scored on everything. **IMPLEMENTATION CHOICE.**
17. **The variants' signal solves call `_adaptive_levin_subregion` directly** (07d's own solve counters untouched; the
    extra solves counted in `num_08_extra_solves`). **IMPLEMENTATION CHOICE.**
18. **Faults of my scripts, each caught before its output was used:** the batch-2 spec v1 walked every stratum and stopped
    at an uncaptured call; the replay plan v1 named a placeholder variant; `replay_08.py` v1 read hex rtol/atol as floats
    and v2 named `cap:` outputs by a path; `score_variants_08.py` v1/v2 read hex counts and walls as numbers, v3 printed
    zero convergence changes as "–". Every superseded output is in `state/superseded/`. **UNINTENDED DRIFT.**
19. **Table 2's v1 and v2** (before the 48-point passes) are kept in `state/superseded/`; the final tables are v3.
    **IMPLEMENTATION CHOICE.**

## Verification performed

See `verification.md`: the protected inputs (4,391 files, 0 differ), the worktree and main checkout, the registry, Ray,
the replays, the leaf reproductions, the module SHA-256 in every leaf and replay record, the exact arithmetic.

## Observations not acted on

1. On the four SKS variants, every scored referenced call is honest, including (Rb)'s one dishonest call at 07d's code.
2. VCKR's false refusals reach signal/D 6 × 10⁷: composite CC₉₃ on knot intervals is wrong by many orders on some leaves
   (high V between knots).
3. Analytic calls: 1,760 of 3,499 replayed carry no readable knots (`[07d-knot-readers-miss-the-three-bessel-sine-component]`).
4. Leaf references at V/π ≥ 60 on analytic and 0–4-knot strata are mostly at their own noise floor (eps/e′ ≫ 1): those
   strata cannot be scored by v4 or ref48.
5. `out/commands.log` grows with the readings' monitor lines (3.4 MB).

## State handed on

No process of mine is running; no lock; no Ray. The worktree is clean at `b97e6198`; the main checkout clean at
`28ebaf07`. Nothing is copied to the laptop. The registry holds 127 runs, all finished (117 before; 10 mine).
