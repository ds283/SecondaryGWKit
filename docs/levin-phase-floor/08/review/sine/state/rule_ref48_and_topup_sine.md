# levin-phase-floor 08 Part C, the f[1] leaves (the Y calls): the reference, the verdicts, scoring and the top-up — fixed before the run

Written 2026-12-07, before any capture or leaf solve of the run, on the coordinator's relay of the user's answers
("Yes, please send those answers, as you recommend"): "scored" means settled **and** decided, as Part A read it; strata
topped up as Part A's `state/rule_ref48_and_topup_08.md` section 2; v4 and the 48-point rule split at the knots the census
supplied, STRUCTURALLY REQUIRED; Part A's rule for the 48-point reference. Made read-only (0444) when written.

**Naming.** The population is the leaves of the three-Bessel **Y calls**, whose amplitudes are on **f[1]** (`f[0]` is
`lambda x: 0.0`). `adaptive_levin_sincos` integrates `f[0] sin θ + f[1] cos θ`, so f[1] multiplies cos θ; prompt 08 and
the dispatch call it the "sine component" (a misnomer the orchestrator corrects at the records commit). Below: "f[1]".

## 1. Per drawn leaf, in this order (`leaf_sine.py`)

0. **The call's capture checks** before any leaf of it is read (`check_sine.py`, its own stage, which stops the run on any
   failure): the captured call replayed at 08's code equals the census by `float.hex` in value and abserr, and in
   `converged`, `num_regions`, `max_depth`, `num_knot_checks`, `num_knot_values`, `num_knot_solves`, `knots_supplied`;
   the captured `kw["knots"]` (hex list, JSON with separators `,` `:`) has the census's `sha256_passed` and length; and
   Part A″'s `knots_add.call_knots_add` on the captured integrand reads knots on f[1] only, the census's per-component
   counts exactly. A capture that does not check is a stop.
1. **Reproduction:** V_P, the halves at c = (b + a)/2 and the quarters at (c + a)/2, (b + c)/2, solved as `_check_leaf`
   solves them (Part A's `Ctx08.levels`: `_adaptive_levin_subregion` with the call's arguments, the module's gate),
   Q = (LL + LR) + (RL + RR); V_P, Q, δ1, δ2, r and V (the own solve's `phase_span`) equal to the census by hex.
2. **K re-formed:** the knots strictly inside [a, b] from the captured `kw["knots"]` (m of them, equal to the census's
   `knots_inside_08` and `knot_m_08`); each interval [a, k1], …, [km, b] by `_adaptive_levin_subregion` with the call's
   arguments and `force_direct=False` (as 08's `_check_leaf`), K their `math.fsum`. **K equal by hex to the census's
   `knot_K_08`, and Q to `knot_Q_08`, or a stop** (the leaf is recorded, its worker exits 3, the stage stops the run).
   |K − Q| equal to `knot_term_08`, D = max(own abserr, δ1)/(1 − r) against `knot_D_08`, and the value returned (K at
   m ≥ 5, Q at 1–4) against the census `value`: recorded by hex (not a stop).
3. **v4** (Part A″'s `leafref_v4`, byte for byte, through diag5's `one_leaf`, byte for byte) with `edges` = the call's
   span ends and **the knots the census supplied** (the captured `kw["knots"]`, whose SHA-256 is the census's, i.e.
   `knots_add`'s union list) instead of Part A's `call_knots` (which reads no knot on f[1]): v3 σ̂ and v4 on the leaf
   split at its interior knots; where v4 does not settle, ref48 inside `one_leaf` (512, 1,024, and 2,048 panels a piece
   where the change exceeds the noise). STRUCTURALLY REQUIRED (the user).
4. **The verdicts on v4** (exact `Fraction`s of the hex values; eps the reference's eps):
   - **K against Q:** |te_K| = |K − R|, |te_Q| = |Q − R|; "K closer" if |te_K| < |te_Q| − 2 eps, "Q closer" if
     |te_K| > |te_Q| + 2 eps, else "undecided" (Part A″'s A2).
   - **The value returned against its declaration** (v4's item 6): v = K if m ≥ 5 else Q; bounded if
     decl ≥ |v − R| + eps, understates if decl < |v − R| − eps, else undecided. **decl = e′, the leaf's `budget_err` in
     08's census** — the declaration that enters the call's abserr at 08's code, which already contains D + |K − Q| (on
     every population leaf `budget_err` ≥ `declared_resolution` = D + |K − Q|; median ratio 78). This is 08's
     realisation of Part A″'s "e′ + |K − Q|" (there e′ was 07d's, without the term). Reported beside it, not scored:
     the literal e′₀₈ + |K − Q| (never stricter) and the trust declaration D + |K − Q| (`declared_resolution`, stricter).
5. **The 48-point rule where v4 is undecided** (Part A's section 1 (a) and (b), on both verdicts), read in the same
   record by `gl` (ref48_add's, byte for byte), σ̂ the leaf's v3 σ̂, the leaf split at the same knots:
   - (u) v4 not settled (already read inside `one_leaf`);
   - (b) the declaration verdict on v4 "understates" (confirmation);
   - (a) the declaration verdict on v4 "undecided", unless ref48 cannot decide it: noise48_min = 2 σ̂ sqrt(S48/4096 ·
     L² / (m + 1)) ≥ |decl − |te_v,v4|| + eps_v4 (Part A's screen) — then "at the reference's noise floor", not read;
   - (k) K against Q "undecided" on v4, unless 2 noise48_min ≥ ||te_K| − |te_Q|| + 2 eps_v4 (the same screen for that
     verdict).
   Read once per leaf, if any of (u), (b), (a), (k) applies.
6. **The final reference** (Part A's): ref48 where read and not "moving at 2,048"; else v4 if settled; a leaf whose ref48
   moves at 2,048 and whose v4 is unsettled is **not settled**. Both verdicts are re-formed on the final reference.

## 2. Scored

A leaf is **scored** iff it reproduces (item 1), K and Q equal the census (item 2), its final reference is settled, and its
**declaration verdict** (item 4, against e′₀₈) is decided (bounded or understates) — Part A's "settled and the verdict of
the value returned against its declaration decided". K against Q is tabulated on every settled leaf (closer / farther /
undecided, as A2 counts) and on the scored ones. Every drawn leaf is reported: not reproduced, error, not settled,
settled-undecided (with eps/decl above 10 and 10³, and "at the noise floor" counts), scored.

## 3. The top-up (Part A's section 2)

- **Batch 1:** positions 0–47 of every stratum's saved order (`state/sample_sine_order.json`).
- **Batch 2:** positions 48–143 of every stratum with fewer than 40 scored leaves after batch 1.
- **Batch 3:** positions 144–399 of every stratum still below 40 scored after batch 2 whose scored share over batches 1
  and 2 is at least 10 %.
- A stratum still below 40 is reported with its drawn, settled, scored and noise-floor counts. Nothing beyond position
  399 is drawn. The batch decisions are made by `topup_sine.py` inside the run from the leaf records, by this rule.

## 4. Stops (the dispatch)

A capture that does not check; a re-formed K or Q that differs from the census's; anything that would start Ray. Each
stops the run (stage `stop_on_fail`); nothing is repaired. The projection beyond 12 hours at six processes is a stop
before launch.
