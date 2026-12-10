"""
levin-phase-floor prompt 09 Part A (section 2): Part D's worker (var/levin-phase-floor-08/factfinding/scripts/h/worker.py,
a record), changed only where marked "prompt 09". Three pass-throughs, installed for each unit's timed section and
removed after it, each calling the production function with the arguments it was given (bound by inspect.signature)
but for the one change a spec key asks for, and returning its result unchanged:
- at ``QSI_MOD.phase_group_Levin_integral`` and ``QSI_MOD.numeric_quad_integral``: the spec's ``atol_variant_09``
  ("b": the sub-interval's atol share divided by s = 1.0 + QSI_MOD.get_z(z_response), for both kinds; "c": a group
  call's share replaced by sys.float_info.min, the guard, numeric_quad's unchanged; None: unchanged), and the unit's
  ``rtol_div_09`` (rtol divided by it, for both kinds; the cancelling rows' remedy; None: unchanged). Each call's
  atol and rtol in and out are recorded in the unit record's ``v09``;
- at ``Quadrature.simple_quadrature.quad`` (the name ``_quadrature_quad_impl`` calls): scipy's quad called with the same
  arguments and ``full_output=1``, its value and error returned as with ``full_output=0`` (the same QUADPACK call);
  its neval, last and message (ier) recorded in ``v09``, tagged numeric_quad or not.
With no 09 key set the three pass-throughs change no argument. The analytic calls are not touched.

levin-phase-floor prompt 08 Part D (section 10): Part C's census worker (refs8's copy, byte-identical to the census's),
changed only where marked "prompt 08 Part D": the spec's ``depth_max_d`` (the cap, a harness variant; prompt section
0.4), when set, is passed as ``depth_max`` to every adaptive_levin_sincos call of a unit; the spec's
``instrument_d_atol`` puts a pass-through ``max`` in levin_quadrature's namespace for each call, which returns the
builtin's result unchanged and records, at the four lines where the driver forms max(atol, rtol * np.fabs(...)),
whether atol is the larger term and whether each comparison taken there against the request would go the other way
against rtol * |V| alone (Part D's state/rules_d.md section 2 item 3), in the unit record's ``d_08D``. Both default
off, where the worker is the census's. Part C's text follows.

levin-phase-floor prompt 08 section 6: 07d's census worker (docs/levin-phase-floor/07d/census/scripts/worker.py, a record,
byte-identical to the copy that ran on the Mac Studio), changed only where marked "prompt 08"; no computed value changes,
and no key 07d recorded changes (every addition is a new key; the one new value is the value-kind code 2, "knots", which
07d's code never returns), so that 07d's comparison applies with the new keys set aside:
- **the tree** ``h`` (prov.TREES: the worktree at Part C's dispatch SHA 2fe8c438, code 51ed6f69's, variant VKDH5); 07d's
  tree is kept in prov.py by name, not used;
- **the parent's two modules** (Gate X0's K0 run at the parent): the spec's variant may carry ``qsi`` ({path, sha256}),
  the parent's ``ComputeTargets/QuadSourceIntegral.py``, installed by ``variant_loader.install_qsi`` after the parent's
  ``levin_quadrature.py`` and before anything imports ``ComputeTargets``; the tree evidence counts it as the tree's
  module when it is the declared file, bound everywhere (``in_tree``), and ``_module_roots`` files it under "variant";
- **the four counts** (08 section 1.4, section 9.3.4, X1): each call's result keys ``num_knot_checks``,
  ``num_knot_values``, ``num_knot_solves`` and ``knots_supplied``, recorded on every call in the call's summary as
  returned. Where the module has none (the parent, 07d's code) each is recorded as None: absent, never 0 (or False),
  since 0 would read as untouched. 07d's four counts, 07c's three and 07b's two are kept;
- **the value kind** ``"knots"`` is coded 2 in the region arrays (06g's codes: own 0, quarters 1; -1 where absent);
- **X10, the knots supplied against the readers'** (08 section 9.4), and **X9's per-leaf records** (section 6, section
  9.3.4), by the harness's instrument (``instrument_08``, on when the spec's ``instrument_08`` is true, the default the
  spec's ``instrument_07a``; ``--no-instrument`` turns it off with the others):
  - during the call, a recording step in 06c's pass-through at ``_adaptive_levin_subregion`` (installed for the timed
    section, as before): a solve whose caller is ``_check_leaf`` (in the module's file) is one of a knot re-solve's
    interval solves (08's code makes no other solve there). At a check's first interval (``interval_values`` empty in
    that frame) the step opens a record from the frame's locals, read before the solve and never written: the leaf (and
    its region), its seq, depth, ``a``, ``b``, ``num_leaf_knots`` (m), ``quarters_sum`` (Q), ``residual``, ``delta1``
    and ``ratio``; each interval's span and returned value are appended. It returns exactly what the solve returns;
  - after the timed section (``knots_08_s``), per call: K = math.fsum of the interval values, negated if a > b; |K - Q|
    = float(np.fabs(K - Q)); D = max(residual, delta1) / (1.0 - ratio), each formed as the code forms it from the same
    objects; matched to the returned regions by identity. Checked per returned re-solved leaf: D + |K - Q| equals its
    declared resolution and its value equals K (kind "knots") or Q (kind "quarters"), by hex. The instrument's counts
    (checks, interval solves, leaves with m >= _LEVIN_KNOT_VALUE_MIN_KNOTS) against the three result counts
    (``counts_equal_result``);
  - X10: the list the call was given (``kw["knots"]``; None if no ``knots`` keyword) and the readers' list, read from the
    same call's integrand by Part A''s ``knots_add.call_knots_add`` (scripts/knots_add.py, byte-identical to Part A''s,
    b4c346d6...; for a group call it returns tools.filon_reference.production_edges, for a three-Bessel call its
    every-component reading), each interior to the span; compared value for value by hex, each with its length and
    SHA-256 (of the JSON text of the hex list, separators "," and ":", as Part A''s knots_lists_add.json);
  - per call in the checkpoint (``knots_08``: X10's record and the instrument's summary); per returned region in the
    pickle's region arrays (``knots_inside_08``, the knots of the call's list strictly inside the region's span, -1
    where no list was given; ``knot_m_08``, -1 where not re-solved; ``knot_K_08``, ``knot_Q_08``, ``knot_D_08``,
    ``knot_term_08``, NaN where not formed); and every knot check of the call in the pickle (``knots_08``), returned
    or not. Nothing raises: a failure is recorded.

(07d's text follows, unchanged.)

levin-phase-floor prompt 07d section 6: 07c's census worker (docs/levin-phase-floor/07c/census/scripts/worker.py, a record,
byte-identical to the copy that ran on the Mac Studio), changed only where marked "prompt 07d"; no computed value changes,
and no key 07c recorded changes (every addition is a new key), so that 07c's comparison applies with the new keys set
aside:
- **the tree** ``h`` (prov.TREES: the worktree at Part C's dispatch SHA 80804e75, code 2e6fee05's, variant V93T10); 07c's
  tree is kept in prov.py by name, not used;
- **the four counts** (07d section 1.4 and section 9.4.5, Z1): each call's result keys ``num_cc_solves``,
  ``num_cc_gate_route_changes``, ``num_cc_noise_set`` and ``num_cc_resampled``, recorded on every call in the call's
  summary as returned. Where the module has none (the parent, 07c's code) each is recorded as None: absent, never 0,
  since 0 would read as untouched. 07c's three counts and 07b's two are kept;
- **the tree evidence** also records the module's 07d markers (``CC_GATE_PHASE_VARIATION`` and the constants beside it,
  ``_cc_own_noise``, and whether ``SIX_PI`` is still a name of the module);
- **the gate's threshold read by 07a's route tally** (``SIX_07A``, the name kept): the module's
  ``CC_GATE_PHASE_VARIATION`` (10 pi) where it has one, ``SIX_PI`` (6 pi) where it has not (07c's code, the parent).
  07d's code removes the name ``SIX_PI``; the tally reads the threshold the module's gate reads.
No instrument is added: the four counts are the code's own.

(07c's text follows, unchanged.)

levin-phase-floor prompt 07c section 6: 07b's census worker (docs/levin-phase-floor/07b/census/scripts/worker.py, a record,
byte-identical to the copy that ran on the Mac Studio), changed only where marked "prompt 07c"; no computed value changes,
and no key 07b recorded changes (every addition is a new key), so that 07b's comparison applies with the new keys set
aside:
- **the tree** ``h`` (prov.TREES: the worktree at Part C's dispatch SHA cc3368ce, code 67b5af74's); 07b's tree is kept
  in prov.py by name, not used;
- **the three counts** (07c section 1.4 and section 9.5, Y1): each call's result keys ``num_chase_stops``,
  ``num_chase_stopped_leaves`` and ``num_chase_noise_bisections``, recorded in the call's summary as returned (None where
  the module has none: the parent); 07b's two counts are kept;
- **the tree evidence** also records the module's 07c markers (``_chase_at_noise_level`` and its two constants);
- **the stop's instrument** (``chase_07c``; section 9.5's descriptive item: "by the harness's instrument (marked
  'prompt 07c'), each stopped leaf's route (Clenshaw-Curtis or Levin), depth and declaration, and its share of its call's
  abserr"), on when the spec's ``instrument_07c`` is true (the default: the spec's ``instrument_07a``) and the module has
  ``_chase_at_noise_level``. A pass-through at the module attribute ``_chase_at_noise_level`` (looked up in the module's
  globals by ``_adaptive_levin``'s ``_leaf_at_chase_noise_level`` at call time), installed with the timed section's
  other pass-throughs and for it only, returns exactly what the original returns. On its first call within a recorded
  Levin call it finds that call's ``_adaptive_levin`` frame and replaces, in that frame's cell, the closure
  ``_stop_chase_leaf`` by a pass-through that calls the original with the same leaf and records, after it, the leaf
  stopped if the original stopped it (the region not floor-limited before and floor-limited after, the original's own
  test): its seq, span, depth, its region's type (Levin or direct, the Clenshaw-Curtis pair) and the leaf's
  forced_direct, window_index and guarded flags, the region's trust before the stop, r, delta1, delta2, the yardstick
  nu_B of its check, its residual (abserr), its declared resolution and e' (budget_err) after the stop, and its root.
  After the call it reads the frame's ``chase_stopped``, ``chase_counts`` and ``chase_root`` (never written) and records
  per call in the checkpoint (``chase_07c``): the stopped leaves by route and depth, the stopped leaf carrying the most of
  the call's abserr (its e' over the call's abserr, from its region as returned) with its route, depth, r, declaration
  and share, and whether the instrument's counts equal the three result counts; per stopped leaf in the pickle
  (``chase_07c``). A stop the instrument cannot record is counted, never raised. The three counts are the code's; the
  instrument only describes them.
``--no-instrument`` (run_k0.py) turns off 07a's diagnostics, 07b's rate-rule instrument and this instrument together.

(07b's text follows, unchanged.)

levin-phase-floor prompt 07b section 6: 07a's census worker (docs/levin-phase-floor/07a/census/scripts/worker.py, a record,
byte-identical to the copy that ran on the Mac Studio), changed only where marked "prompt 07b"; no computed value changes,
and no key 07a recorded changes (every addition is a new key), so that 07a's comparison applies with the new keys set
aside:
- **the tree** ``h`` (prov.TREES: the worktree at Part C's dispatch SHA 0a103b5a, code 5e19c4b6's); 07a's tree is kept
  in prov.py by name, not used;
- **the two counts** (07b section 1.4 and section 9.5, U1): each call's result keys ``num_edge_rule_refusals`` and
  ``num_range_rule_refusals``, recorded in the call's summary as returned (None where the module has none: the parent);
- **the tree evidence** also records the module's 07b markers (``_leaf_rate_rule`` and its two constants);
- **the rate rules' instrument** (``rate_rule_07b``; section 9.5's descriptive item: "by the harness's instrument (marked
  'prompt 07b'), each refused leaf's span, depth and q"), on when the spec's ``instrument_07b`` is true (the default:
  the spec's ``instrument_07a``) and the module has ``_leaf_rate_rule``: a pass-through at the module attribute
  ``_leaf_rate_rule``, installed with the timed section's other pass-throughs and for it only, records every call the
  driver makes of it within a recorded Levin call: the leaf's span (lo, hi), its depth (read from the calling frame's
  ``leaf``, -1 if it cannot be read), the rule applied (edge, range or none), the largest q, whether it refused, and
  how many window-edge ends it was handed. It returns exactly what the original returns. Per call in the checkpoint
  (``rate_rule_07b``: counts by rule, refused and passed, the largest and smallest q refused by rule, the refusals by
  depth, and whether the instrument's refusals equal the two result counts) and per evaluation in the pickle
  (``rate_rule_07b``: arrays). The two counts are the code's; the instrument only describes them.
``--no-instrument`` (run_k0.py) turns off both 07a's diagnostics and this instrument.

(07a's text follows, unchanged.)

levin-phase-floor prompt 07a section 6: 07's census worker (docs/levin-phase-floor/07/census/scripts/worker.py, a record,
byte-identical to the copy that ran on the Mac Studio), changed only where marked "prompt 07a"; no computed value changes,
and no key 07 recorded changes (every addition is a new key, named ``route_07a*``), so that 07's comparison applies with
the new keys set aside:
- **the tree** ``h`` (prov.TREES: the worktree at Part C's dispatch SHA 4bf50d34, code 1ec734d7's); 06h's analytic
  counterfactual is computed at ``h`` as at 07's ``g`` and ``p``, so that Gate W0's K0 run (in h, with the parent's module
  installed by variant_loader) reproduces 07's records;
- **section 6's diagnostics** (``route_07a``), on when the spec's ``instrument_07a`` is true (the default) and off when it
  is false (Gate W0's third clause): pass-throughs at the module attribute ``_adaptive_levin_subregion`` (06c's, extended),
  at the class attribute ``_Basis_SinCos.build_Levin_data`` and at the module attribute ``_sample_vectorized``, installed
  for the timed section only (and, separately, around this harness's own re-solves after it), record every subregion
  solve the driver makes in a call: its span, its caller's description (its role), whether it was forced to the nested
  Clenshaw-Curtis pair, and for each build of its Levin data V as h's build_Levin_data returned it, 07's estimate
  mean|theta'| * width computed from the same returned theta_prime_Cheb and grid by the parent's expression (dadd63a0's
  build_Levin_data, verbatim), whether V took the node-partition sum (the module's own ``_changes_sign`` on the returned
  theta_prime_Cheb, the test build_Levin_data makes), and the largest |theta| of the raw phase samples that build took
  at the region's two ends (read from the samples _sample_vectorized returned, never evaluated again). After the call
  each solve is classed by role (``own``: its span is a region the driver made, ``used_interval``, returned or later
  bisected; else by its description: ``quarter``, a trust-check quarter; ``comparison_half``, a Levin leaf's
  dataL/dataR; ``fallback_half``, a fallback leaf's halves; ``other``) and by whether its C2 route (V < SIX_PI against
  the estimate < SIX_PI) or, both on the Levin route, its LU choice (> _LEVIN_DIRECT_SOLVE_PHASE_SPAN) differs; a forced
  solve makes no such decision. Also: each non-forced Clenshaw-Curtis solve with a visited half that went to the Levin
  solve, the smallest margins |V - 6 pi| and |V - 20 pi| among solves whose decision does not differ, and the
  harness's own re-solves after the timed section (W3, the deep lines, the floor's terms, the declared terms, 06h's
  analytic counterfactual), tallied the same way. Nothing the pass-throughs return differs from what they are given.

(07's text follows, unchanged.)

levin-phase-floor prompt 07 section 6: 06m's census worker (docs/levin-phase-floor/06m/census/scripts/worker.py, a
record, byte-identical to 06l's), changed only where marked "prompt 07"; no computed value changes, and no key 06m
recorded changes (every addition is a new key, named ``*_07``), so that 06m's comparison applies with the new keys set
aside:
- **the trees** ``g`` (07's tree, e182bc7a: code adffa21b's) and ``p`` (07's code commit's parent 91472dbe, 06m's
  code), prov.TREES; the tree evidence also records the module's 07 markers (``_locate_stationary_points``,
  ``_nodal_guard``, the window and coalescence constants) beside its path and SHA-256, which it already recorded.
  06h's analytic counterfactual (``analytic_06h.parent_counterfactual``) is computed at ``p`` as at ``g``: 06m's census
  ran at a tree named ``g`` whose code is ``p``'s, so its records hold it, and Gate V0's K0 run at ``p`` must too;
- **section 1.5's diagnostics, per call** (``guard_07`` in each call's summary: the located points, the merged windows
  with section 1.3's stop record, the minima not located, the three counts, Rule A's ``location_skipped_phases``, and
  the returned leaves' window and guard flags counted; the full result entries in the pickle's ``guard_07``) **and per
  returned leaf** (the region arrays' ``window_07``, ``guarded_07`` and ``guard_at_depth_max_07``: 1, 0, or -1 where
  the tree's ``used_interval`` has no such flag);
- **the scan** (spscan.scan_call, unchanged) **on every group call at both rtols and on every analytic call at 1e-7**,
  against the returned leaves (``scan_07``: compact in the checkpoint, in full in the pickle). A 1e-7 group call's
  scan is the one 06a's block makes for 06a's ``scan`` (reused, not recomputed); 06a's ``scan`` is unchanged.

(06l's text follows, unchanged.)

levin-phase-floor prompt 06l section 1: 06k's census worker (docs/levin-phase-floor/06k/scripts/worker.py, a record;
its copy is in state/scripts_06k_reference/), changed only where marked "prompt 06l": route B's result key
``route_06l`` is kept in each call's summary under ``route_06l`` (as 06k keeps ``route_06k``) and in the unit's
pickle record under ``route_06l`` as returned. No computed value changes, and no key 06g or 06k recorded changes.
06k's text follows.

levin-phase-floor prompt 06k section 1 (06g's census worker, run at the tree with a variant of
``AdaptiveLevin/levin_quadrature.py`` loaded in its place; copied from 06j's copy of 06g's census
scripts/worker.py, docs/levin-phase-floor/06j/scripts/worker.py, which is byte-identical to
docs/levin-phase-floor/06g/census/scripts/worker.py; both are kept unchanged in
state/scripts_06j_reference/ and state/scripts_06g_census_reference/). Changed here, each change
marked "prompt 06k"; no computed value changes, and no key 06g recorded changes:
- **the variant**: a spec's ``"variant"`` ({name, path, sha256}) is installed by
  ``variant_loader.install`` before anything imports ``AdaptiveLevin`` (so before the tree evidence);
  a spec without one runs the tree's module, as 06g's worker did;
- **the tree evidence** counts ``AdaptiveLevin.levin_quadrature`` as in the tree when it is the
  declared variant file, with its declared SHA-256, registered in ``sys.modules`` and bound by the
  package and by both production importers (``variant_06k`` holds the detail); ``_module_roots``
  counts the variant file under the root ``variant``, not as foreign;
- **the route's firings**: each call's result key ``route_06k`` (the variants' new key) is kept in
  the call's summary under ``route_06k`` (floats as numbers, non-finite as strings), and in the unit's
  pickle record under ``route_06k`` as returned; ``variant_loader.py`` is in SCRIPTS.

(06g's text follows, unchanged.)

levin-phase-floor prompt 06g section 5 (06h's census re-run at 06g's code, the tree g: a trusted leaf
returns its quarters sum, a slow leaf is untrusted, the fallback leaves' node errors are carried
signed, and the round-off exit's premise leaves out the declared term and holds only where the split
could not meet the budget; copied from prompt 06h's census scripts/worker.py,
docs/levin-phase-floor/06h/census/scripts/worker.py, a record that is not edited; its copy is kept
unchanged in state/scripts_06h_reference/). Changed here, each change marked "prompt 06g" (Part B's
census brief: "Change the tree and its paths, and add what prompt section 5 says it records"; a change
that records what Gate V, V2, V5-V8 or a descriptive item needs is allowed, if it changes no computed
value). No key 06h recorded changes at the parent; every addition is a new key.
- **the trees** ``p`` (06g's code commit's parent 4f4f9ed, Gate V's reproduction of 06h) and ``g``
  (1c5336e: 06g's code 3ae6f3a), prov.TREES; the tree evidence also records whether
  ``AdaptiveLevin.levin_quadrature`` has 06g's markers (``_LEVIN_TRUST_MAX_RATIO``,
  ``_solve_floor_in_budget``, ``used_interval.budget_err``, ``used_interval.value_kind``) and the
  signature of ``_roundoff_exit_premise_holds``; the worker refuses to start unless that signature
  is 06h's (three floors) or 06g's (three floors and ``split_could_meet_budget``);
- **the premise counter passes the budget clause through** (06g's code log, observation 6): the
  pass-through at ``_roundoff_exit_premise_holds`` forwards every keyword it is given (at g,
  ``split_could_meet_budget=``) and returns the original's value; 06h's ``premise_log`` (the results)
  is kept, and beside it each check's detail: the result, the budget clause as passed (None at p),
  the halving test alone (the original called once more on the three floors with no keyword, a pure
  function), and the three floors as passed (hex). Per call in the checkpoint ``premise_06g``
  (counts: checks, firings, halving-test failures, checks where the split could meet the budget);
  per check in the pickle ``premise_06g``;
- **every checked leaf** (prompt section 5: per checked leaf r, delta1, phi_P, trust and the returned
  value's kind; the descriptive item "slow leaves", over every checked leaf, those later bisected
  included, as 06g's code log's test 3 counted them): a pass-through at ``used_interval.__init__`` (the
  class attribute, installed for the timed section only, restored in a finally) keeps every region
  the driver makes in the call; after the call, each with its trust check taken (``delta1`` set) is
  recorded with whether it was returned or bisected. Per call in the checkpoint ``checked_06g``
  (counts by test 3's classes); per leaf in the pickle ``checked_leaves_06g``;
- **per call** (``_summarise_call_06g``): the result's ``node_error_signed_sum``,
  ``node_error_abs_sum``, ``abserr_node_signed`` and ``node_limited`` (None at p); ``has_cc_leaf``;
  the returned leaves' e' sum in ascending x as the driver forms it (``abserr_eprime_sum``) and
  whether it plus |sum E| reassembles ``abserr`` bit for bit; the returned leaves by value kind and
  the sum of |Q - V_P| over those returning Q (``values_06g``); and 06g's three new numbers in the
  budget record (sum E, sum |E|, node-limited), which 06h's parser would otherwise have kept only as
  raw text;
- **every returned leaf** (``_region_arrays_06g``): 06h's arrays plus its returned value, V_P, value
  kind (0 own, 1 quarters, -1 none), the floor's parts (declared, round-off, less |E|), E and e';
- **06h's two re-solving records at g** (``_cc_floor_terms``, ``_declared_terms_06h``): 06g's fallback
  solve calls ``_cc_roundoff_floor`` twice (the floor, then the floor less |E|); their pass-throughs
  keep the first call's capture, the floor in ``phase_err``, as 06h's single call gave. At p there
  is one call, so nothing changes there.

(06h's text follows, unchanged.)

levin-phase-floor prompt 06h section 5 (06e's census re-run at 06h's code, the tree h: the Bessel group
phase's product and K roundings carried in its small angle, the abscissa and the group's evaluation
declared; copied from prompt 06e's census scripts/worker.py,
docs/levin-phase-floor/06e/census/scripts/worker.py, a record that is not edited; its copy is kept
unchanged in state/scripts_06e_reference/). Changed here, each change marked "prompt 06h" (prompt
06h section 5: "Change only the tree and its paths"; Part B's census brief: a change that records
what Gate H, H3, H4 or a descriptive item needs is allowed, if it changes no computed value). Nothing
in the timed section changes: every addition runs after it, with the dispatcher and every wrapper
of the timed section uninstalled, so the census's values, budget and over-budget units are
measured exactly as 06e's were. No key 06e recorded changes; every addition is a new key.
- **the trees** ``p`` (06h's code commit's parent 2c325f5, Gate H's reproduction of 06e) and ``g``
  (the tree h, c1ec3b2: 06h's code 7172a8f + ac1c6f4), prov.TREES; the tree evidence also names
  ``LiouvilleGreen.three_bessel_integrals`` and ``LiouvilleGreen.bessel_phase`` among the files that
  must come from the tree, whether ``BesselPhaseGroup`` has 06h's ``_declared_error_parts`` and the
  module 06h's ``_two_product_error`` and ``EXP_RELERR`` (present at g, absent at p), and the module
  file's SHA-256;
- **the declared phase term of every returned leaf** (``_declared_terms_06h``; the descriptive item
  "what the declaration costs", 06f's ``declared_vs_request_06f.py`` method, by branch): for every
  call whose phase dict supplies ``theta_abserr`` (the analytic blocks; the cosmological group calls
  supply none and declare 0.0 by construction), every returned leaf, Levin and Clenshaw-Curtis, is
  re-solved once after the timed section by the module's own ``_adaptive_levin_subregion`` with the
  call's arguments, with pass-throughs at ``_declared_endpoint_phase_err`` (its arguments and
  return), ``_roundoff_floor`` and ``_cc_roundoff_floor`` (their returns) installed for these
  re-solves only and restored in a finally. Per leaf: the declared term, the round-off floor, the
  endpoint ``theta_abserr`` at each end and the |p| (or the fallback's proxy) it is weighted by,
  and, where the group has ``_declared_error_parts`` (g), the three parts of ``theta_abserr`` at
  each end and the declared term split by part. A leaf is reproduced if the re-solve takes the
  leaf's branch, its phase_err equals the leaf's bit for bit, floor plus declared (in the code's
  order) equals phase_err, and ``_phase_error`` of each end recomputes the declared term bit for bit.
  Per call (checkpoint ``declared_06h``): the request max(atol, rtol |value|), and per branch the
  leaf counts and the sums (``math.fsum``) of the declared term, its parts and the floor over the
  reproduced leaves, all and floor-attributed (06c's attribution, as ``_cc_floor_terms``). Per leaf in
  the pickle (``declared_terms_06h``). 06e's ``cc_floor`` is kept unchanged beside it.
- **the analytic oracle** (``analytic_06h``; H3's second reading, at the orchestrator's request:
  06h's code cannot move ``total``, which is numeric_quad + WKB_Levin, but moves ``analytic_rad``):
  h's own oracle, ``result["metadata"]["analytic"]``'s abserr and converged beside ``analytic_rad``;
  and, in a unit at ``g``, **06e's oracle as a counterfactual**: ``analytic_integral``'s arguments
  are kept by a pass-through at the module attribute ``QSI_MOD.analytic_integral`` (installed with
  the timed section's other wrappers; it records its arguments and calls the original, changing no
  value), and after the timed section ``analytic_integral`` is called once more on them with
  ``QSI_MOD.BesselPhaseGroup`` replaced by the parent's class: the module source
  ``2c325f5:LiouvilleGreen/three_bessel_integrals.py`` read from git (SHA-256 checked against
  ``PARENT_TBI_SHA256``, the parent workers' file) and executed into a module object with no file,
  registered nowhere. Its value, abserr and converged are recorded; the analysis counts the
  counterfactual as 06e's only where its value equals 06e's recorded ``analytic_rad`` bit for bit.

(06e's text follows, unchanged.)

levin-phase-floor prompt 06e section 5 (06c's census re-run at 06e's code: exact end nodes and a node
term that measures the displacement; copied from prompt 06c's census scripts/worker.py,
docs/levin-phase-floor/06c/census/scripts/worker.py, a record that is not edited; its copy is kept
unchanged in state/scripts_06c_reference/). Changed here, each change marked "prompt 06e" (prompt
06e section 5: "Change only: the tree and its paths; what Z2-Z5 need recorded per call"). Nothing
in the timed section changes: every addition runs after it, with the dispatcher and every wrapper
of the timed section uninstalled, so the census's values, budget and over-budget units are
measured exactly as 06c's were. No key 06c recorded changes; every addition is a new key.
- **the trees** ``p`` (06e's code commit's parent 50277f3, Gate Z0's reproduction of 06c) and
  ``g`` (the census, 6d81fad: 06e's code f4d8e17), prov.TREES; the tree evidence also names whether
  ``AdaptiveLevin.levin_quadrature`` has 06e's ``_chebyshev_node_displacements`` and
  ``_cc_node_term_parts`` and 06d's ``_cc_node_error_bound``, and the module file's SHA-256;
- **the Clenshaw-Curtis floor's terms** (``_cc_floor_terms``; descriptive item "where the budget
  went"): every returned leaf of the fallback branch re-solved once, after the timed section, by
  the module's own ``_adaptive_levin_subregion`` with the call's arguments, with pass-throughs at
  ``_cc_node_term_parts``, ``_cc_roundoff_floor`` and ``_declared_endpoint_phase_err`` installed
  for the re-solve only: per leaf the floor's two rounding terms, the node term and its four parts
  (E signed, R_g, R_2, R_c), and the declared-phase term, checked to reproduce the leaf's
  ``phase_err`` and ``abserr`` bit for bit (pickle ``cc_floor_terms``; per call, sums in the
  checkpoint's ``cc_floor``). None at ``p``, whose code has no ``_cc_node_term_parts``;
- **the deep lines past depth 12** (descriptive item "anything still deep"): 06c's ``_deep_line``,
  computed once for every call whose greatest leaf depth exceeds 12 (06c: only those at
  depth_max). 06c's ``deep_lines`` keys hold exactly 06c's subset (depth_max) as before; the new
  ``deep_lines_06e`` holds every line past depth 12, each level with whether its ends tile
  (``_line_tiling``: the tree's own ``chebyshev_matrices`` of the level, its left and its right half
  at the call's order N and at the fallback's fine order 2N - 1; depth20-tiling's rule).

(06c's text follows, unchanged.)

levin-phase-floor prompt 06c section 5 (06b's census re-run under the global error budget; copied
from prompt 06b's census scripts/worker.py, docs/levin-phase-floor/06b/census/scripts/worker.py, a
record that is not edited; its copy is kept unchanged in state/scripts_06b_reference/). Changed
here, each change marked "prompt 06c" (prompt 06c section 5: "Change only: the tree and its paths;
what X1-X5 need recorded per call; the reference for X1"):
- **the trees** ``p`` (06c's code commit's parent fef401c, Gate X0's reproduction of 06b) and
  ``g`` (the census, e5764a6: 06c's code plus 06d's), prov.TREES; the tree evidence also names
  whether ``AdaptiveLevin.levin_quadrature`` has the trust check, the Clenshaw-Curtis floor of 06d
  and ``_local_atol``, and its default depth_max;
- **per call** (``calls`` and ``other_calls``, as 06b): besides 06b's summary, the call's
  ``converged``, ``num_untrusted_regions`` and the error breakdown its result returns, its
  depth_max and the leaves at it, and per-call sums over the returned leaves: the share of its
  error from residual, floor and truncation (the resolution term being the trust check's
  declared one where set), the error it would declare without the trust check's widening, and
  the leaves by branch and by trust (``_summarise_call_06c``);
- **the budget loop's own counters**, from the one DEBUG record ``_adaptive_levin`` emits per call
  ("global budget | ..."): bisections, floor-limited and depth_max leaves, trust checks taken and
  their passes, leaves found untrusted during the call and returned untrusted, unchecked leaves,
  the running test and the returned flag, and resum rejections. A logging filter on the module's
  logger captures that record; it lets through only records at the level that reached the
  module's handlers before (WARNING and above), so nothing else the module logs changes. None at
  ``p``, whose code has no such record;
- **the solves by purpose**: a pass-through at the module attribute ``_adaptive_levin_subregion``
  (installed for the timed section only, like 06b's premise counter) counts each solve by the
  ``description`` its caller ``_solve`` was given, and for a fallback leaf's halves by who asked
  for them (the trust check, or the premise check / bisection), so the solves the trust check
  cost are known;
- **every returned leaf** (the pickle's region arrays, ``_region_arrays_06c``): 06b's arrays plus
  its truncation, total_err, and the trust check's delta1, delta2, convergence_ratio, trusted
  (1, 0, or -1 for not taken) and declared_resolution;
- **the deepest line of every call that reaches depth_max** (``_deep_line``, after the timed
  section, with every wrapper uninstalled): from the root to the leftmost leaf at the call's
  greatest depth, each ancestor P and its halves L, R recomputed by the module's own
  ``_adaptive_levin_subregion`` with the call's arguments, with each one's residual, floor,
  truncation and error max(residual, floor) + truncation, so that (e_L + e_R)/e_P and the
  residual's flatness can be read level by level, and the trust check's delta1, delta2 and r of
  each ancestor from its quarters. The line's last level is checked against the returned leaf
  (residual and floor bit for bit);
- **X1's inputs** (a unit whose spec has ``"capture"``): as 06b's W2 capture, under the key
  ``x1_inputs`` and into ``inputs_<worker>.pkl``, each record now also carrying the call's
  num_regions, max_depth and converged. The census run captures nothing; the 24 calls are
  captured after the run by re-running their units at ``g`` (x1_capture.py).

(06b's text follows, unchanged.)

levin-phase-floor prompt 06b section 5 (06a's census re-run at the code commit; copied from prompt
06a's scripts/worker.py, docs/levin-phase-floor/06a/scripts/worker.py, a record that is not edited;
its copy is kept unchanged in state/scripts_06a_reference/). Changed here, each change marked
"prompt 06b" (prompt 06b section 5: "Change only: the tree and its paths; what section 4's and W2's
comparisons need recorded per call; the reference for W2"):
- **the trees** ``p`` (the code commit's parent, Gate W0's reproduction of 06a) and ``b`` (the
  census), prov.TREES; the tree evidence also names ``AdaptiveLevin.levin_quadrature`` and whether
  it has the premise check;
- **every unit records where its modules were loaded from** (``modules``): every module in
  ``sys.modules`` at the unit's end classified by root (its own tree, the other tree, the main
  checkout outside the venv, the venv, the scripts, the standard library), with any module from the
  other tree or the main checkout listed; the ``bye`` message lists every module loaded from the
  tree (Gate W0's first clause);
- **per call** (group calls in ``calls`` as 06a, and now the other Levin calls, the analytic
  blocks, in ``other_calls``): the number of phase-limited regions, and the number of times the
  code's premise check ``_roundoff_exit_premise_holds`` was asked and failed in the call (a
  pass-through counter at the module attribute, installed with the other wrappers for the timed
  section only; absent at ``p``). The other calls' region arrays go to the pickle
  (``other_regions``);
- **W3's evidence** (a unit whose spec has ``"w3": true``, every 1e-7 unit): after the timed section,
  with the dispatcher and every wrapper uninstalled, for every region a call accepted as
  phase-limited, the region's own floor and its two halves' floors are recomputed by the module's
  own ``_adaptive_levin_subregion`` on the region and on its halves (the halves' own samples), with
  the call's arguments; the summary goes to the checkpoint (``w3``), the per-region numbers (hex)
  to the pickle (``w3``);
- **W2's inputs** (a unit whose spec has ``"capture"``, a list of [call index, notify_label] from
  06a's records): after the timed section, each listed call's span, integrand ``f``, phase dict
  ``theta`` and keyword arguments as the call saw them, with its value and abserr, are pickled
  (harness._GroupPickler) to ``inputs_<worker>.pkl``, one record per call (offset, length and
  SHA-256 in the checkpoint's ``w2_inputs``), for w2_reference.py to reload.

(06a's text follows, unchanged.)

levin-phase-floor prompt 06a (the depth census; copied from prompt 06's scripts/worker.py,
docs/levin-phase-floor/06/wider/scripts/worker.py, a record that is not edited). Changed here, each
change marked "prompt 06a" or confined to ``main()``, which is rewritten from 06's:
- one tree, ``h`` (prov.TREES), reading 06's certified scratch copy (route (B), as in 06);
- **the producer cache** (prompt 06a section 0.3 change 1): one ``rebuild.CensusCache`` per worker
  process, passed to ``rebuild_row(..., cache=...)``; every producer is re-run once in the worker
  (each GkWKBIntegration of a k once, each TkWKBIntegration once), each ``GkSource`` and
  ``GkSourcePolicyData`` assembled once per (k, z_response), each ``QuadSource`` once per (q, r).
  What the cache builds while a unit runs is emitted as ``event`` lines (the driver writes them to
  ``events_<worker>.jsonl``) and named in the unit's ``cache_built``;
- **no phase probe and no per-row deltaTheta** (prompt 06a section 0.3 change 4): phase_probe06.py
  is not imported, ``build_partition`` is not wrapped;
- **the stationary-point scan** (spscan.py; prompt 06a section 5 item 7) in a unit whose spec has
  ``"scan": true`` (every rtol 1e-7 unit), after the timed section with the dispatcher uninstalled,
  on each Levin call's own ``theta["theta_deriv"]``, kept by the ``adaptive_levin_sincos`` wrapper;
- **what a unit keeps** (section 2 item 7): in its checkpoint, 06's per-call summary, the row's
  totals and wall time (``_slim_result``), the scan's counts per call; in the worker's pickle
  ``regions_<worker>.pkl``, a stream of one record per unit, appended and flushed as the unit ends
  (offset, length and SHA-256 in the checkpoint), each call's region arrays (06's, plus relerr,
  phase_err and phase_limited), the scan in full and 06's full result summary;
- the ``!! WARNING (GkSourcePolicyData`` counter, per unit as in 06, and per (k, z_response) around
  each assembly (in the ``Gk`` event).

(06's text follows, unchanged.)

levin-phase-floor prompt 06 section 6 (copied from prompt 05a's scripts/worker.py,
docs/levin-phase-floor/05a/wider/scripts/worker.py, a record that is not edited). Changed here,
each change marked "prompt 06":
- the trees are ``t5`` (the worktree at ``9f66622``, 05a's t) and ``s`` (the worktree at
  ``f5cee4c``, the code commit ``dc9d28c``'s code) in place of 05a's ``c`` and ``t``;
- **the re-run of the producers**: a unit whose spec has ``"rerun": true`` (every ``s`` unit, and
  U0's faithfulness units at ``t5``) calls ``rebuild_row(..., rerun=True)`` (rebuild.py, rerun.py);
  its record carries the re-run's summary (timings, the comparison of every re-run value with the
  stored one, the recomputed ``GkSourcePolicyData``) and its pickle every re-run object's
  ``deltaTheta``;
- every unit records its ``GkSourcePolicyData``'s classification (``Levin_z`` among it), and counts
  the ``!! WARNING (GkSourcePolicyData`` lines (the disagreement of the two repairs, prompt 06
  section 0.2) its process printed while the unit ran, by a pass-through counter on ``sys.stdout``;
- the module-provenance evidence also names the producers' modules, ``WKB_phase_function``'s,
  ``GkSource``'s and rerun.py's imports, and whether the producers' ``store()`` reduce exactly
  (``reduce_exactly_mod_2pi`` in its source: absent at t5, present at s);
- **route (B)** (the user's decision): ``s`` reads, read-only, the certified scratch copy of A3 v2
  with the three nullable all-NULL ``theta_residual`` columns (prov.STORE_DIR_BY_TREE,
  rebuild.use_store_dir); ``t5`` reads A3 v2;
- **the phase probe** is 06's (phase_probe06.py): ``build_partition`` is wrapped at its module
  attribute as in 05a, now keeping its arguments (the ``GkSourcePolicyData`` and the two
  ``TkSourceFunctions`` the unit's own call was handed) as well as its result, and a unit whose
  spec has ``"probe": true`` (the rtol 1e-7 units of R1-R7) runs phase_probe06.probe_row on them
  after its timed section, with the dispatcher uninstalled. 05a's probe.py is not called.

(05a's text follows, unchanged; read its c as t5, its t as s, and its probe as 06's.)

levin-phase-floor prompt 05a section 6 (copied from prompt 05's scripts/worker.py,
docs/levin-phase-floor/05/wider/scripts/worker.py, sha256 e2ef68f0..., a record that is not
edited). Changed here, each change marked "prompt 05a": the trees are ``c`` (the worktree at
``c4eaefd``, 05's c) and ``t`` (the main checkout, the code commit ``1fc349c``'s code) in place of
05's ``p`` and ``c``; the module-provenance evidence also names ``ComputeTargets.TkSourceFunctions``
and whether its constructor has ``exact_remainder``; and, for the phase probe (prompt 05a section 6
with section 9; probe.py), ``build_partition`` is wrapped at its module attribute
(``ComputeTargets.QuadSourceIntegral.build_partition``, through which
``evaluate_QuadSource_integral`` calls it) to keep the sub-intervals and the two transfer-function
objects the unit built, every unit records each factor's ``phase.exact_remainder``, and a unit
whose spec has ``"probe": true`` (the rtol 1e-7 units) runs probe.py on them after its timed
section and records the windows (summaries in the checkpoint, samples in the pickle). The probe
reads phase objects only; it runs after ``wall_s`` is measured, outside the budget, with the
dispatcher uninstalled, so it changes neither the unit's result nor its counts.

(Prompt 05's text follows, unchanged.)

levin-phase-floor prompt 05 section 6: the worker. Runs a list of units, all in one tree, in this
process, by route (a) (harness.py, rebuild.py: a read-only stand-in ShardedPool, no Ray, no store
write), and emits one JSON line per unit.

Adapted from prompt 04's ``scripts/run_remove.py`` (docs/levin-phase-floor/04/scripts/
run_remove.py, sha256 3c43db3f..., a record that is not edited): its unit loop, its wrapper on
``adaptive_levin_sincos``, its per-call summary and region arrays, its result summary and its
budget. What differs:
- **One tree per process.** The tree is the one on ``PYTHONPATH``: the parent ``e648951`` (the
  worktree) for ``p``, the code commit (the main checkout) for ``c``. The worker checks at start
  that ``ComputeTargets``, ``ComputeTargets.primitive_phase``, ``ComputeTargets.QuadSource``,
  ``StoreFixtures`` and ``main.py`` (through ``test_main_plumbing.MAIN_PY``) all come from that
  tree, and that the tree's ``HEAD`` is the expected SHA with an empty ``git status --short``, and
  it emits that evidence first. The registered driver (run_wider.py) starts one worker per tree.
- **No arms.** The phase is production's in each tree; dispatch.py's dispatcher only counts calls
  and enforces the budget, raising ``OverBudget`` at the entry of the first ``theta_mod_2pi`` call
  past the deadline (04's deviation 10 and I9). An over-budget unit is a result: it is recorded
  ``over budget`` with its wall time and the group calls it completed.
- **No M0.** Under ``p`` the row's ``QuadSource`` is recomputed (rebuild.py), so ``p`` is not
  expected to equal the stored row. The stored row's own fields are recorded beside the result.
- An exception in a unit other than ``OverBudget`` is recorded as ``error`` with its traceback, and
  the next unit runs.
- **Every unit record** carries the tree's ``HEAD`` and ``git status --short`` taken at the end of
  the unit, and the SHA-256 of every script in this directory that the run uses.

Usage: python -B worker.py SPEC_JSON  (``PYTHONPATH`` the tree; see run_wider.py and the L0 runner)
SPEC: {"tree": "p"|"c", "units": [{"uid", "tree", "rtol", "row", "shard", "serial", "role",
       "budget"}...], "out_dir": DIR, "emit_fd": N or null, "emit_file": PATH or null,
       "pickle_regions": true}
"""

import inspect
import json
import os
import re
import socket
import sys
import time
import traceback
import builtins  # prompt 08 Part D
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import ray  # noqa: E402

from prov import TREES, sha256, tree_state  # noqa: E402

SCRIPTS = [  # prompt 06a: run_census.py, spscan.py in place of run_wider.py, phase_probe06.py
    "worker.py",
    "dispatch.py",
    "harness.py",
    "rebuild.py",
    "prov.py",
    "run_census.py",
    "launch.py",
    "rerun.py",
    "spscan.py",
    "variant_loader.py",  # prompt 06k
    "knots_add.py",  # prompt 08: X10's reader (Part A''s, byte for byte)
]
KNOTS_ADD_SHA256_08 = "b4c346d626602471eea99d11b21ecec3f133f1568beeba7fb0a2025ba3606a04"  # prompt 08: Part A''s knots_add.py


class _WarnCounter:
    """prompt 06: a pass-through on sys.stdout that counts the lines starting with
    ``!! WARNING (GkSourcePolicyData`` (the two repairs' disagreement, prompt 06 section 0.2)."""

    PREFIX = "!! WARNING (GkSourcePolicyData"

    def __init__(self, stream):
        self._stream = stream
        self.count = 0
        self.lines = []
        self._buf = ""

    def write(self, text):
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.startswith(self.PREFIX):
                self.count += 1
                if len(self.lines) < 5:
                    self.lines.append(line[:400])
        return self._stream.write(text)

    def flush(self):
        return self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class OverBudget(BaseException):
    pass


# 03's run_instrument.py LABEL_RE and parse_label (docs/levin-phase-floor/04/scripts/
# run_instrument.py:81-114), unchanged
LABEL_RE = re.compile(
    r"^k=(?P<k>[^/]+)/Mpc, q=(?P<q>[^/]+)/Mpc, r=(?P<r>[^/]+)/Mpc @ z_response=(?P<zr>[^,]+), "
    r"z in \((?P<zmax>[^,]+), (?P<zmin>[^)]+)\), regime (?P<regime>\S+), group (?P<group>\S+)$"
)


def parse_label(notify_label):
    if notify_label is None:
        return None
    m = LABEL_RE.match(notify_label)
    if m is None:
        return {"kind": "other", "notify_label": notify_label}
    d = m.groupdict()
    d["kind"] = "group"
    return d


def fx(x):
    """A float, exactly: repr (round-trips) and hex."""
    if x is None:
        return None
    x = float(x)
    return {"repr": repr(x), "hex": x.hex()}


def summarise_call(call):
    res = call["result"]
    regs = res["regions"]
    hist = {}
    n18 = 0
    maxd = 0
    for r in regs:
        h = hist.setdefault(str(r.depth), [0, 0])
        h[0 if r.type == "Levin" else 1] += 1
        if r.depth >= 18:
            n18 += 1
        maxd = max(maxd, r.depth)
    p = call["parsed"] or {}
    return {
        "index": call["index"],
        "notify_label": call["notify_label"],
        "regime": p.get("regime"),
        "group": p.get("group"),
        "x_span": [fx(call["x_span"][0]), fx(call["x_span"][1])],
        "rtol": call["rtol"],
        "atol": call["atol"],
        "value": fx(res["value"]),
        "abserr": fx(res["abserr"]),
        "converged": bool(res["converged"]),
        "phase_limited": bool(res["phase_limited"]),
        "num_regions": int(res["num_regions"]),
        "num_simple_regions": int(res["num_simple_regions"]),
        "evaluations": int(res["evaluations"]),
        "elapsed": float(res["elapsed"]),
        "depth_hist_levin_cc": hist,
        "n_depth_ge_18": n18,
        "max_depth": maxd,
    }


def region_arrays(call):
    regs = call["result"]["regions"]
    return {
        "start": np.array([r.start for r in regs], dtype=float),
        "end": np.array([r.end for r in regs], dtype=float),
        "depth": np.array([r.depth for r in regs], dtype=np.int16),
        "type": np.array([0 if r.type == "Levin" else 1 for r in regs], dtype=np.int8),
        "abserr": np.array([r.abserr for r in regs], dtype=float),
    }


def _int(x):
    return None if x is None else int(x)


def summarise_result(result):
    d = result["WKB_Levin_data"]
    md = result["metadata"]
    return {
        "total": fx(result["total"]),
        "total_abserr": fx(result["total_abserr"]),
        "total_converged": bool(result["total_converged"]),
        "total_phase_limited": bool(result["total_phase_limited"]),
        "numeric_quad": fx(result["numeric_quad"]),
        "WKB_Levin": fx(result["WKB_Levin"]),
        "analytic_rad": fx(result["analytic_rad"]),
        "b": fx(result["b"]),
        "compute_time": float(result["compute_time"]),
        "WKB_Levin_data": (
            None
            if d is None
            else {
                "max_depth": _int(d.max_depth),
                "num_regions": _int(d.num_regions),
                "num_simple_regions": _int(d.num_simple_regions),
                "evaluations": _int(d.evaluations),
            }
        ),
        "WKB_Levin_subintervals": json.loads(
            json.dumps(md.get("WKB_Levin", {}).get("subintervals"), default=float)
        ),
        "numeric_quad_subintervals": json.loads(
            json.dumps(md.get("numeric_quad", {}).get("subintervals"), default=float)
        ),
        "partition": json.loads(json.dumps(md.get("partition"), default=float)),
    }


def summarise_stored(stored):
    d = stored.WKB_Levin_data
    return {
        "total": fx(stored.total),
        "total_abserr": fx(stored.total_abserr),
        "total_converged": bool(stored.total_converged),
        "WKB_Levin": fx(stored.WKB_Levin),
        "numeric_quad": fx(stored.numeric_quad),
        "compute_time": float(stored.compute_time),
        "WKB_Levin_data": (
            None
            if d is None
            else {"max_depth": _int(d.max_depth), "num_regions": _int(d.num_regions)}
        ),
    }


def tree_evidence(tree_name):
    """Where this process's packages come from, and the tree's state."""
    import importlib

    import ComputeTargets
    import StoreFixtures

    # the modules, not the classes ComputeTargets/__init__.py re-exports under the same names
    pp = importlib.import_module("ComputeTargets.primitive_phase")
    qs = importlib.import_module("ComputeTargets.QuadSource")
    qsi = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    gpd = importlib.import_module("ComputeTargets.GkSourcePolicyData")
    tsf = importlib.import_module("ComputeTargets.TkSourceFunctions")  # prompt 05a
    gkw = importlib.import_module("ComputeTargets.GkWKBIntegration")  # prompt 06
    tkw = importlib.import_module("ComputeTargets.TkWKBIntegration")  # prompt 06
    gks = importlib.import_module("ComputeTargets.GkSource")  # prompt 06
    wpf = importlib.import_module("Quadrature.integrators.WKB_phase_function")  # prompt 06
    lq = importlib.import_module("AdaptiveLevin.levin_quadrature")  # prompt 06b
    tbi = importlib.import_module("LiouvilleGreen.three_bessel_integrals")  # prompt 06h
    bph = importlib.import_module("LiouvilleGreen.bessel_phase")  # prompt 06h
    from ComputeTargets.tests.test_main_plumbing import MAIN_PY

    import dispatch

    tree, sha = TREES[tree_name]
    files = {
        "ComputeTargets": ComputeTargets.__file__,
        "ComputeTargets.primitive_phase": pp.__file__,
        "ComputeTargets.QuadSource": qs.__file__,
        "ComputeTargets.QuadSourceIntegral": qsi.__file__,
        "ComputeTargets.GkSourcePolicyData": gpd.__file__,
        "ComputeTargets.TkSourceFunctions": tsf.__file__,  # prompt 05a
        "StoreFixtures": StoreFixtures.__file__,
        "main.py": str(MAIN_PY),
        "theta_mod_2pi (dispatch.ORIG_THETA_MOD_2PI)": dispatch.ORIG_FILE,
        "ComputeTargets.GkWKBIntegration": gkw.__file__,  # prompt 06
        "ComputeTargets.TkWKBIntegration": tkw.__file__,  # prompt 06
        "ComputeTargets.GkSource": gks.__file__,  # prompt 06
        "Quadrature.integrators.WKB_phase_function": wpf.__file__,  # prompt 06
        "AdaptiveLevin.levin_quadrature": lq.__file__,  # prompt 06b
        "WKB_phase_function (the producers' remote's function)": (
            gkw.WKB_phase_function._function.__code__.co_filename
        ),  # prompt 06
        "LiouvilleGreen.three_bessel_integrals": tbi.__file__,  # prompt 06h
        "LiouvilleGreen.bessel_phase": bph.__file__,  # prompt 06h
        "BesselPhaseGroup (QuadSourceIntegral's)": qsi.BesselPhaseGroup.theta_abserr.__code__.co_filename,  # prompt 06h
    }
    in_tree = {
        k: str(Path(v).resolve()).startswith(str(tree) + os.sep)
        for k, v in files.items()
    }
    # prompt 06k: a declared variant of AdaptiveLevin.levin_quadrature counts as the tree's module
    import variant_loader as _VL

    v_ev = _VL.evidence()
    if v_ev is not None:
        v_ev["QuadSourceIntegral_binds_variants"] = qsi.adaptive_levin_sincos is lq.adaptive_levin_sincos
        v_ev["three_bessel_integrals_binds_variants"] = tbi.adaptive_levin_sincos is lq.adaptive_levin_sincos
        in_tree["AdaptiveLevin.levin_quadrature"] = bool(
            str(Path(lq.__file__).resolve()) == v_ev["path"]
            and v_ev["sha256_now"] == v_ev["sha256"]
            and v_ev["sys_modules_is_variant"]
            and v_ev["package_attribute_is_variant"]
            and v_ev["package_function_is_variants"]
            and v_ev["QuadSourceIntegral_binds_variants"]
            and v_ev["three_bessel_integrals_binds_variants"]
        )
    # prompt 08: a declared variant of ComputeTargets.QuadSourceIntegral (the parent's) counts as the tree's module
    qv_ev = _VL.evidence_qsi()
    if qv_ev is not None:
        in_tree["ComputeTargets.QuadSourceIntegral"] = bool(
            str(Path(qsi.__file__).resolve()) == qv_ev["path"]
            and qv_ev["sha256_now"] == qv_ev["sha256"]
            and qv_ev["module_file_is_variant"]
            and qv_ev["package_class_from_variant"]
            and sys.modules.get("ComputeTargets.QuadSourceIntegral") is qsi
        )
    head, status = tree_state(tree)
    params = list(inspect.signature(pp.PrimitivePhase.__init__).parameters)
    return {
        "tree": tree_name,
        "tree_path": str(tree),
        "expected_sha": sha,
        "head": head,
        "status_short": status,
        "files": files,
        "all_in_tree": all(in_tree.values()),
        "in_tree": in_tree,
        "PrimitivePhase_has_exact_remainder": "exact_remainder" in params,
        "build_phase_source_mentions_exact_remainder": "exact_remainder=True"
        in inspect.getsource(gpd._build_phase),
        # prompt 05a: the keyword the code commit adds (absent at c, present and True at t)
        "TkSourceFunctions_exact_remainder_default": (
            inspect.signature(tsf.TkSourceFunctions.__init__)
            .parameters["exact_remainder"]
            .default
            if "exact_remainder"
            in inspect.signature(tsf.TkSourceFunctions.__init__).parameters
            else "absent"
        ),
        # prompt 06: the producers' exact reduction (absent at t5, present at s)
        "producers_store_reduce_exactly": {
            "GkWKBIntegration": "reduce_exactly_mod_2pi"
            in inspect.getsource(gkw.GkWKBIntegration.store),
            "TkWKBIntegration": "reduce_exactly_mod_2pi"
            in inspect.getsource(tkw.TkWKBIntegration.store),
        },
        "GkWKBValue_has_theta_residual": "theta_residual"
        in inspect.signature(gkw.GkWKBValue.__init__).parameters,
        # prompt 06b: the premise check (absent at p, present at b) and its ratio
        "levin_has_roundoff_exit_premise_holds": hasattr(lq, "_roundoff_exit_premise_holds"),
        "levin_roundoff_exit_min_floor_ratio": getattr(
            lq, "_LEVIN_ROUNDOFF_EXIT_MIN_FLOOR_RATIO", None
        ),
        "levin_adaptive_levin_has_bypass": "_test_only_bypass_roundoff_premise"
        in inspect.signature(lq._adaptive_levin).parameters,
        # prompt 06c: the global budget's trust check (present at g), 06d's Clenshaw-Curtis floor
        # (present at g), the length share of atol (absent at g), the default depth_max
        "levin_has_trust_check": hasattr(lq.used_interval, "convergence_ratio"),
        "levin_has_cc_roundoff_floor": hasattr(lq, "_cc_roundoff_floor"),
        "levin_has_local_atol": hasattr(lq, "_local_atol"),
        "levin_default_max_depth": getattr(lq, "DEFAULT_LEVIN_MAX_DEPTH", None),
        # prompt 06e: 06e's displacement helper and measured node term (present at g, absent at p),
        # 06d's worst-case node bound (present at p, absent at g), and the module file's SHA-256
        "levin_has_chebyshev_node_displacements": hasattr(lq, "_chebyshev_node_displacements"),
        "levin_has_cc_node_term_parts": hasattr(lq, "_cc_node_term_parts"),
        "levin_has_cc_node_error_bound_06d": hasattr(lq, "_cc_node_error_bound"),
        "levin_quadrature_sha256": sha256(lq.__file__),
        # prompt 06h: 06h's group phase (present at g, absent at p) and the module file's SHA-256
        "group_has_declared_error_parts": hasattr(tbi.BesselPhaseGroup, "_declared_error_parts"),
        "three_bessel_has_two_product_error": hasattr(tbi, "_two_product_error"),
        "three_bessel_EXP_RELERR": getattr(tbi, "EXP_RELERR", None),
        "three_bessel_integrals_sha256": sha256(tbi.__file__),
        "bessel_phase_sha256": sha256(bph.__file__),
        # prompt 06g: 06g's driver (present at g, absent at p) and the premise's signature
        "levin_trust_max_ratio_06g": getattr(lq, "_LEVIN_TRUST_MAX_RATIO", None),
        "levin_has_solve_floor_in_budget_06g": hasattr(lq, "_solve_floor_in_budget"),
        "levin_used_interval_has_budget_err_06g": hasattr(lq.used_interval, "budget_err"),
        "levin_used_interval_has_value_kind_06g": hasattr(lq.used_interval, "value_kind"),
        "levin_roundoff_exit_premise_signature": (
            str(inspect.signature(lq._roundoff_exit_premise_holds))
            if hasattr(lq, "_roundoff_exit_premise_holds")
            else None
        ),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "dont_write_bytecode": sys.dont_write_bytecode,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "cwd": os.getcwd(),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "python": sys.version,
        # prompt 06k: the variant installed (None: the tree's module), and the tree's own file's SHA-256
        "variant_06k": v_ev,
        "levin_quadrature_tree_file_sha256": sha256(Path(str(tree)) / "AdaptiveLevin" / "levin_quadrature.py"),
        # prompt 07: the stationary-point guard's markers (present at g, absent at p)
        "levin_has_locate_stationary_points_07": hasattr(lq, "_locate_stationary_points"),
        "levin_has_nodal_guard_07": hasattr(lq, "_nodal_guard"),
        "levin_has_changes_sign_07": hasattr(lq, "_changes_sign"),
        "levin_window_half_phase_07": getattr(lq, "_LEVIN_WINDOW_HALF_PHASE", None),
        "levin_coalescence_lambda_07": getattr(lq, "_LEVIN_COALESCENCE_LAMBDA", None),
        "levin_scan_points_07": getattr(lq, "_LEVIN_STATIONARY_SCAN_POINTS", None),
        "levin_quadrature_file_07": str(Path(lq.__file__).resolve()),
        # prompt 07b: the rate rules (present at h, absent at the parent)
        "levin_has_leaf_rate_rule_07b": hasattr(lq, "_leaf_rate_rule"),
        "levin_edge_rate_ratio_max_07b": getattr(lq, "_LEVIN_EDGE_RATE_RATIO_MAX", None),
        "levin_leaf_rate_range_max_07b": getattr(lq, "_LEVIN_LEAF_RATE_RANGE_MAX", None),
        # prompt 07c: the stop below a refused leaf (present at h, absent at the parent)
        "levin_has_chase_at_noise_level_07c": hasattr(lq, "_chase_at_noise_level"),
        "levin_chase_noise_factor_07c": getattr(lq, "_LEVIN_CHASE_NOISE_FACTOR", None),
        "levin_chase_stop_limit_07c": getattr(lq, "_LEVIN_CHASE_STOP_LIMIT", None),
        # prompt 07d: the gate at 10 pi, the CC_{4N-3} fallback and its noise term (present at h, absent at the parent)
        "levin_cc_gate_phase_variation_07d": getattr(lq, "CC_GATE_PHASE_VARIATION", None),
        "levin_cc_gate_former_phase_variation_07d": getattr(lq, "_CC_GATE_FORMER_PHASE_VARIATION", None),
        "levin_cc_own_noise_kappa_07d": getattr(lq, "_CC_OWN_NOISE_KAPPA", None),
        "levin_cc_own_noise_tail_fallback_07d": getattr(lq, "_CC_OWN_NOISE_TAIL_FALLBACK", None),
        "levin_cc_standard_chop_tol_07d": getattr(lq, "_CC_STANDARD_CHOP_TOL", None),
        "levin_has_cc_own_noise_07d": hasattr(lq, "_cc_own_noise"),
        "levin_has_six_pi_07d": hasattr(lq, "SIX_PI"),
        # prompt 08: the knot re-solve (present at h, absent at the parent), the QSI module installed and its markers
        "qsi_variant_08": qv_ev,
        "QuadSourceIntegral_sha256_08": sha256(qsi.__file__),
        "QuadSourceIntegral_tree_file_sha256_08": sha256(Path(str(tree)) / "ComputeTargets" / "QuadSourceIntegral.py"),
        "qsi_has_phase_group_knots_08": hasattr(qsi, "_phase_group_knots"),
        "qsi_has_three_bessel_knots_08": hasattr(qsi, "_three_bessel_knots"),
        "qsi_knot_merge_separation_08": getattr(qsi, "KNOT_MERGE_SEPARATION", None),
        "levin_knot_min_knots_08": getattr(lq, "_LEVIN_KNOT_MIN_KNOTS", None),
        "levin_knot_value_min_knots_08": getattr(lq, "_LEVIN_KNOT_VALUE_MIN_KNOTS", None),
        "levin_sincos_takes_knots_08": "knots" in inspect.signature(lq.adaptive_levin_sincos).parameters,
        "knots_add_sha256_08": sha256(HERE / "knots_add.py"),
    }


def _summarise_call_06b(call):
    """prompt 06b: 06a's per-call summary, plus the number of phase-limited regions and the code's
    premise checks in the call (None where the tree has no premise check)."""
    out = summarise_call(call)
    out["n_phase_limited_regions"] = int(
        sum(1 for r in call["result"]["regions"] if r.phase_limited)
    )
    log_ = call["premise_log"]  # None where the tree has no premise check (p)
    out["premise_checks"] = None if log_ is None else len(log_)
    out["premise_failed"] = None if log_ is None else sum(1 for x in log_ if not x)
    return out


def _region_arrays_06a(call):
    """prompt 06a: 06's region arrays, plus each region's relerr, phase_err and phase_limited."""
    regs = call["result"]["regions"]
    out = region_arrays(call)
    out["relerr"] = np.array(
        [np.nan if r.relerr is None else r.relerr for r in regs], dtype=float
    )
    out["phase_err"] = np.array(
        [np.nan if r.phase_err is None else r.phase_err for r in regs], dtype=float
    )
    out["phase_limited"] = np.array([bool(r.phase_limited) for r in regs], dtype=bool)
    return out


def _slim_result(result):
    """prompt 06a section 2 item 7: the row's totals for the checkpoint (the full summary goes to
    the pickle)."""
    d = result["WKB_Levin_data"]
    return {
        "total": fx(result["total"]),
        "total_abserr": fx(result["total_abserr"]),
        "total_converged": bool(result["total_converged"]),
        "total_phase_limited": bool(result["total_phase_limited"]),
        "numeric_quad": fx(result["numeric_quad"]),
        "WKB_Levin": fx(result["WKB_Levin"]),
        "analytic_rad": fx(result["analytic_rad"]),
        "compute_time": float(result["compute_time"]),
        "WKB_Levin_data": (
            None
            if d is None
            else {
                "max_depth": _int(d.max_depth),
                "num_regions": _int(d.num_regions),
                "num_simple_regions": _int(d.num_simple_regions),
                "evaluations": _int(d.evaluations),
            }
        ),
    }


def _module_roots(tree_name):
    """prompt 06b: where every module in sys.modules was loaded from, by root. Returns
    (counts by root, the modules from a foreign root, the sorted (name, file) of the tree's own)."""
    own_tree = str(TREES[tree_name][0]) + os.sep
    import variant_loader as _VL  # prompt 06k

    variant_file_06k = (_VL.evidence() or {}).get("path")
    variant_files_08 = {f_ for f_ in (variant_file_06k, (_VL.evidence_qsi() or {}).get("path")) if f_}  # prompt 08
    others = {
        n: str(t) + os.sep for n, (t, _sha) in TREES.items() if n != tree_name
    }
    main_dir = str(Path("/Users/ds283/Documents/Code/SecondaryGWKit")) + os.sep
    venv_dir = main_dir + "venv" + os.sep
    scripts_dir = str(HERE) + os.sep
    std_dirs = tuple(
        sorted({str(Path(p).resolve()) + os.sep for p in (sys.base_prefix, sys.prefix)})
    )
    counts = {}
    foreign = []
    own = []
    for name, mod in sorted(list(sys.modules.items())):
        f = getattr(mod, "__file__", None)
        if not f:
            root = "no file"
        else:
            rp = str(Path(f).resolve())
            if rp in variant_files_08:  # prompt 06k; prompt 08: either variant file (06k: rp == variant_file_06k)
                root = "variant"
            elif rp.startswith(own_tree):
                root = "own tree"
                own.append((name, rp))
            elif any(rp.startswith(o) for o in others.values()):
                root = "OTHER TREE"
                foreign.append((name, rp))
            elif rp.startswith(venv_dir):
                root = "venv"
            elif rp.startswith(scripts_dir):
                root = "scripts"
            elif rp.startswith(main_dir):
                root = "MAIN CHECKOUT"
                foreign.append((name, rp))
            elif rp.startswith(std_dirs):
                root = "python"
            else:
                root = "other"
                foreign.append((name, rp))
        counts[root] = counts.get(root, 0) + 1
    return counts, foreign, own


def _w3_region_floors(LQ, call):
    """prompt 06b, W3: for every region the call accepted as phase-limited, the region's own floor
    and its two halves' floors, each recomputed by the module's own _adaptive_levin_subregion on
    its own samples, with the call's arguments (as _adaptive_levin calls it), and the premise
    (halves' sum >= 1/2 of the region's own) evaluated here, not read from the code's flag. The
    break point is _levin_interval.break_point's, (end + start) / 2.0."""
    kw = call["kw"]
    rtol = kw.get("rtol", LQ.DEFAULT_LEVIN_RELTOL)
    order = kw.get("chebyshev_order", LQ.DEFAULT_LEVIN_CHEBSHEV_ORDER)
    bps = kw.get("build_p_sample", False)
    dpath = kw.get("diagnostics_path")
    dpath = Path(dpath) if dpath is not None else LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH
    basis = LQ._Basis_SinCos(call["theta"])
    vcache = {}

    def solve(span):
        d = LQ._adaptive_levin_subregion(
            span,
            call["f"],
            basis,
            id_label=LQ._LazyUUID(),
            chebyshev_order=order,
            rtol=rtol,
            notify_label=call["notify_label"],
            build_p_sample=bps,
            diagnostics_path=dpath,
            vectorize_cache=vcache,
        )
        return d.get("phase_err", 0.0) or 0.0, bool(d.get("is_direct", False))

    out = []
    for r in call["result"]["regions"]:
        if not r.phase_limited:
            continue
        a, b = r.start, r.end
        c = (b + a) / 2.0
        own, own_direct = solve((a, b))
        pl, l_direct = solve((a, c))
        pr, r_direct = solve((c, b))
        stored = r.phase_err if r.phase_err is not None else float("nan")
        s_halves = pl + pr
        out.append(
            {
                "start": float(a).hex(),
                "end": float(b).hex(),
                "depth": int(r.depth),
                "type": r.type,
                "phase_err_stored": float(stored).hex(),
                "phase_err_own": float(own).hex(),
                "own_equals_stored": float(own).hex() == float(stored).hex(),
                "own_is_direct": own_direct,
                "phase_err_L": float(pl).hex(),
                "phase_err_R": float(pr).hex(),
                "L_is_direct": l_direct,
                "R_is_direct": r_direct,
                "halves_sum": float(s_halves).hex(),
                "ratio": (s_halves / own) if own != 0 else None,
                "premise_holds": bool(s_halves >= 0.5 * own),
            }
        )
    return out


# prompt 06c ------------------------------------------------------------------------------------

# the arguments of _adaptive_levin's one DEBUG record per call ("global budget | ..."), in order,
# after its label (AdaptiveLevin/levin_quadrature.py at g, the _logger.debug after the loop)
_BUDGET_RECORD_KEYS = (
    "num_leaves",
    "num_splits",
    "num_floor_limited",
    "num_at_depth_max",
    "num_checks",
    "num_check_passes",
    "num_untrusted_found",
    "num_untrusted_returned",
    "num_unchecked_returned",
    "running_stop",
    "budget_met",
    "disagree",
    "num_resum_rejections",
)


# prompt 06g: 06g's record carries three more arguments after these (its "node errors: sum E %.3g,
# sum |E| %.3g, node-limited %s"); at p (06h's code) the record is 06h's, and parsed as before
_BUDGET_RECORD_KEYS_06G = ("node_error_signed_sum", "node_error_abs_sum", "node_limited")


def _budget_record(args):
    """prompt 06c: the budget record's arguments as a dict (None if none was captured).
    prompt 06g: a record with 06g's three further arguments is parsed too, the two sums as exact
    floats (repr and hex) and the flag as a bool; one of 06h's length is parsed exactly as before."""
    if args is None:
        return None
    args = list(args)
    if len(args) == 1 + len(_BUDGET_RECORD_KEYS) + len(_BUDGET_RECORD_KEYS_06G):  # prompt 06g
        out = _budget_record(args[: 1 + len(_BUDGET_RECORD_KEYS)])
        e_s, e_a, n_l = args[1 + len(_BUDGET_RECORD_KEYS):]
        out["node_error_signed_sum"] = fx(e_s)
        out["node_error_abs_sum"] = fx(e_a)
        out["node_limited"] = bool(n_l)
        return out
    if len(args) != 1 + len(_BUDGET_RECORD_KEYS):
        return {"raw": [repr(a) for a in args]}
    out = {}
    for k, v in zip(_BUDGET_RECORD_KEYS, args[1:]):
        if isinstance(v, str):
            out[k] = v
        elif k in ("running_stop", "budget_met"):
            out[k] = bool(v)
        else:
            out[k] = int(v)
    return out


def _summarise_call_06c(call):
    """prompt 06c: 06b's per-call summary, plus what X1-X5 and the descriptive items need from the
    call's result and its returned leaves (see the module docstring)."""
    import math

    out = _summarise_call_06b(call)
    res = call["result"]
    regs = res["regions"]
    dmax = call["kw"].get("depth_max", call["default_depth_max"])
    out["depth_max"] = _int(dmax)
    out["n_at_depth_max"] = int(sum(1 for r in regs if r.depth >= dmax))
    out["abserr_finite"] = bool(math.isfinite(float(res["abserr"])))
    out["num_untrusted_regions"] = _int(res.get("num_untrusted_regions"))
    out["num_phase_limited_regions_result"] = _int(res.get("num_phase_limited_regions"))
    for k in ("relerr", "abserr_resolution", "abserr_roundoff", "abserr_fallback", "abserr_truncation"):
        out[k] = fx(res.get(k))
    for k in ("num_subregion_solves", "num_solves_direct", "num_solves_lstsq", "num_solves_pinv"):
        out[k] = _int(res.get(k))
    e_res, e_floor, e_trunc, e_raw = [], [], [], []
    counts = {"levin": 0, "cc": 0, "trusted": 0, "untrusted": 0, "unchecked": 0, "floor_limited": 0, "widened": 0}
    r_max = None
    n_r_inf = 0
    for r in regs:
        counts["levin" if r.type == "Levin" else "cc"] += 1
        dec = getattr(r, "declared_resolution", None)
        resid = r.abserr
        resol = dec if dec is not None else resid
        floor = r.phase_err
        trunc = r.abserr_truncation if r.abserr_truncation is not None else 0.0
        # attribution of used_interval.total_err's max(resolution, floor): to the larger (ties to
        # the resolution term, as max() keeps its first argument), plus the truncation term
        if resol is None:
            e_floor.append(floor if floor is not None else 0.0)
        elif floor is None or resol >= floor:
            e_res.append(resol)
        else:
            e_floor.append(floor)
        e_trunc.append(trunc)
        # what the leaf would declare without the trust check's widening
        if resid is None:
            base = floor if floor is not None else 0.0
        elif floor is None:
            base = resid
        else:
            base = max(resid, floor)
        e_raw.append(base + trunc)
        trusted = getattr(r, "trusted", None)
        if r.phase_limited:
            counts["floor_limited"] += 1
        elif trusted is None:
            counts["unchecked"] += 1
        elif trusted:
            counts["trusted"] += 1
        else:
            counts["untrusted"] += 1
        if trusted and dec is not None:
            counts["widened"] += 1
        cr = getattr(r, "convergence_ratio", None)
        if cr is not None:
            if math.isfinite(cr):
                r_max = cr if r_max is None else max(r_max, cr)
            else:
                n_r_inf += 1
    shares = {"resolution": math.fsum(e_res), "floor": math.fsum(e_floor), "truncation": math.fsum(e_trunc)}
    out["E_share"] = {k: fx(v) for k, v in shares.items()}
    out["E_largest_share"] = max(shares, key=lambda k: shares[k]) if regs else None
    out["E_unwidened"] = fx(math.fsum(e_raw))
    out["leaves"] = counts
    out["r_max_finite"] = r_max
    out["n_r_not_finite"] = n_r_inf
    out["budget"] = call.get("budget")
    out["solves_by_purpose"] = call.get("solves")
    return out


def _region_arrays_06c(call):
    """prompt 06c: 06b's region arrays (06a's plus relerr, phase_err, phase_limited), plus each
    leaf's truncation, total_err and the trust check's numbers (NaN, or -1 for trusted, where not
    taken or absent)."""
    regs = call["result"]["regions"]
    out = _region_arrays_06a(call)

    def arr(name):
        vals = []
        for r in regs:
            v = getattr(r, name, None)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=float)

    for name in ("abserr_truncation", "total_err", "delta1", "delta2", "convergence_ratio", "declared_resolution"):
        out[name] = arr(name)
    out["trusted"] = np.array(
        [-1 if getattr(r, "trusted", None) is None else int(bool(r.trusted)) for r in regs], dtype=np.int8
    )
    return out


def _deep_line(LQ, call):
    """prompt 06c: the flat-residual item. For a call whose greatest leaf depth is at least its
    depth_max: the line from the root to the leftmost leaf at that depth, each ancestor P (and the
    leaf) with its halves L, R and quarters LL, LR, RL, RR solved once each by the module's own
    _adaptive_levin_subregion, with the call's arguments, as _adaptive_levin calls it (break point
    (end + start) / 2.0). Each node's residual is formed as _make_leaf forms it (Levin: |V - (V_L +
    V_R)| on its halves; fallback: its nested-pair estimate), its floor is its phase_err, its
    truncation its abserr_truncation, and its error max(residual, floor) + truncation (the trust
    check's widening not applied). delta1, delta2 and r of each P are formed as _check_leaf forms
    them. Returns a dict with every number as hex."""
    import math

    kw = call["kw"]
    rtol = kw.get("rtol", LQ.DEFAULT_LEVIN_RELTOL)
    order = kw.get("chebyshev_order", LQ.DEFAULT_LEVIN_CHEBSHEV_ORDER)
    bps = kw.get("build_p_sample", False)
    dpath = kw.get("diagnostics_path")
    dpath = Path(dpath) if dpath is not None else LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH
    basis = LQ._Basis_SinCos(call["theta"])
    vcache = {}
    solved = {}

    def solve(a, b):
        key = (a, b)
        if key not in solved:
            solved[key] = LQ._adaptive_levin_subregion(
                (a, b),
                call["f"],
                basis,
                id_label=LQ._LazyUUID(),
                chebyshev_order=order,
                rtol=rtol,
                notify_label=call["notify_label"],
                build_p_sample=bps,
                diagnostics_path=dpath,
                vectorize_cache=vcache,
            )
        return solved[key]

    def hx_(x):
        return None if x is None else float(x).hex()

    def node(a, b):
        d = solve(a, b)
        is_direct = bool(d.get("is_direct", False))
        floor = d.get("phase_err", 0.0) or 0.0
        trunc = d.get("abserr_truncation")
        if is_direct:
            resid = d["abserr_direct"]
        else:
            c = (b + a) / 2.0
            resid = np.fabs(d["value"] - (solve(a, c)["value"] + solve(c, b)["value"]))
        e = max(resid, floor) + (trunc if trunc is not None else 0.0)
        return {"type": "direct" if is_direct else "Levin", "value": hx_(d["value"]), "resid": hx_(resid),
                "floor": hx_(floor), "trunc": hx_(trunc), "e": hx_(e), "_e": float(e), "_resid": float(resid), "_floor": float(floor)}

    regs = call["result"]["regions"]
    D = max(r.depth for r in regs)
    leaf = min((r for r in regs if r.depth == D), key=lambda r: r.start)
    a, b = call["x_span"]
    levels = []
    for depth in range(D + 1):
        c = (b + a) / 2.0
        cL = (c + a) / 2.0
        cR = (b + c) / 2.0
        P, L, R = node(a, b), node(a, c), node(c, b)
        vP = solve(a, b)["value"]
        halves_sum = solve(a, c)["value"] + solve(c, b)["value"]
        quarters_sum = (solve(a, cL)["value"] + solve(cL, c)["value"]) + (solve(c, cR)["value"] + solve(cR, b)["value"])
        delta1 = float(np.fabs(vP - halves_sum))
        delta2 = float(np.fabs(halves_sum - quarters_sum))
        if not (math.isfinite(delta1) and math.isfinite(delta2)):
            ratio = float("inf")
        elif delta1 == 0.0:
            ratio = 0.0 if delta2 == 0.0 else float("inf")
        else:
            ratio = delta2 / delta1
        eLR = L["_e"] + R["_e"]
        levels.append(
            {
                "depth": depth,
                "start": hx_(a),
                "end": hx_(b),
                "P": {k_: v_ for k_, v_ in P.items() if not k_.startswith("_")},
                "L": {k_: v_ for k_, v_ in L.items() if not k_.startswith("_")},
                "R": {k_: v_ for k_, v_ in R.items() if not k_.startswith("_")},
                "eLR_over_eP": (eLR / P["_e"]) if P["_e"] != 0 else None,
                "delta1": hx_(delta1),
                "delta2": hx_(delta2),
                "r": hx_(ratio),
            }
        )
        if depth == D:
            last = P
            break
        if leaf.start >= c:
            a = c
        else:
            b = c
    reproduces = (
        a == leaf.start
        and b == leaf.end
        and float(last["_resid"]).hex() == float(leaf.abserr).hex()
        and float(last["_floor"]).hex() == float(leaf.phase_err if leaf.phase_err is not None else 0.0).hex()
    )
    return {
        "index": call["index"],
        "notify_label": call["notify_label"],
        "max_depth": D,
        "n_leaves_at_max_depth": int(sum(1 for r in regs if r.depth == D)),
        "leaf_start": hx_(leaf.start),
        "leaf_end": hx_(leaf.end),
        "line_end_equals_leaf_and_reproduces_its_residual_and_floor": bool(reproduces),
        "n_solves": len(solved),
        "levels": levels,
    }


# prompt 06e ------------------------------------------------------------------------------------

DEEP_LINE_DEPTH_06E = 12  # prompt 06e section 5, "anything still deep": every call past depth 12


def _line_tiling(LQ, line, order):
    """prompt 06e: per level of a deep line (06c's ``_deep_line``), whether its ends tile, by the
    tree's own ``chebyshev_matrices``: the level's span (a, b), its halves (a, c) and (c, b) with
    c = (b + a) / 2.0 (the driver's break point). x[0] is the upper end and x[-1] the lower. At each
    of the orders N (the call's chebyshev_order, the Levin grid) and 2N - 1 (the fallback's fine
    grid): ``tile`` is x_L[-1] == x_P[-1] and x_R[0] == x_P[0] and x_L[0] == x_R[-1]
    (depth20-tiling's rule), ``exact`` is x_P[-1] == a and x_P[0] == b. Returns one list per level:
    [tile at N, exact at N, tile at 2N - 1, exact at 2N - 1]."""
    out = []
    for lev in line["levels"]:
        a = float.fromhex(lev["start"])
        b = float.fromhex(lev["end"])
        c = (b + a) / 2.0
        row = []
        for n in (order, 2 * order - 1):
            xP, _ = LQ.chebyshev_matrices((a, b), n)
            xL, _ = LQ.chebyshev_matrices((a, c), n)
            xR, _ = LQ.chebyshev_matrices((c, b), n)
            row.append(bool(xL[-1] == xP[-1] and xR[0] == xP[0] and xL[0] == xR[-1]))
            row.append(bool(xP[-1] == a and xP[0] == b))
        out.append(row)
    return out


_CC_TERM_NAMES = (
    "t_value_rounding",  # (n + 4) u S, _cc_roundoff_floor's first term
    "t_argument",  # u sum_k |w_k| sum_i |f_ik| |a_ik|, its second
    "node_term",  # phi_node = |E| + R_g + R_2 + R_c, its third (the argument it is handed)
    "E",  # signed
    "R_g",
    "R_2",
    "R_c",
    "floor_returned",  # what _cc_roundoff_floor returned
    "declared",  # _declared_endpoint_phase_err's return in the solve
    "phase_err_resolve",  # the re-solve's phase_err (floor_returned + declared)
    "abserr_resolve",  # the re-solve's abserr_direct (the nested pair)
)


def _cc_floor_terms(LQ, call):
    """prompt 06e: the Clenshaw-Curtis floor's terms, as 06e's code exposes them, for every returned
    leaf of the fallback branch (see the module docstring). Each such leaf's span is solved once
    more by the module's own _adaptive_levin_subregion with the call's arguments (as
    _adaptive_levin's _solve calls it), with pass-throughs at the module attributes
    _cc_node_term_parts (its returned E, R_g, R_2, R_c), _cc_roundoff_floor (its node_term argument
    and its return) and _declared_endpoint_phase_err (its return), installed for these re-solves
    only and restored in a finally. _cc_roundoff_floor's first two terms, which the code sums
    without returning them apart, are read from the code's own function on its own inputs: with
    the arguments zeroed it returns (n + 4) u S alone, with the basis values zeroed
    u sum|w||f||a| alone (the other terms are then exact zeros, and adding an exact zero is
    exact). A leaf is reproduced if the re-solve's phase_err and abserr_direct equal the leaf's
    phase_err and abserr bit for bit, the two terms plus node_term (in the code's order) equal the
    floor returned, |E| + R_g + R_2 + R_c (in the code's order) equals node_term, and the floor
    returned plus the declared term equals phase_err.

    Returns (record for the pickle, summary for the checkpoint), or (None, None) where the tree
    has no _cc_node_term_parts (p)."""
    import inspect as _insp
    import math

    if not hasattr(LQ, "_cc_node_term_parts"):
        return None, None
    regs = call["result"]["regions"]
    pos = [i for i, r in enumerate(regs) if r.type != "Levin"]
    kw = call["kw"]
    rtol = kw.get("rtol", LQ.DEFAULT_LEVIN_RELTOL)
    order = kw.get("chebyshev_order", LQ.DEFAULT_LEVIN_CHEBSHEV_ORDER)
    bps = kw.get("build_p_sample", False)
    dpath = kw.get("diagnostics_path")
    dpath = Path(dpath) if dpath is not None else LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH
    arrs = {n: np.full(len(pos), np.nan) for n in _CC_TERM_NAMES}
    flags = {n: np.zeros(len(pos), dtype=bool) for n in ("reproduces", "captured")}
    errors = []
    if pos:
        basis = LQ._Basis_SinCos(call["theta"])
        vcache = {}
        orig_parts = LQ._cc_node_term_parts
        orig_floor = LQ._cc_roundoff_floor
        orig_decl = LQ._declared_endpoint_phase_err
        sig_floor = _insp.signature(orig_floor)
        cap = {}

        def w_parts(*a_, **k_):
            r_ = orig_parts(*a_, **k_)
            cap["parts"] = tuple(float(x_) for x_ in r_)
            return r_

        def w_floor(*a_, **k_):
            r_ = orig_floor(*a_, **k_)
            if "floor" in cap:  # prompt 06g: the solve's second call (its floor less |E|) is not the floor
                return r_
            ba = sig_floor.bind(*a_, **k_)
            w_, f_, b_, g_ = (ba.arguments[n_] for n_ in ("weights", "f_sample", "basis_sample", "argument_sample"))
            t_val = orig_floor(w_, f_, b_, np.zeros_like(g_), 0.0)
            t_arg = orig_floor(w_, f_, np.zeros_like(b_), g_, 0.0)
            cap["floor"] = (float(t_val), float(t_arg), float(ba.arguments["node_term"]), float(r_))
            return r_

        def w_decl(*a_, **k_):
            r_ = orig_decl(*a_, **k_)
            cap["declared"] = float(r_)
            return r_

        LQ._cc_node_term_parts = w_parts
        LQ._cc_roundoff_floor = w_floor
        LQ._declared_endpoint_phase_err = w_decl
        try:
            for j, i in enumerate(pos):
                r = regs[i]
                cap.clear()
                try:
                    d = LQ._adaptive_levin_subregion(
                        (r.start, r.end),
                        call["f"],
                        basis,
                        id_label=LQ._LazyUUID(),
                        chebyshev_order=order,
                        rtol=rtol,
                        notify_label=call["notify_label"],
                        build_p_sample=bps,
                        diagnostics_path=dpath,
                        vectorize_cache=vcache,
                    )
                except Exception:
                    errors.append({"region": i, "error": traceback.format_exc()[-2000:]})
                    continue
                if not (d.get("is_direct", False) and "parts" in cap and "floor" in cap and "declared" in cap):
                    errors.append({"region": i, "error": "re-solve did not take the fallback branch, or a term was not captured",
                                   "is_direct": bool(d.get("is_direct", False)), "captured": sorted(cap)})
                    continue
                flags["captured"][j] = True
                E, R_g, R_2, R_c = cap["parts"]
                t_val, t_arg, node_term, fl_ret = cap["floor"]
                vals = {"t_value_rounding": t_val, "t_argument": t_arg, "node_term": node_term, "E": E, "R_g": R_g,
                        "R_2": R_2, "R_c": R_c, "floor_returned": fl_ret, "declared": cap["declared"],
                        "phase_err_resolve": float(d["phase_err"]), "abserr_resolve": float(d["abserr_direct"])}
                for n_, v_ in vals.items():
                    arrs[n_][j] = v_
                leaf_pe = r.phase_err if r.phase_err is not None else 0.0
                flags["reproduces"][j] = bool(
                    float(d["phase_err"]).hex() == float(leaf_pe).hex()
                    and float(d["abserr_direct"]).hex() == float(r.abserr).hex()
                    and float(t_val + t_arg + node_term).hex() == float(fl_ret).hex()
                    and float(abs(E) + R_g + R_2 + R_c).hex() == float(node_term).hex()
                    and float(fl_ret + cap["declared"]).hex() == float(d["phase_err"]).hex()
                )
        finally:
            LQ._cc_node_term_parts = orig_parts
            LQ._cc_roundoff_floor = orig_floor
            LQ._declared_endpoint_phase_err = orig_decl
        assert LQ._cc_node_term_parts is orig_parts
        assert LQ._cc_roundoff_floor is orig_floor
        assert LQ._declared_endpoint_phase_err is orig_decl

    # the floor attributed as 06c's E_share attributes it (_summarise_call_06c): a leaf's floor
    # carries its error if its resolution term (declared_resolution where set, else abserr) is
    # below its floor
    attributed = np.zeros(len(pos), dtype=bool)
    for j, i in enumerate(pos):
        r = regs[i]
        dec = getattr(r, "declared_resolution", None)
        resol = dec if dec is not None else r.abserr
        floor = r.phase_err
        attributed[j] = bool(resol is None or (floor is not None and resol < floor))
    ok = flags["captured"] & flags["reproduces"]

    def sums(mask):
        out_ = {}
        for n_ in ("t_value_rounding", "t_argument", "node_term", "R_g", "R_2", "R_c", "declared", "phase_err_resolve"):
            out_[n_] = fx(math.fsum(arrs[n_][mask & ok].tolist()))
        out_["abs_E"] = fx(math.fsum(np.fabs(arrs["E"][mask & ok]).tolist()))
        return out_

    every = np.ones(len(pos), dtype=bool)
    summary = {
        "n_cc_leaves": len(pos),
        "n_reproduced": int(ok.sum()),
        "n_errors": len(errors),
        "n_floor_attributed": int(attributed.sum()),
        "sums_all_cc_leaves": sums(every),
        "sums_floor_attributed_cc_leaves": sums(attributed),
    }
    record = {
        "index": call["index"],
        "notify_label": call["notify_label"],
        "region_index": np.array(pos, dtype=np.int32),
        "floor_attributed": attributed,
        **{n_: a_ for n_, a_ in arrs.items()},
        **flags,
        "errors": errors,
    }
    return record, summary


# prompt 06h ------------------------------------------------------------------------------------

_DECL_LEAF_NAMES = (
    "declared",  # _declared_endpoint_phase_err's return in the re-solve
    "floor",  # the round-off floor: _roundoff_floor's return (Levin), _cc_roundoff_floor's (fallback)
    "phase_err_resolve",  # the re-solve's phase_err (floor + declared)
    "theta_abserr_a",  # BasisData.theta_abserr_at(start)
    "theta_abserr_b",  # BasisData.theta_abserr_at(end)
    "p_l1_a",  # the |p| sum (Levin) or the fallback's proxy at start, as handed to the declared term
    "p_l1_b",  # the same at end
    "constituents_a", "abscissa_a", "phi_eval_a",  # group._declared_error_parts(start), where it exists
    "constituents_b", "abscissa_b", "phi_eval_b",  # the same at end
    "declared_constituents",  # _phase_error(constituents_a, p_l1_a) + _phase_error(constituents_b, p_l1_b)
    "declared_abscissa",  # the same for the abscissa part
    "declared_phi_eval",  # the same for phi_eval
)
_DECL_PARTS = ("constituents", "abscissa", "phi_eval")


def _declared_terms_06h(LQ, call):
    """prompt 06h: the declared phase term of every returned leaf of a call whose phase dict supplies
    theta_abserr, Levin and Clenshaw-Curtis alike (see the module docstring). Each leaf's span is
    solved once more by the module's own _adaptive_levin_subregion with the call's arguments (as
    _adaptive_levin's _solve calls it, and as _cc_floor_terms and _w3_region_floors do), with
    pass-throughs at the module attributes _declared_endpoint_phase_err (its arguments and return),
    _roundoff_floor and _cc_roundoff_floor (their returns), installed for these re-solves only and
    restored in a finally. The endpoint theta_abserr is read from the solve's own BasisData
    (theta_abserr_at), and, where the group the call's theta_abserr is bound to has
    _declared_error_parts (06h's code), its three parts at each end. A leaf is reproduced if the
    re-solve takes the leaf's branch (is_direct for a fallback leaf, not for a Levin leaf), its
    phase_err equals the leaf's bit for bit, floor + declared (the code's order) equals its
    phase_err, and (0.0 + _phase_error(ta, pa)) + _phase_error(tb, pb) (the code's order) equals the
    declared term.

    Returns (record for the pickle, summary for the checkpoint). A call that supplies no
    theta_abserr gives (None, {"supplies_theta_abserr": False, "request": ...})."""
    import inspect as _insp
    import math

    res = call["result"]
    v = float(res["value"])
    atol_, rtol_ = call.get("atol"), call.get("rtol")
    request = None
    if atol_ is not None and rtol_ is not None and math.isfinite(v):
        request = max(float(atol_), float(rtol_) * abs(v))
    theta = call["theta"]
    if theta is None or "theta_abserr" not in theta:
        return None, {"supplies_theta_abserr": False, "request": fx(request)}
    regs = res["regions"]
    kw = call["kw"]
    rtol = kw.get("rtol", LQ.DEFAULT_LEVIN_RELTOL)
    order = kw.get("chebyshev_order", LQ.DEFAULT_LEVIN_CHEBSHEV_ORDER)
    bps = kw.get("build_p_sample", False)
    dpath = kw.get("diagnostics_path")
    dpath = Path(dpath) if dpath is not None else LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH
    group = getattr(theta["theta_abserr"], "__self__", None)
    has_parts = group is not None and hasattr(group, "_declared_error_parts")
    n = len(regs)
    arrs = {n_: np.full(n, np.nan) for n_ in _DECL_LEAF_NAMES}
    branch = np.array([0 if r.type == "Levin" else 1 for r in regs], dtype=np.int8)
    flags = {n_: np.zeros(n, dtype=bool) for n_ in ("reproduces", "captured")}
    errors = []
    if n:
        basis = LQ._Basis_SinCos(theta)
        vcache = {}
        orig_decl = LQ._declared_endpoint_phase_err
        orig_rf = LQ._roundoff_floor
        orig_ccf = LQ._cc_roundoff_floor
        sig_decl = _insp.signature(orig_decl)
        cap = {}

        def w_decl(*a_, **k_):
            r_ = orig_decl(*a_, **k_)
            ba = sig_decl.bind(*a_, **k_)
            bd = ba.arguments["BasisData"]
            a0, b0 = float(ba.arguments["a"]), float(ba.arguments["b"])
            cap["decl"] = (
                a0,
                b0,
                float(ba.arguments["p_endpoint_l1_a"]),
                float(ba.arguments["p_endpoint_l1_b"]),
                float(r_),
                bd.theta_abserr_at(a0),
                bd.theta_abserr_at(b0),
            )
            return r_

        def w_rf(*a_, **k_):
            r_ = orig_rf(*a_, **k_)
            cap["floor"] = float(r_)
            return r_

        def w_ccf(*a_, **k_):
            r_ = orig_ccf(*a_, **k_)
            if "floor" not in cap:  # prompt 06g: keep the first call (the floor), not its floor less |E|
                cap["floor"] = float(r_)
            return r_

        LQ._declared_endpoint_phase_err = w_decl
        LQ._roundoff_floor = w_rf
        LQ._cc_roundoff_floor = w_ccf
        try:
            for i, r in enumerate(regs):
                cap.clear()
                try:
                    d = LQ._adaptive_levin_subregion(
                        (r.start, r.end),
                        call["f"],
                        basis,
                        id_label=LQ._LazyUUID(),
                        chebyshev_order=order,
                        rtol=rtol,
                        notify_label=call["notify_label"],
                        build_p_sample=bps,
                        diagnostics_path=dpath,
                        vectorize_cache=vcache,
                    )
                except Exception:
                    errors.append({"region": i, "error": traceback.format_exc()[-2000:]})
                    continue
                is_direct = bool(d.get("is_direct", False))
                if is_direct != (r.type != "Levin") or "decl" not in cap or "floor" not in cap:
                    errors.append({"region": i, "error": "re-solve took another branch, or a term was not captured",
                                   "type": r.type, "is_direct": is_direct, "captured": sorted(cap)})
                    continue
                flags["captured"][i] = True
                a0, b0, pa, pb, decl, ta, tb = cap["decl"]
                vals = {"declared": decl, "floor": cap["floor"], "phase_err_resolve": float(d["phase_err"]),
                        "theta_abserr_a": ta, "theta_abserr_b": tb, "p_l1_a": pa, "p_l1_b": pb}
                if has_parts:
                    pa_parts = [float(x_) for x_ in group._declared_error_parts(a0)]
                    pb_parts = [float(x_) for x_ in group._declared_error_parts(b0)]
                    for k_, xa, xb in zip(_DECL_PARTS, pa_parts, pb_parts):
                        vals[f"{k_}_a"] = xa
                        vals[f"{k_}_b"] = xb
                        vals[f"declared_{k_}"] = LQ._phase_error(xa, pa) + LQ._phase_error(xb, pb)
                for n_, v_ in vals.items():
                    arrs[n_][i] = v_
                leaf_pe = r.phase_err if r.phase_err is not None else 0.0
                recomputed = 0.0
                if ta is not None:
                    recomputed += LQ._phase_error(ta, pa)
                if tb is not None:
                    recomputed += LQ._phase_error(tb, pb)
                flags["reproduces"][i] = bool(
                    a0 == r.start
                    and b0 == r.end
                    and float(d["phase_err"]).hex() == float(leaf_pe).hex()
                    and float(cap["floor"] + decl).hex() == float(d["phase_err"]).hex()
                    and float(recomputed).hex() == float(decl).hex()
                )
        finally:
            LQ._declared_endpoint_phase_err = orig_decl
            LQ._roundoff_floor = orig_rf
            LQ._cc_roundoff_floor = orig_ccf
        assert LQ._declared_endpoint_phase_err is orig_decl
        assert LQ._roundoff_floor is orig_rf
        assert LQ._cc_roundoff_floor is orig_ccf

    # the floor attributed as 06c's E_share attributes it (as _cc_floor_terms): a leaf's floor
    # carries its error if its resolution term (declared_resolution where set, else abserr) is below
    # its floor
    attributed = np.zeros(n, dtype=bool)
    for i, r in enumerate(regs):
        dec = getattr(r, "declared_resolution", None)
        resol = dec if dec is not None else r.abserr
        floor = r.phase_err
        attributed[i] = bool(resol is None or (floor is not None and resol < floor))
    ok = flags["captured"] & flags["reproduces"]

    def sums(mask):
        out_ = {"n": int(mask.sum()), "n_reproduced": int((mask & ok).sum())}
        for n_ in ("declared", "floor", "phase_err_resolve", "declared_constituents", "declared_abscissa", "declared_phi_eval"):
            out_[n_] = fx(math.fsum(arrs[n_][mask & ok].tolist()))
        for n_ in ("theta_abserr_a", "theta_abserr_b"):
            vv = arrs[n_][mask & ok]
            out_[f"max_{n_}"] = fx(float(np.max(vv))) if vv.size else None
        return out_

    lev = branch == 0
    cc = branch == 1
    summary = {
        "supplies_theta_abserr": True,
        "request": fx(request),
        "has_parts": bool(has_parts),
        "n_leaves": n,
        "n_reproduced": int(ok.sum()),
        "n_errors": len(errors),
        "levin": sums(lev),
        "levin_floor_attributed": sums(lev & attributed),
        "cc": sums(cc),
        "cc_floor_attributed": sums(cc & attributed),
    }
    record = {
        "index": call["index"],
        "notify_label": call["notify_label"],
        "branch": branch,
        "floor_attributed": attributed,
        **{n_: a_ for n_, a_ in arrs.items()},
        **flags,
        "errors": errors,
    }
    return record, summary


# prompt 06g ------------------------------------------------------------------------------------

# test 3's classes (06g's code log, "Test 3's descriptive table"; its calibration's _r_class): the band
# of r, and delta1 against the leaf's floor phase_err
R_BANDS_06G = ("r<1/16", "1/16<=r<1/4", "1/4<=r<1", "r>=1")
VALUE_KIND_CODE_06G = {"own": 0, "quarters": 1}
VALUE_KIND_CODE_06G = {"own": 0, "quarters": 1, "knots": 2}  # prompt 08: 08's K


def _r_class_06g(r, delta1, phase_err):
    """prompt 06g: test 3's class of a checked leaf, as 06g's calibration's _r_class forms it."""
    if r < 1.0 / 16.0:
        band = "r<1/16"
    elif r < 0.25:
        band = "1/16<=r<1/4"
    elif r < 1.0:
        band = "1/4<=r<1"
    else:
        band = "r>=1"
    return f"{band}|{'d1<=phi' if delta1 <= phase_err else 'd1>phi'}"


def _opt(r, name):
    """prompt 06g: an attribute a region may not have (p's used_interval lacks 06g's), else None."""
    return getattr(r, name, None)


def _region_arrays_06g(call):
    """prompt 06g: 06h's region arrays (06c's), plus each returned leaf's value, V_P, value kind (0 own,
    1 quarters, -1 where the tree has none), the floor's parts, E and e' (NaN where absent)."""
    regs = call["result"]["regions"]
    out = _region_arrays_06c(call)

    def arr(name):
        vals = []
        for r in regs:
            v = _opt(r, name)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=float)

    for name in ("value", "value_own", "phase_err_declared", "phase_err_roundoff", "node_error_signed",
                 "phase_err_less_node", "budget_err"):
        out[name] = arr(name)
    out["value_kind"] = np.array(
        [VALUE_KIND_CODE_06G.get(_opt(r, "value_kind"), -1) for r in regs], dtype=np.int8
    )
    return out


def _checked_leaves_06g(call):
    """prompt 06g: every region the driver made in the call with its trust check taken (delta1 set),
    returned or later bisected. Returns (per-leaf arrays for the pickle, counts for the checkpoint).
    trust_g is 06g's test (r < 1/4, or r < 1 with delta1 <= phase_err) and trust_parent 06h's (r < 1),
    each evaluated here on the leaf's recorded numbers; trusted_final is the region's flag as it
    ended (None, reset by the floor-limited exemption, as -1)."""
    import math

    made = call.get("made") or []
    returned_ids = {id(r) for r in call["result"]["regions"]}
    checked = [r for r in made if _opt(r, "delta1") is not None]
    n = len(checked)
    f = {k_: np.full(n, np.nan) for k_ in ("start", "end", "delta1", "delta2", "convergence_ratio", "phase_err",
                                          "phase_err_roundoff", "abserr", "declared_resolution", "value",
                                          "value_own", "node_error_signed", "budget_err", "total_err")}
    i8 = {k_: np.full(n, -1, dtype=np.int8) for k_ in ("type", "trusted_final", "value_kind")}
    depth = np.zeros(n, dtype=np.int16)
    b = {k_: np.zeros(n, dtype=bool) for k_ in ("returned", "phase_limited", "trust_g", "trust_parent")}
    classes_all, classes_ret = {}, {}
    n_b = n_b_ret = n_noise_trusted = n_fl = 0
    for j, r in enumerate(checked):
        for k_ in f:
            v = _opt(r, k_)
            f[k_][j] = np.nan if v is None else float(v)
        depth[j] = int(r.depth)
        i8["type"][j] = 0 if r.type == "Levin" else 1
        tf = _opt(r, "trusted")
        i8["trusted_final"][j] = -1 if tf is None else int(bool(tf))
        i8["value_kind"][j] = VALUE_KIND_CODE_06G.get(_opt(r, "value_kind"), -1)
        ret = id(r) in returned_ids
        b["returned"][j] = ret
        b["phase_limited"][j] = bool(r.phase_limited)
        n_fl += bool(r.phase_limited)
        rr, d1, phi = float(r.convergence_ratio), float(r.delta1), float(r.phase_err if r.phase_err is not None else 0.0)
        b["trust_g"][j] = bool(rr < 0.25 or (rr < 1.0 and d1 <= phi))
        b["trust_parent"][j] = bool(rr < 1.0)
        key = _r_class_06g(rr, d1, phi)
        classes_all[key] = classes_all.get(key, 0) + 1
        if ret:
            classes_ret[key] = classes_ret.get(key, 0) + 1
        if key == "1/4<=r<1|d1>phi":  # (b): untrusted under 06g, trusted under 06h's r < 1
            n_b += 1
            n_b_ret += ret
        if key == "1/4<=r<1|d1<=phi":
            n_noise_trusted += 1
    record = {
        "index": call["index"],
        "notify_label": call["notify_label"],
        "n_made": len(made),
        "depth": depth,
        **f,
        **i8,
        **b,
    }
    summary = {
        "n_made": len(made),
        "n_checked": n,
        "n_checked_returned": int(b["returned"].sum()),
        "n_checked_bisected": int(n - b["returned"].sum()),
        "n_checked_then_floor_limited": int(n_fl),
        "classes_all": dict(sorted(classes_all.items())),
        "classes_returned": dict(sorted(classes_ret.items())),
        "n_b_untrusted": int(n_b),
        "n_b_untrusted_returned": int(n_b_ret),
        "n_noise_clause_trusted": int(n_noise_trusted),
        "n_trust_g_differs_from_trusted_final": int(
            sum(1 for j in range(n) if i8["trusted_final"][j] != -1 and bool(i8["trusted_final"][j]) != bool(b["trust_g"][j]))
        ),
    }
    return record, summary


def _premise_summary_06g(call):
    """prompt 06g: the premise checks of the call (see the module docstring). Returns (per-check
    list for the pickle, counts for the checkpoint); (None, None) where the tree has no premise."""
    det = call.get("premise_detail")
    if det is None:
        return None, None
    n_scmb = sum(1 for d_ in det if d_["split_could_meet_budget"] is True)
    summary = {
        "n_checks": len(det),
        "n_fired": sum(1 for d_ in det if d_["result"]),
        "n_not_fired": sum(1 for d_ in det if not d_["result"]),
        "n_halving_failed": sum(1 for d_ in det if not d_["halving"]),
        "n_split_could_meet_budget": None if any(d_["split_could_meet_budget"] is None for d_ in det) else n_scmb,
        "n_halving_held_but_split_could_meet_budget": sum(
            1 for d_ in det if d_["halving"] and d_["split_could_meet_budget"] is True
        ),
    }
    return det, summary


def _summarise_call_06g(call):
    """prompt 06g: 06h's per-call summary (06c's), plus 06g's numbers (see the module docstring). An
    exception in 06g's additions is recorded under ``error_06g`` and leaves 06h's summary as it is."""
    out = _summarise_call_06c(call)
    try:
        out.update(_call_extras_06g(call))
    except Exception:
        out["error_06g"] = traceback.format_exc()[-2000:]
    out["route_06k"] = _json_safe_06k(call["result"].get("route_06k"))  # prompt 06k
    out["route_06l"] = _json_safe_06k(call["result"].get("route_06l"))  # prompt 06l
    # prompt 07b: the rate rules' two counts, as the result returns them (None where the module has none)
    out["num_edge_rule_refusals"] = _int(call["result"].get("num_edge_rule_refusals"))
    out["num_range_rule_refusals"] = _int(call["result"].get("num_range_rule_refusals"))
    # prompt 07c: the stop's three counts, as the result returns them (None where the module has none)
    out["num_chase_stops"] = _int(call["result"].get("num_chase_stops"))
    out["num_chase_stopped_leaves"] = _int(call["result"].get("num_chase_stopped_leaves"))
    out["num_chase_noise_bisections"] = _int(call["result"].get("num_chase_noise_bisections"))
    # prompt 07d: the fix's four counts, on every call, as the result returns them (None, absent, where the module has
    # none: the parent; never 0, which would read as untouched)
    out["num_cc_solves"] = _int(call["result"].get("num_cc_solves"))
    out["num_cc_gate_route_changes"] = _int(call["result"].get("num_cc_gate_route_changes"))
    out["num_cc_noise_set"] = _int(call["result"].get("num_cc_noise_set"))
    out["num_cc_resampled"] = _int(call["result"].get("num_cc_resampled"))
    # prompt 08: the fix's four counts, on every call, as the result returns them (None, absent, where the module has
    # none: the parent; never 0 or False, which would read as untouched), and X10's and X9's record (None if off)
    out["num_knot_checks"] = _int(call["result"].get("num_knot_checks"))
    out["num_knot_values"] = _int(call["result"].get("num_knot_values"))
    out["num_knot_solves"] = _int(call["result"].get("num_knot_solves"))
    ks_08 = call["result"].get("knots_supplied")
    out["knots_supplied"] = None if ks_08 is None else bool(ks_08)
    out["knots_08"] = call.get("knots_08")
    return out


def _json_safe_06k(x):
    """prompt 06k: a route's record with every float kept as a number, a non-finite one as a string."""
    if isinstance(x, dict):
        return {k: _json_safe_06k(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe_06k(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return repr(x)
    return x


def _call_extras_06g(call):
    import math

    out = {}
    res = call["result"]
    regs = res["regions"]
    for k in ("node_error_signed_sum", "node_error_abs_sum", "abserr_node_signed"):
        out[k] = fx(res.get(k))
    nl = res.get("node_limited")
    out["node_limited"] = None if nl is None else bool(nl)
    out["has_cc_leaf"] = bool(int(res["num_simple_regions"]) > 0)
    # the leaves' e' sum in ascending x, as _sum_leaves_ascending forms it (plain addition over the
    # returned regions, which are in ascending x); None where the tree's regions have no budget_err
    if regs and all(hasattr(r, "budget_err") for r in regs):
        e_sum = 0.0
        for r in regs:
            c_ = r.budget_err
            if c_ is not None:
                e_sum = e_sum + c_
        out["abserr_eprime_sum"] = fx(e_sum)
        ans = res.get("abserr_node_signed")
        out["abserr_reassembles"] = (
            None if ans is None else float(e_sum + float(ans)).hex() == float(res["abserr"]).hex()
        )
    else:
        out["abserr_eprime_sum"] = None
        out["abserr_reassembles"] = None
    if regs and all(hasattr(r, "value_kind") for r in regs):
        q_ = [r for r in regs if r.value_kind == "quarters"]
        out["values_06g"] = {
            "n_quarters": len(q_),
            "n_own": sum(1 for r in regs if r.value_kind == "own"),
            "sum_abs_q_minus_own": fx(math.fsum(abs(float(r.value) - float(r.value_own)) for r in q_)),
            "value_reassembles": float(sum_ascending_values(regs)).hex() == float(res["value"]).hex(),
        }
    else:
        out["values_06g"] = None
    out["premise_06g"] = call.get("premise_06g_summary")
    out["checked_06g"] = call.get("checked_06g_summary")
    return out


def sum_ascending_values(regs):
    """prompt 06g: the returned values summed in ascending x with plain addition, as the driver sums
    its value (_sum_leaves_ascending), from 0.0."""
    v = 0.0
    for r in regs:
        v = v + r.value
    return v


# prompt 06h: the parent's three_bessel_integrals, for 06e's analytic oracle as a counterfactual
PARENT_TBI_SHA = "2c325f56641666b45df483adb8c1202575721c42"
PARENT_TBI_PATH = "LiouvilleGreen/three_bessel_integrals.py"
PARENT_TBI_SHA256 = "862a18fef4752e7431ae8c2d592e2004c681601d42fe6c196e83dbe914e8c909"  # Gate H's P workers' file
_PARENT_TBI = []
_H_BPG = None


def _parent_tbi():
    """The parent's module, from git (read-only), SHA-256 checked, executed into a module object with
    no file that is registered nowhere (its imports resolve in this process's tree, where the
    modules it imports are unchanged by 06h). Loaded once per process."""
    if not _PARENT_TBI:
        import hashlib as _hl
        import subprocess as _sp
        import types as _types

        src = _sp.run(
            ["git", "--no-optional-locks", "-C", "/Users/ds283/Documents/Code/SecondaryGWKit", "show",
             f"{PARENT_TBI_SHA}:{PARENT_TBI_PATH}"],
            capture_output=True, check=True,
        ).stdout
        if _hl.sha256(src).hexdigest() != PARENT_TBI_SHA256:
            raise RuntimeError("the parent's three_bessel_integrals.py has another SHA-256")
        mod = _types.ModuleType("three_bessel_integrals_06e_parent")
        exec(compile(src, f"<{PARENT_TBI_SHA[:7]}:{PARENT_TBI_PATH}>", "exec"), mod.__dict__)
        _PARENT_TBI.append(mod)
    return _PARENT_TBI[0]


# prompt 07: the stationary-point guard's diagnostics (prompt 07 section 1.5, with section 10's Rule A key)
GUARD_RESULT_KEYS_07 = (
    "stationary_points",
    "stationary_windows",
    "unlocated_minima",
    "num_window_pieces",
    "num_guarded_regions",
    "num_guard_at_depth_max",
    "location_skipped_phases",
)
N_KEEP_07 = 8  # prompt 07: entries of a list kept in the checkpoint (all of them in the pickle)


def _jsonable_07(x):
    """prompt 07: a result entry, JSON-safe and exact: every float as fx (repr and hex)."""
    if isinstance(x, dict):
        return {str(k): _jsonable_07(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable_07(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return fx(float(x))
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, np.ndarray):
        return _jsonable_07(x.tolist())
    return repr(x)


def _plain_07(x):
    """prompt 07: a result entry with numpy scalars made Python scalars (floats kept as floats), for the pickle."""
    if isinstance(x, dict):
        return {k: _plain_07(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain_07(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return [_plain_07(v) for v in x.tolist()]
    return x


def _guard_record_07(call):
    """prompt 07: the call's section 1.5 result entries in full, for the pickle (None where the tree has none)."""
    res = call["result"]
    present = [k for k in GUARD_RESULT_KEYS_07 if k in res]
    try:
        entries = {k: _plain_07(res.get(k)) for k in GUARD_RESULT_KEYS_07}
    except Exception:  # never let the record stop the unit
        entries = {"error": traceback.format_exc()[-4000:]}
    return {"index": call["index"], "notify_label": call["notify_label"], "keys_present": present, **entries}


def _guard_summary_07(call):
    """prompt 07: the call's section 1.5 diagnostics for the checkpoint: counts, the first N_KEEP_07 located points,
    windows and unlocated minima (exact), Rule A's skipped phases, and the returned leaves' window and guard flags
    counted. At a tree without the keys (p), ``present`` is False and nothing else is recorded."""
    res = call["result"]
    regs = res["regions"]
    present = all(k in res for k in GUARD_RESULT_KEYS_07)
    out = {"present": present, "keys_present": [k for k in GUARD_RESULT_KEYS_07 if k in res]}
    if not present:
        return out
    pts = res["stationary_points"] or []
    wins = res["stationary_windows"] or []
    um = res["unlocated_minima"] or []
    sk = res["location_skipped_phases"] or []
    kinds = {}
    for p_ in pts:
        kinds[str(p_.get("kind"))] = kinds.get(str(p_.get("kind")), 0) + 1
    out["n_points"] = len(pts)
    out["n_points_by_kind"] = dict(sorted(kinds.items()))
    out["points"] = [_jsonable_07(p_) for p_ in pts[:N_KEEP_07]]
    out["n_windows"] = len(wins)
    out["windows"] = [
        _jsonable_07({k: v for k, v in w_.items() if k != "cuts"} | {"n_pieces": max(len(w_.get("cuts") or []) - 1, 0)})
        for w_ in wins[:N_KEEP_07]
    ]
    out["n_windows_stopped"] = sum(1 for w_ in wins if w_.get("stopped"))
    out["n_unlocated_minima"] = len(um)
    out["unlocated_minima"] = [_jsonable_07(m_) for m_ in um[:N_KEEP_07]]
    out["num_window_pieces"] = int(res["num_window_pieces"])
    out["num_guarded_regions"] = int(res["num_guarded_regions"])
    out["num_guard_at_depth_max"] = int(res["num_guard_at_depth_max"])
    out["location_skipped_phases"] = _jsonable_07(sk)
    dmax = call["kw"].get("depth_max", call["default_depth_max"])
    win = [bool(getattr(r, "window", False)) for r in regs]
    out["returned"] = {
        "n_window": int(sum(win)),
        "n_guarded": int(sum(1 for r in regs if getattr(r, "guarded", False))),
        "n_guard_at_depth_max": int(sum(1 for r in regs if getattr(r, "guard_at_depth_max", False))),
        "n_window_phase_limited": int(sum(1 for r, w_ in zip(regs, win) if w_ and r.phase_limited)),
        "n_window_at_depth_max": int(sum(1 for r, w_ in zip(regs, win) if w_ and dmax is not None and r.depth >= dmax)),
        "n_levin": int(sum(1 for r in regs if r.type == "Levin")),
    }
    out["locates"] = len(pts) > 0
    out["guards"] = int(res["num_guarded_regions"]) > 0 or int(res["num_guard_at_depth_max"]) > 0
    return out


def _region_arrays_07(call):
    """prompt 07: each returned leaf's window, guarded and guard_at_depth_max flags (1, 0; -1 where the tree's
    used_interval has no such attribute, as at p)."""
    regs = call["result"]["regions"]

    def flag(name):
        return np.array([-1 if not hasattr(r, name) else int(bool(getattr(r, name))) for r in regs], dtype=np.int8)

    return {"window_07": flag("window"), "guarded_07": flag("guarded"), "guard_at_depth_max_07": flag("guard_at_depth_max")}


def _scan_compact_07(entry):
    """prompt 07: a scan_07 entry for the checkpoint (the full scan is in the pickle)."""
    if "error" in entry:
        return {k: entry[k] for k in ("index", "kind", "error")}
    s = entry["scan"]
    listed = s["listed"]
    lev = [x for x in listed if x["branch"] == "Levin"]
    return {
        "index": entry["index"],
        "kind": entry["kind"],
        "reused_06a_scan": entry["reused_06a_scan"],
        "h": fx(s["h"]),
        "n_nonfinite": s["n_nonfinite"],
        "n_sign_changes": s["n_sign_changes"],
        "sign_change_x": [fx(x) for x in s["sign_change_x"][:64]],
        "min_over_max_abs_theta_deriv": s["min_over_max_abs_theta_deriv"],
        "n_regions": s["n_regions"],
        "n_regions_listed": s["n_regions_listed"],
        "n_regions_listed_grid": s["n_regions_listed_grid"],
        "n_regions_listed_ends": s["n_regions_listed_ends"],
        "n_listed_levin": len(lev),
        "n_listed_levin_grid": sum(1 for x in lev if x["how"] == "grid"),
        "n_listed_levin_ends": sum(1 for x in lev if x["how"] == "ends"),
        "listed": [
            {"region_index": x["region_index"], "how": x["how"], "branch": x["branch"], "depth": x["depth"],
             "start": fx(x["start"]), "end": fx(x["end"])}
            for x in listed[:32]
        ],
    }


# prompt 07c ------------------------------------------------------------------------------------

_C07C_FIELDS = ("seq", "start", "end", "depth", "type", "forced_direct", "window_index", "guarded", "trusted_before",
                "phase_limited_before", "r", "delta1", "delta2", "nu_B", "residual", "declared_resolution", "e_prime",
                "root", "value_kind_before")  # prompt 07c: one stopped leaf's record (the instrument's)


def _c07c_finish(st, result):
    """prompt 07c: one call's stopped leaves, completed from the call as returned (each stopped region's e' as returned,
    its share of the call's abserr, whether it is returned), and the checkpoint's summary. ``st`` is the instrument's
    state for the call: ``recs`` (one dict per stopped leaf, None where one could not be recorded), ``frame`` (the call's
    _adaptive_levin frame, or None if the pass-through was never called), ``fail`` (why the frame could not be found or
    the closure not replaced, or None)."""
    recs = st["recs"]
    regs = result.get("regions") or []
    ids = {id(r): j for j, r in enumerate(regs)}
    abserr = float(result.get("abserr"))
    full = []
    n_unrec = 0
    for e in recs:
        if e is None:
            n_unrec += 1
            continue
        reg = e.pop("_region")
        j = ids.get(id(reg))
        e["returned_index"] = j
        try:
            e["e_prime_returned"] = float(reg.budget_err)
        except Exception:
            e["e_prime_returned"] = None
        e["share"] = (e["e_prime_returned"] / abserr) if (e["e_prime_returned"] is not None and abserr > 0) else None
        full.append(e)
    frame_locals = {}
    if st["frame"] is not None:
        loc = st["frame"].f_locals
        frame_locals = {"n_stopped_roots": len(loc["chase_stopped"]),
                        "n_counted": int(sum(loc["chase_counts"].values())),
                        "n_rooted_leaves": len(loc["chase_root"])}
    ns, nl, nb = (result.get("num_chase_stops"), result.get("num_chase_stopped_leaves"),
                  result.get("num_chase_noise_bisections"))
    out = {"frame_found": st["frame"] is not None, "fail": st["fail"], "n_stopped": len(full), "n_unrecorded": n_unrec,
           **frame_locals}
    out["counts_equal_result"] = (
        ns is not None and nl is not None and nb is not None and st["fail"] is None and n_unrec == 0
        and len(full) == int(nl)
        and (frame_locals.get("n_stopped_roots", 0) == int(ns))
        and (frame_locals.get("n_counted", 0) == int(nb))
    )
    by_route, by_depth = {}, {}
    for e in full:
        rk = ("direct" if e["type"] != "Levin" else "Levin") + ("" if e["trusted_before"] is None else
                                                                 (":trusted" if e["trusted_before"] else ":untrusted"))
        by_route[rk] = by_route.get(rk, 0) + 1
        by_depth[str(e["depth"])] = by_depth.get(str(e["depth"]), 0) + 1
    out["by_route"] = by_route
    out["by_depth"] = by_depth
    out["n_not_returned"] = sum(1 for e in full if e["returned_index"] is None)
    out["share_sum"] = fx(sum(e["share"] for e in full if e["share"] is not None)) if full else None
    car = max((e for e in full if e["share"] is not None), key=lambda e: e["share"], default=None)
    out["carrier"] = None if car is None else {
        "seq": car["seq"], "start": fx(car["start"]), "end": fx(car["end"]), "depth": car["depth"], "type": car["type"],
        "forced_direct": car["forced_direct"], "window_index": car["window_index"], "trusted_before": car["trusted_before"],
        "r": fx(car["r"]), "delta1": fx(car["delta1"]), "delta2": fx(car["delta2"]), "nu_B": fx(car["nu_B"]),
        "residual": fx(car["residual"]), "declared_resolution": fx(car["declared_resolution"]),
        "e_prime_returned": fx(car["e_prime_returned"]), "share": fx(car["share"]), "root": car["root"]}
    return out, full


def _c07c_arrays(full):
    """prompt 07c: the pickle's record of one call's stopped leaves, one list per field (floats as floats)."""
    keys = _C07C_FIELDS + ("returned_index", "e_prime_returned", "share")
    return {k: [e.get(k) for e in full] for k in keys}


# prompt 07b ------------------------------------------------------------------------------------

_R07B_RULES = {"edge": 0, "range": 1, None: -1}  # prompt 07b: the rule's code in the pickle's arrays


def _r07b_summary(lst, result):
    """prompt 07b: the checkpoint's summary of one call's rate-rule evaluations (the instrument's records, each
    (lo, hi, depth, rule, q, refused, n_edge_ends) or None where it could not be recorded)."""
    out = {"n_evaluated": 0, "n_unrecorded": 0, "by_rule": {}, "refused_by_depth": {}, "n_depth_unknown": 0}
    qmax, qmin = {}, {}
    for e in lst:
        if e is None:
            out["n_unrecorded"] += 1
            continue
        _lo, _hi, dep, rule, q, refused, _ne = e
        out["n_evaluated"] += 1
        key = str(rule)
        b = out["by_rule"].setdefault(key, {"evaluated": 0, "refused": 0})
        b["evaluated"] += 1
        if dep < 0:
            out["n_depth_unknown"] += 1
        if refused:
            b["refused"] += 1
            out["refused_by_depth"][str(dep)] = out["refused_by_depth"].get(str(dep), 0) + 1
            qmax[key] = q if key not in qmax else max(qmax[key], q)
            qmin[key] = q if key not in qmin else min(qmin[key], q)
    out["q_max_refused"] = {k: fx(v) for k, v in qmax.items()}
    out["q_min_refused"] = {k: fx(v) for k, v in qmin.items()}
    re_ = result.get("num_edge_rule_refusals")
    rr_ = result.get("num_range_rule_refusals")
    out["counts_equal_result"] = (
        re_ is not None and rr_ is not None and out["n_unrecorded"] == 0
        and out["by_rule"].get("edge", {}).get("refused", 0) == int(re_)
        and out["by_rule"].get("range", {}).get("refused", 0) == int(rr_)
    )
    return out


def _r07b_arrays(lst):
    """prompt 07b: the pickle's record of one call's rate-rule evaluations, as arrays (unrecorded ones left out and
    counted)."""
    rec = [e for e in lst if e is not None]
    return {
        "lo": np.array([e[0] for e in rec], dtype=float),
        "hi": np.array([e[1] for e in rec], dtype=float),
        "depth": np.array([e[2] for e in rec], dtype=np.int64),
        "rule": np.array([_R07B_RULES.get(e[3], -2) for e in rec], dtype=np.int64),
        "q": np.array([e[4] for e in rec], dtype=float),
        "refused": np.array([e[5] for e in rec], dtype=bool),
        "n_edge_ends": np.array([e[6] for e in rec], dtype=np.int64),
        "n_unrecorded": int(sum(1 for e in lst if e is None)),
    }


# prompt 07a ------------------------------------------------------------------------------------
# section 6's diagnostics, route_07a (see the module docstring). Role codes from the caller's description, as
# _adaptive_levin's _solve names its solves; class names for the W1/W7 readings.
R07A_ROLES = ("Levin subregion", "stationary-point window piece", "guarded leaf at depth_max", "comparison half",
              "fallback half", "trust-check quarter", "other")
R07A_CLASSES = ("own", "quarter", "comparison_half", "fallback_half", "other")
R07A_N_KEEP = 64  # prompt 07a: changed solves kept in detail per call (every solve is in the pickle's arrays)
R07A_FLAG_BITS = ("forced", "made", "returned", "partition", "is_direct", "lu_used", "multi_build")


def _r07a_role(desc):
    """prompt 07a: a solve's role code from its caller's description."""
    if desc == "Levin subregion":
        return 0
    if desc == "stationary-point window piece":
        return 1
    if desc == "guarded leaf at depth_max":
        return 2
    if desc in ("Levin left-comparison region", "Levin right-comparison region"):
        return 3
    if desc in ("left half of fallback region", "right half of fallback region"):
        return 4
    if desc.startswith("trust check:"):
        return 5
    return 6


def _r07a_class(role, made):
    """prompt 07a: own (the span is a region the driver made) or the auxiliary role."""
    if made:
        return "own"
    return {5: "quarter", 3: "comparison_half", 4: "fallback_half"}.get(role, "other")


def _r07a_estimate_07(theta_prime_Cheb, grid):
    """prompt 07a: 07's estimate of the phase span, the parent's expression verbatim (dadd63a0's
    _Basis_SinCos.build_Levin_data: float(np.mean(np.fabs(theta_prime_Cheb)) * np.fabs(grid[0] - grid[-1])))."""
    return float(np.mean(np.fabs(theta_prime_Cheb)) * np.fabs(grid[0] - grid[-1]))


def _r07a_decision(ent, six, lu):
    """prompt 07a: 3 forced (no route decision); -1 no build recorded; 1 the C2 route differs at some build; 2 both on
    the Levin route and the LU choice differs at some build; 0 the same at every build."""
    if ent["forced"]:
        return 3
    if not ent["builds"]:
        return -1
    for est, V, _part, _th in ent["builds"]:
        cc_h, cc_7 = V < six, est < six
        if cc_h != cc_7:
            return 1
        if not cc_h and (V > lu) != (est > lu):
            return 2
    return 0


def _r07a_key(a, b):
    return (float(a).hex(), float(b).hex())


def _r07a_solve_detail(ent, dec, made, returned, ret_region):
    est, V, part, th = ent["builds"][0] if ent["builds"] else (float("nan"),) * 2 + (None, float("nan"))
    role = _r07a_role(ent["desc"])
    return {
        "a": fx(ent["a"]), "b": fx(ent["b"]), "desc": ent["desc"], "role": R07A_ROLES[role],
        "class": _r07a_class(role, made), "forced": ent["forced"], "made": made, "returned": returned,
        "depth": None if ret_region is None else int(ret_region.depth),
        "V": fx(V), "est_07": fx(est), "est_over_V": (est / V) if V else None, "partition": part,
        "decision": dec, "is_direct": ent.get("is_direct"), "lu_used": ent.get("lu_used"),
        "n_builds": len(ent["builds"]), "builds": [[fx(e_), fx(v_), p_, fx(t_)] for e_, v_, p_, t_ in ent["builds"]],
        "theta_end_max": fx(th),
    }


def _r07a_classify(entries, made, regions, six, lu):
    """prompt 07a: (the checkpoint's summary, the pickle's record) of one call's solves; see the module docstring."""
    made_k = {_r07a_key(r.start, r.end) for r in (made or [])}
    ret = {_r07a_key(r.start, r.end): r for r in regions}
    n = len(entries)
    A = np.full(n, np.nan)
    B = np.full(n, np.nan)
    Vs = np.full(n, np.nan)
    Es = np.full(n, np.nan)
    TH = np.full(n, np.nan)
    role = np.zeros(n, dtype=np.int8)
    dec = np.zeros(n, dtype=np.int8)
    flags = np.zeros(n, dtype=np.uint8)
    nb = np.zeros(n, dtype=np.int16)
    by_cls = {c_: {"route": 0, "lu": 0} for c_ in R07A_CLASSES}
    n_role = [0] * len(R07A_ROLES)
    part = {"nonforced": {c_: 0 for c_ in R07A_CLASSES}, "forced": 0}
    changed = []
    m6 = m20 = None
    th_nf = th_f = None
    idx_nf = {}
    for i, e in enumerate(entries):
        k = _r07a_key(e["a"], e["b"])
        is_made = k in made_k
        is_ret = k in ret
        r_ = _r07a_role(e["desc"])
        d_ = _r07a_decision(e, six, lu)
        cls = _r07a_class(r_, is_made)
        A[i], B[i] = e["a"], e["b"]
        role[i] = r_
        dec[i] = d_
        nb[i] = len(e["builds"])
        n_role[r_] += 1
        any_part = any(b_[2] for b_ in e["builds"])
        if e["builds"]:
            Es[i], Vs[i] = e["builds"][0][0], e["builds"][0][1]
            ths = [b_[3] for b_ in e["builds"] if b_[3] == b_[3]]
            TH[i] = max(ths) if ths else np.nan
        bits = (e["forced"], is_made, is_ret, any_part, bool(e.get("is_direct")), bool(e.get("lu_used")),
                len(e["builds"]) > 1)
        flags[i] = sum(1 << j for j, x in enumerate(bits) if x)
        if d_ == 1:
            by_cls[cls]["route"] += 1
        elif d_ == 2:
            by_cls[cls]["lu"] += 1
        if any_part:
            if e["forced"]:
                part["forced"] += 1
            else:
                part["nonforced"][cls] += 1
        if d_ in (1, 2) and len(changed) < R07A_N_KEEP:
            changed.append(_r07a_solve_detail(e, d_, is_made, is_ret, ret.get(k)))
        if TH[i] == TH[i]:
            if e["forced"]:
                th_f = TH[i] if th_f is None else max(th_f, TH[i])
            else:
                th_nf = TH[i] if th_nf is None else max(th_nf, TH[i])
        if d_ == 0:
            for est_, V_, _p, _t in e["builds"]:
                g6 = abs(V_ - six)
                if m6 is None or g6 < m6[0]:
                    m6 = (g6, V_, est_, e["a"], e["b"], cls, r_)
                if V_ >= six:
                    g20 = abs(V_ - lu)
                    if m20 is None or g20 < m20[0]:
                        m20 = (g20, V_, est_, e["a"], e["b"], cls, r_)
        if not e["forced"]:
            idx_nf.setdefault(k, []).append(i)
    # each non-forced Clenshaw-Curtis solve (is_direct) with a visited non-forced half that went to the Levin solve; and
    # the same on 07's estimate from the same nodes (the half's first build's estimate >= SIX_PI, the parent's < SIX_PI)
    cc_lh, cc_lh_07 = [], 0
    for i, e in enumerate(entries):
        if e["forced"] or not e["builds"]:
            continue
        a_, b_ = e["a"], e["b"]
        c_ = (b_ + a_) / 2.0
        halves = idx_nf.get(_r07a_key(a_, c_), []) + idx_nf.get(_r07a_key(c_, b_), [])
        if bool(e.get("is_direct")):
            for j in halves:
                if entries[j]["builds"] and not bool(entries[j].get("is_direct")):
                    cc_lh.append({"parent": [fx(a_), fx(b_)], "parent_V": fx(Vs[i]), "half": [fx(entries[j]["a"]), fx(entries[j]["b"])],
                                  "half_V": fx(Vs[j]), "half_desc": entries[j]["desc"]})
        if Es[i] < six:
            for j in halves:
                if entries[j]["builds"] and Es[j] >= six:
                    cc_lh_07 += 1
    n_route_own = by_cls["own"]["route"]
    n_lu_own = by_cls["own"]["lu"]
    n_route_aux = sum(by_cls[c_]["route"] for c_ in R07A_CLASSES if c_ != "own")
    n_lu_aux = sum(by_cls[c_]["lu"] for c_ in R07A_CLASSES if c_ != "own")

    def mrec(m):
        if m is None:
            return None
        return {"margin": fx(m[0]), "V": fx(m[1]), "est_07": fx(m[2]), "a": fx(m[3]), "b": fx(m[4]), "class": m[5],
                "role": R07A_ROLES[m[6]]}

    summary = {
        "n_solves": n,
        "n_by_role": dict(zip(R07A_ROLES, n_role)),
        "n_forced": int(sum(1 for e in entries if e["forced"])),
        "n_no_build": int(np.sum(dec == -1)),
        "differs_by_class": by_cls,
        "n_route_differs": int(np.sum(dec == 1)),
        "n_lu_differs": int(np.sum(dec == 2)),
        "n_route_differs_own": n_route_own, "n_lu_differs_own": n_lu_own,
        "n_route_differs_aux": n_route_aux, "n_lu_differs_aux": n_lu_aux,
        "own_differs": bool(n_route_own or n_lu_own),
        "aux_differs": bool(n_route_aux or n_lu_aux),
        "partition": part,
        "n_partition_nonforced": int(sum(part["nonforced"].values())),
        "n_cc_with_levin_half": len(cc_lh),
        "cc_with_levin_half": cc_lh[:16],
        "n_cc_with_levin_half_07est": cc_lh_07,
        "min_margin_6pi_same": mrec(m6),
        "min_margin_20pi_same_levin": mrec(m20),
        "theta_end_max_nonforced": fx(th_nf),
        "theta_end_max_forced": fx(th_f),
        "changed": changed,
        "n_changed_kept": len(changed),
    }
    record = {"a": A, "b": B, "V": Vs, "est_07": Es, "theta_end_max": TH, "role": role, "decision": dec,
              "flags": flags, "n_builds": nb, "flag_bits": R07A_FLAG_BITS, "roles": R07A_ROLES,
              "changed_all": [_r07a_solve_detail(e, int(dec[i]), bool(flags[i] & 2), bool(flags[i] & 4),
                                                 ret.get(_r07a_key(e["a"], e["b"])))
                              for i, e in enumerate(entries) if dec[i] in (1, 2)],
              "cc_with_levin_half": cc_lh}
    return summary, record


def _r07a_post_tally(entries, six, lu):
    """prompt 07a: the harness's own re-solves of one section (after the timed section), tallied as the call's are."""
    if entries is None:
        return None
    dec = [_r07a_decision(e, six, lu) for e in entries]
    return {
        "n_solves": len(entries),
        "n_route_differs": sum(1 for d_ in dec if d_ == 1),
        "n_lu_differs": sum(1 for d_ in dec if d_ == 2),
        "n_partition": sum(1 for e in entries if any(b_[2] for b_ in e["builds"])),
        "changed": [_r07a_solve_detail(e, d_, False, False, None) for e, d_ in zip(entries, dec) if d_ in (1, 2)][:16],
    }


_D_ATOL_SITE_TEXT = {  # prompt 08 Part D: the four lines of _adaptive_levin that form the call's request
    "request = max(atol, rtol * np.fabs(running_value))": "split",
    "running_request = max(atol, rtol * np.fabs(running_value))": "running",
    "check_request = max(atol, rtol * np.fabs(check_value))": "check",
    "requested_total = max(atol, rtol * np.fabs(val))": "final",
}


def _d_atol_sites(LQ):
    """prompt 08 Part D: {line number: site name} of the four lines in LQ's source; raises unless each is found once."""
    sites = {}
    for i, l in enumerate(Path(LQ.__file__).read_text().split("\n"), start=1):
        s = l.strip()
        if s in _D_ATOL_SITE_TEXT:
            sites[i] = _D_ATOL_SITE_TEXT[s]
    if sorted(sites.values()) != sorted(_D_ATOL_SITE_TEXT.values()):
        raise RuntimeError(f"prompt 08 Part D: the request's lines are not found once each: {sites}")
    return sites


def _knots_sha_08(hex_list):
    """prompt 08: Part A''s digest of a knot list (knots_pass_add.knots_sha): the JSON text of the hex list."""
    import hashlib

    return None if hex_list is None else hashlib.sha256(json.dumps(hex_list, separators=(",", ":")).encode()).hexdigest()


def _k08_finish(LQ, c, KA):
    """prompt 08: X10's record and X9's per-leaf records for call c (see the module docstring). Returns (summary for
    the checkpoint, region arrays for the pickle, per-check arrays for the pickle)."""
    import math

    res = c["result"]
    regs = res["regions"]
    xs = c["x_span"]
    lo, hi = min(xs), max(xs)
    kwk = c["kw"].get("knots", None)
    passed = None if kwk is None else [float(x) for x in kwk]
    # X10: the readers' list from the same call's integrand
    t0 = time.perf_counter()
    try:
        e_new, n_t, note, comps = KA.call_knots_add({"x_span": xs, "f": c["f"], "theta": c["theta"]}, lo, hi)
        reader = None if e_new is None else [float(e) for e in e_new if lo < e < hi]
        rerr = None
    except Exception:
        reader, n_t, note, comps = None, None, None, None
        rerr = traceback.format_exc()[-2000:]
    reader_s = time.perf_counter() - t0
    ph = None if passed is None else [x.hex() for x in passed]
    rh = None if reader is None else [x.hex() for x in reader]
    x10 = {"supplied": passed is not None, "n_passed": None if ph is None else len(ph), "sha256_passed": _knots_sha_08(ph),
           "n_reader": None if rh is None else len(rh), "sha256_reader": _knots_sha_08(rh),
           "equal": ph is not None and rh is not None and ph == rh,
           "reader_note": None if note is None else str(note)[:400], "reader_error": rerr, "n_tables": n_t,
           "components": None if comps is None else [
               [cc["component"], cc["how"], None if cc["knots"] is None else len(cc["knots"])] for cc in comps],
           "x_span_reversed": bool(xs[0] > xs[1]), "reader_s": reader_s}
    # X9: the knots inside every returned region, and each knot check, matched to the returned regions
    n = len(regs)
    inside = np.full(n, -1, dtype=np.int32)
    if passed is not None:
        ks = np.asarray(sorted(passed), dtype=float)
        for j, r in enumerate(regs):
            l_, h_ = min(r.start, r.end), max(r.start, r.end)
            inside[j] = int(np.searchsorted(ks, h_, side="left") - np.searchsorted(ks, l_, side="right"))
    m8 = np.full(n, -1, dtype=np.int32)
    K8, Q8, D8, T8 = (np.full(n, np.nan) for _ in range(4))
    recs = c.get("k08_raw") or []
    ret_ix = {id(r): j for j, r in enumerate(regs)}
    vmin = getattr(LQ, "_LEVIN_KNOT_VALUE_MIN_KNOTS", None)
    nc = len(recs)
    ch = {"seq": np.zeros(nc, dtype=np.int64), "depth": np.zeros(nc, dtype=np.int16), "a": np.full(nc, np.nan),
          "b": np.full(nc, np.nan), "m": np.zeros(nc, dtype=np.int32), "n_vals": np.zeros(nc, dtype=np.int32),
          "K": np.full(nc, np.nan), "Q": np.full(nc, np.nan), "D": np.full(nc, np.nan), "term": np.full(nc, np.nan),
          "returned": np.zeros(nc, dtype=bool), "returned_index": np.full(nc, -1, dtype=np.int32)}
    n_sol = n_val = n_ret = n_dup = n_decl_eq = n_val_eq = n_rev = n_m_bad = n_tile_bad = 0
    kinds = {}
    term_ret, decl_ret = [], []
    for i, rc in enumerate(recs):
        vals = rc["vals"]
        n_sol += len(vals)
        K = math.fsum(vals)
        if rc["a"] > rc["b"]:
            K = -K
            n_rev += 1
        T = float(np.fabs(K - rc["Q"]))
        D = max(rc["residual"], rc["delta1"]) / (1.0 - rc["ratio"])
        if vmin is not None and rc["m"] >= vmin:
            n_val += 1
        sp = rc["spans"]
        if len(sp) != rc["m"] + 1 or len(vals) != rc["m"] + 1:
            n_m_bad += 1
        l_, h_ = min(rc["a"], rc["b"]), max(rc["a"], rc["b"])
        if not (sp and sp[0][0] == l_ and sp[-1][1] == h_ and all(sp[k][1] == sp[k + 1][0] for k in range(len(sp) - 1))):
            n_tile_bad += 1
        ch["seq"][i], ch["depth"][i], ch["a"][i], ch["b"][i] = rc["seq"], rc["depth"], rc["a"], rc["b"]
        ch["m"][i], ch["n_vals"][i], ch["K"][i], ch["Q"][i], ch["D"][i], ch["term"][i] = (
            rc["m"], len(vals), K, float(rc["Q"]), float(D), T)
        j = ret_ix.get(id(rc["region"]))
        if j is None:
            continue
        ch["returned"][i], ch["returned_index"][i] = True, j
        n_ret += 1
        if m8[j] != -1:
            n_dup += 1
        m8[j], K8[j], Q8[j], D8[j], T8[j] = rc["m"], K, float(rc["Q"]), float(D), T
        r = regs[j]
        dec = r.declared_resolution
        n_decl_eq += dec is not None and float(D + T).hex() == float(dec).hex()
        kind = getattr(r, "value_kind", None)
        kinds[str(kind)] = kinds.get(str(kind), 0) + 1
        if kind == "knots":
            n_val_eq += float(r.value).hex() == float(K).hex()
        elif kind == "quarters":
            n_val_eq += float(r.value).hex() == float(rc["Q"]).hex()
        term_ret.append(T)
        decl_ret.append(float(D + T))
    n_tl = n_tl_unres = n_inside_bad = 0
    for j, r in enumerate(regs):
        if r.type == "Levin" and getattr(r, "trusted", None) is True and inside[j] >= 1:
            n_tl += 1
            n_tl_unres += bool(m8[j] == -1)
        if m8[j] != -1 and m8[j] != inside[j]:
            n_inside_bad += 1
    has_counts = "num_knot_checks" in res
    summary = {
        "x10": x10,
        "n_checks": nc, "n_solves": n_sol, "n_values": n_val, "n_unrecorded": c.get("k08_fail"),
        "counts_equal_result": (nc == res.get("num_knot_checks") and n_sol == res.get("num_knot_solves")
                                and n_val == res.get("num_knot_values")) if has_counts else None,
        "n_returned": n_ret, "n_not_returned": nc - n_ret, "n_returned_twice": n_dup,
        "n_decl_equal": n_decl_eq, "n_value_equal": n_val_eq, "returned_by_kind": kinds,
        "n_reversed": n_rev, "n_m_mismatch": n_m_bad, "n_spans_not_tiling": n_tile_bad,
        "n_returned_trusted_levin_over_knots": int(n_tl), "n_returned_trusted_levin_over_knots_unresolved": int(n_tl_unres),
        "n_inside_differs_from_m": int(n_inside_bad),
        "term_sum_returned": fx(math.fsum(term_ret)), "decl_sum_returned": fx(math.fsum(decl_ret)),
        "max_inside": int(inside.max()) if n else None,
    }
    regions = {"knots_inside_08": inside, "knot_m_08": m8, "knot_K_08": K8, "knot_Q_08": Q8, "knot_D_08": D8,
               "knot_term_08": T8}
    return summary, regions, ch


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    tree_name = spec["tree"]
    if spec.get("variant") is not None:  # prompt 06k: before anything imports AdaptiveLevin
        import variant_loader as _VL06k

        _VL06k.install(spec["variant"]["path"], spec["variant"]["sha256"], spec["variant"]["name"])
        if spec["variant"].get("qsi") is not None:  # prompt 08: the parent's QuadSourceIntegral.py, before ComputeTargets
            _VL06k.install_qsi(spec["variant"]["qsi"]["path"], spec["variant"]["qsi"]["sha256"], spec["variant"]["name"])
    worker_name = spec.get("name", tree_name)  # prompt 06a
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if spec.get("emit_fd") is not None:
        emit_handle = os.fdopen(int(spec["emit_fd"]), "w", buffering=1)
    else:
        emit_handle = open(spec["emit_file"], "a", buffering=1)

    def emit(kind, payload):
        emit_handle.write(json.dumps({"kind": kind, "worker": worker_name, **payload}) + "\n")
        emit_handle.flush()

    ev = tree_evidence(tree_name)
    script_hashes = {name: sha256(HERE / name) for name in SCRIPTS if (HERE / name).exists()}
    ev["scripts_sha256"] = script_hashes
    emit("hello", {"evidence": ev})
    print(f"# worker {worker_name} evidence " + json.dumps(ev), flush=True)
    if not (
        ev["all_in_tree"]
        and ev["head"] == ev["expected_sha"]
        and ev["status_short"].strip() == ""
        and sys.dont_write_bytecode
    ):
        emit("refused", {"why": "tree evidence does not hold", "evidence": ev})
        raise SystemExit(f"worker {worker_name}: tree evidence does not hold: {ev}")
    if ev.get("knots_add_sha256_08") != KNOTS_ADD_SHA256_08:  # prompt 08: X10's reader must be Part A''s
        emit("refused", {"why": "knots_add.py is not Part A''s", "evidence": ev})
        raise SystemExit(f"worker {worker_name}: knots_add.py has sha256 {ev.get('knots_add_sha256_08')}")

    from harness import QSI_MOD, close_pool, dump_record, open_readonly_pool, standin_ray
    from unittest import mock  # prompt 06h

    global _H_BPG  # prompt 06h
    _H_BPG = QSI_MOD.BesselPhaseGroup
    import rebuild as RB
    from rebuild import MAIN_PY_SHA256, CensusCache, build_context, rebuild_row  # prompt 06a
    from prov import STORE_DIR_BY_TREE

    # route (B), as in 06: h reads the certified scratch copy
    PRIMARY = RB.use_store_dir(STORE_DIR_BY_TREE[tree_name])
    emit("store", {"tree": tree_name, "primary": str(PRIMARY)})
    print(f"# worker {worker_name} reads {PRIMARY}", flush=True)

    import dispatch as DP
    import spscan as SP  # prompt 06a: the stationary-point scan
    import importlib as _il  # prompt 06b

    LQ = _il.import_module("AdaptiveLevin.levin_quadrature")  # prompt 06b
    inputs_path = out_dir / f"inputs_{worker_name}.pkl"  # prompt 06b: W2's inputs; prompt 06c: X1's
    inputs_handle = None

    # prompt 06c: the budget loop's one DEBUG record per call, captured by a filter on the module's
    # logger. The logger is opened to DEBUG so that the record is made; the filter lets through
    # only records at or above the level that reached the module's handlers before (its effective
    # level, WARNING with nothing configured), so what the module emits is unchanged.
    import logging as _logging

    class _BudgetRecordFilter(_logging.Filter):
        PREFIX = "adaptive_levin (%s): global budget |"

        def __init__(self, pass_level):
            super().__init__()
            self.pass_level = pass_level
            self.last = None
            self.n_seen = 0

        def filter(self, record):
            if record.levelno == _logging.DEBUG and isinstance(record.msg, str) and record.msg.startswith(self.PREFIX):
                self.last = tuple(record.args)
                self.n_seen += 1
            return record.levelno >= self.pass_level

    lq_logger = LQ._logger
    lq_pass_level = lq_logger.getEffectiveLevel()
    budget_filter = _BudgetRecordFilter(lq_pass_level)
    lq_logger.addFilter(budget_filter)
    lq_logger.setLevel(_logging.DEBUG)
    emit("levin_logging", {"logger": lq_logger.name, "pass_level": lq_pass_level,
                           "handlers": [type(h).__name__ for h in lq_logger.handlers],
                           "root_handlers": [type(h).__name__ for h in _logging.getLogger().handlers]})

    # prompt 06c: the solves by purpose, by a pass-through at the module attribute
    # _adaptive_levin_subregion, read from its caller's frame (installed for the timed section only)
    orig_subregion = LQ._adaptive_levin_subregion
    INSTR_08 = bool(spec.get("instrument_08", spec.get("instrument_07a", True)))  # prompt 08: X9's and X10's instrument
    LQ_FILE_08 = LQ.__file__  # prompt 08
    DEPTH_MAX_D = spec.get("depth_max_d")  # prompt 08 Part D: the cap (None: the module's default, as the census ran)
    if DEPTH_MAX_D is not None:  # prompt 08 Part D
        DEPTH_MAX_D = int(DEPTH_MAX_D)  # prompt 08 Part D
    INSTR_D_ATOL = bool(spec.get("instrument_d_atol", False))  # prompt 08 Part D: D-atol's instrument
    D_ATOL_SITES = _d_atol_sites(LQ) if INSTR_D_ATOL else {}  # prompt 08 Part D
    _builtin_max_d = builtins.max  # prompt 08 Part D

    def w_max_d(*a_, **k_):
        """prompt 08 Part D: the builtin max, its result returned unchanged; records at the request's four lines."""
        r_ = _builtin_max_d(*a_, **k_)
        t_ = holder.get("d_atol")
        if t_ is None or k_ or len(a_) != 2:
            return r_
        try:
            fr_ = sys._getframe(1)
            if fr_.f_code.co_filename != LQ_FILE_08:
                return r_
            site_ = D_ATOL_SITES.get(fr_.f_lineno)
            if site_ is None:
                return r_
            at_, x_ = a_
            s_ = t_[site_]
            s_["n"] += 1
            if at_ > x_:
                s_["n_atol_larger"] += 1
                loc_ = fr_.f_locals
                if site_ == "running":
                    e_, n_ = loc_["running_eprime"], loc_["running_node"]
                    tests_ = (("stop", e_ + n_), ("eprime", e_))
                elif site_ == "split":
                    e_, n_ = loc_["running_eprime"], loc_["running_node"]
                    tests_ = (("first", e_ + n_),)
                elif site_ == "check":
                    e_, n_ = loc_["check_eprime"], loc_["check_node"]
                    tests_ = (("eprime", e_), ("node", e_ + np.fabs(n_)))
                else:
                    tests_ = (("budget", loc_["abserr_total"]),)
                for nm_, q_ in tests_:
                    if (q_ <= r_) != (q_ <= x_):
                        s_["differs_" + nm_] = s_.get("differs_" + nm_, 0) + 1
        except Exception as e_x:  # never let the record change the computation
            t_["fail"] += 1
            t_["fail_first"] = t_.get("fail_first") or f"{type(e_x).__name__}: {e_x}"
        return r_
    import knots_add as KA_08  # prompt 08: X10's reader (Part A''s; checked at the hello)

    def _k08_begin(a_, kw_):
        """prompt 08: X9's instrument (see the module docstring). If this solve is one of a knot re-solve's interval
        solves within a recorded Levin call, the record it belongs to (opened at the check's first interval from
        _check_leaf's frame, read before the solve, never written), else None. Never raises."""
        lst8 = holder.get("k08")
        if lst8 is None:
            return None
        try:
            fr8 = sys._getframe(2)
            if fr8.f_code.co_name != "_check_leaf" or fr8.f_code.co_filename != LQ_FILE_08:
                return None
            loc8 = fr8.f_locals
            if len(loc8["interval_values"]) == 0:
                leaf8 = loc8["leaf"]
                lst8.append({"leaf": leaf8, "region": leaf8.region, "seq": int(leaf8.seq), "depth": int(leaf8.depth),
                             "a": loc8["a"], "b": loc8["b"], "m": int(loc8["num_leaf_knots"]),
                             "Q": loc8["quarters_sum"], "residual": loc8["residual"], "delta1": loc8["delta1"],
                             "ratio": loc8["ratio"], "spans": [], "vals": []})
            rec8 = lst8[-1]
            span8 = a_[0] if a_ else kw_.get("x_span")
            rec8["spans"].append((float(span8[0]), float(span8[1])))
            return rec8
        except Exception:  # never let the record change the computation
            holder["k08_fail"] = (holder.get("k08_fail") or 0) + 1
            return None

    def _k08_end(rec8, d8):
        """prompt 08: the interval's returned value, appended to its record (never raises)."""
        if rec8 is None:
            return
        try:
            rec8["vals"].append(d8["value"])
        except Exception:
            holder["k08_fail"] = (holder.get("k08_fail") or 0) + 1

    def w_subregion(*a_, **kw_):
        acc = holder.get("solve_acc")
        if acc is not None:
            try:
                fr = sys._getframe(1)
                if fr.f_code.co_name == "_solve":
                    key = str(fr.f_locals.get("description"))
                    if key in ("left half of fallback region", "right half of fallback region"):
                        key = f"fallback half, for {sys._getframe(3).f_code.co_name}"
                    elif key.startswith("trust check:"):
                        key = "trust check: a quarter"
                else:
                    key = f"<called from {fr.f_code.co_name}>"
            except Exception as e_:  # never let the count change the computation
                key = f"<unclassified: {type(e_).__name__}>"
            acc[key] = acc.get(key, 0) + 1
        k8_ = _k08_begin(a_, kw_)  # prompt 08: X9's instrument (None unless a knot interval solve)
        sols_ = holder.get("r07a")  # prompt 07a: section 6's diagnostics (see the module docstring)
        if sols_ is None:
            d8_ = orig_subregion(*a_, **kw_)  # prompt 08 (07d: returned at once)
            _k08_end(k8_, d8_)  # prompt 08
            return d8_  # prompt 08
        try:
            fr_ = sys._getframe(1)
            if holder.get("r07a_tag") is not None:  # the harness's own re-solves: their section
                desc_ = f"<harness re-solve: {holder['r07a_tag']}, from {fr_.f_code.co_name}>"
            elif fr_.f_code.co_name == "_solve":
                desc_ = str(fr_.f_locals.get("description"))
            else:
                desc_ = f"<called from {fr_.f_code.co_name}>"
            span_ = a_[0] if a_ else kw_.get("x_span")
            ent_ = {"a": float(span_[0]), "b": float(span_[1]), "desc": desc_,
                    "forced": bool(kw_.get("force_direct", False)), "builds": []}
        except Exception as e_:  # never let the record change the computation
            ent_ = {"a": float("nan"), "b": float("nan"), "desc": f"<unrecorded: {type(e_).__name__}>",
                    "forced": bool(kw_.get("force_direct", False)), "builds": []}
        holder["r07a_stack"].append(ent_)
        try:
            d_ = orig_subregion(*a_, **kw_)
        finally:
            holder["r07a_stack"].pop()
        try:
            ent_["is_direct"] = bool(d_.get("is_direct", False))
            ent_["lu_used"] = int((d_.get("metadata") or {}).get("direct_solve", 0) or 0)
        except Exception:
            pass
        sols_.append(ent_)
        _k08_end(k8_, d_)  # prompt 08
        return d_

    # prompt 07a: the pass-throughs at build_Levin_data (the class attribute) and _sample_vectorized (the module
    # attribute), installed with the others; each records on the solve being made (holder["r07a_stack"]) and returns
    # exactly what it is given
    INSTR_07A = bool(spec.get("instrument_07a", True))
    # prompt 07d: the gate's threshold, CC_GATE_PHASE_VARIATION (10 pi) where the module has it (07d's code, which removes
    # SIX_PI), SIX_PI (6 pi) where it has not (07c's code: the parent); 07c: float(LQ.SIX_PI)
    SIX_07A = float(LQ.CC_GATE_PHASE_VARIATION if hasattr(LQ, "CC_GATE_PHASE_VARIATION") else LQ.SIX_PI)  # prompt 07d
    LU_07A = float(LQ._LEVIN_DIRECT_SOLVE_PHASE_SPAN)
    BLD_CLASS_07A = LQ._Basis_SinCos
    orig_bld_07a = BLD_CLASS_07A.__dict__["build_Levin_data"]
    orig_sample_07a = LQ._sample_vectorized

    def w_sample_07a(*a_, **k_):
        r_ = orig_sample_07a(*a_, **k_)
        th_ = holder.get("r07a_theta")
        if th_ is not None:
            try:
                key_ = a_[3] if len(a_) > 3 else k_.get("key")
                if isinstance(key_, tuple) and key_ and key_[0] == "theta" and len(r_):
                    th_.append(max(abs(float(r_[0])), abs(float(r_[-1]))))
            except Exception:
                pass
        return r_

    def w_bld_07a(self, *a_, **k_):
        prev_ = holder.get("r07a_theta")
        th_ = []
        holder["r07a_theta"] = th_
        try:
            out_ = orig_bld_07a(self, *a_, **k_)
        finally:
            holder["r07a_theta"] = prev_
        st_ = holder.get("r07a_stack")
        if st_:
            try:
                grid_ = a_[0] if a_ else k_["grid"]
                tpc_ = out_[1]
                st_[-1]["builds"].append((_r07a_estimate_07(tpc_, grid_), float(out_[4]), bool(LQ._changes_sign(tpc_)),
                                          max(th_) if th_ else float("nan")))
            except Exception:
                st_[-1]["build_errors"] = st_[-1].get("build_errors", 0) + 1
        return out_

    def install_07a():
        if INSTR_07A:
            BLD_CLASS_07A.build_Levin_data = w_bld_07a
            LQ._sample_vectorized = w_sample_07a

    def restore_07a():
        BLD_CLASS_07A.build_Levin_data = orig_bld_07a
        LQ._sample_vectorized = orig_sample_07a

    # prompt 07b: the rate rules' instrument, a pass-through at the module attribute _leaf_rate_rule (looked up in the
    # module's globals by _check_leaf at call time); it records on the call being made (holder["r07b"]) and returns
    # exactly what the original returns
    orig_rate_07b = getattr(LQ, "_leaf_rate_rule", None)
    INSTR_07B = bool(spec.get("instrument_07b", INSTR_07A)) and orig_rate_07b is not None

    def w_rate_07b(*a_, **k_):
        r_ = orig_rate_07b(*a_, **k_)
        lst_ = holder.get("r07b")
        if lst_ is not None:
            try:
                span_ = a_[0] if a_ else k_["x_span"]
                ends_ = a_[3] if len(a_) > 3 else k_["window_edge_ends"]
                dep_ = -1
                try:
                    fr_ = sys._getframe(1)
                    if fr_.f_code.co_name == "_check_leaf":
                        dep_ = int(getattr(fr_.f_locals.get("leaf"), "depth", -1))
                except Exception:
                    dep_ = -1
                lst_.append((float(span_[0]), float(span_[1]), dep_, r_[1], float(r_[2]), bool(r_[0]), len(ends_)))
            except Exception:  # never let the record change the computation
                lst_.append(None)
        return r_

    def install_07b():
        if INSTR_07B:
            LQ._leaf_rate_rule = w_rate_07b

    def restore_07b():
        if orig_rate_07b is not None:
            LQ._leaf_rate_rule = orig_rate_07b

    # prompt 07c: the stop's instrument, a pass-through at the module attribute _chase_at_noise_level (looked up in the
    # module's globals at call time); on its first call within a recorded Levin call it replaces, in that call's
    # _adaptive_levin frame, the closure _stop_chase_leaf by a recording pass-through (see the module docstring). Both
    # return exactly what the originals return.
    orig_chase_07c = getattr(LQ, "_chase_at_noise_level", None)
    INSTR_07C = bool(spec.get("instrument_07c", INSTR_07A)) and orig_chase_07c is not None
    LQ_FILE_07C = LQ.__file__

    def _c07c_install_stop(st_):
        fr_ = sys._getframe(2)
        while fr_ is not None and not (fr_.f_code.co_name == "_adaptive_levin" and fr_.f_code.co_filename == LQ_FILE_07C):
            fr_ = fr_.f_back
        if fr_ is None:
            st_["fail"] = "no _adaptive_levin frame"
            return
        loc_ = fr_.f_locals
        orig_stop_ = loc_["_stop_chase_leaf"]
        croot_ = loc_["chase_root"]
        ccheck_ = loc_["chase_check"]
        recs_ = st_["recs"]

        def w_stop_07c(leaf):
            try:
                reg_ = leaf.region
                before_ = (bool(reg_._phase_limited), reg_._trusted, reg_._value_kind)
            except Exception:
                before_ = None
            r_ = orig_stop_(leaf)
            try:
                if before_ is None:
                    recs_.append(None)
                elif not before_[0] and reg_._phase_limited:  # the original's own test: it stopped this leaf
                    chk_ = ccheck_.get(leaf.seq)
                    recs_.append({
                        "seq": int(leaf.seq), "start": float(leaf.start), "end": float(leaf.end), "depth": int(leaf.depth),
                        "type": reg_.type, "forced_direct": bool(leaf.forced_direct),
                        "window_index": leaf.window_index, "guarded": bool(leaf.guarded),
                        "trusted_before": before_[1], "phase_limited_before": before_[0],
                        "r": None if reg_._convergence_ratio is None else float(reg_._convergence_ratio),
                        "delta1": None if reg_._delta1 is None else float(reg_._delta1),
                        "delta2": None if reg_._delta2 is None else float(reg_._delta2),
                        "nu_B": None if chk_ is None else float(chk_[2]),
                        "residual": float(reg_.abserr),
                        "declared_resolution": None if reg_._declared_resolution is None else float(reg_._declared_resolution),
                        "e_prime": float(reg_.budget_err), "root": croot_.get(leaf.seq),
                        "value_kind_before": before_[2], "_region": reg_,
                    })
            except Exception:  # never let the record change the computation
                recs_.append(None)
            return r_

        loc_["_stop_chase_leaf"] = w_stop_07c
        st_["frame"] = fr_

    def w_chase_07c(*a_, **k_):
        r_ = orig_chase_07c(*a_, **k_)
        st_ = holder.get("r07c")
        if st_ is not None and st_["frame"] is None and st_["fail"] is None:
            try:
                _c07c_install_stop(st_)
            except Exception:  # never let the record change the computation
                st_["fail"] = traceback.format_exc()[-2000:]
        return r_

    def install_07c():
        if INSTR_07C:
            LQ._chase_at_noise_level = w_chase_07c

    def restore_07c():
        if orig_chase_07c is not None:
            LQ._chase_at_noise_level = orig_chase_07c

    import contextlib as _ctx07a

    @_ctx07a.contextmanager
    def post_07a(c, section):
        """prompt 07a: the harness's own re-solves of one section for call c (or the unit), recorded and tallied."""
        if not INSTR_07A:
            yield
            return
        lst_ = []
        holder.update(r07a=lst_, r07a_stack=[], r07a_tag=section)
        LQ._adaptive_levin_subregion = w_subregion
        install_07a()
        try:
            yield
        finally:
            LQ._adaptive_levin_subregion = orig_subregion
            restore_07a()
            holder.update(r07a=None, r07a_stack=[], r07a_tag=None)
            c.setdefault("route_07a_post", {})[section] = _r07a_post_tally(lst_, SIX_07A, LU_07A)

    # prompt 06a: one pickle per worker, a stream of one record per unit, appended and flushed as
    # each unit ends (its offset, length and sha256 go in the unit's checkpoint record)
    pkl_path = out_dir / f"regions_{worker_name}.pkl"
    pkl_handle = open(pkl_path, "ab")

    orig_levin = QSI_MOD.adaptive_levin_sincos
    orig_eval = QSI_MOD.evaluate_QuadSource_integral
    holder = {"calls": None, "disp": None, "deadline": None, "premise_log": None, "solve_acc": None,  # prompt 06c
              "analytic_args": None,  # prompt 06h
              "premise_detail": None, "made": None,  # prompt 06g
              "r07a": None, "r07a_stack": [], "r07a_tag": None, "r07a_theta": None,  # prompt 07a
              "r07b": None,  # prompt 07b
              "r07c": None,  # prompt 07c
              "k08": None, "k08_fail": 0}  # prompt 08
    # prompt 06h: analytic_integral's arguments, kept by a pass-through (timed section only)
    orig_analytic = QSI_MOD.analytic_integral

    def w_analytic(*a_, **kw_):
        acc = holder.get("analytic_args")
        if acc is not None:
            acc.append((a_, kw_))
        return orig_analytic(*a_, **kw_)
    # prompt 09: the atol / rtol variant and the numeric_quad full_output recorder (docstring, first paragraph)
    import Quadrature.simple_quadrature as SQ_09  # prompt 09
    ATOL_V_09 = spec.get("atol_variant_09")  # prompt 09: None, "b" or "c"
    if ATOL_V_09 not in (None, "b", "c"):  # prompt 09
        raise SystemExit(f"atol_variant_09 {ATOL_V_09!r}")  # prompt 09
    orig_pg_09 = QSI_MOD.phase_group_Levin_integral  # prompt 09
    orig_nq_09 = QSI_MOD.numeric_quad_integral  # prompt 09
    orig_quad_09 = SQ_09.quad  # prompt 09
    sig_pg_09 = inspect.signature(orig_pg_09)  # prompt 09
    sig_nq_09 = inspect.signature(orig_nq_09)  # prompt 09

    def _call_09(kind, sig, orig, a_, kw_):  # prompt 09
        ba = sig.bind(*a_, **kw_)
        s_ = 1.0 + QSI_MOD.get_z(ba.arguments["z_response"])
        at0, rt0 = ba.arguments["atol"], ba.arguments["rtol"]
        if ATOL_V_09 == "b":
            ba.arguments["atol"] = at0 / s_
        elif ATOL_V_09 == "c" and kind == "group":
            ba.arguments["atol"] = sys.float_info.min
        if holder.get("rtol_div_09") is not None:
            ba.arguments["rtol"] = rt0 / holder["rtol_div_09"]
        rec_ = {"kind": kind, "max_z": fx(ba.arguments["max_z"]), "min_z": fx(ba.arguments["min_z"]), "s": fx(s_),
                "atol_in": fx(at0), "rtol_in": fx(rt0), "atol": fx(ba.arguments["atol"]), "rtol": fx(ba.arguments["rtol"])}
        acc_ = holder.get("v09")
        if acc_ is not None:
            acc_["calls"].append(rec_)
        prev_ = holder.get("v09_in_nq")
        holder["v09_in_nq"] = kind == "numeric_quad"
        try:
            out_ = orig(*ba.args, **ba.kwargs)
        finally:
            holder["v09_in_nq"] = prev_
        rec_["value"] = fx(out_["value"])
        rec_["abserr"] = fx(out_["abserr"])
        if kind == "group":
            rec_["converged"] = out_.get("converged")
        return out_

    def w_pg_09(*a_, **kw_):  # prompt 09
        return _call_09("group", sig_pg_09, orig_pg_09, a_, kw_)

    def w_nq_09(*a_, **kw_):  # prompt 09
        return _call_09("numeric_quad", sig_nq_09, orig_nq_09, a_, kw_)

    def w_quad_09(*a_, **kw_):  # prompt 09: scipy's quad with full_output=1, its (value, abserr) returned
        kw2_ = dict(kw_)
        kw2_["full_output"] = 1
        out_ = orig_quad_09(*a_, **kw2_)
        acc_ = holder.get("v09")
        if acc_ is not None:
            info_ = out_[2] if len(out_) > 2 and isinstance(out_[2], dict) else {}
            msg_ = out_[3] if len(out_) > 3 else None
            acc_["quad"].append({"numeric_quad": bool(holder.get("v09_in_nq")), "value": fx(out_[0]),
                                 "abserr": fx(out_[1]), "neval": info_.get("neval"), "last": info_.get("last"),
                                 "limit": kw_.get("limit"), "epsabs": fx(kw_.get("epsabs")), "epsrel": fx(kw_.get("epsrel")),
                                 "message": None if msg_ is None else str(msg_)[:200]})
        return out_[0], out_[1]
    # prompt 06b: the code's premise check, counted per call by a pass-through (b only)
    orig_premise = getattr(LQ, "_roundoff_exit_premise_holds", None)
    # prompt 06g: the signatures the pass-through is written for: 06h's (p) and 06g's (g)
    _PREMISE_PARAMS = (
        ["phase_err", "phase_err_L", "phase_err_R"],
        ["phase_err", "phase_err_L", "phase_err_R", "split_could_meet_budget"],
    )
    if orig_premise is not None and list(inspect.signature(orig_premise).parameters) not in _PREMISE_PARAMS:
        emit("refused", {"why": "_roundoff_exit_premise_holds has a signature the pass-through does not forward",
                         "signature": str(inspect.signature(orig_premise))})
        raise SystemExit(f"worker {worker_name}: unexpected premise signature {inspect.signature(orig_premise)}")

    def w_premise(phase_err, phase_err_L, phase_err_R, **kw_):  # prompt 06g: keywords passed through
        r_ = orig_premise(phase_err, phase_err_L, phase_err_R, **kw_)
        log_ = holder["premise_log"]
        if log_ is not None:
            log_.append(bool(r_))
            det_ = holder.get("premise_detail")  # prompt 06g: each check's detail
            if det_ is not None:
                try:  # never let the record change the computation
                    halving = bool(orig_premise(phase_err, phase_err_L, phase_err_R))
                except Exception:
                    halving = None
                scmb = kw_.get("split_could_meet_budget") if "split_could_meet_budget" in kw_ else None
                det_.append({
                    "result": bool(r_),
                    "split_could_meet_budget": None if scmb is None else bool(scmb),
                    "halving": halving,
                    "phase_err": float(phase_err).hex(),
                    "phase_err_L": float(phase_err_L).hex(),
                    "phase_err_R": float(phase_err_R).hex(),
                })
        return r_

    # prompt 06g: every region the driver makes in a call, by a pass-through at used_interval.__init__
    # (the class attribute; installed for the timed section only, like the premise counter)
    UI_CLASS = LQ.used_interval
    orig_ui_init = UI_CLASS.__dict__["__init__"]

    def w_ui_init(self, *a_, **k_):
        orig_ui_init(self, *a_, **k_)
        acc_ = holder.get("made")
        if acc_ is not None:
            acc_.append(self)

    def install_premise():
        if orig_premise is not None:
            LQ._roundoff_exit_premise_holds = w_premise
        LQ._adaptive_levin_subregion = w_subregion  # prompt 06c
        QSI_MOD.analytic_integral = w_analytic  # prompt 06h
        UI_CLASS.__init__ = w_ui_init  # prompt 06g
        install_07a()  # prompt 07a
        install_07b()  # prompt 07b
        install_07c()  # prompt 07c

    def restore_premise():
        if orig_premise is not None:
            LQ._roundoff_exit_premise_holds = orig_premise
        LQ._adaptive_levin_subregion = orig_subregion  # prompt 06c
        QSI_MOD.analytic_integral = orig_analytic  # prompt 06h
        UI_CLASS.__init__ = orig_ui_init  # prompt 06g
        restore_07a()  # prompt 07a
        restore_07b()  # prompt 07b
        restore_07c()  # prompt 07c

    def w_levin(*a, **kw):
        plog = []  # prompt 06b
        holder["premise_log"] = plog
        sacc = {}  # prompt 06c
        holder["solve_acc"] = sacc
        pdet = []  # prompt 06g
        holder["premise_detail"] = pdet
        made = []  # prompt 06g
        holder["made"] = made
        r07a = [] if INSTR_07A else None  # prompt 07a: this call's solves
        holder.update(r07a=r07a, r07a_stack=[], r07a_tag=None)
        r07b = [] if INSTR_07B else None  # prompt 07b: this call's rate-rule evaluations
        holder["r07b"] = r07b
        r07c = {"recs": [], "frame": None, "fail": None} if INSTR_07C else None  # prompt 07c: this call's stops
        holder["r07c"] = r07c
        k08 = [] if INSTR_08 else None  # prompt 08: this call's knot re-solves (X9's instrument)
        holder["k08"] = k08
        holder["k08_fail"] = 0  # prompt 08
        budget_filter.last = None
        if DEPTH_MAX_D is not None:  # prompt 08 Part D: the cap, passed to the call (and recorded in its kw)
            kw = dict(kw)  # prompt 08 Part D
            kw["depth_max"] = DEPTH_MAX_D  # prompt 08 Part D
        d_atol_ = None  # prompt 08 Part D
        if INSTR_D_ATOL:  # prompt 08 Part D
            d_atol_ = {nm_: {"n": 0, "n_atol_larger": 0} for nm_ in _D_ATOL_SITE_TEXT.values()}  # prompt 08 Part D
            d_atol_["fail"] = 0  # prompt 08 Part D
            holder["d_atol"] = d_atol_  # prompt 08 Part D
            LQ.max = w_max_d  # prompt 08 Part D: found before the builtin by the module's own global lookups
        try:
            result = orig_levin(*a, **kw)
        finally:
            if INSTR_D_ATOL:  # prompt 08 Part D
                holder["d_atol"] = None  # prompt 08 Part D
                del LQ.max  # prompt 08 Part D
            holder["premise_log"] = None
            holder["solve_acc"] = None  # prompt 06c
            holder["premise_detail"] = None  # prompt 06g
            holder["made"] = None  # prompt 06g
            holder.update(r07a=None, r07a_stack=[])  # prompt 07a
            holder["r07b"] = None  # prompt 07b
            holder["r07c"] = None  # prompt 07c
            holder["k08"] = None  # prompt 08
        budget_args = budget_filter.last  # prompt 06c
        budget_filter.last = None
        calls = holder["calls"]
        if calls is not None:
            x_span = a[0] if len(a) > 0 else kw.get("x_span")
            theta = a[2] if len(a) > 2 else kw.get("theta")  # prompt 06a: kept for the scan
            f_ = a[1] if len(a) > 1 else kw.get("f")  # prompt 06b: kept for W3 and W2's inputs
            calls.append(
                {
                    "index": len(calls),
                    "notify_label": kw.get("notify_label"),
                    "parsed": parse_label(kw.get("notify_label")),
                    "x_span": tuple(x_span),
                    "atol": kw.get("atol"),
                    "rtol": kw.get("rtol"),
                    "result": result,
                    "theta_deriv": None if theta is None else theta.get("theta_deriv"),
                    "theta": theta,  # prompt 06b
                    "f": f_,  # prompt 06b
                    "kw": {k_: v_ for k_, v_ in kw.items() if k_ not in ("x_span", "f", "theta")},
                    "premise_log": plog if orig_premise is not None else None,  # prompt 06b
                    "budget": _budget_record(budget_args),  # prompt 06c
                    "solves": dict(sacc),  # prompt 06c
                    "default_depth_max": getattr(LQ, "DEFAULT_LEVIN_MAX_DEPTH", None),  # prompt 06c
                    "premise_detail": pdet if orig_premise is not None else None,  # prompt 06g
                    "made": made,  # prompt 06g
                    "k08_raw": k08,  # prompt 08: finished after the timed section
                    "k08_fail": holder.get("k08_fail"),  # prompt 08
                    "d_atol": d_atol_,  # prompt 08 Part D
                }
            )
            # prompt 07a: the call's solves classed (see the module docstring), never raising
            if r07a is not None:
                try:
                    calls[-1]["route_07a"], calls[-1]["route_07a_full"] = _r07a_classify(
                        r07a, made, result["regions"], SIX_07A, LU_07A)
                except Exception:
                    calls[-1]["route_07a"] = {"error": traceback.format_exc()[-4000:]}
                    calls[-1]["route_07a_full"] = None
            else:
                calls[-1]["route_07a"] = None
                calls[-1]["route_07a_full"] = None
            del r07a
            # prompt 07b: the call's rate-rule evaluations, summarised and as arrays, never raising
            if r07b is not None:
                try:
                    calls[-1]["rate_rule_07b"] = _r07b_summary(r07b, result)
                    calls[-1]["rate_rule_07b_full"] = _r07b_arrays(r07b)
                except Exception:
                    calls[-1]["rate_rule_07b"] = {"error": traceback.format_exc()[-4000:]}
                    calls[-1]["rate_rule_07b_full"] = None
            else:
                calls[-1]["rate_rule_07b"] = None
                calls[-1]["rate_rule_07b_full"] = None
            # prompt 07c: the call's stopped leaves, summarised and per leaf, never raising
            if r07c is not None:
                try:
                    calls[-1]["chase_07c"], full_07c = _c07c_finish(r07c, result)
                    calls[-1]["chase_07c_full"] = _c07c_arrays(full_07c)
                except Exception:
                    calls[-1]["chase_07c"] = {"error": traceback.format_exc()[-4000:]}
                    calls[-1]["chase_07c_full"] = None
            else:
                calls[-1]["chase_07c"] = None
                calls[-1]["chase_07c_full"] = None
        if r07c is not None:
            r07c["frame"] = None  # prompt 07c: release the call's frame
            r07c["recs"] = None
        return result

    def w_eval(*a, **kw):
        with DP.install(deadline=holder["deadline"], stop_exc=OverBudget) as disp:
            holder["disp"] = disp
            return orig_eval(*a, **kw)

    cache = CensusCache(STORE_DIR_BY_TREE[tree_name], warn_counter_factory=_WarnCounter)

    try:
        with standin_ray() as cluster:
            pool, printed = open_readonly_pool(PRIMARY, cluster)
            print(printed.strip(), flush=True)
            try:
                t_ctx = time.perf_counter()
                ctx = build_context(pool, log=lambda s: print(s, flush=True))
                rtol8 = ray.get(pool.object_get("tolerance", tol=1e-8))
                if not (rtol8.available and rtol8.tol == 1e-8):
                    raise RuntimeError(f"tolerance 1e-8 not available: {rtol8}")
                rtol_obj = {"1e-7": None, "1e-8": rtol8}
                emit(
                    "context",
                    {
                        "tree": tree_name,
                        "seconds": time.perf_counter() - t_ctx,
                        "checks": ctx["checks"],
                        "rtol_1e-7": [ctx["quad_rtol"].store_id, repr(ctx["quad_rtol"].tol)],
                        "rtol_1e-8": [rtol8.store_id, repr(rtol8.tol)],
                        "main_py_sha256": MAIN_PY_SHA256,
                    },
                )
                for u in spec["units"]:
                    uid = u["uid"]
                    if u["tree"] != tree_name:
                        raise RuntimeError(f"unit {uid} is not for tree {tree_name}")
                    print(f"\n== unit {uid} ({u['row']}: shard {u['shard']}, serial {u['serial']})", flush=True)
                    status = "done"
                    err = None
                    result = None
                    calls = []
                    analytic_args = []  # prompt 06h
                    wall = None
                    rb = None
                    holder.update(disp=None)
                    warn = _WarnCounter(sys.stdout)
                    sys.stdout = warn
                    n_events_before = len(cache.events)
                    try:
                        t_rb = time.perf_counter()
                        rb = rebuild_row(
                            ctx,
                            pool,
                            u["shard"],
                            u["serial"],
                            log=lambda s: print(s, flush=True),
                            rtol=rtol_obj[u["rtol"]],
                            cache=cache,  # prompt 06a
                        )
                        rebuild_s = time.perf_counter() - t_rb
                        holder.update(calls=calls, analytic_args=analytic_args)  # prompt 06h: analytic_args
                        holder.update(v09={"calls": [], "quad": []}, rtol_div_09=u.get("rtol_div_09"), v09_in_nq=False)  # prompt 09
                        QSI_MOD.phase_group_Levin_integral = w_pg_09  # prompt 09
                        QSI_MOD.numeric_quad_integral = w_nq_09  # prompt 09
                        SQ_09.quad = w_quad_09  # prompt 09
                        QSI_MOD.adaptive_levin_sincos = w_levin
                        QSI_MOD.evaluate_QuadSource_integral = w_eval
                        install_premise()  # prompt 06b
                        t0 = time.perf_counter()
                        budget = u.get("budget")
                        holder["deadline"] = None if budget is None else t0 + budget
                        try:
                            ref = rb["work"].compute(payload=rb["compute_payload"])
                            result = ray.get(ref)
                        except OverBudget:
                            status = "over budget"
                            result = None
                        finally:
                            wall = time.perf_counter() - t0
                            holder.update(calls=None, deadline=None, analytic_args=None)  # prompt 06h: analytic_args
                            QSI_MOD.adaptive_levin_sincos = orig_levin
                            QSI_MOD.evaluate_QuadSource_integral = orig_eval
                            QSI_MOD.phase_group_Levin_integral = orig_pg_09  # prompt 09
                            QSI_MOD.numeric_quad_integral = orig_nq_09  # prompt 09
                            SQ_09.quad = orig_quad_09  # prompt 09
                            restore_premise()  # prompt 06b
                    except Exception:
                        status = "error"
                        err = traceback.format_exc()
                        print(err, flush=True)
                        rebuild_s = None
                    finally:
                        QSI_MOD.adaptive_levin_sincos = orig_levin
                        QSI_MOD.evaluate_QuadSource_integral = orig_eval
                        QSI_MOD.phase_group_Levin_integral = orig_pg_09  # prompt 09
                        QSI_MOD.numeric_quad_integral = orig_nq_09  # prompt 09
                        SQ_09.quad = orig_quad_09  # prompt 09
                        restore_premise()  # prompt 06b
                        sys.stdout = warn._stream
                    assert QSI_MOD.adaptive_levin_sincos is orig_levin
                    assert QSI_MOD.evaluate_QuadSource_integral is orig_eval
                    assert QSI_MOD.phase_group_Levin_integral is orig_pg_09 and QSI_MOD.numeric_quad_integral is orig_nq_09  # prompt 09
                    assert SQ_09.quad is orig_quad_09  # prompt 09
                    assert orig_premise is None or LQ._roundoff_exit_premise_holds is orig_premise
                    assert LQ._adaptive_levin_subregion is orig_subregion  # prompt 06c
                    assert QSI_MOD.analytic_integral is orig_analytic  # prompt 06h
                    assert UI_CLASS.__dict__["__init__"] is orig_ui_init  # prompt 06g
                    assert BLD_CLASS_07A.__dict__["build_Levin_data"] is orig_bld_07a  # prompt 07a
                    assert LQ._sample_vectorized is orig_sample_07a  # prompt 07a
                    assert orig_rate_07b is None or LQ._leaf_rate_rule is orig_rate_07b  # prompt 07b
                    assert orig_chase_07c is None or LQ._chase_at_noise_level is orig_chase_07c  # prompt 07c
                    assert DP.PrimitivePhase.__dict__["theta_mod_2pi"] is DP.ORIG_THETA_MOD_2PI
                    disp = holder["disp"]
                    group_calls = [
                        c for c in calls if (c["parsed"] or {}).get("kind") == "group"
                    ]
                    # prompt 06a: what the cache built while this unit ran, emitted once each
                    events = cache.events[n_events_before:]
                    for e in events:
                        emit("event", {"unit": uid, "event": e})
                    # prompt 06g: each call's premise checks and checked leaves (after the timed section)
                    t_6g = time.perf_counter()
                    prem_06g, checked_06g = {}, {}
                    for c in calls:
                        try:
                            det_, sm_ = _premise_summary_06g(c)
                        except Exception:
                            det_, sm_ = None, {"error": traceback.format_exc()[-2000:]}
                        c["premise_06g_summary"] = sm_
                        prem_06g[c["index"]] = det_
                        try:
                            rec_, sm2_ = _checked_leaves_06g(c)
                        except Exception:
                            rec_, sm2_ = None, {"error": traceback.format_exc()[-2000:]}
                        c["checked_06g_summary"] = sm2_
                        checked_06g[c["index"]] = rec_
                        c["made"] = None
                    checked_06g_s = time.perf_counter() - t_6g
                    # prompt 08: X10 and X9's records, per call, after the timed section (never raising)
                    t_08 = time.perf_counter()
                    for c in calls:
                        if INSTR_08:
                            try:
                                c["knots_08"], c["knots_08_regions"], c["knots_08_checks"] = _k08_finish(LQ, c, KA_08)
                            except Exception:
                                c["knots_08"] = {"error": traceback.format_exc()[-4000:]}
                                c["knots_08_regions"], c["knots_08_checks"] = None, None
                        else:
                            c["knots_08"] = c["knots_08_regions"] = c["knots_08_checks"] = None
                        c["k08_raw"] = None
                    knots_08_s = time.perf_counter() - t_08
                    head_now, status_now = tree_state(TREES[tree_name][0])
                    data = {
                        "unit": uid,
                        "tree": tree_name,
                        "rtol": u["rtol"],
                        "row": u["row"],
                        "names05": u.get("names05"),
                        "shard": u["shard"],
                        "serial": u["serial"],
                        "k_key": u.get("k_key"),
                        "status": status,
                        "error": err,
                        "wall_s": wall,
                        "rebuild_s": rebuild_s,
                        "budget_s": u.get("budget"),
                        "dispatcher_counts": None if disp is None else dict(disp.counts),
                        "dispatcher_flags": None if disp is None else dict(disp.flags),
                        "tree_head": head_now,
                        "tree_status_short": status_now,
                        "scripts_sha256": script_hashes,
                        "rows_sha256": spec.get("rows_sha256"),
                        "w2_capture_sha256": spec.get("w2_capture_sha256"),  # prompt 06b
                        "worker": worker_name,
                        "worker_pid": os.getpid(),
                        "calls": [_summarise_call_06g(c) for c in group_calls],  # prompt 06c; prompt 06g
                        # prompt 06b: the other Levin calls (the analytic blocks), as the group calls
                        "other_calls": [
                            _summarise_call_06g(c) for c in calls if id(c) not in {id(g) for g in group_calls}  # prompt 06c; prompt 06g
                        ],
                        "n_calls_total": len(calls),
                        "checked_06g_s": checked_06g_s,  # prompt 06g
                        "knots_08_s": knots_08_s,  # prompt 08
                        "cache_built": [
                            {k_: v for k_, v in e.items() if k_ in ("kind", "k_serial", "z_response_serial", "mode_serial", "q_serial", "r_serial")}
                            for e in events
                        ],
                    }
                    if rb is not None:
                        data["qs_check"] = {
                            k_: v for k_, v in rb["qs_check"].items()
                            if k_ in ("stored_serial", "keyed_as_stored", "n_stored", "n_recomputed",
                                      "n_common_differing_columns", "added_is_B1s", "L0a_holds")
                        }
                        data["stored"] = summarise_stored(rb["stored"])
                        data["rebuild_checks_all_hold"] = all(c[1] for c in rb["checks"])
                        data["GkPolicy"] = rb["GkPolicy_summary"]
                    data["policy_warnings"] = {"count": warn.count, "first": warn.lines}
                    data["d_08D"] = {"depth_max_d": DEPTH_MAX_D, "instrument_d_atol": INSTR_D_ATOL,  # prompt 08 Part D
                                     "d_atol_sites": {str(k_): v for k_, v in D_ATOL_SITES.items()},  # prompt 08 Part D
                                     "d_atol": {str(c["index"]): c.get("d_atol") for c in calls}}  # prompt 08 Part D
                    data["v09"] = {"atol_variant_09": ATOL_V_09, "rtol_div_09": u.get("rtol_div_09"),  # prompt 09
                                   **(holder.get("v09") or {})}  # prompt 09
                    holder.update(v09=None, rtol_div_09=None)  # prompt 09
                    if result is not None:
                        data["result"] = _slim_result(result)
                    # prompt 06a section 5 item 7: the stationary-point scan, after the timed
                    # section, with the dispatcher uninstalled (it reads phase objects only)
                    scans = None
                    data["scan"] = None
                    data["scan_s"] = None
                    data["scan_error"] = None
                    if u.get("scan") and status != "error":
                        t_sc = time.perf_counter()
                        scans = []
                        for c in group_calls:
                            try:
                                if c["theta_deriv"] is None:
                                    raise RuntimeError("the call was handed no theta_deriv")
                                scans.append(
                                    SP.scan_call(c["theta_deriv"], c["x_span"], c["result"]["regions"])
                                )
                            except Exception:
                                scans.append({"error": traceback.format_exc()})
                                data["scan_error"] = (data["scan_error"] or 0) + 1
                        data["scan_s"] = time.perf_counter() - t_sc
                        data["scan"] = [
                            None
                            if "error" in s
                            else {
                                "index": c["index"],
                                "h": s["h"],
                                "n_sign_changes": s["n_sign_changes"],
                                "min_over_max_abs_theta_deriv": s["min_over_max_abs_theta_deriv"],
                                "sign_change_x": s["sign_change_x"][:8],
                                "n_regions_listed": s["n_regions_listed"],
                                "n_regions_listed_grid": s["n_regions_listed_grid"],
                                "n_regions_listed_ends": s["n_regions_listed_ends"],
                                "n_nonfinite": s["n_nonfinite"],
                            }
                            for c, s in zip(group_calls, scans)
                        ]
                    # prompt 07 section 6: the scan on every group call at both rtols and on every analytic call at
                    # 1e-7, against the returned leaves (spscan.scan_call, unchanged), after the timed section with
                    # the dispatcher uninstalled; a 1e-7 group call's scan is the one 06a's block above made
                    scans_07 = None
                    data["scan_07"] = None
                    data["scan_07_s"] = None
                    data["scan_07_error"] = None
                    if status != "error":
                        t_s7 = time.perf_counter()
                        scans_07 = []
                        made_06a = {} if scans is None else {c["index"]: s for c, s in zip(group_calls, scans)}
                        gids_07 = {id(g) for g in group_calls}
                        for c in calls:
                            is_group = id(c) in gids_07
                            if not is_group and u["rtol"] != "1e-7":
                                continue
                            kind_07 = "group" if is_group else "analytic"
                            try:
                                if c["index"] in made_06a:
                                    s7 = made_06a[c["index"]]
                                    if "error" in s7:
                                        raise RuntimeError("06a's scan of this call failed: " + s7["error"][-1000:])
                                    reused_07 = True
                                else:
                                    if c["theta_deriv"] is None:
                                        raise RuntimeError("the call was handed no theta_deriv")
                                    s7 = SP.scan_call(c["theta_deriv"], c["x_span"], c["result"]["regions"])
                                    reused_07 = False
                                scans_07.append({"index": c["index"], "kind": kind_07, "reused_06a_scan": reused_07, "scan": s7})
                            except Exception:
                                scans_07.append({"index": c["index"], "kind": kind_07, "error": traceback.format_exc()[-4000:]})
                                data["scan_07_error"] = (data["scan_07_error"] or 0) + 1
                        data["scan_07_s"] = time.perf_counter() - t_s7
                        data["scan_07"] = [_scan_compact_07(e7) for e7 in scans_07]
                    # prompt 07: section 1.5's diagnostics per call (an exception is recorded, never raised)
                    for c7, s7_ in list(zip(group_calls, data["calls"])) + list(
                        zip([c for c in calls if id(c) not in {id(g) for g in group_calls}], data["other_calls"])
                    ):
                        try:
                            s7_["guard_07"] = _guard_summary_07(c7)
                        except Exception:
                            s7_["guard_07"] = {"error": traceback.format_exc()[-4000:]}
                        s7_["route_07a"] = c7.get("route_07a")  # prompt 07a: section 6's diagnostics
                        s7_["rate_rule_07b"] = c7.get("rate_rule_07b")  # prompt 07b: the rate rules' instrument
                        s7_["chase_07c"] = c7.get("chase_07c")  # prompt 07c: the stop's instrument
                    # prompt 06b, W3: the halves' floors of every phase-limited region, recomputed
                    w3_detail = None
                    data["w3"] = None
                    if u.get("w3") and status != "error":
                        t_w3 = time.perf_counter()
                        w3_detail = []
                        n_reg = n_viol = n_mis = n_err = 0
                        min_ratio = None
                        for c in calls:
                            if not any(r.phase_limited for r in c["result"]["regions"]):
                                continue
                            try:
                                with post_07a(c, "w3"):  # prompt 07a
                                    regs = _w3_region_floors(LQ, c)
                            except Exception:
                                w3_detail.append({"index": c["index"], "error": traceback.format_exc()})
                                n_err += 1
                                continue
                            w3_detail.append({"index": c["index"], "notify_label": c["notify_label"], "regions": regs})
                            for g in regs:
                                n_reg += 1
                                n_viol += not g["premise_holds"]
                                n_mis += not g["own_equals_stored"]
                                if g["ratio"] is not None:
                                    min_ratio = g["ratio"] if min_ratio is None else min(min_ratio, g["ratio"])
                        data["w3"] = {
                            "n_regions": n_reg,
                            "n_premise_fails": n_viol,
                            "n_own_floor_differs_from_stored": n_mis,
                            "n_errors": n_err,
                            "min_ratio": min_ratio,
                            "seconds": time.perf_counter() - t_w3,
                        }
                    # prompt 06c: the deepest line of every call that reaches its depth_max, recomputed
                    deep_detail = None
                    data["deep_lines"] = None
                    deep_06e = None  # prompt 06e
                    data["deep_lines_06e"] = None  # prompt 06e
                    if status != "error":
                        t_dl = time.perf_counter()
                        deep_detail = []
                        deep_06e = []  # prompt 06e: every call past depth 12, its line computed once
                        for c in calls:
                            regs_ = c["result"]["regions"]
                            dmax_ = c["kw"].get("depth_max", c["default_depth_max"])
                            if not regs_:
                                continue
                            d_max_c = max(r_.depth for r_ in regs_)
                            at_cap = dmax_ is not None and d_max_c >= dmax_  # 06c's subset
                            if not at_cap and d_max_c <= DEEP_LINE_DEPTH_06E:  # prompt 06e
                                continue
                            try:
                                with post_07a(c, "deep_line"):  # prompt 07a
                                    line_ = _deep_line(LQ, c)
                            except Exception:
                                line_ = {"index": c["index"], "notify_label": c["notify_label"], "error": traceback.format_exc()}
                            if at_cap:
                                deep_detail.append(line_)
                            # prompt 06e: the same line, with each level's tiling
                            l6 = dict(line_)
                            if "error" not in l6:
                                try:
                                    l6["tiling"] = _line_tiling(
                                        LQ, l6, c["kw"].get("chebyshev_order", LQ.DEFAULT_LEVIN_CHEBSHEV_ORDER)
                                    )
                                except Exception:
                                    l6["tiling_error"] = traceback.format_exc()
                            deep_06e.append(l6)
                        data["deep_lines"] = {
                            "n_calls": len(deep_detail),
                            "n_errors": sum(1 for d_ in deep_detail if "error" in d_),
                            "n_not_reproducing": sum(
                                1 for d_ in deep_detail
                                if "error" not in d_ and not d_["line_end_equals_leaf_and_reproduces_its_residual_and_floor"]
                            ),
                            "seconds": time.perf_counter() - t_dl,
                            # compact, per line: per level [P's residual, floor, truncation, e,
                            # (e_L + e_R)/e_P, r] (hex; the ratio as a float); the full line is in
                            # the pickle's deep_lines
                            "lines": [
                                d_ if "error" in d_ else {
                                    k_: d_[k_] for k_ in ("index", "notify_label", "max_depth", "n_leaves_at_max_depth",
                                                          "leaf_start", "leaf_end", "n_solves",
                                                          "line_end_equals_leaf_and_reproduces_its_residual_and_floor")
                                } | {"levels": [[L_["P"]["type"], L_["P"]["resid"], L_["P"]["floor"], L_["P"]["trunc"],
                                                 L_["P"]["e"], L_["eLR_over_eP"], L_["r"]] for L_ in d_["levels"]]}
                                for d_ in deep_detail
                            ],
                        }
                        # prompt 06e: every line past depth 12, compact as 06c's, with each level's
                        # tiling [tile N, exact N, tile 2N-1, exact 2N-1] and the call's verdict
                        data["deep_lines_06e"] = {
                            "depth_threshold": DEEP_LINE_DEPTH_06E,
                            "n_calls": len(deep_06e),
                            "n_errors": sum(1 for d_ in deep_06e if "error" in d_ or "tiling_error" in d_),
                            "n_not_reproducing": sum(
                                1 for d_ in deep_06e
                                if "error" not in d_ and not d_["line_end_equals_leaf_and_reproduces_its_residual_and_floor"]
                            ),
                            "lines": [
                                d_ if "error" in d_ else {
                                    k_: d_[k_] for k_ in ("index", "notify_label", "max_depth", "n_leaves_at_max_depth",
                                                          "leaf_start", "leaf_end", "n_solves",
                                                          "line_end_equals_leaf_and_reproduces_its_residual_and_floor")
                                } | {"levels": [[L_["P"]["type"], L_["P"]["resid"], L_["P"]["floor"], L_["P"]["trunc"],
                                                 L_["P"]["e"], L_["eLR_over_eP"], L_["r"]] for L_ in d_["levels"]],
                                     "tiling": d_.get("tiling"),
                                     "every_level_tiles_at_N": None if d_.get("tiling") is None else all(t_[0] for t_ in d_["tiling"]),
                                     "tiling_error": d_.get("tiling_error")}
                                for d_ in deep_06e
                            ],
                        }
                    # prompt 06e: the Clenshaw-Curtis floor's terms of every returned fallback leaf
                    cc_terms_detail = None
                    data["cc_floor_s"] = None
                    if status != "error":
                        t_cc = time.perf_counter()
                        cc_terms_detail = []
                        cc_summ = {}
                        for c in calls:
                            try:
                                with post_07a(c, "cc_floor_terms"):  # prompt 07a
                                    rec_cc, summ_cc = _cc_floor_terms(LQ, c)
                            except Exception:
                                rec_cc, summ_cc = None, {"error": traceback.format_exc()[-4000:]}
                            if rec_cc is not None:
                                cc_terms_detail.append(rec_cc)
                            cc_summ[c["index"]] = summ_cc
                        for s_ in data["calls"] + data["other_calls"]:
                            s_["cc_floor"] = cc_summ.get(s_["index"])
                        data["cc_floor_s"] = time.perf_counter() - t_cc
                    # prompt 06h: the declared phase term of every returned leaf, by branch
                    decl_detail = None
                    data["declared_06h_s"] = None
                    if status != "error":
                        t_dc = time.perf_counter()
                        decl_detail = []
                        decl_summ = {}
                        for c in calls:
                            try:
                                with post_07a(c, "declared_terms_06h"):  # prompt 07a
                                    rec_dc, summ_dc = _declared_terms_06h(LQ, c)
                            except Exception:
                                rec_dc, summ_dc = None, {"error": traceback.format_exc()[-4000:]}
                            if rec_dc is not None:
                                decl_detail.append(rec_dc)
                            decl_summ[c["index"]] = summ_dc
                        for s_ in data["calls"] + data["other_calls"]:
                            s_["declared_06h"] = decl_summ.get(s_["index"])
                        data["declared_06h_s"] = time.perf_counter() - t_dc
                    # prompt 06h: the analytic oracle under h, and 06e's as a counterfactual (g only)
                    data["analytic_06h"] = None
                    post_unit_07a = {}  # prompt 07a: the counterfactual's re-solves, tallied for the unit
                    if result is not None:
                        t_an = time.perf_counter()
                        md_an = (result.get("metadata") or {}).get("analytic") or {}
                        an = {
                            "h": {"value": fx(result["analytic_rad"]), "abserr": fx(md_an.get("abserr")),
                                  "converged": None if md_an.get("converged") is None else bool(md_an["converged"])},
                            "n_captured": len(analytic_args),
                            "parent_counterfactual": None,
                        }
                        if tree_name in ("g", "p", "h"):  # prompt 07: at p too (06m's census computed it, at its tree g = p's code); prompt 07a: at h
                            try:
                                if len(analytic_args) != 1:
                                    raise RuntimeError(f"{len(analytic_args)} analytic_integral calls captured, not 1")
                                a_an, kw_an = analytic_args[0]
                                with mock.patch.object(QSI_MOD, "BesselPhaseGroup", _parent_tbi().BesselPhaseGroup):
                                    with post_07a(post_unit_07a, "analytic_06h_counterfactual"):  # prompt 07a
                                        cf = orig_analytic(*a_an, **kw_an)
                                assert QSI_MOD.BesselPhaseGroup is _H_BPG
                                an["parent_counterfactual"] = {"value": fx(cf["value"]), "abserr": fx(cf["abserr"]),
                                                               "converged": bool(cf["converged"])}
                            except Exception:
                                an["parent_counterfactual"] = {"error": traceback.format_exc()[-4000:]}
                        an["seconds"] = time.perf_counter() - t_an
                        data["analytic_06h"] = an
                    data["route_07a_post_unit"] = (post_unit_07a.get("route_07a_post") or {}).get(
                        "analytic_06h_counterfactual") if INSTR_07A else None  # prompt 07a
                    # prompt 06b, W2's inputs: each listed call's span, f, theta and arguments
                    # prompt 06c: X1's, under the key x1_inputs
                    data["x1_inputs"] = None
                    if u.get("capture") and status != "error":
                        import hashlib as _hl2
                        import io as _io2
                        from harness import _GroupPickler as _GP2

                        data["x1_inputs"] = []  # prompt 06c
                        by_index = {c["index"]: c for c in calls}
                        if inputs_handle is None:
                            inputs_handle = open(inputs_path, "ab")
                        for idx, label in u["capture"]:
                            c = by_index.get(idx)
                            if c is None or c["notify_label"] != label:
                                data["x1_inputs"].append({"index": idx, "error": "call not found or its label differs",
                                                          "label_found": None if c is None else c["notify_label"]})
                                continue
                            try:
                                buf2 = _io2.BytesIO()
                                _GP2(buf2, protocol=5).dump(
                                    {
                                        "unit": uid,
                                        "tree": tree_name,
                                        "index": idx,
                                        "notify_label": c["notify_label"],
                                        "x_span": c["x_span"],
                                        "f": c["f"],
                                        "theta": c["theta"],
                                        "kw": c["kw"],
                                        "value": float(c["result"]["value"]).hex(),
                                        "abserr": float(c["result"]["abserr"]).hex(),
                                        "num_regions": int(c["result"]["num_regions"]),
                                        # prompt 06c: the rest of what "moved" and X1 read
                                        "max_depth": int(max(r_.depth for r_ in c["result"]["regions"])),
                                        "converged": bool(c["result"]["converged"]),
                                        "rtol": c["rtol"],
                                        "atol": c["atol"],
                                    }
                                )
                                blob2 = buf2.getvalue()
                                off2 = inputs_handle.tell()
                                inputs_handle.write(blob2)
                                inputs_handle.flush()
                                os.fsync(inputs_handle.fileno())
                                data["x1_inputs"].append({"index": idx, "pickle": inputs_path.name, "offset": off2,
                                                          "length": len(blob2), "sha256": _hl2.sha256(blob2).hexdigest()})
                            except Exception:
                                data["x1_inputs"].append({"index": idx, "error": traceback.format_exc()})
                    # prompt 07a: each call's tally of the harness's own re-solves, beside its route_07a
                    post_by_index_07a = {c["index"]: c.get("route_07a_post") for c in calls}
                    for s_ in data["calls"] + data["other_calls"]:
                        s_["route_07a_post"] = post_by_index_07a.get(s_["index"]) if INSTR_07A else None
                    data["instrument_07a"] = INSTR_07A
                    data["instrument_07b"] = INSTR_07B  # prompt 07b
                    data["instrument_07c"] = INSTR_07C  # prompt 07c
                    data["instrument_08"] = INSTR_08  # prompt 08
                    # prompt 06b: where this unit's modules were loaded from
                    m_counts, m_foreign, m_own = _module_roots(tree_name)
                    data["modules"] = {
                        "counts_by_root": m_counts,
                        "foreign": m_foreign,
                        "n_own_tree": len(m_own),
                        "files": ev["files"],
                        "all_in_tree": ev["all_in_tree"],
                    }
                    for c in calls:
                        c["theta_deriv"] = None
                        c["theta"] = None  # prompt 06b
                        c["f"] = None  # prompt 06b
                    if status != "error":
                        rec = {
                            "unit": uid,
                            "regions": [
                                {
                                    "index": c["index"],
                                    "regime": c["parsed"]["regime"],
                                    "group": c["parsed"]["group"],
                                    "x_span": c["x_span"],
                                    **_region_arrays_06g(c),  # prompt 06c; prompt 06g
                                    **_region_arrays_07(c),  # prompt 07
                                    **(c.get("knots_08_regions") or {}),  # prompt 08
                                }
                                for c in group_calls
                            ],
                            "scan": scans,
                            "result_full": None if result is None else summarise_result(result),
                            # prompt 06b: the other Levin calls' region arrays, and W3's numbers
                            "other_regions": [
                                {
                                    "index": c["index"],
                                    "notify_label": c["notify_label"],
                                    "x_span": c["x_span"],
                                    **_region_arrays_06g(c),  # prompt 06c; prompt 06g
                                    **_region_arrays_07(c),  # prompt 07
                                    **(c.get("knots_08_regions") or {}),  # prompt 08
                                }
                                for c in calls
                                if id(c) not in {id(g) for g in group_calls}
                            ],
                            "w3": w3_detail,
                            "deep_lines": deep_detail,  # prompt 06c
                            "deep_lines_06e": deep_06e,  # prompt 06e
                            "cc_floor_terms": cc_terms_detail,  # prompt 06e
                            "declared_terms_06h": decl_detail,  # prompt 06h
                            # prompt 06g: every checked leaf, and every premise check, per call
                            "checked_leaves_06g": [checked_06g.get(c["index"]) for c in calls],
                            "premise_06g": [{"index": c["index"], "checks": prem_06g.get(c["index"])} for c in calls],
                            # prompt 06k: each call's route record, as the variant returned it
                            "route_06k": [{"index": c["index"], "route_06k": c["result"].get("route_06k")} for c in calls],
                            # prompt 06l: each call's route B record, as the variant returned it
                            "route_06l": [{"index": c["index"], "route_06l": c["result"].get("route_06l")} for c in calls],
                            # prompt 07: each call's section 1.5 entries in full, and the scan of section 6
                            "guard_07": [_guard_record_07(c) for c in calls],
                            "scan_07": scans_07,
                            # prompt 07a: each call's solves (arrays and every changed solve), and the harness's
                            # own re-solves' tallies
                            "route_07a": [{"index": c["index"], "summary": c.get("route_07a"),
                                           "record": c.get("route_07a_full")} for c in calls] if INSTR_07A else None,
                            "route_07a_post": [{"index": c["index"], "post": c.get("route_07a_post")} for c in calls]
                            if INSTR_07A else None,
                            # prompt 07b: each call's rate-rule evaluations (arrays), and its two counts as returned
                            "rate_rule_07b": [{"index": c["index"], "record": c.get("rate_rule_07b_full"),
                                               "num_edge_rule_refusals": c["result"].get("num_edge_rule_refusals"),
                                               "num_range_rule_refusals": c["result"].get("num_range_rule_refusals")}
                                              for c in calls] if INSTR_07B else None,
                            # prompt 07c: each call's stopped leaves (per field), and its three counts as returned
                            # prompt 08: each call's knot checks (per field), returned or not
                            "knots_08": [{"index": c["index"], "checks": c.get("knots_08_checks")} for c in calls]
                            if INSTR_08 else None,
                            "chase_07c": [{"index": c["index"], "record": c.get("chase_07c_full"),
                                           "num_chase_stops": c["result"].get("num_chase_stops"),
                                           "num_chase_stopped_leaves": c["result"].get("num_chase_stopped_leaves"),
                                           "num_chase_noise_bisections": c["result"].get("num_chase_noise_bisections")}
                                          for c in calls] if INSTR_07C else None,
                        }
                        import io as _io

                        buf = _io.BytesIO()
                        from harness import _GroupPickler

                        _GroupPickler(buf, protocol=5).dump(rec)
                        blob = buf.getvalue()
                        offset = pkl_handle.tell()
                        pkl_handle.write(blob)
                        pkl_handle.flush()
                        os.fsync(pkl_handle.fileno())
                        import hashlib as _hl

                        data["pickle"] = pkl_path.name
                        data["pickle_offset"] = offset
                        data["pickle_length"] = len(blob)
                        data["pickle_record_sha256"] = _hl.sha256(blob).hexdigest()
                    r = data.get("result")
                    print(
                        f"unit {uid}: {status}; wall {wall if wall is None else round(wall, 3)} s; "
                        f"rebuild {rebuild_s if rebuild_s is None else round(rebuild_s, 3)} s; "
                        + (
                            f"total {r['total']['repr']} abserr {r['total_abserr']['repr']} "
                            f"converged {r['total_converged']} WKB_Levin_data {r['WKB_Levin_data']}"
                            if r is not None
                            else f"{len(group_calls)} group calls completed"
                        )
                        + f"; policy warnings {warn.count}; cache built {len(events)}"
                        + (f"; scan {data['scan_s']:.2f} s" if data["scan_s"] is not None else ""),
                        flush=True,
                    )
                    emit("unit", {"data": data})
                    del calls, group_calls, result, rb, scans, deep_detail, deep_06e, cc_terms_detail, decl_detail  # prompt 06c; 06e; 06h
                    del scans_07  # prompt 07
                    del prem_06g, checked_06g  # prompt 06g
            finally:
                print(close_pool(pool, cluster).strip(), flush=True)
    finally:
        QSI_MOD.adaptive_levin_sincos = orig_levin
        QSI_MOD.evaluate_QuadSource_integral = orig_eval
        pkl_handle.close()
        if inputs_handle is not None:  # prompt 06b
            inputs_handle.close()
    _c, _f, _own = _module_roots(tree_name)  # prompt 06b: Gate W0's first clause
    emit("bye", {"ray_initialized": ray.is_initialized(),
                 "modules_by_root": _c, "modules_foreign": _f, "modules_own_tree": _own})
    emit_handle.close()
    if ray.is_initialized():
        raise SystemExit("worker: Ray was initialised")


if __name__ == "__main__":
    main()
