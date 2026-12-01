"""levin-phase-floor prompt 08 Part A (section 2.5): the variants, each a copy of 07d's AdaptiveLevin/levin_quadrature.py
(the worktree's, 90e2cd3a...) changed only in blocks marked "variant 08". New in 08 Part A, after 07d Part A''s
make_variants_a2.py (its form: textual patches, each anchor found exactly once).

Common to every variant (the plumbing):
- ``adaptive_levin_sincos(..., knots=None)``: a new keyword, the caller's table knots (any iterable of x, or None),
  passed to ``_adaptive_levin(..., knots=knots)``; default None, under which every variant behaves as 07d's code;
- in ``_adaptive_levin``: the knots sorted once; counts ``num_08_checks`` (trusted Levin leaves the signal was formed
  on), ``num_08_refusals``, ``num_08_redeclared``, ``num_08_value_changed``, ``num_08_extra_solves`` (every solve the
  signal makes, by ``_adaptive_levin_subregion`` directly, so 07d's own counters are untouched), ``num_08_no_knots``
  (1 where the caller supplied none), returned in the result;
- in ``_check_leaf``, after 07d's test and rate rules and before anything is recorded: on a leaf that is **trusted** and
  **not a Clenshaw-Curtis leaf** (``not leaf.is_direct``), the variant's signal ``alt`` is formed, ``dS = |alt - Q|``
  (Q the quarters' sum), and D = max(residual, delta1)/(1 - r), 07d's declaration;
- a leaf the signal does not reach is untouched, so a call in which no signal is formed equals 07d's code bit for bit.

The signals (prompt section 2.4, table 3's):
- **K** (knot-interval solves): alt = math.fsum of the leaf's solves on its knot intervals (the caller's knots strictly
  inside the leaf; each piece solved as production solves a region, so the gate routes it), formed where the leaf holds
  at least ``_V08_MIN_KNOTS`` knots;
- **CK** (composite Clenshaw-Curtis on the knot intervals): alt = math.fsum of CC_{4N-3} on each knot interval (the
  module's forced Clenshaw-Curtis solve, which returns CC_{4N-3} at 07d);
- **N2** (order): alt = the quarters' sum re-solved at Chebyshev order 2N (four solves), formed on every trusted Levin
  leaf; needs no knots.

The actions: **R** refuse trust where dS > D (counted; the leaf is then untrusted exactly as a rate rule's refusal
leaves it, its declaration's form unchanged); **D** keep trust and declare D + dS; **DV** as D, and return alt in place
of Q (value kind "knots").

Writes scripts/variants_08/levin_quadrature_<name>.py, out/variants/<name>.diff and state/variants_08.json (name, path,
SHA-256, signal, action, min knots); refuses to overwrite.
Usage: PYTHONPATH=<tree> python -B make_variants_08.py
"""

import difflib
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, TREE_LQ, header_dict, sha256  # noqa: E402

VARIANTS = {
    "VKR": ("K", "R", 1),
    "VKR5": ("K", "R", 5),
    "VKD": ("K", "D", 1),
    "VKDV": ("K", "DV", 1),
    "VCKR": ("CK", "R", 1),
    "VN2R": ("N2", "R", 0),
}

PATCHES = [
    # adaptive_levin_sincos: the keyword
    ("""    diagnostics_path: Optional[Union[str, Path]] = None,
):
    \"\"\"
    Adaptive Levin quadrature of an integral of the form""",
     """    diagnostics_path: Optional[Union[str, Path]] = None,
    knots=None,  # variant 08: the caller's table knots (None: 07d's behaviour)
):
    \"\"\"
    Adaptive Levin quadrature of an integral of the form"""),
    ("""        emit_diagnostics=emit_diagnostics,
        diagnostics_path=diagnostics_path,
    )
""",
     """        emit_diagnostics=emit_diagnostics,
        diagnostics_path=diagnostics_path,
        knots=knots,  # variant 08
    )
"""),
    # _adaptive_levin: the keyword
    ("""    _test_only_bypass_location: bool = False,
):
    \"\"\"
    The adaptive driver, under one error budget for the whole call""",
     """    _test_only_bypass_location: bool = False,
    knots=None,  # variant 08
):
    \"\"\"
    The adaptive driver, under one error budget for the whole call"""),
    # counts and the sorted knots
    ("""    num_edge_rule_refusals = 0
    num_range_rule_refusals = 0
""",
     """    num_edge_rule_refusals = 0
    num_range_rule_refusals = 0
    # variant 08: the signal's counts, and the caller's knots sorted once
    num_08_checks = 0
    num_08_refusals = 0
    num_08_redeclared = 0
    num_08_value_changed = 0
    num_08_extra_solves = 0
    knots_08 = None if knots is None else np.asarray(sorted(float(k) for k in knots), dtype=float)
"""),
    # _check_leaf: nonlocals
    ("""        nonlocal num_checks, num_untrusted_found
        nonlocal num_edge_rule_refusals, num_range_rule_refusals
""",
     """        nonlocal num_checks, num_untrusted_found
        nonlocal num_edge_rule_refusals, num_range_rule_refusals
        nonlocal num_08_checks, num_08_refusals, num_08_redeclared, num_08_value_changed  # variant 08
        nonlocal num_08_extra_solves  # variant 08
"""),
    # _check_leaf: the signal, after the test and the rate rules
    ("""        chase_check[leaf.seq] = (delta1, delta2, noise_yardstick)
        if refused_by_rate_rule:
""",
     """        # variant 08: the signal on a trusted Levin leaf (see the variant's header)
        dS_08 = None
        alt_08 = None
        if trusted and not leaf.is_direct:
            lo_08, hi_08 = min(a, b), max(a, b)
            if _V08_SIGNAL == "N2":
                cL_08, cR_08 = (c + a) / 2.0, (b + c) / 2.0
                vals_08 = []
                for sp_08 in ((a, cL_08), (cL_08, c), (c, cR_08), (cR_08, b)):
                    vals_08.append(
                        _adaptive_levin_subregion(
                            sp_08, f, BasisData, id_label=id_label, chebyshev_order=2 * chebyshev_order, rtol=rtol,
                            notify_label=notify_label, build_p_sample=build_p_sample,
                            diagnostics_path=resolved_diagnostics_path, vectorize_cache=vectorize_cache,
                            force_direct=False, guard_rates=guard_rates,
                            guard_sign_change_phases=guard_sign_change_phases,
                        )["value"]
                    )
                    num_08_extra_solves += 1
                alt_08 = (vals_08[0] + vals_08[1]) + (vals_08[2] + vals_08[3])
            elif knots_08 is not None:
                ks_08 = knots_08[(knots_08 > lo_08) & (knots_08 < hi_08)]
                if len(ks_08) >= max(_V08_MIN_KNOTS, 1):
                    brk_08 = [lo_08] + [float(k) for k in ks_08] + [hi_08]
                    vals_08 = []
                    for pa_08, pb_08 in zip(brk_08[:-1], brk_08[1:]):
                        vals_08.append(
                            _adaptive_levin_subregion(
                                (pa_08, pb_08), f, BasisData, id_label=id_label, chebyshev_order=chebyshev_order,
                                rtol=rtol, notify_label=notify_label, build_p_sample=build_p_sample,
                                diagnostics_path=resolved_diagnostics_path, vectorize_cache=vectorize_cache,
                                force_direct=(_V08_SIGNAL == "CK"), guard_rates=guard_rates,
                                guard_sign_change_phases=guard_sign_change_phases,
                            )["value"]
                        )
                        num_08_extra_solves += 1
                    alt_08 = math.fsum(vals_08)
            if alt_08 is not None:
                num_08_checks += 1
                dS_08 = float(np.fabs(alt_08 - quarters_sum))
                if _V08_ACTION == "R" and dS_08 > max(residual, delta1) / (1.0 - ratio):
                    trusted = False
                    num_08_refusals += 1
        chase_check[leaf.seq] = (delta1, delta2, noise_yardstick)
        if refused_by_rate_rule:
"""),
    # _check_leaf: the declaration
    ("""        if trusted:
            region._trusted = True
            region._declared_resolution = max(residual, delta1) / (1.0 - ratio)
        else:
""",
     """        if trusted:
            region._trusted = True
            region._declared_resolution = max(residual, delta1) / (1.0 - ratio)
            if dS_08 is not None and _V08_ACTION in ("D", "DV"):  # variant 08
                region._declared_resolution = region._declared_resolution + dS_08
                num_08_redeclared += 1
        else:
"""),
    # _check_leaf: the value
    ("""        _restore_error(leaf)
        if trusted:
            _set_value(leaf, quarters_sum, "quarters")
        leaf.checked = True
""",
     """        _restore_error(leaf)
        if trusted:
            if dS_08 is not None and _V08_ACTION == "DV":  # variant 08
                _set_value(leaf, alt_08, "knots")
                num_08_value_changed += 1
            else:
                _set_value(leaf, quarters_sum, "quarters")
        leaf.checked = True
"""),
    # the result's counts
    ("""        "num_range_rule_refusals": int(num_range_rule_refusals),
""",
     """        "num_range_rule_refusals": int(num_range_rule_refusals),
        # variant 08: the signal's counts
        "num_08_checks": int(num_08_checks),
        "num_08_refusals": int(num_08_refusals),
        "num_08_redeclared": int(num_08_redeclared),
        "num_08_value_changed": int(num_08_value_changed),
        "num_08_extra_solves": int(num_08_extra_solves),
        "num_08_no_knots": int(knots is None),
"""),
]


def main():
    out_dir = ROOT / "scripts" / "variants_08"
    reg_p = ROOT / "state" / "variants_08.json"
    if reg_p.exists():
        raise SystemExit(f"{reg_p} exists")
    out_dir.mkdir(parents=True, exist_ok=False)
    (ROOT / "out" / "variants").mkdir(parents=True, exist_ok=True)
    base = TREE_LQ.read_text()
    patched = base
    for a, b in PATCHES:
        if patched.count(a) != 1:
            raise SystemExit(f"anchor found {patched.count(a)} times: {a[:80]!r}")
        patched = patched.replace(a, b)
    reg = {"header": header_dict(__file__, inputs=[TREE_LQ]), "base_sha256": sha256(TREE_LQ), "variants": {}}
    for name, (sig, act, mk) in VARIANTS.items():
        src = patched + (f"\n\n# variant 08: this variant's constants\n_VARIANT_08 = {name!r}\n_V08_SIGNAL = {sig!r}\n"
                         f"_V08_ACTION = {act!r}\n_V08_MIN_KNOTS = {mk}\n_V08_TAKES_KNOTS = {sig != 'N2'}\n")
        p = out_dir / f"levin_quadrature_{name}.py"
        p.write_text(src)
        diff = "".join(difflib.unified_diff(base.splitlines(True), src.splitlines(True), "07d", name))
        (ROOT / "out" / "variants" / f"{name}.diff").write_text(diff)
        reg["variants"][name] = {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "signal": sig,
                                 "action": act, "min_knots": mk}
        print(name, sig, act, mk, reg["variants"][name]["sha256"][:12])
    reg_p.write_text(json.dumps(reg, indent=1))


if __name__ == "__main__":
    main()
