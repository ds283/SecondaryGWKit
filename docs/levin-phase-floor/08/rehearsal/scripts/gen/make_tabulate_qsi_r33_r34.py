"""Generate tabulate_qsi_r33_r34.py from 07d's rehearsal's tabulate_qsi_r32_r33.py (986e27b5). Prompt 08.

Changes, each asserted: the docstring (lines 1-41) rewritten; TREES, RUNS, GUARD_LEAVES and the DEPTH_MAX
comment (lines 54-62) replaced; the store tags 33 -> 34 and 32 -> 33 shifted (simultaneously) on every
other line from 42 on, outside the verbatim reader (lines 88-180, `# ---- copied verbatim` .. `# ---- end
of the verbatim copy ----`), by the regex (?<![0-9.])3([23])(?![0-9]). The verbatim block is asserted
unchanged. Every shifted line is printed for audit.
Usage: python -I -B make_tabulate_qsi_r33_r34.py SRC DST
"""
import hashlib, re, sys

src, dst = sys.argv[1:3]
L = open(src).read().split("\n")
assert hashlib.sha256(open(src, "rb").read()).hexdigest().startswith("986e27b5")
assert L[87].startswith("# ---- copied verbatim") and L[179] == "# ---- end of the verbatim copy ----"
assert L[0].startswith('"""R33 against R32') and L[40] == '"""'
assert L[53] == "TREES = (" and L[60].startswith("GUARD_LEAVES") and L[61].startswith("DEPTH_MAX = 20")
DOC = '''"""R34 against R33 inside QuadSourceIntegral: tabulate every row that moved.

levin-phase-floor 08, rehearsal agent, prompt 08 section 5 (07d section 5 item 3: "inside it, every
moved row tabulated, with the rows whose total_converged changes in each direction"). 07d's
rehearsal agent's tabulate_qsi_r32_r33.py (986e27b5...), with the store tags 32 -> 33 and 33 -> 34
in every name, label and column, TREES, RUNS, the DEPTH_MAX comment and this docstring changed, by
gen/make_tabulate_qsi_r33_r34.py (prompt 08); nothing else. Its store reader (`read`), `flatten`,
`bits`, `col_kind`, `leaf_kind` and `fields` are the verbatim copy (from 07's R29
tabulate_qsi_guard_r29.py, 47e18cbe..., from 06m's qsi_identity_r24_r25.py, 06g's), unchanged here,
so the field classification is 06g's:
- every column of table QuadSourceIntegral, in every shard, read with sqlite `mode=ro`, and every
  leaf of its `metadata` JSON (json.loads, flattened to a dotted path with [i] list indices);
- rows matched by their physical key (k, q, r, z_response) through the store's own wavenumber and
  redshift tables, with the tolerances (log10 atol, log10 rtol) carried and compared;
- a field is `timing`, `label`, `identity`, `counter` (WKB_Levin_num_regions, _evaluations,
  _simple_regions, _SVD_errors, _order_changes, _chebyshev_min_order, _max_depth,
  numeric_quad_compute_steps, numeric_quad_RHS_evaluations, and the metadata leaves regions,
  simple_regions, evaluations) or `value` (everything else);
- one more kind split out of `value`: `guard`, the four counts of prompt 07 section 1.6
  (stationary_points, window_pieces, guarded_regions, guard_at_depth_max), present in every Levin
  record (group and analytic block) of BOTH stores. Their presence in exactly the Levin records is
  asserted in both. The store does not keep 07b's refusal counts, 07c's chase-stop counts, 07d's
  num_cc_* counts or 08's num_knot_* counts: QuadSourceIntegral does not write them (at 2fe8c438
  it passes knots to the integrator and stores the same fields as at 80804e75), and the field sets
  of the two stores are asserted equal as before.

A row is MOVED iff some value, counter or guard field differs (bit for bit: float.hex, else type
and value). Rows whose only differences are timing and label are UNMOVED. Every moved row is
tabulated into <rows csv>: total, total_abserr, |dtotal| against R33's and R34's total_abserr,
regions (WKB_Levin_num_regions), maximum depth (WKB_Levin_max_depth), total_converged, and the
four counts summed over the group records and over the analytic blocks, in each store; and
analytic_rad's change against analytic.abserr in each. Every Levin record that differs in any
non-timing field is written to <records csv> with both stores' fields. The rows whose
total_converged changes are listed in each direction, and so are group records and analytic
blocks whose `converged` changes.

Imports no tree code; reads the stores with sqlite3 mode=ro and store_value_diff's JSON (whose
QuadSourceIntegral row counts are checked against this script's).

    python -B tabulate_qsi_r33_r34.py <R33 primary> <R34 primary> <store_value_diff json> <rows csv> <records csv>
"""'''.split("\n")
HEAD = '''TREES = (
    "/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43",  # R34's tree, 2fe8c438 (code 51ed6f69)
)
RUNS = (
    "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-r33-07d-20261125T024452",
    "/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-r34-08-20261202T103054",
)
GUARD_LEAVES = ("stationary_points", "window_pieces", "guarded_regions", "guard_at_depth_max")
DEPTH_MAX = 20  # DEFAULT_LEVIN_MAX_DEPTH (unchanged by 51ed6f69; levin_quadrature.py at 2fe8c438)'''.split("\n")
pat = re.compile(r"(?<![0-9.])3([23])(?![0-9])")
out, n = [], 0
for i, line in enumerate(L):
    if i <= 40 or 53 <= i <= 61 or 87 <= i <= 179:
        out.append(line)
        continue
    new, k = pat.subn(lambda m: "3" + str(int(m.group(1)) + 1), line)
    if k:
        print(f"{i + 1}: {k}: {new.strip()[:150]}")
    n += k
    out.append(new)
out = DOC + out[41:53] + HEAD + out[62:]
s = "\n".join(out)
vb_old = "\n".join(L[87:180])
assert s.count(vb_old) == 1, "verbatim block changed"
open(dst, "w").write(s)
print("tag shifts", n, "lines", len(out))
