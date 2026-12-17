"""handover prompt 24 Part B, Q3: per class and column, by k and by piece, the count that differ and the largest |delta| and |delta|/|a| of the
phase repair's classes, for one pair of readings. Pairing is by the physical keys (k, z_source, z_response, ordinals), found independently of
`--compare`'s identity pairing, as a cross-check of it. A = before reading, B = after reading. Usage: q3_analysis.py A.jsonl.gz B.jsonl.gz NAME
Normalisations (each named in its row): T_WKB by |M| of B (T's envelope), G_WKB and new_G_WKB by |amplitude| of B; theta_mod_2pi and theta_residual
also reduced to (-pi, pi]; theta_div_2pi as an integer difference."""
import json, math, sys
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__file__))
from rdlib import Reading

A, B, NAME = Reading(sys.argv[1]), Reading(sys.argv[2]), sys.argv[3]
print(f"# Q3 tables, pair {NAME}\n# A (before) reading {A.path} sha256 {A.sha256}\n# B (after)  reading {B.path} sha256 {B.sha256}")
TWO_PI = 2 * math.pi
wrap = lambda x: (x + math.pi) % TWO_PI - math.pi


class Acc:
    def __init__(self):
        self.n = self.nd = 0; self.mx = 0.0; self.mr = 0.0; self.mn = 0.0; self.mw = 0.0; self.ints = defaultdict(int)
    def add(self, a, b, env=None, kind="float"):
        self.n += 1
        if a == b: return
        self.nd += 1
        d = b - a
        if kind == "int":
            self.ints[int(d)] += 1; self.mx = max(self.mx, abs(d)); return
        self.mx = max(self.mx, abs(d))
        if a != 0: self.mr = max(self.mr, abs(d) / abs(a))
        if env: self.mn = max(self.mn, abs(d) / abs(env))
        self.mw = max(self.mw, abs(wrap(d)))
    def line(self, name, norm=None, w=False, kind="float"):
        if kind == "int":
            top = sorted(self.ints.items(), key=lambda kv: -kv[1])[:6]
            return f"{name:22s} n={self.n:7d} differ={self.nd:7d} max|dN|={self.mx:g} dN histogram (top) {top}"
        s = f"{name:22s} n={self.n:7d} differ={self.nd:7d} max|d|={self.mx:.4g} max|d|/|a|={self.mr:.4g}"
        if norm: s += f" max|d|/{norm}={self.mn:.4g}"
        if w: s += f" max|wrap(d)|={self.mw:.4g}"
        return s


def report(title, groups, spec):
    print(f"\n## {title}")
    for g in sorted(groups, key=str):
        print(f"[{g}]")
        for col, (norm, w, kind) in spec.items():
            acc = groups[g].get(col)
            if acc and acc.n: print("   " + acc.line(col, norm, w, kind))


def value_pairs(c, vt, objkey_fn, ordkey_fn=None):
    """pair the rows of a value table of class c between A and B by (object key, ordinal z); return list of (obj, ord, ra, rb)"""
    def idx(R):
        d = {}
        for p, ordn, vals in R.table(c, vt):
            d[(objkey_fn(R, p), ordn)] = vals
        return d
    ia, ib = idx(A), idx(B)
    missing = (set(ia) ^ set(ib))
    print(f"   [{c}.{vt}] rows A {len(ia)}, rows B {len(ib)}, pairs {len(set(ia) & set(ib))}, unpaired {len(missing)}")
    return [(k[0], k[1], ia[k], ib[k]) for k in sorted(set(ia) & set(ib), key=str)]


def tkey(R, p):
    return R.kinv(R.leaves("TkWKBIntegration", p)["k"])
def gkey(R, p):
    l = R.leaves("GkWKBIntegration", p); return (R.kinv(l["k"]), R.z(l["z_source"]))
def skey(R, p):
    l = R.leaves("GkSource", p); return (R.kinv(l["k"]), R.z(l["z_response"]))

WRAPPED = ("theta_mod_2pi", "theta_residual")
def run_values(title, c, vt, keyfn, cols, envcol_of):
    pairs = value_pairs(c, vt, keyfn)
    groups = defaultdict(lambda: defaultdict(Acc))
    for obj, o, ra, rb in pairs:
        k = obj if not isinstance(obj, tuple) else obj[0]
        pi = rb.get("piece_index")
        for gname in ("all", f"k={k:.5g}", f"piece={pi}"):
            for col in cols:
                a, b = ra.get(col), rb.get(col)
                if a is None or b is None or isinstance(a, tuple) or isinstance(b, tuple): continue
                kind = "int" if col == "theta_div_2pi" else "float"
                env = abs(rb[envcol_of[col]]) if col in envcol_of and rb.get(envcol_of[col]) is not None else None
                groups[gname][col].add(a, b, env, kind)
    spec = {col: (("|" + envcol_of[col] + "_B|") if col in envcol_of else None, col in WRAPPED, "int" if col == "theta_div_2pi" else "float") for col in cols}
    report(title, groups, spec)
    return pairs

# ---- value tables
tcols = ["H_ratio", "friction", "omega_WKB_sq", "WKB_criterion", "analytic_T_rad", "analytic_Tprime_rad", "analytic_T_w", "analytic_Tprime_w", "theta_mod_2pi", "theta_div_2pi", "theta_residual", "T_WKB"]
run_values("TkWKBValue (by k, by piece of B)", "TkWKBIntegration", "TkWKBValue", tkey, tcols, {"T_WKB": "M"})
gcols = ["H_ratio", "omega_WKB_sq", "WKB_criterion", "analytic_G_rad", "analytic_Gprime_rad", "analytic_G_w", "analytic_Gprime_w", "theta_mod_2pi", "theta_div_2pi", "theta_residual", "G_WKB"]
run_values("GkWKBValue (by k, by piece of B)", "GkWKBIntegration", "GkWKBValue", gkey, gcols, {"G_WKB": "amplitude"})
scols = ["G", "Gprime", "H_ratio", "omega_WKB_sq", "WKB_criterion", "analytic_G_rad", "analytic_Gprime_rad", "z_init", "theta_mod_2pi", "theta_div_2pi", "theta_residual", "G_WKB", "new_G_WKB", "abs_G_WKB_err", "rel_G_WKB_err", "sin_coeff", "cos_coeff"]
run_values("GkSourceValue (by k, by piece of B)", "GkSource", "GkSourceValue", skey, scols, {"G_WKB": "amplitude", "new_G_WKB": "amplitude"})

# ---- rows: sin_coeff etc
def rows_by(R, c, keyfn):
    rr = R.rows(c); return {keyfn(R, d): v for d, v in rr.items()}
def run_rows(title, c, keyfn, cols, kindfn):
    ra, rb = rows_by(A, c, keyfn), rows_by(B, c, keyfn)
    print(f"\n## {title}: rows A {len(ra)}, B {len(rb)}, paired {len(set(ra) & set(rb))}, unpaired {len(set(ra) ^ set(rb))}")
    groups = defaultdict(lambda: defaultdict(Acc))
    for key in sorted(set(ra) & set(rb), key=str):
        k = key[0] if isinstance(key, tuple) else key
        for gname in ("all", f"k={k:.5g}"):
            for col in cols:
                a, b = ra[key].get(col), rb[key].get(col)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                    groups[gname][col].add(a, b, None, kindfn(col))
    report(title, groups, {col: (None, False, kindfn(col)) for col in cols})
run_rows("TkWKBIntegration rows", "TkWKBIntegration", tkey, ["sin_coeff", "cos_coeff", "T_init", "Tprime_init", "z_init", "init_efolds_subh", "WKB_violation_z", "WKB_violation_efolds_subh", "stage_1_compute_steps", "stage_2_compute_steps", "stage_1_RHS_evaluations", "stage_2_RHS_evaluations", "friction_compute_steps"], lambda c: "int" if "steps" in c or "RHS_ev" in c else "float")
run_rows("GkWKBIntegration rows", "GkWKBIntegration", gkey, ["sin_coeff", "cos_coeff", "G_init", "Gprime_init", "z_init", "init_efolds_subh", "stage_1_compute_steps", "stage_2_compute_steps", "stage_1_RHS_evaluations", "stage_2_RHS_evaluations"], lambda c: "int" if "steps" in c or "RHS_ev" in c else "float")

# ---- GkSourcePolicyData
def pdkey(R, d):
    l = R.leaves("GkSourcePolicyData", d); sl = R.leaves("GkSource", l["source"]); return (R.kinv(l["k"]), R.z(sl["z_response"]))
def pdrows(R):
    out = {}
    for d, v in R.rows("GkSourcePolicyData").items():
        v = dict(v); md = json.loads(v["metadata"]) if isinstance(v.get("metadata"), str) else {}
        v["dtheta_dlogz"] = md.get("Levin_z_dtheta_dlogz"); out[pdkey(R, d)] = v
    return out
pa, pb = pdrows(A), pdrows(B)
print(f"\n## GkSourcePolicyData: rows A {len(pa)}, B {len(pb)}, paired {len(set(pa) & set(pb))}")
groups = defaultdict(lambda: defaultdict(Acc))
for key in sorted(set(pa) & set(pb), key=str):
    for gname in ("all", f"k={key[0]:.5g}"):
        for col in ("type", "quality", "crossover_z", "Levin_z", "dtheta_dlogz"):
            a, b = pa[key].get(col), pb[key].get(col)
            if a is None and b is None: groups[gname][col].add(0, 0); continue
            if (a is None) != (b is None): groups[gname][col].add(0, 1e300); continue
            groups[gname][col].add(a, b, None, "int" if col in ("type", "quality") else "float")
report("GkSourcePolicyData columns", groups, {c: (None, False, "int" if c in ("type", "quality") else "float") for c in ("type", "quality", "crossover_z", "Levin_z", "dtheta_dlogz")})

# ---- QuadSourceIntegral
def qkey(R, d):
    l = R.leaves("QuadSourceIntegral", d)
    return (R.kinv(l["k"]), R.kinv(l["q"]), R.kinv(l["r"]), R.z(l["z_response"]))
qa, qb = rows_by(A, "QuadSourceIntegral", qkey), rows_by(B, "QuadSourceIntegral", qkey)
print(f"\n## QuadSourceIntegral: rows A {len(qa)}, B {len(qb)}, paired {len(set(qa) & set(qb))}, unpaired {len(set(qa) ^ set(qb))}")
groups = defaultdict(lambda: defaultdict(Acc)); beyond = defaultdict(int); tot = defaultdict(int)
for key in sorted(set(qa) & set(qb), key=str):
    a, b = qa[key], qb[key]
    for gname in ("all", f"k={key[0]:.5g}"):
        for col in ("b", "analytic_rad", "eta_source_max", "eta_response", "numeric_quad", "numeric_quad_converged", "numeric_quad_compute_steps", "numeric_quad_RHS_evaluations", "WKB_Levin", "total"):
            x, y = a.get(col), b.get(col)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool): groups[gname][col].add(x, y, None, "int" if col.endswith(("steps", "evaluations")) else "float")
            elif isinstance(x, bool): groups[gname][col].add(int(x), int(y), None, "int")
        tot[gname] += 1
        if a["total"] != b["total"] and abs(b["total"] - a["total"]) > max(abs(a["total_abserr"] or 0), abs(b["total_abserr"] or 0)): beyond[gname] += 1
report("QuadSourceIntegral columns", groups, {c: (None, False, "int" if c.endswith(("steps", "evaluations", "converged")) else "float") for c in ("b", "analytic_rad", "eta_source_max", "eta_response", "numeric_quad", "numeric_quad_converged", "numeric_quad_compute_steps", "numeric_quad_RHS_evaluations", "WKB_Levin", "total")})
print("\nrows whose |delta total| exceeds the larger of the two rows' own total_abserr, by group:", {g: f"{beyond[g]} of {tot[g]}" for g in sorted(tot)})
