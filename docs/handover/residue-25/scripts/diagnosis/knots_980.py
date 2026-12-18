"""
Prompt 25 Part B, diagnosis of completeness (ii) at together 980 (after state/terms.md).
_phase_group_knots reads each T's `_friction_F.table` as Levin knots. HybridT forwards
`_friction_F` to R's TkSourceFunctions; ExactTkFunctions (exact_with_the_geometry_of) has none.
  A: the hybrid with every term delegated (as the check)
  B: exact_with_the_geometry_of(R) (as the check)
  C: B with R's `_friction_F` set on each ExactTkFunctions   -> expect C == A bit for bit
  D: A with `_friction_F` hidden from the hybrid               -> expect D == B bit for bit
and the knots each passes, per Levin sub-interval and group.
"""
import sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "/Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/scripts")
import r25_checks as K
import importlib; Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
C = K.C
run = K.b2_checks._run_case
hx = K._hex
shape, x = "together", 980.0

knot_log = []
orig = Q._phase_group_knots
def spy(x_span, regime, signs, Gk_f, Tq_f, Tr_f):
    out = orig(x_span, regime, signs, Gk_f, Tq_f, Tr_f)
    knot_log.append((tuple(regime), tuple(signs), len(out)))
    return out
Q._phase_group_knots = spy

def case_A():
    c, _ = C.build_case(shape, x, "Ep"); return c
def case_B():
    R, _ = C.build_case(shape, x, "R"); return C.exact_with_the_geometry_of(R)
def case_C():
    R, _ = C.build_case(shape, x, "R")
    E = C.exact_with_the_geometry_of(R)
    real = {}
    for k, inputs in ((R.q.k, R.Tq_inputs), (R.r.k, R.Tr_inputs)):
        real[float(k)] = R.Tk_builder(R.model, k, *inputs)
    inner = E.Tk_builder
    def builder(model, k, Tn, Tw):
        f = inner(model, k, Tn, Tw)
        f._friction_F = real[float(k)]._friction_F
        return f
    E.Tk_builder = builder
    return E
def case_D():
    saved = C.HybridT.__getattr__
    def ga(self, name):
        if name == "_friction_F":
            raise AttributeError(name)
        return saved(self, name)
    C.HybridT.__getattr__ = ga
    try:
        c, _ = C.build_case(shape, x, "Ep")
        res = run(c)
    finally:
        C.HybridT.__getattr__ = saved
    return res

res = {}
for name, make in (("A", case_A), ("B", case_B), ("C", case_C)):
    knot_log.clear(); res[name] = run(make()); res[name + "_knots"] = list(knot_log)
knot_log.clear(); res["D"] = case_D(); res["D_knots"] = list(knot_log)
keys = ("total", "total_abserr", "numeric_quad", "WKB_Levin")
for a, b in (("A", "B"), ("C", "A"), ("D", "B")):
    print(f"{a} vs {b}: " + ", ".join(f"{k} {'same' if hx(res[a][k]) == hx(res[b][k]) else 'DIFFER ' + repr(res[a][k]) + ' / ' + repr(res[b][k])}" for k in keys))
for n in "ABCD":
    print(n, "knots per group call:", [k[2] for k in res[n + "_knots"]])
