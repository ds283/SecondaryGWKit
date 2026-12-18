"""Off-ladder test of the completeness check's mechanics, at together x_resp = 300."""
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "/Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/scripts")
import r25_checks as K
C = K.C
run = K.b2_checks._run_case
hx = K._hex
R_case, _ = C.build_case("together", 300.0, "R"); R = run(R_case)
n_case, _ = C.build_case("together", 300.0, "R"); C.apply_hybrid(n_case, set()); n = run(n_case)
a_case, _ = C.build_case("together", 300.0, "Ep"); Ep = run(a_case)
G = run(C.exact_with_the_geometry_of(R_case))
for k in R: print("(i)", k, hx(R[k]), hx(n[k]), hx(R[k]) == hx(n[k]))
for k in Ep: print("(ii)", k, repr(Ep[k]), repr(G[k]), hx(Ep[k]) == hx(G[k]))
