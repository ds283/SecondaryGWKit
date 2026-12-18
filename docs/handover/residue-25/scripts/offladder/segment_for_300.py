"""Off-ladder (together 300): R - all five without HybridT.segment_for (B2's HybridT, which
forwards it to the real object) against the exact flavour on R's geometry."""
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "/Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/scripts")
import r25_checks as K
C = K.C
del C.HybridT.segment_for
run = K.b2_checks._run_case
R_case, _ = C.build_case("together", 300.0, "R")
a_case, _ = C.build_case("together", 300.0, "Ep"); Ep = run(a_case)
G = run(C.exact_with_the_geometry_of(R_case))
for k in Ep: print("(ii) without segment_for", k, repr(Ep[k]), repr(G[k]), Ep[k] == G[k])
