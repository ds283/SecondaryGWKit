"""Off-ladder only: the realistic Case's build time (produced T and ProducerGk) at one rung."""
import json, os, sys, time, warnings
from pathlib import Path
warnings.simplefilter("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "docs" / "handover"), str(REPO)]
from realistic_large_x import RUNS, scaled_shape, seed_fixtures
from ComputeTargets.tests.test_quadsource_integral import SHAPES, Case, w_of_b
from ComputeTargets.tests.realistic_producers import ProducerGk
shape_name, x = sys.argv[1], float(sys.argv[2])
assert x not in RUNS[shape_name], "on the ladder: refused"
base = [s for s in SHAPES if s.name == shape_name][0]
w = w_of_b(0.0); shape = scaled_shape(base, x)
t0 = time.perf_counter(); seed_fixtures(w, shape, x); t1 = time.perf_counter()
case = Case(b=0.0, shape=shape, x_resp=x, exact=False); t2 = time.perf_counter()
gk = case.gk
rec = {"shape": shape_name, "x_resp": x, "fixtures_s": t1 - t0, "case_build_s": t2 - t1,
       "G": type(gk).__name__, "load": os.getloadavg()}
if isinstance(gk, ProducerGk):
    rec.update(sources=len(gk.objects), nodes=len(gk.model.z_nodes), seeded=sum(o.z_source.z > gk.z_seed for o in gk.objects))
rec["Tq_WKB_samples"] = len(case.Tq_inputs[1].values); rec["Tr_WKB_samples"] = len(case.Tr_inputs[1].values)
print(json.dumps(rec))
