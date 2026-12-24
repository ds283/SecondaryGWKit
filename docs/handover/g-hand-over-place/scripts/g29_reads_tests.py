"""Condition 4: which committed test modules read `bessel_modulus_phase` below x = 0.1 at nu other than 0.5, or anywhere with a wrong turn count. The tests are run as they are, with the function wrapped to record. -> out/reads_tests.txt"""
import importlib, io, sys, unittest, warnings, contextlib
from collections import defaultdict
from math import pi
warnings.simplefilter("ignore")
from ComputeTargets.tests import test_phase_groups as P
real, seen, bad = P.bessel_modulus_phase, {}, defaultdict(int)
def rec(nu, x):
    k = f"{nu:.3f}"
    seen[k] = min(seen.get(k, 9e99), float(x))
    try:
        r = real(nu, x)
    except AssertionError:
        bad[k, "raised"] += 1; raise
    if x < 3 and not 0 < r[1] < pi: bad[k, "silent"] += 1
    if x < 0.1 and abs(nu - .5) > 1e-6: bad[k, "x<0.1"] += 1
    return r
P.bessel_modulus_phase = rec
for n in sys.argv[1:]:
    seen.clear(); bad.clear()
    m = importlib.import_module(n)
    buf = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        r = unittest.TextTestRunner(stream=buf).run(unittest.defaultTestLoader.loadTestsFromModule(m))
    print(n, "tests", r.testsRun, "failures", len(r.failures), "errors", len(r.errors), "skipped", len(r.skipped), "smallest x:", {k: float(f"{v:.4g}") for k, v in sorted(seen.items())}, "bad:", dict(bad), flush=True)
