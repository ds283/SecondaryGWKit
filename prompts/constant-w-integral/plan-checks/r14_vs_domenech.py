"""analytic_integral (spec 04 R14, this repository's) against the Domenech oracle's finite-range
form (the review's corrected (4.10) with (4.11), by scipy.quad), on the fixture cases.
"""

import sys

sys.path.insert(0, ".")
from ComputeTargets.QuadSourceIntegral import analytic_integral
from ComputeTargets.tests.test_quadsource_integral import Case, SHAPES, X_RESP_VALUES
from ComputeTargets.tests.domenech import total_from_I_rev
from LiouvilleGreen.bessel_phase import bessel_phase

for b in (0.0, 0.2):
    worst = 0
    for shape in SHAPES:
        for x in X_RESP_VALUES:
            c = Case(b=b, shape=shape, x_resp=x, exact=True)
            tau = c.model.functions.tau

            class Z:
                def __init__(s, z):
                    s.z = z

            zr, zm = Z(c.z_resp), Z(c.z_source_max)
            xm = 1.1 * max(shape.k, shape.q, shape.r) * tau(c.z_resp)
            p = lambda nu: bessel_phase(
                nu + b, xm, phase_atol=1e-12, amplitude_rtol=1e-12
            )
            a = analytic_integral(
                c.model,
                c.k.k,
                c.q.k,
                c.r.k,
                zr,
                max_z=zm,
                min_z=zr,
                b=b,
                Bessel_0pt5=p(0.5),
                Bessel_2pt5=p(2.5),
                rtol=1e-12,
                atol=1e-45,
            )
            o = total_from_I_rev(
                shape.k, shape.q, shape.r, tau(c.z_resp), tau(c.z_source_max), b
            )
            rel = abs(a["value"] - o["total"]) / abs(o["total"])
            worst = max(worst, rel)
            print(
                f"b={b} {shape.name:12s} x_resp={x:6.0f} ours={a['value']:+.12e} domenech={o['total']:+.12e} rel={rel:.1e} "
                f"bounds ours={a['abserr']/abs(a['value']):.1e} oracle={o['total_error']/abs(o['total']):.1e}"
            )
    print(f"b={b}: worst {worst:.2e}\n")
