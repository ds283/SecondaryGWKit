"""handover prompt 29, Part C: what N_G moves in prompt 25's fixture. No integral, no producer run: the sources of the fixture's G grid, how many lie above the
seed depth (seeded) and which depth the shallowest phase source has, per (b, shape, rung, N_G).   python -B g29_fixture_geometry.py"""

import sys
from math import log
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "docs/handover/t-hand-over-place/scripts")]

import d28a_cells as K  # noqa: E402
from ComputeTargets.tests import realistic_producers as rp  # noqa: E402
from ComputeTargets.tests.test_quadsource_integral import PRODUCTION_SAMPLES_PER_LOG10Z, SHAPES, FakeModel, log_grid, w_of_b, z_at_tau  # noqa: E402

DEPTHS = (-0.5, 0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5)
D = K.D
for b in (0.0, 0.2):
    w = w_of_b(b)
    model = FakeModel(w)
    for name, rungs in D.LADDER.items():
        base = next(s for s in SHAPES if s.name == name)
        for x in rungs:
            s = D.A2.scaled_shape(base, x)
            z_resp = z_at_tau(model, x / (s.r * w**0.5))
            zc = z_at_tau(model, s.G_cross_x / s.k)
            grid = log_grid(1 + zc, 1 + z_resp, PRODUCTION_SAMPLES_PER_LOG10Z)
            src = rp.response_anchored_grid(grid, z_resp)[0]
            N = [log(s.k * (1 + z) / model.Hubble(z)) for z in src]
            bg = type("M", (), dict(k=s.k, H0=model.H0, m=model.p - 1.0))
            seeded = {}
            for n in DEPTHS:
                rp.G_SEED_EFOLDS_SUBH = n
                seeded[n] = sum(z > rp.G_seed_z(bg) for z in src)
            print(f"b={b:g} {name:9s} {x:7.0e} sources {len(src):4d}, integral reads the phase from N={log(s.k*(1+zc)/model.Hubble(zc)):.3f}, shallowest source N={N[0]:.3f}, step {N[1]-N[0]:.4f}; seeded at N_G:", {n: c for n, c in seeded.items()})
