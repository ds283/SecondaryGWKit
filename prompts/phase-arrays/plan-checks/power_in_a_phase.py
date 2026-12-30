"""Why test_levin_knots.test_b3 moves: ** in the phase, not the memory order of the basis. Needs prototype.patch."""

import numpy as np

import AdaptiveLevin.levin_quadrature as lq
from AdaptiveLevin.tests.test_levin_knots import load_parent_08

f = [lambda x: np.exp(-x), lambda x: np.cos(x)]
kwargs = dict(atol=1e-16, rtol=1e-8, depth_max=12)
frozen = load_parent_08()
on_grid = lq._Basis_SinCos.basis_on_grid


def fortran(self, grid, cache):
    return tuple(np.asfortranarray(a) for a in on_grid(self, grid, cache))


def loop(self, grid, cache):
    samples = [self.eval_basis_and_arguments(x) for x in grid]
    return tuple(np.array([s[i] for s in samples], dtype=float).T for i in (0, 1))


PHASES = {
    "(x - 0.5) ** 2": lambda x: 1.0e3 * (x - 0.5) ** 2,
    "(x - 0.5) * (x - 0.5)": lambda x: 1.0e3 * ((x - 0.5) * (x - 0.5)),
}
for text, phase in PHASES.items():
    theta = {"theta": phase, "theta_deriv": lambda x: 2.0e3 * (x - 0.5)}
    old = frozen.adaptive_levin_sincos((0.0, 1.0), f, theta, **kwargs)
    for name, method in (("arrays", on_grid), ("arrays, other memory order", fortran), ("loop", loop)):  # fmt: skip
        lq._Basis_SinCos.basis_on_grid = method
        new = lq.adaptive_levin_sincos((0.0, 1.0), f, theta, **kwargs)
        print(f"{text:22s} {name:27s} value same {new['value'] == old['value']}, abserr same {new['abserr'] == old['abserr']}")  # fmt: skip
