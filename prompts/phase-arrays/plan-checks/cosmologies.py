"""Do H, w and c_s^2 give the same bits on an array as point by point, on all three cosmologies? And how fast? Needs prototype.patch."""

import importlib
import inspect
import time

import numpy as np

from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units import Mpc_units

units = Mpc_units()
z = np.expm1(np.sort(np.random.default_rng(3).uniform(0.5, 35, 20000)))
models = [LambdaCDM(0, units, Planck2018())]
for name in ("QCD_Cosmology", "QCD_Consistent_Cosmology"):
    module = importlib.import_module("CosmologyModels.GenericEOS." + name)
    own = [c for c in vars(module).values() if inspect.isclass(c) and c.__module__ == module.__name__]  # fmt: skip
    models.append(own[0](0, units, Planck2018()))
for model in models:
    x = z
    if hasattr(model, "integration_break_points"):  # both sides of every break point
        b = model.integration_break_points(1.0, 1e15)
        x = np.concatenate([z] + [np.expm1(np.nextafter(b, s)) for s in (-1, 99)] + [np.expm1(b)])  # fmt: skip
    for name in ("Hubble", "wBackground", "wPerturbations"):
        f = getattr(model, name)
        t0 = time.perf_counter()
        scalar = np.array([f(v) for v in x.tolist()])
        t1 = time.perf_counter()
        array = f(x)
        spread = z[:: z.size // 176][:176]
        t2 = time.perf_counter()
        for _ in range(50):
            f(spread)
        t3 = time.perf_counter()
        print(
            f"{type(model).__name__:25s} {name:15s} {int((scalar != array).sum())} of {x.size} differ;"
            f" {1e6 * (t1 - t0) / x.size:.2f} us a point, {1e6 * (t3 - t2) / 50 / 176:.2f} in arrays of 176"
        )
