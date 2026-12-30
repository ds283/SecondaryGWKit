"""Does numpy give the same bits on an array as math does on each number, and does ** ? Part 1 of phase-arrays' plan checks."""

import math

import numpy as np

rng = np.random.default_rng(1)
N = 200_000
RANGES = {
    "exp": (-40.0, 40.0),
    "log": (1e-12, 1e16),
    "log1p": (0.0, 1e16),
    "expm1": (-1.0, 40.0),
    "sqrt": (0.0, 1e30),
    "sin": (-20.0, 20.0),
    "cos": (-20.0, 20.0),
}
for name, (a, b) in RANGES.items():
    x = rng.uniform(a, b, N)
    if a >= 0 and b > 1e6:
        x = np.exp(rng.uniform(math.log(max(a, 1e-12)), math.log(b), N))
    scalar = np.array([getattr(math, name)(v) for v in x.tolist()])
    array = getattr(np, name)(x)
    pieces = [getattr(np, name)(x[i : i + n]) for n in range(1, 61) for i in (0, 7)]
    ok = all(
        np.array_equal(p, scalar[i : i + n])
        for p, (n, i) in zip(pieces, [(n, i) for n in range(1, 61) for i in (0, 7)])
    )
    print(
        f"{name:6s} {int((scalar != array).sum())} of {N} differ; lengths 1 to 60 all the same: {ok}"
    )
x = rng.uniform(-1e9, 1e9, N)
print(
    "fmod  ",
    int(
        (
            np.array([math.fmod(v, 2 * math.pi) for v in x.tolist()])
            != np.fmod(x, 2 * math.pi)
        ).sum()
    ),
    f"of {N} differ",
)

x = rng.random(N)
print(
    "x**2  ",
    int((np.array([v**2 for v in x.tolist()]) != x**2).sum()),
    f"of {N} differ;",
    "x*x:",
    int((np.array([v * v for v in x.tolist()]) != x * x).sum()),
)
a, b, c = (rng.uniform(-1e8, 1e8, N) for _ in range(3))
scalar = np.array([sum(t) for t in zip(a.tolist(), b.tolist(), c.tolist())])
print(
    "sum() of three terms:", int((scalar != sum((a, b, c))).sum()), f"of {N} differ;",
    "added one by one:",
    int((np.array([(0.0 + p) + q + r for p, q, r in zip(a.tolist(), b.tolist(), c.tolist())]) != a + b + c).sum()),
)  # fmt: skip
