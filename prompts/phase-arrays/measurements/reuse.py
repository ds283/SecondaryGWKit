"""How much of a source integral is computed more than once? reuse.py FOLDER, a folder of Levin calls saved by
docs/one-loop-planning/levin-profile/profile_levin.py capture. Runs the four groups in which G, q and r all oscillate:

  as it is    each group by itself, as production does
  one group   a value already computed at an abscissa in the same group is looked up
  four groups the same, with the values of G, q and r shared by the four groups
"""

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

from ComputeTargets import phase_groups as PG
from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

H = load("harness26")
asked, computed = Counter(), Counter()


def remembered(name, g):
    """g, computed once for each abscissa. g(x) returns an array, or a tuple of arrays."""
    store = {}

    def h(x, *args, **kwargs):
        one = not isinstance(x, np.ndarray)
        points = [x] if one else x.tolist()
        new = [v for v in dict.fromkeys(points) if v not in store]
        asked[name] += len(points)
        computed[name] += len(new)
        if new:
            out = g(np.array(new), *args, **kwargs)
            rows = (
                zip(*(np.asarray(o).tolist() for o in out))
                if isinstance(out, tuple)
                else out.tolist()
            )
            store.update(zip(new, rows))
        out = [store[v] for v in points]
        if one:
            return out[0]
        return (
            tuple(np.array(o) for o in zip(*out))
            if isinstance(out[0], tuple)
            else np.array(out)
        )

    return h


def groups(record, share):
    """The callables of the four groups, all from one record's factors, which remember values if `share`."""
    active = record["theta"]["theta"].__closure__[0].cell_contents
    factors = [factor for _, factor in active]
    terms_at = next(
        c.cell_contents
        for c in record["f"][0].__closure__
        if hasattr(c.cell_contents, "__wrapped__")
    )
    evaluate = terms_at.__wrapped__
    if share:
        for name, factor in zip("Gqr", factors):
            phase = factor.phase
            table = phase._leading._table
            if "end_partial" not in vars(table):  # q and r have one table between them
                table.end_partial = share("G table" if name == "G" else "q, r table", table.end_partial)  # fmt: skip
            for method in ("raw_theta", "theta_mod_2pi"):
                setattr(
                    phase, method, share(f"{name} {method}", getattr(phase, method))
                )
            if name == "G":
                phase.theta_deriv = share("G theta_deriv", phase.theta_deriv)
            else:
                factor._f.omega = share(name + " omega", factor._f.omega)
        flat = share(
            "amplitudes",
            lambda x: tuple(v + 0.0 * x for t in evaluate(x) for v in t[1:]),
        )
        signs = [t[0] for t in evaluate(np.array([record["x_span"][0]]))]

        def terms(x):
            v = flat(x)
            return [(s, v[2 * n], v[2 * n + 1]) for n, s in enumerate(signs)]

        terms_at = PG.lru_cache(maxsize=1024)(lambda raw: terms(np.frombuffer(raw)))
        by_grid = terms_at
        terms_at = lambda x: by_grid(x.tobytes()) if isinstance(x, np.ndarray) else terms(x)  # fmt: skip
    out = []
    for n, sign in enumerate(PG.group_signs((True, True, True))):
        a = list(zip(sign, factors))
        f = [PG._component(terms_at, n, slot) for slot in (1, 2)]
        out.append((f, {"theta": PG._composed_raw_theta(a), "theta_mod_2pi": PG._composed_theta_mod_2pi(a), "theta_deriv": PG._composed_theta_deriv(a)}))  # fmt: skip
    return out


def main(folder):
    paths = [
        p
        for p in sorted(Path(folder).glob("c*.pkl"))
        if len(H.load_record(p)["theta"]["theta"].__closure__[0].cell_contents) == 3
    ]
    for label in ("as it is", "one group", "four groups"):
        asked.clear(), computed.clear()
        records = [H.load_record(p) for p in paths]
        shared = groups(records[0], remembered) if label == "four groups" else None
        seconds, same = [], True
        for n, r in enumerate(records):
            f, theta = r["f"], r["theta"]
            if label == "one group":
                f, theta = groups(r, remembered)[n]
            if shared:
                f, theta = shared[n]
            t = time.perf_counter()
            data = adaptive_levin_sincos(r["x_span"], f, theta=theta, **r["kw"])
            seconds.append(time.perf_counter() - t)
            same = (
                same and data["value"] == r["value"] and data["abserr"] == r["abserr"]
            )
        print(f"{label:12s} {sum(seconds):5.1f} s ({', '.join(f'{s:.1f}' for s in seconds)}); same values and errors: {same}")  # fmt: skip
        if asked:
            print("             computed / asked for: " + ", ".join(f"{k} {computed[k]}/{asked[k]}" for k in asked))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1])
