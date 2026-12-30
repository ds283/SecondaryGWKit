"""Which memory shared by the four phase groups, and what does it cost in memory? designs.py DESIGN FOLDER, one design a
process. FOLDER holds the Levin calls of a row, saved by docs/one-loop-planning/levin-profile/profile_levin.py capture.

The memory sits where production could put it, in objects that build_phase_groups makes for one call: a wrapper round each
of G, q and r. Nothing outside is patched, unlike reuse.py. The designs:

  today         build_phase_groups as it is: a memory of 1,024 grids, for the amplitudes only
  grids-1024    a memory keyed on whole grids, for the phases and omega too, each of the last 1,024 grids
  grids         the same, of every grid
  grids-ends    grids, and the phases at single points (the ends of regions) remembered too
  grids-table   grids-ends, and the cumulative table keeps its answer for the last grid it was given: q and r ask it
                the same question one after the other
  points        a memory keyed on single abscissae, of every abscissa
"""

import resource
import sys
import time
from functools import lru_cache
from math import exp
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

from ComputeTargets import phase_groups as PG
from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

H = load("harness26")
design, folder = sys.argv[1:3]


class Points:
    """g, computed once at each abscissa. The values are kept in one growing array, and a dictionary says where."""

    def __init__(self, g):
        self.g, self.where, self.values = g, {}, np.empty((8, 4096))
        self.asked = 0

    def __call__(self, x):
        if not isinstance(x, np.ndarray):
            return self.g(x)
        points, where = x.tolist(), self.where
        self.asked += len(points)
        new = [v for v in points if v not in where]
        if new:
            new = list(dict.fromkeys(new))
            n = len(where)
            values = np.atleast_2d(self.g(np.array(new)))
            if n + len(new) > self.values.shape[1]:
                self.values = np.concatenate([self.values, np.empty_like(self.values)], axis=1)  # fmt: skip
            self.values = self.values[: values.shape[0]]
            self.values[:, n : n + len(new)] = values
            where.update(zip(new, range(n, n + len(new))))
        out = self.values[:, [where[v] for v in points]]
        return out[0] if out.shape[0] == 1 else out

    def report(self):
        return f"{len(self.where)}/{self.asked}"


class Grids:
    def __init__(self, g, size):
        self.g = g
        self.kept = lru_cache(maxsize=size)(lambda raw: g(np.frombuffer(raw)))

        self.point = lru_cache(maxsize=16384)(g) if design in ("grids-ends", "grids-table") else g  # fmt: skip

    def __call__(self, x):
        return self.kept(x.tobytes()) if isinstance(x, np.ndarray) else self.point(x)

    def report(self):
        i = self.kept.cache_info()
        return f"{i.misses}/{i.misses + i.hits} grids"


memories = {}


def remember(name, g):
    m = Points(g) if design == "points" else Grids(g, 1024 if design == "grids-1024" else None)  # fmt: skip
    memories[name] = m
    return m


def wrapped(name, factor):
    phase = SimpleNamespace(
        raw_theta=remember(name + " theta", lambda x: factor.phase.raw_theta(x, x_is_log=True)),  # fmt: skip
        theta_mod_2pi=remember(name + " theta_mod_2pi", lambda x: factor.phase.theta_mod_2pi(x, x_is_log=True)),  # fmt: skip
    )
    out = SimpleNamespace()
    out.phase = SimpleNamespace(
        raw_theta=lambda x, x_is_log: phase.raw_theta(x),
        theta_mod_2pi=lambda x, x_is_log: phase.theta_mod_2pi(x),
    )
    if name == "G":
        out.value = factor.value
        out.theta_deriv = remember("G theta_deriv", factor.theta_deriv)
        return out
    f = factor._f
    omega = remember(name + " omega", lambda x: f.omega(x, z_is_log=True))
    e = lambda x: np.exp(x) if isinstance(x, np.ndarray) else exp(x)
    out.theta_deriv = lambda x: omega(x) * e(x)

    def values(x, one_plus_z):
        M = f.M(x, z_is_log=True)
        return M, one_plus_z * M * f.dlnM_dz(x, z_is_log=True), one_plus_z * M * omega(x)  # fmt: skip

    out.values = values
    return out


def main():
    records = [H.load_record(p) for p in sorted(Path(folder).glob("c*.pkl"))]
    records = [r for r in records if len(r["theta"]["theta"].__closure__[0].cell_contents) == 3]  # fmt: skip
    first = records[0]
    factors = [f for _, f in first["theta"]["theta"].__closure__[0].cell_contents]
    terms_at = next(c.cell_contents for c in first["f"][0].__closure__ if hasattr(c.cell_contents, "__wrapped__"))  # fmt: skip
    if design == "grids-table":
        for table in {id(t): t for t in (f.phase._leading._table for f in factors)}.values():  # fmt: skip
            last = Grids(table.end_partial, 1)
            table.end_partial = last
    if design != "today":
        inside = dict(zip(terms_at.__wrapped__.__code__.co_freevars, (c.cell_contents for c in terms_at.__wrapped__.__closure__)))  # fmt: skip
        same_T = factors[1]._f is factors[2]._f
        factors = [wrapped(n, f) for n, f in zip("Gqr", factors)]
        if same_T:
            factors[2] = factors[1]
        G, Tq, Tr = factors
        signs = PG.group_signs((True, True, True))

        def evaluate(x):
            opz = np.exp(x) if isinstance(x, np.ndarray) else exp(x)
            z = opz - 1.0
            h = inside["Hubble"](z)
            over = 1.0 / (h * h)
            a, b = PG.source_coefficients(inside["w_background"](z))
            terms = PG.phase_group_terms((True, True, True), a, b, G.value(x), Tq.values(x, opz), Tr.values(x, opz))  # fmt: skip
            return np.array([v * over for t in terms for v in t[1:]])

        kept = remember("amplitudes", evaluate)

        def terms_at(x):
            v = kept(x)
            return [(s, v[2 * n], v[2 * n + 1]) for n, s in enumerate(signs)]

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    seconds, same = [], True
    for n, (group, record) in enumerate(
        zip(PG.group_signs((True, True, True)), records)
    ):
        a = list(zip(group, factors))
        theta = {"theta": PG._composed_raw_theta(a), "theta_mod_2pi": PG._composed_theta_mod_2pi(a), "theta_deriv": PG._composed_theta_deriv(a)}  # fmt: skip
        f = [PG._component(terms_at, n, slot) for slot in (1, 2)]
        t = time.perf_counter()
        data = adaptive_levin_sincos(record["x_span"], f, theta=theta, **record["kw"])
        seconds.append(time.perf_counter() - t)
        same = (
            same
            and data["value"] == record["value"]
            and data["abserr"] == record["abserr"]
        )
    grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 2**20
    print(f"{design:11s} {sum(seconds):5.1f} s ({', '.join(f'{s:.1f}' for s in seconds)}); memory grew {grown:4.0f} MB; same values and errors: {same}")  # fmt: skip
    if memories:
        print("            computed / asked for: " + ", ".join(f"{k} {m.report()}" for k, m in memories.items()))  # fmt: skip


main()
