"""
handover prompt 29, Part B (sections 2.1, 2.2): both sides of G's hand-over on production's models. One cell,
(model, k). The method and every definition are `state/terms.md`'s; this docstring says what is in the output.

1. NUMERICAL RUNS, by numeric_with_phase_cut's undecorated function. At production's tolerances and in
   production's "stop" mode, one per source node and per log-midpoint above z_e4 (the cut of today, the deepest
   any arrangement has), keeping the run's own dense solution: it gives (G, G') at every z_eN and at
   every shifted stop. At "tight" and "tightest" (100 and 1000 times tighter), one per scored midpoint: the
   references. At "tight", one per quarter point of the density measurement. The row nearest N = 8 is
   reached by a carry (two solutions from the row nearest 6, by linearity) at the levels of CARRY.
2. THE REPRESENTATION: production's GkWKBIntegration for each source, seeded or started as the
   arrangement says (constructor, Gk_WKB_payload, store()), at the source nodes and at the midpoints. An
   object at a midpoint is what a stored row at that source would hold.
3. THE CONSUMER: per (row, arrangement, storage depth), assemble_GkSource_values, _classify_crossover and
   GkSourcePolicyData's functions, read at the scored midpoints.
4. The join and the density builds.

OUTPUT. `<out>.json`: facts, counts, anchors, checks, timings. `<out>.data.json.gz`: every scored value, floats
in Python's repr (exact). Its keys:
  mid, quarter      the scored redshifts z_s: `z`, its depth `N`, and `i`, the interval's upper source node (index
                    into `src`, whose depths are `src_N`)
  src, rows         source nodes (descending); the rows, with z_r, N_r, kind
  ref[r]            for row r at `mid`: G, Gp (tight), G2, Gp2 (tightest), A, rate; null where z_s < z_r
  refq[r]           the same at `quarter`: G, Gp, A, rate
  prod[r]           the production-level numerical G at `mid` (null where not run)
  direct[seed][r]   the representation evaluated directly at `mid`: G, lnA, th (theta mod 2 pi)
  builds            a list: row, arrangements (names sharing it), type, quality, cross, numeric and phase
                    regions, and `num` (numeric spline), `G`, `lnA`, `th`, `rate` (phase side), each at `mid`
  density           a list: row, place, region and at `quarter`: the same readings, unrefined and refined
  join              a list: arrangement, row: seeded and started ln A and theta, production and tight seeds
Arrays that are equal are stored once: a value that is a string "@n" is entry n of `arrays`.
What the consumer hands on for a mixed row is the numeric spline above `cross` and the phase below it.

    python -B g29_prod.py --model LambdaCDM|QCD --k K_INV --out PATH.json [--offlist]
"""

import argparse
import contextlib
import gzip
import importlib
import io
import json
import time
from collections import Counter, defaultdict
from math import atan2, cos, exp, expm1, log, log1p, pi, sin, sqrt
from pathlib import Path
from unittest import mock

import numpy as np

import g29_common as G
from g29_common import C, xp

from ComputeTargets.BackgroundModel import (
    BREAK_POINT_ALL,
    BREAK_POINT_DISCONTINUITY,
    _cosmology_break_points,
)
from ComputeTargets.GkNumericIntegration import RHS, GkNumericIntegration, GkNumericValue
from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData, _classify_crossover
from ComputeTargets.GkWKBIntegration import GkWKBIntegration
from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
from ComputeTargets.tests import gk_exact_phase_standin as gs
from CosmologyConcepts import redshift, redshift_array
from MetadataConcepts import GkSourcePolicy
from config.defaults import (
    DEFAULT_FLOAT_PRECISION as PREC,
    DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_GK_NUMERIC_REL_TOLERANCE,
)

NP = importlib.import_module("Quadrature.integrators.numeric_with_phase_cut")
GK = gs.GK_MODULE
LEVELS = {
    "prod": (DEFAULT_GK_NUMERIC_ABS_TOLERANCE, DEFAULT_GK_NUMERIC_REL_TOLERANCE),
    "tight": (1.0e-12, 1.0e-10),
    "tightest": (1.0e-13, 1.0e-11),
}
assert LEVELS["prod"] == (1.0e-10, 1.0e-8)
JOINED = (-1.0, -0.5) + tuple(0.25 * i for i in range(15))
SHIFTED = (0.5, 1.0, 1.5, 2.0, 2.5)
ROW_LO, ROW_HI = -1.5, 4.5
EXTRA_ROWS = (5.0, 6.0)
DEEP_N = 8.0
ELSEWHERE = 10
CARRY = (("G", 1.0e-14, 1.0e-12), ("G2", 1.0e-15, 1.0e-13))


# -- the numerical G ----------------------------------------------------------------------------


# The consumer is read at log(1+z), as the quadrature reads it, formed by log1p.


class Numeric:
    def __init__(self, M, kx):
        self.M, self.kx = M, kx
        self.proxy = G.p2._Proxy(M["model"])
        self.runs, self.seconds = Counter(), Counter()

    def _call(self, z_s, zs, level, y0, **kw):
        atol, rtol = LEVELS[level] if isinstance(level, str) else level
        t0 = time.perf_counter()
        out = NP.numeric_with_phase_cut._function(
            self.proxy, self.kx, z_s, zs, initial_value=y0[0], initial_deriv=y0[1], RHS=RHS,
            omega_sq=Gk_omegaEff_sq, atol=atol, rtol=rtol, delta_logz=None, task_label="p29",
            object_label="G", warn_unresolved_osc=False,
            break_point_kind=GkNumericIntegration.BREAK_POINT_KIND, **kw,
        )
        self.runs[str(level)] += 1
        self.seconds[str(level)] += time.perf_counter() - t0
        return out

    def plain(self, z_s, points, level, y0=(0.0, 1.0)):
        """{z: (G, G')} at `points` (floats at or below z_s) from a run started at z_s."""
        pts = sorted({float(p) for p in points if p <= z_s}, reverse=True)
        out = {}
        if pts and pts[0] == z_s:
            out[z_s] = y0
            pts = pts[1:]
        if not pts:
            return out
        zs = redshift_array([redshift(store_id=i + 1, z=p) for i, p in enumerate(pts)])
        r = self._call(redshift(store_id=0, z=float(z_s)), zs, level, y0, mode=None)
        for p, a, b in zip(pts, r["value_sample"], r["deriv_sample"]):
            out[p] = (float(a), float(b))
        return out

    def production(self, z_s, resp):
        """Production's own call for a source: its samples, its stop, and its dense solution."""
        kx = self.kx
        zs = resp.truncate(z_s, keep="lower").truncate(0.85 * kx.z_exit_subh_e6, keep="higher-include")
        held = {}
        orig = NP.find_phase_extremum

        def capture(sol, **kw):
            held["sol"] = sol
            return orig(sol, **kw)

        with mock.patch.object(NP, "find_phase_extremum", capture):
            out = self._call(
                z_s, zs, "prod", (0.0, 1.0), mode="stop",
                stop_search_window_z_begin=min(kx.z_exit_subh_e3, z_s.z),
                stop_search_window_z_end=kx.z_exit_subh_e6,
            )
        vals = {
            z.z: (float(a), float(b))
            for z, a, b in zip(list(zs), out["value_sample"], out["deriv_sample"])
        }
        stop = (kx.z_exit - out["stop_deltaz_subh"], float(out["stop_value"]), float(out["stop_deriv"]))
        return vals, stop, held["sol"]


# -- the cell -----------------------------------------------------------------------------------


class Cell:
    def __init__(self, model_name, k_inv):
        self.t = {}
        t0 = time.perf_counter()
        self.M = M = G.bundle(model_name)
        self.model, self.cosmo = M["model"], M["cosmo"]
        self.f = self.model.functions
        self.kw, self.kx, self.kxs = G.exits(M, k_inv)
        self.k = self.kw.k
        self.src = [z.z for z in M["src"]]
        self.srcz = M["src"]
        self.resp_arr = redshift_array(M["resp"])
        self.num = Numeric(M, self.kx)
        self.proxy = self.num.proxy
        self.N = lambda z: G.efolds(M, self.k, z)
        self.zN = {n: self.kxs.depth(n) for n in sorted(set(JOINED) | {4.5, 4.0, 5.0, 6.0} | {x + 0.5 for x in SHIFTED} | {x + 1 for x in SHIFTED} | {x + 3 for x in SHIFTED})}
        self.u_points = [float(u) for u in _cosmology_break_points(self.cosmo, M["z_bot"], M["z_hi"], kind=BREAK_POINT_ALL)]
        disc = [float(u) for u in _cosmology_break_points(self.cosmo, M["z_bot"], M["z_hi"], kind=BREAK_POINT_DISCONTINUITY)]
        so = M["standoff"]
        self.jumps = [(u, self.f.Hubble(expm1(u - so)) / self.f.Hubble(expm1(u + so))) for u in disc]
        self.phases, self.no_top = {}, {}
        for top in G.TOPS:
            try:
                self.phases[top] = G.phase_at(M, self.kxs, top)
            except Exception as exc:  # noqa: BLE001
                self.no_top[top] = f"{type(exc).__name__} {getattr(exc, 'reason', '')}: {exc}"
        if 1 not in self.phases or 2 not in self.phases:
            raise RuntimeError(f"G's phase raised at its top 1 or 2: {self.no_top}")
        self.top_max = min(self.phases)
        with mock.patch.object(xp, "KC_DEGREE", 32), mock.patch.object(xp, "K_TOL", G.P.K_TOL_TIGHT):
            self.phase_ref = xp.build_exact_phase(self.model, self.kxs, "Gk", self.model.z_sample)
        self.policy = GkSourcePolicy(store_id=1, label="p29", Levin_threshold=1.0, numeric_policy="maximize-WKB")
        self.objects, self.seconds_wkb = 0, 0.0
        self.anchors = defaultdict(lambda: dict(count=0, omega_sq_negative=[], min_1pz2_omega_sq=None))
        self.t["setup"] = time.perf_counter() - t0

    # rows and scored points

    def choose(self):
        src, resp, N = self.src, [z.z for z in self.M["resp"]], self.N
        consumed = [z for z in resp if z < src[10] - PREC]
        Ns = {z: N(z) for z in consumed}
        rows = {z: "band" for z in consumed if ROW_LO <= Ns[z] <= ROW_HI}
        for n in EXTRA_ROWS + (DEEP_N,):
            z = min(consumed, key=lambda q: abs(Ns[q] - n))
            rows.setdefault(z, f"nearest {n:g}")
        rows.setdefault(consumed[-1], "lowest")
        self.rows = sorted(rows, reverse=True)
        self.row_N = [Ns[z] for z in self.rows]
        self.row_kind = [rows[z] for z in self.rows]
        self.row_obj = {z.z: z for z in self.M["resp"]}
        self.z6 = min(consumed, key=lambda q: abs(Ns[q] - 6.0))
        self.z8 = min(consumed, key=lambda q: abs(Ns[q] - DEEP_N))
        self.numeric_rows = [z for z in self.rows if z >= self.z6]
        # rows either side of every candidate depth, inside the band
        for n in JOINED:
            above = [z for z in consumed if z >= self.zN[n]]
            below = [z for z in consumed if z < self.zN[n]]
            assert (not above or above[-1] in rows) and below[0] in rows, f"a row beside z_e{n} is missing"
        mids = [expm1(0.5 * (log1p(a) + log1p(b))) for a, b in zip(src[:-1], src[1:])]
        near = self.rows + [self.zN[n] for n in JOINED] + [self.zN[n] for n in (4.0,)] + [src[0]]
        near += [expm1(u) for u in self.u_points]
        near = [(log1p(z), N(z)) for z in near]
        keep = []
        for i, m in enumerate(mids):
            u, n = log1p(m), N(m)
            if m > self.rows[-1] and (i % ELSEWHERE == 0 or any(abs(u - a) <= 1 or abs(n - b) <= 1 for a, b in near)):
                keep.append(i)
        self.mids = mids
        self.mi = keep
        self.mid = [mids[i] for i in keep]
        self.mid_pos = {i: j for j, i in enumerate(keep)}
        # density: intervals wholly within the e-fold (in log(1+z)) above a place or a row
        self.places = {f"joined({n:g})": self.zN[n] for n in JOINED if n >= 0}
        self.places["today"] = sqrt(self.zN[3.0] * self.zN[4.0])
        self.dens_rows = [z for z in self.rows if z >= self.z6]
        self.above = {}
        for z in sorted(set(self.places.values()) | set(self.dens_rows)):
            u = log1p(z)
            self.above[z] = {i for i in range(len(mids)) if src[i + 1] >= z and log1p(src[i]) <= u + 1}
        q = sorted(set().union(*self.above.values()))
        assert set(q) <= set(keep), "a refined interval has no scored midpoint"
        self.qi = [i for i in q for _ in (0, 1)]
        self.quarter = []
        for i in q:
            a, b = log1p(src[i]), log1p(src[i + 1])
            self.quarter += [expm1(0.75 * a + 0.25 * b), expm1(0.25 * a + 0.75 * b)]
        self.mid_obj = {i: redshift(store_id=10**6 + i, z=mids[i], is_source=True) for i in keep}

    # the runs

    def run_numeric(self):
        t0 = time.perf_counter()
        cut = self.zN[4.0]
        self.node_run, self.mid_run = {}, {}
        self.tight, self.tightest, self.tightq = {}, {}, {}
        for i, z in enumerate(self.srcz):
            if z.z > cut - PREC:
                self.node_run[i] = self.num.production(z, self.resp_arr)
        rows = self.numeric_rows
        for i in self.mi:
            z = self.mid_obj[i]
            if z.z > cut - PREC:
                self.mid_run[i] = self.num.production(z, self.resp_arr)
        self.prod_mid = {}
        deep = [self.z8]
        for i in self.mi:
            z = self.mids[i]
            if z <= self.z8:
                continue
            pts = rows if z > self.z6 else deep
            # a source below the row nearest 6 runs hundreds to thousands of radians, to the row nearest 8 alone:
            # its references are taken at the carry's levels, or their own error would be the figure there
            deepest = z <= self.z6
            self.tight[i] = self.num.plain(z, pts, CARRY[0][1:] if deepest else "tight")
            self.tightest[i] = self.num.plain(z, pts, CARRY[1][1:] if deepest else "tightest")
            if i in self.mid_run and pts is rows:
                p = dict(self.mid_run[i][0])
                miss = [r for r in rows if r not in p and r < z]
                if miss:
                    p.update(self.num.plain(z, miss, "prod"))
                self.prod_mid[i] = p
            else:
                self.prod_mid[i] = self.num.plain(z, pts, "prod")
        for j, z in enumerate(self.quarter):
            self.tightq[j] = self.num.plain(z, rows, "tight")
        # the numerical carry from the row nearest 6 to the row nearest 8: two solutions, by linearity
        S = 1.0 / self.phases[2].read(self.z6).omega
        self.carry = {}
        for name, atol, rtol in CARRY:
            a = self.num.plain(self.z6, [self.z8], (atol, rtol), (S, 0.0))[self.z8]
            b = self.num.plain(self.z6, [self.z8], (atol, rtol), (0.0, 1.0))[self.z8]
            self.carry[name] = ((a[0] / S, b[0]), (a[1] / S, b[1]))
        self.t["numeric"] = time.perf_counter() - t0

    def to_deep(self, GGp, name):
        m = self.carry[name]
        return m[0][0] * GGp[0] + m[0][1] * GGp[1], m[1][0] * GGp[0] + m[1][1] * GGp[1]

    # amplitude and rate of a reference (terms.md: the envelope)

    def row_frame(self, z_r):
        """(omega, dlnM/dz, H, the source of omega) at a row."""
        H = self.f.Hubble(z_r)
        if log1p(z_r) <= self.phases[self.top_max].t_top:
            r = self.phases[self.top_max].read(z_r)
            return r.omega, r.dlnM_dz, H, f"exact, top {self.top_max}"
        return self.k / H, 0.0, H, "leading order, k/H (above the highest top)"

    def amp_rate(self, z_s, z_r, GGp, frame):
        om, dlnM, H, _ = frame
        A2 = GGp[0] ** 2 + ((GGp[1] - dlnM * GGp[0]) / om) ** 2
        J = 1.0
        for u, ratio in self.jumps:
            if log1p(z_r) < u < log1p(z_s):
                J *= ratio
        return sqrt(A2), (1.0 + z_s) * self.f.Hubble(z_s) * J / (H * om * A2)

    def reference(self):
        t0 = time.perf_counter()
        self.frames = {z: self.row_frame(z) for z in self.rows}
        self.ref, self.refq = {}, {}
        for r, z_r in enumerate(self.rows):
            out = {n: [] for n in ("G", "Gp", "G2", "Gp2", "A", "rate")}
            for i in self.mi:
                z = self.mids[i]
                if z <= z_r:
                    a = b = None
                elif z_r == self.z8:
                    a, b = (
                        (self.to_deep(self.tight[i][self.z6], "G"), self.to_deep(self.tightest[i][self.z6], "G2"))
                        if z > self.z6 else (self.tight[i][z_r], self.tightest[i][z_r])
                    )
                elif z_r < self.z8:
                    a, b = self.deep_pair(z, z_r, i)
                else:
                    a, b = self.tight[i][z_r], self.tightest[i][z_r]
                if a is None:
                    for v in out.values():
                        v.append(None)
                    continue
                A, rate = self.amp_rate(z, z_r, a, self.frames[z_r])
                for n, v in zip(out, (*a, *b, A, rate)):
                    out[n].append(v)
            self.ref[r] = out
            if z_r in self.dens_rows:
                o = {n: [] for n in ("G", "Gp", "A", "rate")}
                for j, z in enumerate(self.quarter):
                    if z <= z_r:
                        for v in o.values():
                            v.append(None)
                        continue
                    a = self.tightq[j][z_r]
                    A, rate = self.amp_rate(z, z_r, a, self.frames[z_r])
                    for n, v in zip(o, (*a, A, rate)):
                        o[n].append(v)
                self.refq[r] = o
        self.t["reference"] = time.perf_counter() - t0

    def deep_pair(self, z_s, z_r, i):
        """The row below the reach of a numerical run: the tight state at the row nearest 6 (or (0, 1) at a
        source below it), carried by the exact phase solved at stricter settings; beside it, the tightest
        state carried by the phase at production's."""
        if z_s > self.z6:
            starts = (self.z6, self.tight[i][self.z6]), (self.z6, self.tightest[i][self.z6])
        else:
            starts = (z_s, (0.0, 1.0)), (z_s, (0.0, 1.0))
        out = []
        for (z0, y), ph in zip(starts, (self.phase_ref, self.phases[2])):
            zs = redshift_array([redshift(store_id=1, z=z_r)])
            with mock.patch.object(GK, "cached_exact_phase", lambda *a, _p=ph, **kw: (_p, True)):
                p = GK.Gk_WKB_payload(self.proxy, self.kxs, z0, *y, zs)
            v = p["values"][0]
            r = ph.read(z_r)
            A, th = v["amplitude"], v["theta_mod_2pi"]
            out.append((A * sin(th), A * (r.dlnM_dz * sin(th) + r.omega * cos(th))))
        return out

    # the arrangements

    def settings(self):
        """name -> (cut, switch, sample limit, seed key, {storage name: end})."""
        z = self.zN
        out = {"today": (z[4.0], sqrt(z[3.0] * z[4.0]), z[3.0], "today", {"6": z[6.0]})}
        for n in JOINED:
            out[f"joined({n:g})"] = (z[n], z[n], z[n], f"joined({n:g})", {"N": z[n], "6": z[6.0]})
        for n in SHIFTED:
            out[f"shifted({n:g})"] = (
                z[n + 1], sqrt(z[n] * z[n + 1]), z[n], f"shifted({n:g})", {"N+3": z[n + 3], "6": z[6.0]},
            )
        return out

    def top_for(self, name, z_anchor):
        """The nearest whole top at or above the arrangement's depth, or the next one up if the anchor lies
        above it; None if no top reaches."""
        n = 2.0 if name in ("today", "start") else float(name[name.index("(") + 1 : -1])
        for top in (2, 1, 0, -1):
            if top <= n and top in self.phases and log1p(z_anchor) <= self.phases[top].t_top:
                return top
        return None

    def seed(self, key, run, z_s):
        """(z_init, G, G') of a seeded source under an arrangement."""
        vals, stop, sol = run
        kx = self.kx
        if key == "today":
            return stop
        n = float(key[key.index("(") + 1 : -1])
        if key.startswith("joined"):
            z = kx.z_exit - (kx.z_exit - self.zN[n])
            y = sol(z)
            return z, float(y[0]), float(y[1])
        e = NP.find_phase_extremum(
            sol, start_z=min(self.zN[n], z_s), stop_z=kx.z_exit_subh_e6, value_index=0, deriv_index=1,
            omega_sq=lambda q: Gk_omegaEff_sq(self.model, self.k, q),
        )
        return kx.z_exit - (kx.z_exit - e["z"]), float(e["value"]), float(e["derivative"])

    def wkb(self, z_s, limit, top, anchor=None, rows=None):
        """{z_r: GkWKBValue} from one GkWKBIntegration of z_s (a redshift), at this cell's rows."""
        rows = self.rows if rows is None else rows
        z0 = z_s.z if anchor is None else anchor[0]
        lim = min(limit, z0)
        zs = [self.row_obj[r] for r in rows if r <= lim and r < z_s.z]
        if not zs:
            return {}
        t0 = time.perf_counter()
        # the arrangement's sample limit (item 1); a started object, shared by the arrangements, has none of its own
        ex = G.Exit29(self.kx, self.cosmo, limit=limit if anchor is not None else z0 * (1 + 1e-9) + 1)
        obj = GkWKBIntegration(
            payload=None, solver_labels=gs.Labels(), model=self.proxy, k=ex, z_source=z_s,
            numeric_serial=None if anchor is None else 1, z_init=None if anchor is None else z0,
            G_init=0.0 if anchor is None else anchor[1], Gprime_init=1.0 if anchor is None else anchor[2],
            z_sample=redshift_array(zs),
        )
        with C.top_efolds(top):
            obj._compute_ref = GK.Gk_WKB_payload(
                self.proxy, ex, z0, obj._G_init, obj._Gprime_init, obj._z_sample
            )
        with mock.patch.object(GK, "ray", gs.FakeRay):
            assert obj.store() is True
        self.objects += 1
        self.seconds_wkb += time.perf_counter() - t0
        out = {}
        for v in obj.values:
            v._parent_serial = 2 * 10**7 + z_s.store_id
            out[v.z.z] = v
        out["delta0"] = obj.pieces[0].delta
        return out

    def represent(self):
        """Every phase value, at nodes and midpoints, started and seeded."""
        t0 = time.perf_counter()
        self.arr = self.settings()
        e_start = max(a[1] for a in self.arr.values())  # the shallowest switch: started sources lie below it
        top_ph = self.phases[self.top_max]
        self.start, self.start_check, self.uncovered = {}, dict(compared=0, unequal=0), Counter()
        items = [(("node", i), z) for i, z in enumerate(self.srcz)] + [(("mid", i), self.mid_obj[i]) for i in self.mi]
        for key, z in items:
            if z.z >= e_start:
                continue
            if log1p(z.z) > top_ph.t_top:
                self.uncovered["start"] += 1
                continue
            self.start[key] = self.wkb(z, z.z, self.top_max)
            if key[1] % 10 == 0:
                for top in self.phases:
                    if top != self.top_max and log1p(z.z) <= self.phases[top].t_top:
                        o = self.wkb(z, z.z, top)
                        for r, v in o.items():
                            w = self.start[key][r]
                            self.start_check["compared"] += 1
                            same = v == w if r == "delta0" else all(
                                getattr(v, n) == getattr(w, n) for n in ("amplitude", "theta_mod_2pi", "theta_residual", "omega")
                            )
                            self.start_check["unequal"] += not same
        self.seeded, self.stops = {}, {}
        for name, (cut, switch, limit, skey, _) in self.arr.items():
            self.seeded[name], self.stops[name] = {}, {}
            for key, z in items:
                if z.z < switch:
                    continue
                run = (self.node_run if key[0] == "node" else self.mid_run).get(key[1])
                if run is None:
                    continue
                a = self.seed(skey, run, z.z)
                if a[0] > z.z:
                    self.uncovered[f"{name}: stop above its source"] += 1
                    continue
                top = self.top_for(name, a[0])
                if top is None:
                    self.uncovered[name] += 1
                    continue
                v = self.wkb(z, limit, top, a)
                self.seeded[name][key] = v
                if key[0] == "node":
                    self.stops[name][key[1]] = (a[0], v.get("delta0"), top)
                    self.note_anchor(name, a[0])
            for key, z in items:
                if key[0] == "node" and z.z < switch:
                    self.note_anchor(name, z.z)
        self.t["represent"] = time.perf_counter() - t0

    def note_anchor(self, name, z):
        a = self.anchors[name]
        w = (1 + z) ** 2 * Gk_omegaEff_sq(self.model, self.k, z)
        a["count"] += 1
        if w < 0:
            a["omega_sq_negative"].append(z)
        if a["min_1pz2_omega_sq"] is None or w < a["min_1pz2_omega_sq"]:
            a["min_1pz2_omega_sq"] = w

    # the consumer

    def phase_value(self, name, switch, key, z, z_r):
        """The phase value a source holds at a row under an arrangement, or None."""
        d = self.seeded[name].get(key) if z >= switch else self.start.get(key)
        return None if d is None else d.get(z_r)

    def build(self, z_r, sources, num, ph):
        """Production's assembly, classifier and functions. sources: redshifts, descending; num, ph: dicts by
        store id."""
        z_R = self.row_obj[z_r]
        zs = redshift_array(sources)
        nd = {}
        for s, (g, gp) in num.items():
            w = ph.get(s)
            v = GkNumericValue(
                None, z_R, g, gp, analytic_G_rad=0.0 if w is None else w.analytic_G_rad,
                analytic_Gprime_rad=0.0 if w is None else w.analytic_Gprime_rad,
            )
            v._parent_serial = 10**7 + s
            nd[s] = v
        with contextlib.redirect_stdout(io.StringIO()):
            p = assemble_GkSource_values._function(self.kx, z_R, zs, nd, ph)
            p["store_id"] = 1
            p.setdefault("metadata", {})
            source = GkSource(p, model=self.proxy, k=self.kx, z_response=z_R, z_sample=zs, parents=p["parents"])
            c = _classify_crossover(source, self.policy)
            pd = GkSourcePolicyData(
                payload={"store_id": 1, "type": c["type"], "quality": c["quality"],
                         "crossover_z": c.get("crossover_z"), "Levin_z": None, "metadata": {}},
                source=gs._SourceProxy(source), policy=gs._Policy(), k=self.kx,
            )
            fns = pd.functions if c["type"] != "fail" else None
        self.builds_made += 1
        return c, fns

    @staticmethod
    def read(fns, zs, sel):
        """The consumer's readings at zs where sel: numeric spline, and the phase side's G, ln A, theta, rate."""
        num = lnA = None
        out = dict(num=None, G=None, lnA=None, th=None, rate=None)
        if fns.numeric_region is not None and fns.numeric_Gk is not None:
            hi, lo = fns.numeric_region
            out["num"] = [float(fns.numeric_Gk(log1p(z), z_is_log=True)) if s and lo <= z <= hi else None for z, s in zip(zs, sel)]
        if fns.WKB_region is not None:
            hi, lo = fns.WKB_region
            inside = [s and lo <= z <= hi for z, s in zip(zs, sel)]
            out["G"] = [float(fns.WKB_Gk(log1p(z), z_is_log=True)) if s else None for z, s in zip(zs, inside)]
            out["lnA"] = [log(float(fns.sin_amplitude(z))) if s else None for z, s in zip(zs, inside)]
            out["th"] = [float(fns.phase.theta_mod_2pi(log1p(z), x_is_log=True)) if s else None for z, s in zip(zs, inside)]
            out["rate"] = [float(fns.phase.theta_deriv(log1p(z), x_is_log=True, log_derivative=True)) if s else None for z, s in zip(zs, inside)]
        return out

    def coverage(self, name, end, z_r, i, z):
        """(numerical value, phase value) of source node i at a row, under an arrangement and end."""
        cut, switch, limit, _, _ = self.arr[name]
        num = None
        if z > cut - PREC and z_r >= end - PREC:
            num = self.node_run[i][0].get(z_r)
        if z_r == z:
            return ((0.0, 1.0) if num is not None else None), None if z >= switch else self.start_diag(i, z_r)
        return num, self.phase_value(name, switch, ("node", i), z, z_r)

    def start_diag(self, i, z_r):
        """A started source at its own redshift (z_s = z_r): production stores it (the pool keeps z_r = z_s)."""
        key = ("diag", i)
        if key not in self.start:
            z = self.srcz[i]
            obj = GkWKBIntegration(
                payload=None, solver_labels=gs.Labels(), model=self.proxy,
                k=G.Exit29(self.kx, self.cosmo, limit=z.z * (1 + 1e-9) + 1), z_source=z, numeric_serial=None,
                z_init=None, G_init=0.0, Gprime_init=1.0, z_sample=redshift_array([self.row_obj[z_r]]),
            )
            with C.top_efolds(self.top_max):
                obj._compute_ref = GK.Gk_WKB_payload(self.proxy, obj._k_exit, z.z, 0.0, 1.0, obj._z_sample)
            with mock.patch.object(GK, "ray", gs.FakeRay):
                assert obj.store() is True
            v = obj.values[0]
            v._parent_serial = 2 * 10**7 + z.store_id
            self.start[key] = {z_r: v}
        return self.start[key][z_r]

    def consume(self):
        t0 = time.perf_counter()
        self.builds_made = 0
        self.out_builds, self.out_density, self.raised = [], [], []
        for r, z_r in enumerate(self.rows):
            idx = [i for i, z in enumerate(self.src) if z >= z_r - PREC]
            sel = [z > z_r for z in self.mid]
            selq = [z > z_r for z in self.quarter]
            seen = {}
            for name, (cut, switch, limit, skey, ends) in self.arr.items():
                for storage, end in ends.items():
                    num, ph = {}, {}
                    for i in idx:
                        a, b = self.coverage(name, end, z_r, i, self.src[i])
                        s = self.srcz[i].store_id
                        if a is not None:
                            num[s] = a
                        if b is not None:
                            ph[s] = b
                    # rows sharing every value share the build
                    sig = (tuple(sorted(num)), tuple((s, id(v)) for s, v in sorted(ph.items())))
                    label = f"{name}/{storage}"
                    if sig in seen:
                        seen[sig]["arrangements"].append(label)
                        continue
                    if any(self.srcz[i].store_id not in num and self.srcz[i].store_id not in ph for i in idx):
                        self.raised.append(dict(row=r, arrangement=label, reason="a source with no value"))
                        continue
                    sources = [self.srcz[i] for i in idx]
                    c, fns = self.build(z_r, sources, num, ph)
                    rec = dict(row=r, arrangements=[label], type=c["type"], quality=c["quality"],
                               cross=c.get("crossover_z"), nodes=len(idx), num_nodes=len(num), ph_nodes=len(ph))
                    seen[sig] = rec
                    self.out_builds.append(rec)
                    if fns is None:
                        continue
                    rec.update(numeric_region=fns.numeric_region, WKB_region=fns.WKB_region)
                    rec.update(self.read(fns, self.mid, sel))
                    place = "today" if name == "today" else name
                    if z_r in self.dens_rows and place in self.places and storage in ("N", "6") and (storage == "N" or name == "today"):
                        self.density(r, z_r, name, end, idx, num, ph, fns, selq)
        self.t["consume"] = time.perf_counter() - t0

    def density(self, r, z_r, name, end, idx, num, ph, fns, selq):
        """The unrefined consumer at the quarter points, and the consumer with the intervals halved in the
        e-fold above the place and the e-fold above the row."""
        cut, switch, limit, _, _ = self.arr[name]
        region = {i for i in self.above[self.places[name]] | self.above[z_r] if self.mids[i] > z_r}
        num2, ph2 = dict(num), dict(ph)
        extra = []
        for i in sorted(region):
            z, m = self.mid_obj[i], self.mids[i]
            a = b = None
            if m > cut - PREC and z_r >= end - PREC and i in self.mid_run:
                a = self.mid_run[i][0].get(z_r)
            b = self.phase_value(name, switch, ("mid", i), m, z_r)
            if a is None and b is None:
                self.raised.append(dict(row=r, arrangement=name, reason=f"refined source {m!r} has no value"))
                return
            extra.append(z)
            if a is not None:
                num2[z.store_id] = a
            if b is not None:
                ph2[z.store_id] = b
        s = [q and (i in region) for q, i in zip(selq, self.qi)]
        rec = dict(row=r, place=name, refined=len(extra), above_place=len(self.above[self.places[name]] & region),
                   above_row=len(self.above[z_r]), coarse=self.read(fns, self.quarter, s))
        sources = sorted([self.srcz[i] for i in idx] + extra, key=lambda z: -z.z)
        c, f2 = self.build(z_r, sources, num2, ph2)
        rec.update(type=c["type"], quality=c["quality"], cross=c.get("crossover_z"), fine=self.read(f2, self.quarter, s))
        self.out_density.append(rec)

    # the join

    def join(self):
        t0 = time.perf_counter()
        out = []
        self.join_missing = {}
        for name, (cut, switch, limit, skey, _) in self.arr.items():
            i = max(j for j, z in enumerate(self.src) if z >= switch)
            z = self.srcz[i]
            if log1p(z.z) > self.phases[self.top_max].t_top:
                self.join_missing[name] = f"the source {z.z!r} above the join lies above the highest top that solves"
                continue
            seeded = self.seeded[name].get(("node", i))
            if seeded is None:
                self.join_missing[name] = "no seeded object at the source above the join"
                continue
            a = self.seed(skey, self.node_run[i], z.z)
            tight = self.num.plain(z.z, [a[0]], "tight")[a[0]]
            seeded_t = self.wkb(z, limit, self.top_for(name, a[0]), (a[0], *tight))
            started = self.wkb(z, z.z, self.top_max)
            r0 = self.phases[self.top_max].read_t(log1p(a[0]))
            seed_A = sqrt(tight[0] ** 2 + ((tight[1] - r0.dlnM_dz * tight[0]) / r0.omega) ** 2)
            rec = dict(arrangement=name, z_s=z.z, z_init=a[0], G_prod=a[1:], G_tight=tight,
                       seed_error=((a[1] - tight[0]) / seed_A, (a[2] - tight[1]) / (seed_A * r0.omega)), rows=[])
            for r, z_r in enumerate(self.rows):
                v = [d.get(z_r) for d in (seeded, seeded_t, started)]
                if any(x is None for x in v):
                    continue
                rec["rows"].append(dict(row=r, lnA=[log(x.amplitude) for x in v], th=[x.theta_mod_2pi for x in v]))
            out.append(rec)
        self.out_join = out
        self.t["join"] = time.perf_counter() - t0

    # the output

    def direct(self):
        out = {}
        for name, table in [("start", self.start)] + list(self.seeded.items()):
            d = {}
            for r, z_r in enumerate(self.rows):
                cols = dict(G=[], lnA=[], th=[])
                for i in self.mi:
                    v = table.get(("mid", i), {}).get(z_r)
                    cols["G"].append(None if v is None else v.G_WKB)
                    cols["lnA"].append(None if v is None else log(v.amplitude))
                    cols["th"].append(None if v is None else v.theta_mod_2pi)
                if any(x is not None for x in cols["G"]):
                    d[r] = cols
            out[name] = d
        return out


def dedupe(obj):
    arrays, index = [], {}

    def walk(o):
        if isinstance(o, dict):
            return {str(k): walk(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            if len(o) > 40 and all(v is None or isinstance(v, float) for v in o):
                key = tuple(o)
                if key not in index:
                    index[key] = len(arrays)
                    arrays.append(list(o))
                return f"@{index[key]}"
            return [walk(v) for v in o]
        return o

    out = walk(obj)
    out["arrays"] = arrays
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=G.MODELS, required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offlist", action="store_true")
    a = ap.parse_args()
    if a.offlist == (a.k in G.KS):
        raise SystemExit("a k of production's list needs no --offlist; any other k needs it")
    t0 = time.perf_counter()
    c = Cell(a.model, a.k)
    for step in (c.choose, c.run_numeric, c.reference, c.represent, c.consume, c.join):
        step()
        print(f"{time.perf_counter() - t0:8.1f} s  {step.__name__}", flush=True)
    t1 = time.perf_counter()
    data = dedupe(dict(
        model=a.model, k_inv=a.k,
        src=c.src,
        mid=dict(z=c.mid, i=c.mi, N=[float(c.N(z)) for z in c.mid]),
        quarter=dict(z=c.quarter, i=c.qi, N=[float(c.N(z)) for z in c.quarter]),
        src_N=[float(c.N(z)) for z in c.src],
        rows=[dict(z=z, N=n, kind=kd, omega=c.frames[z][0], dlnM=c.frames[z][1], H=c.frames[z][2], omega_from=c.frames[z][3])
              for z, n, kd in zip(c.rows, c.row_N, c.row_kind)],
        ref=c.ref, refq=c.refq,
        prod={r: [None if (i not in c.prod_mid or z_r not in c.prod_mid[i]) else c.prod_mid[i][z_r][0] for i in c.mi]
              for r, z_r in enumerate(c.rows) if z_r >= c.z8 and z_r != c.z8},
        direct=c.direct(), builds=c.out_builds, density=c.out_density, join=c.out_join,
        stops={n: {i: v for i, v in d.items()} for n, d in c.stops.items()},
    ))
    out = Path(a.out)
    gz = out.with_name(out.stem + ".data.json.gz")
    with gzip.open(gz, "wt", compresslevel=6) as fh:
        json.dump(data, fh)
    c.t["write"] = time.perf_counter() - t1
    zex = c.kx.z_exit
    checks = {}
    for name, (cut, switch, limit, _, _) in c.arr.items():
        started = [z for z in c.src if z < switch]
        checks[name] = dict(
            started_at_or_above_z_exit=sum(z >= zex for z in started),
            started_above_z_e3=sum(z > c.zN[3.0] - PREC for z in started),
            seeded_samples_above_z_e3=sum(z < limit and z > c.zN[3.0] - PREC for z in [q.z for q in c.M["resp"]]),
            sources_run_below_z_e4=sum(cut <= z < c.zN[4.0] for z in c.src),
            started_below=len(started),
            anchors=c.anchors[name],
        )
    G.write_json(out, dict(
        model=a.model, k_inv=a.k, k=c.k, z_exit=zex, zN={str(n): z for n, z in c.zN.items()},
        x_at={str(n): c.k * float(c.f.tau(z)) for n, z in c.zN.items()},
        u_points=c.u_points, jumps=c.jumps, tops_solved=sorted(c.phases), tops_failed=c.no_top,
        counts=dict(source_nodes=len(c.src), rows=len(c.rows), midpoints=len(c.mi), quarters=len(c.quarter),
                    scored_pairs=sum(z > r for r in c.rows for z in c.mid), numerical_runs=dict(c.num.runs),
                    wkb_objects=c.objects, builds=c.builds_made),
        settings={n: dict(cut=v[0], switch=v[1], limit=v[2], ends=v[4]) for n, v in c.arr.items()},
        checks=checks, start_check=c.start_check, uncovered=dict(c.uncovered), raised=c.raised,
        join_missing=c.join_missing, levels=LEVELS, carry=CARRY,
        seconds=dict(c.t, numerical=dict(c.num.seconds), wkb=c.seconds_wkb, total=time.perf_counter() - t0),
        data=gz.name, provenance=G.provenance(Path(__file__).resolve()),
    ))


if __name__ == "__main__":
    main()
