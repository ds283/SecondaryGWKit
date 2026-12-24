"""
handover prompt 29, Part C: one cell of D on prompt 25's realistic fixture, with T at N_T and G's seed depth at N_G.
The successor of prompt 28a's `d28a_fixture_cell.py` (a record in docs/handover/t-hand-over-place/scripts/, imported and
run unchanged: its depth for T, its b, its exit times, objects, terms, hybrids, references and record). Added, in this process:

* **G's seed depth**: `realistic_producers.G_SEED_EFOLDS_SUBH` = N_G (prompt section 0.4, stand-in 5), and `TOP_EFOLDS` = -1 around G's
  own solves alone when N_G < 0 (stand-in 2). T's solves keep top 0.
* **section 3.2's rows** (`--row`), at small x_resp only:
  - `mixed` (default; the ladder): the fixture as it ships.
  - `numeric`: G's whole row numerical, `numeric_Gk` being production's consumer (GkSource assembly, GkSourcePolicyData) on
    production-level runs of `numeric_with_phase_cut` from every source of the fixture's grid. With object `Ep`, the exact G.
  - `phase`: G's whole row on the phase (the fixture's own `G_type="WKB"`), seeded above N_G. Its exit-time object answers min(3, N_G) as the
    sample limit (stand-in 1), or the producer refuses rows shallower than 3.

    python -B g29_fix.py --cell B N_T N_G SHAPE X_RESP OBJECT --out PATH.json [--row mixed|numeric|phase] [--offlist]
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
import warnings
from math import exp, expm1, log, log1p
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S28A = REPO / "docs/handover/t-hand-over-place/scripts"
sys.path[:0] = [str(HERE), str(S28A), str(REPO)]

import d28a_fixture_cell as F  # noqa: E402

A, C, D, gs = F.A, F.C, F.D, F.gs
R25 = D.R25

from ComputeTargets.tests import realistic_producers as rp  # noqa: E402
from ComputeTargets.tests import test_quadsource_integral as TQ  # noqa: E402

N_T = 1.5
DEPTHS = (-0.5, 0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5)
BS = (0.0, 0.2)
SMALL_X = (3.0, 10.0, 30.0, 100.0)
SMALL_SHAPES = ("T-first", "together")


@contextlib.contextmanager
def g_setting(N_G, row="mixed"):
    """Stand-ins 5, 2 (G's solves alone) and, for `phase`, 1; entered inside d28a's own setting."""
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(rp, "G_SEED_EFOLDS_SUBH", N_G))
        if N_G < 0:
            for name in ("run_G", "g_functions"):

                def wrapped(*a, _real=getattr(gs, name), **kw):
                    with C.top_efolds(-1):
                        return _real(*a, **kw)

                st.enter_context(mock.patch.object(gs, name, wrapped))
        if row == "phase":
            real = gs.Exit

            def make(model, k=None, store_id=1):
                ex = real(model, k=k, store_id=store_id)
                if N_G < 3:
                    ex.z_exit_subh_e3 = (float(ex.k.k) / (float(model.H0) * exp(N_G))) ** (1.0 / float(model.m)) - 1.0
                return ex

            st.enter_context(mock.patch.object(gs, "Exit", make))
        if row != "mixed":

            class RowCase(TQ.Case):
                def __init__(self, **kw):
                    # built as "WKB" for a numerical row too: with z_resp above the fixture's crossover its own "numeric" cannot form a grid. Its
                    # phase object, which nothing reads, is then the exact G, and the policy is the one "numeric" gives
                    with contextlib.ExitStack() as s2:
                        if row == "numeric":
                            s2.enter_context(mock.patch.object(TQ, "producer_can_drive_G", lambda *a: False))
                            s2.enter_context(mock.patch.object(TQ, "BesselPhaseGk", lambda k, w, zr, model, grid: TQ.ExactGk(k, w, zr, model)))
                        super().__init__(G_type="WKB", **kw)
                    if row == "numeric" and not self.exact:
                        self.G_type = "numeric"
                        self.GkPolicy = TQ.FakeGkPolicy(self.gk, "numeric", None, (self.z_source_max, self.z_resp), None)

            st.enter_context(mock.patch.object(D, "Case", RowCase))
            real_build, real_problems = D.build_case, R25.construction_problems

            def build(b, N, shape, x, obj):
                case, delegated, swap = real_build(b, N, shape, x, obj)
                if row == "numeric" and obj == "R":
                    case.g29_row = NumericRow(case)
                    case.GkPolicy.functions = case.GkPolicy.functions._replace(numeric_Gk=case.g29_row.fn)
                return case, delegated, swap

            st.enter_context(mock.patch.object(D, "build_case", build))
            if row == "numeric":  # a numerical row has no phase for the check to find
                st.enter_context(mock.patch.object(R25, "construction_problems", lambda o, *a: [p for p in real_problems(o, *a) if not p.startswith(f"{o}: G ")]))
        yield


class NumericRow:
    """G's numerical row at the case's z_resp as production's consumer builds it (docstring above)."""

    last = None

    def __init__(self, case):
        import g29_prod as B
        from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
        from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData
        from CosmologyConcepts import redshift, redshift_array

        zr = case.z_resp
        grid = TQ.log_grid(1 + case.z_source_max, 1 + zr, TQ.PRODUCTION_SAMPLES_PER_LOG10Z)
        src, nodes = rp.response_anchored_grid(grid, zr)
        model = rp.GkProducerBackground(case.w, case.shape.k, sorted(set(nodes) | set(src), reverse=True), case.model.H0)
        kx, proxy = gs.Exit(model, k=case.shape.k), gs.Proxy(model)
        z_R = redshift(store_id=1, z=zr, is_response=True)
        t0 = time.perf_counter()
        zs, nd = [], {}
        for i, z in enumerate(src):
            s = redshift(store_id=100 + i, z=float(z), is_source=True)
            zs.append(s)
            if z <= zr:
                y = (0.0, 1.0)
            else:
                r = B.NP.numeric_with_phase_cut._function(
                    proxy, kx, s, redshift_array([z_R]), initial_value=0.0, initial_deriv=1.0, RHS=B.RHS, omega_sq=B.Gk_omegaEff_sq,
                    atol=B.LEVELS["prod"][0], rtol=B.LEVELS["prod"][1], delta_logz=None, task_label="p29", object_label="G",
                    warn_unresolved_osc=False, break_point_kind=B.GkNumericIntegration.BREAK_POINT_KIND, mode=None,
                )
                y = (float(r["value_sample"][0]), float(r["deriv_sample"][0]))
            v = B.GkNumericValue(None, z_R, *y, analytic_G_rad=0.0, analytic_Gprime_rad=0.0)
            v._parent_serial = 10**7 + i
            nd[s.store_id] = v
        with contextlib.redirect_stdout(io.StringIO()):
            p = assemble_GkSource_values._function(kx, z_R, redshift_array(zs), nd, {})
            p["store_id"] = 1
            p.setdefault("metadata", {})
            source = GkSource(p, model=proxy, k=kx, z_response=z_R, z_sample=redshift_array(zs), parents=p["parents"])
            fns = GkSourcePolicyData(
                payload=dict(store_id=1, type="numeric", quality="complete", crossover_z=None, Levin_z=None, metadata={}),
                source=gs._SourceProxy(source), policy=gs._Policy(), k=kx,
            ).functions
        self.fn = fns.numeric_Gk
        self.region = fns.numeric_region
        # the row's own facts: radians per interval, and its error at log-midpoints against the exact G, over the envelope
        N = lambda z: log(case.shape.k * (1 + z) / model.Hubble(z))
        k, w, m0, om = case.shape.k, case.w, case.model, case.shape.k / case.model.Hubble(zr)

        def exact(z):  # G and the envelope with omega = k/H at z_resp
            t = (k, w, m0.tau(z), m0.tau(zr), m0.Hubble(z))
            g = rp.compute_analytic_G(*t)
            return g, (g * g + (rp.compute_analytic_Gprime(*t, m0.Hubble(zr)) / om) ** 2) ** 0.5

        err = []
        for a, b in zip(src[:-1], src[1:]):
            m = expm1(0.5 * (log1p(a) + log1p(b)))
            g, A = exact(m)
            err.append((abs(self.fn(log1p(m), z_is_log=True) - g) / A, N(m), exp(N(m)) * (log1p(a) - log1p(b))))
        worst = max(err)
        self.facts = dict(sources=len(src), N_r=N(zr), step=log1p(src[0]) - log1p(src[1]), seconds=time.perf_counter() - t0,
                          radians_deepest=err[-1][2], worst_error=worst[0], worst_at_N=worst[1], worst_radians=worst[2], region=self.region, top=case.z_source_max)
        NumericRow.last = self.facts


def run(b, nt, ng, shape, x, obj, row="mixed", log_=None):
    log_ = [] if log_ is None else log_
    NumericRow.last = None
    with g_setting(ng, row):
        rec = F.run(b, nt, shape, x, obj, 0, log_)
    rec.update(F.sectors_of(log_))
    rec.update(F.bypass_record())
    rec.update(N_T=nt, N_G=ng, row=row, numeric_row=NumericRow.last)
    return rec


def small_N_r(b, shape, x):
    """The depth of z_resp for G at one of section 3.2's x_resp."""
    w = TQ.w_of_b(b)
    s = D.A2.scaled_shape(next(q for q in TQ.SHAPES if q.name == shape), x)
    m = TQ.FakeModel(w)
    z = TQ.z_at_tau(m, x / (s.r * w**0.5))
    return log(s.k * (1 + z) / m.Hubble(z))


def plan():
    """Every cell of Part C: (part, b, N_T, N_G, shape, x_resp, object, row)."""
    rungs = [(s, x) for s, xs in D.LADDER.items() for x in xs]
    out = [("3.1", b, N_T, n, s, x, o, "mixed") for b in BS for n in DEPTHS for s, x in rungs for o in ("Ep", "R", "Ep+G")]
    out += [("3.1-T", b, N_T, n, "together", 980.0, o, "mixed") for b in BS for n in (DEPTHS[0], DEPTHS[-1]) for o in ("Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp", "R-G")]
    for b in BS:
        for s in SMALL_SHAPES:
            for x in SMALL_X:
                out += [("3.2", b, N_T, 0.0, s, x, o, "numeric") for o in ("Ep", "R")]
                out += [("3.2", b, N_T, n, s, x, "R", "phase") for n in DEPTHS if n <= small_N_r(b, s, x)]
    done = {c[1:] for c in out}
    grid = [(s, 980.0) for s in D.LADDER] + [("together", 1.0e8)]
    for b in BS:
        for nt in (1.0, 1.5, 2.25):
            for n in (0.5, 1.5, 2.5):
                for s, x in grid:
                    out += [("3.3", b, nt, n, s, x, o, "mixed") for o in D.CORE_OBJECTS if (b, nt, n, s, x, o, "mixed") not in done]
    return out


def on_list(shape, x, row):
    return x in (D.LADDER.get(shape, ()) if row == "mixed" else SMALL_X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=6, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--row", default="mixed", choices=("mixed", "numeric", "phase"))
    ap.add_argument("--offlist", action="store_true")
    a = ap.parse_args()
    b, nt, ng, x = (float(a.cell[i]) for i in (0, 1, 2, 4))
    shape, obj = a.cell[3], a.cell[5]
    if a.offlist == on_list(shape, x, a.row):
        raise SystemExit("--offlist and the list disagree: refused")
    warnings.simplefilter("ignore")
    t0, log_ = time.time(), []
    try:
        rec, code = run(b, nt, ng, shape, x, obj, a.row, log_), 0
    except Exception as exc:  # noqa: BLE001
        rec = dict(b=b, N_T=nt, N_G=ng, shape=shape, x_resp=x, object=obj, row=a.row, status="raised", error=f"{type(exc).__name__}: {exc}",
                   notes=list(getattr(exc, "__notes__", [])), traceback=traceback.format_exc(), **F.sectors_of(log_))
        code = 3
    import resource

    rec.update(offlist=a.offlist, cell_wall=time.time() - t0, max_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
               g29_fix_sha256=C.sha256_of(__file__), scripts_sha256=C.script_hashes(), pid=os.getpid())
    C.write_json(a.out, rec)
    print(f"{rec['status']}: {a.cell} {a.row} {rec.get('total')!r} ({rec['cell_wall']:.1f} s, {rec['max_rss_MB']:.0f} MB) {rec.get('error', '')}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
