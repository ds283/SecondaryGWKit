"""
`handover` prompt 23 §2.8, Q5: the constant-w controls for G (``state/rules.md`` §4).

At w = 1/3, 2/9, 1/5, 1/9: prompt 21's ``ConstWModel`` in the G sector (x = k tau), no declared
point (``gk_exact_phase_standin.const_w_model``). z_R is the grid's lowest node (x = 1000). At every
grid node z_s of the range below, a pure-WKB ``GkWKBIntegration`` (G = 0, G' = 1 at z_s) sampled at
every grid node z with z_R <= z < min(z_s, z_e3) (rules.md §4 reads z < z_s; ``main.py`` truncates
the samples at z_e3 as well, and ``GkWKBIntegration`` refuses a sample within three e-folds of
re-entry, so the stored samples have x > x(z_e3) = e^3/m: 20.1, 24.1, 25.1, 30.1 at the four w,
and the stored-omega fit reads the FIT_X points above that): constructed as ``main.py`` constructs it, ``compute()``'s
task (``Gk_WKB_payload``) and the shipped ``store()`` through a fake Ray
(``gk_exact_phase_standin.run_G``). Then ``GkSourcePolicyData``'s WKB functions at z_R from them
(``gk_exact_phase_standin.g_functions``: ``assemble_GkSource_values``' own body, then
``_create_functions``).

**The fit** (prompt 16's, as prompt 22's ``q5_controls.py``: its ``fit_power_law``, powers 2, 4, 6,
at its 41 points ``FIT_X``, log-spaced x = 1000 to 10, inside the range read), of

- **the consumer's phase rate:** the relative error of |``phase.theta_deriv``(z_s)| against the
  exact rate in z_s. At constant w, G(z_R; z_s) is M(x_R) M(x_s) sin(phi(x_s) - phi(x_R)) up to
  smooth factors, so the exact rate is the Bessel-modulus frequency at z_s,
  2/(pi x (J_nu^2 + Y_nu^2)) |dx/dz|, with G's order nu = 1/2 + (1 - 3w)/(1 + 3w)
  (``analytic_Gk``'s ``n0``): prompt 22's 40-digit ``Reference`` with c = 1 and that nu;
- **the stored exact omega:** the relative error of the stored ``omega`` against the same
  frequency at every stored sample z with x in the same range (omega depends on z alone: every
  object storing a sample at z is checked to store the same double).

**The range.** rules.md §4 reads sources with 8 <= x(z_s) < 1000. The adapter's domain stops at
z_e2 (``exact_phase``: t_top = ln(1 + z_e2)), where x = e^2/m on this stand-in (``StandinExit``):
7.39 at w = 1/3, 8.87 at 2/9, 9.24 at 1/5, 11.08 at 1/9. A pure-WKB object anchored above z_e2 is
refused (the anchor is outside the domain), so the sources are the nodes with
max(8, x(z_e2)) <= x < 1000, and the fit reads the FIT_X points inside the range of sources
actually present. (Production starts pure-WKB sources below sqrt(z_e3 z_e4), far inside it.)

**The threshold:** |c2| <= 5e-6 at every w, for both readings (rules.md §4's basis). Prompt 16's
production figures beside it: 0.05499996, 0.07031245, 0.15624992 at 2/9, 1/5, 1/9. A miss is a
stop.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q5_controls.py

writes ``out/q5_controls.{json,txt}``. No Ray, no store, no lock.
"""

import contextlib
import io
import sys
import time
from fractions import Fraction
from math import exp
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

from ComputeTargets.exact_phase import clear_exact_phase_cache  # noqa: E402
from config.defaults import DEFAULT_FLOAT_PRECISION  # noqa: E402
from ComputeTargets.tests import gk_exact_phase_standin as gs  # noqa: E402

SCRIPT = Path(__file__).resolve()
WS = (Fraction(1, 3), Fraction(2, 9), Fraction(1, 5), Fraction(1, 9))
THRESHOLD = 5.0e-6
X_LO_RULES = 8.0
X_R = 1000.0
PROMPT16 = {
    Fraction(2, 9): 0.05499996,
    Fraction(1, 5): 0.07031245,
    Fraction(1, 9): 0.15624992,
}


def _load_p22():
    """Prompt 22's ``q5_controls`` module, read-only, under another name (this file shares its
    name)."""
    import importlib.util

    path = ge.P22_SCRIPTS / "q5_controls.py"
    spec = importlib.util.spec_from_file_location("p22_q5_controls", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


p22, P22_PATH = _load_p22()
FIT_X = p22.FIT_X
fit_power_law = p22.fit_power_law


class GReference(p22.Reference):
    """Prompt 22's ``Reference`` on the stand-in's own doubles, with c = 1 (``ConstWModel`` sets it
    in the G sector) and G's Bessel order nu = 1/2 + (1 - 3w)/(1 + 3w) in place of T's.
    """

    def __init__(self, model):
        super().__init__(model)
        assert float(self.c) == 1.0
        with mp.workdps(p22.REF_DPS + 10):
            w = self.w
            self.nu = mp.mpf(1) / 2 + (1 - 3 * w) / (1 + 3 * w)


def build(w):
    """The objects, z_R and the functions on ``const_w_model(w)``; returns a dict."""
    m = gs.const_w_model(float(w))
    x_e2 = exp(2.0) / m.m
    x_lo = max(X_LO_RULES, x_e2)
    nodes = [float(z) for z in m.z_nodes]
    z_R = min(nodes)
    # main.py's truncation of the samples at z_e3 (GkWKBIntegration refuses a sample above it)
    z_e3 = gs.Exit(m).z_exit_subh_e3 - DEFAULT_FLOAT_PRECISION
    assert abs(gs.x_of(m, z_R) / X_R - 1.0) < 1.0e-9
    sources = sorted(z for z in nodes if x_lo <= gs.x_of(m, z) < X_R * (1 - 1e-12))
    sources = [z for z in sources if z > z_R]
    objs = []
    for z_s in sources:
        zs = [z for z in nodes if z_R <= z < min(z_s, z_e3)]
        objs.append(gs.run_G(m, z_s, zs)[0])
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        fns, source = gs.g_functions(m, objs, z_R)
    return {
        "model": m,
        "x_e2": x_e2,
        "x_lo": x_lo,
        "z_R": z_R,
        "sources": sources,
        "objs": objs,
        "fns": fns,
        "source": source,
        "assembly_output": buf.getvalue(),
    }


def rel(value, ref):
    return p22.rel(value, ref)


def one_w(w, B=None):
    clear_exact_phase_cache()
    t0 = time.perf_counter()
    if B is None:
        B = build(w)
    m, fns = B["model"], B["fns"]
    ref = GReference(m)
    x_src = sorted(gs.x_of(m, z) for z in B["sources"])
    x_min, x_max = x_src[0], x_src[-1]

    xs, e_rate = [], []
    for x in FIT_X:
        if not (x_min <= x <= x_max):
            continue
        z = m.z_of_x(x)
        r = ref.at_z(z)
        xs.append(float(r["x"]))
        e_rate.append(rel(abs(fns.phase.theta_deriv(z)), r["omega"]))

    stored = {}
    spread = 0
    for o in B["objs"]:
        for v in o.values:
            z = v.z.z
            if z in stored:
                spread += stored[z] != v.omega
            else:
                stored[z] = v.omega
    sx, e_omega = [], []
    for z, om in sorted(stored.items()):
        r = ref.at_z(z)
        x = float(r["x"])
        if not (min(xs) <= x <= max(xs)):
            continue
        sx.append(x)
        e_omega.append(rel(om, r["omega"]))

    out = {
        "w": str(w),
        "x_e2": B["x_e2"],
        "x_lo_used": B["x_lo"],
        "sources": len(B["sources"]),
        "x_source_range": [x_min, x_max],
        "stored_omega_disagreements_across_objects": spread,
        "warnings_in_assembly": "WARNING" in B["assembly_output"],
        "readings": {},
    }
    for label, xx, ee in (
        ("consumer phase rate", xs, e_rate),
        ("stored omega", sx, e_omega),
    ):
        coef, rms = fit_power_law(xx, ee)
        out["readings"][label] = {
            "n": len(xx),
            "x_range": [min(xx), max(xx)],
            "c2": coef[2],
            "c4": coef[4],
            "c6": coef[6],
            "rms": rms,
            "max_abs_rel": float(np.max(np.abs(ee))),
        }
    out["meets"] = all(abs(d["c2"]) <= THRESHOLD for d in out["readings"].values())
    out["prompt16_c2"] = PROMPT16.get(w)
    out["wall_s"] = time.perf_counter() - t0
    return out


def main():
    t0 = time.perf_counter()
    prov = ge.provenance(SCRIPT)
    prov["p22_q5_controls_sha256"] = ge.sha256_of(P22_PATH)
    prov["standin_sha256"] = {
        p: ge.sha256_of(ge.REPO / p)
        for p in (
            "ComputeTargets/tests/gk_exact_phase_standin.py",
            "ComputeTargets/tests/tk_exact_phase_standin.py",
            "ComputeTargets/tests/exact_phase_standin.py",
        )
    }
    rows = [one_w(w) for w in WS]
    lines = [
        f"Q5 for G: |c2| <= {THRESHOLD:g} for the consumer's phase rate and the stored omega at "
        "every w (rules.md §4)",
        "Sources: grid nodes with max(8, x(z_e2)) <= x < 1000 (the adapter's domain stops at "
        "z_e2); z_R the lowest node (x = 1000)",
        "",
        f"{'w':>5s}  {'reading':<20s} {'n':>3s} {'x range':>17s} {'c2':>12s} {'c4':>12s} "
        f"{'c6':>12s} {'rms':>9s} {'max|rel|':>10s}",
    ]
    for r in rows:
        for label, d in r["readings"].items():
            lines.append(
                f"{r['w']:>5s}  {label:<20s} {d['n']:3d} "
                f"{d['x_range'][0]:8.2f}-{d['x_range'][1]:8.2f} {d['c2']:12.4e} "
                f"{d['c4']:12.4e} {d['c6']:12.4e} {d['rms']:9.2e} {d['max_abs_rel']:10.3e}"
            )
        p16 = r["prompt16_c2"]
        lines.append(
            f"{r['w']:>5s}  {r['sources']} sources, x in [{r['x_source_range'][0]:.3f}, "
            f"{r['x_source_range'][1]:.3f}] (x(z_e2) = {r['x_e2']:.3f}); stored omega "
            f"disagreements across objects {r['stored_omega_disagreements_across_objects']}; "
            f"WARNING in assembly: {r['warnings_in_assembly']}; prompt 16's production c2 "
            f"{'-' if p16 is None else f'{p16:.8f}'}; threshold met: {r['meets']} "
            f"({r['wall_s']:.1f} s)"
        )
        lines.append("")
    verdict = all(r["meets"] for r in rows)
    lines.append(
        f"VERDICT: {'every' if verdict else 'NOT every'} w meets |c2| <= {THRESHOLD:g} in the "
        "consumer's phase rate and the stored omega"
    )
    lines.append(f"wall time {time.perf_counter() - t0:.1f} s")
    ge.write_outputs(
        "q5_controls",
        prov,
        {"threshold": THRESHOLD, "rows": rows, "verdict": verdict},
        lines,
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
