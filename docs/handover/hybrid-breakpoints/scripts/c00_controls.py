"""
Prompt 19, §2.1: the three controls, run before terms.md and before any Part 1-4 run.

C1 (prompt 18's rule): the copy of prompt 18's ``p2_hybrid.py``, run unchanged as
``--model QCD --k 3.640e6 --sector T --n 5``. Its cell lines must equal that cell's 37 lines in
``docs/handover/hybrid-phase/out/p2_hybrid_shard*of8.txt``.

C2 (the continuous restart): the same, ``--model QCD --k 2.1637e+08 --sector T --n 5``, whose
lines carry variant "c"'s numerical check.

Both are run as subprocesses of the copy (``PYTHONDONTWRITEBYTECODE=1``, so nothing is written
beside the copies), and compared line for line; the QCD constructor's banner lines (``@@``, ``|``)
are not part of the record, as prompt 18's log says.

C3 (a null break point): prompt 16's constant-w stand-in, T, w = 2/9, with one synthetic break point
halfway in t between x(e^3) and x(e^5), where nothing jumps. The point is **passed** to the solver
functions as a list, exactly as the harnesses pass the cosmology's declared points; nothing here
reads it from a cosmology because a stand-in declares none. Run with and without it, at the eight
settings:
- R1: K from the junction x(e^5) up to x(e^2), crossing the point by the continuous restart, and the
  representation re-matched there;
- R2: K from the junction up to the point; K_c on [point + standoff, x(e^2)]; re-matched there;
- the re-match below a junction: junction at x(e^3), so K_c's domain is cut at the point and the
  representation is re-matched there.
Without the point, R1 and R2 are both prompt 18's hybrid (there is nothing to re-select). The
representation is matched at x(e^3) to (T, T') = (1, 0) and read at 200 points down to x(e^6),
against the exact solution in the same form (the 40-digit Bessel modulus of prompt 16's
``Reference``). Readings: the error against the exact solution, the representation's difference
between the two runs, the re-matched B and delta against the un-re-matched ones, and the ripple.

    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-breakpoints/scripts/c00_controls.py

No Ray, no store, no lock.
"""

import os
import subprocess
import sys
import time
from fractions import Fraction
from math import exp, expm1, log, log1p, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402

import numpy as np  # noqa: E402

import bp_rep as br  # noqa: E402
import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = bc.launch_provenance(
    SCRIPT,
    imports=(
        "bp_rep.py",
        "p2_hybrid.py",
        "hybrid.py",
        "p2_backgrounds.py",
        "kc_solver.py",
        "s03_K.py",
        "ep_common.py",
        "s04_Kc.py",
        "cd_common.py",
    ),
)

CELLS = (
    ("C1", "QCD", "3.640e6", "T", 5, "QCD k=3.6405e+06 T n=5:"),
    ("C2", "QCD", "2.1637e+08", "T", 5, "QCD k=2.1637e+08 T n=5:"),
)
C3_W = Fraction(2, 9)
C3_SECTOR = "T"
C3_SAMPLES = 200
STANDOFF = 1.0e-12  # numeric_with_phase_cut.BREAK_POINT_STANDOFF, checked below


def block(lines, key):
    out, on = [], False
    for ln in lines:
        if ln.startswith(key):
            on = True
            out.append(ln)
            continue
        if on:
            if ln.startswith("    "):
                out.append(ln)
            else:
                break
    return out


def control_copy(label, model, k, sector, n, key):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(bc.REPO)
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            sys.executable,
            str(bc.FROM_18 / "p2_hybrid.py"),
            "--model",
            model,
            "--k",
            k,
            "--sector",
            sector,
            "--n",
            str(n),
        ],
        cwd=str(bc.REPO),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    wall = time.perf_counter() - t0
    got = block(res.stdout.splitlines(), key)
    want, src = [], None
    for f in sorted(bc.P18_OUT.glob("p2_hybrid_shard*of8.txt")):
        b = block(f.read_text().splitlines(), key)
        if b:
            want, src = b, f.name
    same = sum(1 for a, b in zip(got, want) if a == b)
    ok = got == want and len(want) > 0
    return {
        "label": label,
        "cell": key,
        "record": src,
        "lines_record": len(want),
        "lines_run": len(got),
        "identical": same,
        "holds": ok,
        "wall": wall,
    }


# ------------------------------------------------------------------------------------------
# C3
# ------------------------------------------------------------------------------------------


def x_en(sector, w, n):
    wf = float(w)
    xg = 2.0 * exp(n) / (1.0 + 3.0 * wf)
    return sqrt(wf) * xg if sector == "T" else xg


def t_of_x(sector, w, x):
    return log1p(ep.z_of_x(sector, w, x))


def c3_run(model, bg, ref, sector, w, k, setting, config, with_bp):
    """One stand-in run. config: 'band' (junction x(e5)) or 'below' (junction x(e3))."""
    d, tc, tk = setting
    x3, x5, x6, x7, x2 = (x_en(sector, w, n) for n in (3, 5, 6, 7, 2))
    t3, t5, t6, t7, t2 = (t_of_x(sector, w, x) for x in (x3, x5, x6, x7, x2))
    u_syn = 0.5 * (t3 + t5)
    bps = [u_syn] if with_bp else []
    so = STANDOFF
    t_s = t3
    z_s = expm1(t_s)
    t_j = t5 if config == "band" else t3
    # K_c below the junction, cut at the point when it lies there
    segs = br.segments(model, sector, k, t7, t_j, bps, so)
    ivs, att, qe, log_ = hy.solve_kc(model, sector, k, segs, tc, d)
    sol = kc.Solution(ivs)
    samp_z = [
        float(z) for z in np.geomspace(1.0 + z_s, 1.0 + expm1(t6), C3_SAMPLES) - 1.0
    ]
    samp_t = [log1p(z) for z in samp_z]
    out = {}
    for treat in ("R1", "R2"):
        if config == "below" and treat == "R2":
            continue
        if treat == "R2" and with_bp:
            t_top_K = u_syn - so
        else:
            t_top_K = t2
        if t_j < t_top_K:
            _, y_j, p_j, R_j = sol.state(t_j)
            segsK, _ = hy.k_segments(t_j, t_top_K, bps, so)
            stops = sorted(
                set(hy.stop_t(t, segsK) for t in samp_t + [t_s] if t_j < t <= t_top_K)
            )
            K = hy.run_K(
                model,
                sector,
                k,
                t_j,
                y_j,
                p_j,
                R_j,
                t_top_K,
                bps,
                so,
                tk,
                stops=stops,
                restart="continuous",
            )
        else:
            K = None
        upper, up_sum = None, None
        if treat == "R2" and with_bp:
            upper, up_sum = br.solve_upper(
                model, sector, k, u_syn + so, t2, bps, so, tc, d
            )
        src = br.Src(t_j, K, sol, upper=upper, t_up=(u_syn + so) if upper else None)
        rep = br.Rep(bg, src, z_s, 1.0, 0.0, bps, so, t6 - 1e-9, rematch=True)
        # the exact solution in the same form, matched to the same (1, 0) at the stop
        rs = ref.at_z(z_s)
        Bx, dx = p2.match(
            model, sector, z_s, float(rs["omega"]), float(rs["dln_omega"]), 1.0, 0.0
        )
        vals, worst = [], 0.0
        for z in samp_z:
            T, Tp, env, om, dlnM, ph = rep.at(z)
            rz = ref.at_z(z)
            th = -(float(rz["x"] - rs["x"]) + float(rz["rho"] - rs["rho"]))
            amp = Bx * sqrt(model.functions.Hubble(z_s) / model.functions.Hubble(z))
            amp /= sqrt(float(rz["omega"]))
            amp *= exp(bg.F_delta(z_s, z))
            Tx = amp * np.sin(th + dx)
            e = abs(T - Tx) / env
            worst = max(worst, e)
            vals.append((T, env))
        rip = None
        if K is not None:
            lo = (u_syn + so) if config == "band" else t_j
            rip = br.ripple_fits(model, sector, k, K["steps"], lo, t_s)
        out[treat] = {
            "worst_vs_exact": worst,
            "vals": vals,
            "rematches": rep.rematches,
            "anchor": rep.anchor_check(),
            "ripple": rip,
            "upper": up_sum,
            "kc_failed": sum(1 for v in ivs if v.failed),
            "K_status": None if K is None else K["status"],
        }
    return out


def control_c3():
    from Quadrature.integrators.numeric_with_phase_cut import BREAK_POINT_STANDOFF

    assert STANDOFF == float(BREAK_POINT_STANDOFF)
    sector, w = C3_SECTOR, C3_W
    k = ep.k_for(sector, w)
    nodes = ep.table_nodes(sector, w, x_en(sector, w, 8), x_en(sector, w, 1))
    model = ep.ConstWModel(w, z_nodes=nodes)
    bg = br.Bg(model, sector, k)
    ref = ep.Reference(sector, w)
    rows = []
    for config in ("band", "below"):
        for st in bc.SETTINGS:
            a = c3_run(model, bg, ref, sector, w, k, st, config, True)
            b = c3_run(model, bg, ref, sector, w, k, st, config, False)
            B = 10.0 * max(st[1], st[2])
            for treat in a:
                ra, rb = a[treat], b[treat]
                dT = max(
                    abs(va[0] - vb[0]) / vb[1] for va, vb in zip(ra["vals"], rb["vals"])
                )
                rm = ra["rematches"][0]
                ripa = ra["ripple"]["y"] if ra["ripple"] else None
                ripb = rb["ripple"]["y"] if rb["ripple"] else None
                rows.append(
                    {
                        "config": config,
                        "setting": bc.skey(st),
                        "treatment": treat,
                        "band_B": B,
                        "worst_with": ra["worst_vs_exact"],
                        "worst_without": rb["worst_vs_exact"],
                        "rep_diff": dT,
                        "B_ratio": rm["B_ratio"],
                        "delta_diff": rm["delta_diff"],
                        "alpha_jump": rm["alpha_jump"],
                        "H_jump_half": rm["H_jump_half"],
                        "ripple_with": ripa,
                        "ripple_without": ripb,
                        "upper": ra["upper"],
                        "anchor_with": ra["anchor"],
                        "kc_failed": (ra["kc_failed"], rb["kc_failed"]),
                        "K_status": (ra["K_status"], rb["K_status"]),
                    }
                )
    return rows


def main():
    t0 = time.perf_counter()
    lines = []
    res = {}
    for label, model, k, sector, n, key in CELLS:
        c = control_copy(label, model, k, sector, n, key)
        res[label] = c
        lines.append(
            f"{label} {key} through from_18/p2_hybrid.py: {c['identical']} of {c['lines_record']} lines identical "
            f"to {c['record']} (run gave {c['lines_run']}); holds {c['holds']}"
        )
        print(lines[-1], flush=True)
    rows = control_c3()
    res["C3"] = rows
    lines.append(
        f"C3: stand-in {C3_SECTOR} w={C3_W}, one synthetic point halfway in t between x(e3) and x(e5); "
        f"standoff {STANDOFF:g}; representation matched at x(e3) to (1, 0), read at {C3_SAMPLES} points to x(e6)"
    )
    for r in rows:
        up = r["upper"]
        ups = (
            "—"
            if up is None
            else f"upper K_c {up['intervals']} iv {up['failed']} failed strict {up['strict']['holds']} available {up['available']} span {up['span_rad']:.1f} rad"
        )
        rw = "—" if r["ripple_with"] is None else f"{r['ripple_with']:.2e}"
        rwo = "—" if r["ripple_without"] is None else f"{r['ripple_without']:.2e}"
        lines.append(
            f"  {r['config']:5s} {r['setting']:>16s} {r['treatment']}: worst vs exact with {r['worst_with']:.3e} without "
            f"{r['worst_without']:.3e} | rep with-without {r['rep_diff']:.2e} (B {r['band_B']:.0e}) | re-match B ratio "
            f"{r['B_ratio']:+.2e}, less the standoff's 1/2 dH/H {r['H_jump_half']:+.2e}: {r['B_ratio'] - r['H_jump_half']:+.2e}; "
            f"delta diff {r['delta_diff']:+.2e} (alpha jump across the point {r['alpha_jump']:+.1e}) | ripple with {rw} without {rwo} | {ups} | Kc failed {r['kc_failed']} K {r['K_status']}"
        )
    held = [
        r["rep_diff"] <= r["band_B"]
        and abs(r["worst_with"] - r["worst_without"]) <= r["band_B"]
        for r in rows
    ]
    lines.append(
        f"C3 summary: readings agree within B in {sum(held)} of {len(held)} (config, setting, treatment)"
    )
    for cfg, tr in (("band", "R1"), ("band", "R2"), ("below", "R1")):
        sel = [r for r in rows if r["config"] == cfg and r["treatment"] == tr]
        lines.append(
            f"  {cfg} {tr}: largest |B ratio - 1/2 dH/H| {max(abs(r['B_ratio'] - r['H_jump_half']) for r in sel):.2e}, "
            f"largest |delta diff| {max(abs(r['delta_diff']) for r in sel):.2e}, largest |alpha jump| "
            f"{max(abs(r['alpha_jump']) for r in sel):.2e}, largest |rep with - without| {max(r['rep_diff'] for r in sel):.2e}, "
            f"R2 upper K_c available at {sum(1 for r in sel if r['upper'] and r['upper']['available'])} of {len(sel)} settings"
        )
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    print("\n".join(lines[-len(rows) - 6 :]), flush=True)
    bc.write_json("c00_controls.json", {"controls": res, "wall_seconds": wall}, PROV)
    bc.write_text("c00_controls.txt", lines, PROV)


if __name__ == "__main__":
    main()
