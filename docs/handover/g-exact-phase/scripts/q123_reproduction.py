"""
`handover` prompt 23 §2.8, Q1-Q3 (``state/rules.md`` §2, §3): does production's G on the exact phase
reproduce prompt 19's representation (``bp_rep.Rep``) and Part 4's G consumer?

For each (model, k) of the shard, in one process:

**(a) Seeded, every cell.**
1. Part 3's source (``p2h.numeric_run``'s ``z_init``, the largest node at or below horizon exit)
   and production's numerical G from it at the ``prod`` level: its stop, G and G' there.
2. Production: ``GkWKBIntegration`` constructed as ``main.py`` constructs a seeded object, its
   ``compute()`` task through its plain function (``Gk_WKB_payload``) and ``store()`` with a fake
   Ray.
3. **Q1:** every stored sample against ``br.Rep`` built to below the lowest stored sample on a
   ``Src`` stopped at every stored sample and at the anchor, its ``Bg`` given the leading phase
   formed exactly and reduced exactly; and the pieces (B, delta, anchors).

**(b) Pure WKB and the consumer, on Part 4's 12 G cells** (``G_K_INDICES``).
1. Part 4's inputs recomputed live (``ge.G_inputs``, with the tight reference), its option (d)
   in Q4's arrangement, "unsplit" (``ge.G_part_d``), and its ``exact``.
2. At every band source of ``d_nodes``, production's pure-WKB ``GkWKBIntegration`` (G = 0, G' = 1
   at the node), sampled at every node z with z_R <= z < min(z_s, z_e3).
3. **Q1:** each against ``Rep(..., 0, 1, ...)`` on one ``Src`` per cell stopped at every node of
   the band, every off-node source and z_R.
4. The values at z_R assembled into a ``GkSource`` (``assemble_GkSource_values``) and
   ``GkSourcePolicyData``'s WKB functions built from it. On k index 22 of each model the objects
   and the source also go through a store round trip (a SQLite file built by ``build_schema``
   from the real factories), and the functions built from the rows read back are compared with
   the ones built in memory in ``float.hex``.
5. **Q2:** production's ``WKB_Gk`` against ``consumer_d`` at every off-node source of the band;
   beside it, both against the tight reference, over the band and in its end intervals.
   **Q12 (a), after:** production's amplitude (``sin_amplitude``) at the middle off-node source of
   every band interval against ``exact``'s env, beside a cubic spline of A itself on the same
   sources and h^4 p^4/384.

**Q3**, at every point a stored object of (a) or (b) was re-matched at: the piece above's G, G' at
u against the piece below's, and B_j/B_equiv - 1 - (1/2) Delta H/H, beside ``Rep``'s own.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q123_reproduction.py --shard i --nshards N

writes ``out/q123_reproduction_shard{i}of{N}.{json,txt}``; ``q123_summary.py`` reads them.
No Ray, no lock; the round trip's store is a temporary SQLite file.
"""

import argparse
import contextlib
import io
import sys
import tempfile
import time
from math import cos, expm1, log, log1p, sin, sqrt
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

from ComputeTargets.exact_phase import (  # noqa: E402
    cached_exact_phase,
    clear_exact_phase_cache,
)
from ComputeTargets.GkWKBIntegration import GkWKBIntegration  # noqa: E402
from ComputeTargets.primitive_phase import (  # noqa: E402
    exact_leading_phase,
    reduce_exactly_mod_2pi,
)
from ComputeTargets.tests import gk_exact_phase_standin as gs  # noqa: E402
from CosmologyConcepts import redshift, redshift_array  # noqa: E402

SCRIPT = Path(__file__).resolve()
GK = gs.GK_MODULE
ROUND_TRIP_K_INDEX = 22
BAR = 1.0e-9
ARRANGEMENT = "unsplit"  # Q4's verdict (out/q4_summary.txt)


def lead_exact_factory(k, tau):
    """``k tau.delta(z_a, z)`` formed exactly and reduced modulo 2 pi exactly (rules.md §3)."""

    def lead(za, z):
        _, rem = reduce_exactly_mod_2pi(exact_leading_phase(k, tau, za, z, sign=+1))
        return float(rem)

    return lead


def _worst(rows, key):
    best = None
    for r in rows:
        if best is None or r[key] > best[key]:
            best = r
    return (
        None
        if best is None
        else {"value": best[key], "z": best["z"], "where": best.get("where")}
    )


def g_object(M, kx, z_source, z_sample, z_init=None, G_init=0.0, Gprime_init=1.0):
    """A ``GkWKBIntegration`` as ``main.py`` constructs it, its task through its plain function and
    ``store()`` with a fake Ray. Returns (object, wall of compute + store)."""
    proxy = ge.p2._Proxy(M["model"])
    proxy.store_id = 1
    obj = GkWKBIntegration(
        payload=None,
        solver_labels=gs.Labels(),
        model=proxy,
        k=kx,
        z_source=z_source,
        numeric_serial=None if z_init is None else 1,
        z_init=z_init,
        G_init=G_init,
        Gprime_init=Gprime_init,
        z_sample=z_sample,
    )
    anchor = z_source.z if z_init is None else z_init
    t0 = time.perf_counter()
    obj._compute_ref = GK.Gk_WKB_payload(
        proxy, kx, anchor, G_init, Gprime_init, obj._z_sample
    )
    with mock.patch.object(GK, "ray", gs.FakeRay):
        assert obj.store() is True
    return obj, time.perf_counter() - t0


def stored_G_Gp(model, phase, v):
    """rules.md §2: the stored G, G from the stored columns, and G' from the stored A, omega and
    Theta with d ln M/dz the adapter's reading at the sample."""
    th = v.theta_mod_2pi
    z = v.z.z
    _, _, dlnM = GK._converted(model, phase.read(z), z)
    G = v.amplitude * sin(th)
    Gp = v.amplitude * (dlnM * sin(th) + v.omega * cos(th))
    return v.G_WKB, G, Gp


def q1_rows(model, phase, obj, rep, disc):
    values = sorted(obj.values, key=lambda v: -v.z.z)
    rows = []
    for i, v in enumerate(values):
        z = v.z.z
        G_rep, Gp_rep, env, om, *_ = rep.at(z)
        G_st, G_cols, Gp_cols = stored_G_Gp(model, phase, v)
        z_next = values[i + 1].z.z if i + 1 < len(values) else None
        rows.append(
            {
                "z": z,
                "piece": v.piece_index,
                "G": abs(G_st - G_rep) / env,
                "G_cols": abs(G_cols - G_rep) / env,
                "stored_is_cols": G_st == G_cols,
                "dG": abs(Gp_cols - Gp_rep) / (env * om),
                "where": (
                    ge.location(z_next, z, disc) if z_next is not None else "lowest"
                ),
            }
        )
    pieces = [
        {
            "index": p.index,
            "B_ratio": abs(p.B / rp.B - 1.0),
            "delta": abs(ge.br.wrap(p.delta - rp.delta)),
            "anchor_identical": ge.hx(p.z_anchor) == ge.hx(rp.z_a),
            "z_anchor": p.z_anchor,
        }
        for p, rp in zip(obj.pieces, rep.pieces)
    ]
    return rows, pieces, len(obj.pieces) == len(rep.pieces)


def q3_rows(M, k, phase, obj, rep, disc):
    """At every point the object was re-matched at: G, G' of the two pieces at u, and
    B_j/B_equiv - 1 - (1/2) Delta H/H, as ``Rep`` forms ``B_equiv`` and ``H_jump_half``.
    """
    model, so = M["model"], M["standoff"]
    f = model.functions
    PB = GK._GkPieceBuilder
    out = []
    for above, below in zip(obj.pieces[:-1], obj.pieces[1:]):
        u = above.t_bottom
        z_b = expm1(u)
        pa, pb = (
            PB(
                p.index,
                p.t_anchor,
                p.z_anchor,
                p.t_top,
                p.z_top,
                p.B,
                p.delta,
                p.c,
                p.R_anchor,
                p.H_anchor,
            )
            for p in (above, below)
        )
        r_hi = phase.read_t(u + so, "hi")
        r_lo = phase.read_t(u - so, "lo")
        om_hi, _, dlnM_hi = GK._converted(model, r_hi, z_b)
        om_lo, _, dlnM_lo = GK._converted(model, r_lo, z_b)
        H_hi, H_lo = f.Hubble(r_hi.z), f.Hubble(r_lo.z)
        _, th_up = reduce_exactly_mod_2pi(pa.theta_exact(k, f.tau, z_b, r_hi.R))
        _, th_lo = reduce_exactly_mod_2pi(pb.theta_exact(k, f.tau, z_b, r_lo.R))
        a_up = pa.amplitude(model, z_b, om_hi, H_hi)
        a_lo = pb.amplitude(model, z_b, om_lo, H_lo)
        G_up, G_lo = a_up * sin(th_up), a_lo * sin(th_lo)
        Gp_up = G_up * dlnM_hi + a_up * om_hi * cos(th_up)
        Gp_lo = G_lo * dlnM_lo + a_lo * om_lo * cos(th_lo)
        B_equiv = above.B * sqrt(above.H_anchor / H_lo)
        H_jump_half = 0.5 * (H_lo / H_hi - 1.0)
        rr = next((r for r in rep.rematches if r["u"] == u), None)
        out.append(
            {
                "u": u,
                "z": z_b,
                "G": abs(G_up - G_lo) / abs(a_up),
                "dG": abs(Gp_up - Gp_lo) / (abs(a_up) * om_hi),
                "B_ratio_less_half_dH": below.B / B_equiv - 1.0 - H_jump_half,
                "H_jump_half": H_jump_half,
                "where": ge.location(z_b, z_b, disc),
                "region": "K" if u > phase.junction.t_j else "Kc",
                "alpha_jump": r_lo.alpha / r_hi.alpha - 1.0,
                "rep": (
                    None
                    if rr is None
                    else {
                        "B_ratio_less_half_dH": rr["B_ratio"] - rr["H_jump_half"],
                        "alpha_jump": rr["alpha_jump"],
                    }
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------------------------
# (a) seeded
# ---------------------------------------------------------------------------------------------


def seeded(M, S, kx, disc):
    model, so = M["model"], M["standoff"]
    f = model.functions
    k, bps = S["k"], S["bps"]
    today = S["num"]["G"]["prod"]
    z_src_f, z_stop = today["z_init"], today["z_stop"]
    grid = M["grid"]
    z_source = next(z for z in grid if z.z == z_src_f)
    # main.py: z_init from the parent's stop point; samples cut at z_s, then at min(z_e3, z_init)
    z_init = kx.z_exit - (kx.z_exit - z_stop)
    z_sample = grid.truncate(z_source, keep="lower").truncate(
        min(kx.z_exit_subh_e3, z_init), keep="lower"
    )
    obj, wall = g_object(
        M,
        kx,
        z_source,
        z_sample,
        z_init=z_init,
        G_init=today["v"],
        Gprime_init=today["vp"],
    )
    phase, reused = cached_exact_phase(model, kx, "Gk", model.z_sample, 1)
    assert reused
    assert phase.standoff == so
    stored = [v.z.z for v in obj.values]
    stops_t = [log1p(z) for z in stored] + [log1p(z_init)]
    src, _, failed = ge.p4.option_d(M, S, "G", bps, stops_t)
    bg_x = ge.br.Bg(model, "G", k, lead_delta=lead_exact_factory(k, f.tau))
    rep = ge.br.Rep(
        bg_x, src, z_init, today["v"], today["vp"], bps, so, log1p(min(stored))
    )
    rows, pieces, count_equal = q1_rows(model, phase, obj, rep, disc)
    return {
        "z_source": z_src_f,
        "z_init": z_init,
        "z_init_is_stop": z_init == z_stop,
        "values": len(rows),
        "pieces": len(obj.pieces),
        "pieces_count_equal": count_equal,
        "harness_failed": failed or rep.failed,
        "wall_compute_store": wall,
        "metadata": obj.metadata,
        "G": _worst(rows, "G"),
        "G_cols": _worst(rows, "G_cols"),
        "stored_is_cols": all(r["stored_is_cols"] for r in rows),
        "dG": _worst(rows, "dG"),
        "piece_rows": pieces,
        "B_ratio": max((p["B_ratio"] for p in pieces), default=0.0),
        "delta": max((p["delta"] for p in pieces), default=0.0),
        "anchors_identical": all(p["anchor_identical"] for p in pieces),
        "Q3": q3_rows(M, k, phase, obj, rep, disc),
    }


# ---------------------------------------------------------------------------------------------
# (b) pure WKB and the consumer
# ---------------------------------------------------------------------------------------------


def _assemble(M, kx, objs, z_R, relabel):
    """``assemble_GkSource_values``' body on the objects' values at z_R; returns (GkSource, out)."""
    from ComputeTargets.GkSource import GkSource, assemble_GkSource_values

    WKB_data, sources = {}, []
    for obj in objs:
        v = next(v for v in obj.values if v.z.z == z_R)
        z_s = relabel(obj.z_source)
        if getattr(v, "_z_source", None) is None:
            v._z_source = z_s
            v._parent_serial = 700 + len(sources)
        WKB_data[z_s.store_id] = v
        sources.append(z_s)
    z_sample = redshift_array(sorted(sources, key=lambda z: -z.z))
    zR = relabel(next(z for z in M["grid"] if z.z == z_R))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        out = assemble_GkSource_values._function(kx, zR, z_sample, {}, WKB_data)
    source = GkSource(
        payload=None,
        model=objs[0]._model_proxy,
        k=kx,
        z_response=zR,
        z_sample=z_sample,
        tags=[],
        parents=out["parents"],
    )
    source._values = out["values"]
    source._numeric_smallest_z = out["numeric_smallest_z"]
    source._primary_WKB_largest_z = out["primary_WKB_largest_z"]
    source._assembled_parents = out["parents"]
    return source, out, z_sample, zR, buf.getvalue()


def _functions(source, kx):
    from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData

    with contextlib.redirect_stdout(io.StringIO()) as buf:
        fns = GkSourcePolicyData(
            payload={
                "store_id": 1,
                "type": "WKB",
                "quality": "complete",
                "crossover_z": None,
                "Levin_z": None,
                "metadata": {},
            },
            source=gs._SourceProxy(source),
            policy=gs._Policy(),
            k=kx,
        ).functions
    return fns, buf.getvalue()


def round_trip(M, kx, kw, objs, z_R, points):
    """rules.md §3 (b) 4: the objects and the source through a SQLite store built by
    ``build_schema`` from the real factories; the functions from the rows read back against the
    ones built in memory, in ``float.hex``, at ``points``."""
    from ObjectFactories.GkSource import sqla_GkSource_factory as FS
    from ObjectFactories.GkWKBIntegration import (
        sqla_GkWKBIntegration_factory as FW,
        sqla_GkWKBValue_factory as FV,
    )
    from ObjectFactories.tests import test_wkb_numeric_parent_key as wkb_keys

    model = M["model"]
    proxy = ge.p2._Proxy(model)
    proxy.store_id = 1
    # every node a redshift row, its serial its place in the grid plus one (the grid's own ids
    # start at 0)
    rel = {
        z.z: redshift(store_id=i + 1, z=z.z, is_source=True, is_response=True)
        for i, z in enumerate(M["grid"])
    }

    def relabel(z):
        return rel[z.z]

    # the same objects, on the store's redshifts
    mem = []
    for obj in objs:
        z_sample = redshift_array(
            [relabel(v.z) for v in sorted(obj.values, key=lambda v: -v.z.z)]
        )
        o, _ = g_object(M, kx, relabel(obj.z_source), z_sample)
        mem.append(o)
    tmp = tempfile.TemporaryDirectory()
    url = f"sqlite:///{Path(tmp.name) / 'q123-round-trip.sqlite'}"
    s = wkb_keys.Store(url)
    s.insert("version", serial=1, label="p23-q123-round-trip")
    for z in rel.values():
        s.insert("redshift", serial=z.store_id, z=z.z, source=True, response=True)
    s.insert("IntegrationSolver", serial=1, label="solver", stepping=0)
    s.insert("wavenumber", serial=kw.store_id, k_inv_Mpc=kw.k_inv_Mpc)
    s.insert(
        "BackgroundModel",
        serial=1,
        cosmology_type=1,
        cosmology_serial=1,
        tau_gauss_order=4,
        cs_tau_gauss_order=4,
        friction_F_gauss_order=4,
        solver_serial=1,
        z_init_serial=1,
        z_samples=0,
        source_grid_digest="p23",
        source_grid_construction="p23",
        validated=True,
    )
    s.insert(
        "wavenumber_exit_time",
        serial=kx.store_id,
        wavenumber_serial=kw.store_id,
        cosmology_type=1,
        cosmology_serial=1,
        atol_serial=1,
        rtol_serial=2,
        z_exit=kx.z_exit,
    )
    s.conn.commit()
    table = s.tables["GkWKBIntegration"]
    for o in mem:
        FW.store(
            o, s.conn, table, s.inserters["GkWKBIntegration"], s.tables, s.inserters
        )
        assert FW.validate(o, s.conn, table, s.tables)
    s.conn.commit()
    s.close()
    s = wkb_keys.Store(url)
    back = []
    for o in mem:
        b = FW.build(
            {
                "model": proxy,
                "k": kx,
                "solver_labels": {},
                "z_source": o.z_source,
                "z_sample": None,
                "tags": [],
                "numeric_serial": GkWKBIntegration.PURE_WKB,
            },
            s.conn,
            s.tables["GkWKBIntegration"],
            s.inserters["GkWKBIntegration"],
            s.tables,
            s.inserters,
        )
        assert b.available and len(b.pieces) == len(o.pieces)
        back.append(b)
    values = FV.read_batch(
        {
            "model": proxy,
            "k": kx,
            "z": relabel(next(z for z in M["grid"] if z.z == z_R)),
            "numeric_serial": GkWKBIntegration.PURE_WKB,
        },
        s.conn,
        s.tables["GkWKBValue"],
        s.tables,
    )
    by_src = {v._z_source.z: v for v in values}
    assert len(by_src) == len(mem)
    src_rt, out, z_sample, zR, _ = _assemble(M, kx, mem, z_R, relabel)
    # the GkSource path assembles read_batch's values, as production does
    from ComputeTargets.GkSource import GkSource, assemble_GkSource_values

    WKB_data = {v._z_source.store_id: v for v in values}
    with contextlib.redirect_stdout(io.StringIO()):
        out_b = assemble_GkSource_values._function(kx, zR, z_sample, {}, WKB_data)
    source = GkSource(
        payload=None,
        model=proxy,
        k=kx,
        z_response=zR,
        z_sample=z_sample,
        tags=[],
        parents=out_b["parents"],
    )
    source._values = out_b["values"]
    source._numeric_smallest_z = out_b["numeric_smallest_z"]
    source._primary_WKB_largest_z = out_b["primary_WKB_largest_z"]
    source._assembled_parents = out_b["parents"]
    table = s.tables["GkSource"]
    FS.store(source, s.conn, table, s.inserters["GkSource"], s.tables, s.inserters)
    assert FS.validate(source, s.conn, table, s.tables)
    s.conn.commit()
    s.close()
    s = wkb_keys.Store(url)
    source_back = FS.build(
        {
            "model": proxy,
            "k": kx,
            "z_response": zR,
            "z_sample": z_sample,
            "tags": [],
            "parents": out_b["parents"],
        },
        s.conn,
        s.tables["GkSource"],
        s.inserters["GkSource"],
        s.tables,
        s.inserters,
    )
    assert source_back.available
    s.close()
    tmp.cleanup()

    f_mem, _ = _functions(src_rt, kx)
    src_back_objs, *_ = _assemble(M, kx, back, z_R, relabel)
    f_back, _ = _functions(src_back_objs, kx)
    f_src, _ = _functions(source_back, kx)
    readings, mismatches = 0, []
    for label, fn in (("build()", f_back), ("GkSource", f_src)):
        if tuple(fn.break_points) != tuple(f_mem.break_points):
            mismatches.append((label, "break_points"))
        for z in points:
            for name, a, b in (
                ("WKB_Gk", f_mem.WKB_Gk(z), fn.WKB_Gk(z)),
                ("sin_amplitude", f_mem.sin_amplitude(z), fn.sin_amplitude(z)),
                (
                    "theta_mod_2pi",
                    f_mem.phase.theta_mod_2pi(z),
                    fn.phase.theta_mod_2pi(z),
                ),
                ("theta_deriv", f_mem.phase.theta_deriv(z), fn.phase.theta_deriv(z)),
            ):
                readings += 1
                if ge.hx(a) != ge.hx(b):
                    mismatches.append((label, name, z, ge.hx(a), ge.hx(b)))
    # and the in-memory functions of the relabelled objects are the run's own
    return {
        "objects": len(mem),
        "pieces_max": max(len(o.pieces) for o in mem),
        "readings": readings,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }, f_mem


def pure_and_consumer(M, S, kx, kw, ik, disc, shard_rec):
    model, so = M["model"], M["standoff"]
    f = model.functions
    k, bps = S["k"], S["bps"]
    inp = ge.G_inputs(M, S, with_ref=True)
    src, bg, failed_d, side = ge.G_src(M, S, bps, inp)
    exact = ge.G_exact(M, bps, src, bg, inp["z_R"])
    part4 = ge.G_part_d(M, bps, inp, src, bg, side, ARRANGEMENT, exact=exact)
    z_R = inp["z_R"]
    nodes = inp["nodes"]
    grid = {z.z: z for z in M["grid"]}
    z_e3 = kx.z_exit_subh_e3
    band_top = max(inp["d_nodes"])

    # one Src for Q1: every node from z_R to the band top, every off-node source, z_R
    q1_nodes = [z for z in nodes if z_R <= z <= band_top]
    stops_t = [log1p(z) for z in q1_nodes + inp["all_off"]]
    src_q1, _, failed_q1 = ge.p4.option_d(M, S, "G", bps, stops_t)
    bg_x = ge.br.Bg(model, "G", k, lead_delta=lead_exact_factory(k, f.tau))

    objs, rows, piece_rows, q3, walls = [], [], [], [], []
    count_equal, rep_failed = True, False
    for z_s in inp["d_nodes"]:
        samples = [grid[z] for z in nodes if z_R <= z < min(z_s, z_e3)]
        obj, wall = g_object(M, kx, grid[z_s], redshift_array(samples))
        walls.append(wall)
        objs.append(obj)
        phase, reused = cached_exact_phase(model, kx, "Gk", model.z_sample, 1)
        assert reused
        rep = ge.br.Rep(bg_x, src_q1, z_s, 0.0, 1.0, bps, so, log1p(z_R) - 1.0e-9)
        rep_failed = rep_failed or rep.failed
        r, p, ce = q1_rows(model, phase, obj, rep, disc)
        rows += r
        piece_rows += p
        count_equal = count_equal and ce
        q3 += q3_rows(M, k, phase, obj, rep, disc)

    # the consumer
    source, out, *_rest, assemble_out = _assemble(M, kx, objs, z_R, lambda z: z)
    fns, fn_out = _functions(source, kx)
    pieces_at_R = sorted(
        {v.WKB.piece_index for v in source.values if v.WKB is not None}
    )
    cd = part4["consumer"]
    ref = inp["ref"]
    q2_rows = []
    n_band = len(inp["band"])
    for i, ((zl, zh), pts) in enumerate(zip(inp["band"], inp["offs_band"])):
        for z in pts:
            G_x, _, env, *_ = exact(z)
            G_p = float(fns.WKB_Gk(z))
            G_d = float(cd(z))
            q2_rows.append(
                {
                    "z": z,
                    "interval": i,
                    "end": i in (0, n_band - 1),
                    "where": ge.location(zl, zh, disc),
                    "G": abs(G_p - G_d) / env,
                    "ref_prod": abs(G_p - ref[z]) / env,
                    "ref_d": abs(G_d - ref[z]) / env,
                    "rep_prod": abs(G_p - G_x) / env,
                }
            )
    ends = [r for r in q2_rows if r["end"]]

    # Q12 (a) after: the amplitude at the middle off-node source of every band interval
    srt = sorted(inp["d_nodes"])
    env_nodes = [exact(z)[2] for z in srt]
    own_A = make_interp_spline([log1p(z) for z in srt], env_nodes)
    own_lnA = make_interp_spline([log1p(z) for z in srt], [log(a) for a in env_nodes])
    q12 = []
    for (zl, zh), pts in zip(inp["band"], inp["offs_band"]):
        z = pts[1]
        env = exact(z)[2]
        h = log1p(zh) - log1p(zl)
        pa = (log(exact(zh)[2]) - log(exact(zl)[2])) / h
        q12.append(
            {
                "z": z,
                "where": ge.location(zl, zh, disc),
                "prod": abs(float(fns.sin_amplitude(z)) / env - 1.0),
                "own_A": abs(float(own_A(log1p(z))) / env - 1.0),
                "own_lnA": abs(np.exp(float(own_lnA(log1p(z)))) / env - 1.0),
                "h4p4": h**4 * pa**4 / 384.0,
            }
        )

    rt = None
    if ik == ROUND_TRIP_K_INDEX:
        points = [z for row in inp["offs_band"] for z in row]
        rt, f_rel = round_trip(M, kx, kw, objs, z_R, points)
        # the relabelled objects' functions are the run's own, bit for bit
        rt["relabelled_equal_run"] = all(
            ge.hx(f_rel.WKB_Gk(z)) == ge.hx(fns.WKB_Gk(z)) for z in points
        )

    return {
        "z_R": z_R,
        "band_intervals": n_band,
        "sources": len(objs),
        "values": len(rows),
        "pieces_max": max(len(o.pieces) for o in objs),
        "pieces_at_z_R": pieces_at_R,
        "harness_failed": failed_d or failed_q1 or rep_failed,
        "pieces_count_equal": count_equal,
        "walls": walls,
        "warnings": ("WARNING" in assemble_out) or ("WARNING" in fn_out),
        "consumer_break_points": list(fns.break_points),
        "Q1": {
            "G": _worst(rows, "G"),
            "G_cols": _worst(rows, "G_cols"),
            "stored_is_cols": all(r["stored_is_cols"] for r in rows),
            "dG": _worst(rows, "dG"),
            "B_ratio": max((p["B_ratio"] for p in piece_rows), default=0.0),
            "delta": max((p["delta"] for p in piece_rows), default=0.0),
            "anchors_identical": all(p["anchor_identical"] for p in piece_rows),
            "pieces": len(piece_rows),
        },
        "Q2": {
            "points": len(q2_rows),
            "G": _worst(q2_rows, "G"),
            "ref_prod": _worst(q2_rows, "ref_prod"),
            "ref_d": _worst(q2_rows, "ref_d"),
            "ref_prod_ends": _worst(ends, "ref_prod"),
            "ref_d_ends": _worst(ends, "ref_d"),
            "rep_prod": _worst(q2_rows, "rep_prod"),
            "part4_worst": shard_rec["worst"],
        },
        "Q12": {
            "midpoints": len(q12),
            "prod": _worst(q12, "prod"),
            "own_A": _worst(q12, "own_A"),
            "own_lnA": _worst(q12, "own_lnA"),
            "h4p4_max": max(r["h4p4"] for r in q12),
            "rows": q12,
        },
        "Q3": q3,
        "round_trip": rt,
    }


# ---------------------------------------------------------------------------------------------


def run_cell(M, ik, k_inv, disc, p3_rec, p4_rec):
    clear_exact_phase_cache()
    S = ge.k_setup(M, k_inv, num_G=True)
    kw, kx = ge.p2.exit_times(M["cosmo"], M["units"], k_inv)[:2]
    cell = {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "seeded": seeded(M, S, kx, disc),
        "part3": (
            None
            if p3_rec is None
            else [{"delta_j": c.get("delta_j"), "p19": c.get("p19")} for c in p3_rec]
        ),
    }
    if p4_rec is not None:
        cell["pure"] = pure_and_consumer(M, S, kx, kw, ik, disc, p4_rec)
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = ge.provenance(SCRIPT)
    p3 = ge.load_p3_G()
    p4 = ge.load_p4_G()
    t0 = time.perf_counter()
    cells, lines = [], []
    disc = ge.discontinuities_z(ge.p2.model_bundle("QCD"))
    for model in ge.MODELS:
        if args.model is not None and args.model != model:
            continue
        clear_exact_phase_cache()
        M = ge.p2.model_bundle(model)
        disc_m = disc if model == "QCD" else []
        for ik, k_inv in enumerate(ge.p2.K_INV_MPC):
            if args.k_index is not None and ik != args.k_index:
                continue
            if (
                args.k_index is None
                and ge.shard_of(model, ik, args.nshards) != args.shard
            ):
                continue
            tc = time.perf_counter()
            cell = run_cell(
                M, ik, k_inv, disc_m, p3.get((model, ik)), p4.get((model, ik))
            )
            cell["model"] = model
            cell["wall_seconds"] = time.perf_counter() - tc
            cells.append(cell)
            a = cell["seeded"]
            q3a = max((abs(r["G"]) for r in a["Q3"]), default=0.0)
            line = (
                f"{model} k={k_inv:.4e} (index {ik}) seeded: {a['values']} values, "
                f"{a['pieces']} pieces; Q1 G {a['G']['value']:.2e} dG {a['dG']['value']:.2e} "
                f"B {a['B_ratio']:.1e} delta {a['delta']:.1e} anchors "
                f"{a['anchors_identical']} count {a['pieces_count_equal']}; Q3 G {q3a:.1e}"
            )
            if "pure" in cell:
                b = cell["pure"]
                q3b = max((r["G"] for r in b["Q3"]), default=0.0)
                q3bp = max((r["dG"] for r in b["Q3"]), default=0.0)
                line += (
                    f" | pure: {b['sources']} sources, {b['values']} values, pieces <= "
                    f"{b['pieces_max']}, at z_R {b['pieces_at_z_R']}; Q1 G "
                    f"{b['Q1']['G']['value']:.2e} dG {b['Q1']['dG']['value']:.2e} B "
                    f"{b['Q1']['B_ratio']:.1e} delta {b['Q1']['delta']:.1e}; Q2 "
                    f"{b['Q2']['G']['value']:.2e} ({b['Q2']['points']} points); tight: prod "
                    f"{b['Q2']['ref_prod']['value']:.3e} d {b['Q2']['ref_d']['value']:.3e} "
                    f"(Part 4 {b['Q2']['part4_worst']['d']:.3e}); Q12 prod "
                    f"{b['Q12']['prod']['value']:.2e} A {b['Q12']['own_A']['value']:.2e}; Q3 "
                    f"{q3b:.1e}/{q3bp:.1e}; warnings {b['warnings']}"
                )
                if b["round_trip"] is not None:
                    rt = b["round_trip"]
                    line += (
                        f"; round trip {rt['objects']} objects, {rt['readings']} readings, "
                        f"{rt['mismatch_count']} differ, relabelled = run "
                        f"{rt['relabelled_equal_run']}"
                    )
            line += f"; {cell['wall_seconds']:.1f} s"
            lines.append(line)
            print(line, flush=True)
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    if args.model is not None or args.k_index is not None:
        return
    ge.write_outputs(
        f"q123_reproduction_shard{args.shard}of{args.nshards}",
        prov,
        {"cells": cells, "wall_seconds": wall},
        lines,
    )


if __name__ == "__main__":
    main()
