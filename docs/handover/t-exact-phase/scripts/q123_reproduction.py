"""
`handover` prompt 22 §2.8, Q1-Q3: does production's T on the exact phase reproduce prompt 19's Part 4
(``state/rules.md`` §2, §3)?

For each (model, k) of the shard, in one process:

1. Part 4's inputs recomputed live (``te_common.k_setup_T``, ``T_inputs``) and Part 4's option (d) in
   the arrangement Q4 chose, "side" (``te_common.T_part_d``): its ``Rep`` to t_e6 with the float
   leading phase, its ``d_samples`` and ``consumer_d``.
2. Production: ``TkWKBIntegration`` as ``main.py`` builds it, ``compute()``'s body
   (``Tk_WKB_payload``) and ``store()`` with a fake Ray (``te_prod.tk_object``), then
   ``TkSourceFunctions`` on it.
3. **Q1:** the stored rows against ``br.Rep`` built to below the lowest stored sample on a ``Src``
   stopped at every stored sample, its ``Bg`` given the leading phase formed exactly and reduced
   exactly; at every stored sample, and the pieces (B, delta, anchors). **Q1, second:** at Part 4's
   own ``d_samples``, against Part 4's own ``Rep`` (a stored row where the sample is a node, the
   piece's end sample where it is a side sample).
4. **Q2:** production's consumer against ``consumer_d`` at every off-node point of the band; beside
   it, not barred, the harness's ``split_splines`` formulas on production's own samples, and both
   consumers against the tight reference, as Part 4 scores them.
5. **Q3:** at every point production re-matched at, the piece above's T, T' at u against the piece
   below's, and B_j/B_equiv - 1 - (1/2) Delta H/H.
6. On k index 47 of each model, a store round trip: the object is written by the real factory to
   an in-memory schema built by ``build_schema`` (as ``StoreFixtures`` builds its shards) and read
   back by the factory's ``build()``; the consumer built from the row read back must equal the one
   built in memory in every ``float.hex`` read here.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q123_reproduction.py --shard i --nshards N

writes ``out/q123_reproduction_shard{i}of{N}.{json,txt}``; ``q123_summary.py`` reads them.
No Ray, no store on disk, no lock.
"""

import argparse
import sys
import time
from math import cos, exp, expm1, log1p, sin, sqrt
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402
import te_prod as tp  # noqa: E402

from ComputeTargets.exact_phase import cached_exact_phase  # noqa: E402
from ComputeTargets.primitive_phase import (  # noqa: E402
    exact_leading_phase,
    reduce_exactly_mod_2pi,
)
from ComputeTargets.TkSourceFunctions import TkSourceFunctions  # noqa: E402

SCRIPT = Path(__file__).resolve()
ROUND_TRIP_K_INDEX = 47
BAR = 1.0e-9


def _worst(rows, key):
    best = None
    for r in rows:
        if best is None or r[key] > best[key]:
            best = r
    return best


def lead_exact_factory(k, cs_tau):
    """``k cs_tau.delta(z_a, z)`` formed exactly and reduced modulo 2 pi exactly (rules.md §3, Q1)."""

    def lead(za, z):
        _, rem = reduce_exactly_mod_2pi(exact_leading_phase(k, cs_tau, za, z, sign=+1))
        return float(rem)

    return lead


def stored_T_Tp(v):
    th = v.theta_mod_2pi
    T = v.M * sin(th)
    Tp = v.M * (v.dlnM_dz * sin(th) + v.omega * cos(th))
    return v.T_WKB, T, Tp


def end_T_Tp(k, cs_tau, z_init, end):
    """T, T' at a piece's end sample: Theta = phi - k cs_tau.delta(z_init, z), the second exactly
    reduced."""
    z = expm1(end["t"])
    _, c = reduce_exactly_mod_2pi(exact_leading_phase(k, cs_tau, z_init, z, sign=+1))
    th = end["phi"] - float(c)
    T = end["M"] * sin(th)
    Tp = end["M"] * (end["dlnM_dz"] * sin(th) + end["omega"] * cos(th))
    return T, Tp


def prod_consumer(fns, z):
    """Production's consumer at raw z: Theta from ``phase.theta_mod_2pi(z)``, M, d ln M/dz and
    omega from ``TkSourceFunctions``."""
    th = fns.phase.theta_mod_2pi(z)
    M = fns.M(z)
    T = M * sin(th)
    Tp = M * (fns.dlnM_dz(z) * sin(th) + fns.omega(z) * cos(th))
    return T, Tp


# ---------------------------------------------------------------------------------------------
# the store round trip (k index 47)
# ---------------------------------------------------------------------------------------------


def round_trip(M, kw, kx, today):
    import sqlalchemy as sqla
    from datastorekit.SQL.schema import build_schema

    from config.datastore import factories
    from ComputeTargets import TkNumericIntegration
    from CosmologyConcepts import redshift, redshift_array
    from ObjectFactories.TkWKBIntegration import sqla_TkWKBIntegration_factory as F
    from StoreFixtures.real_store_fixtures import FIXED_TIMESTAMP

    from ComputeTargets.exact_phase import clear_exact_phase_cache

    model = M["model"]
    proxy = te.p2._Proxy(model)
    proxy.store_id = 1
    # The adapter's cache is keyed by the model's store id, and this in-memory store gives every
    # model id 1: cleared here, or the second model's round trip in a process is served the first
    # model's solve (it was, until the re-run after the Q2 stop: QCD's k index 47 read
    # LambdaCDM's phase, with one piece)
    clear_exact_phase_cache()
    stop_dz = kx.z_exit - today["z_stop"]
    z_init = kx.z_exit - stop_dz  # main.py's derivation from the parent's stop point
    grid = tp.z_sample_of(M, kx, z_init)
    relabelled = redshift_array(
        [
            redshift(store_id=i + 1, z=z.z, is_source=True, is_response=True)
            for i, z in enumerate(grid)
        ]
    )

    metadata = sqla.MetaData()
    built = build_schema(metadata, factories)
    engine = sqla.create_engine("sqlite://", future=True)
    metadata.create_all(engine)
    conn = engine.connect()

    def insert(name, **row):
        rec = built.records[name]
        if rec.get("use_timestamp", False):
            row.setdefault("timestamp", FIXED_TIMESTAMP)
        if rec.get("use_version", False):
            row.setdefault("version", 1)
        return conn.execute(sqla.insert(built.tables[name]), row).lastrowid

    inserters = {n: (lambda c, data, _n=n: insert(_n, **data)) for n in built.tables}
    insert("version", serial=1, label="p22-round-trip")
    for z in relabelled:
        insert("redshift", serial=z.store_id, z=z.z, source=True, response=True)
    insert("IntegrationSolver", serial=1, label=tk_label(), stepping=0)
    insert("tolerance", serial=1, log10_tol=-10.0)
    insert("wavenumber", serial=1, k_inv_Mpc=kw.k_inv_Mpc)
    insert(
        "wavenumber_exit_time",
        serial=kx.store_id,
        wavenumber_serial=1,
        cosmology_type=1,
        cosmology_serial=1,
        atol_serial=1,
        rtol_serial=1,
        z_exit=kx.z_exit,
    )
    insert(
        "TkNumericIntegration",
        serial=1,
        label="tknum",
        wavenumber_exit_serial=kx.store_id,
        model_serial=1,
        atol_serial=1,
        rtol_serial=1,
        break_point_kind=TkNumericIntegration.BREAK_POINT_KIND,
        solver_serial=1,
        z_init_serial=1,
        z_min_serial=1,
        z_samples=1,
        stop_deltaz_subh=stop_dz,
        stop_T=today["v"],
        stop_Tprime=today["vp"],
        validated=True,
    )
    conn.commit()

    table = built.tables["TkWKBIntegration"]
    payload = {
        "solver_labels": tp.Labels(),
        "model": proxy,
        "k": kx,
        "z_sample": relabelled,
        "tags": [],
        "numeric_serial": 1,
        "z_init": z_init,
        "T_init": today["v"],
        "Tprime_init": today["vp"],
    }
    obj = F.build(
        payload, conn, table, inserters["TkWKBIntegration"], built.tables, inserters
    )
    assert not obj.available
    obj._compute_ref = tp.tk_module.Tk_WKB_payload(
        proxy, kx, z_init, today["v"], today["vp"], relabelled
    )
    with mock.patch.object(tp.tk_module, "ray", tp.FakeRay):
        assert obj.store() is True
    F.store(obj, conn, table, inserters["TkWKBIntegration"], built.tables, inserters)
    F.validate(obj, conn, table, built.tables)
    conn.commit()
    back = F.build(
        payload, conn, table, inserters["TkWKBIntegration"], built.tables, inserters
    )
    assert back.available
    conn.close()
    engine.dispose()

    # the numerical stand-in on the relabelled redshifts, so that the switch node is the same
    # object in both rows (the consumer matches the two by serial)
    num = tp.NumericStandIn(M, kx, today)
    by_z = {z.z: z for z in relabelled}
    for nv in num.values:
        if nv.z.z in by_z:
            nv.z = by_z[nv.z.z]
    f_mem = TkSourceFunctions(model, kw, num, obj)
    f_back = TkSourceFunctions(model, kw, num, back)

    readings, mismatches = 0, []

    def same(label, a, b):
        nonlocal readings
        readings += 1
        if te.hx(a) != te.hx(b):
            mismatches.append((label, te.hx(a), te.hx(b)))

    # the stored rows and the pieces, field by field
    assert len(obj.values) == len(back.values)
    vb = {v.z.z: v for v in back.values}
    for v in obj.values:
        w = vb[v.z.z]
        for fld in (
            "theta_mod_2pi",
            "theta_residual",
            "M",
            "dlnM_dz",
            "omega",
            "T_WKB",
            "friction",
            "H_ratio",
        ):
            same(f"value {fld} z={v.z.z!r}", getattr(v, fld), getattr(w, fld))
        readings += 2
        if v.theta_div_2pi != w.theta_div_2pi or v.piece_index != w.piece_index:
            mismatches.append(("value div/piece", v.z.z, None))
    assert len(obj.pieces) == len(back.pieces)
    for p, q in zip(obj.pieces, back.pieces):
        for fld in (
            "t_top",
            "z_top",
            "t_bottom",
            "z_bottom",
            "t_anchor",
            "z_anchor",
            "B",
            "delta",
            "c",
            "R_anchor",
            "H_anchor",
        ):
            same(f"piece {p.index} {fld}", getattr(p, fld), getattr(q, fld))
        for side in ("top_end", "bottom_end"):
            a, b = getattr(p, side), getattr(q, side)
            if (a is None) != (b is None):
                mismatches.append((f"piece {p.index} {side} presence", a, b))
                continue
            if a is not None:
                for key in a:
                    same(f"piece {p.index} {side} {key}", a[key], b[key])

    # the consumer, at every stored sample in its WKB region and at every grid midpoint there
    zs = sorted((v.z.z for v in obj.values if v.z.z <= f_mem.crossover_z), reverse=True)
    pts = list(zs) + [expm1(0.5 * (log1p(a) + log1p(b))) for a, b in zip(zs, zs[1:])]
    for z in pts:
        for name in ("M", "dlnM_dz", "omega", "T_WKB", "dT_WKB_dz"):
            same(
                f"consumer {name} z={z!r}",
                getattr(f_mem, name)(z),
                getattr(f_back, name)(z),
            )
        same(
            f"consumer theta z={z!r}",
            f_mem.phase.theta_mod_2pi(z),
            f_back.phase.theta_mod_2pi(z),
        )
    for u in f_mem.break_points:
        for side in ("lo", "hi"):
            for name in ("M", "dlnM_dz", "omega", "T_WKB", "dT_WKB_dz"):
                same(
                    f"consumer {name} at point {u!r} {side}",
                    getattr(f_mem, name)(u, z_is_log=True, side=side),
                    getattr(f_back, name)(u, z_is_log=True, side=side),
                )
    return {
        "readings": readings,
        "mismatches": mismatches[:20],
        "mismatch_count": len(mismatches),
        "values": len(obj.values),
        "pieces": len(obj.pieces),
        "points_read": len(pts),
    }


def tk_label():
    return tp.tk_module.TK_PHASE_SOLVER_LABEL


# ---------------------------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------------------------


def run_cell(M, ik, k_inv, disc, shard_rec):
    model, so = M["model"], M["standoff"]
    f = model.functions
    S = te.k_setup_T(M, k_inv)
    kw, kx = te.p2.exit_times(M["cosmo"], M["units"], k_inv)[:2]
    k = S["k"]
    bps = S["bps"]
    today = S["num"]["T"]["prod"]
    z_stop = today["z_stop"]
    inp = te.T_inputs(M, S)
    part4 = te.T_part_d(M, S, bps, inp, "side")
    # The control: Part 4's (d) worst against the tight reference, bit for bit. Since the user's
    # decision after this prompt's Q2 stop (2026-12-15) consumer_d splines (1+z) d ln M/dz, which
    # T does not read, so T is still reproduced bit for bit and dT is not: its worst is
    # recorded beside Part 4's ("d_worst_now")
    control = {q: part4["worst"][q] == shard_rec["worst"]["d"][q] for q in ("T", "dT")}

    # production
    obj, wall = tp.tk_object(M, kx, today, "new")
    fns, wall_f = tp.tk_functions(M, kw, kx, today, obj)
    phase, reused = cached_exact_phase(model, kx, "Tk", model.z_sample)
    assert reused
    assert phase.standoff == so, (phase.standoff, so)
    z_init = obj.z_init
    assert z_init == z_stop
    values = sorted(obj.values, key=lambda v: -v.z.z)
    stored = [v.z.z for v in values]

    # Q1: Rep to below the lowest stored sample, on a Src stopped at every stored sample, with the
    # exact leading phase
    stops_t = [log1p(z) for z in stored + part4["d_samples"] + inp["all_off"]] + [
        log1p(z_stop)
    ]
    src_full, _, failed_full = te.p4.option_d(M, S, "T", bps, stops_t)
    bg_x = te.br.Bg(model, "T", k, lead_delta=lead_exact_factory(k, f.cs_tau))
    t_lowest = log1p(min(stored))
    rep_full = te.br.Rep(
        bg_x, src_full, z_stop, today["v"], today["vp"], bps, so, t_lowest
    )
    q1_rows = []
    for i, v in enumerate(values):
        z = v.z.z
        T_rep, Tp_rep, env, om, *_ = rep_full.at(z)
        T_st, T_cols, Tp_cols = stored_T_Tp(v)
        z_next = values[i + 1].z.z if i + 1 < len(values) else None
        q1_rows.append(
            {
                "z": z,
                "piece": v.piece_index,
                "T": abs(T_st - T_rep) / env,
                "T_cols": abs(T_cols - T_rep) / env,
                "dT": abs(Tp_cols - Tp_rep) / (env * om),
                "where": (
                    te.location(z_next, z, disc) if z_next is not None else "lowest"
                ),
            }
        )
    # the pieces
    q1_pieces = []
    for p, rp in zip(obj.pieces, rep_full.pieces):
        q1_pieces.append(
            {
                "index": p.index,
                "B_ratio": abs(p.B / rp.B - 1.0),
                "delta": abs(te.br.wrap(p.delta - rp.delta)),
                "anchor_identical": te.hx(p.z_anchor) == te.hx(rp.z_a),
                "z_anchor": p.z_anchor,
            }
        )
    pieces_count_equal = len(obj.pieces) == len(rep_full.pieces)

    # Q1, second: at Part 4's own d_samples against Part 4's own Rep
    by_z = {v.z.z: v for v in values}
    ends = []
    for p in obj.pieces:
        for e in (p.top_end, p.bottom_end):
            if e is not None:
                ends.append(e)
    q1b_rows, q1b_missing = [], []
    for z in part4["d_samples"]:
        T_rep, Tp_rep, env, om, *_ = part4["rep"].at(z)
        if z in by_z:
            _, T_p, Tp_p = stored_T_Tp(by_z[z])
            kind = "node"
        else:
            hit = [e for e in ends if expm1(e["t"]) == z]
            if len(hit) != 1:
                q1b_missing.append(z)
                continue
            T_p, Tp_p = end_T_Tp(k, f.cs_tau, z_init, hit[0])
            kind = "end"
        q1b_rows.append(
            {
                "z": z,
                "kind": kind,
                "T": abs(T_p - T_rep) / env,
                "dT": abs(Tp_p - Tp_rep) / (env * om),
            }
        )

    # Q2: production's consumer against consumer_d at every off-node point of the band
    cd = part4["consumer_d"]
    ref = inp["ref"]
    q2_rows = []
    for (zl, zh), pts in zip(inp["band"], inp["offs_band"]):
        for z in pts:
            T_r, Tp_r, env, om, *_ = part4["rep"].at(z)
            T_d, Tp_d = cd(z)
            T_p, Tp_p = prod_consumer(fns, z)
            T_c, Tp_c = fns.T_WKB(z), fns.dT_WKB_dz(z)
            rv, rvp = ref[z]
            q2_rows.append(
                {
                    "z": z,
                    "where": te.location(zl, zh, disc),
                    "T": abs(T_p - T_d) / env,
                    "dT": abs(Tp_p - Tp_d) / (env * om),
                    "T_convenience": abs(T_c - T_d) / env,
                    "dT_convenience": abs(Tp_c - Tp_d) / (env * om),
                    "ref_prod_T": abs(T_p - rv) / env,
                    "ref_prod_dT": abs(Tp_p - rvp) / (env * om),
                    "ref_d_T": abs(T_d - rv) / env,
                    "ref_d_dT": abs(Tp_d - rvp) / (env * om),
                }
            )
    # beside it: the harness's split_splines formulas on production's own samples
    lo, hi = min(part4["d_samples"]), max(part4["d_samples"])
    # (1+z) d ln M/dz, as consumer_d and production spline it
    own = [
        (log1p(v.z.z), v.theta_residual, v.M, (1.0 + v.z.z) * v.dlnM_dz)
        for v in values
        if lo <= v.z.z <= hi
    ]
    own += [
        (e["t"], e["phi"], e["M"], exp(e["t"]) * e["dlnM_dz"])
        for e in ends
        if lo <= expm1(e["t"]) <= hi
    ]
    own.sort(key=lambda r: -r[0])
    xo = [r[0] for r in own]
    pieces_own = te.p4.split_splines(
        xo,
        [
            te.p4.unwrapped(xo, [r[1] for r in own]),
            [r[2] for r in own],
            [r[3] for r in own],
        ],
        bps,
    )
    bg = part4["bg"]

    def consumer_own(z):
        x = log1p(z)
        phi, A, dlnM_scaled = te.p4.eval_split(pieces_own, x)
        dlnM = dlnM_scaled / (1.0 + z)
        dphi = te.p4.eval_split(pieces_own, x, deriv=True)[0]
        th = phi - bg.lead_delta(z_stop, z)
        om = (te.ep.leading(model, "T", k, z)) ** 0.5 + dphi / (1.0 + z)
        return A * sin(th), A * (dlnM * sin(th) + om * cos(th))

    own_T = own_dT = 0.0
    own_unrep = 0
    for (zl, zh), pts in zip(inp["band"], inp["offs_band"]):
        for z in pts:
            T_r, Tp_r, env, om, *_ = part4["rep"].at(z)
            try:
                T_o, Tp_o = consumer_own(z)
            except ValueError:
                own_unrep += 1
                continue
            T_d, Tp_d = cd(z)
            own_T = max(own_T, abs(T_o - T_d) / env)
            own_dT = max(own_dT, abs(Tp_o - Tp_d) / (env * om))

    # Q3: continuity at each point production re-matched at
    PB = tp.tk_module._PieceBuilder
    q3 = []
    for above, below in zip(obj.pieces[:-1], obj.pieces[1:]):
        u = above.t_bottom
        z_b = expm1(u)
        pa = PB(
            above.index,
            above.t_top,
            above.z_top,
            above.t_anchor,
            above.z_anchor,
            above.B,
            above.delta,
            above.c,
            above.R_anchor,
            above.H_anchor,
        )
        pb = PB(
            below.index,
            below.t_top,
            below.z_top,
            below.t_anchor,
            below.z_anchor,
            below.B,
            below.delta,
            below.c,
            below.R_anchor,
            below.H_anchor,
        )
        r_hi = phase.read_t(u + so, "hi")
        r_lo = phase.read_t(u - so, "lo")
        om_hi, _, dlnM_hi = tp.tk_module._converted(model, r_hi, z_b)
        om_lo, _, dlnM_lo = tp.tk_module._converted(model, r_lo, z_b)
        H_hi, H_lo = f.Hubble(r_hi.z), f.Hubble(r_lo.z)
        _, th_up = reduce_exactly_mod_2pi(pa.theta_exact(k, f.cs_tau, z_b, r_hi.R))
        _, th_lo = reduce_exactly_mod_2pi(pb.theta_exact(k, f.cs_tau, z_b, r_lo.R))
        a_up = pa.amplitude(model, z_b, om_hi, H_hi)
        a_lo = pb.amplitude(model, z_b, om_lo, H_lo)
        T_up = a_up * sin(th_up)
        Tp_up = T_up * dlnM_hi + a_up * om_hi * cos(th_up)
        T_lo = a_lo * sin(th_lo)
        Tp_lo = T_lo * dlnM_lo + a_lo * om_lo * cos(th_lo)
        B_equiv = (
            above.B
            * sqrt(above.H_anchor / H_lo)
            * exp(float(f.friction_F.delta(above.z_anchor, z_b)))
        )
        H_jump_half = 0.5 * (H_lo / H_hi - 1.0)
        q3.append(
            {
                "u": u,
                "z": z_b,
                "T": abs(T_up - T_lo) / abs(a_up),
                "dT": abs(Tp_up - Tp_lo) / (abs(a_up) * om_hi),
                "B_ratio_less_half_dH": below.B / B_equiv - 1.0 - H_jump_half,
                "H_jump_half": H_jump_half,
                "where": te.location(z_b, z_b, disc),
                # where the point lies: in K's band (above the junction) or K_c's (below), and
                # the jumps of the non-oscillatory solution there, as Rep forms them
                "region": "K" if u > phase.junction.t_j else "Kc",
                "alpha_jump": r_lo.alpha / r_hi.alpha - 1.0,
                "p_over_2alpha_jump": r_lo.p / (2.0 * r_lo.alpha)
                - r_hi.p / (2.0 * r_hi.alpha),
                # the harness's own reading of the same re-match (Rep on the Q1 Src)
                "rep": next(
                    (
                        {
                            "B_ratio_less_half_dH": rr["B_ratio"] - rr["H_jump_half"],
                            "alpha_jump": rr["alpha_jump"],
                        }
                        for rr in rep_full.rematches
                        if rr["u"] == u
                    ),
                    None,
                ),
            }
        )

    rt = None
    if ik == ROUND_TRIP_K_INDEX:
        rt = round_trip(M, kw, kx, today)

    def w(rows, key):
        r = _worst(rows, key)
        return (
            None
            if r is None
            else {"value": r[key], "z": r["z"], "where": r.get("where")}
        )

    return {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "control_part4_equal": control,
        "part4_worst_d": shard_rec["worst"]["d"],
        "d_worst_now": part4["worst"],
        "values": len(values),
        "pieces": len(obj.pieces),
        "pieces_count_equal": pieces_count_equal,
        "harness_failed": failed_full or part4["d_failed"],
        "junction_moved": inp["J5"]["moved"],
        "metadata": obj.metadata,
        "wall_compute_store": wall,
        "wall_functions": wall_f,
        "Q1": {
            "T": w(q1_rows, "T"),
            "T_cols": w(q1_rows, "T_cols"),
            "dT": w(q1_rows, "dT"),
            "pieces": q1_pieces,
            "B_ratio": max((p["B_ratio"] for p in q1_pieces), default=0.0),
            "delta": max((p["delta"] for p in q1_pieces), default=0.0),
            "anchors_identical": all(p["anchor_identical"] for p in q1_pieces),
        },
        "Q1_part4": {
            "samples": len(q1b_rows),
            "missing": q1b_missing,
            "T": w(q1b_rows, "T"),
            "dT": w(q1b_rows, "dT"),
            "ends": sum(1 for r in q1b_rows if r["kind"] == "end"),
        },
        "Q2": {
            "points": len(q2_rows),
            "T": w(q2_rows, "T"),
            "dT": w(q2_rows, "dT"),
            "T_convenience": w(q2_rows, "T_convenience"),
            "dT_convenience": w(q2_rows, "dT_convenience"),
            "own_samples_T": own_T,
            "own_samples_dT": own_dT,
            "own_samples_unrepresented": own_unrep,
            "ref_prod_T": w(q2_rows, "ref_prod_T"),
            "ref_prod_dT": w(q2_rows, "ref_prod_dT"),
            "ref_d_T": w(q2_rows, "ref_d_T"),
            "ref_d_dT": w(q2_rows, "ref_d_dT"),
        },
        "Q3": q3,
        "round_trip": rt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = te.provenance(SCRIPT)
    shards = te.load_p4_T()
    t0 = time.perf_counter()
    cells, lines = [], []
    disc = te.discontinuities_z(te.p2.model_bundle("QCD"))
    for model in te.MODELS:
        if args.model is not None and args.model != model:
            continue
        M = te.p2.model_bundle(model)
        for ik, k_inv in enumerate(te.p2.K_INV_MPC):
            if args.k_index is not None and ik != args.k_index:
                continue
            if (
                args.k_index is None
                and te.shard_of(model, ik, args.nshards) != args.shard
            ):
                continue
            tc = time.perf_counter()
            cell = run_cell(M, ik, k_inv, disc, shards[(model, ik)])
            cell["model"] = model
            cell["wall_seconds"] = time.perf_counter() - tc
            cells.append(cell)
            q1, q1b, q2 = cell["Q1"], cell["Q1_part4"], cell["Q2"]
            q3T = max((r["T"] for r in cell["Q3"]), default=0.0)
            q3P = max((r["dT"] for r in cell["Q3"]), default=0.0)
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): {cell['values']} values, {cell['pieces']} pieces; "
                f"Q1 T {q1['T']['value']:.2e} dT {q1['dT']['value']:.2e} B {q1['B_ratio']:.1e} "
                f"delta {q1['delta']:.1e} anchors {q1['anchors_identical']}; "
                f"Q1@Part4 T {q1b['T']['value']:.2e} dT {q1b['dT']['value']:.2e} "
                f"({q1b['samples']} samples, {len(q1b['missing'])} missing); "
                f"Q2 T {q2['T']['value']:.2e} dT {q2['dT']['value']:.2e} ({q2['points']} points); "
                f"ref prod {q2['ref_prod_T']['value']:.2e}/{q2['ref_prod_dT']['value']:.2e} "
                f"d {q2['ref_d_T']['value']:.2e}/{q2['ref_d_dT']['value']:.2e}; "
                f"Q3 {q3T:.1e}/{q3P:.1e}; control {cell['control_part4_equal']}"
                + (
                    f"; round trip {cell['round_trip']['readings']} readings, "
                    f"{cell['round_trip']['mismatch_count']} differ"
                    if cell["round_trip"] is not None
                    else ""
                )
                + f"; {cell['wall_seconds']:.1f} s"
            )
            lines.append(line)
            print(line, flush=True)
    wall = time.perf_counter() - t0
    lines.append(f"wall time {wall:.1f} s")
    if args.model is not None or args.k_index is not None:
        return
    te.write_outputs(
        f"q123_reproduction_shard{args.shard}of{args.nshards}",
        prov,
        {"cells": cells, "wall_seconds": wall},
        lines,
    )


if __name__ == "__main__":
    main()
