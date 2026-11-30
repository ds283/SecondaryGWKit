"""levin-phase-floor 07d diag5 (new in diag5; the brief's section 3 items 1 and 2): replay the six calls from refs7's
captures, in this process, Ray-free, at 07d's code (the worktree's module, which 07d's census ran) or at 07c's code
(07c's module, ``state/variants/levin_quadrature_07c.py``, installed by 07d Part A''s ``variant_loader.py`` before
anything imports ``AdaptiveLevin``), with the leaf instrument on, and compare each with **its own code's** census
record bit for bit.

Compared (floats by ``float.hex``, arrays by dtype, shape and bytes): value, abserr, converged, num_regions, max_depth;
the returned regions' arrays where the census stored them (the census record's ``regions`` entry for the call, every
key but index/regime/group/x_span/notify_label, against 07d's census worker's own ``_region_arrays_06g`` and
``_region_arrays_07`` (read from its text by ``census_arrays_diag5.py``) on the replay's result, as 07d Part A's ``replay_07d.py`` compared them); at 07d also the four
counts ``num_cc_solves``, ``num_cc_gate_route_changes``, ``num_cc_noise_set``, ``num_cc_resampled``.
``reproduces_census`` iff every one agrees. A replay that does not reproduce is a stop (brief section 5): the script
records it and exits 1.

The instrument changes nothing it observes:
- ``_adaptive_levin_subregion`` is wrapped at the module attribute (``_adaptive_levin()``'s ``_solve`` looks the name up
  in the module's globals at call time) by a pass-through that calls the original with the same arguments, returns the
  very object it returned, and records, for every solve the call makes, its span, ``force_direct`` and the scalars of
  the returned dict (value, is_direct, phase_span, abserr_direct, phase_err and its parts, node error, truncation, the
  07d flags ``cc_gate_route_changed``, ``cc_noise_set``, ``cc_num_resampled``, guarded);
- at 07d only, ``_cc_standard_chop`` is wrapped the same way (its argument's length n and the cut it returns), and
  ``sys.monitoring`` (PY_RETURN, local to the code object of ``_adaptive_levin_subregion_cc``) reads, as the rule
  returns, its locals ``estimate`` (|CC_{8N-7} - CC_{4N-3}|), ``noise`` (kappa s_own), ``floor``, ``floor_less_node``,
  ``declared_err`` and ``value``: the terms the solve itself used, not recomputed. A callback only reads;
- 07d Part A's ``StopInstrument`` (``replay_07d.py``, copied unchanged), the chase stop's pass-throughs, for each
  leaf's ``chase_stopped``.
Per returned leaf it joins the region (``replay_07d.leaf_records``) to its own solve (same span, the solve's value equal
by hex to the region's ``value_own``, the last such solve) and records V = the solve's ``phase_span`` (V as the driver
computed it on the leaf's order-N nodes), the route, and the CC terms. It also checks how the call's value and abserr
are assembled from the leaves (plain ascending sum of ``value``; plain ascending sum of ``budget_err`` plus
|fsum of node_error_signed|), by hex.

Writes OUT_DIR/<code>/<sid>.json; refuses to overwrite.
Usage: PYTHONPATH=<worktree> python -B replay_diag5.py CODE OUT_DIR      (CODE: 07d | 07c)
"""

import datetime
import hashlib
import json
import math
import os
import pickle
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D5 = HERE.parent
V = D5.parent
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")
LQ07D = WT / "AdaptiveLevin" / "levin_quadrature.py"
LQ07D_SHA = "90e2cd3ab17747b55cdfa36a5efaa6b409d360fb714be0fa88ac0a6bc90979fd"
LQ07C = D5 / "state" / "variants" / "levin_quadrature_07c.py"
LQ07C_SHA = "d141a80bf0484058a0d7f625926b2e283a4bb64114bc84ccfd81339a6f249be6"
sys.path.insert(0, str(HERE / "from_07d_a2"))  # replay_07d (helpers), variant_loader
sys.path.insert(0, str(HERE / "from_07d_census"))  # harness (the captures unpickle through it); the worker is read by census_arrays_diag5
sys.path.insert(0, str(HERE))  # census_arrays_diag5

CALLS = [("h-1e-8-0-33853", 4, "0-33853@1e-8"), ("h-1e-8-0-12591", 5, "0-12591@1e-8"),
         ("h-1e-8-3-37337", 1, "3-37337@1e-8"), ("h-1e-7-0-12977", 3, "0-12977@1e-7"),
         ("h-1e-8-0-33699", 4, "0-33699@1e-8"), ("h-1e-8-3-13905", 2, "3-13905@1e-8")]
CENSUS = {"07d": (V / "review/final/index07d.json", MAIN / "var/runs/levin-phase-floor-07d-census-20261125T131837",
                  "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"),
          "07c": (MAIN / "var/levin-phase-floor-07c/review/final/index07c.json",
                  MAIN / "var/runs/levin-phase-floor-07c-census-20261119T201419",
                  "33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e")}
COUNTS = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")
SOLVE_KEYS = ("value", "phase_span", "abserr_direct", "phase_err", "phase_err_roundoff", "phase_err_declared",
              "phase_err_less_node", "node_error_signed", "node_error_bound", "abserr_truncation", "resasc")
SOLVE_FLAGS = ("is_direct", "guarded", "cc_gate_route_changed", "cc_noise_set")
CC_LOCALS = ("estimate", "noise", "floor", "floor_less_node", "declared_err", "value")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def H(x):
    return None if x is None else float(x).hex()


def unit(w, key):
    """review/final/scripts/newly_unconverged.py's unit() (copied in scripts/from_07d_review/), changed "diag5": the
    index and the run directory from CENSUS; the index's checkpoint SHA-256 checked."""
    ix_p, run, ck = CENSUS[w]
    IX = json.loads(Path(ix_p).read_text())
    assert IX["sha256"] == ck  # diag5
    e = IX["units"][key]
    with open(run / "checkpoint.jsonl", "rb") as f:
        f.seek(e[0]); raw = f.read(e[1])
    assert hashlib.sha256(raw).hexdigest() == e[2]
    d = json.loads(raw)["data"]
    with open(run / d["pickle"], "rb") as g:
        g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
    assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"]
    return d, pickle.loads(rp)


class LeafInstrument:
    """The pass-throughs and the sys.monitoring reader (see the module docstring)."""

    TOOL = 4

    def __init__(self, LQ, code):
        self.LQ, self.code = LQ, code
        self.solves = None
        self._cc = []
        self._chop = []
        orig_sub = LQ._adaptive_levin_subregion
        inst = self

        def w_sub(x_span, *a, **k):
            if inst.solves is None:
                return orig_sub(x_span, *a, **k)
            inst._cc, inst._chop = [], []
            d = orig_sub(x_span, *a, **k)
            try:
                rec = {"seq": len(inst.solves), "a": H(x_span[0]), "b": H(x_span[1]),
                       "force_direct": bool(k.get("force_direct", False))}
                for key in SOLVE_KEYS:
                    v = d.get(key)
                    rec[key] = None if v is None else H(v)
                for key in SOLVE_FLAGS:
                    rec[key] = None if key not in d else bool(d[key])
                rec["cc_num_resampled"] = d.get("cc_num_resampled")
                rec["cc_locals"] = inst._cc[-1] if inst._cc else None
                rec["n_cc_rules"] = len(inst._cc)
                rec["chop"] = inst._chop[-1] if inst._chop else None
                rec["n_chop"] = len(inst._chop)
                inst.solves.append(rec)
            except Exception as e:  # never let the record change the computation
                inst.solves.append({"error": repr(e)})
            return d

        LQ._adaptive_levin_subregion = w_sub
        if code == "07d":
            orig_chop = LQ._cc_standard_chop

            def w_chop(coeffs, tol):
                cut = orig_chop(coeffs, tol)
                try:
                    inst._chop.append({"n": int(len(coeffs)), "cut": int(cut), "plateau": bool(int(cut) < len(coeffs))})
                except Exception as e:  # noqa: BLE001
                    inst._chop.append({"error": repr(e)})
                return cut

            LQ._cc_standard_chop = w_chop
            M = sys.monitoring
            M.use_tool_id(self.TOOL, "diag5")
            cc_code = LQ._adaptive_levin_subregion_cc.__code__

            def on_return(code_, offset, retval):
                try:
                    fl = sys._getframe(1).f_locals
                    inst._cc.append({k: H(fl.get(k)) for k in CC_LOCALS})
                except Exception as e:  # noqa: BLE001
                    inst._cc.append({"error": repr(e)})

            M.register_callback(self.TOOL, M.events.PY_RETURN, on_return)
            M.set_local_events(self.TOOL, cc_code, M.events.PY_RETURN)

    def begin(self):
        self.solves = []

    def end(self):
        s, self.solves = self.solves, None
        return s


def main():
    code, out_dir = sys.argv[1], Path(sys.argv[2])
    if code not in ("07d", "07c"):
        raise SystemExit("CODE is 07d or 07c")
    if os.environ.get("PYTHONPATH", "").split(":")[0] != str(WT):
        raise SystemExit("PYTHONPATH must start with the worktree")
    cdir = out_dir / code
    for unit_, idx, _ in CALLS:
        if (cdir / f"{unit_}_g{idx}.json").exists():
            raise SystemExit(f"{unit_} #{idx}: output exists; not overwritten")
    if sha256(LQ07D) != LQ07D_SHA:
        raise SystemExit("the worktree's levin_quadrature.py has another SHA-256")
    if code == "07d":
        import AdaptiveLevin.levin_quadrature as LQ

        module_path, module_sha, VL = LQ07D, LQ07D_SHA, None
    else:
        import variant_loader as VL

        LQ = VL.install(LQ07C, LQ07C_SHA, "diag5_07c")
        module_path, module_sha = LQ07C, LQ07C_SHA
    import ray
    import ray.cloudpickle as cp

    import AdaptiveLevin
    import census_arrays_diag5 as CA  # 07d's census worker's region-array recorders, their text unchanged

    WKNS = CA.load()
    from replay_07d import StopInstrument, jsonable, leaf_records, same

    if AdaptiveLevin.levin_quadrature is not LQ or Path(LQ.__file__).resolve() != Path(module_path).resolve():
        raise SystemExit("the module the replay runs is not the one named")
    if Path(AdaptiveLevin.__file__).resolve().parent.parent != WT:
        raise SystemExit("AdaptiveLevin is not the worktree's")
    caps_p = V / "refs7" / "out" / "capture_refs7.json"
    caps = {(e["unit"], e["index"]): e for e in json.loads(caps_p.read_text())}
    stop = StopInstrument(LQ)
    stop.install()
    li = LeafInstrument(LQ, code)
    cdir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for unit_, idx, key in CALLS:
        e = caps[(unit_, idx)]
        with open(Path(e["dir"]) / e["pickle"], "rb") as f:
            f.seek(e["offset"]); blob = f.read(e["length"])
        if hashlib.sha256(blob).hexdigest() != e["sha256"]:
            raise SystemExit(f"{unit_} #{idx}: capture blob has another SHA-256")
        rec = cp.loads(blob)
        kw = dict(rec["kw"])
        d, p = unit(code, key)
        cr = [x for x in d["calls"] if x["index"] == idx][0]
        gr = [x for x in p["regions"] if x["index"] == idx][0]
        if cr["notify_label"] != rec["notify_label"]:
            raise SystemExit(f"{unit_} #{idx}: notify_label differs from the census call's")
        stop.begin()
        li.begin()
        t0 = time.perf_counter()
        result = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **kw)
        wall = time.perf_counter() - t0
        solves = li.end()
        st = stop.state
        stop.state = None
        regs = result["regions"]
        call = {"index": rec["index"], "notify_label": rec["notify_label"], "result": result, "kw": kw,
                "default_depth_max": getattr(LQ, "DEFAULT_LEVIN_MAX_DEPTH", None)}
        arrays = {**WKNS["_region_arrays_06g"](call), **WKNS["_region_arrays_07"](call)}
        got = {"value": H(result["value"]), "abserr": H(result["abserr"]), "converged": bool(result["converged"]),
               "num_regions": int(result["num_regions"]), "max_depth": int(max(r.depth for r in regs))}
        want = {"value": cr["value"]["hex"], "abserr": cr["abserr"]["hex"], "converged": bool(cr["converged"]),
                "num_regions": int(cr["num_regions"]), "max_depth": int(cr["max_depth"])}
        if code == "07d":
            for k in COUNTS:
                got[k] = None if result.get(k) is None else int(result[k])
                want[k] = cr.get(k)
        problems = [f"{k}: replay {got[k]} census {want[k]}" for k in want if got[k] != want[k]]
        region_diff = sorted(k for k in set(arrays) | set(gr) if k not in ("index", "regime", "group", "x_span", "notify_label")
                             and (k not in arrays or k not in gr or not same(arrays[k], gr[k])))
        region_keys = sorted(k for k in set(arrays) & set(gr))
        if region_diff:
            problems.append(f"region arrays differ: {region_diff}")
        # the call's assembly from its leaves, by hex
        val = 0.0
        eps = 0.0
        node = []
        for r in regs:
            val = val + r.value
            if r.budget_err is not None:
                eps = eps + r.budget_err
            if r.node_error_signed is not None:
                node.append(r.node_error_signed)
        assembly = {"value_plain_ascending_sum": H(val), "value_equal": H(val) == got["value"],
                    "value_fsum": H(math.fsum(r.value for r in regs)),
                    "budget_err_sum": H(eps), "node_fsum": H(math.fsum(node)), "abserr_rebuilt": H(eps + abs(math.fsum(node))),
                    "abserr_equal": H(eps + abs(math.fsum(node))) == got["abserr"], "n_cc_leaves_with_E": len(node),
                    "atol": H(kw.get("atol")), "rtol": kw.get("rtol"),
                    "request": H(max(kw.get("atol"), kw.get("rtol") * abs(result["value"])))}
        # the leaves, joined to their own solves
        stopped = st["recs"] if st else []
        leaves = jsonable(leaf_records(result, stopped))
        by_span = {}
        for s in solves:
            if "error" not in s:
                by_span.setdefault((s["a"], s["b"]), []).append(s)
        n_join_fail = 0
        for L, r in zip(leaves, regs):
            cands = [s for s in by_span.get((L["start"], L["end"]), []) if s["value"] == L["value_own"]
                     and bool(s["is_direct"]) == (r.type != "Levin")]
            L["own_solve_seq"] = cands[-1]["seq"] if cands else None
            L["n_own_solve_candidates"] = len(cands)
            L["budget_err_replay"] = H(r.budget_err)
            if not cands:
                n_join_fail += 1
                continue
            s = cands[-1]
            L["V"] = s["phase_span"]
            L["V_over_pi"] = float.fromhex(s["phase_span"]) / math.pi
            L["own_solve"] = s
        doc = {"header": {"title": f"levin-phase-floor 07d diag5: replay of {unit_} #{idx} at {code}'s code",
                          "written": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "host": socket.gethostname(), "script": str(Path(__file__).resolve()),
                          "script_sha256": sha256(__file__), "module": str(module_path), "module_sha256": module_sha,
                          "module_sha256_now": sha256(module_path), "worker_sha256": CA.SOURCE_SHA256, "census_arrays_sha256": sha256(CA.__file__),
                          "replay_07d_sha256": sha256(HERE / "from_07d_a2" / "replay_07d.py"),
                          "capture": {k: e[k] for k in ("dir", "pickle", "offset", "length", "sha256")},
                          "captures_json_sha256": sha256(caps_p), "census_run": str(CENSUS[code][1]),
                          "census_checkpoint_sha256": CENSUS[code][2],
                          "variant_evidence": None if VL is None else jsonable(VL.evidence()), "python": sys.version},
               "unit": unit_, "index": idx, "census_key": key, "code": code, "replay": got, "census": want,
               "region_keys_compared": region_keys, "region_keys_differing": region_diff, "problems": problems,
               "reproduces_census": not problems, "wall_s": wall, "x_span": [H(x) for x in rec["x_span"]],
               "kw": {k: v for k, v in kw.items() if not callable(v)}, "assembly": assembly,
               "result_counts": {k: result.get(k) for k in COUNTS},
               "num_subregion_solves": result.get("num_subregion_solves"),
               "num_untrusted_regions": result.get("num_untrusted_regions"),
               "chase": {k: result.get(k) for k in ("num_chase_stops", "num_chase_stopped_leaves", "num_chase_noise_bisections")},
               "stop_instrument": {"fail": None if st is None else st["fail"], "n_recorded": len(stopped)},
               "n_solves_recorded": len(solves), "n_solve_record_errors": sum(1 for s in solves if "error" in s),
               "n_leaf_join_failures": n_join_fail, "leaves": leaves, "solves": solves,
               "ray_initialized": ray.is_initialized()}
        (cdir / f"{unit_}_g{idx}.json").write_text(json.dumps(jsonable(doc)))
        n_ok += not problems
        print(f"{unit_} #{idx} at {code}: {'REPRODUCES' if not problems else 'DIFFERS: ' + '; '.join(problems)}; value "
              f"{got['value']} abserr {got['abserr']} conv {got['converged']} regions {got['num_regions']} depth "
              f"{got['max_depth']} counts {[got.get(k) for k in COUNTS]} region keys {len(region_keys)}; solves "
              f"{len(solves)}; join failures {n_join_fail}; assembly value {assembly['value_equal']} abserr "
              f"{assembly['abserr_equal']}; {wall:.1f} s", flush=True)
        if ray.is_initialized():
            raise SystemExit("Ray was initialised")
    print(f"{n_ok} of {len(CALLS)} reproduce their census record at {code}")
    return 0 if n_ok == len(CALLS) else 1


if __name__ == "__main__":
    sys.exit(main())
