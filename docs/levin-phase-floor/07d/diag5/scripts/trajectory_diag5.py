"""levin-phase-floor 07d diag5 (new in diag5): the global budget's trajectory of each of the six calls, at either code,
recorded by a read-only instrument, to show **when** each code bisected (or did not bisect) the leaf that carries the
call's error.

The instrument: ``sys.monitoring`` PY_RETURN events, local to the code object of ``_adaptive_levin``'s nested
``_pop_candidate`` (found among ``_adaptive_levin.__code__.co_consts``). At each return it reads, and only reads: the
leaf returned (span, depth, its error ``leaf.error`` as the heap ordered it, ``region._trusted``, ``leaf.checked``,
``region._declared_resolution``, ``region.abserr``, ``leaf.value``) and, from the ``_adaptive_levin`` frame, the locals
``running_eprime``, ``running_node``, ``running_request`` and ``num_check_passes`` as that iteration computed them, and
the number of leaves (``len(leaves)``). Every replay is compared with its own code's census record (value, abserr,
converged, num_regions, max_depth by hex) and with diag5's own replay (out/replays/<code>/), so that the instrument is
shown to change nothing; a difference is a stop.

Writes OUT_DIR/<code>/<unit>_g<idx>.json; refuses to overwrite.
Usage: PYTHONPATH=<worktree> python -B trajectory_diag5.py CODE OUT_DIR
"""

import datetime
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_diag5 as RD  # noqa: E402  (its paths, CALLS, unit(), constants; nothing runs at import)

H = RD.H


def main():
    code, out_dir = sys.argv[1], Path(sys.argv[2])
    if os.environ.get("PYTHONPATH", "").split(":")[0] != str(RD.WT):
        raise SystemExit("PYTHONPATH must start with the worktree")
    cdir = out_dir / code
    for unit_, idx, _ in RD.CALLS:
        if (cdir / f"{unit_}_g{idx}.json").exists():
            raise SystemExit("output exists; not overwritten")
    if RD.sha256(RD.LQ07D) != RD.LQ07D_SHA:
        raise SystemExit("the worktree's module has another SHA-256")
    if code == "07d":
        import AdaptiveLevin.levin_quadrature as LQ

        module_path, module_sha = RD.LQ07D, RD.LQ07D_SHA
    else:
        import variant_loader as VL

        LQ = VL.install(RD.LQ07C, RD.LQ07C_SHA, "diag5_07c")
        module_path, module_sha = RD.LQ07C, RD.LQ07C_SHA
    import ray
    import ray.cloudpickle as cp

    pop_code = [c for c in LQ._adaptive_levin.__code__.co_consts if hasattr(c, "co_name") and c.co_name == "_pop_candidate"]
    if len(pop_code) != 1:
        raise SystemExit("no unique _pop_candidate code object")
    pop_code = pop_code[0]
    state = {"recs": None}
    M = sys.monitoring
    TOOL = 5
    M.use_tool_id(TOOL, "diag5-trajectory")

    def on_return(code_, offset, leaf):
        recs = state["recs"]
        if recs is None:
            return
        try:
            fr = sys._getframe(2)
            loc = fr.f_locals
            r = {"i": len(recs), "running_eprime": H(loc.get("running_eprime")), "running_node": H(loc.get("running_node")),
                 "running_request": H(loc.get("running_request")), "num_check_passes": loc.get("num_check_passes"),
                 "n_leaves": len(loc["leaves"]) if "leaves" in loc else None, "frame": fr.f_code.co_name}
            if leaf is not None:
                reg = leaf.region
                r.update({"a": H(leaf.start), "b": H(leaf.end), "depth": int(leaf.depth), "error": H(leaf.error),
                          "trusted": reg._trusted, "checked": bool(leaf.checked), "type": reg.type,
                          "abserr": H(reg.abserr), "declared_resolution": H(reg._declared_resolution),
                          "value": H(leaf.value), "is_direct": bool(leaf.is_direct)})
            recs.append(r)
        except Exception as e:  # noqa: BLE001  never let the record change the computation
            recs.append({"error": repr(e)})

    M.register_callback(TOOL, M.events.PY_RETURN, on_return)
    M.set_local_events(TOOL, pop_code, M.events.PY_RETURN)
    caps = {(e["unit"], e["index"]): e for e in json.loads((RD.V / "refs7" / "out" / "capture_refs7.json").read_text())}
    cdir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for unit_, idx, key in RD.CALLS:
        e = caps[(unit_, idx)]
        with open(Path(e["dir"]) / e["pickle"], "rb") as f:
            f.seek(e["offset"]); blob = f.read(e["length"])
        if hashlib.sha256(blob).hexdigest() != e["sha256"]:
            raise SystemExit("capture blob has another SHA-256")
        rec = cp.loads(blob)
        d, _ = RD.unit(code, key)
        cr = [x for x in d["calls"] if x["index"] == idx][0]
        state["recs"] = []
        t0 = time.perf_counter()
        result = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **dict(rec["kw"]))
        wall = time.perf_counter() - t0
        recs, state["recs"] = state["recs"], None
        regs = result["regions"]
        got = {"value": H(result["value"]), "abserr": H(result["abserr"]), "converged": bool(result["converged"]),
               "num_regions": int(result["num_regions"]), "max_depth": int(max(r.depth for r in regs))}
        want = {"value": cr["value"]["hex"], "abserr": cr["abserr"]["hex"], "converged": bool(cr["converged"]),
                "num_regions": int(cr["num_regions"]), "max_depth": int(cr["max_depth"])}
        rp = RD.D5 / "out" / "replays" / code / f"{unit_}_g{idx}.json"
        mine = json.loads(rp.read_text())
        spans_equal = [[H(r.start), H(r.end)] for r in regs] == [[L["start"], L["end"]] for L in mine["leaves"]]
        values_equal = [H(r.value) for r in regs] == [L["value"] for L in mine["leaves"]]
        problems = [k for k in want if got[k] != want[k]] + ([] if spans_equal and values_equal else ["leaves differ from diag5's replay"])
        doc = {"header": {"script": str(Path(__file__).resolve()), "script_sha256": RD.sha256(__file__),
                          "replay_diag5_sha256": RD.sha256(RD.__file__), "module": str(module_path), "module_sha256": module_sha,
                          "host": socket.gethostname(),
                          "written": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "replay": str(rp), "replay_sha256": RD.sha256(rp)},
               "unit": unit_, "index": idx, "code": code, "replay": got, "census": want, "problems": problems,
               "reproduces": not problems, "wall_s": wall, "n_pops": len(recs), "pops": recs,
               "ray_initialized": ray.is_initialized()}
        (cdir / f"{unit_}_g{idx}.json").write_text(json.dumps(doc))
        ok += not problems
        print(f"{unit_} #{idx} at {code}: {'REPRODUCES' if not problems else 'DIFFERS ' + str(problems)}; pops {len(recs)}; "
              f"{wall:.1f} s", flush=True)
    print(f"{ok} of {len(RD.CALLS)} reproduce")
    return 0 if ok == len(RD.CALLS) else 1


if __name__ == "__main__":
    sys.exit(main())
