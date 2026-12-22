"""
handover prompt 28a, Part A (§1.5): the registered run (campaign handover, prompt 28a, slug
place-prod). The driver; `d28a_prod_launch.py` starts it, detached. The successor of prompt 28's
driver (`docs/handover/t-stop-depth/scripts/d28_prod_driver.py`, a record, not edited), changed
only in the cell script it runs (`d28a_prod.py`), the control it passes, the summary it records
(the new record's points and tops) and its names.

It runs the 100 cells of Part A -- LambdaCDM and QCD at production's 50 k
(`p2_backgrounds.K_INV_MPC`) -- each in a child process of its own (`d28a_prod.py --cell MODEL K
--control PROMPT-28's-CELL`), at most `PARALLEL` = 2 at once, each with a wall-clock budget of
`BUDGET_S` = 1 hour (over budget: killed and recorded `not reached`). Order: LambdaCDM's 50 k
ascending, then QCD's. The control is prompt 28's record of the same cell in
`docs/handover/t-stop-depth/out/run-prod/cells/` (§1.4).

**Records.** One checkpoint record per cell (`Run.record`, which stamps this script's SHA-256 and
the launch's git head and dirty flag). The payload is the cell's summary -- status, the tops (each
solved or its reason), its points (kind, N, x_T, status, omega^2's sign), the controls, the wall
-- plus the SHA-256 of the cell's full JSON, which stays in the run directory's `cells/`, the
SHA-256 of every script (`d28a_common.script_hashes`: this prompt's, prompt 28's and the imported
records), the tree's HEAD and `git status --short` when the cell ended, the worker's exit code and
the load average.

**Ending.** `done` (exit 0) if every cell is `ok`; otherwise `failed` (exit 2), with every other
cell recorded and reported. On SIGTERM or SIGINT the driver kills the cells in flight, records
`killed` and dies by the signal. A heartbeat thread refreshes the registry heartbeat every 60 s.

Usage: python -B d28a_prod_driver.py --run-dir RUN_DIR            (the registered run)
       python -B d28a_prod_driver.py --out-dir DIR --offlist MODEL:K[,MODEL:K...]
                                                                  (tests, k off the 50 only)

No Ray, no datastore, no lock.
"""

import argparse
import datetime
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_common as C  # noqa: E402

CONTROL_DIR = (
    C.REPO / "docs" / "handover" / "t-stop-depth" / "out" / "run-prod" / "cells"
)

REPO = C.REPO
WORKDIR = HERE.parent
PYTHON = Path(sys.executable)
PARALLEL = 2
BUDGET_S = 1.0 * 3600.0
POLL_S = 2.0
MODELS = ("LambdaCDM", "QCD")


def k_list():
    """Production's 50 k: p2_backgrounds.K_INV_MPC, the tuple d28a_prod.py checks against."""
    sys.path.insert(
        0, str(REPO / "docs" / "handover" / "collocation-domain" / "scripts")
    )
    import p2_backgrounds

    return tuple(p2_backgrounds.K_INV_MPC)


def uid_of(model, k) -> str:
    return f"{model}|{k:.6e}"


def control_of(unit):
    """Prompt 28's record of the same cell (its run, or its off-list test), or None."""
    name = f"{unit['model']}__{unit['k']:.6e}.json"
    for path in (
        CONTROL_DIR / name,
        CONTROL_DIR.parent.parent / "offlist" / "driver_test" / "cells" / name,
    ):
        if path.is_file():
            return path
    return None


def plan():
    return [{"uid": uid_of(m, k), "model": m, "k": k} for m in MODELS for k in k_list()]


def summary_of(data):
    out = {
        "model": data.get("model"),
        "k_inv_Mpc": data.get("k_inv_Mpc"),
        "status": data.get("status"),
        "error": data.get("error"),
        "wall": data.get("wall"),
        "timings": data.get("timings"),
    }
    if "points" in data:
        out["tops"] = {
            t: {
                "status": r.get("status"),
                "reason": r.get("reason"),
                "error": r.get("error"),
                "K_steps": r.get("K_steps"),
                "below_e2": r.get("below_e2_vs_top2"),
            }
            for t, r in data["tops"].items()
        }
        out["solved_tops"] = data["solved_tops"]
        out["points"] = [
            {
                "kind": p["kind"],
                "today": p["today"],
                "N_fixed": p.get("N_fixed"),
                "N": p["N"],
                "x_T": p["x_T"],
                "status": p["status"],
                "error": p.get("error"),
                "compute_would_refuse": (p.get("compute_checks") or {}).get(
                    "compute_would_refuse"
                ),
                "density": (p.get("density") or {}).get("status"),
            }
            for p in data["points"]
        ]
        out["control_bit_for_bit"] = data["control"]["bit_for_bit"]
        c28 = data.get("control_28")
        out["control_28_all_equal"] = None if c28 is None else c28["all_equal"]
        out["control_28_unequal"] = (
            None
            if c28 is None
            else [
                {"kind": s["kind"], "z": s["z"], "diffs": sorted(s.get("diffs", {}))}
                for s in c28["stops"]
                if not s.get("equal")
            ]
        )
        out["levels_ok"] = all(
            v["samples_equal"] and v["stop_equal"] for v in data["levels"].values()
        )
        out["production_walk_from_top"] = data.get("production_walk_from_top")
    return out


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir")
    group.add_argument("--out-dir")
    parser.add_argument("--offlist", default=None)
    args = parser.parse_args()

    run = None
    running = {}
    if args.run_dir is not None:
        if args.offlist:
            raise SystemExit("--offlist is for tests only")
        units = plan()
        if len(units) != 100:
            raise SystemExit(f"planned {len(units)} cells, not 100")
        import runregistrykit

        run = runregistrykit.Run(args.run_dir)
        out_dir = Path(run.path).resolve()
        offlist = False

        def terminal(signum, _frame):
            for proc in list(running.values()):
                try:
                    os.killpg(proc["popen"].pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
            run.finish("killed", exit_code=128 + signum)
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, terminal)
        run.heartbeat(pid=os.getpid(), stage="driver started")
        stop_beat = threading.Event()

        def beat():
            while not stop_beat.wait(60.0):
                try:
                    run.heartbeat()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=beat, daemon=True).start()
    else:
        if not args.offlist:
            raise SystemExit("--out-dir needs --offlist MODEL:K[,...]")
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ks = k_list()
        units = []
        for item in args.offlist.split(","):
            m, k = item.split(":")
            k = float(k)
            if k in ks:
                raise SystemExit(f"k = {k!r} is one of production's 50: refused")
            units.append({"uid": uid_of(m, k), "model": m, "k": k})
        offlist = True

    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    script_hashes = C.script_hashes()
    header = {
        "script": str(Path(__file__).resolve()),
        "scripts_sha256": script_hashes,
        "host": socket.gethostname(),
        "python": sys.version,
        "pid": os.getpid(),
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "parallel": PARALLEL,
        "budget_s": BUDGET_S,
        "units": [u["uid"] for u in units],
        **C.git_state(),
    }
    print("# d28a_prod_driver header " + json.dumps(header, default=str), flush=True)

    order, status, problems = [], {}, []
    pending = list(units)

    def record(uid, data):
        status[uid] = data["status"]
        order.append(uid)
        if data["status"] != "ok":
            problems.append(f"{uid}: {data['status']}: {data.get('error', '')}")
        if run is not None:
            run.record(uid, data)
            run.heartbeat(
                units_done=len(order),
                units_total=len(units),
                stage=f"cell {uid} {data['status']}",
            )
        else:
            with open(out_dir / "ledger.jsonl", "a") as handle:
                handle.write(
                    json.dumps({"unit": uid, "data": data}, default=repr) + "\n"
                )
        print(
            f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}] {uid}: "
            f"{data['status']} (wall {data.get('driver_wall_s', 0.0):.1f} s)",
            flush=True,
        )

    def start(unit):
        stem = unit["uid"].replace("|", "__")
        json_path = cells_dir / f"{stem}.json"
        argv = [
            str(PYTHON),
            "-B",
            str(HERE / "d28a_prod.py"),
            "--cell",
            unit["model"],
            repr(unit["k"]),
            "--out",
            str(json_path),
        ] + (["--offlist"] if offlist else [])
        control = control_of(unit)
        if control is not None:
            argv += ["--control", str(control)]
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        stdout = open(cells_dir / f"{stem}.out", "ab")
        stderr = open(cells_dir / f"{stem}.err", "ab")
        popen = subprocess.Popen(
            argv,
            cwd=str(WORKDIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            close_fds=True,
        )
        stdout.close()
        stderr.close()
        running[unit["uid"]] = {
            "unit": unit,
            "popen": popen,
            "t0": time.time(),
            "json": json_path,
        }
        print(f"# start {unit['uid']} pid {popen.pid}", flush=True)

    def finish_cell(uid, killed):
        entry = running.pop(uid)
        unit, popen = entry["unit"], entry["popen"]
        wall = time.time() - entry["t0"]
        if killed:
            try:
                os.killpg(popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = popen.wait()
            data = {
                "model": unit["model"],
                "k_inv_Mpc": unit["k"],
                "status": "not reached",
                "error": f"over the {BUDGET_S:.0f} s budget; killed after {wall:.0f} s",
            }
            digest = None
        else:
            rc = popen.returncode
            try:
                full = json.loads(entry["json"].read_text())
                data = summary_of(full)
                digest = C.sha256_of(entry["json"])
            except Exception as exc:  # noqa: BLE001
                data = {
                    "model": unit["model"],
                    "k_inv_Mpc": unit["k"],
                    "status": "raised",
                    "error": f"the worker exited {rc} without a readable record ({exc})",
                }
                digest = None
            if data.get("status") == "ok" and rc != 0:
                data["status"] = "raised"
                data["error"] = f"the worker wrote ok but exited {rc}"
        data.update(C.git_state())
        data["unit"] = uid
        data["cell_json"] = str(entry["json"])
        data["cell_json_sha256"] = digest
        data["scripts_sha256"] = script_hashes
        data["driver_wall_s"] = wall
        data["worker_exit_code"] = rc
        data["loadavg_at_end"] = list(os.getloadavg())
        data["ended"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        record(uid, data)

    try:
        while pending or running:
            for uid in list(running):
                entry = running[uid]
                if entry["popen"].poll() is not None:
                    finish_cell(uid, killed=False)
                elif time.time() - entry["t0"] > BUDGET_S:
                    finish_cell(uid, killed=True)
            while pending and len(running) < PARALLEL:
                start(pending.pop(0))
            if running:
                time.sleep(POLL_S)
    except BaseException:
        traceback.print_exc()
        for entry in running.values():
            try:
                os.killpg(entry["popen"].pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        if run is not None:
            run.finish("failed", exit_code=1)
        raise

    counts = {}
    for uid in order:
        counts[status[uid]] = counts.get(status[uid], 0) + 1
    if len(order) != len(units):
        problems.append(f"{len(order)} of {len(units)} cells recorded")
    summary = {
        "recorded": len(order),
        "planned": len(units),
        "counts": counts,
        "problems": problems,
        "order": order,
        "ended": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(
        f"\n== run ends: {len(order)} of {len(units)} cells recorded; {counts}; "
        f"problems {problems}",
        flush=True,
    )
    ok = not problems
    if run is not None:
        run.finish("done" if ok else "failed", exit_code=0 if ok else 2)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
