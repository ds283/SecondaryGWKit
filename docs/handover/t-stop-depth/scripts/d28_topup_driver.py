"""
handover prompt 28, Part B: the top-up run (campaign handover, prompt 28, slug
depth-fixture-topup). A copy of `d28_fixture_driver.py` (which is not edited, so that it stays
byte-identical to what ran `handover-28-depth-fixture-20261219T083139`), changed only so that the
registered run takes an explicit list of cells (`--cells B:N:SHAPE:X_RESP:OBJECT,...`) in place of
the whole plan.

Why: in that run ten cells (b=0, N=3, `together`) were `not reached`. The laptop slept, in
clamshell sleep on battery, from 2026-12-19 09:57:43 to about 15:30, and the cells were frozen
while their wall-clock budget ran. The user chose to re-run exactly those ten as a registered
top-up run. Each listed cell must be in `d28_fixture_driver.plan()`, the original run's plan. The
cell script is `d28_cells.py`, unchanged.

Usage: python -B d28_topup_driver.py --run-dir RUN_DIR --cells LIST   (the registered run)
       python -B d28_topup_driver.py --plan-only --cells LIST         (checks the list)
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

import d28_common as C  # noqa: E402

REPO = C.REPO
WORKDIR = HERE.parent
PYTHON = Path(sys.executable)
PARALLEL = 2
BUDGET_S = 1.0 * 3600.0
POLL_S = 2.0
MODELS = ("LambdaCDM", "QCD")


DEPENDS = (
    HERE / "d28_common.py",
    HERE / "d28_cells.py",
    HERE / "d28_fixture_driver.py",
    HERE / "d28_topup_driver.py",
    REPO / "docs" / "handover" / "residue-25" / "scripts" / "r25_cells.py",
    REPO / "docs" / "handover" / "b2" / "scripts" / "b2_cells.py",
    REPO / "docs" / "handover" / "realistic_large_x.py",
)
STATE = WORKDIR / "state"
BS = (0.0, 0.2)
DEPTHS = (2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)


def depend_hashes():
    return {str(p.relative_to(REPO)): C.sha256_of(p) for p in DEPENDS}


def uid_of(b, N, obj, shape, x_resp) -> str:
    return f"b={b:g}|N={N:g}|{obj}|{shape}|{x_resp:g}"


def reach_of(b, N):
    path = STATE / f"check_construction_b{b:g}_N{N:g}.json"
    data = json.loads(path.read_text())
    if not data["ok"]:
        raise SystemExit(f"{path.name} does not hold")
    return {s: tuple(float(x) for x in r) for s, r in data["reachable"].items()}


def plan():
    sys.path.insert(0, str(HERE))
    import d28_cells as D

    assert D.BS == BS and D.DEPTHS == DEPTHS
    units = []
    for b in BS:
        for N in DEPTHS:
            reach = reach_of(b, N)
            for shape_name, rungs in D.LADDER.items():
                for x_resp in rungs:
                    if x_resp not in reach.get(shape_name, ()):
                        units.append(
                            {
                                "uid": uid_of(b, N, "*", shape_name, x_resp),
                                "b": b,
                                "N": N,
                                "shape": shape_name,
                                "x_resp": x_resp,
                                "object": "*",
                                "not_reachable": True,
                            }
                        )
                        continue
                    for obj in D.objects_at(b, N, shape_name, x_resp, reach):
                        units.append(
                            {
                                "uid": uid_of(b, N, obj, shape_name, x_resp),
                                "b": b,
                                "N": N,
                                "shape": shape_name,
                                "x_resp": x_resp,
                                "object": obj,
                                "not_reachable": False,
                            }
                        )
    return units


def topup_units(text):
    """The explicit cells, each required to be one of the original run's planned units."""
    planned = {u["uid"]: u for u in plan()}
    units = []
    for item in text.split(","):
        b, N, shape_name, x_resp, obj = item.split(":")
        uid = uid_of(float(b), float(N), obj, shape_name, float(x_resp))
        if uid not in planned or planned[uid]["not_reachable"]:
            raise SystemExit(f"{uid} is not a planned cell of the original run")
        units.append(planned[uid])
    if len({u["uid"] for u in units}) != len(units):
        raise SystemExit("a cell is listed twice")
    return units


def summary_of(data):
    return {k: v for k, v in data.items() if k not in ("groups", "traceback")}


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir")
    group.add_argument("--out-dir")
    group.add_argument("--plan-only", action="store_true")
    parser.add_argument("--offladder", default=None)
    parser.add_argument("--cells", required=True)
    args = parser.parse_args()

    if args.plan_only:
        units = topup_units(args.cells)
        counts = {}
        for u in units:
            key = f"b={u['b']:g}"
            counts[key] = counts.get(key, 0) + (0 if u["not_reachable"] else 1)
        print(
            f"{len(units)} units, {sum(not u['not_reachable'] for u in units)} cells to run, "
            f"{sum(u['not_reachable'] for u in units)} not reachable; per b {counts}"
        )
        return

    run = None
    running = {}
    if args.run_dir is not None:
        if args.offladder:
            raise SystemExit("--offladder is for tests only")
        units = topup_units(args.cells)
        import runregistrykit

        run = runregistrykit.Run(args.run_dir)
        out_dir = Path(run.path).resolve()
        offladder = False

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
        if not args.offladder:
            raise SystemExit("--out-dir needs --offladder B:N:SHAPE:X:OBJ[,...]")
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        units = []
        for item in args.offladder.split(","):
            b, N, shape_name, x_resp, obj = item.split(":")
            b, N, x_resp = float(b), float(N), float(x_resp)
            units.append(
                {
                    "uid": uid_of(b, N, obj, shape_name, x_resp),
                    "b": b,
                    "N": N,
                    "shape": shape_name,
                    "x_resp": x_resp,
                    "object": obj,
                    "not_reachable": False,
                }
            )
        offladder = True

    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    script_hashes = depend_hashes()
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
    print("# d28_topup_driver header " + json.dumps(header, default=str), flush=True)

    order, status, problems = [], {}, []
    pending = list(units)

    def record(uid, data):
        status[uid] = data["status"]
        order.append(uid)
        if data["status"] not in ("ok", "not reachable"):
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
        stem = unit["uid"].replace("|", "__").replace("=", "")
        json_path = cells_dir / f"{stem}.json"
        argv = [
            str(PYTHON),
            "-B",
            str(HERE / "d28_cells.py"),
            "--cell",
            repr(unit["b"]),
            repr(unit["N"]),
            unit["shape"],
            repr(unit["x_resp"]),
            unit["object"],
            "--out",
            str(json_path),
        ] + (["--offladder"] if offladder else [])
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
                "b": unit["b"],
                "N": unit["N"],
                "object": unit["object"],
                "shape": unit["shape"],
                "x_resp": unit["x_resp"],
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
                    "b": unit["b"],
                    "N": unit["N"],
                    "object": unit["object"],
                    "shape": unit["shape"],
                    "x_resp": unit["x_resp"],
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
                unit = pending.pop(0)
                if unit["not_reachable"]:
                    data = {
                        "b": unit["b"],
                        "N": unit["N"],
                        "object": "*",
                        "shape": unit["shape"],
                        "x_resp": unit["x_resp"],
                        "status": "not reachable",
                        "error": "construction check: the fixture's Liouville-Green region "
                        "does not reach z_resp",
                        "driver_wall_s": 0.0,
                    }
                    data.update(C.git_state())
                    data["scripts_sha256"] = script_hashes
                    record(unit["uid"], data)
                    continue
                start(unit)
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
