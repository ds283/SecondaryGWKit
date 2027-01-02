"""
handover prompt 29a: launch one registered run, detached, and exit. The manifest is written first; the driver (run29a_driver.py)
runs under `nohup sh -c '<driver>; exit $?'` in a session of its own, so that `sh` reaps it.

    ./venv/bin/python -B var/handover-29a/scripts/run29a_launch.py STAGE --workers N --estimate TEXT [--resume RUN_ID] [--list FILE]

Stages: stationary-count (Part B), t-depth (Part A), stationary-refs (Part C: its units from --list, written by c29a_list.py).
"""

import argparse
import json
import os
import shlex
import subprocess
import sys

import h29a_common as H
import numpy as np
import runregistrykit

PY = str(H.REPO / "venv/bin/python")
S = lambda n: str(H.HERE / n)
COMMON = " Mac Studio, main checkout, Ray-free, no datastore, no lock; each unit a child process with one thread."


def count_units(root):
    """LambdaCDM first; the QCD cosmologies' slowest k (28a: the largest) spread by order of index."""
    for m in H.MODELS:
        for i in range(50):
            out = f"{root}/cells/{m}__{i:02d}.npz"
            yield dict(uid=f"{m}|{i:02d}", argv=[PY, "-B", S("b29a_k.py"), "--model", m, "--k-index", str(i), "--out", out], outputs=[out], budget_s=3600)


def depth_units(root):
    import p2_backgrounds as p2

    ks = [float(k) for k in p2.K_INV_MPC]
    for m in H.MODELS:
        for i in (0, 12, 25, 37, 49) if m == "LambdaCDM" else reversed(range(50)):
            out = f"{root}/cells/{m}__{ks[i]:.6e}.json"
            yield dict(uid=f"{m}|{ks[i]:.6e}", argv=[PY, "-B", S("a29a_cell.py"), "--model", m, "--k", repr(ks[i]), "--out", out],
                       outputs=[out, out[:-5] + ".rows.npz"], budget_s=3 * 3600)  # fmt: skip


STAGES = {
    "stationary-count": dict(units=count_units, scripts=["b29a_k.py", "h29a_common.py", "run29a_driver.py"], unit="cells (cosmology, k)",
        purpose="handover prompt 29a, Part B, first stage: for LambdaCDM, QCD_Cosmology and QCD_Consistent at production's 50 k, the exact phase rates of T (top 1) and G (top -1) on a grid 16 times finer than the source grid, T's stops and switch nodes, and G's row type and crossover at every consumed response as production's classifier gives it today. The count over the triangles (b29a_count.py) reads these."),
    "t-depth": dict(units=depth_units, scripts=["a29a_cell.py", "h29a_common.py", "run29a_driver.py"], unit="cells (cosmology, k)",
        purpose="handover prompt 29a, Part A: T's hand-over depth on QCD_Consistent and QCD_Cosmology at production's 50 k, and five LambdaCDM controls: prompt 28a's d28a_prod.run_cell unedited (its points, tops, tolerances, readings (a), (b), (c) and their split), with 26 further depths round N = 1.5 on the QCD cosmologies, the rows behind each worst error kept, and, on QCD_Cosmology, (a) and (b) read again with the numerical splines cut at the declared points."),
    "stationary-refs": dict(units=None, scripts=None, unit="units",
        purpose="handover prompt 29a, Part C: the declared errors of the sampled Levin calls against references (tools/filon_reference.py by two rules at two resolutions, and a direct rule on the stretch round the point), with the whole rows at the new and at today's places."),
    "stationary-refs-test": dict(units=None, scripts=None, unit="units",
        purpose="handover prompt 29a, Part C's script tested and timed OFF the lists: wavenumbers that are not production's, no sampled call. For the projection of stationary-refs."),
}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--estimate", required=True)
    ap.add_argument("--resume")
    ap.add_argument("--list")
    a = ap.parse_args()
    s = STAGES[a.stage]
    if a.stage != "stationary-count" and not (H.WORK / "state/terms.md").is_file():
        raise SystemExit("not launched: state/terms.md is missing")
    g = H.git_state()
    if g["git_sha"] != H.SHA_DISPATCH or g["git_status"]:
        raise SystemExit(f"not launched: the checkout is not at the dispatch SHA and clean: {g}")
    given = json.loads(open(a.list).read()) if a.list else None
    n = len(given["units"]) if given else len(list(s["units"]("x")))
    args = ["--workers", str(a.workers)] + (["--from", str(H.REPO / "var/runs" / a.resume)] if a.resume else [])
    run = runregistrykit.begin(
        campaign="handover", prompt="29a", slug=a.stage, purpose=s["purpose"] + COMMON + " " + a.estimate,
        argv=[PY, "-B", S("run29a_driver.py"), "--run-dir", "<run dir>", *args], cwd=str(H.WORK), script=S("run29a_driver.py"),
        unit=s["unit"], expected_units=n, checkpoint=True, results=None, scope=f"{n} units, {a.workers} at once; the units are units.json in the run directory",
        heartbeat_means="Refreshed every 60 s by a thread of the driver while its process lives; units_done moves at each unit's record.",
    )  # fmt: skip
    root = str(run.path)
    os.makedirs(f"{root}/cells", exist_ok=True)
    if given:
        units = json.loads(json.dumps(given["units"]).replace("{RUN}", root))
        scripts = given["scripts"]
    else:
        units, scripts = list(s["units"](root)), s["scripts"]
    with open(f"{root}/units.json", "w") as f:
        json.dump(dict(units=units, scripts={n: H.sha(H.HERE / n) for n in scripts}), f, indent=1)
    env = dict(os.environ, PYTHONPATH=str(H.REPO), PYTHONDONTWRITEBYTECODE="1")
    command = " ".join(shlex.quote(x) for x in ["nice", PY, "-B", S("run29a_driver.py"), "--run-dir", root, *args]) + "; exit $?"
    with open(run.stdout_path, "ab") as so, open(run.stderr_path, "ab") as se:
        p = subprocess.Popen(["nohup", "sh", "-c", command], cwd=str(H.WORK), env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se, start_new_session=True)
    run.heartbeat(pid=p.pid, stage="launched")
    print(f"run id {run.id}\nrun dir {root}\nsh pid {p.pid} (the driver replaces it with its own)\n{n} units, {a.workers} at once")


if __name__ == "__main__":
    main()
    sys.exit(0)
