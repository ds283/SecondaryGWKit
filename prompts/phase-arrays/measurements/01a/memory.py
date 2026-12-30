"""How much memory do the shared values take, and is it given back? Runs stored rows one after another in this process,
as a Ray worker would, and compares each with the store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/phase-arrays/measurements/01a/memory.py MODE STORE K,Q,R,Z ...

MODE: memory   resident memory before, at its highest during (sampled every 20 ms) and after each row
      kept     how many answers each quantity's memory held when its row ended, against the limit. Holds the memories
               until then, so it says nothing about resident memory
The rows are matched to the nearest stored value, as docs/one-loop-planning/levin-profile/profile_levin.py does.
"""

import json
import sys
import threading
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, "docs/one-loop-planning/levin-profile")
from profile_levin import load

import ComputeTargets.phase_groups as PG

mode, store = sys.argv[1], Path(sys.argv[2])
rows = [[float(v) for v in a.split(",")] for a in sys.argv[3:]]
H = load("harness26")
R = load("replay26", [('["QCD_Cosmology"]', '["QCD_Consistent"]')])
R.BUILD_PAYLOAD = R._load_main_payload_builder()
import ray
import psutil  # Ray's own copy, found once ray is imported

PROCESS = psutil.Process()
MB = 2**20
rss = lambda: PROCESS.memory_info().rss / MB
near = lambda array, v, f: min((f(a) for a in array), key=lambda a: abs(a / v - 1))


class Peak(threading.Thread):
    """The highest resident memory while it runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.high, self.done = rss(), threading.Event()

    def run(self):
        while not self.done.wait(0.02):
            self.high = max(self.high, rss())

    def stop(self):
        self.done.set()
        self.join()
        return max(self.high, rss())


def same_columns(stored, result):
    """The columns R.compare only reports, and the counts: what differs, by name."""
    out = [k for k, v in R.compare(stored, result)["reported"].items() if v[2] is False]
    a, b = (m["WKB_Levin"]["subintervals"] for m in (stored.metadata, result["metadata"]))  # fmt: skip
    for x, y in zip(a, b):
        for g, h in zip(x["groups"], y["groups"]):
            out += [f"{g['label']} {k}" for k in g if k != "elapsed" and json.dumps(g[k]) != json.dumps(h[k])]  # fmt: skip
    return out


memories = []
real = getattr(
    PG, "_remembered", None
)  # the code before 01a has none, and runs in mode memory


def watched(f):
    memory = real(f)
    inside = dict(zip(memory.__code__.co_freevars, (c.cell_contents for c in memory.__closure__)))  # fmt: skip
    memories.append((inside["at_grid"], inside["at_point"]))
    return memory


with H.standin_ray() as cluster:
    pool, _ = H.open_readonly_pool(store, cluster)
    ctx = R.build_context(pool, print)
    for want in rows:
        key = [near(ctx[n], v, lambda a: a.k.k_inv_Mpc) for n, v in zip(("response_k", "source_k", "source_k"), want)]  # fmt: skip
        key.append(near(ctx["z_response_sample"], want[3], lambda a: a.z))
        row = R.rebuild(ctx, pool, tuple(key))
        name = " ".join(f"{v:g}" for v in want)
        with mock.patch.object(PG, "_remembered", watched if mode == "kept" else real, create=True):  # fmt: skip
            before, peak = rss(), Peak()
            peak.start()
            t = time.perf_counter()
            row["work"].compute(row["payload"])
            result = ray.get(row["work"]._compute_ref)
            t = time.perf_counter() - t
            high = peak.stop()
        same = R.compare(row["stored"], result)
        differ = [m[0] for m in same["mismatches"]] + same_columns(row["stored"], result)  # fmt: skip
        solves = sum(g["evaluations"] for s in result["metadata"]["WKB_Levin"]["subintervals"] for g in s["groups"])  # fmt: skip
        del result, same
        row = None
        line = f"{name}: {t:.1f} s, {solves} solver evaluations, {len(differ)} differences from the store {differ or ''}"  # fmt: skip
        if mode == "memory":
            line += f"; resident before {before:.0f} MB, highest +{high - before:.0f}, after {rss() - before:+.0f}"  # fmt: skip
        else:
            info = [g.cache_info() for g, _ in memories]
            most = max(i.currsize for i in info)
            points = max(p.cache_info().currsize for _, p in memories)
            line += f"; most kept of one quantity: {most} grids, {most / solves:.1f} a solver evaluation, and {points} single points; dropped: {sum(i.misses - i.currsize for i in info)}; answers kept in all: {sum(i.currsize for i in info)}"  # fmt: skip
            memories.clear()
        print(line, flush=True)
