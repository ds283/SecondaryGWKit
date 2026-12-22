"""
handover prompt 28a, Part B (§2): one cell of D against depth on prompt 25's realistic fixture,
with T's hand-over depth N, the background's b, and the exact phase's domain top TOP_EFOLDS set by
the harness.

**The successor of prompt 28's `d28_cells.py`**, which it **imports** and runs unchanged (a
record, SHA-256 e446ec35..., checked at import by `d28a_common.check_d28_records`): its seeding
of the depth, its b, its exit swap, its objects, terms and hybrids (prompt 25's, through
`r25_cells`), its references and its record. What is new here, all in this process only:

* **The top** (prompt 28a §0.2, stand-in 2): `exact_phase.TOP_EFOLDS` = `--top` (default 0, §2.2)
  for the whole cell, by `d28a_common.top_efolds`. It is one module constant, read by both
  sectors' solves.
* **The exit-time objects answer the depths the stand-in does not store** (§0.2, stand-ins 1 and
  4 as the fixture needs them). The fixture's `tk_exact_phase_standin.Exit` stores whole depths
  1-6 from its closed form, k (1+z)/H = e^n with H = H0 (1+z)^p. While the cell runs, prompt 28's
  swap of T's `Exit` (`d28_cells.ExitSwap`, z_exit_subh_e3 = max(z_e3, z_init)) is given an
  object that also answers `z_exit_subh_e{n}` for any other n by the same closed form
  (`FixtureExitTimes`); the depth 0 it gives is the stand-in's own z_exit formula.
  `TOP_EFOLDS` is one constant read by both sectors' solves, so at top 0 G's solve reads
  `z_exit_subh_e0` from G's exit object too (`gk_exact_phase_standin.Exit`), which the stand-in
  does not store: without an answer the cell raises AttributeError. `GK_ANSWERS = True` gives G's
  exit object the same answer, by the same closed form (stand-in 1 applied to the second exit
  object the shared constant reaches; the log's deviation). It is recorded in each cell. At
  N = 2.25, together 300, b = 0, the cell at top 0 with it equals the top-2 cell in every value
  (tested off the ladder).

Usage:

    python -B d28a_cells.py --cell B N SHAPE X_RESP OBJECT --out PATH.json [--offladder] [--top T]

writes one cell's record and exits 0; `not reachable` as prompt 28's; any other raise writes
`raised` and exits 3. No Ray runtime, no datastore, no lock. No repository file is modified.
"""

import argparse
import os
import socket
import sys
import time
import traceback
import warnings
from math import exp
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_common as C  # noqa: E402

D28_HASHES = C.check_d28_records()
sys.path.insert(0, str(C.D28_SCRIPTS))

import d28_cells as D  # noqa: E402  (prompt 28's cell, a record)

from ComputeTargets.tests import gk_exact_phase_standin as gs  # noqa: E402

SCRIPT = Path(__file__).resolve()
SCRIPT_SHA256 = C.sha256_of(SCRIPT)

#: prompt 28a §2.2
DEPTHS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.5)
BS = (0.0, 0.2)
TOP_DEFAULT = 0
#: whether G's exit object answers the depths it does not store (see the module docstring)
GK_ANSWERS = True


class FixtureExitTimes:
    """
    The fixture's exit object, forwarding every attribute, answering `z_exit_subh_e{n}` for a
    depth it does not store by its own closed form: (1+z)^m = k/(H0 e^n), m = p - 1.
    """

    def __init__(self, real, model):
        self._real = real
        self._H0 = float(model.H0)
        self._m = float(model.m)
        self.computed = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return getattr(self._real, name)
        except AttributeError:
            if not name.startswith(C.SUBH):
                raise
        n = float(name[len(C.SUBH) :])
        s = (float(self._real.k.k) / (self._H0 * exp(n))) ** (1.0 / self._m)
        self.computed[name] = s - 1.0
        return s - 1.0


class Swap28a(D.ExitSwap):
    """Prompt 28's swap, its real Exit wrapped first in FixtureExitTimes."""

    def make(self, model, k=None, store_id=1):
        real = FixtureExitTimes(self._real(model, k=k, store_id=store_id), model)
        z_init = self.z_init_of[float(real.k.k)]
        ex = D.ExitAtStop(real, z_init)
        self.used.append(
            {
                "k": float(real.k.k),
                "z_init": z_init,
                "z_e3": float(real.z_exit_subh_e3),
                "z_exit_subh_e3": ex.z_exit_subh_e3,
                "changed": ex.z_exit_subh_e3 != float(real.z_exit_subh_e3),
                "computed": real.computed,
            }
        )
        return ex


def gk_exit_factory(real_cls, log):
    def make(model, k=None, store_id=1):
        ex = FixtureExitTimes(real_cls(model, k=k, store_id=store_id), model)
        log.append(ex.computed)
        return ex

    return make


def run(b, N, shape_name, x_resp, obj, top):
    gk_log = []
    with C.top_efolds(top), mock.patch.object(D, "ExitSwap", Swap28a):
        if GK_ANSWERS:
            with mock.patch.object(gs, "Exit", gk_exit_factory(gs.Exit, gk_log)):
                record = D.run_cell(b, N, shape_name, x_resp, obj)
        else:
            record = D.run_cell(b, N, shape_name, x_resp, obj)
    record["top_efolds"] = top
    record["gk_answers"] = GK_ANSWERS
    record["gk_computed"] = gk_log
    return record


def is_ladder_cell(b, N, shape, x_resp) -> bool:
    return b in BS and N in DEPTHS and x_resp in D.LADDER.get(shape, ())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell",
        nargs=5,
        metavar=("B", "N", "SHAPE", "X_RESP", "OBJECT"),
        required=True,
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--offladder", action="store_true")
    parser.add_argument("--top", type=int, default=TOP_DEFAULT)
    args = parser.parse_args()
    b, N = float(args.cell[0]), float(args.cell[1])
    shape_name, x_resp, obj = args.cell[2], float(args.cell[3]), args.cell[4]
    if args.offladder and x_resp in D.LADDER.get(shape_name, ()):
        raise SystemExit(f"{shape_name} {x_resp:g} is a rung of the ladder: refused")
    warnings.simplefilter("ignore")
    started = time.time()
    base = {
        "b": b,
        "N": N,
        "object": obj,
        "shape": shape_name,
        "x_resp": x_resp,
        "top_efolds": args.top,
        "d28a_cells_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "offladder": bool(args.offladder),
    }
    try:
        record = run(b, N, shape_name, x_resp, obj, args.top)
        code = 0
    except AssertionError as exc:
        tb = traceback.format_exc()
        last = traceback.extract_tb(exc.__traceback__)[-1]
        if (
            last.filename.endswith("test_quadsource_integral.py")
            and last.name == "__init__"
            and "z_WKB" in (last.line or "")
        ):
            record = dict(
                base, status="not reachable", error=repr(exc.args), traceback=tb
            )
            code = 0
        else:
            record = dict(
                base, status="raised", error=f"AssertionError: {exc}", traceback=tb
            )
            code = 3
    except Exception as exc:  # noqa: BLE001
        record = dict(
            base,
            status="raised",
            error=f"{type(exc).__name__}: {exc}",
            notes=list(getattr(exc, "__notes__", [])),
            traceback=traceback.format_exc(),
        )
        code = 3
    record["d28a_cells_sha256"] = SCRIPT_SHA256
    record["d28_sha256"] = D28_HASHES
    record["offladder"] = bool(args.offladder)
    record["cell_wall"] = time.time() - started
    C.write_json(args.out, record)
    print(
        f"{record['status']}: b={b:g} N={N:g} top={args.top} {shape_name} {x_resp:g} {obj} "
        f"({record['cell_wall']:.1f} s)"
        + (f" {record.get('error')}" if record["status"] != "ok" else ""),
        flush=True,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
