"""
handover prompt 28a, Part B (§2): the cell script the registered run `place-fixture` and the §2.5
checks run. It is `d28a_cells.py` (imported unchanged, SHA-256 c081a642..., the script
`state/terms.md` names) with one field added, at the user's request of 2026-12-21 ("Yes, launch
Part B as built and record the failing sector"):

* **The exact phase's solves, by sector.** While a cell runs, `exact_phase.build_exact_phase`
  (which `cached_exact_phase` calls for every solve, T's and G's alike) is wrapped by a recorder
  that passes every argument through unchanged and returns the phase unchanged, or re-raises the
  exception unchanged. Each call is recorded in the cell's `exact_phase_solves`: the sector (`Tk`
  or `Gk`), the top it was solved at, k, and `ok` with K's accepted steps, or the exception's type,
  message, `reason` and notes. `failing_sector` is the sector of the first solve that raised (None
  if none did), and `failing_sectors` every sector that did. This is how a refusal at a raised top
  is attributed to T's solve or to G's, so that a limit G causes is not read as a depth T cannot
  reach.

* **The fifth stand-in: E built below the turning point** (approved by the user on 2026-12-21:
  "Run all 18 with the E bypass and every check. That's (B')."). While a cell or check runs,
  `test_quadsource_integral.exact_Tk_inputs` is replaced (`E_BYPASS = True`) by a function
  returning two sentinels that record and refuse any read. Its output goes only to the exact
  case's `Tk_builder` (`lambda model, k, Tn, Tw: exact_functions[float(k)]`,
  `test_quadsource_integral.py:413`), which ignores it; the real function evaluates the Bessel
  modulus at z_init, which refuses below the turning point x = sqrt(nu^2 - 1/4). At N = 2.25, both
  b, E with the sentinels equalled E with the real inputs in every recorded value (the class name
  of the unused rows object aside), and no sentinel was read. Each record carries
  `e_bypass_active` and `e_bypass_sentinel_reads` (a read raises, and the cell is `raised`).

`setting(top, log)` gives the same in-process set-up (the top, prompt 28's T exit swap with
`d28a_cells.FixtureExitTimes`, G's exit object answering depth 0, the recorder) for the checks in
`d28a_checks.py`, which call prompt 28's check functions through it.

Usage:

    python -B d28a_fixture_cell.py --cell B N SHAPE X_RESP OBJECT --out PATH.json --top T
                                   [--offladder]

writes one cell's record and exits 0; `not reachable` as prompt 28's; any other raise writes
`raised` (with the solves recorded) and exits 3. No Ray, no datastore, no lock. This prompt
changes no repository file.
"""

import argparse
import contextlib
import os
import socket
import sys
import time
import traceback
import warnings
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_cells as A  # noqa: E402  (this prompt's Part B cell, unchanged)
import d28a_common as C  # noqa: E402

D = A.D  # prompt 28's d28_cells, a record
gs = A.gs

from ComputeTargets import exact_phase as XP  # noqa: E402
from ComputeTargets.tests import test_quadsource_integral as TQ  # noqa: E402

SCRIPT = Path(__file__).resolve()
SCRIPT_SHA256 = C.sha256_of(SCRIPT)
D28A_CELLS_SHA256 = C.sha256_of(HERE / "d28a_cells.py")


#: the fifth stand-in (module docstring)
E_BYPASS = True
#: every read of a sentinel, in this process
SENTINEL_READS = []


class Sentinel:
    """Stands where `exact_Tk_inputs`' unused output stood; records and refuses any read."""

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr):
        SENTINEL_READS.append([self._name, attr])
        raise AttributeError(f"sentinel {self._name}.{attr} was read")

    def __bool__(self):
        SENTINEL_READS.append([self._name, "__bool__"])
        raise RuntimeError(f"sentinel {self._name} was tested")


def bypass_inputs(fixture):
    """`exact_Tk_inputs`' replacement: two sentinels, nothing evaluated."""
    k = float(fixture.k)
    return (Sentinel(f"Tk_numeric k={k!r}"), Sentinel(f"Tk_WKB k={k!r}"))


def bypass_record():
    return {
        "e_bypass_active": E_BYPASS,
        "e_bypass_sentinel_reads": list(SENTINEL_READS),
    }


def recorder(real, log):
    """`build_exact_phase`, its calls recorded in `log`; arguments and results unchanged."""

    def build(*args, **kwargs):
        sector = args[2] if len(args) > 2 else kwargs.get("sector")
        k_exit = args[1] if len(args) > 1 else kwargs.get("k_exit")
        entry = {"sector": sector, "top": XP.TOP_EFOLDS}
        try:
            entry["k"] = float(k_exit.k.k)
        except Exception:  # noqa: BLE001
            entry["k"] = None
        t0 = time.perf_counter()
        try:
            phase = real(*args, **kwargs)
        except BaseException as exc:
            entry.update(
                {
                    "status": type(exc).__name__,
                    "error": str(exc),
                    "reason": getattr(exc, "reason", None),
                    "notes": list(getattr(exc, "__notes__", [])),
                    "wall": time.perf_counter() - t0,
                }
            )
            log.append(entry)
            raise
        entry.update(
            {
                "status": "ok",
                "passed": bool(getattr(phase, "passed", True)),
                "K_steps": int(phase.diagnostics.get("K_steps", -1)),
                "settings_top": phase.settings.get("top_efolds"),
                "wall": time.perf_counter() - t0,
            }
        )
        log.append(entry)
        return phase

    return build


def sectors_of(log):
    failed = [e for e in log if e["status"] != "ok"]
    return {
        "exact_phase_solves": list(log),
        "failing_sector": failed[0]["sector"] if failed else None,
        "failing_sectors": sorted({e["sector"] for e in failed}),
    }


@contextlib.contextmanager
def setting(top, log, gk_log=None):
    """The cell's in-process set-up, for the checks (`d28a_cells.run` plus the recorder)."""
    gk_log = [] if gk_log is None else gk_log
    with contextlib.ExitStack() as stack:
        stack.enter_context(C.top_efolds(top))
        stack.enter_context(mock.patch.object(D, "ExitSwap", A.Swap28a))
        if A.GK_ANSWERS:
            stack.enter_context(
                mock.patch.object(gs, "Exit", A.gk_exit_factory(gs.Exit, gk_log))
            )
        stack.enter_context(
            mock.patch.object(
                XP, "build_exact_phase", recorder(XP.build_exact_phase, log)
            )
        )
        if E_BYPASS:
            stack.enter_context(mock.patch.object(TQ, "exact_Tk_inputs", bypass_inputs))
        yield


def run(b, N, shape_name, x_resp, obj, top, log):
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                XP, "build_exact_phase", recorder(XP.build_exact_phase, log)
            )
        )
        if E_BYPASS:
            stack.enter_context(mock.patch.object(TQ, "exact_Tk_inputs", bypass_inputs))
        return A.run(b, N, shape_name, x_resp, obj, top)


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
    parser.add_argument("--top", type=int, required=True)
    args = parser.parse_args()
    b, N = float(args.cell[0]), float(args.cell[1])
    shape_name, x_resp, obj = args.cell[2], float(args.cell[3]), args.cell[4]
    if args.offladder and x_resp in D.LADDER.get(shape_name, ()):
        raise SystemExit(f"{shape_name} {x_resp:g} is a rung of the ladder: refused")
    warnings.simplefilter("ignore")
    started = time.time()
    log = []
    base = {
        "b": b,
        "N": N,
        "object": obj,
        "shape": shape_name,
        "x_resp": x_resp,
        "top_efolds": args.top,
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    try:
        record = run(b, N, shape_name, x_resp, obj, args.top, log)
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
    record.update(sectors_of(log))
    record.update(bypass_record())
    record["top_efolds"] = args.top
    record["d28a_fixture_cell_sha256"] = SCRIPT_SHA256
    record["d28a_cells_sha256"] = D28A_CELLS_SHA256
    record["d28_sha256"] = A.D28_HASHES
    record["offladder"] = bool(args.offladder)
    record["cell_wall"] = time.time() - started
    C.write_json(args.out, record)
    print(
        f"{record['status']}: b={b:g} N={N:g} top={args.top} {shape_name} {x_resp:g} {obj} "
        f"({record['cell_wall']:.1f} s; solves {len(log)}, failing sector "
        f"{record['failing_sector']})"
        + (f" {record.get('error')}" if record["status"] != "ok" else ""),
        flush=True,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
