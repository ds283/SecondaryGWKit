"""
handover prompt 28a, Part B: the checks made before the launch (prompt 28a §2.5: prompt 28 §2.5's,
at every (b, N), and §2.4 item 3's control at `together` 980 and 1e8).

    python -B d28a_checks.py bn B N      # construction, stationary, completeness, determinism and
                                         # transparency at (b, N), at top 0, or top 1 if an exact
                                         # phase raises at top 0 (§2.2), with the failing sector
    python -B d28a_checks.py control B   # E' and R at together 980 and 1e8, N = 2.25 and 3.5, at
                                         # tops 2 and 0, against prompt 28's checkpoint

The successor of prompt 28's `d28_checks.py`, which it **imports** and whose check functions
(`construction`, `stationary`, `completeness`, `determinism`, `transparency`, and its adapter
`Cells`) it calls unchanged. Each runs inside `d28a_fixture_cell.setting(top, log)`: the top, prompt
28's T exit swap with `d28a_cells.FixtureExitTimes`, G's exit object answering depth 0, and the
recorder of every exact-phase solve by sector. Prompt 28 ran completeness, determinism and
transparency at its two end depths; prompt 28a §2.5 asks for §2.5's checks "at every (b, N)", so
all five run at every (b, N), which includes §2.3's completeness at N = 0.5 and 2.25.

**The top** (§2.2). At each (b, N) the five checks run at top 0. If one does not hold and an exact
phase raised in the course of them, they run again at top 1, and the solves that raised at top 0
are recorded with their sector (`Tk` or `Gk`) in `state/top_b<B>_N<N>.json`, which names the top
the run uses there. A check that does not hold with no exact phase raising is a failure, at
either top, and so is one at top 1.

**The control** (§2.4 item 3). At each b, E′ and R at together 980 and 1e8 at N = 2.25 and 3.5,
at top 2 and at top 0, each against prompt 28's checkpoint
(`docs/handover/t-stop-depth/out/run-fixture/checkpoint.jsonl`) in `total`, `total_abserr`,
`numeric_quad`, `WKB_Levin` and the Levin regions, bit for bit. The check holds when every top-2
cell is bit-identical. The top-0 cells are terms.md §B.3 item 1's second expectation: recorded,
and reported if they differ.

Each writes `state/check_<name>_b<B>_N<N>_top<T>_bypass.json` and `.txt` (or
`state/check_control_b<B>_bypass`, and `state/top_b<B>_N<N>_bypass.json`) while the fifth stand-in
is active (`d28a_fixture_cell.E_BYPASS`; the first run's files, without it, are kept),
and exits 0 when everything holds and 1 when not. No Ray, no datastore, no lock.
"""

import json
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_fixture_cell as F  # noqa: E402
import d28a_common as C  # noqa: E402

A = F.A
D = F.D
import d28_checks as K  # noqa: E402  (prompt 28's checks, a record)

STATE = HERE.parent / "state"
#: the checks with the fifth stand-in active are written beside the first run's, not over them
SUFFIX = "_bypass" if F.E_BYPASS else ""
SCRIPT_SHA256 = C.sha256_of(__file__)
P28_CHECKPOINT = (
    C.REPO
    / "docs"
    / "handover"
    / "t-stop-depth"
    / "out"
    / "run-fixture"
    / "checkpoint.jsonl"
)
CHECKS = ("construction", "stationary", "completeness", "determinism", "transparency")
KEYS = ("total", "total_abserr", "numeric_quad", "WKB_Levin")


def hashes():
    out = C.script_hashes()
    for name in (
        "d28a_fixture_cell.py",
        "d28a_checks.py",
        "d28a_fixture_driver.py",
        "d28a_fixture_launch.py",
    ):
        if (HERE / name).is_file():
            out[name] = C.sha256_of(HERE / name)
    out["r25_checks.py"] = C.sha256_of(K.r25_checks.__file__)
    out["b2_checks.py"] = C.sha256_of(K.b2_checks.__file__)
    return out


def write(stem, payload, lines):
    payload.update(
        {
            "scripts_sha256": hashes(),
            "d28a_checks_sha256": SCRIPT_SHA256,
            **C.git_state(),
        }
    )
    payload.update(F.bypass_record())
    C.write_json(STATE / f"{stem}{SUFFIX}.json", payload)
    (STATE / f"{stem}{SUFFIX}.txt").write_text("\n".join(lines) + "\n")


def run_check(name, b, N, top):
    lines, log = [], []

    def out(text):
        print(text, flush=True)
        lines.append(text)

    K.TIMINGS.clear()
    started = time.time()
    try:
        with F.setting(top, log):
            ok, payload = getattr(K, name)(out, b, N)
        error = None
    except Exception as exc:  # noqa: BLE001
        ok, payload = False, {}
        error = f"{type(exc).__name__}: {exc}"
        out(f"RAISED {error}")
        payload["traceback"] = traceback.format_exc()
    payload.update(
        {
            "check": name,
            "b_N": [b, N],
            "top_efolds": top,
            "ok": ok,
            "error": error,
            "timings": list(K.TIMINGS),
            "elapsed": time.time() - started,
            **F.sectors_of(log),
        }
    )
    out(
        f"== check {name} b={b:g} N={N:g} top {top}: {'HOLDS' if ok else 'FAILS'} "
        f"({payload['elapsed']:.1f} s; {len(log)} solves, failing sector "
        f"{payload['failing_sector']})"
    )
    write(f"check_{name}_b{b:g}_N{N:g}_top{top}", payload, lines)
    return ok, payload


def bn(b, N):
    attempts = []
    chosen = None
    for top in (0, 1):
        results = {name: run_check(name, b, N, top) for name in CHECKS}
        holds = all(ok for ok, _ in results.values())
        failed_solves = [
            e
            for _, p in results.values()
            for e in p["exact_phase_solves"]
            if e["status"] != "ok"
        ]
        attempts.append(
            {
                "top": top,
                "holds": {n: ok for n, (ok, _) in results.items()},
                "failed_solves": failed_solves,
                "failing_sectors": sorted({e["sector"] for e in failed_solves}),
            }
        )
        if holds:
            chosen = top
            break
        if top == 0 and failed_solves:
            print(
                f"== top 0 does not hold at b={b:g} N={N:g}, exact phase raised in sector(s) "
                f"{attempts[-1]['failing_sectors']}: trying top 1",
                flush=True,
            )
            continue
        break
    decision = {
        "b": b,
        "N": N,
        "top": chosen,
        "ok": chosen is not None,
        "attempts": attempts,
        "fallback_cause_sectors": (
            attempts[0]["failing_sectors"] if chosen == 1 else []
        ),
    }
    write(f"top_b{b:g}_N{N:g}", decision, [json.dumps(decision, default=repr)])
    print(
        f"== (b, N) = ({b:g}, {N:g}): top {chosen}"
        + (
            f" (fallback caused by {decision['fallback_cause_sectors']})"
            if chosen == 1
            else ""
        )
        + ("" if chosen is not None else " -- the checks do not hold"),
        flush=True,
    )
    return chosen is not None


def control(b):
    p28 = {}
    for line in P28_CHECKPOINT.read_text().splitlines():
        rec = json.loads(line)
        p28[rec["unit"]] = rec
    lines = []

    def out(text):
        print(text, flush=True)
        lines.append(text)

    started = time.time()
    rows, ok2, ok0 = [], True, True
    for top in (2, 0):
        log = []
        for N in (2.25, 3.5):
            cells = K.Cells(b, N)
            for x_resp in (980.0, 1.0e8):
                for obj in ("Ep", "R"):
                    unit = f"b={b:g}|N={N:g}|{obj}|together|{x_resp:g}"
                    ref = p28[unit]["data"]
                    n0 = len(log)
                    with F.setting(top, log):
                        rec = cells.run_cell("together", x_resp, obj)
                    same = {
                        k: rec.get(k) is not None
                        and K._hex(rec[k]) == K._hex(ref.get(k))
                        for k in KEYS
                    }
                    same["Levin_regions"] = rec.get("Levin_regions") == ref.get(
                        "Levin_regions"
                    )
                    good = all(same.values())
                    if top == 2:
                        ok2 = ok2 and good
                    else:
                        ok0 = ok0 and good
                    rows.append(
                        {
                            "top": top,
                            "unit": unit,
                            "same": same,
                            "ours": {k: rec.get(k) for k in KEYS + ("Levin_regions",)},
                            "p28": {k: ref.get(k) for k in KEYS + ("Levin_regions",)},
                            "p28_git_head": p28[unit].get("git_head"),
                            "solves": log[n0:],
                        }
                    )
                    out(
                        f"top {top} {unit:32s} "
                        + " ".join(
                            f"{k}={'=' if same[k] else 'DIFFER'}"
                            for k in KEYS + ("Levin_regions",)
                        )
                        + f"  total ours {K._hex(rec['total'])} p28 {K._hex(ref['total'])}"
                    )
    payload = {
        "check": "control",
        "b": b,
        "ok": ok2,
        "top2_all_bit_identical": ok2,
        "top0_all_bit_identical": ok0,
        "rows": rows,
        "timings": list(K.TIMINGS),
        "elapsed": time.time() - started,
        "p28_checkpoint": str(P28_CHECKPOINT),
        "p28_checkpoint_sha256": C.sha256_of(P28_CHECKPOINT),
    }
    out(
        f"== check control b={b:g}: top 2 {'bit-identical' if ok2 else 'DIFFERS'}, "
        f"top 0 {'bit-identical' if ok0 else 'DIFFERS'} ({payload['elapsed']:.1f} s)"
    )
    write(f"check_control_b{b:g}", payload, lines)
    return ok2


def main():
    warnings.simplefilter("ignore")
    STATE.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    b = float(sys.argv[2])
    if b not in A.BS:
        raise SystemExit(f"b = {b} is not on the ladder")
    if what == "bn":
        N = float(sys.argv[3])
        if N not in A.DEPTHS:
            raise SystemExit(f"N = {N} is not on the ladder")
        ok = bn(b, N)
    elif what == "control":
        ok = control(b)
    else:
        raise SystemExit(f"unknown check {what!r}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
