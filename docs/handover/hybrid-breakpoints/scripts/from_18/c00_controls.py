"""
Prompt 18, §2.1: the two controls, run before anything else, through the byte-identical copies.

C1 (K): the copy of prompt 16's ``s03_K.py``, run as ``--sector T --w 2/9 --xs 1e3`` (both starts,
both tolerances). Its printed lines must equal that cell's lines of
``docs/handover/exact-phase/out/s03_K.txt``, character for character.

C2 (K_c from a deep start): the copy of prompt 17's ``a1_start_depth.run_cell`` and ``cell_line``
on the cell ``QCD k=1.1255e+08 T start=e5`` (all four settings). Its lines must equal that cell's
lines of ``docs/handover/collocation-domain/out/a1_start_depth.txt``.

The copies are run unchanged; ``hp_common`` only fixes the two path assumptions their layout makes
(see its docstring). Writes out/c00_controls.txt.

    PYTHONPATH=. ./venv/bin/python docs/handover/hybrid-phase/scripts/c00_controls.py

No Ray, no store, no lock.
"""

import contextlib
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hp_common as hp  # noqa: E402

SCRIPT = Path(__file__).resolve()
PROV = hp.launch_provenance(
    SCRIPT,
    imports=(
        "s03_K.py",
        "ep_common.py",
        "a1_start_depth.py",
        "p2_backgrounds.py",
        "kc_solver.py",
        "cd_common.py",
        "s04_Kc.py",
    ),
)


def control_c1():
    import s03_K

    argv = sys.argv
    buf = io.StringIO()
    t0 = time.perf_counter()
    try:
        sys.argv = ["s03_K.py", "--sector", "T", "--w", "2/9", "--xs", "1e3"]
        with contextlib.redirect_stdout(buf):
            s03_K.main()
    finally:
        sys.argv = argv
    wall = time.perf_counter() - t0
    got = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    ref_all = (hp.EXACT_PHASE_OUT / "s03_K.txt").read_text().splitlines()
    want = []
    for i, ln in enumerate(ref_all):
        if ln.startswith("T w=2/9 start=") and " x_s=1000 " in ln:
            want += [ln, ref_all[i + 1]]
    return got, want, wall


def control_c2():
    import a1_start_depth as a1
    import p2_backgrounds as p2

    t0 = time.perf_counter()
    M = p2.model_bundle("QCD")
    k_inv = [k for k in p2.K_INV_MPC if f"{k:.4e}" == "1.1255e+08"]
    assert len(k_inv) == 1
    c = a1.run_cell(M, k_inv[0], 5, "T")
    got = a1.cell_line(c)
    wall = time.perf_counter() - t0
    ref_all = (hp.COLLOCATION_OUT / "a1_start_depth.txt").read_text().splitlines()
    head = "QCD k=1.1255e+08 T start=e5:"
    j = [n for n, ln in enumerate(ref_all) if ln.startswith(head)]
    assert len(j) == 1, j
    want = ref_all[j[0] : j[0] + len(got)]
    return got, want, wall


def compare(got, want):
    same = len(got) == len(want) and all(a == b for a, b in zip(got, want))
    diffs = [(n, a, b) for n, (a, b) in enumerate(zip(got, want)) if a != b] + [
        (n, "(missing)", "(extra)")
        for n in range(min(len(got), len(want)), max(len(got), len(want)))
    ]
    return same, diffs


def main():
    lines = []
    got, want, wall = control_c1()
    same1, d1 = compare(got, want)
    lines.append(
        f"C1 (K, copy of s03_K.py --sector T --w 2/9 --xs 1e3): {len(got)} lines printed, {len(want)} committed lines "
        f"in exact-phase/out/s03_K.txt; identical: {same1} ({len(d1)} differing) [wall {wall:.1f} s]"
    )
    lines += ["    " + ln for ln in got]
    for n, a, b in d1:
        lines.append(f"    DIFF line {n}: got {a!r} want {b!r}")
    got, want, wall = control_c2()
    same2, d2 = compare(got, want)
    lines.append(
        f"C2 (K_c from e5, copy of a1_start_depth.run_cell/cell_line, QCD k=1.1255e+08 T): {len(got)} lines, "
        f"{len(want)} committed lines in collocation-domain/out/a1_start_depth.txt; identical: {same2} "
        f"({len(d2)} differing) [wall {wall:.1f} s]"
    )
    lines += ["    " + ln for ln in got]
    for n, a, b in d2:
        lines.append(f"    DIFF line {n}: got {a!r} want {b!r}")
    lines.append(f"both controls hold: {same1 and same2}")
    hp.write_text("c00_controls.txt", lines, PROV)
    print("\n".join(lines))
    return 0 if (same1 and same2) else 1


if __name__ == "__main__":
    sys.exit(main())
