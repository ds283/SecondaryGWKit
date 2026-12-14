"""
Prompt 17, §2.1: the control. Prompt 16's K_c cell (T, w = 2/9, both tolerances), re-run from the
byte-identical copies in from_16/, against prompt 16's committed out/s04_Kc.txt.

The copy of s04_Kc.py is run unchanged, through its own main(), with --sector T --w 2/9. In that
mode it prints the cell's summary lines and writes nothing. It reads prompt 16's s01_references.json
(x_prod) and s02_control_and_Lx.json (the residual-table cost, which no printed line carries) from
docs/handover/exact-phase/out/, read-only.

This script checks the copies' SHA-256 against docs/handover/exact-phase/scripts/, captures the
printed lines, and compares them character for character with the lines of that cell in
docs/handover/exact-phase/out/s04_Kc.txt.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/c00_control.py
"""

import contextlib
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cd_common as cd  # noqa: E402

SCRIPT = Path(__file__).resolve()
COPIES = ("ep_common.py", "s01_references.py", "s04_Kc.py")


def committed_cell_lines(sector="T", wlabel="2/9"):
    """The lines of out/s04_Kc.txt that belong to one cell (both tolerances)."""
    text = (cd.EXACT_PHASE_OUT / "s04_Kc.txt").read_text().splitlines()
    key = f"{sector} w={wlabel} "
    out, inside = [], False
    for ln in text:
        if ln.startswith(("T w=", "G w=", "wall time")):
            inside = ln.startswith(key)
        if inside:
            out.append(ln)
    return out


def main():
    prov = cd.launch_provenance(SCRIPT, imports=COPIES)
    lines = []
    src = cd.REPO / "docs" / "handover" / "exact-phase" / "scripts"
    all_same = True
    for n in COPIES:
        a, b = cd.sha256_of(src / n), cd.sha256_of(cd.FROM_16 / n)
        same = a == b
        all_same &= same
        lines.append(f"copy {n}: exact-phase {a}  from_16 {b}  identical={same}")
    if not all_same:
        lines.append("STOP: the copies are not byte-identical")
        print("\n".join(lines))
        raise SystemExit(1)

    cd.use_exact_phase_out()
    import s04_Kc  # noqa: E402  (the copy, from from_16/)

    lines.append(f"s04_Kc imported from {Path(s04_Kc.__file__).resolve()}")
    buf = io.StringIO()
    argv = sys.argv
    sys.argv = ["s04_Kc.py", "--sector", "T", "--w", "2/9"]
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            s04_Kc.main()
    finally:
        sys.argv = argv
    wall = time.perf_counter() - t0
    printed = buf.getvalue().splitlines()
    committed = committed_cell_lines()
    n_same = sum(1 for a, b in zip(printed, committed) if a == b)
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(printed, committed)) if a != b]
    exact = len(printed) == len(committed) and not diffs
    lines.append(
        f"control T w=2/9, both tolerances: printed {len(printed)} lines, committed {len(committed)} lines, "
        f"identical {n_same}, differing {len(diffs)}; reproduces exactly = {exact}"
    )
    for i, a, b in diffs[:20]:
        lines.append(f"  line {i}: printed   {a}")
        lines.append(f"  line {i}: committed {b}")
    lines.append(f"wall time {wall:.1f} s")
    lines.append("")
    lines.append("the printed lines:")
    lines += printed
    cd.write_text("c00_control.txt", lines, prov)
    print("\n".join(lines[: 6 + 2 * min(len(diffs), 20)]))
    if not exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
