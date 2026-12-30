"""qcd-consistent-eos prompt 04, after P4 missed: is the direct solution's own step the size of the miss?
The solver of plan-checks/source_integral.py at one, two and four times its steps per radian, on both QCD
cosmologies, for the modes with k <= 2.449e7. phi in the lowest decade, and phi of the store less it: the
stores' A and phi are out/stores.txt's "last" window. No Ray, no store.

Usage, from the repository's root: PYTHONPATH=. OMP_NUM_THREADS=1 python .../step_size.py FOLDER STORES_TXT
FOLDER is one that measure_source.py has filled (it holds direct.so)."""

import re
import sys
from math import log, pi, remainder
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import measure_source as B

if __name__ == "__main__":
    S = B.S
    modes = [m for m in B.MODES if m[0] < 2]
    store, name = {}, None
    for line in Path(sys.argv[2]).read_text().splitlines():
        if line.startswith("# QCD_"):
            name = line[2:].split(":")[0]
        if "| last:" in line:
            A, phi = re.search(r"last: (\S+) (\S+)", line).groups()
            m = next(m for m in B.MODES if line.startswith(S.label(m)))
            store[name, m] = float(A), float(phi)
    R = {n: B.split(sys.argv[1], steps=n * S.STEPS, names=[B.Q, B.C], modes=modes)[0] for n in (1, 2, 4)}  # fmt: skip
    print("store less direct solution, lowest decade, by steps per radian (1 = the plan check's)")  # fmt: skip
    print("                                               phi [rad]: x1        x2        x4 | ln A: x1        x2        x4")  # fmt: skip
    for n in (B.Q, B.C):
        for m in modes:
            d = [R[s][n, m][0]["lowest decade"] for s in (1, 2, 4)]
            A, phi = store[n, m]
            print(f"{n:15s} {S.label(m)}  " + " ".join(f"{remainder(phi - x[1], 2 * pi):+.2e}" for x in d) + " | " + " ".join(f"{log(A / x[0]):+.2e}" for x in d))  # fmt: skip
