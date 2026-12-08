"""levin-phase-floor prompt 08 section 6 (the census agent): KEPT_ON_MAC_STUDIO.txt, the files kept on the Mac Studio only.
New in 08, after 07d's kept_list_07d.py (a record, not edited), whose sections it keeps: (1) under
var/levin-phase-floor-08/census/, every pickle, every file over 2 MB, and the raw worker streams and unit records under
state/ (emit.jsonl, units.jsonl); (2) every file of the two registered run directories (k0 and census). Each line: SHA-256,
size in bytes, path. Read only, except OUT. Usage: python -B kept_list_08.py OUT
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import MAIN, WIDER, sha256  # noqa: E402

RUNS = [MAIN / "var" / "runs" / "levin-phase-floor-08-k0-20261202T152705",
        MAIN / "var" / "runs" / "levin-phase-floor-08-census-20261202T184219"]


def main():
    out = Path(sys.argv[1])
    L = ["# levin-phase-floor 08 census agent: files kept on the Mac Studio only (mps026298), not copied to the laptop.",
         f"# sha256  size_bytes  path. Written by scripts/kept_list_08.py (sha256 {sha256(Path(__file__))}).", "",
         "## pickles, files over 2 MB, and the raw worker streams and unit records under state/ (emit.jsonl, units.jsonl), "
         "under var/levin-phase-floor-08/census/"]
    sel = []
    for r, _d, fs in os.walk(WIDER):
        for n in fs:
            p = Path(r) / n
            rel = p.relative_to(WIDER)
            if p == out:
                continue
            if p.suffix == ".pkl" or p.stat().st_size > 2 * 1024 * 1024 or (rel.parts[0] == "state" and n in ("emit.jsonl", "units.jsonl")):
                sel.append(p)
    for p in sorted(sel):
        L.append(f"{sha256(p)}  {p.stat().st_size}  {p.relative_to(WIDER)}")
    for run in RUNS:
        L += ["", f"## run directory var/runs/{run.name}/ (every file)"]
        for p in sorted(x for x in run.rglob("*") if x.is_file()):
            L.append(f"{sha256(p)}  {p.stat().st_size}  {p.relative_to(run.parent)}")
    out.write_text("\n".join(L) + "\n")
    print(f"{len(sel)} files under census/; wrote {out} sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
