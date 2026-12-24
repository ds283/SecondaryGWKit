"""
handover prompt 29: g29_prod.py, unedited, with one change (log.md, deviation 13). A reference solve
(`Numeric.plain`) that raises "Required step size is less than spacing between numbers" is repeated with atol and rtol
both doubled, then both times four. Each is recorded under `rerun` in the cell's .json. Everything else is g29_prod's.
Arguments as g29_prod.py.
"""

import json
import sys
from pathlib import Path

import g29_common as G
import g29_prod as B

REPLACED = []
_plain = B.Numeric.plain


def plain(self, z_s, points, level, y0=(0.0, 1.0)):
    try:
        return _plain(self, z_s, points, level, y0)
    except RuntimeError as e:
        if "Required step size is less than spacing" not in str(e):
            raise
        first = str(e)
    atol, rtol = B.LEVELS[level] if isinstance(level, str) else level
    for m in (2, 4):
        try:
            out = _plain(self, z_s, points, (m * atol, m * rtol), y0)
        except RuntimeError as e:
            if "Required step size is less than spacing" not in str(e):
                raise
            continue
        REPLACED.append(dict(z_s=float(z_s), points=[float(p) for p in points], asked=[atol, rtol], used=[m * atol, m * rtol], error=first))
        return out
    raise RuntimeError(f"unscored: z_s={z_s!r} fails at {atol, rtol}, twice and four times it")


if __name__ == "__main__":
    B.Numeric.plain = plain
    B.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    rec = json.loads(out.read_text())
    rec["rerun"] = dict(script_sha256=G.sha(Path(__file__).resolve()), replaced=REPLACED)
    G.write_json(out, rec)
    print("replaced:", REPLACED, flush=True)
