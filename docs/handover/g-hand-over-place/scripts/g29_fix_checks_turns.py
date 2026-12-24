"""handover prompt 29, section 3.4: `g29_fix_checks_rows.py`, unedited, with stand-in 6 and the watch. Same arguments. What was read is printed at the end and kept beside the unit's JSON as `.reads.json`."""

import atexit
import json
import sys

import g29_fix_turns as T
import g29_fix_checks_rows as K


@atexit.register
def _report():
    out = sys.argv[sys.argv.index("--out") + 1]
    print("exact Bessel reads:", json.dumps(T.record()), flush=True)
    open(out.replace(".json", ".reads.json"), "w").write(json.dumps(T.record()))


if __name__ == "__main__":
    K.main()
