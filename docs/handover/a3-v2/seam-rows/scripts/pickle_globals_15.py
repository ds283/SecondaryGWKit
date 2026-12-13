"""handover prompt 15: which globals a census pickle record names, without loading it. Reads one record of a worker's
regions_<worker>.pkl at the checkpoint's (offset, length), checks its SHA-256 against pickle_record_sha256, and lists,
with pickletools.genops (which executes nothing), every GLOBAL/INST argument and every string pushed immediately before a
STACK_GLOBAL (module, name). Stdlib only; read-only.
usage: ./venv/bin/python -I pickle_globals_15.py RUN_DIR PKL OFFSET LENGTH SHA256"""
import hashlib
import pickletools
import sys
from collections import Counter

run, pkl, off, ln, sha = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
with open(f"{run}/{pkl}", "rb") as f:
    f.seek(off)
    blob = f.read(ln)
got = hashlib.sha256(blob).hexdigest()
print(f"{pkl} @ {off} +{ln}: sha256 {got} {'== recorded' if got == sha else '!= recorded ' + sha}")
strings = []  # the strings pushed, in order (a GET of a memoized string pushes it again)
memo = {}
top = None  # the last object pushed, if it was a string; else None
n_memo = 0
names = Counter()
for op, arg, pos in pickletools.genops(blob):
    if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
        strings.append(arg)
        top = arg
    elif op.name == "MEMOIZE":
        memo[n_memo] = top
        n_memo += 1
    elif op.name in ("BINGET", "LONG_BINGET", "GET"):
        top = memo.get(arg)
        if isinstance(top, str):
            strings.append(top)
    elif op.name in ("BINPUT", "LONG_BINPUT", "PUT"):
        memo[arg] = top
    elif op.name in ("GLOBAL", "INST"):
        names[str(arg)] += 1
        top = None
    elif op.name == "STACK_GLOBAL":
        names[f"{strings[-2] if len(strings) > 1 else '?'} {strings[-1] if strings else '?'}"] += 1
        top = None
    elif op.name in ("STOP",):
        pass
    else:
        top = None
print("globals named (module name: count):")
for k, v in sorted(names.items()):
    print(f"   {v:7d}  {k}")
