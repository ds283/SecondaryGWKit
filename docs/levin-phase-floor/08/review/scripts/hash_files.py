"""08 Part C orchestrator: SHA-256 of every path on stdin, printed as shasum does ("<hex>  <path>"). Read-only."""
import hashlib, sys
for line in sys.stdin:
    p = line.rstrip("\n")
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    print(f"{h.hexdigest()}  {p}")
