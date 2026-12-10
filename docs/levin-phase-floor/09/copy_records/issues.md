# levin-phase-floor 09, Part 0 — issues

Recorded, not acted on. None is a stop.

- **P0-1 — 06's copy scripts name 06's removed worktrees.** `certify_copy.py`'s header (via `prov.py`'s `TREES`)
  prints `SecondaryGWKit-lpf06-9f66622` and `SecondaryGWKit-lpf06-f5cee4c`, which are gone, with an empty HEAD. The
  certificate reads only A3 v2 and the copy, so it is unaffected; a reader of `out/03_certify_copy.txt` should ignore
  those two header lines. Not changed, because the prompt allows path changes only.
- **P0-2 — a rebuilt copy is byte-reproducible only under the same SQLite.** Each `ALTER TABLE` rewrites the header's
  `SQLITE_VERSION_NUMBER` (offset 96). MacPorts sqlite3 moved from 3.53.4 to 3.54.1 on 2026-11-26, so check 1 can no
  longer hold for any rebuild on this host; check 2 (certify + fingerprint) is the certificate from now on. A future
  prompt that rebuilds the copy should expect check 1 to fail on the shards and the primary to be equal.
