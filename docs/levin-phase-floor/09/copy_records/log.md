# levin-phase-floor 09, Part 0 — A3 v2's scratch copy, rebuilt (on the user's word)

- **Subject:** prompt 09 §1, the copy of A3 v2 with the three nullable `theta_residual` columns added, rebuilt by 06's
  `make_copy.py` into `var/levin-phase-floor-09/a3v2_copy/` on the Mac Studio (mps026298).
- **Commit:** none here; the records are committed by the orchestrator. Tree: worktree
  `SecondaryGWKit-lpf09-9380f80`, detached at `9380f808` (code 08c's `659558a6`), status empty; main checkout
  `handover-remedial` at `48b93a2c`, not moved.
- **Result:** **certified, by the second check.** Check 1 (bytes) does not hold for the four shards; the primary is
  equal. Check 2 holds: 06's `certify_copy.py` passes (3,411,578 rows compared, 0 differing; the copy is A3 v2 but for
  the three added, all-NULL columns) and `fingerprint_copy.py` gives `0e32f24a2dc2f4c9…`. The byte difference is
  SQLite's version stamp alone (header offset 96: 3054001 now against 3053004 then), proven by rewriting that one
  field. The copy has a sidecar (store_id `deda1498056e4704a86c8f533cbfdc75`, fingerprint `0e32f24a…` written into
  it). It is **not retired**.

## What shipped

- `var/levin-phase-floor-09/a3v2_copy/`: the five `.sqlite` files and `handover-A3-v2-lambdacdm.manifest.json` (the
  sidecar). Nothing was written to A3 v2 or to 06's copy directory.
- `scripts/copy/`: 06's `make_copy.py`, `certify_copy.py`, `fingerprint_copy.py` and `prov.py`, copied from
  `docs/levin-phase-floor/06/wider/scripts/` (source SHA-256 in `state/scripts_06_source_sha256.txt`) and changed in
  their paths only, each change marked `prompt 09`:
  - `make_copy.py`, `certify_copy.py`: `from prov import MAIN` added; `COPY_DIR` set to
    `MAIN/var/levin-phase-floor-09/a3v2_copy` (was 06's `WIDER/state/a3v2_copy`);
  - `prov.py`: `COPY_DIR` likewise; its location assert `HERE.parents[3] == MAIN` made `parents[4]`, because the
    copy of the script sits one directory deeper;
  - `fingerprint_copy.py`: unchanged (byte-equal to 06's).
- `scripts/bytes_why_09.py` (new): compares each copy file with A3 v2 byte by byte, decodes the SQLite header
  fields that differ, and re-hashes the copy with offset 96 set to each of the two version numbers.
- `out/00…07`, `state/` as listed in `verification.md`.

## Predictions and verdicts

| Rule (prompt §1) | Scored on | Verdict |
|---|---|---|
| Check 1: the five files' SHA-256 equal `docs/levin-phase-floor/08/a3v2_copy_retired/01_sha256_before.txt` | `out/02_check1_bytes.txt`: primary equal; the four shards differ | **fails** |
| Check 2: `certify_copy.py` passes and `fingerprint_copy.py` gives `0e32f24a…` | `out/03_certify_copy.txt` (CERTIFIED, 3,411,578 rows, 0 differing); `out/04_fingerprint_copy.txt` and `out/07_store_fingerprint.txt` (digest `0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56`) | **holds — the certificate** |
| The log records why the bytes differ | `out/05_bytes_why.txt` | **recorded**: see below |
| The copy gets a sidecar and is not retired | `out/06_store_create.txt`, `out/07_store_fingerprint.txt`; the copy is present at the end of Part A (`verification.md`) | **holds** |

**Why the bytes differ.** Each shard differs from A3 v2 (and from 06's retired copy) on pages 1, 63, 92 and 127. Pages
63/92/127 and the header's change counter (offset 24), schema cookie (40) and version-valid-for (92) are the three
`ALTER TABLE … ADD COLUMN` statements, exactly as in 06's copy. The one field in which 09's copy differs from 06's is
`SQLITE_VERSION_NUMBER` at offset 96, which SQLite writes on every change: **3054001** (MacPorts sqlite3 3.54.1,
active since 2026-11-26; the Python module reports 3.54.1) against **3053004** (3.53.4, active on 2026-10-26, when
06 built its copy). Setting offset 96 to 3053004 in a scratch copy of each shard reproduces every retired SHA-256
exactly (`out/05_bytes_why.txt`, all four shards "equal to retired True"). The primary is not altered by
`make_copy.py` and is equal.

## Deviations from the prompt

1. **The certificate is check 2, not check 1.** `STRUCTURALLY REQUIRED`: the system SQLite library changed between
   06's build and this one, and it stamps its version into each altered file's header; no copy made with today's
   library can equal the retired bytes. The prompt provides for this case and asks for the reason, which is recorded
   and proven above.
2. **`prov.py`'s location assert changed from `parents[3]` to `parents[4]`.** `STRUCTURALLY REQUIRED`: the prompt
   places Part 0's records (and so the copied scripts) at `copy_records/scripts/copy/`, one level deeper than 06's
   `wider/scripts/`. It is a path change, marked.
3. **`from prov import MAIN` added in `make_copy.py` and `certify_copy.py`.** `IMPLEMENTATION CHOICE`: needed to name
   the new copy directory from the same root `prov.py` already asserts; the alternative was a literal path.

## Verification performed

See `verification.md`: gate checks before anything ran; the copy's source hashes equal A3 v2's (`make_copy.py`'s own
check); check 1 and check 2 as above; the byte-difference proof; `store create` and `store fingerprint --write`; the
copy's SHA-256 re-taken after Part A's runs, equal to the hashes taken when it was built.

## Observations not acted on

- `certify_copy.py`'s header, through 06's `prov.py`, names 06's two worktrees (`SecondaryGWKit-lpf06-9f66622`,
  `SecondaryGWKit-lpf06-f5cee4c`), which no longer exist; it prints them with an empty HEAD and empty status. The
  certificate does not depend on them (it reads A3 v2 and the copy directly). Left as written — the script is a
  record, changed in its paths only. (`issues.md` item P0-1.)
- The SQLite version stamp means that a copy is reproducible byte for byte only under the same SQLite library; any
  later rebuild will be certified by check 2. (`issues.md` item P0-2.)

## State handed on

- The certified copy at `var/levin-phase-floor-09/a3v2_copy/` with its sidecar (store_id
  `deda1498056e4704a86c8f533cbfdc75`), read-only by use, used by Part A, **not retired**. Its retirement is the
  user's, after Part C, or after `handover`'s next build if that needs it.
- A3 v2 and 06's copy directory untouched.
- The copy re-hashed after Part A: the five sqlite files equal as built (`verification.md` §4, added by Part A).
- `KEPT_ON_MAC_STUDIO.txt` (the copy's files, kept) and `SHA256SUMS_copyback.txt` (every records file to copy back),
  written last by `../measurement/scripts/kept_09.py`, on the Mac Studio, before copy-back (prompt §7).
