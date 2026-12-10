# levin-phase-floor 09, Part 0 — verification

Mac Studio mps026298; worktree `SecondaryGWKit-lpf09-9380f80` at `9380f808b59c565d8ba6b6e15b48180e30321bd4`
(status empty), main checkout `handover-remedial` at `48b93a2cb64a37270febe72b3d2da678fd6af951`. Every command ran
with cwd in the worktree, the main checkout's venv by absolute path, `-B`, `PYTHONPATH` = the worktree. Started
2026-12-09T19:43:01Z (`state/started_utc.txt`).

## 1. Gate (`out/00_gate.txt`, `out/00_gate_census_rundir.txt`)

| Check | Result |
|---|---|
| worktree `status --short --ignored` | empty |
| code is 08c's: `git diff --stat 659558a6 9380f808 -- AdaptiveLevin ComputeTargets LiouvilleGreen Quadrature config tools` | empty |
| A3 v2 SHA-256 against 08 rehearsal's `state/a3v2_sha256_before.txt` | equal, 6 files |
| 08's census run directory against `docs/levin-phase-floor/08/census/out/census_run_files.sha256` | 150 of 150 OK (checkpoint `8817b441…`) |
| Part D's index (`calls.jsonl`, `rows.jsonl`, `leaves.json`) against `factfinding/KEPT_ON_MAC_STUDIO.txt` | equal |
| `runregistrykit list` | 141 runs, all finished |
| rehearsal lock / Ray processes | free / none (not used: Part 0 and Part A are Ray-free) |

## 2. The copy

| Step | Output | Result |
|---|---|---|
| `make_copy.py` (06's, paths changed) | `out/01_make_copy.txt` | five files copied, each copy's SHA-256 equal to its source before the ALTERs; three `ADD COLUMN theta_residual FLOAT` per shard; sqlite3 module 3.54.1 |
| check 1, bytes | `out/02_check1_bytes.txt` | primary equal; four shards differ — **fails** |
| check 2a, `certify_copy.py` | `out/03_certify_copy.txt` | every table of the primary and the four shards: 3,411,578 rows compared, 0 differing; CREATE sql differs only by the added column; `theta_residual` non-NULL rows 0 — **CERTIFIED** |
| check 2b, `fingerprint_copy.py` | `out/04_fingerprint_copy.txt` | `0e32f24a2dc2f4c9ac34f7522f9c228da790096c068b8c3109d58416f8b21d56` — **equal to A3 v2's** |
| why the bytes differ | `out/05_bytes_why.txt` | only `SQLITE_VERSION_NUMBER` (offset 96) differs from 06's copy: 3054001 vs 3053004; offset 96 set to 3053004 reproduces all four retired SHA-256 |
| `store create` | `out/06_store_create.txt` | sidecar written, store_id `deda1498056e4704a86c8f533cbfdc75` |
| `store fingerprint --write` | `out/07_store_fingerprint.txt` | `0e32f24a…`, written into the sidecar |

The copy's SHA-256 as built (`state/copy_sha256_built.txt`):

```
01c94faaa9512a7f7f663f023467ef16873bddbf58756e35ed966456cd08b837  handover-A3-v2-lambdacdm-shard0000.sqlite
7e3e71849ba5e217f5b2037e42a5fed325898d69c174bbc14c3b75b71d29988d  handover-A3-v2-lambdacdm-shard0001.sqlite
63663315a6b0490b4c8e1d8c9f24b5dcb4ac0d64413bb8ed187d29bfa7872597  handover-A3-v2-lambdacdm-shard0002.sqlite
9dbd2d13549f76fea0aace145898701ea12e6b71b6378ba4ed882c9a3f6c0310  handover-A3-v2-lambdacdm-shard0003.sqlite
1542e05c02571e10905e5cbead2619694a437d58b6113502b0ae1dc6a1b06522  handover-A3-v2-lambdacdm.sqlite
```

## 3. The scripts

`scripts/copy/` against `docs/levin-phase-floor/06/wider/scripts/` (source hashes in
`state/scripts_06_source_sha256.txt`): `fingerprint_copy.py` byte-equal; `make_copy.py`, `certify_copy.py` and
`prov.py` differ only in the lines marked `prompt 09` (`diff` shown in `log.md`, What shipped).

## 4. The copy after Part A (added 2026-12-10, by Part A)

The five sqlite files re-hashed at 2026-12-10T07:30:52Z, after the remedy and every other Part A read
(`../measurement/out/cmd/18_copy_rehash.txt`): **all five equal** `state/copy_sha256_built.txt`, with their sizes
and modification times (2026-12-09 19:43:36–37) unchanged. The manifest `handover-A3-v2-lambdacdm.manifest.json`,
written by `store create` at 19:46:06 (`out/06_store_create.txt`) and not hashed then, has SHA-256
`d4005f0f0daab8f81a3afde0eca689d38b7ad26fec7db0069bd7ae7a3ad30b32` (10,772 bytes), its modification time unchanged.
The copy stays registered and is not retired.
