# The copied scripts' SHA-256, and where each run recorded it

Every file in `scripts/` is byte-identical to `var/handover-28/scripts/` in the worktree at the time of this record (`cmp`).

| script | SHA-256 | recorded by |
|---|---|---|
| `build_d28.py` | `216fcb5c92f51470756702646f6683d11b895bb2c5a1e01e3bfe0345bb1439e7` | refs checkpoint, `build_d28_sha256` |
| `d28_cells.py` | `e446ec35063dbac7cae923a160fee7186c1563c18eef4df17e28944a68d4ccac` | Part B main and top-up checkpoints, `scripts_sha256`; refs checkpoint, `d28_cells_sha256`. (Part A's checkpoint records an earlier draft, cef7b2461c7e466a…, which Part A did not import: see the log, deviation 21) |
| `d28_checks.py` | `83aaa729fe2c3d3eca9b0e98314b246a1a799cefa1556defba91241cb81cc374` | every `out/state/check_*.json`, `d28_checks_sha256` |
| `d28_common.py` | `6297b98cbffdab8989774fe66fe7cd134f9fc98358566474991b248dbf262010` | every Part A checkpoint record and every Part B record (`scripts_sha256`) |
| `d28_fixture_driver.py` | `d2160f72c9c81d39dd0020c1b2a2f171be47d16ce38079709127f98879e09824` | Part B main manifest and checkpoint; top-up checkpoint, `scripts_sha256` |
| `d28_fixture_launch.py` | `e8ffa00b2748fcf34c3d8f6157dbf91bd83ffaf72e3aacfc8744fbaefdfcd916` | none: a launcher, run once; listed here |
| `d28_prod.py` | `fba1a6511f2eec277172de3cdafee3c65ce2120da68c2e445b4608efb290bc90` | Part A checkpoint, `scripts_sha256` |
| `d28_prod_driver.py` | `cfc40e4707ac61a6a00ab4bd1cc1d34fa7da57c7112cb23c14b2d20e80f7803a` | Part A manifest and checkpoint, `script_sha256` |
| `d28_prod_launch.py` | `7ee5cc0f92d71937484c0b33000127296c4923c0e29264397f8d12a66833f071` | Part A checkpoint, `scripts_sha256` |
| `d28_tables.py` | `66b7114745630540a840632d25d57fd1681ec8a9d62d7a7b0f4a2bb734ce5057` | this table and `out/summary.json`, `d28_tables_sha256` |
| `d28_topup_driver.py` | `c89f390ab00eb0659f73bcd0870d2df1926a0909b9b9c7d2a4a7cf31ffa4b322` | top-up manifest and checkpoint, `script_sha256` |
| `d28_topup_launch.py` | `6c64fb2d82e65171e825b87cf50461371177a00194c5e1fe3dce8d4b357f7d1a` | none: a launcher, run once; listed here |
| `refs_d28_driver.py` | `6c4038963bbc46c2abf5cd92db6c4eb123ac59e8f8d2425d3a902b5ae87d0c99` | refs manifest and checkpoint, `script_sha256` |
| `refs_d28_launch.py` | `c385c0116a48331d921eee4f22c74dd8114f4cf8fcbc06e04d94dfa1ed84fcf8` | none: a launcher, run once; listed here |
| `refs_d28_score.py` | `8715791a1adce74805c059ce935479c4c96381ed9eed4b1e668ef31d21d434a4` | this table (the scorer, written after the refs run; it reads records only) |
| `refs_d28_time.py` | `464ae63187758071e82b8f628a28441f409ce5bbfcee9c7a23abcdd130f9050f` | `out/state/refs_timing.json` |

Repository files the cells imported, recorded in `scripts_sha256` and equal to the tree at this record: `docs/handover/residue-25/scripts/r25_cells.py` b280e560127db1cf…, `docs/handover/b2/scripts/b2_cells.py` 0a8ae0ebdf6ff072…, `docs/handover/realistic_large_x.py` c1cd3598c23a5205…, `tools/filon_reference.py` d37e633bf54a1791….
