# The scripts' SHA-256, and where each was recorded

The laptop copies `scripts/` byte-identical from `var/handover-28a/scripts/` on the Mac Studio.

| script | SHA-256 | recorded by |
|---|---|---|
| `build_d28a.py` | `9c5ddf78d9b5ab2cba769cd85b9fd65ac08fe5ecf503aa015db5b23355ded727` | run-refs checkpoint, `build_d28a_sha256`; 5 files of `state/` |
| `d28a_assemble.py` | `db97108c8aa69f3fdef77f85998ddc0956eba369fef92f45a22ae27d2cfaa444` | this table only (a launcher, or a script that reads records) |
| `d28a_cells.py` | `c081a642e6c5fc3dd830f21fb2f104f9c6df0ce29ab8fc498f8aa8859c996407` | run-fixture checkpoint, `d28a_cells.py`; run-fixture checkpoint, `d28a_cells_sha256`; run-prod checkpoint, `d28a_cells.py`; run-refs checkpoint, `d28a_cells_sha256`; 225 files of `state/` |
| `d28a_checks.py` | `207fac72bf7024f291fa1fbb6de93ba6cb2ca030f045162f7c78866a180f2a0e` | run-fixture checkpoint, `d28a_checks.py`; 110 files of `state/` |
| `d28a_common.py` | `d446e3032230f736c477bd94e8952b3ed2792f826636b6c5f546678f0bec2e46` | run-fixture checkpoint, `d28a_common.py`; run-prod checkpoint, `d28a_common.py`; run-refs checkpoint, `d28a_common_sha256`; 225 files of `state/` |
| `d28a_fixture_cell.py` | `7d34e769fc726d985200ff8c7ef72f65f46e574c008dc32b3b0cef0e363584cc` | run-fixture checkpoint, `d28a_fixture_cell.py`; run-fixture checkpoint, `d28a_fixture_cell_sha256`; run-refs checkpoint, `d28a_fixture_cell_sha256`; 115 files of `state/` |
| `d28a_fixture_driver.py` | `05bb462cae332b456729d5169c98f717c17c1d67b4cb75951b3e4596c69d394d` | run-fixture checkpoint, `d28a_fixture_driver.py`; run-fixture checkpoint, `script_sha256`; 111 files of `state/` |
| `d28a_fixture_launch.py` | `73c283540c22003fb995a624473b4cf6bc2b14ee7c537d11d56f423bdea24a92` | run-fixture checkpoint, `d28a_fixture_launch.py`; 110 files of `state/` |
| `d28a_prod.py` | `2f05fcf3a5e660bf46ff40289deb5ca7b38fa0ba75321b13a9bd08e59c4d4d36` | run-fixture checkpoint, `d28a_prod.py`; run-prod checkpoint, `d28a_prod.py`; 220 files of `state/` |
| `d28a_prod_driver.py` | `79d8ff6490feb17cc9875c86de125f50dedac1bd8d33a2678fbd88d17206012d` | run-fixture checkpoint, `d28a_prod_driver.py`; run-prod checkpoint, `d28a_prod_driver.py`; run-prod checkpoint, `script_sha256`; 220 files of `state/` |
| `d28a_prod_launch.py` | `f9e85288e4f23a624690660e9f7d7b570bcfbda3c247a36b25f26ea45e2386d7` | run-fixture checkpoint, `d28a_prod_launch.py`; run-prod checkpoint, `d28a_prod_launch.py`; 220 files of `state/` |
| `d28a_refs_depths.py` | `913661d4ba093996ea4f7ca1bd042b13da0add82be4222d4e358ad2659a50401` | 1 files of `state/` |
| `d28a_tables_a.py` | `fdf6c2915c5f701f2aa2450596cb5126fbf1ca45b4d14d10a0307db8e78db292` | `summary_partA.json` |
| `d28a_tables_b.py` | `3007a4b42fe702708a2b6226303704df14f33715b86fd61b9670de6ef0e358f6` | `summary_partB.json` |
| `d28a_tables_c.py` | `2df1ebbcd30fe057ba033bf79934aa283e970c72645716be2a55a4067616e6af` | `tables_options.md` |
| `refs_d28a_driver.py` | `4000679fb4ae37d372ce4cd1f31e4bc9141b95badc9231e04b8be310c81bf902` | run-refs checkpoint, `script_sha256` |
| `refs_d28a_launch.py` | `49742a6c18cbf9b8ea78387dfbc9fd8dc9880bb75928035208830c4a45c16498` | this table only (a launcher, or a script that reads records) |
| `refs_d28a_score.py` | `7a6a30f2f475268afba5cb755c3a794ef047521e65d00de14ce32ac0a7235449` | this table only (a launcher, or a script that reads records) |
| `refs_d28a_time.py` | `8f2947d2a98c8564ff8b262dd670f8fbd9890c9343cd07fbd5c883c4d362bd2f` | 1 files of `state/` |

Prompt 28's scripts and the repository files the cells import are recorded, with their SHA-256, in every checkpoint record (`d28_sha256`, `scripts_sha256`).
