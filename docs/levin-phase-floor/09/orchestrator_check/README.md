# 09 Parts 0 and A — the laptop orchestrator's read-only checks (note §A.3)

Run on 2026-12-10, 07:35–07:43Z, read-only on the Mac Studio: each `ck_*.py` ran from stdin with `python -B` (the
scope check as `bash -s`), opened SQLite and the census files `rb` only, and wrote nothing there. Its `.out` is what it
printed. `ck_drtol.py` ran on the laptop. The scripts are as they ran, not `black`-formatted. The re-run items of
§A.3 (replays, A-run's calls, `numeric_quad` with `full_output`, C-ref's references) are not in this pass.

| check | file | result |
|---|---|---|
| 1. scope | `ck_scope.sh` → `ck_scope.out` | **agree.** Since 19:20:15Z: no file under `var/` outside `var/levin-phase-floor-09/` and the three `levin-phase-floor-09-a-*` run directories (only the directories `var` and `var/runs` are newer, for the new entries); no registry index file changed; nothing in the worktree. Worktree `git status --short --ignored` empty, HEAD `9380f808`; main checkout `48b93a2cb`. 08's census checkpoint `8817b441023af673…`; Part D's `calls.jsonl`, `rows.jsonl`, `leaves.json` equal to `KEPT_ON_MAC_STUDIO.txt`. A3 v2's six files dated Oct 22–25, sizes as before; 06's `a3v2_copy/` holds only the manifest (Dec 9 02:05Z, before the agent); R34's five files dated Dec 2 |
| 2. Part 0 | `ck_part0.py` → `ck_part0.out` | **agree.** Primary equal to `01_sha256_before.txt`; the four shards differ, and each equals its retired SHA-256 once bytes 96–99 are set to 3054001 → 3053004 in memory. Offset 96 is `SQLITE_VERSION_NUMBER` (offset 92, version-valid-for, equals the change counter in each). `certify_copy.py`'s output: CERTIFIED, 3,411,578 rows compared; `fingerprint_copy.py` `0e32f24a2dc2f4c9…` |
| 3. A-rec | `ck_rec.py` → `ck_rec.out` | **agree**, by an independent reader: `numeric_quad`'s share rebuilt from each census pickle's partition metadata (equal to the agent's replayed atol on 6,960 of 6,960), its value and abserr from the census pickle. (b) 8,084 moved / 5,356 refine; (c) 5,674 / 5,124 at 1e-7; 8,521 / 6,824 and 6,083 / 6,021 at 1e-8; every call count of table 1 equal; per unit, no disagreement. Reading "would refine" as any call not meeting its new request (changed or not): equal at 1e-7, +20 rows at 1e-8 under each (6,844; 6,041) |
| 4. B-rec | `ck_rec.out`, `ck_f5.py` → `ck_f5.out` | **agree.** F1 1 / 17, equal to the stored flag on every row; F3 (a) 938 / 951, (b) 5,423 / 6,831, (c) 5,049 / 5,972, unchanged with A_row = s·1e-32 and 1e-32 in place of the summed shares (A_row(c) = 0 would give 6,183 / 7,704); F5 differs from F1 on 1,205 / 1,212 with the prompt's flag (`analytic_06h.h.converged`). F2 23 at 1e-8 = 17 + 6 F1-true rows whose `quad` returned a message (5 roundoff, 1 limit). C_sum re-derived for all 664 R3a rows: within 1.1e-16 of `remedy_div_09.json` (Part D's s), 2e-14 with s = 1+z |
| 5. draws | `ck_rec.out`, `ck_drtol.py` → `ck_drtol.out` | **agree.** A-run: 858 units, equal as ordered lists, 32 strata and their picks equal. C-ref: 49 movers recounted from the index equal D-rtol.md's 49; the control re-drawn (seed 20261210; candidates 2,391 / 671) equal, in order |
| 6. remedy | `ck_rec.out` | **agree.** F_need > C_sum 26 / 38; of those meeting after 0 / 1; overall 263 / 400 and 157 / 264; total_converged after 398 / 246 |
| 7. records | `ck_records.py` → `ck_records.out` | **agree.** Both lists in both directories; every line hashed (650 + 131; 20 + 6), all equal; every file under each root is named by one list, but the two lists; log.md's 14 deviations (Part A) and 3 (Part 0) numbered and classified |

## The re-runs (note §A.3 items 3, 5, 6 and 7), on the user's word

The user allowed them (*"Yes, you can run them, although another Claude process is running jobs on the Mac Studio. There
may be enough spare capacity to run alongside."*). Run 2026-12-10 08:08–08:17Z. They wrote only
`var/levin-phase-floor-09/orchestrator_check/` on the Mac Studio. They used the agent's harness from the worktree, unchanged,
with outputs pointed there by its arguments. No Ray, no lock, nothing registered, and at most two processes at once.
**The load:** at 08:04Z it was 106 on 10 cores. Another project's Python 3.14 job had ten processes at about 90 % each,
about 9 cores in all. A single-thread probe still got a full core (2.24 s wall for 2.15 s CPU). The load fell to 22
by 08:13Z. The units were chosen in `ck_select.py` → `ck_select.out`, each with census compute under 15 s. Each run
took 1–2.5 minutes.

| check (note §A.3) | file | result |
|---|---|---|
| 3. replays at 08's settings | `ck_setup.py`, `ck_run_base.sh` → `ck_run_base.out`; `ck_compare.py` → `ck_compare.out` | **agree.** `h-1e-7-2-33383` (B7, one group call), `h-1e-8-2-34875` (B1, 7 group + 16 analytic) and `h-1e-7-3-753` (B5, 2 + 16): every call equal to 08's census record key for key, and `result` equal. All 84 leaf sets equal by dtype, shape and bytes. The only other differing keys are timing (`seconds`), `cache_built`, module paths, `worker_tree`, and 09's own `v09` and `d_08D` |
| 5. A-run under (b) and (c) | `ck_run_bc.sh` → `ck_run_bc.out`; `ck_compare.out` | **agree.** `h-1e-7-2-33383` (B7) and `h-1e-8-2-33457` (B6, 3 group calls, 2 moved), each under (b) and (c): every call, `result` and leaf set equal to the agent's `a-run-b` / `a-run-c` record. Only timing and `cache_built` differ. Both differ from the base, so the variants were applied |
| 6. `numeric_quad` with `full_output` | `ck_run_nq.sh` → `ck_run_nq.out`; `ck_compare.out` | **agree.** `h-1e-8-3-914` (quad's limit message, last 100), `h-1e-8-3-782` (round-off message) and `h-1e-7-3-480` (none): the harness's census comparison passes. The sub-interval values and abserrs equal the census pickle's by hex. The `nq`, `sq` and `quad` records, messages included, equal the agent's `a-nq` record |
| 7. C-ref, own rule | `ck_cref.py` → `ck_cref.out`; `ck_cref_score.py` → `ck_cref_score.out` | The agent's `work` re-ran with its R2 wrapped to add a composite Clenshaw–Curtis rule (65 nodes, 3·2^j panels). R1, R2, value and abserr re-ran equal to the agent's record. **Mover `0-33549`:** CC equals R2 exactly and lies 0.016 E_ref from R1. Scores 0.789 (1e-7, honest) and 1.274 (1e-8, not honest), nearer 1e-8, as the agent's. **Control `3-186`:** CC lies 5e-5 E_ref from R2 and 1.00 E_ref from R1, so within E_ref. Against CC the stored value scores 1.067 at both rtols, **not honest**. The agent, against R1, has 0.991, **honest**. The verdict lies within the reference's own error (E_ref/e = 0.076) of the threshold |
| scope after | `ck_scope_after.sh` → `ck_scope_after.out`, `ck_records.py` → `ck_records_after.out` | nothing newer than 08:08Z under `var/` but the orchestrator's directory (and `var/levin-phase-floor-09` itself, for the new entry); nothing in the worktree, its status empty; the copy's five files and their SHA-256 unchanged, no journal; the agent's records re-hashed, identical to `ck_records.out` |

**Copied back** to `reruns/`: every file of the Mac Studio directory but the pickles, 37 files and 2 MB, listed in
`reruns/SHA256SUMS.txt`. Each equals by SHA-256 and size the Mac Studio's list in `ck_scope_after.out`. **Kept on the Mac
Studio** are the seven region pickles, all under 2 MB:

| SHA-256 | bytes | path under `var/levin-phase-floor-09/orchestrator_check/` |
|---|---|---|
| `e7629d6aeac64d9a8eada5e0c2d890da5fd4e970aba6b3c7cbf3fa417690a0e7` | 11,709 | `b/tree-1e-7-k2_302/regions_tree-1e-7-k2_302.pkl` |
| `04ca2c98778c05f98e20b7b46aac40c36d48858f4c20cd234f89b784615cc789` | 91,683 | `b/tree-1e-8-k2_2/regions_tree-1e-8-k2_2.pkl` |
| `f68dc9f8a343ebb6e18ab13fa8148e6efd42eed393dd6c159fd01918902af6bf` | 9,400 | `base/tree-1e-7-k2_302/regions_tree-1e-7-k2_302.pkl` |
| `19600ea159c12e92349b8ca041383e6afde8f1d758b6e9cf1811d36473a581ac` | 129,855 | `base/tree-1e-7-k3_1/regions_tree-1e-7-k3_1.pkl` |
| `35f071ca2e68e842561e93e54f98444e20cb1bf94ff5af20193f454f2af06cb1` | 559,012 | `base/tree-1e-8-k2_302/regions_tree-1e-8-k2_302.pkl` |
| `257283239a5f3193ff2df684a0eac8c62a2ab029c8cadc42818dd631222a73bd` | 11,707 | `c/tree-1e-7-k2_302/regions_tree-1e-7-k2_302.pkl` |
| `b4f31c3eb20a251a8d0550b0908a595ccceab2369b6f9eabe27119a0cb24a9b0` | 91,683 | `c/tree-1e-8-k2_2/regions_tree-1e-8-k2_2.pkl` |
