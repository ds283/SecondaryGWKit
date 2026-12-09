# Files of prompt 08 kept outside this directory

These stay in the Mac Studio's main checkout, `/Users/ds283/Documents/Code/SecondaryGWKit/`.

## Parts A and A″

Recorded with those parts: Part A's [`measurement/KEPT_ON_MAC_STUDIO.txt`](measurement/KEPT_ON_MAC_STUDIO.txt) (153
entries, `519948ac…`), with its replay listings in `measurement/KEPT_REPLAYS_ON_MAC_STUDIO/`; and Part A″'s
[`measurement-add/KEPT_ON_MAC_STUDIO.txt`](measurement-add/KEPT_ON_MAC_STUDIO.txt) (3 entries, `14bbf840…`), with its
replay listings in `measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/` and its per-call knot records in
`measurement-add/KEPT_KNOTS_ON_MAC_STUDIO.txt`. VKDH5's 4,294 replay records, which Part C's X8 read, are among them.

## Part C

The copy-back was made on 2026-12-08 from an inventory taken on the Mac Studio before anything was copied
([`laptop_rechecks/`](laptop_rechecks/)): 1,749 record files from `var/levin-phase-floor-08/{rehearsal,census,review}/`
into this directory's `rehearsal/`, `census/` and `review/`, and 15 run-directory files into the laptop's `var/runs/`
(R34's, the R34 replay's and K0's run directories, R34's launch log, the census run directory's `manifest.json`,
`status.json`, `stdout.log` and `stderr.log`, and the refs8, refs8-capture and sine-run run directories). Every copied
file matches the Mac Studio's SHA-256 (`laptop_rechecks/copy_back.sha256`, 1,764 files); the records are here byte for
byte. 914 files git already held are listed in `laptop_rechecks/DUPLICATES_IN_GIT.txt`.

**Left out by the agents' lists.** Each list, with SHA-256 and size, is the agent's `KEPT_ON_MAC_STUDIO.txt`:

| List | Entries | SHA-256 |
|---|---|---|
| [`rehearsal/`](rehearsal/KEPT_ON_MAC_STUDIO.txt) (R34) | 54 | `8d993936…` |
| [`census/`](census/KEPT_ON_MAC_STUDIO.txt) | 257 | `320c6310…` |
| [`review/`](review/KEPT_ON_MAC_STUDIO.txt) | 28 | `b442256c…` |
| [`review/refs8/`](review/refs8/KEPT_ON_MAC_STUDIO.txt) | 69 | `a743bb7b…` |
| [`review/sine/`](review/sine/KEPT_ON_MAC_STUDIO.txt) | 27 | `5ad071a6…` |

- **The rehearsal's:** R34's store (`var/datastores/levin-phase-floor-08-r34*`, five files), the pickles, the files over
  2 MB, and three directories kept whole: `state/capture/`, `state/inputs/` and the readers' `extract/`. Those three are
  listed file by file in [`laptop_rechecks/KEPT_GROUPS_ON_MAC_STUDIO.txt`](laptop_rechecks/KEPT_GROUPS_ON_MAC_STUDIO.txt)
  (3,282 files). The nine symbolic links in `state/stores/r34/` point at R34's store and are not copied.
- **The census's:** the census run directory `levin-phase-floor-08-census-20261202T184219` (150 files, 12.7 GB, the
  checkpoint `8817b441…` among them; its four small files are also in the laptop's `var/runs/`) and K0's (5, also on the
  laptop), each by file; the pickles, the raw worker streams and unit records, and the files over 2 MB.
- **The review's:** its compact extract and byte index of the census checkpoint, the R33/R34 value diff, four
  byte-identical protected-file listings, and stop 2's raw re-run records.
- **refs8's and the sine measurement's:** their capture pickles, worker streams and files over 2 MB. Their run
  directories' small files are on the laptop.

## Part D

Copied on 2026-12-08 from an inventory taken on the Mac Studio ([`laptop_rechecks/partD/`](laptop_rechecks/partD/)):
179 record files of `var/levin-phase-floor-08/factfinding/` into this directory's `factfinding/`, and the five `d-*`
run directories' 25 files into the laptop's `var/runs/`, each equal to its SHA-256. Left out by the agent's
[`factfinding/KEPT_ON_MAC_STUDIO.txt`](factfinding/KEPT_ON_MAC_STUDIO.txt) (42 entries, 840.9 MB, `6cb080f2…`): its
index of the census checkpoint, the runs' region pickles and worker streams, and the protected-file listings. The laptop
orchestrator's re-runs of the cap unit, in `var/levin-phase-floor-08/factfinding_orchestrator_check/` on the Mac Studio,
are in [`factfinding_orchestrator_check/reruns/`](factfinding_orchestrator_check/reruns/) but for their two region
pickles (`7885bc6a…`, 1,306,260 bytes; `f1117d59…`, 1,314,925 bytes), which stay there.

**Kept until the user says otherwise:** R29–R34's stores; the census run directories of 07a, 07b, 07c, 07d and 08
(08's was Part D's "before"); A3 v2's scratch copy `var/levin-phase-floor-06/wider/state/a3v2_copy/`, which Part D's
depth-cap experiment read; with 08 done, its retirement is the user's to decide.

## After 08

**A3 v2's scratch copy was retired on 2026-12-09**, on the user's word, from the Mac Studio's main checkout at
`1d05f841`. Its five files equalled `copy_files_certified.txt` by SHA-256; nothing had them open, no symbolic link
under `var/` pointed into the directory, no run was live and the lock was free. It had no sidecar, so it was given one
(`store create`), its fingerprint was written (`store fingerprint --write`: `0e32f24a…`, as 06 recorded), and a dry run
matched that fingerprint and found no run or sidecar naming it; then `store retire` deleted the five files (408 MB).
The sidecar, `handover-A3-v2-lambdacdm.manifest.json`, stays in `var/levin-phase-floor-06/wider/state/a3v2_copy/` as
the `retired` record, beside the directory's `copy_files_*.txt` and `store_files_*.txt` certification lists, which
are kept. Each step's output is in [`a3v2_copy_retired/`](a3v2_copy_retired/). The records say `git_dirty` because
that directory was being written, untracked, as the commands ran. A3 v2 itself, in `var/datastores/`, is unchanged.
Still kept: R29–R34's stores and the census run directories of 07a–08.
